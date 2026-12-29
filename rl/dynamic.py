"""019 dynamic rollout placement with bounded queues and sample conservation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rl import GROUP_SIZE, LR, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, task
from rl.resident import (_validate_judged_sample, evaluate_detailed, fingerprint,
                         generate, load_model, now, sync_adapter, update)

PROTOCOL = "019-dynamic-v1"


class PlacementController:
    """Pure placement/admission policy; every decision is backed by live state."""

    def __init__(self, arm, queue_capacity=1, rollout_limit=1, learner_limit=1):
        if arm not in ("static", "dynamic"):
            raise ValueError("arm must be static or dynamic")
        if min(queue_capacity, rollout_limit, learner_limit) < 1:
            raise ValueError("queue and quota limits must be positive")
        self.arm = arm
        self.queue_capacity = queue_capacity
        self.rollout_limit = rollout_limit
        self.learner_limit = learner_limit

    def admission_error(self, queue_depth, rollout_in_use):
        if queue_depth >= self.queue_capacity:
            return "ready_queue_full"
        if rollout_in_use >= self.rollout_limit:
            return "rollout_quota_exhausted"
        return None

    def choose(self, queue_depth, learner_busy, rollout_in_use):
        state = dict(queue_depth=queue_depth, learner_busy=bool(learner_busy),
                     rollout_in_use=rollout_in_use)
        if self.arm == "static":
            return "cpu", "static_control", state
        if queue_depth == 0 and not learner_busy and rollout_in_use == 0:
            return "mps", "idle_fast_path", state
        return "cpu", "learner_busy" if learner_busy else "queue_or_rollout_occupied", state


class SampleLedger:
    """Single-writer sample lifecycle with exact conservation and no re-consumption."""

    def __init__(self):
        self.states = {}

    def register(self, sample_ids):
        for sample_id in sample_ids:
            if sample_id in self.states:
                raise ValueError("duplicate generated sample id: %s" % sample_id)
            self.states[sample_id] = "generated"

    def accept(self, sample_ids):
        for sample_id in sample_ids:
            if self.states.get(sample_id) != "generated":
                raise ValueError("only generated samples can be accepted")
            self.states[sample_id] = "accepted"

    def discard(self, sample_ids):
        for sample_id in sample_ids:
            if self.states.get(sample_id) != "generated":
                raise ValueError("only generated samples can be discarded")
            self.states[sample_id] = "discarded"

    def consume(self, sample_ids):
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplicate sample id in learner batch")
        for sample_id in sample_ids:
            if self.states.get(sample_id) != "accepted":
                raise ValueError("sample is absent, unaccepted, or already consumed: %s" % sample_id)
            self.states[sample_id] = "consumed"

    def counts(self):
        counts = {state: 0 for state in ("generated", "accepted", "discarded", "consumed")}
        for state in self.states.values():
            counts[state] += 1
        accepted_total = counts["accepted"] + counts["consumed"]
        return dict(generated=len(self.states), accepted=accepted_total,
                    discarded=counts["discarded"], pending=counts["generated"],
                    ready=counts["accepted"], consumed=counts["consumed"])

    def validate(self):
        c = self.counts()
        if c["generated"] != c["accepted"] + c["discarded"] + c["pending"]:
            raise ValueError("sample conservation mismatch")


def sample_lag(sample_version, current_version):
    lag = current_version - sample_version
    if lag < 0:
        raise ValueError("sample from a future policy version")
    return lag


def run_arm(arm, path, tokenizer, batches, held, seed, *, queue_capacity=1,
            rollout_limit=1, learner_limit=1, max_staleness=1, eval_every=4):
    import torch
    from rl import lora_torch

    if max_staleness < 0 or eval_every < 1:
        raise ValueError("max_staleness must be nonnegative and eval_every positive")
    controller = PlacementController(arm, queue_capacity, rollout_limit, learner_limit)
    start = now()
    learner = load_model(path, "mps", seed)
    params = lora_torch.lora_parameters(learner)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    actors = {"cpu": load_model(path, "cpu", seed)}
    if arm == "dynamic":
        actors["mps"] = load_model(path, "mps", seed)
    initial = fingerprint(learner)
    if any(fingerprint(actor) != initial for actor in actors.values()):
        raise RuntimeError("initial adapter mismatch")
    load_ms = now() - start
    ledger = SampleLedger()
    events = []
    records = []
    quality = []
    ready = []
    active_leases = {}
    quota = {"rollout": 0, "learner": 0}
    version = 0
    sync_ms = 0.
    begin = None

    def emit(kind, **fields):
        event = dict(seq=len(events), kind=kind,
                     observed_ms=0. if begin is None else now() - begin)
        event.update(fields)
        events.append(event)

    def accounting():
        ledger.validate()
        result = ledger.counts()
        result.update(active_leases=len(active_leases), rollout_in_use=quota["rollout"],
                      learner_in_use=quota["learner"])
        return result

    def record_quality(batch):
        measured = evaluate_detailed(learner, tokenizer, held)
        quality.append(dict(batch=batch, optimizer_step=version, sample_version=version,
                            adapter=initial if batch == 0 else fingerprint(learner),
                            score=measured["score"], samples=measured["samples"],
                            decode="greedy",
                            observed_ms=None if begin is None else now() - begin))

    record_quality(0)
    begin = now()
    pending = None
    lease_counter = 0

    def submit(batch_index, learner_busy):
        nonlocal pending, lease_counter
        error = controller.admission_error(len(ready), quota["rollout"])
        if error:
            emit("backpressure", batch=batch_index, reason=error,
                 queue_depth=len(ready), queue_capacity=queue_capacity,
                 rollout_in_use=quota["rollout"], rollout_limit=rollout_limit)
            return False
        if pending is not None:
            raise RuntimeError("admission allowed a second in-flight rollout")
        device, reason, state = controller.choose(len(ready), learner_busy, quota["rollout"])
        lease_counter += 1
        lease_id = "%s-lease-%04d" % (arm, lease_counter)
        quota["rollout"] += 1
        active_leases[lease_id] = batch_index
        emit("placement_decision", batch=batch_index, arm=arm, device=device,
             reason=reason, sample_version=version, **state)
        emit("lease_grant", batch=batch_index, lease_id=lease_id, worker_id="rollout-" + device,
             sample_version=version, rollout_in_use=quota["rollout"])
        future = executor.submit(generate, actors[device], tokenizer, batches[batch_index],
                                 seed + 1000 * (batch_index + 1))
        pending = dict(batch=batch_index, lease_id=lease_id, device=device,
                       sample_version=version, future=future)
        return True

    def collect():
        nonlocal pending, sync_ms
        if pending is None:
            return
        item = pending
        wait_start = now()
        samples, rollout_start, rollout_end = item["future"].result()
        wait_ms = now() - wait_start
        if len(samples) != len(batches[item["batch"]]) * GROUP_SIZE:
            raise RuntimeError("incomplete generated batch")
        sample_ids = ["%s-b%03d-s%03d" % (arm, item["batch"], i)
                      for i in range(len(samples))]
        for sample, sample_id in zip(samples, sample_ids):
            sample["sample_id"] = sample_id
            sample["lease_id"] = item["lease_id"]
            sample["sample_version"] = item["sample_version"]
            sample["rollout_device"] = item["device"]
        ledger.register(sample_ids)
        emit("rollout_finish", batch=item["batch"], lease_id=item["lease_id"],
             device=item["device"], generated=len(samples), wait_ms=wait_ms)
        emit("lease_release", batch=item["batch"], lease_id=item["lease_id"],
             worker_id="rollout-" + item["device"])
        del active_leases[item["lease_id"]]
        quota["rollout"] -= 1
        lag = sample_lag(item["sample_version"], version)
        item.update(samples=samples, sample_ids=sample_ids, lag=lag, wait_ms=wait_ms,
                    rollout_start=rollout_start - begin, rollout_end=rollout_end - begin)
        if lag <= max_staleness:
            ledger.accept(sample_ids)
            ready.append(item)
            emit("sample_accept", batch=item["batch"], sample_ids=sample_ids,
                 sample_version=item["sample_version"], consume_version=version, lag=lag,
                 queue_depth=len(ready))
        else:
            ledger.discard(sample_ids)
            emit("sample_discard_stale", batch=item["batch"], sample_ids=sample_ids,
                 sample_version=item["sample_version"], consume_version=version, lag=lag)
        pending = None
        # Synchronization happens only after the actor finished using its weights.
        tick = now()
        for actor in actors.values():
            sync_adapter(learner, actor)
        sync_ms += now() - tick
        emit("adapter_sync", batch=item["batch"], version=version,
             devices=sorted(actors))

    with ThreadPoolExecutor(max_workers=1) as executor:
        submit(0, learner_busy=False)
        collect()
        for i in range(len(batches)):
            if i + 1 < len(batches):
                # Deliberate admission attempt while the previous ready batch is queued.
                # Full capacity must produce real backpressure, not speculative logging.
                submit(i + 1, learner_busy=False)
            if not ready:
                raise RuntimeError("no accepted batch available for learner")
            item = ready.pop(0)
            emit("queue_dequeue", batch=i, queue_depth=len(ready))
            ledger.consume(item["sample_ids"])
            quota["learner"] += 1
            emit("learner_step_start", batch=i, sample_ids=item["sample_ids"],
                 consume_version=version, learner_in_use=quota["learner"])
            if i + 1 < len(batches):
                submit(i + 1, learner_busy=True)
            train_start = now()
            loss, nonzero = update(learner, optimizer, tokenizer.pad_token_id, item["samples"])
            train_end = now()
            previous_version = version
            version += int(nonzero > 0)
            if version > previous_version:
                emit("version_publish", batch=i, parent_version=previous_version,
                     version=version, adapter_sha256=fingerprint(learner))
            steps = {int(optimizer.state[p]["step"].item()) for p in params if p in optimizer.state}
            if version and (steps != {version} or len(optimizer.state) != len(params)):
                raise RuntimeError("optimizer state did not survive the batch boundary")
            quota["learner"] -= 1
            emit("learner_step_finish", batch=i, optimizer_step=version,
                 nonzero_adv=nonzero, learner_in_use=quota["learner"])
            item.update(update_start=train_start - begin, update_end=train_end - begin,
                        loss=loss, nonzero_adv=nonzero, optimizer_step=version)
            collect()
            samples = item["samples"]
            item.update(
                sampling_score=sum(s["reward"] for s in samples) / len(samples),
                zero_reward_groups=sum(all(s["reward"] == 0 for s in samples[j:j + GROUP_SIZE])
                                       for j in range(0, len(samples), GROUP_SIZE)),
                one_reward_groups=sum(all(s["reward"] == 1 for s in samples[j:j + GROUP_SIZE])
                                      for j in range(0, len(samples), GROUP_SIZE)),
                truncated=sum(s["truncated"] for s in samples),
                accounting=accounting(),
            )
            item.pop("future", None)
            records.append(item)
            if (i + 1) % eval_every == 0:
                record_quality(i + 1)
    if quality[-1]["batch"] != len(batches):
        record_quality(len(batches))
    terminal = accounting()
    if ready or pending is not None or active_leases or any(quota.values()) or terminal["pending"]:
        raise RuntimeError("terminal resources or samples remain pending")
    if terminal["ready"]:
        raise RuntimeError("terminal ready queue is not empty")
    wall = now() - begin
    final = fingerprint(learner)
    if quality[-1]["adapter"] != final:
        raise RuntimeError("quality fingerprint does not match final adapter")
    emit("terminal", **terminal)
    return dict(arm=arm, learner=str(learner.device), actors=sorted(str(a.device) for a in actors.values()),
                initial=initial, final=final, load_ms=load_ms, train_window_ms=wall,
                eval_before=quality[0]["score"], eval_after=quality[-1]["score"],
                eval_every=eval_every, quality=quality, sync_ms=sync_ms,
                queue_capacity=queue_capacity, rollout_limit=rollout_limit,
                learner_limit=learner_limit, max_staleness=max_staleness,
                batches=records, events=events, terminal=terminal)


def summarize(run):
    terminal = run["terminal"]
    return dict(samples=terminal["generated"], accepted=terminal["accepted"],
                discarded=terminal["discarded"], consumed=terminal["consumed"],
                steps=run["batches"][-1]["optimizer_step"],
                max_lag=max(row["lag"] for row in run["batches"]),
                backpressure=sum(e["kind"] == "backpressure" for e in run["events"]),
                dynamic_cpu=sum(e["kind"] == "placement_decision" and e["arm"] == "dynamic"
                                and e["device"] == "cpu" and e["learner_busy"]
                                for e in run["events"]),
                update_ms=sum(r["update_end"] - r["update_start"] for r in run["batches"]))


def validate(data):
    if data.get("protocol") != PROTOCOL or data.get("arms") != ["static", "dynamic"]:
        raise ValueError("019 protocol or static/dynamic control mismatch")
    if [r["arm"] for r in data["runs"]] != data["run_order"]:
        raise ValueError("run order mismatch")
    if len({r["initial"] for r in data["runs"]}) != 1:
        raise ValueError("initial adapter mismatch")
    held = task.holdout_prompts("small_add", n=data["held"])
    train = task.train_prompts("small_add", n=data["batches"] * data["prompts"],
                               seed=data["seed"], exclude={(p["a"], p["b"]) for p in held})
    if held != data["evaluation"]:
        raise ValueError("fixed holdout mismatch")
    expected_total = data["batches"] * data["prompts"] * data["group"]
    for run in data["runs"]:
        if len(run["batches"]) != data["batches"]:
            raise ValueError("batch budget mismatch")
        consumed = []
        version = 0
        for i, row in enumerate(run["batches"]):
            samples = row["samples"]
            expected_ids = ["%s-b%03d-s%03d" % (run["arm"], i, j) for j in range(len(samples))]
            if [s["sample_id"] for s in samples] != expected_ids or row["sample_ids"] != expected_ids:
                raise ValueError("sample identity mismatch")
            if len(samples) != data["prompts"] * data["group"]:
                raise ValueError("sample budget mismatch")
            if row["sample_version"] > version or row["lag"] > run["max_staleness"]:
                raise ValueError("future or stale consumed sample")
            nonzero = 0
            for j in range(data["prompts"]):
                group = samples[j * data["group"]:(j + 1) * data["group"]]
                prompt = train[i * data["prompts"] + j]
                for sample in group:
                    if (sample["prompt_id"] != prompt["prompt_id"]
                            or sample["prompt"] != prompt["prompt"]
                            or sample["reward"] != task.reward(sample["completion"], prompt["answer"])["reward"]
                            or sample["sample_version"] != row["sample_version"]
                            or sample["rollout_device"] != row["device"]):
                        raise ValueError("sample, reward, version, or placement mismatch")
                    _validate_judged_sample(sample, prompt, data, "sample")
                if len({s["reward"] for s in group}) > 1:
                    nonzero += len(group)
            version += int(nonzero > 0)
            if nonzero != row["nonzero_adv"] or version != row["optimizer_step"]:
                raise ValueError("actual optimizer update mismatch")
            c = row["accounting"]
            if c["generated"] != c["accepted"] + c["discarded"] + c["pending"]:
                raise ValueError("per-batch sample conservation mismatch")
            consumed.extend(row["sample_ids"])
        terminal = run["terminal"]
        if (terminal["generated"] != expected_total or terminal["consumed"] != expected_total
                or terminal["accepted"] + terminal["discarded"] != expected_total
                or terminal["pending"] or terminal["ready"] or terminal["active_leases"]
                or terminal["rollout_in_use"] or terminal["learner_in_use"]):
            raise ValueError("terminal conservation or resource cleanup mismatch")
        if len(consumed) != len(set(consumed)):
            raise ValueError("duplicate sample consumption")
        decisions = [e for e in run["events"] if e["kind"] == "placement_decision"]
        if len(decisions) != data["batches"]:
            raise ValueError("missing placement decisions")
        for event, row in zip(decisions, run["batches"]):
            if event["batch"] != row["batch"] or event["device"] != row["device"]:
                raise ValueError("decision does not match actual rollout device")
            if run["arm"] == "static" and event["device"] != "cpu":
                raise ValueError("static control changed placement")
        if run["arm"] == "dynamic" and not any(
                e["device"] == "cpu" and e["learner_busy"] for e in decisions):
            raise ValueError("required real dynamic CPU trigger absent")
        if not any(e["kind"] == "backpressure" and e["reason"] == "ready_queue_full"
                   for e in run["events"]):
            raise ValueError("required real queue backpressure absent")
        if run["quality"][0]["score"] != run["eval_before"] or run["quality"][-1]["score"] != run["eval_after"]:
            raise ValueError("quality endpoint mismatch")
        for q in run["quality"]:
            if len(q["samples"]) != data["held"]:
                raise ValueError("quality sample count mismatch")
            for sample, prompt in zip(q["samples"], held):
                _validate_judged_sample(sample, prompt, data, "greedy")


def report(data):
    lines = ["# 019 动态放置与样本守恒", "",
             "本目录为本机 Qwen2-0.5B 真实模型运行，不是仿真。固定 seed %d、32 题留出集；每臂 %d 批 × %d 题 × %d 样本。"
             "静态臂固定 CPU rollout，动态臂根据 ready queue、learner busy 和 quota 选择 CPU/MPS；两臂 learner 均为 MPS，AdamW 持续存在。"
             % (data["seed"], data["batches"], data["prompts"], data["group"]), "",
             "| 组 | 生成 | 接受 | 丢弃 | 消费 | 实际 AdamW | 最大 lag | backpressure | 忙时动态 CPU 放置 | 留出质量前 → 后 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        s = summarize(run)
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %.5f → %.5f |" % (
            run["arm"], s["samples"], s["accepted"], s["discarded"], s["consumed"],
            s["steps"], s["max_lag"], s["backpressure"], s["dynamic_cpu"],
            run["eval_before"], run["eval_after"]))
    lines += ["", "## 逐批实际决策", "",
              "| 组 | 批 | 决策设备 | 决策理由 | 采样版本 | 接收时 lag | 非零优势样本 | 更新后版本 |",
              "|---|---:|---|---|---:|---:|---:|---:|"]
    for run in data["runs"]:
        decisions = [e for e in run["events"] if e["kind"] == "placement_decision"]
        for row, decision in zip(run["batches"], decisions):
            lines.append("| %s | %d | %s | %s | %d | %d | %d | %d |" % (
                run["arm"], row["batch"], row["device"], decision["reason"],
                row["sample_version"], row["lag"], row["nonzero_adv"], row["optimizer_step"]))
    lines += ["", "所有运行终态均为 pending=0、ready=0、active leases=0、rollout/learner 占用=0；完整样本、事件、版本、质量逐题 raw 和适配器摘要见 `raw/run.json`。"
              "本单元只验收动态调度与守恒；未实现租约过期、失败重派去重或检查点恢复。单次质量和耗时不构成优势证据。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen2-0.5B"))
    parser.add_argument("--out", type=Path, default=Path("reports/019-dynamic-rl"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=2)
    parser.add_argument("--held", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--queue-capacity", type=int, default=1)
    parser.add_argument("--rollout-quota", type=int, default=1)
    parser.add_argument("--learner-quota", type=int, default=1)
    parser.add_argument("--max-staleness", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        data = json.loads((args.out / "raw/run.json").read_text())
        validate(data)
        if (args.out / "summary.md").read_text() != report(data):
            raise ValueError("summary does not match raw records")
        print("019: dynamic decisions, samples, versions, quality, and terminal resources agree")
        return
    if (args.out / "raw/run.json").exists():
        parser.error("refusing to overwrite an existing run")
    if min(args.batches, args.prompts, args.held, args.eval_every) < 1:
        parser.error("batch, prompt, holdout, and evaluation counts must be positive")
    if args.batches * args.prompts + args.held > 441:
        parser.error("small_add unique-pair budget exceeded")

    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    held = task.holdout_prompts("small_add", n=args.held)
    train = task.train_prompts("small_add", n=args.batches * args.prompts, seed=args.seed,
                               exclude={(p["a"], p["b"]) for p in held})
    batches = [train[i:i + args.prompts] for i in range(0, len(train), args.prompts)]
    data = dict(protocol=PROTOCOL, seed=args.seed, holdout_seed=task.HOLDOUT_SEED,
                batches=args.batches, prompts=args.prompts, group=GROUP_SIZE,
                held=args.held, eval_every=args.eval_every, evaluation=held,
                arms=["static", "dynamic"], run_order=["static", "dynamic"],
                eos_token_id=tokenizer.eos_token_id, lr=LR, max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE, top_p=TOP_P, torch=torch.__version__,
                transformers=transformers.__version__, runs=[])
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    for arm in data["run_order"]:
        run = run_arm(arm, args.model_dir, tokenizer, batches, held, args.seed,
                      queue_capacity=args.queue_capacity, rollout_limit=args.rollout_quota,
                      learner_limit=args.learner_quota, max_staleness=args.max_staleness,
                      eval_every=args.eval_every)
        data["runs"].append(run)
        (raw / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(arm, summarize(run), "quality", run["eval_before"], "->", run["eval_after"], flush=True)
    validate(data)
    (args.out / "summary.md").write_text(report(data))


if __name__ == "__main__":
    main()
