"""019 S19-2 lease expiry, execution-boundary retry, and process recovery."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from rl import GROUP_SIZE, LR, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, task
from rl.dynamic import sample_lag
from rl.resident import (_validate_judged_sample, evaluate_detailed, fingerprint,
                         generate, load_model, now, sync_adapter, update)

PROTOCOL = "019-recovery-v1"


class BoundaryFault(RuntimeError):
    """Synthetic fault raised after real execution but before result publication."""


class AcknowledgementFault(RuntimeError):
    """Synthetic lost acknowledgement carrying the already-published result."""

    def __init__(self, item):
        super().__init__("result published but acknowledgement failed")
        self.item = item


class RecoveryLedger:
    """Attempt-level publication conservation with stable identity consumption."""

    def __init__(self):
        self.attempts = {}
        self.consumed_identities = set()
        self.duplicate_publications = 0

    def publish(self, attempt_id, sample_ids, outcome):
        if outcome not in ("accepted", "discarded_expired", "discarded_stale"):
            raise ValueError("unknown publication outcome")
        sample_ids = list(sample_ids)
        previous = self.attempts.get(attempt_id)
        if previous is not None:
            if previous["sample_ids"] != sample_ids or previous["outcome"] != outcome:
                raise ValueError("attempt replay changed identity or outcome")
            self.duplicate_publications += len(sample_ids)
            return False
        if outcome == "accepted":
            for other in self.attempts.values():
                if other["outcome"] in ("accepted", "consumed") and set(other["sample_ids"]) & set(sample_ids):
                    raise ValueError("stable sample identity accepted by two attempts")
        self.attempts[attempt_id] = dict(sample_ids=sample_ids, outcome=outcome)
        return True

    def consume(self, sample_ids):
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplicate identity in learner batch")
        accepted = {}
        for attempt in self.attempts.values():
            if attempt["outcome"] == "accepted":
                for sample_id in attempt["sample_ids"]:
                    accepted[sample_id] = attempt
        for sample_id in sample_ids:
            if sample_id in self.consumed_identities or sample_id not in accepted:
                raise ValueError("missing or duplicate sample consumption: %s" % sample_id)
        for sample_id in sample_ids:
            self.consumed_identities.add(sample_id)
            accepted[sample_id]["outcome"] = "consumed"

    def counts(self):
        states = {"accepted": 0, "consumed": 0, "discarded_expired": 0, "discarded_stale": 0}
        for attempt in self.attempts.values():
            states[attempt["outcome"]] += len(attempt["sample_ids"])
        accepted = states["accepted"] + states["consumed"]
        discarded = states["discarded_expired"] + states["discarded_stale"]
        generated = accepted + discarded
        return dict(generated=generated, accepted=accepted, discarded=discarded,
                    discarded_expired=states["discarded_expired"],
                    discarded_stale=states["discarded_stale"], pending=0,
                    ready=states["accepted"], consumed=states["consumed"],
                    duplicate_publications=self.duplicate_publications)

    def to_dict(self):
        return dict(attempts=self.attempts, consumed_identities=sorted(self.consumed_identities),
                    duplicate_publications=self.duplicate_publications)

    @classmethod
    def from_dict(cls, data):
        ledger = cls()
        ledger.attempts = {key: dict(value) for key, value in data["attempts"].items()}
        ledger.consumed_identities = set(data["consumed_identities"])
        ledger.duplicate_publications = int(data["duplicate_publications"])
        return ledger


def injected_fault(arm, batch, attempt):
    if arm != "recovered" or attempt != 0:
        return None
    return {0: "lease_ttl", 1: "before_publish", 2: "after_publish_unacked"}.get(batch)


class RecoveryRunner:
    def __init__(self, arm, path, tokenizer, batches, held, seed, *, max_staleness=1,
                 stop_after_two=False, checkpoint=None):
        import torch
        from rl import lora_torch

        self.arm = arm
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.batches = batches
        self.held = held
        self.seed = seed
        self.max_staleness = max_staleness
        self.stop_after_two = stop_after_two
        self.start_wall_ms = int(time.time() * 1000)
        self.resume_info = None
        load_start = now()
        self.learner = load_model(path, "mps", seed)
        self.actor = load_model(path, "cpu", seed)
        self.params = lora_torch.lora_parameters(self.learner)
        self.optimizer = torch.optim.AdamW(self.params, lr=LR, weight_decay=0.)
        self.quota = {"rollout": 0, "learner": 0}
        self.active_lease = None
        self.begin = now()
        if checkpoint is None:
            self.version = 0
            self.ledger = RecoveryLedger()
            self.events = []
            self.records = []
            self.publications = []
            self.quality = []
            self.ready = []
            self.next_batch = 0
            self.lease_counter = 0
            self.executed_samples = 0
            self.unpublished_samples = 0
            self.prior_train_ms = 0.
            self.initial = fingerprint(self.learner)
            if fingerprint(self.actor) != self.initial:
                raise RuntimeError("initial actor adapter mismatch")
            self.load_ms = now() - load_start
            self.record_quality(0)
            self.begin = now()
            self.emit("process_start", pid=os.getpid(), arm=arm)
        else:
            self.version = checkpoint["version"]
            self.ledger = RecoveryLedger.from_dict(checkpoint["ledger"])
            self.events = checkpoint["events"]
            self.records = checkpoint["records"]
            self.publications = checkpoint["publications"]
            self.quality = checkpoint["quality"]
            self.ready = checkpoint["ready"]
            self.next_batch = checkpoint["next_batch"]
            self.lease_counter = checkpoint["lease_counter"]
            self.executed_samples = checkpoint["executed_samples"]
            self.unpublished_samples = checkpoint["unpublished_samples"]
            self.prior_train_ms = checkpoint["train_window_ms"]
            self.initial = checkpoint["initial"]
            with torch.no_grad():
                for name, value in checkpoint["adapter"].items():
                    self.learner.get_parameter(name).copy_(value.to(self.learner.device))
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if fingerprint(self.learner) != checkpoint["adapter_sha256"]:
                raise RuntimeError("checkpoint adapter fingerprint mismatch")
            steps = {int(self.optimizer.state[p]["step"].item())
                     for p in self.params if p in self.optimizer.state}
            if self.version and steps != {self.version}:
                raise RuntimeError("checkpoint optimizer/version mismatch")
            sync_adapter(self.learner, self.actor)
            self.load_ms = now() - load_start
            self.resume_info = dict(
                checkpoint_pid=checkpoint["pid"], resume_pid=os.getpid(),
                checkpoint_wall_ms=checkpoint["checkpoint_wall_ms"],
                resume_start_wall_ms=self.start_wall_ms,
                resume_ready_wall_ms=int(time.time() * 1000),
                recovery_window_ms=int(time.time() * 1000) - checkpoint["checkpoint_wall_ms"],
                resume_load_ms=self.load_ms,
                restored_ready_batches=[item["batch"] for item in self.ready],
            )
            self.emit("process_resume", pid=os.getpid(),
                      version=self.version, next_batch=self.next_batch,
                      optimizer_steps=sorted(steps), **self.resume_info)
            for item in self.ready:
                self.emit("ready_queue_restore", batch=item["batch"],
                          sample_ids=item["sample_ids"], attempt_id=item["attempt_id"])
        self.checkpoint_wall_ms = None

    def emit(self, kind, **fields):
        event = dict(seq=len(self.events), kind=kind, observed_ms=now() - self.begin,
                     wall_ms=int(time.time() * 1000))
        event.update(fields)
        self.events.append(event)

    def sample_ids(self, batch):
        return ["%s-b%03d-s%03d" % (self.arm, batch, i)
                for i in range(len(self.batches[batch]) * GROUP_SIZE)]

    def accounting(self):
        result = self.ledger.counts()
        result.update(active_leases=int(self.active_lease is not None),
                      rollout_in_use=self.quota["rollout"],
                      learner_in_use=self.quota["learner"],
                      executed=self.executed_samples, unpublished=self.unpublished_samples,
                      duplicate_consumption=0)
        return result

    def record_quality(self, batch):
        measured = evaluate_detailed(self.learner, self.tokenizer, self.held)
        self.quality.append(dict(
            batch=batch, optimizer_step=self.version, sample_version=self.version,
            adapter=self.initial if batch == 0 else fingerprint(self.learner),
            score=measured["score"], samples=measured["samples"], decode="greedy",
            observed_ms=None if batch == 0 else now() - self.begin,
        ))

    def release_lease(self, lease_id, reason):
        if self.active_lease != lease_id:
            raise RuntimeError("lease ownership mismatch")
        self.quota["rollout"] -= 1
        self.active_lease = None
        self.emit("lease_release", lease_id=lease_id, reason=reason,
                  rollout_in_use=self.quota["rollout"])

    def execute_attempt(self, batch, attempt):
        fault = injected_fault(self.arm, batch, attempt)
        ttl_ms = 1 if fault == "lease_ttl" else 60000
        self.lease_counter += 1
        lease_id = "%s-lease-%04d" % (self.arm, self.lease_counter)
        attempt_id = "%s-b%03d-a%03d" % (self.arm, batch, attempt)
        sample_ids = self.sample_ids(batch)
        self.active_lease = lease_id
        self.quota["rollout"] += 1
        self.emit("lease_grant", batch=batch, attempt=attempt, attempt_id=attempt_id,
                  lease_id=lease_id, ttl_ms=ttl_ms, sample_version=self.version,
                  sample_ids=sample_ids, rollout_in_use=self.quota["rollout"])
        started = now()
        samples, rollout_start, rollout_end = generate(
            self.actor, self.tokenizer, self.batches[batch],
            self.seed + 1000 * (batch + 1) + attempt,
        )
        elapsed_ms = now() - started
        self.executed_samples += len(samples)
        self.emit("execution_finish", batch=batch, attempt_id=attempt_id,
                  lease_id=lease_id, elapsed_ms=elapsed_ms, executed=len(samples))
        if fault == "before_publish":
            self.unpublished_samples += len(samples)
            self.emit("execution_fault", classification="synthetic_injected_real_exception",
                      boundary="before_publish", batch=batch, attempt_id=attempt_id,
                      lease_id=lease_id, unpublished=len(samples))
            self.release_lease(lease_id, "before_publish_fault")
            raise BoundaryFault("real generation completed; publication boundary failed")
        for sample, sample_id in zip(samples, sample_ids):
            sample.update(sample_id=sample_id, attempt_id=attempt_id, lease_id=lease_id,
                          sample_version=self.version, rollout_device="cpu")
        item = dict(batch=batch, attempt=attempt, attempt_id=attempt_id, lease_id=lease_id,
                    device="cpu", sample_version=self.version, sample_ids=sample_ids,
                    samples=samples, rollout_start=rollout_start - self.begin,
                    rollout_end=rollout_end - self.begin, elapsed_ms=elapsed_ms)
        if elapsed_ms > ttl_ms:
            published = self.ledger.publish(attempt_id, sample_ids, "discarded_expired")
            if not published:
                raise RuntimeError("unexpected expired-attempt replay")
            item["outcome"] = "discarded_expired"
            self.publications.append(item)
            self.emit("lease_expire", classification="real_monotonic_ttl_expiry",
                      batch=batch, attempt_id=attempt_id, lease_id=lease_id,
                      ttl_ms=ttl_ms, elapsed_ms=elapsed_ms, discarded=len(samples))
            self.release_lease(lease_id, "ttl_expired")
            return "retry", item
        lag = sample_lag(item["sample_version"], self.version)
        outcome = "accepted" if lag <= self.max_staleness else "discarded_stale"
        published = self.ledger.publish(attempt_id, sample_ids, outcome)
        if not published:
            raise RuntimeError("first publication was treated as replay")
        item.update(outcome=outcome, lag=lag)
        self.publications.append(item)
        self.release_lease(lease_id, "result_published")
        if outcome == "accepted":
            self.ready.append(item)
            self.emit("sample_accept", batch=batch, attempt_id=attempt_id,
                      sample_ids=sample_ids, sample_version=self.version, lag=lag,
                      queue_depth=len(self.ready))
        else:
            self.emit("sample_discard_stale", batch=batch, attempt_id=attempt_id,
                      sample_ids=sample_ids, lag=lag)
        if fault == "after_publish_unacked":
            self.emit("acknowledgement_fault", classification="synthetic_injected_real_exception",
                      boundary="after_publish_before_ack", batch=batch,
                      attempt_id=attempt_id, lease_id=lease_id)
            raise AcknowledgementFault(item)
        return "accepted", item

    def ensure_ready(self, batch):
        attempt = 0
        while not self.ready:
            attempt_id = "%s-b%03d-a%03d" % (self.arm, batch, attempt)
            try:
                status, _ = self.execute_attempt(batch, attempt)
            except BoundaryFault:
                self.emit("reassign", cause="before_publish", batch=batch,
                          from_attempt_id=attempt_id,
                          to_attempt_id="%s-b%03d-a%03d" % (self.arm, batch, attempt + 1),
                          sample_ids=self.sample_ids(batch))
            except AcknowledgementFault as exc:
                item = exc.item
                duplicate = not self.ledger.publish(item["attempt_id"], item["sample_ids"], "accepted")
                if not duplicate:
                    raise RuntimeError("ack replay was not deduplicated")
                self.emit("result_replay", classification="synthetic_unacked_replay",
                          batch=batch, attempt_id=item["attempt_id"],
                          sample_ids=item["sample_ids"], duplicate_publications=len(item["sample_ids"]),
                          regenerated=False)
                self.emit("result_acknowledged", batch=batch, attempt_id=item["attempt_id"])
                return
            else:
                if status == "retry":
                    self.emit("reassign", cause="lease_ttl", batch=batch,
                              from_attempt_id=attempt_id,
                              to_attempt_id="%s-b%03d-a%03d" % (self.arm, batch, attempt + 1),
                              sample_ids=self.sample_ids(batch))
            attempt += 1
            if attempt > 4:
                raise RuntimeError("retry budget exceeded")

    def checkpoint(self, path):
        from rl import lora_torch

        self.emit("checkpoint_save", pid=os.getpid(), next_batch=self.next_batch,
                  version=self.version,
                  ready_batches=[item["batch"] for item in self.ready],
                  adapter_sha256=fingerprint(self.learner))
        wall_ms = int(time.time() * 1000)
        state = dict(
            protocol=PROTOCOL, pid=os.getpid(), checkpoint_wall_ms=wall_ms,
            seed=self.seed, arm=self.arm, initial=self.initial,
            adapter=lora_torch.lora_state_dict(self.learner),
            adapter_sha256=fingerprint(self.learner), optimizer=self.optimizer.state_dict(),
            version=self.version, ledger=self.ledger.to_dict(), events=self.events,
            records=self.records, publications=self.publications, quality=self.quality,
            ready=self.ready, next_batch=self.next_batch, lease_counter=self.lease_counter,
            executed_samples=self.executed_samples, unpublished_samples=self.unpublished_samples,
            train_window_ms=self.prior_train_ms + now() - self.begin,
            active_lease=self.active_lease, quota=self.quota,
        )
        if self.active_lease is not None or any(self.quota.values()):
            raise RuntimeError("cannot checkpoint with occupied execution resources")
        temporary = path.with_suffix(".tmp")
        torch_save = __import__("torch").save
        torch_save(state, temporary)
        os.replace(temporary, path)
        self.checkpoint_wall_ms = wall_ms

    def train(self, checkpoint_path=None):
        if self.next_batch == 0:
            self.ensure_ready(0)
        stopped = False
        while self.next_batch < len(self.batches):
            if not self.ready:
                self.ensure_ready(self.next_batch)
            item = self.ready.pop(0)
            if item["batch"] != self.next_batch:
                raise RuntimeError("ready queue batch order mismatch")
            self.ledger.consume(item["sample_ids"])
            self.quota["learner"] += 1
            self.emit("learner_step_start", batch=self.next_batch,
                      attempt_id=item["attempt_id"], sample_ids=item["sample_ids"],
                      consume_version=self.version, learner_in_use=self.quota["learner"])
            train_start = now()
            loss, nonzero = update(self.learner, self.optimizer, self.tokenizer.pad_token_id,
                                   item["samples"])
            train_end = now()
            previous_version = self.version
            self.version += int(nonzero > 0)
            if self.version > previous_version:
                self.emit("version_publish", batch=self.next_batch,
                          parent_version=previous_version, version=self.version,
                          adapter_sha256=fingerprint(self.learner))
            steps = {int(self.optimizer.state[p]["step"].item())
                     for p in self.params if p in self.optimizer.state}
            if self.version and (steps != {self.version} or len(self.optimizer.state) != len(self.params)):
                raise RuntimeError("optimizer state did not survive batch/resume boundary")
            self.quota["learner"] -= 1
            self.emit("learner_step_finish", batch=self.next_batch,
                      optimizer_step=self.version, nonzero_adv=nonzero,
                      learner_in_use=self.quota["learner"])
            item = dict(item)
            item.update(loss=loss, nonzero_adv=nonzero, optimizer_step=self.version,
                        update_start=train_start - self.begin, update_end=train_end - self.begin,
                        accounting=self.accounting())
            self.records.append(item)
            self.next_batch += 1
            sync_adapter(self.learner, self.actor)
            if self.next_batch < len(self.batches):
                self.ensure_ready(self.next_batch)
            if self.next_batch % 4 == 0 or self.next_batch == len(self.batches):
                self.record_quality(self.next_batch)
            if checkpoint_path is not None:
                self.checkpoint(checkpoint_path)
            if self.stop_after_two and self.next_batch == 2:
                stopped = True
                break
        return self.snapshot(stopped)

    def snapshot(self, stopped=False):
        complete = not stopped and self.next_batch == len(self.batches)
        terminal = self.accounting()
        if complete and (self.ready or terminal["ready"] or terminal["active_leases"]
                         or terminal["rollout_in_use"] or terminal["learner_in_use"]
                         or terminal["pending"]):
            raise RuntimeError("terminal resources or samples remain")
        final = fingerprint(self.learner)
        if complete:
            if not self.quality or self.quality[-1]["adapter"] != final:
                raise RuntimeError("final quality adapter mismatch")
            self.emit("terminal", **terminal)
        return dict(
            arm=self.arm, status="checkpoint_stopped" if stopped else "complete",
            initial=self.initial, final=final, learner=str(self.learner.device),
            rollout=str(self.actor.device), load_ms=self.load_ms,
            train_window_ms=self.prior_train_ms + now() - self.begin,
            eval_before=self.quality[0]["score"],
            eval_after=self.quality[-1]["score"] if complete else None,
            quality=self.quality, batches=self.records, publications=self.publications,
            events=self.events, next_batch=self.next_batch,
            ready_batches=[item["batch"] for item in self.ready],
            terminal=terminal, resume=self.resume_info,
            checkpoint_wall_ms=self.checkpoint_wall_ms,
        )


def summarize(run):
    c = run["terminal"]
    return dict(executed=c["executed"], generated=c["generated"], accepted=c["accepted"],
                discarded=c["discarded"], unpublished=c["unpublished"],
                consumed=c["consumed"], duplicate_publications=c["duplicate_publications"],
                steps=run["batches"][-1]["optimizer_step"] if run["batches"] else 0,
                reassign=sum(e["kind"] == "reassign" for e in run["events"]),
                replay=sum(e["kind"] == "result_replay" for e in run["events"]))


def validate(data):
    if data.get("protocol") != PROTOCOL or [r["arm"] for r in data["runs"]] != ["control", "recovered"]:
        raise ValueError("recovery protocol or control mismatch")
    control, recovered = data["runs"]
    if control["initial"] != recovered["initial"]:
        raise ValueError("control/recovery initial adapter mismatch")
    held = task.holdout_prompts("small_add", n=data["held"])
    train = task.train_prompts("small_add", n=data["batches"] * data["prompts"],
                               seed=data["seed"], exclude={(p["a"], p["b"]) for p in held})
    if held != data["evaluation"]:
        raise ValueError("fixed holdout mismatch")
    expected = data["batches"] * data["prompts"] * data["group"]
    for run in data["runs"]:
        if len(run["batches"]) != data["batches"] or run["status"] != "complete":
            raise ValueError("run did not complete its budget")
        consumed = []
        version = 0
        for i, row in enumerate(run["batches"]):
            expected_ids = ["%s-b%03d-s%03d" % (run["arm"], i, j)
                            for j in range(data["prompts"] * data["group"])]
            if row["batch"] != i or row["sample_ids"] != expected_ids:
                raise ValueError("stable sample identity mismatch")
            if [s["sample_id"] for s in row["samples"]] != expected_ids:
                raise ValueError("consumed sample identities mismatch")
            nonzero = 0
            for j in range(data["prompts"]):
                group = row["samples"][j * data["group"]:(j + 1) * data["group"]]
                prompt = train[i * data["prompts"] + j]
                for sample in group:
                    if (sample["prompt_id"] != prompt["prompt_id"]
                            or sample["reward"] != task.reward(sample["completion"], prompt["answer"])["reward"]
                            or sample["attempt_id"] != row["attempt_id"]):
                        raise ValueError("sample reward or attempt mismatch")
                    _validate_judged_sample(sample, prompt, data, "sample")
                if len({s["reward"] for s in group}) > 1:
                    nonzero += len(group)
            version += int(nonzero > 0)
            if row["nonzero_adv"] != nonzero or row["optimizer_step"] != version:
                raise ValueError("actual optimizer update mismatch")
            consumed.extend(row["sample_ids"])
        if len(consumed) != expected or len(set(consumed)) != expected:
            raise ValueError("lost or duplicate consumed identity")
        c = run["terminal"]
        if (c["generated"] != c["accepted"] + c["discarded"] + c["pending"]
                or c["consumed"] != expected or c["pending"] or c["ready"]
                or c["active_leases"] or c["rollout_in_use"] or c["learner_in_use"]
                or c["duplicate_consumption"]):
            raise ValueError("terminal conservation or resource mismatch")
        for q in run["quality"]:
            for sample, prompt in zip(q["samples"], held):
                _validate_judged_sample(sample, prompt, data, "greedy")
    c = control["terminal"]
    if (c["executed"], c["generated"], c["accepted"], c["discarded"], c["unpublished"],
        c["duplicate_publications"]) != (expected, expected, expected, 0, 0, 0):
        raise ValueError("uninterrupted control accounting mismatch")
    c = recovered["terminal"]
    actual = (c["executed"], c["generated"], c["accepted"], c["discarded_expired"],
              c["unpublished"], c["duplicate_publications"])
    if actual != (48, 40, 32, 8, 8, 8):
        raise ValueError("recovery attempt/replay accounting mismatch: %r" % (actual,))
    kinds = recovered["events"]
    expiry = [e for e in kinds if e["kind"] == "lease_expire"]
    if len(expiry) != 1 or not expiry[0]["elapsed_ms"] > expiry[0]["ttl_ms"]:
        raise ValueError("real TTL expiration evidence absent")
    if sum(e["kind"] == "execution_fault" and e["boundary"] == "before_publish" for e in kinds) != 1:
        raise ValueError("before-publication exception evidence absent")
    if sum(e["kind"] == "acknowledgement_fault" for e in kinds) != 1:
        raise ValueError("unacknowledged publication exception absent")
    if sum(e["kind"] == "reassign" for e in kinds) != 2:
        raise ValueError("expected two reassignments")
    replay = [e for e in kinds if e["kind"] == "result_replay"]
    if len(replay) != 1 or replay[0]["regenerated"]:
        raise ValueError("unacknowledged result was not replayed without regeneration")
    resume = recovered["resume"]
    if not resume or resume["checkpoint_pid"] == resume["resume_pid"]:
        raise ValueError("independent process resume not demonstrated")
    if resume["restored_ready_batches"] != [2]:
        raise ValueError("nonempty ready queue was not restored")
    if not any(e["kind"] == "ready_queue_restore" and e["batch"] == 2 for e in kinds):
        raise ValueError("ready queue restore event absent")
    resumed_record = recovered["batches"][2]
    if resumed_record["attempt"] != 0:
        raise ValueError("ready batch was regenerated instead of restored")


def report(data):
    lines = ["# 019 S19-2 故障重派与进程恢复", "",
             "本目录为本机真实模型执行；TTL 到期由真实单调时钟判定，两个执行边界故障为预注册的合成注入并真实抛出 Python 异常，进程恢复由独立 `--resume` 命令完成。不将这些注入称为硬件故障。", "",
             "| 组 | 实际执行 | 唯一发布 generated | 接受 | 丢弃 | 发布前未发布 | 消费身份 | 重复发布 | 重派 | 重放 | AdamW | 留出质量前 → 后 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        s = summarize(run)
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d | %.5f → %.5f |" % (
            run["arm"], s["executed"], s["generated"], s["accepted"], s["discarded"],
            s["unpublished"], s["consumed"], s["duplicate_publications"], s["reassign"],
            s["replay"], s["steps"], run["eval_before"], run["eval_after"]))
    resume = data["runs"][1]["resume"]
    lines += ["", "恢复进程 PID %d → %d；checkpoint 后 ready batch 2 被直接恢复消费，没有重新生成。"
              "checkpoint→恢复就绪窗口 %d ms，其中新进程模型与 checkpoint 加载 %.1f ms。"
              "该窗口包含两个命令之间的外部间隔，不是性能指标。" % (
                  resume["checkpoint_pid"], resume["resume_pid"],
                  resume["recovery_window_ms"], resume["resume_load_ms"]), "",
              "恢复臂 48 个实际执行样本 = 32 个接受 + 8 个 TTL 丢弃 + 8 个发布前未发布；唯一发布守恒为 40=32+8+0。"
              "批 2 的 8 个结果在 ack 丢失后重放，duplicate_publications=8，但 consumed 仍为 32 个唯一身份，duplicate_consumption=0、lost=0。"
              "两臂终态 lease、queue、rollout/learner 占用均清空。完整事件、样本、版本、质量和 checkpoint 元数据见 raw；恢复成功不构成性能优势。", ""]
    return "\n".join(lines)


def metadata(args, tokenizer):
    held = task.holdout_prompts("small_add", n=args.held)
    train = task.train_prompts("small_add", n=args.batches * args.prompts, seed=args.seed,
                               exclude={(p["a"], p["b"]) for p in held})
    batches = [train[i:i + args.prompts] for i in range(0, len(train), args.prompts)]
    data = dict(protocol=PROTOCOL, seed=args.seed, holdout_seed=task.HOLDOUT_SEED,
                batches=args.batches, prompts=args.prompts, group=GROUP_SIZE,
                held=args.held, evaluation=held, eos_token_id=tokenizer.eos_token_id,
                lr=LR, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P)
    return data, batches, held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--recover", action="store_true", help="run through injected faults, checkpoint after two batches, then exit")
    mode.add_argument("--resume", action="store_true", help="resume in this independent Python process")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen2-0.5B"))
    parser.add_argument("--out", type=Path, default=Path("reports/019-dynamic-rl/s19-2"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=2)
    parser.add_argument("--held", type=int, default=32)
    args = parser.parse_args()
    raw = args.out / "raw"
    if args.check:
        data = json.loads((raw / "run.json").read_text())
        validate(data)
        if (args.out / "summary.md").read_text() != report(data):
            raise ValueError("summary does not match recovery raw")
        print("019 recovery: TTL, retries, replay, process resume, samples, optimizer, and quality agree")
        return
    if (args.batches, args.prompts, args.held) != (4, 2, 32):
        parser.error("S19-2 is preregistered for exactly 4 batches, 2 prompts, and 32 held-out prompts")
    raw.mkdir(parents=True, exist_ok=True)
    if args.control and (raw / "control.json").exists():
        parser.error("refusing to overwrite control")
    if args.recover and (raw / "checkpoint.pt").exists():
        parser.error("refusing to overwrite recovery checkpoint")
    if args.resume and not (raw / "checkpoint.pt").exists():
        parser.error("checkpoint is missing")

    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    data, batches, held = metadata(args, tokenizer)
    if args.control:
        run = RecoveryRunner("control", args.model_dir, tokenizer, batches, held, args.seed).train()
        (raw / "control.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        print("control", summarize(run), "quality", run["eval_before"], "->", run["eval_after"])
        return
    if args.recover:
        runner = RecoveryRunner("recovered", args.model_dir, tokenizer, batches, held, args.seed,
                                stop_after_two=True)
        run = runner.train(raw / "checkpoint.pt")
        (raw / "recovery-partial.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        print("RECOVERY_STOPPED", "pid", os.getpid(), "next_batch", run["next_batch"],
              "ready_batches", run["ready_batches"], "checkpoint", raw / "checkpoint.pt")
        return
    checkpoint = torch.load(raw / "checkpoint.pt", map_location="cpu", weights_only=False)
    runner = RecoveryRunner("recovered", args.model_dir, tokenizer, batches, held, args.seed,
                            checkpoint=checkpoint)
    recovered = runner.train(raw / "checkpoint.pt")
    control = json.loads((raw / "control.json").read_text())
    data["runs"] = [control, recovered]
    (raw / "recovery.json").write_text(json.dumps(recovered, indent=2, allow_nan=False) + "\n")
    (raw / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    validate(data)
    (args.out / "summary.md").write_text(report(data))
    print("recovered", summarize(recovered), "quality", recovered["eval_before"], "->", recovered["eval_after"],
          "resume", recovered["resume"])


if __name__ == "__main__":
    main()
