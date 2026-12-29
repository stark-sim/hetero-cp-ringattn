"""020 S20-2 persistent-online controller and independent RL process recovery."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from experiments.bench.resident import exact_input
from experiments.bench.shared_pool import PoolState, clock_ms, distribution
from rl import GROUP_SIZE, task
from rl.shared_pool import CacheRegistry, decode_online, memory_snapshot, model_summary
from rl.shared_pool_recovery import PROTOCOL, wall_ms


def online_eof_injected(arm, task_id, attempt):
    return arm == "recovered" and task_id == "burst-1" and attempt == 0


class OnlineTrace:
    """One persistent online instance; failures retry after a real MPS release."""

    def __init__(self, arm, model, tokenizer, trace, registry):
        self.arm = arm
        self.model = model
        self.tokenizer = tokenizer
        self.trace = trace
        self.registry = registry
        self.begin = clock_ms()
        self.wall_begin = wall_ms()
        self.events = []
        self.event_lock = threading.Lock()
        self.requests = []
        self.attempts = []
        self.memory = []
        self.errors = []
        self.state = PoolState(len(trace), self.elapsed, self.emit)
        self.tokenizer_lock = threading.Lock()

    def elapsed(self):
        return clock_ms() - self.begin

    def emit(self, kind, **fields):
        with self.event_lock:
            event = dict(seq=len(self.events), kind=kind, at_ms=self.elapsed(), wall_ms=wall_ms(),
                         pid=os.getpid(), source="online")
            event.update(fields)
            self.events.append(event)

    def memory_point(self, label):
        self.memory.append(dict(label=label, at_ms=self.elapsed(), wall_ms=wall_ms(),
                                **self.state.terminal(), **memory_snapshot(self.registry)))

    def arrivals(self):
        try:
            for spec in self.trace:
                delay = (spec["arrival_ms"] - self.elapsed()) / 1000.
                if delay > 0:
                    time.sleep(delay)
                self.state.arrive(spec)
        except BaseException as exc:
            self.errors.append(exc)
            self.state.fail(exc)

    def mark_retry(self, task_id, attempt_id):
        with self.state.condition:
            self.state.active[task_id]["status"] = "retry_waiting_mps"
            self.state.version += 1
            self.emit("online_retry", task_id=task_id, attempt_id=attempt_id,
                      same_instance=id(self.model), same_slot="mps")
            self.state.condition.notify_all()

    def online_loop(self):
        try:
            while True:
                entry = self.state.next_online()
                if entry is None:
                    return
                task_id = entry["task_id"]
                attempt_rows = []
                for attempt in range(2):
                    attempt_id = "%s-a%03d" % (task_id, attempt)
                    lease = self.state.acquire_mps(task_id, "online")
                    result = decode_online(self.model, self.tokenizer, entry["input_ids"],
                                           entry["output_tokens"], self.registry, attempt_id,
                                           self.tokenizer_lock)
                    row = dict(task_id=task_id, attempt=attempt, attempt_id=attempt_id,
                               device="mps", online_instance_id=id(self.model), pid=os.getpid(),
                               configured_arrival_ms=entry["arrival_ms"],
                               arrival_ms=entry["actual_arrival_ms"], slo_ttft_ms=entry["slo_ttft_ms"],
                               admission_ms=lease["grant_ms"], mps_wait_ms=lease["wait_ms"],
                               start_ms=result["started"] - self.begin,
                               first_token_ms=result["first"] - self.begin,
                               finish_ms=result["ended"] - self.begin,
                               wall_start=self.wall_begin + result["started"] - self.begin,
                               wall_finish=self.wall_begin + result["ended"] - self.begin,
                               output_ids=result["tokens"], output_text=result["text"], kv=result["kv"])
                    row["ttft_ms"] = row["first_token_ms"] - row["configured_arrival_ms"]
                    row["reference_match"] = result["tokens"] == entry["reference_output_ids"]
                    if online_eof_injected(self.arm, task_id, attempt):
                        try:
                            raise EOFError("synthetic EOF after real decode before client publication")
                        except EOFError as exc:
                            row.update(status="failed", error=type(exc).__name__, message=str(exc),
                                       published=False, slo_met=False)
                            attempt_rows.append(row)
                            self.attempts.append(row)
                            self.emit("online_fault", classification="synthetic_trigger_real_eof",
                                      boundary="after_decode_before_client_publish", task_id=task_id,
                                      attempt_id=attempt_id, error=type(exc).__name__,
                                      unpublished_output_ids=row["output_ids"],
                                      reference_match=row["reference_match"])
                            self.state.release_mps(lease)
                            row["released_ms"] = self.elapsed()
                            self.emit("online_attempt_release", task_id=task_id,
                                      attempt_id=attempt_id, reason="eof", device="mps")
                            self.mark_retry(task_id, attempt_id)
                            continue
                    row.update(status="finished", published=True,
                               slo_met=row["ttft_ms"] <= row["slo_ttft_ms"])
                    row["slo_violated"] = not row["slo_met"]
                    attempt_rows.append(row)
                    self.attempts.append(row)
                    self.state.release_mps(lease)
                    row["released_ms"] = self.elapsed()
                    self.state.finish_online(task_id)
                    final = dict(row)
                    final["attempt_history"] = [dict(r) for r in attempt_rows]
                    final["failed_attempts"] = sum(r["status"] == "failed" for r in attempt_rows)
                    self.requests.append(final)
                    self.emit("online_finish", task_id=task_id, attempt_id=attempt_id,
                              ttft_ms=row["ttft_ms"], slo_met=row["slo_met"],
                              output_ids=row["output_ids"], reference_match=row["reference_match"])
                    self.memory_point("online:" + task_id)
                    break
                else:
                    raise RuntimeError("online retry budget exceeded: %s" % task_id)
        except BaseException as exc:
            self.errors.append(exc)
            self.state.fail(exc)

    def start(self):
        self.threads = [threading.Thread(target=self.online_loop, name="online"),
                        threading.Thread(target=self.arrivals, name="arrivals")]
        for thread in self.threads:
            thread.start()

    def join(self):
        for thread in self.threads:
            thread.join()
        if self.errors:
            raise RuntimeError("online trace failed: %r" % self.errors)
        self.memory_point("terminal")
        return self.state.terminal()


def summarize_run(run):
    online = run["online"]
    rl = run["rl"]
    requests = online["requests"]
    window = run["preregistration"]["online_trace"]["observation_window_ms"]
    met = [r for r in requests if r["slo_met"] and r["finish_ms"] <= window]
    terminal = rl["terminal"]
    return dict(
        online_requests=len(requests), online_failed_attempts=sum(
            r["status"] == "failed" for r in online["attempts"]),
        slo_met=len(met), slo_violated=len(requests) - len(met),
        goodput_per_s=len(met) / (window / 1000.),
        ttft=distribution([r["ttft_ms"] for r in requests]),
        executed=terminal["executed"], generated=terminal["generated"],
        accepted=terminal["accepted"], consumed=terminal["consumed"],
        expired=terminal["discarded_expired"], unpublished=terminal["unpublished"],
        duplicate_publications=terminal["duplicate_publications"],
        preexecute_failures=terminal["preexecute_failures"],
        effective_samples=sum(b["nonzero_adv"] for b in rl["batches"]),
        adamw_steps=rl["batches"][-1]["optimizer_step"],
        eval_before=rl["eval_before"], eval_after=rl["eval_after"],
        resume_window_ms=(None if not rl.get("resume") else rl["resume"]["recovery_window_ms"]),
        resume_load_ms=(None if not rl.get("resume") else rl["resume"]["resume_load_ms"]),
        wall_ms=run["wall_ms"],
    )


def run_arm(arm, model_dir, tokenizer, trace, out):
    import torch
    from transformers import AutoModelForCausalLM

    raw = out / "raw"
    registry = CacheRegistry()
    online = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).to("mps").eval()
    online.requires_grad_(False)
    initial_model = model_summary(online)
    instance = dict(pid=os.getpid(), instance_id=id(online), initial=initial_model)
    references = {}
    for spec in trace:
        result = decode_online(online, tokenizer, spec["input_ids"], spec["output_tokens"],
                               registry, "reference:" + spec["task_id"])
        references[spec["task_id"]] = dict(output_ids=result["tokens"], text=result["text"],
                                           kv=result["kv"])
        spec["reference_output_ids"] = result["tokens"]
    driver = OnlineTrace(arm, online, tokenizer, trace, registry)
    driver.start()
    processes = []

    def launch(worker):
        log_path = raw / ("%s-%s.log" % (arm, worker))
        command = [sys.executable, "-B", "-m", "rl.shared_pool_recovery", "--worker", worker,
                   "--model-dir", str(model_dir), "--out", str(out)]
        started = wall_ms()
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=Path(__file__).resolve().parents[2])
        driver.emit("rl_process_start", worker=worker, worker_pid=process.pid,
                    command=command, log=str(log_path))
        code = process.wait()
        ended = wall_ms()
        record = dict(worker=worker, pid=process.pid, started_wall_ms=started,
                      exited_wall_ms=ended, exit_code=code, log=str(log_path))
        processes.append(record)
        driver.emit("rl_process_exit", worker=worker, worker_pid=process.pid, exit_code=code,
                    process_wall_ms=ended - started)
        if code:
            raise RuntimeError("RL worker %s exited %d; see %s" % (worker, code, log_path))

    launch("control" if arm == "control" else "recover")
    if arm == "recovered":
        launch("resume")
    terminal = driver.join()
    wall = driver.elapsed()
    rl_path = raw / ("control-rl.json" if arm == "control" else "recovered-rl.json")
    rl = json.loads(rl_path.read_text())
    partial = None
    if arm == "recovered":
        partial_path = raw / "recovery-partial-rl.json"
        partial_data = json.loads(partial_path.read_text())
        partial = dict(pid=partial_data["pid"], status=partial_data["status"],
                       next_batch=partial_data["next_batch"],
                       ready_batches=partial_data["ready_batches"],
                       checkpoint_wall_ms=partial_data["checkpoint_wall_ms"],
                       terminal=partial_data["terminal"])
    final_model = model_summary(online)
    if final_model["base_sha256"] != initial_model["base_sha256"]:
        raise RuntimeError("persistent online base weights changed")
    if terminal["online_pending"] or terminal["online_active"] or terminal["mps_owner"] \
            or terminal["mps_waiting_online"] or registry.active_count():
        raise RuntimeError("online terminal resources remain")
    run = dict(
        arm=arm, execution="measured_real_model_with_synthetic_fault_triggers",
        preregistration=json.loads((out / "preregistration.json").read_text()),
        online_instance=instance, online_final_model=final_model,
        online=dict(reference_outputs=references, requests=driver.requests,
                    attempts=driver.attempts, events=driver.events,
                    mps_intervals=driver.state.mps_intervals, terminal=terminal,
                    memory=driver.memory),
        rl=rl, checkpoint_partial=partial, processes=processes, wall_ms=wall,
    )
    if arm == "recovered":
        resume = rl["resume"]
        related = [e for e in driver.events
                   if resume["checkpoint_wall_ms"] <= e["wall_ms"] <= resume["resume_ready_wall_ms"]]
        run["online_recovery_continuity"] = dict(
            online_pid=os.getpid(), online_instance_id=id(online),
            events_during_recovery=related,
            active_online_requests=sum(e["kind"] == "online_finish" for e in related),
            post_resume_requests=[r["task_id"] for r in driver.requests
                                  if r["wall_finish"] >= resume["resume_ready_wall_ms"]],
            online_base_unchanged=final_model["base_sha256"] == initial_model["base_sha256"],
        )
    run["summary"] = summarize_run(run)
    # The driver owns the same model reference as the local variable; both must
    # be dropped before the cleanup snapshot can demonstrate actual release.
    driver.model = None
    del online
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    driver.memory.append(dict(label="post_cleanup", at_ms=driver.elapsed(), wall_ms=wall_ms(),
                              **memory_snapshot(registry)))
    return run


def _validate_rl(run, prereg):
    rl = run["rl"]
    arm = run["arm"]
    expected = prereg["training"]["unique_consumed_samples_per_run"]
    if len(rl["batches"]) != prereg["training"]["batches"] or rl["status"] != "complete":
        raise ValueError("RL run did not complete its budget")
    held = task.holdout_prompts("small_add", n=prereg["training"]["held_out_prompts"])
    train = task.train_prompts("small_add", n=prereg["training"]["batches"], seed=prereg["seed"],
                               exclude={(p["a"], p["b"]) for p in held})
    consumed = []
    version = 0
    for i, row in enumerate(rl["batches"]):
        ids = ["%s-b%03d-s%03d" % (arm, i, j) for j in range(GROUP_SIZE)]
        if row["batch"] != i or row["sample_ids"] != ids or row["sample_version"] != version:
            raise ValueError("stable sample identity/version mismatch")
        if [s["sample_id"] for s in row["samples"]] != ids:
            raise ValueError("consumed sample identities mismatch")
        for sample in row["samples"]:
            if (sample["prompt"] != train[i]["prompt"] or sample["attempt_id"] != row["attempt_id"]
                    or sample["reward"] != task.reward(sample["completion"], train[i]["answer"])["reward"]):
                raise ValueError("sample reward or attempt mismatch")
        nonzero = len(row["samples"]) if len({s["reward"] for s in row["samples"]}) > 1 else 0
        version += int(nonzero > 0)
        if row["nonzero_adv"] != nonzero or row["optimizer_step"] != version:
            raise ValueError("AdamW update mismatch")
        consumed.extend(ids)
    if len(consumed) != expected or len(set(consumed)) != expected:
        raise ValueError("lost or duplicate consumed identities")
    c = rl["terminal"]
    if (c["consumed"] != expected or c["pending"] or c["ready"] or c["active_leases"]
            or c["rollout_in_use"] or c["learner_in_use"] or c["duplicate_consumption"]):
        raise ValueError("RL terminal conservation mismatch")
    if len(rl["quality"]) != prereg["training"]["batches"] + 1:
        raise ValueError("per-batch quality missing")
    for q in rl["quality"]:
        if len(q["samples"]) != len(held) or not math.isclose(
                q["score"], sum(s["reward"] for s in q["samples"]) / len(held), abs_tol=1e-12):
            raise ValueError("held-out quality mismatch")
        for sample, prompt in zip(q["samples"], held):
            if sample["prompt"] != prompt["prompt"] or sample["decode"] != "greedy":
                raise ValueError("held-out prompt/decode mismatch")
    for name in rl["final_models"]:
        if rl["final_models"][name]["base_sha256"] != rl["initial_models"][name]["base_sha256"]:
            raise ValueError("RL base weights changed")
    if not rl["memory"] or rl["memory"][-1]["label"] != "post_cleanup":
        raise ValueError("RL post-cleanup memory missing")


def validate(data):
    if data.get("protocol") != PROTOCOL or [r["arm"] for r in data["runs"]] != ["control", "recovered"]:
        raise ValueError("recovery protocol or run order mismatch")
    prereg = data["preregistration"]
    control, recovered = data["runs"]
    if control["rl"]["initial"] != recovered["rl"]["initial"]:
        raise ValueError("initial adapter mismatch")
    if control["rl"]["final"] != recovered["rl"]["final"]:
        raise ValueError("CPU recovered adapter differs from uninterrupted control")
    for run in data["runs"]:
        online = run["online"]
        if len(online["requests"]) != len(prereg["online_trace"]["requests"]):
            raise ValueError("online request budget mismatch")
        for row in online["requests"]:
            reference = online["reference_outputs"][row["task_id"]]["output_ids"]
            if (row["status"] != "finished" or not row["published"]
                    or row["output_ids"] != reference or not row["reference_match"]
                    or not math.isclose(row["ttft_ms"],
                                        row["first_token_ms"] - row["configured_arrival_ms"], abs_tol=1e-7)
                    or not row["kv"]["released"]):
                raise ValueError("online output reference or timing mismatch")
        if run["online_final_model"]["base_sha256"] != run["online_instance"]["initial"]["base_sha256"]:
            raise ValueError("online base weights changed")
        if not online["memory"] or online["memory"][-1]["label"] != "post_cleanup":
            raise ValueError("online post-cleanup memory missing")
        active_current = [m["mps_current_allocated_bytes"] for m in online["memory"][:-1]
                          if m.get("mps_current_allocated_bytes") is not None]
        if not active_current or online["memory"][-1]["mps_current_allocated_bytes"] >= max(active_current):
            raise ValueError("online model memory did not decrease after cleanup")
        if online["terminal"]["online_pending"] or online["terminal"]["online_active"] \
                or online["terminal"]["mps_owner"] or online["terminal"]["mps_waiting_online"]:
            raise ValueError("online terminal resources mismatch")
        for left, right in zip(online["mps_intervals"], online["mps_intervals"][1:]):
            if right["grant_ms"] < left["release_ms"]:
                raise ValueError("overlapping online MPS slots")
        _validate_rl(run, prereg)
        expected_summary = summarize_run(run)
        if run["summary"] != expected_summary:
            raise ValueError("summary does not recompute")
        if run["wall_ms"] > prereg["stop_rules"]["max_wall_ms_per_run"]:
            raise ValueError("run exceeded frozen wall budget")
    c = control["rl"]["terminal"]
    if (c["executed"], c["generated"], c["accepted"], c["discarded"], c["unpublished"],
        c["duplicate_publications"], c["preexecute_failures"]) != (20, 20, 20, 0, 0, 0, 0):
        raise ValueError("control accounting mismatch")
    if len(control["online"]["attempts"]) != 9:
        raise ValueError("control unexpectedly injected online failure")
    r = recovered["rl"]["terminal"]
    if (r["executed"], r["generated"], r["accepted"], r["discarded_expired"],
        r["unpublished"], r["duplicate_publications"], r["preexecute_failures"],
        r["duplicate_consumption"]) != (28, 24, 20, 4, 4, 4, 1, 0):
        raise ValueError("recovered execution/publication accounting mismatch")
    events = recovered["rl"]["events"]
    expiry = [e for e in events if e["kind"] == "lease_expire"]
    if len(expiry) != 1 or not expiry[0]["elapsed_ms"] > expiry[0]["ttl_ms"]:
        raise ValueError("real TTL expiry evidence missing")
    for boundary in ("before_execute", "before_publish"):
        if sum(e["kind"] == "execution_fault" and e["boundary"] == boundary for e in events) != 1:
            raise ValueError("execution boundary fault missing: " + boundary)
    if sum(e["kind"] == "acknowledgement_fault" for e in events) != 1 \
            or sum(e["kind"] == "reassign" for e in events) != 3:
        raise ValueError("ack fault or reassign budget mismatch")
    replay = [e for e in events if e["kind"] == "result_replay"]
    if len(replay) != 1 or replay[0]["regenerated"]:
        raise ValueError("ack replay regenerated or was not idempotent")
    failures = [a for a in recovered["online"]["attempts"] if a["status"] == "failed"]
    if len(failures) != 1 or failures[0]["task_id"] != "burst-1" \
            or failures[0]["error"] != "EOFError" or failures[0]["published"]:
        raise ValueError("online EOF injection mismatch")
    failed = failures[0]
    retried = next(r for r in recovered["online"]["requests"] if r["task_id"] == "burst-1")
    if failed["output_ids"] != retried["output_ids"] or failed["online_instance_id"] \
            != retried["online_instance_id"] or retried["failed_attempts"] != 1:
        raise ValueError("online same-instance retry/reference mismatch")
    resume = recovered["rl"]["resume"]
    if not resume or resume["checkpoint_pid"] == resume["resume_pid"] \
            or resume["restored_ready_batches"] != [2]:
        raise ValueError("independent PID or ready restore missing")
    if recovered["checkpoint_partial"]["next_batch"] != 2 \
            or recovered["checkpoint_partial"]["ready_batches"] != [2]:
        raise ValueError("checkpoint boundary mismatch")
    restored = recovered["rl"]["batches"][2]
    if not restored["restored_from_checkpoint"] \
            or restored["generation_pid"] != resume["checkpoint_pid"] \
            or restored["update_pid"] != resume["resume_pid"] \
            or restored["rollout_wall_end"] > resume["checkpoint_wall_ms"]:
        raise ValueError("ready batch was regenerated instead of restored")
    if recovered["online_recovery_continuity"]["online_instance_id"] \
            != recovered["online_instance"]["instance_id"] \
            or not recovered["online_recovery_continuity"]["online_base_unchanged"] \
            or "post-resume-0" not in recovered["online_recovery_continuity"]["post_resume_requests"]:
        raise ValueError("online instance did not survive process recovery")
    for i in range(5):
        if [s["output_ids"] for s in control["rl"]["batches"][i]["samples"]] \
                != [s["output_ids"] for s in recovered["rl"]["batches"][i]["samples"]]:
            raise ValueError("retry changed the frozen accepted sampling trajectory")


def report(data):
    lines = ["# 020 S20-2 共享池故障重派与独立进程恢复", "",
             "真实本机 Qwen2-0.5B fixed 共享池：持久 MPS online + CPU RL，不使用 ring。TTL 使用真实单调时钟；执行边界故障和在线 EOF 是预注册合成触发并真实抛出 Python 异常；恢复由独立 PID 完成，不称为硬件故障。", "",
             "| arm | online SLO met/violated | 失败 online attempt | RL 执行 | 唯一发布 | 接受/消费 | 过期/未发布 | 重复发布/消费 | AdamW | 留出前→后 | wall s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for run in data["runs"]:
        s = run["summary"]
        lines.append("| %s | %d/%d | %d | %d | %d | %d/%d | %d/%d | %d/0 | %d | %.4f→%.4f | %.2f |" % (
            run["arm"], s["slo_met"], s["slo_violated"], s["online_failed_attempts"],
            s["executed"], s["generated"], s["accepted"], s["consumed"], s["expired"],
            s["unpublished"], s["duplicate_publications"], s["adamw_steps"],
            s["eval_before"], s["eval_after"], s["wall_ms"] / 1000.))
    recovered = data["runs"][1]
    resume = recovered["rl"]["resume"]
    restored = recovered["rl"]["batches"][2]
    continuity = recovered["online_recovery_continuity"]
    burst = next(r for r in recovered["online"]["requests"] if r["task_id"] == "burst-1")
    lines += ["", "## 故障与恢复证据", "",
              "恢复臂实际执行 28=20 接受 +4 TTL 过期 +4 发布前未发布；执行前故障产生 0 样本。唯一发布 24=20 接受 +4 过期，ack 重放增加 4 次 duplicate publication，但消费仍为 20 个唯一身份且重复消费为 0。", "",
              "checkpoint PID %d，独立 resume PID %d；恢复窗口 %.1f ms，其中新进程加载 %.1f ms。ready batch 2 的 generation PID=%d、update PID=%d，生成结束早于 checkpoint，恢复后未重新生成。" % (
                  resume["checkpoint_pid"], resume["resume_pid"], resume["recovery_window_ms"],
                  resume["resume_load_ms"], restored["generation_pid"], restored["update_pid"]), "",
              "online `burst-1` attempt 0 在真实 decode 后抛出 EOF，输出未发布；attempt 1 用相同 online instance/MPS slot 重试，失败输出、重试输出和参考逐 token 一致。最终 TTFT %.2f ms，500ms SLO met=%s；本次故障未造成 SLO 违例，不补造违例。控制与恢复臂接受的 RL 输出和最终 CPU adapter 一致。" % (
                  burst["ttft_ms"], burst["slo_met"]), "",
              "恢复窗口内有 %d 个 online 事件、%d 个请求完成，post-resume 完成为 %s。online PID/实例在 RL 子进程退出和 resume 间保持不变，基础权重哈希不变。跨进程窗口只用 wall clock；online TTFT 使用控制进程单调时钟。" % (
                  len(continuity["events_during_recovery"]), continuity["active_online_requests"],
                  ",".join(continuity["post_resume_requests"])), "",
              "checkpoint 时 version=%d、optimizer steps=%s，即本预算前两批尚无实际非零更新；保存/恢复的是该真实空 state 与超参数，不冒充非空 AdamW moment。resume 后批 2 产生第 1 步，最终两臂均为 2 步且 adapter 相同。" % (
                  resume["restored_version"], resume["restored_optimizer_steps"]), "",
              "| arm | controller RSS MiB | MPS current MiB | MPS driver MiB | active KV |",
              "|---|---:|---:|---:|---:|"]
    for run in data["runs"]:
        post = run["online"]["memory"][-1]
        lines.append("| %s | %.1f | %.3f | %.3f | %d |" % (
            run["arm"], post["process_rss_bytes"] / 2**20,
            post["mps_current_allocated_bytes"] / 2**20,
            post["mps_driver_allocated_bytes"] / 2**20, post["active_kv"]))
    lines += ["", "终态 ready/pending/lease/online queue/MPS owner/KV 均清空。post-cleanup MPS current 均为 0；非零 driver/RSS 原样保留，不解释为全部进程内存归零。", "",
              "恢复成功只证明本机可用性与守恒，不构成吞吐、SLO 或质量优势。未做跨机、硬件故障或 ring 恢复。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen2-0.5B"))
    parser.add_argument("--out", type=Path, default=Path("reports/020-shared-pool/s20-2"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    raw = args.out / "raw"
    run_path = raw / "run.json"
    if args.check:
        data = json.loads(run_path.read_text())
        validate(data)
        if (args.out / "summary.md").read_text() != report(data):
            raise ValueError("summary does not match recovery raw")
        print("020 recovery: TTL, boundary faults, online retry, ready restore, PID, quality, and cleanup agree")
        return
    if run_path.exists():
        parser.error("refusing to overwrite recovery run")
    prereg = json.loads((args.out / "preregistration.json").read_text())

    import torch
    import transformers
    from transformers import AutoTokenizer

    if not torch.backends.mps.is_available():
        parser.error("persistent online experiment requires MPS")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                              padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    trace = []
    for item in prereg["online_trace"]["requests"]:
        spec = dict(item)
        spec["input_ids"] = exact_input(tokenizer, spec["prompt_tokens"], spec["salt"])
        trace.append(spec)
    data = dict(protocol=PROTOCOL, verdict="running", execution="measured_real_model",
                model="Qwen2-0.5B", dtype="float32", torch=torch.__version__,
                transformers=transformers.__version__, preregistration=prereg,
                preregistration_sha256=hashlib.sha256(
                    (args.out / "preregistration.json").read_bytes()).hexdigest(),
                source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                               for name in ("experiments/bench/shared_pool_recovery.py",
                                            "rl/shared_pool_recovery.py", "rl/shared_pool.py")}, runs=[])
    run_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    try:
        for arm in prereg["run_order"]:
            arm_trace = [dict(spec) for spec in trace]
            run = run_arm(arm, args.model_dir, tokenizer, arm_trace, args.out)
            data["runs"].append(run)
            run_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            print(arm, json.dumps(run["summary"], ensure_ascii=False), flush=True)
        data["verdict"] = "local-pass"
        validate(data)
        run_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        (args.out / "summary.md").write_text(report(data))
    except BaseException as exc:
        data["verdict"] = "failed"
        data["failure"] = dict(error=type(exc).__name__, message=str(exc))
        run_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        raise
    print("020 recovery local-pass", flush=True)


if __name__ == "__main__":
    main()
