"""Resident single-host inference with timed arrivals for 015 online scheduling.

Only the coordinator thread owns the resource ledger.  Worker timestamps use the
same process-wide ``perf_counter`` clock; no cross-host clock subtraction is
performed.  Torch and Transformers are imported only for real model execution.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from time import perf_counter

from sim.joint import candidates, policies, scheduler
from sim.joint.policy_api import StandalonePolicy
from sim.joint.resource import DevicePool
from sim.joint.schema import make_inference_task

MODEL = "qwen2-0.5b"
POLICIES = ("fcfs-firstfit", "cost-aware-eft", "l1-joint")


def clock_ms():
    return perf_counter() * 1000


class Worker:
    """A single resident decoder. Synchronize each chosen token on the host."""

    def __init__(self, path, device):
        import torch
        from transformers import AutoModelForCausalLM

        start = clock_ms()
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        ).to(device).eval()
        if self.model.config.model_type != "qwen2" or self.model.config.hidden_size != 896:
            raise ValueError("expected Qwen2-0.5B")
        if device == "mps":
            torch.mps.synchronize()
        self.load_ms = clock_ms() - start

    def run(self, ids, count):
        import torch

        start = clock_ms()
        tokens = []
        first = None
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            cache = None
            for _ in range(count):
                out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                x = out.logits[:, -1:].argmax(dim=-1)
                tokens.append(x.item())
                if len(tokens) == 1:
                    first = clock_ms()
        if first is None:
            raise ValueError("at least one output token is required")
        return dict(tokens=tokens, started=start, first=first, ended=clock_ms())

    def calibrate(self, ids):
        """Backward-compatible small calibration used by older callers."""
        self.run(ids[:8], 2)
        sample = self.run(ids, 4)
        return dict(intercept_ms=0., ms_per_token=(sample["first"] - sample["started"]) / len(ids),
                    decode_ms_per_step=(sample["ended"] - sample["first"]) / 3,
                    source="measured")


def make_pool(workers, profiles):
    devices = []
    for device, worker in workers.items():
        cfg = worker.model.config
        kv = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads
              * (cfg.hidden_size // cfg.num_attention_heads) * 4)
        # A configured per-worker ceiling, not a free-memory measurement.  The
        # two local backends share physical memory and are never capacity-summed.
        devices.append(dict(
            host=device, backend=device, raw_capacity_rule="configured_limit",
            memory_free_mib=3072,
            models={MODEL: dict(bytes_per_token_all_layers=kv,
                                max_position_embeddings=cfg.max_position_embeddings,
                                weights_mib=worker.model.num_parameters() * 4 / 2**20)},
        ))
    pool = DevicePool.from_profile(
        {"schema": "hcp-device-profile-v0", "devices": devices}, reserve_mb=2816,
    )
    pool.attach_speed_profiles({d: d for d in workers}, {"profiles": profiles})
    return pool


def _invoke_worker(worker, ids, count, inject_failure):
    # Fault injection happens at the real executor boundary.  The coordinator
    # must observe the future failure, release the committed slot, and continue.
    if inject_failure:
        raise RuntimeError("injected worker failure")
    return worker.run(ids, count)


def _event(events, kind, run_id, policy, task_id, at_ms, **fields):
    event = dict(run_id=run_id, policy=policy, task_id=task_id,
                 event=kind, at_ms=float(at_ms))
    event.update(fields)
    events.append(event)


def summarize(rows, tasks, observation_window_ms, decision_count=None):
    """Compute the first-table fields without treating no-SLO work as SLO-met."""
    if observation_window_ms <= 0:
        raise ValueError("observation_window_ms must be positive")
    task_by_id = {t["task_id"]: t for t in tasks}
    counts = Counter(r["status"] for r in rows)
    terminal = counts["finished"] + counts["rejected"] + counts["failed"]
    interactive = []
    no_slo = []
    groups = defaultdict(list)
    for row in rows:
        task = task_by_id[row["task_id"]]
        if row["status"] != "finished":
            continue
        if task["load_class"] == "interactive":
            if task["slo_ttft_ms"] is None:
                no_slo.append(row)
            else:
                interactive.append(row)
        if row.get("ttft_ms") is not None:
            groups[task["load_class"]].append(row["ttft_ms"])

    def distribution(values):
        values = sorted(values)
        if not values:
            return dict(n=0, p50_ms=None, p99_ms=None, max_ms=None)

        def nearest_rank(q):
            return values[max(0, math.ceil(q * len(values)) - 1)]

        return dict(n=len(values), p50_ms=nearest_rank(.5),
                    p99_ms=nearest_rank(.99), max_ms=values[-1])

    window_s = observation_window_ms / 1000.0
    eligible = [r for r in interactive
                if r["finish_ms"] <= observation_window_ms
                and r["ttft_ms"] <= task_by_id[r["task_id"]]["slo_ttft_ms"]]
    batch_waits = [r["admission_ms"] - r["arrival_ms"] for r in rows
                   if r["status"] in ("finished", "failed")
                   and task_by_id[r["task_id"]]["load_class"] == "batch"]
    decisions = [r["decision_ms"] for r in rows if r.get("decision_ms") is not None]
    return {
        "observation_window_ms": float(observation_window_ms),
        "submitted": len(tasks),
        "finished": counts["finished"],
        "rejected": counts["rejected"],
        "failed": counts["failed"],
        "unfinished": len(tasks) - terminal,
        "interactive_slo_met": len(eligible),
        "interactive_slo_violated": len(interactive) - len(eligible),
        "interactive_goodput_per_s": len(eligible) / window_s,
        "interactive_no_slo_finished": len(no_slo),
        "ttft_by_load_class": {k: distribution(v) for k, v in sorted(groups.items())},
        "batch_wait_max_ms": max(batch_waits) if batch_waits else None,
        "device_seconds": sum(max(0.0, r["finish_ms"] - r["admission_ms"])
                              for r in rows if r["status"] == "finished") / 1000.0,
        "decision_count": len(decisions) if decision_count is None else decision_count,
        "decision_total_ms": sum(decisions),
        "decision_mean_ms": statistics.fmean(decisions) if decisions else 0.0,
        "decision_max_ms": max(decisions) if decisions else 0.0,
    }


def dispatch(tasks, inputs, workers, pool, policy, *, run_id=None,
             observation_window_ms=None, fail_tasks=(), policy_options=None):
    """Dispatch only arrived requests, sleeping for arrivals and busy workers.

    ``ttft_ms`` is client-visible time from that request's configured arrival,
    not from the beginning of the whole trace.  Temporarily busy requests stay
    pending; a request is rejected only when no idle standalone option exists.
    """
    options = dict(policy_options or {})
    use_policy_api = options.pop("use_policy_api", False)
    sched = scheduler.L1Scheduler(pool, MODEL, max_group=1)
    standalone_policy = (StandalonePolicy(
        pool, MODEL, policy=policy,
        lam=options.get("lam", 1.0), mu=options.get("mu", 0.5),
        externality_mode=options.get("externality_mode", "count"),
    ) if use_policy_api else None)
    if policy not in POLICIES:
        raise ValueError("unsupported policy")
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate request")
    run_id = run_id or policy
    if observation_window_ms is None:
        observation_window_ms = max((t["arrival_ms"] for t in tasks), default=0) + 60_000
    upcoming = sorted(enumerate(tasks), key=lambda p: (p[1]["arrival_ms"], p[0]))
    pending, rows, events, busy = [], [], [], {}
    start = clock_ms()

    def elapsed():
        return clock_ms() - start

    decision_seq = 0
    with ThreadPoolExecutor(max_workers=max(1, len(workers))) as executor:
        try:
            while upcoming or pending or busy:
                now = elapsed()
                while upcoming and upcoming[0][1]["arrival_ms"] <= now:
                    seq, task = upcoming.pop(0)
                    name = task["task_id"]
                    if (task["model_key"] != MODEL or task["max_output_tokens"] < 1
                            or task["prompt_tokens"] != len(inputs[name])):
                        raise ValueError("mismatched tokens, output budget, or model")
                    arrived = elapsed()
                    _event(events, "arrival", run_id, policy, name, arrived,
                           configured_arrival_ms=task["arrival_ms"])
                    options = candidates.idle_options(task, pool, MODEL, allow_projected=True)
                    if not options:
                        row = dict(task_id=name, status="rejected",
                                   arrival_ms=task["arrival_ms"], arrived_ms=arrived,
                                   rejected_ms=elapsed(), reason=["permanently_infeasible"])
                        rows.append(row)
                        _event(events, "rejected", run_id, policy, name, row["rejected_ms"],
                               reason=row["reason"])
                        continue
                    entry = policies.make_entry(
                        task, [], seq=seq, arrival_ms=task["arrival_ms"],
                        demand=task["prompt_tokens"] + task["max_output_tokens"],
                        slo_ttft_ms=task["slo_ttft_ms"], slo_tpot_ms=task["slo_tpot_ms"],
                    )
                    entry["required_devices"] = set.intersection(*options)
                    entry["arrived_ms"] = arrived
                    pending.append(entry)

                while pending and len(busy) < len(workers):
                    tick = clock_ms()
                    now = max(0, int(tick - start))
                    active = {d: pool.active_count(d) for d in workers}
                    detail = None
                    if standalone_policy is not None:
                        detail = standalone_policy.decide(pending, now, active=active)
                        choice = (None if detail is None else
                                  (detail["entry_index"], detail["candidate"],
                                   detail["reason_codes"]))
                    else:
                        for entry in pending:
                            sched.refresh(entry, now, active=active, pending=pending)
                            entry["candidates"] = [
                                c for c in entry["candidates"]
                                if c["plan"]["action"] == "standalone"
                            ]
                        choice = (sched.decide(pending, now) if policy == "l1-joint"
                                  else policies.decide(policy, pending))
                    if choice is None:
                        break
                    idx, selected = choice[:2]
                    # Defensive for future scheduler versions: defer is not an
                    # execution and must never consume a worker or ledger slot.
                    if selected["plan"]["action"] not in ("standalone", "intra_task"):
                        break
                    entry = pending.pop(idx)
                    name = entry["task_id"]
                    device = selected["plan"]["devices"][0]
                    decision_seq += 1
                    decision_id = ("%s-%s" % (run_id, detail["decision_id"]) if detail
                                   else "%s-decision-%d" % (run_id, decision_seq))
                    admitted = elapsed()
                    row = dict(
                        task_id=name, device=device, decision_id=decision_id,
                        arrival_ms=entry["arrival_ms"], arrived_ms=entry["arrived_ms"],
                        admission_ms=admitted,
                        decision_ms=detail["decision_ms"] if detail else clock_ms() - tick,
                        reason=choice[2] if len(choice) > 2 else [policy],
                        candidates=entry["candidates"],
                        predicted_service_ms=selected["estimate"]["terms"]["finish_ms"],
                    )
                    if detail:
                        row.update(decision_basis=detail["decision_basis"],
                                   predicted=detail["predicted"],
                                   visible_task_ids=detail["visible_task_ids"])
                    _event(events, "decision", run_id, policy, name, admitted,
                           decision_id=decision_id,
                           selected_candidate_id=selected["plan"]["candidate_id"],
                           candidates=[c["plan"] for c in entry["candidates"]],
                           decision_basis=row.get("decision_basis"),
                           predicted=row.get("predicted"))
                    pool.commit(name, {device: selected["estimate"]["terms"]["mem_peak_mib"]})
                    try:
                        future = executor.submit(
                            _invoke_worker, workers[device], inputs[name],
                            entry["max_output_tokens"], name in fail_tasks,
                        )
                    except BaseException:
                        pool.release(name)
                        raise
                    busy[future] = row
                    _event(events, "admission", run_id, policy, name, admitted,
                           decision_id=decision_id, device=device)

                if not (upcoming or pending or busy):
                    break
                timeout = None
                if upcoming:
                    timeout = max(0.0, (upcoming[0][1]["arrival_ms"] - elapsed()) / 1000.0)
                if busy:
                    done, _ = wait(busy, timeout=timeout, return_when=FIRST_COMPLETED)
                    if not done:
                        continue  # the next arrival wakes an otherwise busy loop
                    for future in done:
                        row = busy.pop(future)
                        name = row["task_id"]
                        try:
                            result = future.result()
                            row.update(
                                status="finished", output_ids=result["tokens"],
                                start_ms=result["started"] - start,
                                first_token_ms=result["first"] - start,
                                ttft_ms=result["first"] - start - row["arrival_ms"],
                                finish_ms=result["ended"] - start,
                                service_ms=result["ended"] - result["started"],
                            )
                            row["actual"] = {
                                k: row[k] for k in
                                ("start_ms", "first_token_ms", "finish_ms", "service_ms")
                            }
                            if row.get("predicted"):
                                row["prediction_error_ms"] = {
                                    k: row["actual"][k] - row["predicted"][k]
                                    for k in ("start_ms", "first_token_ms", "finish_ms", "service_ms")
                                    if row["predicted"].get(k) is not None
                                }
                            _event(events, "start", run_id, policy, name, row["start_ms"],
                                   decision_id=row["decision_id"], device=row["device"])
                            _event(events, "first_token", run_id, policy, name,
                                   row["first_token_ms"], decision_id=row["decision_id"])
                            _event(events, "finish", run_id, policy, name, row["finish_ms"],
                                   decision_id=row["decision_id"])
                        except Exception as exc:
                            row.update(status="failed", failed_ms=elapsed(),
                                       error=type(exc).__name__, message=str(exc))
                            _event(events, "failed", run_id, policy, name, row["failed_ms"],
                                   decision_id=row["decision_id"], error=row["error"])
                        finally:
                            pool.release(name)
                            row["released_ms"] = elapsed()
                            _event(events, "release", run_id, policy, name, row["released_ms"],
                                   decision_id=row["decision_id"], device=row["device"])
                            rows.append(row)
                elif upcoming:
                    # Empty queue: the next arrival, not a fictitious completion,
                    # is the wake-up event.
                    if timeout > 0:
                        time.sleep(timeout)
                elif pending:
                    raise RuntimeError("pending work is neither executable nor awaiting a completion")
        finally:
            if busy:
                wait(busy)
                for row in busy.values():
                    pool.release(row["task_id"])

    # Preserve one terminal record per submission while making output order stable.
    order = {task["task_id"]: i for i, task in enumerate(tasks)}
    rows.sort(key=lambda r: order[r["task_id"]])
    events.sort(key=lambda e: e["at_ms"])
    wall_ms = elapsed()
    return {
        "run_id": run_id, "policy": policy, "requests": rows, "events": events,
        "wall_ms": wall_ms,
        "assigned": dict(Counter(r.get("device") for r in rows if "device" in r)),
        "occupancy_after": pool.snapshot(0)["occupancy"],
        "summary": summarize(rows, tasks, observation_window_ms, decision_seq),
    }


def exact_input(tokenizer, length, salt):
    text = ("Scheduling request %d uses heterogeneous compute and a fixed token budget. " % salt)
    ids = tokenizer.encode(text * (length // 8 + 3))
    if len(ids) < length:
        ids += [tokenizer.eos_token_id] * (length - len(ids))
    return ids[:length]


def make_trace(tokenizer, trace_id, slo_ttft_ms):
    # The calibration and holdout traces differ in arrival order, prompt/output
    # budgets and no-SLO placement.  Neither is generated from realized runs.
    specs = {
        "calibration": [
            ("batch-0", 0, 48, 6, "batch", None),
            ("interactive-0", 0, 16, 4, "interactive", slo_ttft_ms),
            ("batch-1", 250, 32, 4, "batch", None),
            ("interactive-1", 500, 24, 4, "interactive", slo_ttft_ms),
            ("interactive-no-slo", 700, 8, 2, "interactive", None),
            ("batch-2", 900, 64, 6, "batch", None),
        ],
        "holdout": [
            ("batch-0", 0, 40, 6, "batch", None),
            ("interactive-0", 150, 24, 4, "interactive", slo_ttft_ms),
            ("interactive-1", 350, 8, 2, "interactive", slo_ttft_ms),
            ("batch-1", 600, 56, 4, "batch", None),
            ("interactive-no-slo", 900, 12, 3, "interactive", None),
            ("batch-2", 1100, 32, 6, "batch", None),
        ],
    }
    tasks, inputs = [], {}
    for i, (name, arrival, prompt, output, load_class, slo) in enumerate(specs[trace_id]):
        key = "%s/%s" % (trace_id, name)
        inputs[key] = exact_input(tokenizer, prompt, i + (0 if trace_id == "calibration" else 100))
        task = make_inference_task(
            key, arrival, MODEL, prompt, output, slo_ttft_ms=slo,
            load_class=load_class, allowed_actions=["standalone"],
        )
        tasks.append(task)
    return tasks, inputs


def make_policy_holdout(tokenizer, slo_ttft_ms):
    """Post-freeze trace; never called by the original calibration experiments."""
    specs = [
        ("batch-0", 0, 56, 6, "batch", None),
        ("interactive-0", 0, 24, 4, "interactive", slo_ttft_ms),
        ("batch-1", 180, 16, 4, "batch", None),
        ("interactive-1", 420, 32, 4, "interactive", slo_ttft_ms),
        ("interactive-no-slo", 650, 8, 3, "interactive", None),
        ("batch-2", 850, 40, 6, "batch", None),
        ("interactive-2", 1050, 16, 2, "interactive", slo_ttft_ms),
    ]
    tasks, inputs = [], {}
    for i, (name, arrival, prompt, output, load_class, slo) in enumerate(specs):
        key = "policy-holdout/%s" % name
        inputs[key] = exact_input(tokenizer, prompt, 200 + i)
        tasks.append(make_inference_task(
            key, arrival, MODEL, prompt, output, slo_ttft_ms=slo,
            load_class=load_class, allowed_actions=["standalone"],
        ))
    return tasks, inputs


def _fit_line(xs, ys):
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
             if denom else 0.0)
    return mean_y - slope * mean_x, slope


def profile_worker(worker, tokenizer):
    """Independent per-device service samples over both prompt and decode axes."""
    worker.run(exact_input(tokenizer, 8, 900), 2)  # warm-up, excluded
    samples = []
    for prompt in (8, 24, 64):
        for output in (2, 6):
            ids = exact_input(tokenizer, prompt, prompt * 10 + output)
            result = worker.run(ids, output)
            samples.append(dict(
                device=worker.device, prompt_tokens=prompt, output_tokens=output,
                ttft_ms=result["first"] - result["started"],
                service_ms=result["ended"] - result["started"],
                decode_ms=(result["ended"] - result["first"]),
                output_ids=result["tokens"], source="measured",
            ))
    intercept, slope = _fit_line(
        [s["prompt_tokens"] for s in samples], [s["ttft_ms"] for s in samples])
    profile = dict(
        intercept_ms=max(0.0, intercept), ms_per_token=max(0.0, slope),
        decode_ms_per_step=statistics.fmean(
            s["decode_ms"] / (s["output_tokens"] - 1) for s in samples),
        source="measured",
    )
    return profile, samples


def verify_slo_gap(workers, tokenizer):
    """Measure a standalone request independently on every device.

    A gap is claimed only when repeated fresh probes on every feasible device
    consistently meet on exactly one device.  Otherwise the boundary is kept as
    an explicit negative result rather than manufacturing heterogeneity.
    """
    ids = exact_input(tokenizer, 24, 777)
    calibration = []
    for repeat in range(3):
        for device, worker in workers.items():
            result = worker.run(ids, 4)
            calibration.append(dict(repeat=repeat, device=device,
                                    ttft_ms=result["first"] - result["started"],
                                    output_ids=result["tokens"], source="measured"))
    initial = {d: [p["ttft_ms"] for p in calibration if p["device"] == d]
               for d in workers}
    medians = {d: statistics.median(values) for d, values in initial.items()}
    fastest = min(medians, key=medians.get)
    slowest = max(medians, key=medians.get)
    # Use the separated ranges, not one potentially cold first sample.  Fresh
    # probes below still decide whether the selected threshold is verifiable.
    threshold = max(1, int((max(initial[fastest]) + min(initial[slowest])) / 2))
    probes = []
    for repeat in range(2):
        for device, worker in workers.items():
            result = worker.run(ids, 4)
            ttft = result["first"] - result["started"]
            probes.append(dict(repeat=repeat, device=device, prompt_tokens=24,
                               output_tokens=4, ttft_ms=ttft, slo_ttft_ms=threshold,
                               slo_met=ttft <= threshold, output_ids=result["tokens"],
                               source="measured"))
    meeting = {d: all(p["slo_met"] for p in probes if p["device"] == d) for d in workers}
    return dict(prompt_tokens=24, output_tokens=4, initial_ttft_ms=initial,
                calibration_probes=calibration, slo_ttft_ms=threshold, probes=probes,
                executable_devices=sorted(workers),
                slo_met_devices=sorted(d for d, met in meeting.items() if met),
                verified=len([met for met in meeting.values() if met]) == 1,
                note=("All devices executed; exactly one met the independent TTFT target."
                      if len([met for met in meeting.values() if met]) == 1 else
                      "No stable exactly-one-device gap observed; device/load boundary retained."))


def validate_runs(runs, references):
    errors = []
    for run in runs:
        seen = Counter(r["task_id"] for r in run["requests"])
        if any(n != 1 for n in seen.values()):
            errors.append("%s: duplicate terminal row" % run["run_id"])
        for row in run["requests"]:
            if ("admission_ms" in row
                    and row["admission_ms"] + 1e-6 < row["arrival_ms"]):
                errors.append("%s/%s: early admission" % (run["run_id"], row["task_id"]))
            if row["status"] == "finished" and row["output_ids"] != references[row["task_id"]]:
                errors.append("%s/%s: reference mismatch" % (run["run_id"], row["task_id"]))
        if run["occupancy_after"]:
            errors.append("%s: occupied after run" % run["run_id"])
        by_device = defaultdict(list)
        for row in run["requests"]:
            if "device" in row:
                by_device[row["device"]].append(row)
        for device, rows in by_device.items():
            rows.sort(key=lambda r: r["admission_ms"])
            for previous, current in zip(rows, rows[1:]):
                if previous["released_ms"] > current["admission_ms"] + 1e-6:
                    errors.append("%s/%s: slot reused before release" % (run["run_id"], device))
    return errors


def aggregate_repeats(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run["trace_id"], run.get("arm_id", run["policy"]))].append(run)
    table = []
    for (trace_id, arm_id), items in sorted(grouped.items()):
        policy = items[0]["policy"]
        walls = [r["wall_ms"] for r in items]
        goodput = [r["summary"]["interactive_goodput_per_s"] for r in items]
        row = dict(trace_id=trace_id, arm_id=arm_id, policy=policy, repeats=len(items),
                   run_ids=[r["run_id"] for r in items],
                   wall_ms=dict(min=min(walls), max=max(walls), mean=statistics.fmean(walls)),
                   interactive_goodput_per_s=dict(min=min(goodput), max=max(goodput),
                                                  mean=statistics.fmean(goodput)))
        for field in ("submitted", "finished", "rejected", "failed", "unfinished",
                      "interactive_slo_met", "interactive_no_slo_finished",
                      "batch_wait_max_ms", "device_seconds", "decision_total_ms"):
            values = [r["summary"][field] for r in items]
            row[field] = (dict(min=min(values), max=max(values), mean=statistics.fmean(values))
                          if values[0] is not None else None)
        row["ttft_by_load_class"] = {
            load_class: {
                stat: dict(min=min(r["summary"]["ttft_by_load_class"][load_class][stat] for r in items),
                           max=max(r["summary"]["ttft_by_load_class"][load_class][stat] for r in items))
                for stat in ("p50_ms", "p99_ms", "max_ms")
            }
            for load_class in items[0]["summary"]["ttft_by_load_class"]
        }
        table.append(row)
    return table


def frozen_policy_arms(freeze):
    selected = freeze["frozen_for_real_execution"]
    if selected["policy"] != "l1-joint" or selected["mu"] != 0.5:
        raise ValueError("unexpected frozen joint policy or risk parameter")
    lam, mu = float(selected["lam"]), float(selected["mu"])
    return [
        dict(arm_id="fcfs-firstfit", policy="fcfs-firstfit",
             externality_mode="none", lam=0.0, mu=0.0, use_policy_api=True),
        dict(arm_id="cost-aware-eft", policy="cost-aware-eft",
             externality_mode="none", lam=0.0, mu=0.0, use_policy_api=True),
        dict(arm_id="l1-reference-count-lam1", policy="l1-joint",
             externality_mode="count", lam=1.0, mu=0.5, use_policy_api=True),
        dict(arm_id="joint-count-frozen-lam0", policy="l1-joint",
             externality_mode="count", lam=lam, mu=mu, use_policy_api=True),
        dict(arm_id="joint-opportunity-frozen-lam0", policy="l1-joint",
             externality_mode="opportunity", lam=lam, mu=mu, use_policy_api=True),
    ]


def _run_policy_arms(arms, trace_id, tasks, inputs, workers, pool, references,
                     repeats, observation_window_ms):
    runs = []
    for repeat in range(repeats):
        for arm in arms:
            run_id = "%s-r%d-%s" % (trace_id, repeat + 1, arm["arm_id"])
            run = dispatch(tasks, inputs, workers, pool, arm["policy"], run_id=run_id,
                           observation_window_ms=observation_window_ms,
                           policy_options=arm)
            run.update(trace_id=trace_id, repeat=repeat + 1, arm_id=arm["arm_id"],
                       arm_config={k: v for k, v in arm.items() if k != "use_policy_api"},
                       execution="measured", policy_api="sim.joint.policy_api.StandalonePolicy",
                       model=MODEL, dtype="float32")
            runs.append(run)
    errors = validate_runs(runs, references)
    return runs, errors


def run_frozen_policy_experiment(args, workers, tokenizer, pool, profiles,
                                 torch_version, transformers_version):
    freeze = json.loads(args.policy_freeze.read_text())
    frozen_source = json.loads(args.profile_source.read_text())
    slo_ttft_ms = frozen_source["slo_gap"]["slo_ttft_ms"]
    arms = frozen_policy_arms(freeze)
    traces, inputs, references = {}, {}, {}
    all_runs = []

    # Gate the new trace on successful real execution of the existing calibration.
    calibration, calibration_inputs = make_trace(tokenizer, "calibration", slo_ttft_ms)
    traces["calibration"] = calibration
    inputs.update(calibration_inputs)
    calibration_by_id = {t["task_id"]: t for t in calibration}
    for task_id, ids in calibration_inputs.items():
        references[task_id] = workers["cpu"].run(
            ids, calibration_by_id[task_id]["max_output_tokens"])["tokens"]
    calibration_runs, calibration_errors = _run_policy_arms(
        arms, "calibration", calibration, inputs, workers, pool, references,
        args.repeats, args.observation_window_ms)
    all_runs.extend(calibration_runs)
    if calibration_errors:
        data = dict(verdict="failed", stage="calibration",
                    validation_errors=calibration_errors, runs=all_runs)
    else:
        # This is intentionally the first construction of the independent trace:
        # it occurs after the freeze and after the calibration execution gate.
        holdout, holdout_inputs = make_policy_holdout(tokenizer, slo_ttft_ms)
        traces["policy-holdout"] = holdout
        inputs.update(holdout_inputs)
        holdout_by_id = {t["task_id"]: t for t in holdout}
        for task_id, ids in holdout_inputs.items():
            references[task_id] = workers["cpu"].run(
                ids, holdout_by_id[task_id]["max_output_tokens"])["tokens"]
        holdout_runs, holdout_errors = _run_policy_arms(
            arms, "policy-holdout", holdout, inputs, workers, pool, references,
            args.repeats, args.observation_window_ms)
        all_runs.extend(holdout_runs)
        data = dict(verdict="local-pass" if not holdout_errors else "failed",
                    stage="calibration-then-independent-policy-holdout",
                    validation_errors=holdout_errors, runs=all_runs)
    data.update(
        model=MODEL, dtype="float32", torch=torch_version,
        transformers=transformers_version,
        environment="Single Mac; CPU and MPS share physical memory; process-local monotonic clock.",
        observation_window_ms=args.observation_window_ms,
        profile_source=str(args.profile_source), profiles=profiles,
        policy_freeze_source=str(args.policy_freeze),
        policy_freeze={k: freeze[k] for k in
                       ("schema", "frozen_for_real_execution", "reference_arms",
                        "selection_rule", "selection_scope") if k in freeze},
        arm_configs=arms, traces=traces, input_ids=inputs,
        reference_device="cpu", reference_outputs=references,
        first_table=aggregate_repeats(all_runs),
        calibration_holdout_separation=(
            "Frozen before policy-holdout construction; original online_v2 holdout was not rerun "
            "and no parameter was changed after policy-holdout execution."),
        reason="StandalonePolicy real calibration gate followed by one frozen independent policy-holdout.",
    )
    if args.out.exists():
        raise FileExistsError("refusing to overwrite existing raw record: %s" % args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["verdict"], [(r["run_id"], r["assigned"], round(r["wall_ms"]))
                            for r in all_runs])
    if data["validation_errors"]:
        raise SystemExit(1)


def main():
    import torch
    import transformers
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / "models/qwen2-0.5b")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--policy-freeze", type=Path, default=None,
                        help="frozen PolicyA record; runs calibration then a new policy-holdout")
    parser.add_argument("--profile-source", type=Path,
                        default=Path("reports/015-online/raw/online_v2.json"),
                        help="frozen profiles/SLO for --policy-freeze")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--observation-window-ms", type=float, default=10_000.0)
    parser.add_argument("--inject-failure", default="calibration/batch-0")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    if args.out is None:
        args.out = Path("reports/015-online/raw/%s.json" %
                        ("policy_online_v1" if args.policy_freeze else "online_v1"))
    if not torch.backends.mps.is_available():
        raise SystemExit("blocked: this two-backend experiment requires MPS")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    workers = {d: Worker(args.model_dir, d) for d in ("cpu", "mps")}
    if args.policy_freeze:
        frozen_source = json.loads(args.profile_source.read_text())
        profiles = frozen_source["profiles"]
        pool = make_pool(workers, profiles)
        run_frozen_policy_experiment(args, workers, tokenizer, pool, profiles,
                                     torch.__version__, transformers.__version__)
        return
    profiles, profile_samples = {}, {}
    for device, worker in workers.items():
        profiles[device], profile_samples[device] = profile_worker(worker, tokenizer)
    pool = make_pool(workers, profiles)
    slo_gap = verify_slo_gap(workers, tokenizer)
    traces, inputs, tasks_by_trace = {}, {}, {}
    for trace_id in ("calibration", "holdout"):
        tasks, trace_inputs = make_trace(tokenizer, trace_id, slo_gap["slo_ttft_ms"])
        traces[trace_id] = tasks
        tasks_by_trace[trace_id] = {t["task_id"]: t for t in tasks}
        inputs.update(trace_inputs)

    # Fixed single-device references are outside every scheduling observation.
    references = {}
    for task_id, ids in inputs.items():
        task = next(t for tasks in traces.values() for t in tasks if t["task_id"] == task_id)
        references[task_id] = workers["cpu"].run(ids, task["max_output_tokens"])["tokens"]

    runs = []
    for repeat in range(args.repeats):
        for trace_id in ("calibration", "holdout"):
            for policy in POLICIES:  # interleaved policies within each repetition
                run_id = "%s-r%d-%s" % (trace_id, repeat + 1, policy)
                run = dispatch(traces[trace_id], inputs, workers, pool, policy,
                               run_id=run_id,
                               observation_window_ms=args.observation_window_ms)
                run.update(trace_id=trace_id, repeat=repeat + 1,
                           execution="measured", model=MODEL, dtype="float32")
                runs.append(run)

    # A real one-device recovery run makes same-slot post-failure reuse unambiguous.
    recovery_pool = make_pool({"cpu": workers["cpu"]}, {"cpu": profiles["cpu"]})
    recovery = dispatch(traces["calibration"], inputs, {"cpu": workers["cpu"]},
                        recovery_pool, "fcfs-firstfit", run_id="recovery-r1-fcfs-firstfit",
                        observation_window_ms=args.observation_window_ms,
                        fail_tasks={args.inject_failure} if args.inject_failure else set())
    recovery.update(trace_id="calibration", repeat=1, execution="measured_fault_injection",
                    model=MODEL, dtype="float32")
    failed = next((r for r in recovery["requests"] if r["status"] == "failed"), None)
    reused = failed is not None and any(
        r.get("device") == failed["device"] and r["admission_ms"] >= failed["released_ms"]
        for r in recovery["requests"] if r["task_id"] != failed["task_id"]
        and "admission_ms" in r)
    recovery["recovery_verified"] = reused and not recovery["occupancy_after"]
    runs.append(recovery)

    errors = validate_runs(runs, references)
    if not recovery["recovery_verified"]:
        errors.append("failure recovery did not demonstrate same-device reuse")
    data = dict(
        verdict="local-pass" if not errors else "failed", validation_errors=errors,
        model=MODEL, dtype="float32", torch=torch.__version__,
        transformers=transformers.__version__,
        environment="Single Mac; CPU and MPS share physical memory; process-local monotonic clock.",
        observation_window_ms=args.observation_window_ms,
        load_ms={d: w.load_ms for d, w in workers.items()},
        profiles=profiles, profile_samples=profile_samples, slo_gap=slo_gap,
        traces=traces, input_ids=inputs, reference_device="cpu", reference_outputs=references,
        runs=runs, first_table=aggregate_repeats(runs[:-1]),
        reason="Timed-arrival resident execution; calibration and holdout are separate; no cross-host execution.",
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["verdict"], [(r["run_id"], r["assigned"], round(r["wall_ms"])) for r in runs])
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
