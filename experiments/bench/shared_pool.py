"""020 four-arm resident online + RL shared-pool experiment (normal path only)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from time import perf_counter

from experiments.bench.resident import exact_input
from rl import GROUP_SIZE, LR, MAX_NEW_TOKENS, TEMPERATURE, TOP_P, task
from rl.dynamic import SampleLedger
from rl.resident import fingerprint, load_model, sync_adapter, update
from rl.shared_pool import (CacheRegistry, decode_online, generate_rl, memory_snapshot,
                            model_summary, now, optimizer_summary, parameter_isolation)

ARMS = ("fixed", "online-priority", "idle-borrow", "elastic-shared")
PROTOCOL = "020-shared-pool-v1"


def clock_ms():
    return perf_counter() * 1000


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(n=0, p50_ms=None, p99_ms=None, max_ms=None)
    return dict(n=len(values),
                p50_ms=values[max(0, math.ceil(.5 * len(values)) - 1)],
                p99_ms=values[max(0, math.ceil(.99 * len(values)) - 1)],
                max_ms=values[-1])


class PlacementController:
    """Pure policies over a visible-state snapshot; future arrivals are absent."""

    @staticmethod
    def choose_rollout(arm, state):
        basis = {k: state[k] for k in
                 ("pending", "active", "backlog", "slo_pressure", "mps_owner")}
        online = bool(state["pending"] or state["active"])
        if arm == "fixed":
            action, reason = "cpu", "fixed_cpu_rollout"
        elif arm == "online-priority":
            action, reason = "cpu", "fixed_rollout_mps_learner"
        elif arm == "idle-borrow":
            action, reason = ("pause", "online_work_present") if online else (
                "mps", "fully_idle_borrow")
        elif arm == "elastic-shared":
            if online and state["slo_pressure"] >= .5:
                action, reason = "pause", "visible_slo_pressure>=0.5"
            elif online:
                action, reason = "cpu", "visible_online_low_pressure"
            elif state["backlog"] >= 2:
                action, reason = "mps", "idle_backlog>=2"
            else:
                action, reason = "cpu", "idle_tail_avoid_borrow"
        else:
            raise ValueError("unknown arm: %s" % arm)
        return dict(action=action, reason=reason, basis=basis)

    @staticmethod
    def choose_update(arm, state, rollout_device):
        basis = {k: state[k] for k in
                 ("pending", "active", "backlog", "slo_pressure", "mps_owner")}
        if arm == "fixed":
            action, reason = "cpu", "fixed_cpu_learner"
        elif arm == "online-priority":
            action, reason = "mps", "online_priority_learner_lease"
        elif rollout_device == "mps":
            action, reason = "mps", "same_batch_lease"
        elif arm == "idle-borrow":
            raise ValueError("idle-borrow cannot have a CPU rollout")
        elif state["slo_pressure"] >= .75:
            action, reason = "pause", "update_visible_slo_pressure>=0.75"
        else:
            action, reason = "mps", "elastic_learner_lease"
        return dict(action=action, reason=reason, basis=basis)


class PoolState:
    """Single writer of visible queues and the online-priority MPS boundary lease."""

    def __init__(self, total_requests, clock, emit):
        self.condition = threading.Condition(threading.RLock())
        self.total_requests = total_requests
        self.clock = clock
        self.emit = emit
        self.pending = []
        self.active = {}
        self.completed = 0
        self.arrived = 0
        self.version = 0
        self.error = None
        self.mps_owner = None
        self.mps_waiting_online = 0
        self.mps_intervals = []
        self.online_queue_max = 0

    def _check_locked(self):
        if self.error is not None:
            raise RuntimeError("shared pool aborted: %s" % self.error)

    def _snapshot_locked(self):
        visible = [dict(task_id=p["task_id"], arrival_ms=p["arrival_ms"],
                        actual_arrival_ms=p["actual_arrival_ms"], slo_ttft_ms=p["slo_ttft_ms"],
                        status="pending") for p in self.pending]
        visible += [dict(task_id=p["task_id"], arrival_ms=p["arrival_ms"],
                         actual_arrival_ms=p["actual_arrival_ms"], slo_ttft_ms=p["slo_ttft_ms"],
                         status=p["status"]) for p in self.active.values()]
        current = self.clock()
        pressure = max((max(0., current - p["arrival_ms"]) / p["slo_ttft_ms"]
                        for p in visible), default=0.)
        return dict(version=self.version, pending=visible[:len(self.pending)],
                    active=visible[len(self.pending):], slo_pressure=pressure,
                    mps_owner=(None if self.mps_owner is None else self.mps_owner["task_id"]))

    def snapshot(self, backlog):
        with self.condition:
            self._check_locked()
            result = self._snapshot_locked()
            result["backlog"] = backlog
            return result

    def arrive(self, spec):
        with self.condition:
            self._check_locked()
            actual = self.clock()
            entry = dict(spec)
            entry["actual_arrival_ms"] = actual
            self.pending.append(entry)
            self.arrived += 1
            self.online_queue_max = max(self.online_queue_max, len(self.pending))
            self.version += 1
            reclaim = None
            if self.mps_owner is not None and self.mps_owner["kind"] == "rl":
                reclaim = self.mps_owner["task_id"]
                if self.mps_owner.get("reclaim_requested_at") is None:
                    self.mps_owner["reclaim_requested_at"] = actual
            self.emit("arrival", task_id=spec["task_id"], configured_arrival_ms=spec["arrival_ms"],
                      actual_arrival_ms=actual, queue_depth=len(self.pending),
                      slo_ttft_ms=spec["slo_ttft_ms"])
            if reclaim is not None:
                self.emit("reclaim_request", task_id=spec["task_id"], rl_owner=reclaim)
            self.condition.notify_all()

    def next_online(self):
        with self.condition:
            while not self.pending:
                self._check_locked()
                if self.completed == self.total_requests:
                    return None
                self.condition.wait()
            basis = self._snapshot_locked()
            entry = self.pending.pop(0)
            entry["status"] = "waiting_mps"
            entry["decision_ms"] = self.clock()
            entry["decision_basis"] = basis
            self.active[entry["task_id"]] = entry
            self.version += 1
            self.emit("online_decision", task_id=entry["task_id"], device="mps",
                      reason="normal_independent_online", basis=basis,
                      queue_depth=len(self.pending))
            self.condition.notify_all()
            return entry

    def acquire_mps(self, task_id, kind):
        with self.condition:
            self._check_locked()
            started = self.clock()
            blocked_by = None if self.mps_owner is None else self.mps_owner["task_id"]
            if kind == "online":
                self.mps_waiting_online += 1
            self.version += 1
            self.emit("mps_wait", task_id=task_id, owner_kind=kind, blocked_by=blocked_by,
                      online_waiters=self.mps_waiting_online)

            def available():
                if self.mps_owner is not None:
                    return False
                if kind == "online":
                    return True
                return not self.pending and not self.active and self.mps_waiting_online == 0

            while not available():
                self._check_locked()
                self.condition.wait()
            granted = self.clock()
            if kind == "online":
                self.mps_waiting_online -= 1
                self.active[task_id]["status"] = "running"
            interval = dict(task_id=task_id, kind=kind, wait_ms=granted - started,
                            blocked_by=blocked_by, grant_ms=granted, release_ms=None,
                            reclaim_requested_at=None)
            self.mps_owner = interval
            self.mps_intervals.append(interval)
            self.version += 1
            self.emit("mps_grant", task_id=task_id, owner_kind=kind, wait_ms=interval["wait_ms"],
                      blocked_by=blocked_by, online_waiters=self.mps_waiting_online)
            self.condition.notify_all()
            return interval

    def release_mps(self, interval):
        with self.condition:
            if self.mps_owner is not interval:
                raise RuntimeError("MPS release by non-owner")
            released = self.clock()
            interval["release_ms"] = released
            requested = interval.get("reclaim_requested_at")
            waiting = self.mps_waiting_online + len(self.pending) + len(self.active)
            self.mps_owner = None
            self.version += 1
            self.emit("mps_release", task_id=interval["task_id"], owner_kind=interval["kind"],
                      lease_ms=released - interval["grant_ms"], online_work_waiting=waiting)
            if interval["kind"] == "rl" and requested is not None and waiting:
                self.emit("reclaim_release", task_id=interval["task_id"],
                          reclaim_ms=released - requested, online_work_waiting=waiting)
            self.condition.notify_all()

    def finish_online(self, task_id):
        with self.condition:
            self.active.pop(task_id)
            self.completed += 1
            self.version += 1
            self.emit("online_release", task_id=task_id, queue_depth=len(self.pending),
                      active=len(self.active), completed=self.completed)
            self.condition.notify_all()

    def wait_change(self, version):
        with self.condition:
            while self.version == version:
                self._check_locked()
                self.condition.wait()
            self._check_locked()

    def fail(self, exc):
        with self.condition:
            if self.error is None:
                self.error = "%s: %s" % (type(exc).__name__, exc)
            self.version += 1
            self.condition.notify_all()

    def terminal(self):
        with self.condition:
            return dict(online_arrived=self.arrived, online_completed=self.completed,
                        online_pending=len(self.pending), online_active=len(self.active),
                        mps_owner=(None if self.mps_owner is None else self.mps_owner["task_id"]),
                        mps_waiting_online=self.mps_waiting_online,
                        online_queue_max=self.online_queue_max)


def summarize_run(run, observation_window_ms):
    requests = run["requests"]
    batches = run["batches"]
    met = [r for r in requests if r["status"] == "finished"
           and r["ttft_ms"] <= r["slo_ttft_ms"] and r["finish_ms"] <= observation_window_ms]
    violated = [r for r in requests if r["status"] == "finished" and r not in met]
    seconds = {"cpu": 0., "mps": 0.}
    by_domain = {"online": {"cpu": 0., "mps": 0.},
                 "rollout": {"cpu": 0., "mps": 0.},
                 "learner": {"cpu": 0., "mps": 0.},
                 "evaluation": {"cpu": 0., "mps": 0.}}
    for row in requests:
        duration = (row["finish_ms"] - row["start_ms"]) / 1000.
        seconds[row["device"]] += duration
        by_domain["online"][row["device"]] += duration
    for row in batches:
        for domain, start, end, device in (
                ("rollout", "rollout_start", "rollout_end", row["rollout_device"]),
                ("learner", "update_start", "update_end", row["learner_device"]),
                ("evaluation", "evaluation_start", "evaluation_end", row["learner_device"])):
            duration = (row[end] - row[start]) / 1000.
            seconds[device] += duration
            by_domain[domain][device] += duration
    events = run["events"]
    return dict(
        requests=len(requests), finished=sum(r["status"] == "finished" for r in requests),
        slo_met=len(met), slo_violated=len(violated),
        goodput_per_s=len(met) / (observation_window_ms / 1000.),
        ttft=distribution([r["ttft_ms"] for r in requests]),
        online_mps_wait_total_ms=sum(r["mps_wait_ms"] for r in requests),
        online_reclaim_wait_total_ms=sum(r.get("reclaim_wait_ms", 0.) for r in requests),
        generated=run["terminal"]["generated"], consumed=run["terminal"]["consumed"],
        effective_samples=sum(r["nonzero_adv"] for r in batches),
        adamw_steps=batches[-1]["optimizer_step"], max_lag=max(r["lag"] for r in batches),
        eval_before=run["quality"][0]["score"], eval_after=run["quality"][-1]["score"],
        device_seconds=seconds, device_seconds_by_domain=by_domain,
        mps_lease_seconds=sum(i["release_ms"] - i["grant_ms"]
                              for i in run["mps_intervals"]) / 1000.,
        rollout_switch_wait_ms=sum(r["switch_wait_ms"] for r in batches),
        adapter_sync_ms=sum(r["adapter_sync_ms"] for r in batches),
        borrowed_batches=sum(r["rollout_device"] == "mps" for r in batches),
        reclaim_requests=sum(e["kind"] == "reclaim_request" for e in events),
        reclaim_releases=sum(e["kind"] == "reclaim_release" for e in events),
        online_queue_max=run["terminal"]["online_queue_max"],
        wall_ms=run["wall_ms"],
    )


def run_arm(arm, repeat, run_id, model_dir, tokenizer, trace, batches, held, seed,
            observation_window_ms):
    import torch
    from rl import lora_torch
    from transformers import AutoModelForCausalLM

    load_start = now()
    online = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).to("mps").eval()
    online.requires_grad_(False)
    actor = load_model(model_dir, "cpu", seed)
    learner = load_model(model_dir, "cpu" if arm == "fixed" else "mps", seed)
    params = lora_torch.lora_parameters(learner)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    registry = CacheRegistry()
    initial_audit = dict(
        models={name: model_summary(model) for name, model in
                (("online", online), ("actor", actor), ("learner", learner))},
        isolation=parameter_isolation(online, actor, learner, optimizer),
        optimizer=optimizer_summary(optimizer),
    )
    if not all(initial_audit["isolation"][key] for key in
               ("independent_base_storage", "independent_base_objects",
                "optimizer_matches_learner_lora", "optimizer_excludes_online_and_actor")):
        raise RuntimeError("initial model/optimizer isolation failed")
    if len({m["base_sha256"] for m in initial_audit["models"].values()}) != 1:
        raise RuntimeError("base model values differ between instances")
    if fingerprint(actor) != fingerprint(learner):
        raise RuntimeError("initial actor/learner adapter mismatch")
    tokenizer_lock = threading.Lock()
    load_ms = now() - load_start
    initial_eval_start = now()
    initial_samples, _, _, initial_kv = generate_rl(
        learner, tokenizer, held, None, registry, "initial-quality", tokenizer_lock)
    initial_quality = dict(batch=0, optimizer_step=0, sample_version=0,
                           adapter=fingerprint(learner), decode="greedy",
                           score=sum(s["reward"] for s in initial_samples) / len(held),
                           samples=initial_samples, kv=initial_kv,
                           observed_ms=None, evaluation_ms=now() - initial_eval_start)
    quality = [initial_quality]
    initial_memory = memory_snapshot(registry)

    begin = clock_ms()

    def elapsed():
        return clock_ms() - begin

    events = []
    event_lock = threading.Lock()
    memory = [dict(label="run_begin", at_ms=0., **memory_snapshot(registry))]

    def emit(kind, at_ms=None, **fields):
        with event_lock:
            event = dict(seq=len(events), kind=kind,
                         at_ms=elapsed() if at_ms is None else float(at_ms))
            event.update(fields)
            events.append(event)

    state = PoolState(len(trace), elapsed, emit)
    requests = []
    records = []
    ledger = SampleLedger()
    errors = []
    version = 0
    controller = PlacementController()

    def memory_point(label):
        snapshot = memory_snapshot(registry)
        snapshot.update(state.terminal())
        memory.append(dict(label=label, at_ms=elapsed(), **snapshot))

    def guarded(fn):
        try:
            fn()
        except BaseException as exc:
            errors.append(dict(error=type(exc).__name__, message=str(exc)))
            state.fail(exc)

    def arrivals():
        for spec in trace:
            delay = (spec["arrival_ms"] - elapsed()) / 1000.
            if delay > 0:
                time.sleep(delay)
            state.arrive(spec)

    def online_loop():
        while True:
            entry = state.next_online()
            if entry is None:
                return
            task_id = entry["task_id"]
            lease = state.acquire_mps(task_id, "online")
            admitted = lease["grant_ms"]
            result = decode_online(online, tokenizer, entry["input_ids"],
                                   entry["output_tokens"], registry, task_id, tokenizer_lock)
            row = dict(task_id=task_id, status="finished", device="mps",
                       configured_arrival_ms=entry["arrival_ms"], arrival_ms=entry["actual_arrival_ms"],
                       arrival_scheduler_lag_ms=entry["actual_arrival_ms"] - entry["arrival_ms"],
                       slo_ttft_ms=entry["slo_ttft_ms"], decision_ms=entry["decision_ms"],
                       admission_ms=admitted, mps_wait_ms=lease["wait_ms"],
                       reclaim_wait_ms=(lease["wait_ms"] if lease["blocked_by"] is not None
                                        and str(lease["blocked_by"]).startswith("rl-") else 0.),
                       start_ms=result["started"] - begin,
                       first_token_ms=result["first"] - begin,
                       finish_ms=result["ended"] - begin, output_ids=result["tokens"],
                       output_text=result["text"], kv=result["kv"],
                       decision_basis=entry["decision_basis"])
            row["ttft_ms"] = row["first_token_ms"] - row["configured_arrival_ms"]
            row["slo_met"] = row["ttft_ms"] <= row["slo_ttft_ms"]
            row["slo_violated"] = not row["slo_met"]
            row["service_ms"] = row["finish_ms"] - row["start_ms"]
            emit("start", at_ms=row["start_ms"], task_id=task_id, device="mps")
            emit("first_token", at_ms=row["first_token_ms"], task_id=task_id,
                 ttft_ms=row["ttft_ms"], slo_met=row["ttft_ms"] <= row["slo_ttft_ms"])
            emit("finish", at_ms=row["finish_ms"], task_id=task_id,
                 output_ids=row["output_ids"], output_text=row["output_text"])
            requests.append(row)
            state.release_mps(lease)
            row["released_ms"] = elapsed()
            state.finish_online(task_id)
            memory_point("online:" + task_id)

    def rl_loop():
        nonlocal version
        for batch_index, prompts in enumerate(batches):
            while True:
                snap = state.snapshot(len(batches) - batch_index)
                decision = controller.choose_rollout(arm, snap)
                emit("rollout_decision", batch=batch_index, **decision)
                if decision["action"] != "pause":
                    break
                emit("rl_pause", batch=batch_index, phase="rollout",
                     queue_depth=len(snap["pending"]), active=len(snap["active"]))
                state.wait_change(snap["version"])
            rollout_device = decision["action"]
            lease = None
            switch_wait = 0.
            if rollout_device == "mps":
                lease = state.acquire_mps("rl-b%03d" % batch_index, "rl")
                switch_wait += lease["wait_ms"]
            rollout_model = learner if rollout_device == "mps" else actor
            if rollout_device == "cpu" and fingerprint(rollout_model) != fingerprint(learner):
                raise RuntimeError("actor adapter is not the visible sample version")
            sample_version = version
            emit("rollout_start", batch=batch_index, device=rollout_device,
                 sample_version=sample_version)
            samples, rollout_start, rollout_end, kv = generate_rl(
                rollout_model, tokenizer, prompts, seed + 1000 * (batch_index + 1),
                registry, "rl-b%03d" % batch_index, tokenizer_lock)
            sample_ids = ["%s-b%03d-s%03d" % (run_id, batch_index, i)
                          for i in range(len(samples))]
            for sample, sample_id in zip(samples, sample_ids):
                sample.update(sample_id=sample_id, sample_version=sample_version,
                              rollout_device=rollout_device)
            ledger.register(sample_ids)
            ledger.accept(sample_ids)
            emit("rollout_finish", at_ms=rollout_end - begin, batch=batch_index,
                 device=rollout_device, generated=len(samples))
            emit("sample_accept", batch=batch_index, sample_ids=sample_ids,
                 sample_version=sample_version, ready_queue=1)

            while True:
                snap = state.snapshot(len(batches) - batch_index)
                learner_decision = controller.choose_update(arm, snap, rollout_device)
                emit("learner_decision", batch=batch_index, **learner_decision)
                if learner_decision["action"] != "pause":
                    break
                emit("rl_pause", batch=batch_index, phase="learner",
                     queue_depth=len(snap["pending"]), active=len(snap["active"]))
                state.wait_change(snap["version"])
            learner_device = learner_decision["action"]
            if learner_device == "mps" and lease is None:
                lease = state.acquire_mps("rl-b%03d" % batch_index, "rl")
                switch_wait += lease["wait_ms"]
            ledger.consume(sample_ids)
            emit("queue_dequeue", batch=batch_index, sample_ids=sample_ids, ready_queue=0)
            update_start = now()
            emit("learner_step_start", batch=batch_index, device=learner_device,
                 sample_version=sample_version, consume_version=version)
            loss, nonzero = update(learner, optimizer, tokenizer.pad_token_id, samples)
            update_end = now()
            previous = version
            version += int(nonzero > 0)
            steps = {int(optimizer.state[p]["step"].item()) for p in params if p in optimizer.state}
            if version and (steps != {version} or len(optimizer.state) != len(params)):
                raise RuntimeError("persistent AdamW state mismatch")
            sync_ms = 0.
            if version != previous:
                emit("version_publish", batch=batch_index, parent_version=previous,
                     version=version, adapter_sha256=fingerprint(learner))
                sync_start = now()
                sync_adapter(learner, actor)
                sync_ms = now() - sync_start
                if fingerprint(actor) != fingerprint(learner):
                    raise RuntimeError("adapter synchronization mismatch")
            emit("adapter_sync", batch=batch_index, version=version, sync_ms=sync_ms,
                 actor_device=str(actor.device), learner_device=str(learner.device))
            evaluation_start = now()
            evaluated, _, evaluation_end, quality_kv = generate_rl(
                learner, tokenizer, held, None, registry,
                "quality-b%03d" % batch_index, tokenizer_lock)
            measured = dict(batch=batch_index + 1, optimizer_step=version,
                            sample_version=version, adapter=fingerprint(learner), decode="greedy",
                            score=sum(s["reward"] for s in evaluated) / len(held),
                            samples=evaluated, kv=quality_kv,
                            observed_ms=evaluation_end - begin,
                            evaluation_ms=evaluation_end - evaluation_start)
            quality.append(measured)
            emit("quality", at_ms=evaluation_end - begin, batch=batch_index + 1,
                 score=measured["score"], optimizer_step=version)
            emit("learner_step_finish", at_ms=update_end - begin, batch=batch_index,
                 optimizer_step=version, nonzero_adv=nonzero)
            records.append(dict(
                batch=batch_index, sample_version=sample_version, lag=previous - sample_version,
                rollout_device=rollout_device, learner_device=learner_device,
                rollout_decision=decision, learner_decision=learner_decision,
                rollout_start=rollout_start - begin, rollout_end=rollout_end - begin,
                update_start=update_start - begin, update_end=update_end - begin,
                evaluation_start=evaluation_start - begin, evaluation_end=evaluation_end - begin,
                switch_wait_ms=switch_wait, adapter_sync_ms=sync_ms,
                loss=loss, nonzero_adv=nonzero, optimizer_step=version,
                optimizer=optimizer_summary(optimizer), samples=samples, sample_ids=sample_ids,
                kv=kv, quality_score=measured["score"], quality_adapter=measured["adapter"],
                quality_kv=quality_kv, accounting=ledger.counts(),
            ))
            if lease is not None:
                state.release_mps(lease)
            memory_point("rl:b%03d" % batch_index)

    threads = [threading.Thread(target=guarded, args=(fn,), name=name)
               for name, fn in (("online", online_loop), ("rl", rl_loop), ("arrivals", arrivals))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError("run %s failed: %s" % (run_id, errors))
    wall_ms = elapsed()
    terminal = state.terminal()
    terminal.update(ledger.counts())
    terminal.update(active_kv=registry.active_count(), resident_models_before_cleanup=3)
    if (terminal["online_pending"] or terminal["online_active"] or terminal["mps_owner"]
            or terminal["mps_waiting_online"] or terminal["active_kv"]
            or terminal["pending"] or terminal["ready"]):
        raise RuntimeError("terminal resources are not empty")
    if terminal["online_completed"] != len(trace):
        raise RuntimeError("not all online requests completed")
    emit("terminal", **terminal)
    memory_point("terminal_before_cleanup")
    final_models = {name: model_summary(model) for name, model in
                    (("online", online), ("actor", actor), ("learner", learner))}
    final_isolation = parameter_isolation(online, actor, learner, optimizer)
    for name in final_models:
        if final_models[name]["base_sha256"] != initial_audit["models"][name]["base_sha256"]:
            raise RuntimeError("frozen base weights changed: %s" % name)
    if not final_isolation["optimizer_matches_learner_lora"]:
        raise RuntimeError("optimizer ownership changed")
    final_adapter = fingerprint(learner)
    if quality[-1]["adapter"] != final_adapter:
        raise RuntimeError("final quality adapter mismatch")

    result = dict(
        arm=arm, repeat=repeat, run_id=run_id, execution="measured_real_model",
        online_execution="independent_no_ring", load_ms=load_ms,
        initial_quality_ms=initial_quality["evaluation_ms"], wall_ms=wall_ms,
        initial=initial_audit["models"]["learner"]["adapter_sha256"], final=final_adapter,
        isolation=dict(initial=initial_audit, final_models=final_models,
                       final=final_isolation, final_optimizer=optimizer_summary(optimizer)),
        requests=sorted(requests, key=lambda r: r["configured_arrival_ms"]),
        batches=records, quality=quality, events=events,
        mps_intervals=state.mps_intervals, memory=memory,
        terminal=terminal, eval_before=quality[0]["score"], eval_after=quality[-1]["score"],
    )
    result["summary"] = summarize_run(result, observation_window_ms)

    del optimizer, online, actor, learner
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    result["terminal"]["resident_models_after_cleanup"] = 0
    result["memory"].append(dict(label="post_cleanup", at_ms=elapsed(),
                                 **memory_snapshot(registry)))
    return result


def validate(data):
    if data.get("protocol") != PROTOCOL:
        raise ValueError("020 protocol mismatch")
    prereg = data["preregistration"]
    expected_order = [(entry["repeat"], arm) for entry in prereg["run_order"] for arm in entry["arms"]]
    if [(r["repeat"], r["arm"]) for r in data["runs"]] != expected_order:
        raise ValueError("run rotation mismatch")
    specs = {r["task_id"]: r for r in prereg["online_trace"]["requests"]}
    held = task.holdout_prompts("small_add", n=prereg["training"]["held_out_prompts"])
    train = task.train_prompts("small_add", n=prereg["training"]["batches"],
                               seed=prereg["seed"], exclude={(p["a"], p["b"]) for p in held})
    if data["evaluation"] != held:
        raise ValueError("held-out set mismatch")
    if len({r["initial"] for r in data["runs"]}) != 1:
        raise ValueError("initial adapter mismatch across arms")
    expected_samples = (prereg["training"]["batches"] * prereg["training"]["prompts_per_batch"]
                        * prereg["training"]["group_size"])
    for run in data["runs"]:
        arm = run["arm"]
        if run["execution"] != "measured_real_model" or run["online_execution"] != "independent_no_ring":
            raise ValueError("run is not the real independent path")
        initial = run["isolation"]["initial"]
        if (not initial["isolation"]["independent_base_storage"]
                or not initial["isolation"]["independent_base_objects"]
                or not initial["isolation"]["optimizer_matches_learner_lora"]
                or not initial["isolation"]["optimizer_excludes_online_and_actor"]):
            raise ValueError("model isolation audit failed")
        for name, final in run["isolation"]["final_models"].items():
            if final["base_sha256"] != initial["models"][name]["base_sha256"] or not final["base_frozen"]:
                raise ValueError("base weight mutation or trainability")
        if len(run["requests"]) != len(specs):
            raise ValueError("online request count mismatch")
        for row in run["requests"]:
            spec = specs[row["task_id"]]
            if (row["status"] != "finished" or row["configured_arrival_ms"] != spec["arrival_ms"]
                    or len(row["output_ids"]) != spec["output_tokens"]
                    or not math.isclose(row["ttft_ms"],
                                        row["first_token_ms"] - row["configured_arrival_ms"], abs_tol=1e-7)
                    or not row["kv"]["released"] or not isinstance(row["output_text"], str)
                    or row["slo_met"] != (row["ttft_ms"] <= row["slo_ttft_ms"])
                    or row["released_ms"] < row["finish_ms"]):
                raise ValueError("online timing, output, or KV release mismatch")
        if len(run["batches"]) != prereg["training"]["batches"]:
            raise ValueError("training batch budget mismatch")
        version = 0
        consumed = []
        for i, row in enumerate(run["batches"]):
            if row["batch"] != i or row["sample_version"] != version or row["lag"] != 0:
                raise ValueError("sample version mismatch")
            samples = row["samples"]
            if len(samples) != prereg["training"]["prompts_per_batch"] * GROUP_SIZE:
                raise ValueError("sample group budget mismatch")
            prompt = train[i]
            nonzero = 0
            for sample in samples:
                if (sample["prompt"] != prompt["prompt"] or sample["sample_version"] != version
                        or sample["rollout_device"] != row["rollout_device"]
                        or sample["reward"] != task.reward(sample["completion"], prompt["answer"])["reward"]):
                    raise ValueError("sample, reward, version, or device mismatch")
            if len({s["reward"] for s in samples}) > 1:
                nonzero = len(samples)
            version += int(nonzero > 0)
            if row["nonzero_adv"] != nonzero or row["optimizer_step"] != version:
                raise ValueError("effective sample or AdamW step mismatch")
            if arm == "fixed" and {row["rollout_device"], row["learner_device"]} != {"cpu"}:
                raise ValueError("fixed arm changed placement")
            if arm == "online-priority" and (row["rollout_device"] != "cpu"
                                             or row["learner_device"] != "mps"):
                raise ValueError("online-priority placement mismatch")
            if arm == "idle-borrow" and (row["rollout_device"] != "mps"
                                         or row["learner_device"] != "mps"):
                raise ValueError("idle-borrow did not execute a complete MPS batch")
            if arm == "elastic-shared" and row["learner_device"] != "mps":
                raise ValueError("elastic learner placement mismatch")
            decision = row["rollout_decision"]
            if decision["action"] != row["rollout_device"] or not decision["basis"]:
                raise ValueError("rollout decision and execution differ")
            if arm == "idle-borrow" and (decision["basis"]["pending"] or decision["basis"]["active"]):
                raise ValueError("idle-borrow started with visible online work")
            consumed.extend(row["sample_ids"])
            if not 0 <= row["rollout_start"] <= row["rollout_end"] <= row["update_start"]:
                raise ValueError("batch execution timing mismatch")
        terminal = run["terminal"]
        if (terminal["generated"] != expected_samples or terminal["accepted"] != expected_samples
                or terminal["consumed"] != expected_samples or terminal["pending"]
                or terminal["ready"] or terminal["active_kv"] or terminal["online_pending"]
                or terminal["online_active"] or terminal["mps_owner"]
                or terminal["mps_waiting_online"] or terminal["resident_models_after_cleanup"]):
            raise ValueError("terminal conservation or cleanup mismatch")
        if len(consumed) != len(set(consumed)):
            raise ValueError("duplicate consumed samples")
        if len(run["quality"]) != prereg["training"]["evaluations_per_arm"]:
            raise ValueError("per-batch quality evaluation missing")
        for q, prompt in zip(run["quality"], [held] * len(run["quality"])):
            if len(q["samples"]) != len(held) or not math.isclose(
                    q["score"], sum(s["reward"] for s in q["samples"]) / len(held), abs_tol=1e-12):
                raise ValueError("quality score mismatch")
            for sample, expected in zip(q["samples"], prompt):
                if sample["prompt"] != expected["prompt"] or sample["decode"] != "greedy":
                    raise ValueError("quality prompt or decoding mismatch")
        intervals = sorted(run["mps_intervals"], key=lambda x: x["grant_ms"])
        for left, right in zip(intervals, intervals[1:]):
            if left["release_ms"] is None or right["grant_ms"] < left["release_ms"]:
                raise ValueError("overlapping or unreleased MPS lease")
        expected_summary = summarize_run(run, prereg["online_trace"]["observation_window_ms"])
        if expected_summary != run["summary"]:
            raise ValueError("run summary does not recompute")
        if run["wall_ms"] > prereg["stop_rules"].get("max_wall_ms", 240000):
            raise ValueError("run exceeded frozen safety budget")
        if not run["memory"] or run["memory"][-1]["label"] != "post_cleanup":
            raise ValueError("post-cleanup memory observation missing")
    if data.get("verdict") == "local-pass" and len(data["runs"]) != len(expected_order):
        raise ValueError("incomplete run marked passing")


def report(data):
    lines = ["# 020 正常独立在线 + RL 四臂共享池", "",
             "本目录为本机 Qwen2-0.5B float32 真实模型测量，不是仿真。在线均为 MPS 单实例正常独立 decode（无 ring）；RL 使用 LoRA、持续 AdamW、相同 seed/题序/预算。每臂 8 请求、4 批 × 1 题 × 4 样本，初始及每批后固定 8 题留出评估。结果为描述性两轮记录，不构成普适性能或质量优势。", "",
             "| repeat | arm | SLO met/violated | 合格吞吐/s | TTFT p50/p99/max ms | 有效样本 | AdamW | 留出前→后 | CPU/MPS 设备秒 | 借用批 | 回收请求/释放 | wall s |",
             "|---:|---|---:|---:|---|---:|---:|---|---|---:|---|---:|"]
    for run in data["runs"]:
        s = run["summary"]
        t = s["ttft"]
        lines.append("| %d | %s | %d/%d | %.4f | %.1f/%.1f/%.1f | %d | %d | %.4f→%.4f | %.2f/%.2f | %d | %d/%d | %.2f |" % (
            run["repeat"], run["arm"], s["slo_met"], s["slo_violated"], s["goodput_per_s"],
            t["p50_ms"], t["p99_ms"], t["max_ms"], s["effective_samples"], s["adamw_steps"],
            s["eval_before"], s["eval_after"], s["device_seconds"]["cpu"],
            s["device_seconds"]["mps"], s["borrowed_batches"], s["reclaim_requests"],
            s["reclaim_releases"], s["wall_ms"] / 1000.))
    lines += ["", "## 四臂实际语义", "",
              "- fixed：rollout/learner 始终 CPU；不借用 MPS。",
              "- online-priority：rollout 始终 CPU；learner MPS 经在线优先边界租约。",
              "- idle-borrow：只在决策时无在线 pending/active 借 MPS 执行整批；在线工作时暂停。",
              "- elastic-shared：raw 每次决策保存当时 pending/active/SLO 压力和 backlog；按冻结阈值选择 pause/CPU/MPS。",
              "", "## 实际放置、回收与适配器", "",
              "| run | rollout 批设备序列 | pause 事件 | 在线 reclaim wait ms | adapter sync ms | 最终 adapter 前 12 位 |",
              "|---|---|---:|---:|---:|---|"]
    for run in data["runs"]:
        s = run["summary"]
        lines.append("| %s | %s | %d | %.3f | %.3f | `%s` |" % (
            run["run_id"], ",".join(b["rollout_device"] for b in run["batches"]),
            sum(e["kind"] == "rl_pause" for e in run["events"]),
            s["online_reclaim_wait_total_ms"], s["adapter_sync_ms"], run["final"][:12]))
    online_consistent = all(len({tuple(next(r for r in run["requests"]
            if r["task_id"] == spec["task_id"])["output_ids"]) for run in data["runs"]}) == 1
                            for spec in data["preregistration"]["online_trace"]["requests"])
    sample_consistent = all(len({tuple(run["batches"][i]["samples"][j]["output_ids"])
                                 for run in data["runs"]}) == 1
                            for i in range(data["preregistration"]["training"]["batches"])
                            for j in range(GROUP_SIZE))
    final_groups = {}
    for run in data["runs"]:
        final_groups.setdefault(run["final"], []).append(run["run_id"])
    lines += ["", "8 条在线输出跨 8 个 run 逐 token 一致：%s；16 个 RL 样本位置的输出一致：%s。最终 adapter 有 %d 个不同 SHA256 分组，分组为 %s。fixed 的 CPU learner 与其他 MPS learner 的数值结果不得混为同一 adapter；所有组的五次留出分数均为 0.125，未观察到质量提升。" % (
        online_consistent, sample_consistent, len(final_groups),
        "; ".join("`%s`: %s" % (digest[:12], ",".join(runs))
                  for digest, runs in final_groups.items())), "",
              "idle-borrow 两轮均借用 4 个 MPS 批并发生边界回收；elastic-shared 均为 MPS/CPU/MPS/CPU，借用 2 批并发生边界回收。online-priority 的 MPS learner 未与在线请求形成实际回收重叠，0 次是保留的负触发结果；fixed 按定义也为 0。wall 均约 47–48 秒，受 45 秒长请求到达点支配，不能据 wall 排序训练策略。", "",
              "## 隔离、回收与账本", "",
              "每次运行保存三个实例全部 290 个基础 tensor 的流式 SHA256、对象/存储交集、LoRA/AdamW identity、KV tensor/device+storage/bytes、在线输出与 RL 逐题质量。基础权重初末哈希一致、三实例存储交集为零；每个 run 的 8 online + 4 rollout + 5 quality 个 KV 记录均释放。终态要求样本 pending/ready=0、online queue/active=0、MPS owner/waiter=0、活动 KV=0。", "",
              "设备秒按 online、rollout、learner、evaluation 的真实执行区间累计；MPS lease 秒、adapter sync、切换等待和在线 reclaim wait 分列。借用或回收未发生的臂保留零计数；SLO 违例、共享更慢和质量不变均为有效结果。", "",
              "| run | post-cleanup RSS MiB | MPS current MiB | MPS driver MiB | generated/consumed | 终态 KV/MPS owner |",
              "|---|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        post = run["memory"][-1]
        terminal = run["terminal"]
        lines.append("| %s | %.1f | %.3f | %.3f | %d/%d | %d/%s |" % (
            run["run_id"], (post["process_rss_bytes"] or 0) / 2**20,
            post["mps_current_allocated_bytes"] / 2**20,
            post["mps_driver_allocated_bytes"] / 2**20,
            terminal["generated"], terminal["consumed"], terminal["active_kv"],
            terminal["mps_owner"]))
    lines += ["", "`post_cleanup` 是各 `run_arm` 函数内删除模型并调用 `torch.mps.empty_cache()` 后的实际快照，不是进程退出测量。非零 current/driver bytes 原样保留，不改写为零，也不把 RSS 当作可用显存；函数返回和进程结束后的释放不在本记录中宣称。资源守恒验收使用逐操作 KV 释放及终态队列/租约/活动 KV 计数。", "",
              "本单元未执行故障注入、TTL 重派、checkpoint/resume 或跨机恢复；S20-2 留至下一单元。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen2-0.5B"))
    parser.add_argument("--out", type=Path, default=Path("reports/020-shared-pool"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=1)
    parser.add_argument("--held", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    raw_path = args.out / "raw/run.json"
    if args.check:
        data = json.loads(raw_path.read_text())
        validate(data)
        if (args.out / "summary.md").read_text() != report(data):
            raise ValueError("summary does not match raw records")
        print("020: isolation, four arms, events, samples, quality, device seconds, and cleanup agree")
        return
    if raw_path.exists():
        parser.error("refusing to overwrite an existing run")
    prereg = json.loads((args.out / "preregistration.json").read_text())
    training = prereg["training"]
    if (args.seed != prereg["seed"] or args.batches != training["batches"]
            or args.prompts != training["prompts_per_batch"] or args.held != training["held_out_prompts"]
            or args.repeats != prereg["valid_repeats"]):
        parser.error("arguments differ from frozen preregistration")

    import torch
    import transformers
    from transformers import AutoTokenizer

    if not torch.backends.mps.is_available():
        parser.error("this real shared-pool experiment requires MPS")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                              padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    held = task.holdout_prompts("small_add", n=args.held)
    train = task.train_prompts("small_add", n=args.batches * args.prompts, seed=args.seed,
                               exclude={(p["a"], p["b"]) for p in held})
    batches = [train[i:i + args.prompts] for i in range(0, len(train), args.prompts)]
    trace = []
    for spec in prereg["online_trace"]["requests"]:
        entry = dict(spec)
        entry["input_ids"] = exact_input(tokenizer, spec["prompt_tokens"], spec["salt"])
        trace.append(entry)
    source_files = ["experiments/bench/shared_pool.py", "rl/shared_pool.py", "rl/resident.py"]
    sources = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in source_files}
    data = dict(protocol=PROTOCOL, verdict="running", execution="measured_real_model",
                model="Qwen2-0.5B", dtype="float32", torch=torch.__version__,
                transformers=transformers.__version__, seed=args.seed,
                eos_token_id=tokenizer.eos_token_id, max_new_tokens=MAX_NEW_TOKENS,
                lr=LR, temperature=TEMPERATURE, top_p=TOP_P, evaluation=held,
                train_prompts=train, trace=[{k: v for k, v in row.items() if k != "input_ids"}
                                            for row in trace],
                preregistration=prereg, source_sha256=sources, runs=[])
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    try:
        for entry in prereg["run_order"]:
            for arm in entry["arms"]:
                repeat = entry["repeat"]
                run_id = "r%d-%s" % (repeat, arm)
                run = run_arm(arm, repeat, run_id, args.model_dir, tokenizer, trace, batches,
                              held, args.seed, prereg["online_trace"]["observation_window_ms"])
                data["runs"].append(run)
                raw_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
                print(run_id, json.dumps(run["summary"], ensure_ascii=False), flush=True)
        data["verdict"] = "local-pass"
        validate(data)
        raw_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        (args.out / "summary.md").write_text(report(data))
    except BaseException as exc:
        data["verdict"] = "failed"
        data["failure"] = dict(error=type(exc).__name__, message=str(exc))
        raw_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        raise
    print("020 local-pass", len(data["runs"]), "real runs", flush=True)


if __name__ == "__main__":
    main()
