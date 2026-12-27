"""Unified joint-scheduling runner for 015 (FR-1503/FR-1504 substrate).

``run_joint`` replays any task list against a ``DevicePool`` view under any
baseline policy from ``sim.joint.policies``, emitting the same
``bench-event-v1`` stream and request rows as ``sim.engine.simulate`` so the
two engines can be compared trajectory-for-trajectory.  The regression anchor
required by S15-3: ``policy="fcfs-firstfit"`` with standalone-only candidates
reproduces the E7 ``cp1``/``fcfs`` result exactly on the same trace.

Unlike the E7 engine, the placement decision happens *at schedule time* from
the candidate list (order x placement x cooperation granularity together),
and every admission is recorded as an ``hcp-decision-log-v0`` entry.  RL
stage tasks and replan triggers arrive with S15-4; this core stays
inference-only and fail-closed otherwise.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench.metrics import aggregate
from experiments.bench.schema import make_event
from sim.joint import JOINT_DATA_SOURCE, JOINT_SCHEMA_VERSION
from sim.joint import candidates as candidate_gen
from sim.joint import policies
from sim.joint import scheduler
from sim.joint.resource import DevicePool
from sim.joint.schema import (
    JointSchemaError,
    make_decision_entry,
    validate_task,
)
from sim.model import (
    cp1_decode_step_ms,
    cp1_prefill_ms,
    demand_bytes,
    ring_decode_step_ms,
    ring_prefill_ms,
)

_BYTES_PER_MIB = 1048576.0


class _State:
    def __init__(self, pool: DevicePool, model_key: str, slots: int):
        self.pool = pool
        self.model_key = model_key
        self.slots = int(slots)
        self.devices = sorted(pool.device_ids())
        missing = [d for d in self.devices if not pool.supports(d, model_key)]
        if missing:
            raise JointSchemaError(
                "pool devices without model profile %r: %s"
                % (model_key, missing)
            )
        self.bpt = {
            d: int(pool.model_info(d, model_key)["bytes_per_token_all_layers"])
            for d in self.devices
        }
        self.budget_bytes = {
            d: int(round(pool.kv_budget_mib(d, model_key)["value_mib"]
                         * _BYTES_PER_MIB))
            for d in self.devices
        }
        speed = {}
        for d in self.devices:
            prof = pool.speed_profile(d)
            if prof is None:
                raise JointSchemaError("speed profile pending: %s" % d)
            speed[d] = {
                "intercept_ms": prof["intercept_ms"],
                "ms_per_token": prof["ms_per_token"],
                "decode_ms_per_step": prof["decode_ms_per_step"],
            }
        self.speed = speed
        self.active = {d: 0 for d in self.devices}


def _ring_bandwidth_kbytes(pool: DevicePool, devices: Sequence[str]) -> Optional[float]:
    """Conservative ring bandwidth for a group: worst median over ordered pairs."""
    worst: Optional[float] = None
    ordered = sorted(devices)
    for i in range(len(ordered) - 1):
        summary = pool.link_summary(ordered[i], ordered[i + 1])
        if summary is None or summary.get("bytes_per_s_median") is None:
            return None
        kbytes = float(summary["bytes_per_s_median"]) / 1000.0
        if worst is None or kbytes < worst:
            worst = kbytes
    return worst if worst and worst > 0 else None


def run_joint(
    tasks: Sequence[Dict[str, Any]],
    pool: DevicePool,
    *,
    policy: str,
    model_key: str,
    ring: Optional[Dict[str, Any]] = None,
    slots_per_worker: int = 1,
    max_group: int = 3,
    partitions: Optional[Sequence[Sequence[str]]] = None,
    lam: float = 0.0,
    mu: float = 0.0,
    allow_projected: bool = True,
    device_indices: Optional[Dict[str, int]] = None,
    starvation_cap_ms: Optional[int] = 60_000,
    defer_horizon_ms: int = 250,
    periodic_replan_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Simulate ``tasks`` under ``policy``; returns the joint run record."""
    is_l1 = policy == scheduler.L1_POLICY_NAME
    if policy not in policies.JOINT_POLICY_NAMES and not is_l1:
        raise JointSchemaError("unknown joint policy %r" % policy)
    st = _State(pool, model_key, slots_per_worker)
    cooperative = is_l1 or policy in policies._COOPERATIVE_PLANS  # noqa: SLF001
    idx_of = device_indices or {d: i for i, d in enumerate(st.devices)}
    sched = (
        scheduler.L1Scheduler(
            pool, model_key, ring=ring, lam=lam, mu=mu,
            slots_per_worker=slots_per_worker, max_group=max_group,
            starvation_cap_ms=starvation_cap_ms,
            defer_horizon_ms=defer_horizon_ms,
            periodic_replan_ms=periodic_replan_ms,
            allow_projected=allow_projected,
        )
        if is_l1
        else None
    )

    events: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    heap: List[Tuple[float, int, str, Dict[str, Any]]] = []
    seq = 0
    decision_seq = 0
    enqueue_counter = 0

    def push(ts_ms: float, kind: str, payload: Dict[str, Any]) -> None:
        nonlocal seq
        heapq.heappush(heap, (float(ts_ms), seq, kind, payload))
        seq += 1

    def log_decision(now: float, trigger: str, plans: List[Dict[str, Any]],
                     selected_id: Optional[str],
                     reason_codes: List[str]) -> None:
        nonlocal decision_seq
        decision_seq += 1
        decisions.append(
            make_decision_entry(
                "d-%d" % decision_seq,
                int(round(now)),
                trigger,
                pool.revision,
                plans,
                selected_candidate_id=selected_id,
                reason_codes=reason_codes,
            )
        )

    def refresh(entry: Dict[str, Any], now: float) -> None:
        if sched is not None:
            sched.refresh(
                entry, int(round(now)),
                active=st.active, pending_count=len(pending),
            )
            return
        entry["candidates"] = candidate_gen.generate(
            entry["task"], pool, int(round(now)),
            model_key=model_key, ring=ring,
            allow_intra=cooperative, max_group=max_group,
            slots_available={d: st.slots - st.active[d] for d in st.devices},
            pending_tasks={d: len(pending) for d in st.devices},
            lam=lam, mu=mu, allow_projected=allow_projected,
        )

    def try_schedule(now: float, trigger: str) -> None:
        if sched is not None:
            sched.note_replan(int(round(now)))
        while pending:
            for entry in pending:
                refresh(entry, now)
            if sched is not None:
                out = sched.decide(pending, int(round(now)))
                if out is None:
                    return
                entry_index, cand, reason_codes = out
                entry = pending[entry_index]
                if cand["plan"]["action"] == "defer":
                    entry["defer_until_ms"] = cand["plan"]["ready_ms"]
                    sched.log_decision(
                        decisions, now_ms=int(round(now)), trigger=trigger,
                        entry=entry, cand=cand, reason_codes=reason_codes,
                    )
                    continue
                pending.pop(entry_index)
                _admit(entry, cand, now, trigger, reason_codes=reason_codes)
                continue
            choice = policies.decide(policy, pending, partitions=partitions)
            if choice is None:
                return
            entry_index, cand = choice
            entry = pending.pop(entry_index)
            _admit(entry, cand, now, trigger)

    def _admit(entry: Dict[str, Any], cand: Dict[str, Any], now: float,
               trigger: str,
               reason_codes: Optional[List[str]] = None) -> None:
        plan = cand["plan"]
        action = plan["action"]
        row = rows[entry["index"]]
        alloc: List[Tuple[str, int]] = []
        if action == "standalone":
            device = plan["devices"][0]
            demand = demand_bytes(entry["prompt"], entry["max_tokens"],
                                  st.bpt[device])
            alloc.append((device, demand))
            profile = st.speed[device]
            prefill_ms = cp1_prefill_ms(profile, entry["prompt"])
            step_ms = cp1_decode_step_ms(profile)
            domain = "domain%d" % idx_of[device]
            row["planned_mode"] = "cp1"
            row["workers"] = [idx_of[device]]
        elif action == "intra_task":
            devices = plan["devices"]
            chunks = plan["chunks"]
            for device, chunk in zip(devices, chunks):
                alloc.append(
                    (device, demand_bytes(chunk, entry["max_tokens"],
                                          st.bpt[device]))
                )
            bw = _ring_bandwidth_kbytes(pool, devices)
            if bw is None or ring is None:
                raise JointSchemaError("intra plan selected without ring view")
            prefill_ms = ring_prefill_ms(entry["prompt"], chunks, ring, bw)
            step_ms = ring_decode_step_ms(len(devices), ring, bw)
            domain = "ring:" + "+".join(str(idx_of[d]) for d in devices)
            row["planned_mode"] = "ring"
            row["workers"] = [idx_of[d] for d in devices]
            row["chunks"] = list(chunks)
        else:  # pragma: no cover - L0 baselines only choose these two
            raise JointSchemaError("engine cannot execute action %r" % action)

        for device in (d for d, _n in alloc):
            st.active[device] += 1
        pool.commit(
            entry["request_id"],
            {d: nb / _BYTES_PER_MIB for d, nb in alloc},
        )
        ts_ms = int(round(now))
        row["admitted_ms"] = ts_ms
        events.append(make_event(entry["request_id"], "admitted", ts_ms,
                                 domain=domain))
        if sched is not None:
            sched.log_decision(
                decisions, now_ms=int(round(now)), trigger=trigger,
                entry=entry, cand=cand,
                reason_codes=reason_codes or [scheduler.L1_POLICY_NAME, "admit"],
            )
        else:
            log_decision(
                now, trigger,
                [c["plan"] for c in entry["candidates"]],
                plan["candidate_id"],
                reason_codes or [policy, "admit"],
            )
        push(now + prefill_ms, "prefill_done",
             {"index": entry["index"], "step_ms": step_ms, "alloc": alloc})

    # ---- event loop (mirrors sim/engine.py semantics) ----------------------
    for index, task in enumerate(tasks):
        validate_task(task)
        if task["kind"] != "inference":
            raise JointSchemaError(
                "joint engine S15-3 runs inference tasks only; got %r"
                % task["kind"]
            )
        prompt = int(task["prompt_tokens"])
        max_out = int(task["max_output_tokens"])
        rows.append(
            {
                "request_id": task["task_id"],
                # E7's "kind" is the bench workload class (short/long); the
                # hcp domain type lives in the task and decision records.
                "kind": None,
                "prompt_tokens": prompt,
                "max_output_tokens": max_out,
                "slo_ttft_ms": task.get("slo_ttft_ms"),
                "slo_tpot_ms": task.get("slo_tpot_ms"),
                "arrival_ms": int(task["arrival_ms"]),
                "status": None,
                "planned_mode": None,
                "workers": [],
                "chunks": None,
                "admitted_ms": None,
                "first_token_ms": None,
                "finished_ms": None,
                "ttft_ms": None,
                "tpot_ms": None,
            }
        )
        push(float(task["arrival_ms"]), "arrival", {"index": index})

    while heap:
        now, _, kind, payload = heapq.heappop(heap)
        if kind == "arrival":
            row = rows[payload["index"]]
            task = tasks[payload["index"]]
            ts_ms = int(round(now))
            arrival_payload: Dict[str, Any] = {"prompt_tokens": row["prompt_tokens"]}
            if row["kind"] is not None:
                arrival_payload["kind"] = row["kind"]
            events.append(
                make_event(row["request_id"], "arrival", ts_ms, **arrival_payload)
            )
            prompt = row["prompt_tokens"]
            max_out = row["max_output_tokens"]
            if not candidate_gen.static_feasible(task, pool, model_key):
                row["status"] = "rejected"
                row["planned_mode"] = "rejected"
                events.append(
                    make_event(row["request_id"], "rejected", ts_ms,
                               reason="capacity_exceeded")
                )
                reject_plan = candidate_gen.make_reject_plan(
                    task, "capacity_exceeded")
                log_decision(now, "arrival", [reject_plan], None,
                             ["capacity_exceeded"])
                continue
            enqueue_counter += 1
            entry = policies.make_entry(
                task, [],
                seq=enqueue_counter,
                arrival_ms=row["arrival_ms"],
                demand=prompt + max_out,
                slo_ttft_ms=row["slo_ttft_ms"],
                slo_tpot_ms=row["slo_tpot_ms"],
            )
            entry["index"] = payload["index"]
            entry["request_id"] = row["request_id"]
            entry["prompt"] = prompt
            entry["max_tokens"] = max_out
            pending.append(entry)
            try_schedule(now, "arrival")
        elif kind == "prefill_done":
            row = rows[payload["index"]]
            ts_ms = int(round(now))
            row["first_token_ms"] = ts_ms
            row["ttft_ms"] = ts_ms - row["arrival_ms"]
            events.append(make_event(row["request_id"], "first_token", ts_ms))
            steps = max(0, int(row["max_output_tokens"]) - 1)
            push(now + steps * float(payload["step_ms"]), "finished",
                 {"index": payload["index"], "alloc": payload["alloc"]})
        elif kind == "finished":
            row = rows[payload["index"]]
            ts_ms = int(round(now))
            row["finished_ms"] = ts_ms
            row["status"] = "finished"
            output_tokens = int(row["max_output_tokens"])
            events.append(
                make_event(row["request_id"], "finished", ts_ms,
                           output_tokens=output_tokens)
            )
            if row["first_token_ms"] is not None and output_tokens > 1:
                row["tpot_ms"] = (ts_ms - row["first_token_ms"]) / float(
                    output_tokens - 1
                )
            for device, _nbytes in payload["alloc"]:
                st.active[device] -= 1
            pool.release(row["request_id"])
            try_schedule(now, "completion")
        else:  # pragma: no cover - internal kinds only
            raise RuntimeError("unknown internal event kind: %r" % kind)

    warnings: List[str] = []
    if pending:
        warnings.append(
            "simulation ended with %d pending task(s) unscheduled" % len(pending)
        )
    finished = sum(1 for row in rows if row["status"] == "finished")
    rejected = sum(1 for row in rows if row["status"] == "rejected")
    trace_compat = [
        {
            "request_id": row["request_id"],
            "kind": row["kind"],
            "prompt_tokens": row["prompt_tokens"],
            "max_output_tokens": row["max_output_tokens"],
            "slo_ttft_ms": row["slo_ttft_ms"],
            "slo_tpot_ms": row["slo_tpot_ms"],
            "arrival_ms": row["arrival_ms"],
        }
        for row in rows
    ]
    return {
        "schema": JOINT_SCHEMA_VERSION,
        "source": JOINT_DATA_SOURCE,
        "policy": policy,
        "model_key": model_key,
        "slots_per_worker": int(slots_per_worker),
        "events": events,
        "requests": rows,
        "decisions": decisions,
        "summary": {
            "total": len(rows),
            "finished": finished,
            "rejected": rejected,
            "cp1_admitted": sum(1 for row in rows
                                if row["planned_mode"] == "cp1"),
            "ring_admitted": sum(1 for row in rows
                                 if row["planned_mode"] == "ring"),
            "decisions": len(decisions),
            "defers": sum(1 for d in decisions if "defer" in d["reason_codes"]),
            "starvation_caps": sum(
                1 for d in decisions if "starvation_cap" in d["reason_codes"]
            ),
        },
        "metrics": aggregate(trace_compat, events),
        "warnings": warnings,
    }
