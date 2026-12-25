"""Discrete-event scheduler engine for the E7 simulator (FR-1002).

Pure stdlib, model-level only: deterministic heapq event loop over
``arrival -> pending queue -> admitted -> first_token -> finished`` emitting
``bench-event-v1`` records validated by ``experiments.bench.schema``.

Semantics (mirrors docs/specs/010-e7-simulator/{spec,plan}.md):

* Capacity ledger: request demand ``(prompt + max_output) * bytes_per_token``;
  worker budget ``(capacity_mb - reserve_mb) * 1 MiB``.  CP=1 needs one domain
  whose budget fits; ring splits the prompt with ``allocate_by_capacity`` and
  needs every ring domain's ``(chunk_i + max_output) * bytes_per_token`` to
  fit.  A request that does not fit anywhere under the dispatch mode is
  rejected immediately (``reason="capacity_exceeded"``), never queued.
* Busy check: ``active_count < slots_per_worker`` and
  ``used_bytes + demand <= budget`` (ring checks every group member).  Slots
  are a pure concurrency quota -- no compute/bandwidth contention is modelled.
* Scheduling policy: identical selection keys to
  ``rust/src/distributed/policy.rs`` (see ``sim.policy``).
* Service times: see ``sim.model`` (CP=1 empirical fit; ring wire model).
* Determinism: internal times are floats, emitted ``ts_ms`` are
  ``int(round(t))``; heap ties break by insertion sequence.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench.capacity import capacity_geometry
from experiments.bench.metrics import aggregate
from experiments.bench.schema import make_event
from sim import SIM_SCHEMA_VERSION
from sim.config import SimConfig
from sim.model import (
    cp1_decode_step_ms,
    cp1_prefill_ms,
    demand_bytes,
    ring_decode_step_ms,
    ring_plan,
    ring_prefill_ms,
)
from sim.policy import PendingView, select

_PROFILE_KEYS = ("intercept_ms", "ms_per_token", "decode_ms_per_step")


def _resolve_parameters(
    config: SimConfig, calibration: Dict[str, Any]
) -> Tuple[Dict[str, Dict[str, Any]], int, Optional[Dict[str, Any]], Optional[float]]:
    """Validate calibration against ``config``; return resolved parameters."""
    profiles = calibration.get("profiles") or {}
    used_profiles: Dict[str, Dict[str, Any]] = {}
    for worker in config.workers:
        if worker.profile not in profiles:
            raise ValueError(
                "calibration has no profile %r (available: %s)"
                % (worker.profile, ", ".join(sorted(profiles)) or "none")
            )
        profile = profiles[worker.profile]
        for key in _PROFILE_KEYS:
            if profile.get(key) is None:
                raise ValueError(
                    "profile %r is missing %r" % (worker.profile, key)
                )
        if float(profile["decode_ms_per_step"]) < 0.0:
            raise ValueError(
                "profile %r decode_ms_per_step must be >= 0" % worker.profile
            )
        used_profiles[worker.profile] = profile

    capacity = calibration.get("capacity") or {}
    bytes_per_token = capacity.get("bytes_per_token")
    if bytes_per_token is None:
        bytes_per_token = capacity_geometry()["bytes_per_token_all_layers"]
    bytes_per_token = int(bytes_per_token)
    if bytes_per_token <= 0:
        raise ValueError("bytes_per_token must be > 0")

    ring: Optional[Dict[str, Any]] = calibration.get("ring") or None
    needs_ring = config.dispatch_mode in ("ring", "adaptive")
    if needs_ring:
        if not ring:
            raise ValueError(
                "dispatch_mode %r requires calibration 'ring' parameters"
                % config.dispatch_mode
            )
        for key in ("layers", "wire_bytes_per_token_per_layer"):
            if ring.get(key) is None:
                raise ValueError("calibration ring is missing %r" % key)

    bandwidth: Optional[float] = None
    if config.bandwidth_kbytes_per_s is not None:
        bandwidth = float(config.bandwidth_kbytes_per_s)
    elif ring and ring.get("effective_bandwidth_kbytes_per_s") is not None:
        bandwidth = float(ring["effective_bandwidth_kbytes_per_s"])
    if needs_ring and bandwidth is None:
        raise ValueError(
            "bandwidth_kbytes_per_s is required when calibration ring."
            "effective_bandwidth_kbytes_per_s is absent"
        )
    if bandwidth is not None and bandwidth <= 0.0:
        raise ValueError("bandwidth_kbytes_per_s must be > 0")
    return used_profiles, bytes_per_token, ring, bandwidth


def simulate(
    trace: Sequence[Dict[str, Any]],
    config: SimConfig,
    calibration: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the discrete-event simulation; return events/requests/summary."""
    config.validate()
    profiles, bytes_per_token, ring, bandwidth = _resolve_parameters(
        config, calibration
    )
    records = list(trace)

    n_workers = len(config.workers)
    budgets = [w.budget_bytes() for w in config.workers]
    slots = int(config.slots_per_worker)
    group = config.ring_group_indices()
    group_budgets = [budgets[i] for i in group]
    ring_k = len(group)
    active_counts = [0] * n_workers
    used_bytes = [0] * n_workers

    events: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    index_by_id: Dict[str, int] = {}
    heap: List[Tuple[float, int, str, Dict[str, Any]]] = []
    seq = 0

    def push(ts_ms: float, kind: str, payload: Dict[str, Any]) -> None:
        nonlocal seq
        heapq.heappush(heap, (float(ts_ms), seq, kind, payload))
        seq += 1

    for idx, rec in enumerate(records):
        rid = str(rec["request_id"])
        if rid in index_by_id:
            raise ValueError("duplicate request_id in trace: %r" % rid)
        index_by_id[rid] = idx
        prompt_tokens = int(rec["prompt_tokens"])
        max_output_tokens = int(rec["max_output_tokens"])
        if prompt_tokens <= 0:
            raise ValueError("request %r prompt_tokens must be > 0" % rid)
        if max_output_tokens < 0:
            raise ValueError(
                "request %r max_output_tokens must be >= 0" % rid
            )
        arrival_ms = int(rec["arrival_ms"])
        rows.append(
            {
                "request_id": rid,
                "kind": rec.get("kind"),
                "prompt_tokens": prompt_tokens,
                "max_output_tokens": max_output_tokens,
                "slo_ttft_ms": rec.get("slo_ttft_ms"),
                "slo_tpot_ms": rec.get("slo_tpot_ms"),
                "arrival_ms": arrival_ms,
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
        push(float(arrival_ms), "arrival", {"index": idx})

    warnings: List[str] = []
    if slots > 1:
        warnings.append(
            "slots_per_worker=%d is modelled as a pure concurrency quota; "
            "no compute or bandwidth contention/slowdown is modelled" % slots
        )

    def admissible(entry: Dict[str, Any]) -> bool:
        if entry["mode"] == "cp1":
            demand = entry["demand"]
            for i in range(n_workers):
                if active_counts[i] < slots and used_bytes[i] + demand <= budgets[i]:
                    return True
            return False
        demands = entry["ring_demands"]
        for pos, i in enumerate(group):
            if active_counts[i] >= slots or used_bytes[i] + demands[pos] > budgets[i]:
                return False
        return True

    def choose_cp1_worker(entry: Dict[str, Any]) -> Optional[int]:
        demand = entry["demand"]
        for i in range(n_workers):
            if active_counts[i] < slots and used_bytes[i] + demand <= budgets[i]:
                return i
        return None

    def admit(entry: Dict[str, Any], now: float) -> None:
        row = rows[entry["index"]]
        alloc: List[Tuple[int, int]] = []
        if entry["mode"] == "cp1":
            worker_index = choose_cp1_worker(entry)
            if worker_index is None:  # pragma: no cover - guarded by admissible()
                raise RuntimeError("cp1 admission without a free worker")
            alloc.append((worker_index, int(entry["demand"])))
            spec = config.workers[worker_index]
            profile = profiles[spec.profile]
            prefill_ms = cp1_prefill_ms(
                profile, entry["prompt_tokens"], spec.speed_scale
            )
            step_ms = cp1_decode_step_ms(profile, spec.speed_scale)
            domain = "domain%d" % worker_index
            row["workers"] = [worker_index]
        else:
            demands = entry["ring_demands"]
            for pos, worker_index in enumerate(group):
                alloc.append((worker_index, int(demands[pos])))
            prefill_ms = ring_prefill_ms(
                entry["prompt_tokens"], entry["chunks"], ring, float(bandwidth)
            )
            step_ms = ring_decode_step_ms(ring_k, ring, float(bandwidth))
            domain = "ring:" + "+".join(str(i) for i in group)
            row["workers"] = list(group)
            row["chunks"] = list(entry["chunks"])
        for worker_index, bytes_used in alloc:
            active_counts[worker_index] += 1
            used_bytes[worker_index] += bytes_used
        ts_ms = int(round(now))
        row["planned_mode"] = entry["mode"]
        row["admitted_ms"] = ts_ms
        events.append(
            make_event(entry["request_id"], "admitted", ts_ms, domain=domain)
        )
        push(
            now + prefill_ms,
            "prefill_done",
            {
                "index": entry["index"],
                "step_ms": step_ms,
                "alloc": alloc,
            },
        )

    def try_schedule(now: float) -> None:
        while pending:
            views = [
                PendingView(
                    request_id=entry["request_id"],
                    prompt_tokens=entry["prompt_tokens"],
                    max_tokens=entry["max_tokens"],
                    slo_ttft_ms=entry["slo_ttft_ms"],
                    slo_tpot_ms=entry["slo_tpot_ms"],
                    enqueue_seq=entry["enqueue_seq"],
                    enqueue_ms=entry["enqueue_ms"],
                    admissible_now=admissible(entry),
                )
                for entry in pending
            ]
            choice = select(config.policy, views)
            if choice is None:
                return
            admit(pending.pop(choice), now)

    enqueue_counter = 0
    while heap:
        now, _, kind, payload = heapq.heappop(heap)
        if kind == "arrival":
            idx = payload["index"]
            row = rows[idx]
            ts_ms = int(round(now))
            arrival_payload: Dict[str, Any] = {
                "prompt_tokens": row["prompt_tokens"]
            }
            if row["kind"] is not None:
                arrival_payload["kind"] = row["kind"]
            events.append(
                make_event(row["request_id"], "arrival", ts_ms, **arrival_payload)
            )
            prompt = row["prompt_tokens"]
            max_out = row["max_output_tokens"]
            demand = demand_bytes(prompt, max_out, bytes_per_token)
            plan: Optional[Dict[str, List[int]]] = None
            if config.dispatch_mode in ("ring", "adaptive"):
                plan = ring_plan(prompt, max_out, group_budgets, bytes_per_token)
            if config.dispatch_mode == "cp1":
                mode: Optional[str] = (
                    "cp1" if any(demand <= b for b in budgets) else None
                )
            elif config.dispatch_mode == "ring":
                mode = "ring" if plan is not None else None
            else:
                if any(demand <= b for b in budgets):
                    mode = "cp1"
                elif plan is not None:
                    mode = "ring"
                else:
                    mode = None
            if mode is None:
                row["status"] = "rejected"
                row["planned_mode"] = "rejected"
                events.append(
                    make_event(
                        row["request_id"],
                        "rejected",
                        ts_ms,
                        reason="capacity_exceeded",
                    )
                )
                continue
            enqueue_counter += 1
            entry: Dict[str, Any] = {
                "index": idx,
                "request_id": row["request_id"],
                "prompt_tokens": prompt,
                "max_tokens": max_out,
                "slo_ttft_ms": row["slo_ttft_ms"],
                "slo_tpot_ms": row["slo_tpot_ms"],
                "enqueue_seq": enqueue_counter,
                "enqueue_ms": ts_ms,
                "mode": mode,
                "demand": demand,
                "chunks": None,
                "ring_demands": None,
            }
            if mode == "ring":
                entry["chunks"] = list(plan["chunks"])
                entry["ring_demands"] = list(plan["demands"])
            pending.append(entry)
            try_schedule(now)
        elif kind == "prefill_done":
            idx = payload["index"]
            row = rows[idx]
            ts_ms = int(round(now))
            row["first_token_ms"] = ts_ms
            row["ttft_ms"] = ts_ms - row["arrival_ms"]
            events.append(make_event(row["request_id"], "first_token", ts_ms))
            steps = max(0, int(row["max_output_tokens"]) - 1)
            push(
                now + steps * float(payload["step_ms"]),
                "finished",
                {"index": idx, "alloc": payload["alloc"]},
            )
        elif kind == "finished":
            idx = payload["index"]
            row = rows[idx]
            ts_ms = int(round(now))
            row["finished_ms"] = ts_ms
            row["status"] = "finished"
            output_tokens = int(row["max_output_tokens"])
            events.append(
                make_event(
                    row["request_id"], "finished", ts_ms, output_tokens=output_tokens
                )
            )
            if row["first_token_ms"] is not None and output_tokens > 1:
                row["tpot_ms"] = (ts_ms - row["first_token_ms"]) / float(
                    output_tokens - 1
                )
            for worker_index, bytes_used in payload["alloc"]:
                active_counts[worker_index] -= 1
                used_bytes[worker_index] -= bytes_used
            try_schedule(now)
        else:  # pragma: no cover - internal event kinds only
            raise RuntimeError("unknown internal event kind: %r" % kind)

    if pending:
        warnings.append(
            "simulation ended with %d pending request(s) unscheduled" % len(pending)
        )
    finished = sum(1 for row in rows if row["status"] == "finished")
    rejected = sum(1 for row in rows if row["status"] == "rejected")
    cp1_admitted = sum(1 for row in rows if row["planned_mode"] == "cp1")
    ring_admitted = sum(1 for row in rows if row["planned_mode"] == "ring")
    summary = {
        "total": len(rows),
        "finished": finished,
        "rejected": rejected,
        "cp1_admitted": cp1_admitted,
        "ring_admitted": ring_admitted,
    }
    return {
        "schema": SIM_SCHEMA_VERSION,
        "config": config.to_dict(),
        "events": events,
        "requests": rows,
        "summary": summary,
        "warnings": warnings,
    }


def simulate_with_metrics(
    trace: Sequence[Dict[str, Any]],
    config: SimConfig,
    calibration: Dict[str, Any],
) -> Dict[str, Any]:
    """Run ``simulate`` and attach ``metrics`` via ``bench.metrics.aggregate``."""
    result = simulate(trace, config, calibration)
    result["metrics"] = aggregate(list(trace), result["events"])
    return result
