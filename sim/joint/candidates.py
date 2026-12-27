"""Plan-candidate generation for 015 (FR-1503 support, FR-1504 core input).

Enumerates the schedulable option space for one task against the current
``DevicePool`` view -- order, placement and cooperation granularity are
generated *together* (this is the gap ``sim/engine.py:288-303`` never crossed:
the E7 path is fixed at arrival time and placement is first-fit only).

Shapes follow the E7 validated primitives: intra-task chunks reuse
``allocate_by_capacity`` (largest-remainder, same as E7 ring plans) and only
splits that fit every member's KV budget are emitted, so the candidate list
stays small and every entry carries an ``hcp-plan-estimate-v0`` from
``cost.estimate`` with provenance tags.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

from experiments.bench.capacity import allocate_by_capacity
from sim.joint import cost
from sim.joint.resource import DevicePool
from sim.joint.schema import (
    JointSchemaError,
    make_plan_candidate,
    validate_task,
)

_BYTES_PER_MIB = 1048576.0

_SOURCE_ALIASES = {"e7-calibration": "calibrated"}
_VALID_SOURCES = ("measured", "calibrated", "projected", "historical",
                  "profile_pending")


def candidate_id(action: str, devices: Sequence[str]) -> str:
    return "c-%s-%s" % (action, "+".join(devices) if devices else "none")


def _tag(raw: Any) -> str:
    text = str(raw) if raw is not None else "calibrated"
    if text in _VALID_SOURCES:
        return text
    return _SOURCE_ALIASES.get(text, "projected")


def _params_source(est: Dict[str, Any]) -> Dict[str, str]:
    """Provenance per predicted term, derived from the estimate's param tags."""
    params = est.get("params") or {}
    compute_src = "projected"
    for key, entry in sorted(params.items()):
        if key.endswith(".ms_per_token"):
            compute_src = _tag(entry.get("source"))
            break
    comm_src = "calibrated"
    for key, entry in sorted(params.items()):
        if key.startswith("link."):
            comm_src = _tag(entry.get("source"))
            break
    out = {
        "queue_ms": "projected",
        "compute_ms": compute_src,
        "sync_ms": comm_src,
        "setup_ms": "projected",
        "mem_peak_mib": "measured",
        "occupied_device_seconds": compute_src,
        "finish_ms": compute_src,
    }
    if est["terms"].get("comm_ms", 0.0) > 0:
        out["comm_ms"] = comm_src
    if est["terms"].get("migrate_ms", 0.0) > 0:
        out["migrate_ms"] = comm_src
    if any(e.get("source") == "projected" for e in params.values()):
        out["mem_peak_mib"] = "projected"
    return out


def _pack(task: Dict[str, Any], est: Dict[str, Any], *, action: str,
          devices: Sequence[str], chunks: Optional[Sequence[int]] = None,
          ready_ms: Optional[int] = None) -> Dict[str, Any]:
    """Turn one estimate into the matching validated plan candidate."""
    kwargs: Dict[str, Any] = {
        "candidate_id": est["candidate_id"],
        "task_id": task["task_id"],
        "action": action,
        "feasible": est["feasible"],
        "params_source": _params_source(est),
    }
    if action == "defer":
        kwargs["ready_ms"] = int(ready_ms)
    else:
        kwargs["devices"] = list(devices)
        kwargs["predicted"] = dict(est["terms"])
        if chunks is not None:
            kwargs["chunks"] = list(chunks)
    if not est["feasible"]:
        reasons = est.get("reject_reasons") or []
        kwargs["reject_reason"] = ";".join(reasons) or "infeasible"
    return make_plan_candidate(**kwargs)


def _estimate(task, shape, pool, now_ms, **kw) -> Dict[str, Any]:
    return cost.estimate(task, shape, pool, now_ms, **kw)


def generate(
    task: Dict[str, Any],
    pool: DevicePool,
    now_ms: int,
    *,
    model_key: Optional[str] = None,
    ring: Optional[Dict[str, Any]] = None,
    devices: Optional[Sequence[str]] = None,
    allow_intra: bool = True,
    max_group: int = 3,
    allow_defer: bool = False,
    defer_ready_ms: Optional[int] = None,
    queue_ms: float = 0.0,
    slots_available: Optional[Dict[str, int]] = None,
    pending_tasks: Optional[Dict[str, int]] = None,
    lam: float = 0.0,
    mu: float = 0.0,
    allow_projected: bool = False,
) -> List[Dict[str, Any]]:
    """One dict per candidate: ``{"plan", "estimate", "feasible"}``.

    Deterministic: devices and groups are enumerated in sorted order and
    candidate ids are keyed by ``(action, devices)``, so the same pool view
    and task always produce a byte-identical list (replay requirement).
    """
    validate_task(task)
    mk = model_key or task.get("model_key")
    if not mk:
        raise JointSchemaError("candidate generation needs model_key")
    allowed = set(pool.device_ids())
    if devices is not None:
        unknown = set(devices) - allowed
        if unknown:
            raise JointSchemaError(
                "unknown devices in restriction: %s" % sorted(unknown)
            )
        allowed &= set(devices)
    supported = sorted(d for d in allowed if pool.supports(d, mk))

    shared = {
        "ring": ring,
        "model_key": mk,
        "queue_ms": queue_ms,
        "slots_available": slots_available,
        "pending_tasks": pending_tasks,
        "lam": lam,
        "mu": mu,
        "allow_projected": allow_projected,
    }
    out: List[Dict[str, Any]] = []

    for device_id in supported:
        shape = _shape(task, "standalone", [device_id])
        est = _estimate(task, shape, pool, now_ms, **shared)
        plan = _pack(task, est, action="standalone", devices=[device_id])
        out.append({"plan": plan, "estimate": est, "feasible": est["feasible"]})

    if allow_intra and ring is not None and len(supported) >= 2:
        budgets = {
            d: pool.kv_budget_mib(d, mk)["value_mib"] for d in supported
        }
        load = cost._token_load(task, mk)
        prompt = int(load["prompt"])
        output = int(load["output"])
        for group in _groups(supported, max_group):
            group_sorted = sorted(group)
            chunk_map = _chunks(prompt, group_sorted, budgets)
            if chunk_map is None:
                continue
            bpt = pool.model_info(group_sorted[0], mk)[
                "bytes_per_token_all_layers"
            ]
            if any(
                pool.model_info(d, mk)["bytes_per_token_all_layers"] != bpt
                for d in group_sorted
            ):
                raise JointSchemaError(
                    "heterogeneous bytes-per-token in one ring group "
                    "unsupported in v0"
                )
            if not _group_fits(chunk_map, output, bpt, budgets, group_sorted):
                continue
            shape = _shape(
                task, "intra_task", group_sorted,
                chunks=[chunk_map[d] for d in group_sorted],
            )
            est = _estimate(task, shape, pool, now_ms, **shared)
            plan = _pack(
                task, est, action="intra_task", devices=group_sorted,
                chunks=[chunk_map[d] for d in group_sorted],
            )
            out.append({"plan": plan, "estimate": est, "feasible": est["feasible"]})

    if allow_defer and defer_ready_ms is not None:
        shape = _shape(task, "defer", [], ready_ms=int(defer_ready_ms))
        est = _estimate(task, shape, pool, now_ms, queue_ms=queue_ms)
        plan = _pack(task, est, action="defer", devices=[],
                     ready_ms=int(defer_ready_ms))
        out.append({"plan": plan, "estimate": est, "feasible": est["feasible"]})
    return out


def make_reject_plan(task: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """The explicit ``reject`` candidate (used for arrival-time rejections)."""
    return make_plan_candidate(
        candidate_id("reject", []), task["task_id"], "reject",
        reject_reason=reason,
    )


def _shape(task, action: str, devices: List[str],
           chunks: Optional[List[int]] = None,
           ready_ms: Optional[int] = None) -> Dict[str, Any]:
    plan: Dict[str, Any] = {
        "schema": "hcp-plan-candidate-v0",
        "candidate_id": candidate_id(action, devices),
        "task_id": task["task_id"],
        "action": action,
        "devices": list(devices),
        "feasible": True,
        "slots": 1,
    }
    if chunks is not None:
        plan["chunks"] = list(chunks)
    if ready_ms is not None:
        plan["ready_ms"] = int(ready_ms)
    return plan


def _groups(supported: List[str], max_group: int):
    for size in range(2, min(max_group, len(supported)) + 1):
        for combo in combinations(supported, size):
            yield combo


def _chunks(prompt: int, devices: List[str],
            budgets_mib: Dict[str, float]) -> Optional[Dict[str, int]]:
    if prompt < len(devices):
        return None
    caps = [int(budgets_mib[d] * _BYTES_PER_MIB) for d in devices]
    try:
        alloc = allocate_by_capacity(prompt, caps)
    except ValueError:
        return None
    return dict(zip(devices, alloc))


def _group_fits(chunk_map, output: int, bpt: float, budgets_mib: Dict[str, float],
                group: Sequence[str]) -> bool:
    for device_id in group:
        demand_bytes = (chunk_map[device_id] + output) * bpt
        if demand_bytes > budgets_mib[device_id] * _BYTES_PER_MIB:
            return False
    return True


def static_feasible(
    task: Dict[str, Any],
    pool: DevicePool,
    model_key: str,
    *,
    devices: Optional[Sequence[str]] = None,
) -> bool:
    """E7-style arrival check: does the full demand fit any single budget?"""
    load = cost._token_load(task, model_key)
    demand = load["prompt"] + load["output"]
    for device_id in pool.device_ids():
        if devices is not None and device_id not in devices:
            continue
        if not pool.supports(device_id, model_key):
            continue
        bpt = pool.model_info(device_id, model_key)["bytes_per_token_all_layers"]
        budget = pool.kv_budget_mib(device_id, model_key)["value_mib"]
        if demand * bpt <= budget * _BYTES_PER_MIB:
            return True
    return False
