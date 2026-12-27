"""Exact offline optimum for small instances (FR-1503).

Brute-force over (placement x per-device order x reject) on a *simplified*
abstraction -- constant per-(task, device) service times, exclusive device
occupancy, no communication -- which is exactly the model the joint runner
reduces to when slots=1 and plans are standalone.  The optimum of this
abstraction is a valid lower bound for heuristic policies run on the same
service matrix, which is what the S15-3 DoD asserts.

Scale is guarded hard (default <= 4 tasks x <= 3 devices): the enumeration is
O((n+1)^m * prod(k_i!)) and must never be pointed at experiment-sized traces.
"""

from __future__ import annotations

from itertools import permutations, product
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sim.joint.schema import JointSchemaError

OFFLINE_SCHEMA_VERSION = "hcp-offline-optimum-v0"

DEFAULT_MAX_TASKS = 4
DEFAULT_MAX_DEVICES = 3
DEFAULT_REJECT_PENALTY_MS = 10 ** 12


def _check_scale(
    task_ids: Sequence[str],
    device_ids: Sequence[str],
    max_tasks: int,
    max_devices: int,
) -> None:
    if len(task_ids) > max_tasks:
        raise JointSchemaError(
            "offline optimum scale guard: %d tasks > %d (use a heuristic)"
            % (len(task_ids), max_tasks)
        )
    if len(device_ids) > max_devices:
        raise JointSchemaError(
            "offline optimum scale guard: %d devices > %d (use a heuristic)"
            % (len(device_ids), max_devices)
        )


def _simulate_order(
    order: Sequence[str],
    arrival_ms: Dict[str, int],
    service_ms: Dict[str, Dict[str, float]],
    device: str,
) -> Dict[str, int]:
    finishes: Dict[str, int] = {}
    clock = 0
    for task_id in order:
        start = max(clock, int(arrival_ms[task_id]))
        clock = start + int(round(service_ms[task_id][device]))
        finishes[task_id] = clock
    return finishes


def optimum(
    task_ids: Sequence[str],
    service_ms: Dict[str, Dict[str, Optional[float]]],
    *,
    arrival_ms: Optional[Dict[str, int]] = None,
    device_ids: Optional[Sequence[str]] = None,
    max_tasks: int = DEFAULT_MAX_TASKS,
    max_devices: int = DEFAULT_MAX_DEVICES,
    reject_penalty_ms: float = DEFAULT_REJECT_PENALTY_MS,
) -> Dict[str, Any]:
    """Minimum total completion time (rejects cost ``reject_penalty_ms``).

    ``service_ms[task][device]`` is ``None`` when the task cannot run there.
    Deterministic: candidates are scanned in sorted order and the first
    minimal key wins, so equal-cost optima resolve identically per run.
    """
    task_ids = sorted(set(task_ids))
    if not task_ids:
        raise JointSchemaError("offline optimum needs at least one task")
    devices = sorted(set(device_ids) if device_ids is not None
                     else {d for t in task_ids for d in (service_ms.get(t) or {})})
    _check_scale(task_ids, devices, max_tasks, max_devices)
    arrivals = {t: int((arrival_ms or {}).get(t, 0)) for t in task_ids}
    for task_id in task_ids:
        row = service_ms.get(task_id)
        if not isinstance(row, dict) or not row:
            raise JointSchemaError("service_ms missing task %r" % task_id)
        for device in devices:
            value = row.get(device)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise JointSchemaError(
                    "service_ms[%s][%s] must be null or >= 0" % (task_id, device)
                )

    choices: List[List[Tuple[str, Optional[str]]]] = []
    for task_id in task_ids:
        opts: List[Tuple[str, Optional[str]]] = [
            ("run", d) for d in devices
            if service_ms[task_id].get(d) is not None
        ]
        opts.append(("reject", None))
        choices.append(opts)

    best_key: Optional[Tuple[float, Tuple[Any, ...]]] = None
    best_record: Optional[Dict[str, Any]] = None
    for combo in product(*choices):
        assignment = {task_ids[i]: combo[i] for i in range(len(task_ids))}
        rejected = sorted(t for t, (kind, _) in assignment.items() if kind == "reject")
        objective = reject_penalty_ms * len(rejected)
        finishes: Dict[str, Optional[int]] = {t: None for t in rejected}
        orders: Dict[str, List[str]] = {}
        for task_id, (kind, device) in assignment.items():
            if kind == "reject":
                continue
            orders.setdefault(device, []).append(task_id)
        for device in sorted(orders):
            placed = sorted(orders[device])
            best_dev: Optional[Tuple[float, Tuple[str, ...], Dict[str, int]]] = None
            for order in permutations(placed):
                dev_finishes = _simulate_order(order, arrivals, service_ms, device)
                total = sum(dev_finishes.values())
                key = (total, order)
                if best_dev is None or key < (best_dev[0], best_dev[1]):
                    best_dev = (total, order, dev_finishes)
            objective += best_dev[0]
            for task_id, value in best_dev[2].items():
                finishes[task_id] = value
        tie = tuple(
            (t,) + assignment[t] for t in task_ids
        )
        key = (objective, tie)
        if best_key is None or key < best_key:
            best_key = key
            best_record = {
                "schema": OFFLINE_SCHEMA_VERSION,
                "objective_ms": objective,
                "rejected": rejected,
                "assignment": {
                    t: assignment[t][1] for t in task_ids if assignment[t][0] == "run"
                },
                "order": {
                    d: sorted(orders[d]) for d in sorted(orders)
                },
                "finish_ms": {t: finishes.get(t) for t in task_ids},
                "params": {
                    "reject_penalty_ms": reject_penalty_ms,
                    "max_tasks": max_tasks,
                    "max_devices": max_devices,
                },
            }
    return best_record
