"""L0 baseline policies for the 015 unified runner (FR-1503).

Two orthogonal decisions are split out explicitly -- this is the taxonomy the
thesis ablations use:

* **who runs next** (``select``): FCFS head-blocking (isomorphic to
  ``sim/policy.py:73``), E7 ``capacity-greedy`` / ``slo-aware`` ranking keys
  ported verbatim, plus EDD / SRTF ordering;
* **where / how it runs** (``choose_plan``): first-fit over the enumerated
  candidates (the E7 placement), fastest standalone, minimum device count
  among feasible candidates, cost-model argmin, or first-fit inside a static
  partition.

An entry is *admissible* when ``candidates`` contains at least one feasible
``hcp-plan-estimate-v0``.  Selection is deterministic; ties break by
``seq`` then list index.  All policies here use only the current snapshot --
no lookahead (L0).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sim.joint.schema import JointSchemaError

JOINT_POLICY_NAMES = (
    "fcfs-firstfit",
    "capacity-greedy",
    "slo-aware",
    "edd",
    "srtf",
    "fastest-first",
    "min-cp",
    "cost-aware-eft",
    "static-partition",
)

# policies whose plan decision may pick intra_task cooperation
_COOPERATIVE_PLANS = ("min-cp", "cost-aware-eft")


def feasible_candidates(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in entry.get("candidates") or [] if c["feasible"]]


def _deadline_ms(entry: Dict[str, Any]) -> float:
    task = entry["task"]
    if task.get("deadline_ms"):
        return float(entry["arrival_ms"]) + float(task["deadline_ms"])
    if entry.get("slo_ttft_ms"):
        return float(entry["arrival_ms"]) + float(entry["slo_ttft_ms"])
    return float("inf")


def _slo_priority(entry: Dict[str, Any]) -> Tuple[int, float, float]:
    """E7 ``slo-aware`` key (``sim/policy.py:50``) on joint entries."""
    ttft = entry.get("slo_ttft_ms")
    tpot = entry.get("slo_tpot_ms")
    if ttft is not None:
        predicted = float("inf") if tpot is None else float(entry["max_output_tokens"]) * float(tpot)
        return (0, float(entry["arrival_ms"]) + float(ttft), predicted)
    if tpot is not None:
        return (1, float(entry["max_output_tokens"]) * float(tpot), 0.0)
    return (2, 0.0, 0.0)


def _min_finish(entry: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> float:
    return min(c["estimate"]["terms"]["finish_ms"] for c in cands)


def select(policy: str, entries: List[Dict[str, Any]]) -> Optional[int]:
    """Index of the entry that runs next, or ``None`` (nothing admissible)."""
    if policy not in JOINT_POLICY_NAMES:
        raise JointSchemaError("unknown joint policy %r" % policy)
    if not entries:
        return None
    if policy == "fcfs-firstfit":
        return 0 if feasible_candidates(entries[0]) else None
    if policy in ("fastest-first", "min-cp", "cost-aware-eft", "static-partition"):
        # FCFS order; the differentiation lives in choose_plan
        return 0 if feasible_candidates(entries[0]) else None
    if policy == "capacity-greedy":
        best: Optional[int] = None
        best_key: Optional[Tuple[int, int, int]] = None
        for index, entry in enumerate(entries):
            if not feasible_candidates(entry):
                continue
            key = (-int(entry["demand"]), int(entry["seq"]), index)
            if best_key is None or key < best_key:
                best_key, best = key, index
        return best
    if policy == "edd":
        keyed = [
            ((_deadline_ms(e), int(e["seq"]), i), i)
            for i, e in enumerate(entries) if feasible_candidates(e)
        ]
        return min(keyed)[1] if keyed else None
    if policy == "srtf":
        keyed = [
            ((_min_finish(e, feasible_candidates(e)), int(e["seq"]), i), i)
            for i, e in enumerate(entries) if feasible_candidates(e)
        ]
        return min(keyed)[1] if keyed else None
    # slo-aware
    best = None
    best_key: Optional[Tuple[int, float, float, int, int]] = None
    for index, entry in enumerate(entries):
        if not feasible_candidates(entry):
            continue
        rank, primary, secondary = _slo_priority(entry)
        key = (rank, primary, secondary, int(entry["seq"]), index)
        if best_key is None or key < best_key:
            best_key, best = key, index
    return best


def _standalone(cands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in cands if c["plan"]["action"] == "standalone"]


def choose_plan(
    policy: str,
    entry: Dict[str, Any],
    *,
    partitions: Optional[Sequence[Sequence[str]]] = None,
) -> Optional[Dict[str, Any]]:
    """The selected candidate dict for one entry, or ``None``."""
    cands = feasible_candidates(entry)
    if not cands:
        return None
    if policy in ("fcfs-firstfit", "capacity-greedy", "slo-aware", "edd", "srtf"):
        return cands[0]  # enumeration order == sorted device order (first-fit)
    if policy == "fastest-first":
        pool_c = _standalone(cands) or cands
        return min(pool_c, key=lambda c: (c["estimate"]["terms"]["finish_ms"],
                                          c["plan"]["candidate_id"]))
    if policy in _COOPERATIVE_PLANS:
        # EFT is deliberately free of L1 risk and occupancy penalties.
        return min(cands, key=lambda c: (
            len(c["plan"]["devices"]) if policy == "min-cp" else 0,
            c["estimate"]["terms"]["finish_ms"], c["plan"]["candidate_id"],
        ))
    if policy == "static-partition":
        if not partitions:
            raise JointSchemaError("static-partition requires fixed groups")
        group = set(partitions[entry["partition"] if "partition" in entry
                               else int(entry["seq"]) % len(partitions)])
        inside = [c for c in _standalone(cands) if set(c["plan"]["devices"]) <= group]
        return inside[0] if inside else None
    raise JointSchemaError("unknown joint policy %r" % policy)


def decide(
    policy: str,
    entries: List[Dict[str, Any]],
    *,
    partitions: Optional[Sequence[Sequence[str]]] = None,
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """``(entry_index, candidate)`` for the next admission, or ``None``."""
    if policy == "static-partition":
        for index, entry in enumerate(entries):
            choice = choose_plan(policy, entry, partitions=partitions)
            if choice is not None:
                return index, choice
        return None
    index = select(policy, entries)
    if index is None:
        return None
    cand = choose_plan(policy, entries[index], partitions=partitions)
    if cand is None:
        return None
    return index, cand


def make_entry(
    task: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    *,
    seq: int,
    arrival_ms: int,
    demand: int,
    slo_ttft_ms: Optional[int] = None,
    slo_tpot_ms: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "task": task,
        "task_id": task["task_id"],
        "candidates": candidates,
        "seq": int(seq),
        "arrival_ms": int(arrival_ms),
        "demand": int(demand),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_tpot_ms": slo_tpot_ms,
        "max_output_tokens": int(task["max_output_tokens"]),
    }
