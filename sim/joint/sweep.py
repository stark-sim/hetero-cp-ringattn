"""V1 sweep: scenario grid, decision-divergence gate, ablation arms (FR-1505).

One grid answers three questions with numbers, not prose:

* **divergence gate** -- within each cell (variant x mix), do distinct
  policies produce distinct decision sequences?  No divergence -> no policy
  benefit may be claimed (plan.md §3);
* **load-shape dependence** -- do rankings flip across cells (reverse
  arrivals, batch mix), i.e. is any "best policy" claim conditional?
* **ablations** -- removing one L1 ingredient at a time (externality lam,
  risk mu, cooperation groups, starvation cap) shows *who benefits and who
  is delayed*, and whether gains depend on starving hard tasks.

Metrics are stdlib-only: per-class TTFT percentiles (nearest-rank), SLO
counts from ``bench.metrics.aggregate``, device-seconds and decision counts
from the joint run record.  Everything here is deterministic; wall-time is
deliberately excluded (machine noise, not a scheduling quantity).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sim.joint import joint_engine, policies, replay, scenarios, scheduler

SWEEP_SCHEMA_VERSION = "hcp-joint-sweep-v1"

VARIANTS: Tuple[str, ...] = ("forward", "reverse")
BATCH_COUNTS: Tuple[int, ...] = (0, 1, 2)

ALL_POLICIES = list(policies.JOINT_POLICY_NAMES) + [scheduler.L1_POLICY_NAME]

# L1 ingredient ablations: name -> kwargs override on top of the base arm
_BASE_L1 = {"lam": 1.0, "mu": 0.5, "max_group": 3, "starvation_cap_ms": 60_000}
ABLATION_ARMS: Dict[str, Dict[str, Any]] = {
    "l1-base": {},
    "l1-no-externality": {"lam": 0.0},
    "l1-no-risk": {"mu": 0.0},
    "l1-no-coop": {"max_group": 1},
    "l1-no-starvation-cap": {"starvation_cap_ms": None},
}


def _pctl(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(-(-q * len(ordered) // 100)) - 1))
    return ordered[idx]


def run_metrics(
    run: Dict[str, Any], tasks: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Headline metrics for one joint run record."""
    by_id = {t["task_id"]: t for t in tasks}
    rows = run["requests"]
    ttft_by_class: Dict[str, List[float]] = {}
    wait_max = 0
    device_seconds = 0.0
    slo = {"met": 0, "violated": 0, "no_slo": 0}
    for row in rows:
        task = by_id[row["request_id"]]
        cls = task.get("load_class") or "unknown"
        if row["ttft_ms"] is not None:
            ttft_by_class.setdefault(cls, []).append(float(row["ttft_ms"]))
            slo_ms = row.get("slo_ttft_ms")
            if slo_ms is None:
                slo["no_slo"] += 1
            elif float(row["ttft_ms"]) <= float(slo_ms):
                slo["met"] += 1
            else:
                slo["violated"] += 1
        if row["admitted_ms"] is not None:
            wait_max = max(wait_max, int(row["admitted_ms"]) - int(row["arrival_ms"]))
        if row["admitted_ms"] is not None and row["finished_ms"] is not None:
            device_seconds += (
                float(row["finished_ms"] - row["admitted_ms"])
                * max(1, len(row["workers"])) / 1000.0
            )
    metrics = run["metrics"]
    finished = [r for r in rows if r["finished_ms"] is not None]
    return {
        "summary": dict(run["summary"]),
        "slo": slo,
        "ttft_by_class": {
            cls: {
                "n": len(vals),
                "p50": _pctl(vals, 50),
                "p99": _pctl(vals, 99),
                "max": max(vals) if vals else None,
            }
            for cls, vals in sorted(ttft_by_class.items())
        },
        "wait_max_ms": wait_max,
        "device_seconds": round(device_seconds, 3),
        "makespan_ms": (
            max(r["finished_ms"] for r in finished) if finished else None
        ),
        "sum_finish_ms": sum(r["finished_ms"] for r in finished),
        "goodput_per_s": metrics["throughput"]["goodput_per_s"],
        "fingerprint": [list(step) for step in scenarios.sequence_of(run)
                        if step[1] is None or "defer" not in step[1]],
        "partitions": run["partitions"],
        "l1_weights": run["l1_weights"],
    }


def sweep(
    *,
    scenario_name: str = "scn-contention-01",
    variants: Sequence[str] = VARIANTS,
    batch_counts: Sequence[int] = BATCH_COUNTS,
    policies_list: Sequence[str] = ALL_POLICIES,
    engine_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full V1 grid; returns the ``hcp-joint-sweep-v1`` record."""
    engine_kwargs = {**_BASE_L1, **(engine_kwargs or {})}
    cells: List[Dict[str, Any]] = []
    gates: Dict[str, Any] = {}
    flips: List[Dict[str, Any]] = []
    previous = {}
    for variant in variants:
        for batch_count in batch_counts:
            sc = scenarios.scenario(
                scenario_name, reverse_arrivals=variant == "reverse", batch_count=batch_count
            )
            runs: Dict[str, Dict[str, Any]] = {}
            by_policy: Dict[str, Any] = {}
            for policy in policies_list:
                run = joint_engine.run_joint(
                    sc["tasks"], sc["pool"], policy=policy,
                    model_key=sc["model_key"], ring=sc["ring"],
                    device_indices=sc["device_indices"], **engine_kwargs,
                )
                runs[policy] = run
                by_policy[policy] = run_metrics(run, sc["tasks"])
            fingerprints = {
                p: tuple(tuple(s) for s in m["fingerprint"])
                for p, m in by_policy.items()
            }
            distinct = len(set(fingerprints.values()))
            gate_key = "%s/batch%d" % (variant, batch_count)
            gates[gate_key] = {
                "distinct_decision_sequences": distinct,
                "policies": len(policies_list),
                "pass": distinct >= 2,
            }
            # Never rank partial work by a sum over only the successes.
            totals = {p: m["sum_finish_ms"] for p, m in by_policy.items()
                      if m["summary"]["finished"] == len(sc["tasks"])}
            best = sorted(p for p, total in totals.items() if total == min(totals.values()))
            # Compare pairs changing only one dimension. Ties have no sign.
            for (v, b), (other_key, other) in previous.items():
                if v != variant and b != batch_count:
                    continue
                for left, right in combinations(sorted(totals.keys() & other.keys()), 2):
                    if (totals[left] - totals[right]) * (other[left] - other[right]) < 0:
                        flips.append({"from_cell": other_key, "to_cell": gate_key,
                                      "pair": [left, right]})
            previous[variant, batch_count] = gate_key, totals
            loss = None
            if len(sc["tasks"]) <= 5:
                # keep the exact enumeration inside the documented guard
                loss = replay.scheduling_loss(
                    runs,
                    [t["task_id"] for t in sc["tasks"]],
                    scenarios.service_matrix(
                        sc["tasks"], sc["pool"], sc["model_key"]
                    ),
                    {t["task_id"]: int(t["arrival_ms"]) for t in sc["tasks"]},
                    max_tasks=len(sc["tasks"]),
                    max_devices=len(sc["device_indices"]),
                )
            cells.append({
                "cell": gate_key,
                "variant": variant,
                "batch_count": batch_count,
                "best_by_sum_finish": best,
                "scheduling_loss": loss,
                "by_policy": by_policy,
            })
    return {
        "schema": SWEEP_SCHEMA_VERSION,
        "scenario": scenario_name,
        "cells": cells,
        "divergence_gate": gates,
        "ranking_flips": flips,
        "engine_kwargs": {k: v for k, v in sorted(engine_kwargs.items())},
    }


def ablations(
    *,
    variants: Sequence[str] = VARIANTS,
    batch_count: int = 1,
) -> Dict[str, Any]:
    """L1 ingredient removal grid (who benefits / who is delayed)."""
    per_cell: Dict[str, Any] = {}
    for variant in variants:
        sc = scenarios.scenario(
            reverse_arrivals=variant == "reverse", batch_count=batch_count
        )
        arms: Dict[str, Any] = {}
        for arm_name, overrides in sorted(ABLATION_ARMS.items()):
            kwargs = dict(_BASE_L1)
            kwargs.update(overrides)
            run = joint_engine.run_joint(
                sc["tasks"], sc["pool"], policy=scheduler.L1_POLICY_NAME,
                model_key=sc["model_key"], ring=sc["ring"],
                device_indices=sc["device_indices"], **kwargs,
            )
            arms[arm_name] = {
                "overrides": overrides,
                "effective": kwargs,
                "metrics": run_metrics(run, sc["tasks"]),
            }
        per_cell["%s/batch%d" % (variant, batch_count)] = arms
    return {
        "schema": "hcp-joint-ablation-v0",
        "batch_count": int(batch_count),
        "cells": per_cell,
    }
