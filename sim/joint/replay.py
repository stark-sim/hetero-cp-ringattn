"""V2 replay and three-class error attribution (FR-1505).

Two replay surfaces share one attribution vocabulary:

* :func:`replay_run` -- replay of a *joint simulation* run: every admission
  decision becomes an ``hcp-decision-outcome-v0`` record (predicted terms vs
  realized timings), and the errors are split into the three thesis classes:

  - **feasibility errors** -- decisions whose predicted feasibility disagrees
    with what the realization could support (static arrivals rejected while a
    cooperative plan fits; deferred tasks that stayed non-executable past
    their ``ready_ms``);
  - **cost bias** -- signed prediction errors per term, bucketed by
    ``params_source`` provenance via ``cost.term_errors`` (this is where the
    S15-3 documented engine-vs-cost timing split shows up);
  - **scheduling loss** -- realized sums vs the offline optimum of the same
    service matrix (:func:`scheduling_loss`), plus best-baseline regret.

* :func:`replay_e2` -- replay against the 013/E2 *measured* raw timing arms:
  profiles are fitted with ``cost.calibrate_profiles`` (calibration/validation
  split kept) and predictions compared to measured per-request timings.
  Arms whose device geometry is unavailable fail closed to a
  ``profile_pending`` entry instead of a fabricated number.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from sim.joint import cost
from sim.joint import candidates as candidate_gen
from sim.joint import offline
from sim.joint.resource import DevicePool, load_pool_from_repo
from sim.joint.schema import (
    JointSchemaError,
    canonical_json,
    make_decision_outcome,
)

REPLAY_SCHEMA_VERSION = "hcp-replay-v0"

_EXEC_ACTIONS = ("standalone", "intra_task")


def _exec_candidates(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for d in run["decisions"]:
        chosen = d.get("selected_candidate_id")
        if chosen is None:
            continue
        for c in d["candidates"]:
            if c["candidate_id"] == chosen and c["action"] in _EXEC_ACTIONS:
                out.append({"decision": d, "plan": c})
                break
    return out


def replay_run(
    run: Dict[str, Any],
    *,
    tasks_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    pool: Optional[DevicePool] = None,
    model_key: Optional[str] = None,
    ring: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attribution tables for one joint run record (no new randomness)."""
    rows_by_id = {r["request_id"]: r for r in run["requests"]}
    outcomes: List[Dict[str, Any]] = []
    term_rows: List[Dict[str, Any]] = []
    feasibility = {
        "static_rejects": 0,
        "static_rejects_with_cooperative_fit": 0,
        "reject_tasks": [],
        "deferred_admissions": 0,
        "predicted_feasible_realized_missing": 0,
    }

    for item in _exec_candidates(run):
        plan = item["plan"]
        decision = item["decision"]
        row = rows_by_id[plan["task_id"]]
        predicted = plan.get("predicted") or {}
        realized_wait = (
            float(row["admitted_ms"] - decision["at_ms"])
            if row["admitted_ms"] is not None
            else None
        )
        realized_finish = (
            float(row["finished_ms"] - decision["at_ms"])
            if row["finished_ms"] is not None
            else None
        )
        realized: Dict[str, Any] = {"outcome": row["status"] or "unknown"}
        if realized_wait is not None:
            realized["admitted_ms"] = realized_wait
        if realized_finish is not None:
            realized["finish_ms"] = realized_finish
        if row["finished_ms"] is None:
            feasibility["predicted_feasible_realized_missing"] += 1
        mispredict: Dict[str, float] = {}
        if "queue_ms" in predicted and realized_wait is not None:
            mispredict["queue_ms"] = predicted["queue_ms"] - realized_wait
        if "finish_ms" in predicted and realized_finish is not None:
            mispredict["finish_ms"] = predicted["finish_ms"] - realized_finish
        outcomes.append(
            make_decision_outcome(
                decision["decision_id"], plan["task_id"], realized, mispredict
            )
        )
        term_row = {
            "predicted": predicted,
            "realized": {
                key: value
                for key, value in (
                    ("admitted_ms", realized.get("admitted_ms")),
                    ("finish_ms", realized.get("finish_ms")),
                )
                if value is not None
            },
            "params_source": plan.get("params_source") or {},
        }
        # engine cp1 has zero realized comm by construction; ring comm is not
        # observable inside the simulation -> skipped, attributed in V3/E2.
        if row["planned_mode"] == "cp1":
            term_row["realized"]["comm_ms"] = 0.0
        term_rows.append(term_row)

    for decision in run["decisions"]:
        if decision.get("selected_candidate_id") is not None:
            if "defer" in decision["reason_codes"]:
                feasibility["deferred_admissions"] += 1
            continue
        feasibility["static_rejects"] += 1
        task_id = decision["candidates"][0]["task_id"]
        feasibility["reject_tasks"].append(task_id)
        if pool is not None and model_key is not None and tasks_by_id:
            task = tasks_by_id.get(task_id)
            if task is not None:
                gen = candidate_gen.generate(
                    task, pool, decision["at_ms"], model_key=model_key,
                    ring=ring, allow_intra=True, max_group=len(pool.device_ids()),
                    allow_defer=False, queue_ms=0.0,
                    slots_available={d: 1 for d in pool.device_ids()},
                    pending_tasks={d: 0 for d in pool.device_ids()},
                    lam=0.0, mu=0.0, allow_projected=True,
                )
                if any(c["feasible"] and c["plan"]["action"] == "intra_task" for c in gen):
                    feasibility["static_rejects_with_cooperative_fit"] += 1

    return {
        "schema": REPLAY_SCHEMA_VERSION,
        "scope": "simulation-run",
        "policy": run["policy"],
        "outcomes": outcomes,
        "attribution": {
            "feasibility": feasibility,
            "cost_bias": cost.term_errors(term_rows),
        },
    }


def scheduling_loss(
    runs: Dict[str, Dict[str, Any]],
    task_ids: Sequence[str],
    service_ms: Dict[str, Dict[str, Optional[float]]],
    arrival_ms: Dict[str, int],
    **optimum_kwargs: Any,
) -> Dict[str, Any]:
    """Realized sum-of-completions per policy vs the offline optimum."""
    best = offline.optimum(
        task_ids, service_ms, arrival_ms=arrival_ms, **optimum_kwargs
    )
    table: Dict[str, Any] = {}
    for policy, run in sorted(runs.items()):
        finishes = [
            r["finished_ms"] for r in run["requests"]
            if r["finished_ms"] is not None
        ]
        total = float(sum(finishes))
        complete = len(finishes) == len(task_ids)
        comparable = (complete and not best["rejected"]
                      and not run["summary"]["ring_admitted"]
                      and run["slots_per_worker"] == 1)
        table[policy] = {
            "complete": complete,
            "offline_comparable": comparable,
            "sum_finish_ms": total,
            "makespan_ms": max(finishes) if finishes else None,
            "loss_vs_offline": total - best["objective_ms"] if comparable else None,
            "loss_ratio": (
                total / best["objective_ms"] if comparable and best["objective_ms"] > 0 else None
            ),
        }
    best_realized = min(
        (value["sum_finish_ms"] for value in table.values() if value["complete"]), default=None
    )
    for value in table.values():
        value["regret_vs_best_policy"] = (
            value["sum_finish_ms"] - best_realized
            if value["complete"] and best_realized is not None
            else None
        )
    return {
        "schema": "hcp-scheduling-loss-v0",
        "offline_objective_ms": best["objective_ms"],
        "offline_rejected": best["rejected"],
        "by_policy": table,
    }


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


_E2_ARMS = ("cp1", "ring", "adaptive")


def replay_e2(
    repo_root: str,
    *,
    raw_dir: str = "reports/013-capacity-calibration/raw",
    devices_by_arm: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """V2 replay of the 013/E2 measured timing arms.

    Fits per-device speed profiles from the arm's own ``prefill_ms`` samples
    (calibration/validation split inside ``cost.calibrate_profiles``), then
    reports per-request signed errors.  Cost-model feasibility replay needs
    the *model geometry* in the pool; when the 013 device profile carries no
    model entry the arm is recorded ``profile_pending`` -- never fabricated.
    """
    root = os.path.abspath(repo_root)
    base = os.path.join(root, raw_dir)
    out: Dict[str, Any] = {
        "schema": REPLAY_SCHEMA_VERSION,
        "scope": "e2-measured",
        "arms": {},
        "warnings": [],
    }
    pool: Optional[DevicePool] = None
    try:
        pool = load_pool_from_repo(base)
    except (JointSchemaError, OSError, FileNotFoundError) as exc:
        out["warnings"].append("pool load failed: %s" % exc)

    assigned = devices_by_arm or {}
    for arm in _E2_ARMS:
        path = os.path.join(base, "timing", "%s.json" % arm)
        if not os.path.exists(path):
            out["arms"][arm] = {"status": "blocked", "reason": "raw missing"}
            continue
        doc = _load_json(path)
        rows = doc.get("requests") or []
        samples = [
            {
                "request_id": str(r.get("trace_request_id", idx)),
                "prompt_tokens": int(r["prompt_tokens"]),
                "prefill_ms": float(r["prefill_ms"]),
                "decode_ms": (
                    float(r["decode_ms"]) if r.get("decode_ms") is not None else None
                ),
                "steps": (
                    int(r["output_tokens"]) - 1
                    if r.get("output_tokens") and int(r["output_tokens"]) > 1 else 0
                ),
            }
            for idx, r in enumerate(rows)
            if r.get("prefill_ms") is not None
        ]
        if len(samples) < 3:
            out["arms"][arm] = {
                "status": "blocked",
                "reason": "too few measured samples (%d)" % len(samples),
            }
            continue
        # E2 domain 0 = mac, domain 1 = laptop (005 summary, topology).
        # Mixed arms have too few rows to fit per device. Fit the arm only.
        trace_file = os.path.join(root, "reports/005-e2-dispatch-comparison/raw",
                                  arm + "_trace.jsonl")
        placements = {}
        if arm not in assigned:
            if not os.path.isfile(trace_file):
                out["arms"][arm] = {"status": "blocked", "reason": "placement trace missing"}
                continue
            with open(trace_file, encoding="utf-8") as trace:
                for line in trace:
                    event = json.loads(line)
                    reserved = event["reserved_bytes"]
                    if len(reserved) != 2:
                        raise JointSchemaError("unexpected E2 topology")
                    placements[event["request_id"]] = [
                        d for d, count in zip(("mac", "laptop"), reserved) if count > 0
                    ]
        device = assigned.get(arm) or "mac+laptop (arm-level)"
        holdout_step = 2
        try:
            fitted = cost.calibrate_profiles({device: samples}, holdout_step=holdout_step)
        except JointSchemaError as exc:
            out["arms"][arm] = {"status": "blocked", "reason": str(exc)}
            continue
        per_request = []
        for row, sample in zip(
            [r for r in rows if r.get("prefill_ms") is not None], samples
        ):
            pred = (
                fitted["devices"][device]["profile"]["intercept_ms"]
                + fitted["devices"][device]["profile"]["ms_per_token"]
                * sample["prompt_tokens"]
            )
            workers = ([assigned[arm]] if arm in assigned
                       else placements.get(row.get("coord_request_id")))
            if not workers:
                raise JointSchemaError("unmatched E2 coordinator request")
            per_request.append({
                "devices": workers,
                "split": "validation" if len(per_request) % holdout_step == 0 else "fit",
                "trace_request_id": row.get("trace_request_id"),
                "prompt_tokens": sample["prompt_tokens"],
                "predicted_prefill_ms": round(pred, 3),
                "measured_prefill_ms": sample["prefill_ms"],
                "signed_err_ms": round(pred - sample["prefill_ms"], 3),
                "rel_err": (
                    round(abs(pred - sample["prefill_ms"]) / sample["prefill_ms"], 4)
                    if sample["prefill_ms"] else None
                ),
                "measured_queue_ms": row.get("queue_ms"),
                "measured_ttft_client_ms": row.get("client_perceived_ttft_ms"),
            })
        errors = [p["signed_err_ms"] for p in per_request if p["split"] == "validation"]
        out["arms"][arm] = {
            "status": "replayed",
            "device": device,
            "n_samples": len(samples),
            "n_validation": len(errors),
            "model": "qwen2-0.5b",
            "fit_validation": fitted["devices"][device]["validation"],
            "requests": per_request,
            "prefill_bias_ms": (
                round(sum(errors) / len(errors), 3) if errors else None
            ),
            "cost_model_feasibility_replay": "profile_pending",
        }
    out["geometry_available"] = {
        d: pool is not None and pool.supports(d, "qwen2-0.5b") for d in ("mac", "laptop")
    }
    out["warnings"].append(
        "Arm-level fit only. Per-device rates and full feasibility replay remain unverified."
    )
    return out


def replay_digest(replay: Dict[str, Any]) -> str:
    return canonical_json(replay)
