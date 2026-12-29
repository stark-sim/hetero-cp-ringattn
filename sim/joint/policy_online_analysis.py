"""Independent recomputation of OnlineB's frozen real-policy execution."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence


def _pctl(values: Sequence[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(q * len(ordered) + 0.999999) - 1))
    return ordered[index]


def _arm(run):
    if run.get("arm"):
        return run["arm"]
    policy = run["policy"]
    if policy != "l1-joint":
        return policy
    requests = run.get("requests") or []
    basis = (requests[0].get("decision_basis") or {}) if requests else {}
    mode = run.get("externality_mode", basis.get("externality_mode", "count"))
    lam = run.get("lam", basis.get("lam", 1.0))
    return "l1-joint/%s/lam=%g" % (mode, float(lam))


def _mode_lam(run):
    requests = run.get("requests") or []
    basis = (requests[0].get("decision_basis") or {}) if requests else {}
    return (
        run.get("externality_mode", basis.get("externality_mode", "count")),
        float(run.get("lam", basis.get("lam", 1.0))),
    )


def recompute(run, tasks, window_ms):
    by_id = {t["task_id"]: t for t in tasks}
    requests = run["requests"]
    finished = [r for r in requests if r.get("status") == "finished"]
    interactive = [
        r for r in finished
        if by_id[r["task_id"]]["load_class"] == "interactive"
        and by_id[r["task_id"]].get("slo_ttft_ms") is not None
    ]
    no_slo = [
        r for r in finished
        if by_id[r["task_id"]]["load_class"] == "interactive"
        and by_id[r["task_id"]].get("slo_ttft_ms") is None
    ]
    met = [
        r for r in interactive
        if r["ttft_ms"] <= by_id[r["task_id"]]["slo_ttft_ms"]
    ]
    batch_wait = [
        float(r["admission_ms"]) - float(by_id[r["task_id"]]["arrival_ms"])
        for r in requests if by_id[r["task_id"]]["load_class"] == "batch" and r.get("admission_ms") is not None
    ]
    ttft = {}
    for cls in sorted({t["load_class"] for t in tasks}):
        values = [float(r["ttft_ms"]) for r in finished if by_id[r["task_id"]]["load_class"] == cls]
        ttft[cls] = {"n": len(values), "p50_ms": _pctl(values, 0.5),
                     "p99_ms": _pctl(values, 0.99), "max_ms": max(values, default=None)}
    return {
        "run_id": run["run_id"],
        "trace_id": run["trace_id"],
        "arm": _arm(run),
        "repeat": run.get("repeat"),
        "submitted": len(tasks),
        "finished": len(finished),
        "rejected": sum(r.get("status") == "rejected" for r in requests),
        "failed": sum(r.get("status") == "failed" for r in requests),
        "unfinished": sum(r.get("status") not in ("finished", "rejected", "failed") for r in requests),
        "interactive_slo_met": len(met),
        "interactive_slo_total": sum(
            t["load_class"] == "interactive" and t.get("slo_ttft_ms") is not None
            for t in by_id.values()
        ),
        "interactive_no_slo_finished": len(no_slo),
        "interactive_goodput_per_s": len(met) / (float(window_ms) / 1000.0),
        "batch_wait_max_ms": max(batch_wait, default=None),
        "device_seconds": sum(float(r["service_ms"]) / 1000.0 for r in finished),
        "decision_total_ms": sum(float(r.get("decision_ms", 0.0)) for r in requests),
        "ttft_by_load_class": ttft,
        "occupancy_after": run.get("occupancy_after"),
    }


def _stats(values):
    return {
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": sum(values) / len(values) if values else None,
    }


def _aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["trace_id"], row["arm"]), []).append(row)
    numeric = (
        "submitted", "finished", "rejected", "failed", "unfinished",
        "interactive_slo_met", "interactive_no_slo_finished",
        "interactive_goodput_per_s", "batch_wait_max_ms", "device_seconds",
        "decision_total_ms",
    )
    out = []
    for (trace, arm), items in sorted(groups.items()):
        entry = {
            "trace_id": trace, "arm": arm, "repeats": len(items),
            "run_ids": [r["run_id"] for r in items],
        }
        for key in numeric:
            values = [float(r[key]) for r in items if r[key] is not None]
            entry[key] = _stats(values)
        out.append(entry)
    return out


def _prediction_rows(run):
    rows = []
    for request in run["requests"]:
        if request.get("status") != "finished":
            continue
        arrival = float(request["arrival_ms"])
        selected = next(c for c in request["candidates"] if c["plan"]["devices"] == [request["device"]])
        first = max(float(e["first_token_ms"]) for e in selected["estimate"].get("per_device", {}).values())
        # Admission-reconstructed TTFT uses the *actual* admission delay, not
        # known at decision time; kept only to reconcile pre-fix audit figures.
        reconstruct_ttft = float(request["admission_ms"]) - arrival + first
        row = {
            "run_id": run["run_id"], "task_id": request["task_id"],
            # service_ms is a queue-independent plan term, so the raw
            # predicted_service_ms is already the decision-time estimate.
            "service_signed_ms": float(request["predicted_service_ms"]) - float(request["service_ms"]),
            "ttft_reconstruct_signed_ms": reconstruct_ttft - float(request["ttft_ms"]),
        }
        # Primary first-token / TTFT terms use the decision-time absolute
        # prediction from policy_api.decision_detail (predicted block), which
        # already folds in the queue the policy expected before admission.
        p_first = (request.get("predicted") or {}).get("first_token_ms")
        if p_first is not None:
            row["first_token_signed_ms"] = float(p_first) - float(request["first_token_ms"])
            row["ttft_signed_ms"] = (float(p_first) - arrival) - float(request["ttft_ms"])
        else:
            # Legacy records without a predicted block carry no decision-time
            # prediction; the admission reconstruction stays in its own term and
            # must never enter the decision-time populations.
            row["first_token_signed_ms"] = None
            row["ttft_signed_ms"] = None
        row["has_decision_prediction"] = p_first is not None
        rows.append(row)
    return rows


def audit(real: Dict[str, Any], freeze: Dict[str, Any], original: Dict[str, Any]) -> Dict[str, Any]:
    traces = real["traces"]
    window = real["observation_window_ms"]
    rows = []
    prediction_rows = []
    errors = []
    frozen = freeze["frozen_for_real_execution"]
    for run in real["runs"]:
        trace_id = run["trace_id"]
        if trace_id not in traces:
            errors.append("unknown trace: %s" % trace_id)
            continue
        run = dict(run, _trace_tasks=traces[trace_id])
        rows.append(recompute(run, traces[trace_id], window))
        prediction_rows.extend(_prediction_rows(run))
        if run.get("occupancy_after"):
            errors.append("occupancy not empty: %s" % run["run_id"])
        if trace_id == "policy-holdout" and run["policy"] == "l1-joint":
            mode, lam = _mode_lam(run)
            basis = (run["requests"][0].get("decision_basis") or {}) if run["requests"] else {}
            mu = float(basis.get("mu", 0.5))
            if mode == frozen["externality_mode"] and (
                lam != float(frozen["lam"]) or mu != float(frozen["mu"])
            ):
                errors.append("frozen opportunity parameters changed: %s" % run["run_id"])
            if mode == "count" and lam == 0 and mu != float(frozen["mu"]):
                errors.append("count risk differs from frozen arm: %s" % run["run_id"])
    holdout_runs = [r for r in real["runs"] if r["trace_id"] == "policy-holdout"]
    if not any(_mode_lam(r)[0] == "opportunity" for r in holdout_runs if r["policy"] == "l1-joint"):
        errors.append("policy-holdout has no opportunity arm")
    if not any(_mode_lam(r)[0] == "count" and _mode_lam(r)[1] == 0 for r in holdout_runs if r["policy"] == "l1-joint"):
        errors.append("policy-holdout has no matched count arm")
    distinct = traces.get("policy-holdout") != original["traces"]["holdout"]
    if not distinct:
        errors.append("policy-holdout duplicates original holdout")
    prediction_holdout = [r for r in prediction_rows if r["run_id"] in {run["run_id"] for run in holdout_runs}]
    prediction = {}
    total_rows = len(prediction_holdout)
    with_decision_pred = sum(1 for r in prediction_holdout if r.get("has_decision_prediction"))
    for term in ("service_signed_ms", "first_token_signed_ms", "ttft_signed_ms",
                 "ttft_reconstruct_signed_ms"):
        values = [r[term] for r in prediction_holdout if r.get(term) is not None]
        entry = {
            "n": len(values), "bias_ms": sum(values) / len(values) if values else None,
            "mae_ms": sum(abs(v) for v in values) / len(values) if values else None,
        }
        if term in ("first_token_signed_ms", "ttft_signed_ms"):
            # Decision-time terms: coverage is bounded by records that carry a
            # `predicted` block; missing ones must never be filled by the
            # admission reconstruction.
            entry["coverage"] = {
                "population": total_rows, "with_decision_prediction": with_decision_pred,
                "missing_reason": "legacy record without policy_api.decision_detail `predicted` block",
            }
        prediction[term] = entry

    attribution = []
    attribution_notes = []
    frozen_mode = frozen["externality_mode"]
    frozen_lam = float(frozen["lam"])
    frozen_mu = float(frozen["mu"])
    # Pair identity is the FULL policy signature (externality_mode, lam, mu), not
    # mode alone: count lam=1 (reference baseline) and count lam=0 (the arm
    # matched to the frozen opportunity parameters) are distinct policies and
    # must never collapse into one bucket. Pairing must be independent of the
    # order in which runs appear in the record.
    by_identity: Dict[Any, Dict[tuple, List[Dict[str, Any]]]] = {}
    for run in holdout_runs:
        if run["policy"] != "l1-joint":
            continue
        mode, lam = _mode_lam(run)
        basis = (run["requests"][0].get("decision_basis") or {}) if run["requests"] else {}
        mu = float(basis.get("mu", frozen_mu))
        ident = (mode, lam, mu)
        by_identity.setdefault(run.get("repeat"), {}).setdefault(ident, []).append(run)
    opp_ident = (frozen_mode, frozen_lam, frozen_mu)
    count_ident = ("count", frozen_lam, frozen_mu)
    for repeat in sorted(by_identity, key=lambda r: (r is None, r)):
        arms = by_identity[repeat]
        opp_runs = arms.get(opp_ident, [])
        count_runs = arms.get(count_ident, [])
        if len(opp_runs) != 1 or len(count_runs) != 1:
            attribution_notes.append({
                "repeat": repeat,
                "reason": "ambiguous-or-missing-paired-arm",
                "opportunity_runs": [r["run_id"] for r in opp_runs],
                "count_runs": [r["run_id"] for r in count_runs],
            })
            continue
        opp_run = opp_runs[0]
        count_run = count_runs[0]
        count_by_task = {r["task_id"]: r for r in count_run["requests"]}
        for request in sorted(opp_run["requests"], key=lambda r: r["task_id"]):
            other = count_by_task.get(request["task_id"])
            if other is None:
                attribution_notes.append({
                    "repeat": repeat, "task_id": request["task_id"],
                    "reason": "task-missing-in-count-arm",
                })
                continue
            attribution.append({
                "repeat": repeat, "task_id": request["task_id"],
                "count_arm": {"run_id": count_run["run_id"], "identity": list(count_ident)},
                "opportunity_arm": {"run_id": opp_run["run_id"], "identity": list(opp_ident)},
                "count_device": other.get("device"), "opportunity_device": request.get("device"),
                "count_ttft_ms": other.get("ttft_ms"), "opportunity_ttft_ms": request.get("ttft_ms"),
                "delta_ttft_ms": None if request.get("ttft_ms") is None or other.get("ttft_ms") is None else request["ttft_ms"] - other["ttft_ms"],
            })
    return {
        "schema": "hcp-policy-online-audit-v1",
        "data_source": "real_machine_measured_by_OnlineB_independently_recomputed_by_A",
        "observation_window_ms": window,
        "freeze": frozen,
        "new_holdout_distinct_from_original": distinct,
        "original_holdout_role": "pre-selection prediction audit only; not blind post-freeze validation",
        "validation_errors": errors,
        "verdict": "recomputed-pass" if not errors else "recomputed-fail",
        "runs": rows,
        "first_table_recomputed": _aggregate(rows),
        "policy_holdout_prediction": prediction,
        "count_vs_opportunity_attribution": attribution,
        "attribution_notes": attribution_notes,
        "mac_coordination": real.get("mac_coordination", real.get("performance_lock", "not_recorded")),
    }
