"""Read-only prediction audit for B's frozen calibration/holdout execution records."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _stats(rows: List[Dict[str, Any]], predicted: str, actual: str) -> Dict[str, Any]:
    signed = [float(r[predicted]) - float(r[actual]) for r in rows]
    absolute = [abs(v) for v in signed]
    return {
        "n": len(rows),
        "bias_ms": sum(signed) / len(signed) if signed else None,
        "mae_ms": sum(absolute) / len(absolute) if absolute else None,
        "p50_abs_ms": _quantile(absolute, 0.5) if absolute else None,
        "p99_abs_ms": _quantile(absolute, 0.99) if absolute else None,
    }


def audit(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    rows = []
    included = {
        run_id for row in doc.get("first_table", []) for run_id in row["run_ids"]
    }
    for run in doc["runs"]:
        if run["run_id"] not in included or run.get("trace_id") not in ("calibration", "holdout"):
            continue
        for request in run["requests"]:
            if request.get("status") != "finished":
                continue
            selected = next(
                c for c in request["candidates"]
                if c["plan"]["devices"] == [request["device"]]
            )
            predicted_first = max(
                float(e["first_token_ms"])
                for e in selected["estimate"]["per_device"].values()
            )
            predicted_ttft = (
                float(request["admission_ms"]) - float(request["arrival_ms"])
                + predicted_first
            )
            rows.append({
                "run_id": run["run_id"],
                "split": run["trace_id"],
                "policy": run["policy"],
                "repeat": run["repeat"],
                "task_id": request["task_id"],
                "device": request["device"],
                "predicted_service_ms": float(request["predicted_service_ms"]),
                "actual_service_ms": float(request["service_ms"]),
                "predicted_ttft_ms": predicted_ttft,
                "actual_ttft_ms": float(request["ttft_ms"]),
                "admission_ms": request["admission_ms"],
                "decision_id": request["decision_id"],
            })
    grouped = {}
    for split in ("calibration", "holdout"):
        split_rows = [r for r in rows if r["split"] == split]
        groups = {"all": split_rows}
        for device in sorted({r["device"] for r in split_rows}):
            groups[device] = [r for r in split_rows if r["device"] == device]
        grouped[split] = {
            name: {
                "service": _stats(items, "predicted_service_ms", "actual_service_ms"),
                "ttft": _stats(items, "predicted_ttft_ms", "actual_ttft_ms"),
            }
            for name, items in groups.items()
        }
    return {
        "schema": "hcp-online-prediction-audit-v1",
        "source_path": path,
        "data_source": "real_machine_measured_by_OnlineB",
        "model": doc["model"],
        "environment": doc["environment"],
        "observation_window_ms": doc["observation_window_ms"],
        "frozen_profiles": doc["profiles"],
        "protocol": "OnlineB fitted independent service profiles before trace execution; A changed no profile or policy parameter and audited both splits. Holdout was not used for fitting.",
        "slo_gap": doc["slo_gap"],
        "first_table": doc["first_table"],
        "errors": grouped,
        "rows": rows,
        "boundary": "These are the three policies OnlineB actually ran. Opportunity-cost and new ablation arms have no real-machine holdout execution; simulation self-consistency is reported separately.",
    }
