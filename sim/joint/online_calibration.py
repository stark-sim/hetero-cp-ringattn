"""Calibration-only parameter selection for the real-machine policy handoff.

The input record deliberately contains no holdout tasks or outcomes.  The
selection rule is fixed before evaluation: maximize interactive SLO completions,
then minimize maximum batch wait, device seconds, and finally lambda.
"""

from __future__ import annotations

from typing import Any, Dict

from sim.joint import joint_engine, scenarios
from sim.joint.resource import DevicePool

LAMBDA_GRID = (0.0, 1.0, 5.0, 20.0)
RISK_MU = 0.5


def calibration_input(online: Dict[str, Any]) -> Dict[str, Any]:
    """Extract frozen profiles, calibration tasks and device geometry only."""
    geometry = {}
    for run in online["runs"]:
        if run.get("trace_id") != "calibration":
            continue
        for request in run["requests"]:
            for cand in request.get("candidates", []):
                device = cand["plan"]["devices"][0]
                if device in geometry:
                    continue
                params = cand["estimate"]["params"]
                geometry[device] = {
                    "weights_mib": params[device + ".weights_mib"]["value"],
                    "bytes_per_token_all_layers": params[device + ".bytes_per_token_all_layers"]["value"],
                    # No context-wall decision occurs in these <=70-token tasks.
                    # This replay-only value is not a physical model measurement.
                    "max_position_embeddings": 70,
                }
        if len(geometry) == len(online["profiles"]):
            break
    if set(geometry) != set(online["profiles"]):
        raise ValueError("calibration candidates do not cover every frozen device profile")
    return {
        "schema": "hcp-policy-calibration-input-v1",
        "model_key": online["model"],
        "profiles": online["profiles"],
        "tasks": online["traces"]["calibration"],
        "geometry": geometry,
        "resource_replay": {
            "memory_free_mib": 3072,
            "reserve_mb": 2816,
            "note": "same configured capacity as resident.make_pool; max_position_embeddings=70 only bounds this calibration trace and is not a profile claim",
        },
        "source": "OnlineB frozen independent profiles and calibration trace only",
        "holdout_included": False,
    }


def build_pool(record: Dict[str, Any]) -> DevicePool:
    model = record["model_key"]
    devices = []
    for name in sorted(record["profiles"]):
        devices.append({
            "host": name,
            "backend": name,
            "raw_capacity_rule": "configured_limit",
            "memory_free_mib": record["resource_replay"]["memory_free_mib"],
            "models": {model: dict(record["geometry"][name])},
        })
    pool = DevicePool.from_profile(
        {"schema": "hcp-device-profile-v0", "devices": devices},
        reserve_mb=record["resource_replay"]["reserve_mb"],
    )
    pool.attach_speed_profiles(
        {name: name for name in record["profiles"]},
        {"profiles": record["profiles"]},
    )
    return pool


def _run(record, mode, lam):
    tasks = record["tasks"]
    run = joint_engine.run_joint(
        tasks, build_pool(record), policy="l1-joint", model_key=record["model_key"],
        max_group=1, lam=lam, mu=RISK_MU, externality_mode=mode,
        starvation_cap_ms=60_000, group_simultaneous_arrivals=True,
    )
    by_id = {t["task_id"]: t for t in tasks}
    interactive = [r for r in run["requests"] if by_id[r["request_id"]]["load_class"] == "interactive" and r["slo_ttft_ms"] is not None]
    batch = [r for r in run["requests"] if by_id[r["request_id"]]["load_class"] == "batch"]
    met = sum(r["ttft_ms"] is not None and r["ttft_ms"] <= r["slo_ttft_ms"] for r in interactive)
    batch_wait = max((r["admitted_ms"] - r["arrival_ms"] for r in batch), default=0)
    device_seconds = sum(
        (r["finished_ms"] - r["admitted_ms"]) * len(r["workers"]) / 1000.0
        for r in run["requests"] if r["finished_ms"] is not None
    )
    return {
        "externality_mode": mode,
        "lam": lam,
        "mu": RISK_MU,
        "interactive_slo_met": met,
        "interactive_slo_total": len(interactive),
        "batch_wait_max_ms": batch_wait,
        "device_seconds": device_seconds,
        "fingerprint": [list(x) for x in scenarios.sequence_of(run)
                        if x[1] is not None and "defer" not in x[1]],
        "run": run,
    }


def select(record: Dict[str, Any]) -> Dict[str, Any]:
    if record.get("holdout_included"):
        raise ValueError("parameter selection input must exclude holdout")
    rows = []
    for mode in ("count", "opportunity"):
        for lam in LAMBDA_GRID:
            result = _run(record, mode, lam)
            rows.append(result)
    def key(row):
        return (
            -row["interactive_slo_met"], row["batch_wait_max_ms"],
            row["device_seconds"], row["lam"], row["externality_mode"],
        )
    opportunity = [r for r in rows if r["externality_mode"] == "opportunity"]
    frozen = min(opportunity, key=key)
    return {
        "schema": "hcp-policy-freeze-v1",
        "selection_scope": "simulation on OnlineB calibration trace with independently measured frozen profiles",
        "selection_rule": "maximize interactive SLO met; minimize batch_wait_max_ms, device_seconds, lambda; deterministic mode tie-break",
        "lambda_grid": list(LAMBDA_GRID),
        "risk_mu": RISK_MU,
        "selected": {k: v for k, v in frozen.items() if k != "run"},
        "calibration_rows": [{k: v for k, v in row.items() if k != "run"} for row in rows],
        "frozen_for_real_execution": {
            "policy": "l1-joint",
            "externality_mode": "opportunity",
            "lam": frozen["lam"],
            "mu": RISK_MU,
            "max_group": 1,
            "starvation_cap_ms": 60_000,
        },
        "reference_arms": ["fcfs-firstfit", "cost-aware-eft", "l1-joint/count"],
        "holdout_policy": "generate a new independent policy-holdout after this freeze; original online_v2 holdout is not a blind post-selection validation",
        "runs": {("%s/lam=%g" % (r["externality_mode"], r["lam"])): r["run"] for r in rows},
    }
