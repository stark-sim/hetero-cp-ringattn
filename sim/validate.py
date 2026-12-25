"""FR-1003 E7 validation: simulator vs measured 005 three arms + 009 single.

Model-level comparison only: the simulator runs on the measured traces (trace
sha256 must match ``TRACE_SHA256``; mismatch/missing raw -> recorded under
``skipped``, never raises) and its ``aggregate`` metrics are compared field by
field against the measured bench reports:

* two-node config (mac-mps 8192 MiB + laptop-4060 6485 MiB, reserve 1536 MiB
  each, policy fcfs, slots 1, bandwidth from calibration ring) for the 005
  arms ``ring`` / ``cp1`` / ``adaptive``;
* 009 single (white-4090 22406 MiB, reserve 1536 MiB, dispatch cp1) marked
  ``self_consistency=true`` because the white-4090 profile was fitted from the
  same 009 single events.

Errors are reported honestly (``signed_err``, ``abs_err``, ``rel_err_pct``
with ``rel_err_pct=None`` when measured == 0 or missing); no parameter tuning
is applied to reduce error.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from experiments.bench.metrics import aggregate
from experiments.bench.schema import load_events
from experiments.bench.trace_gen import load_trace
from sim import VALIDATION_SCHEMA_VERSION
from sim.calibrate import _git_commit, _utc_now, sha256_file
from sim.config import SimConfig, WorkerSpec
from sim.engine import simulate_with_metrics

TRACE_SHA256 = "61c6a6cc20f1358dbf103ce3582d2d68b4607f707a7b3561f0346dd77ce58b60"

ARMS_005 = ("ring", "cp1", "adaptive")

TWO_NODE_WORKERS = (
    {"profile": "mac-mps", "capacity_mb": 8192, "reserve_mb": 1536},
    {"profile": "laptop-4060", "capacity_mb": 6485, "reserve_mb": 1536},
)

SINGLE_4090_WORKERS = (
    {"profile": "white-4090", "capacity_mb": 22406, "reserve_mb": 1536},
)

COMPARE_FIELDS = (
    "window_ms",
    "throughput.goodput_per_s",
    "throughput.slo_met",
    "latency.ttft_ms.p50",
    "latency.ttft_ms.p99",
    "latency.tpot_ms.p50",
    "counts.finished",
    "counts.rejected",
    "counts.long_accepted",
)


def _get_path(metrics: Dict[str, Any], dotted: str) -> Any:
    cur: Any = metrics
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def compare_values(sim: Any, measured: Any) -> Dict[str, Any]:
    """Signed/abs/relative error between two scalar values (None-safe)."""
    if sim is None or measured is None:
        return {
            "sim": sim,
            "measured": measured,
            "signed_err": None,
            "abs_err": None,
            "rel_err_pct": None,
        }
    signed = float(sim) - float(measured)
    abs_err = abs(signed)
    rel: Optional[float] = None
    if float(measured) != 0.0:
        rel = abs_err / abs(float(measured)) * 100.0
    return {
        "sim": sim,
        "measured": measured,
        "signed_err": signed,
        "abs_err": abs_err,
        "rel_err_pct": rel,
    }


def compare_metrics(
    sim_metrics: Dict[str, Any], measured_metrics: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Field-by-field comparison for ``COMPARE_FIELDS``."""
    out: Dict[str, Dict[str, Any]] = {}
    for field_name in COMPARE_FIELDS:
        out[field_name] = compare_values(
            _get_path(sim_metrics, field_name),
            _get_path(measured_metrics, field_name),
        )
    return out


def measured_per_request(
    trace: Sequence[Dict[str, Any]], events: Sequence[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Per-request TTFT/TPOT from measured events (same rules as aggregate)."""
    by_request: Dict[str, List[Dict[str, Any]]] = {}
    for ev in events:
        by_request.setdefault(str(ev["request_id"]), []).append(ev)
    out: Dict[str, Dict[str, Any]] = {}
    for rec in trace:
        rid = str(rec["request_id"])
        req_events = by_request.get(rid, [])

        def first_ts(event_type: str) -> Optional[int]:
            stamps = [
                int(ev["ts_ms"])
                for ev in req_events
                if ev["event"] == event_type
            ]
            return min(stamps) if stamps else None

        arrival = first_ts("arrival")
        if arrival is None:
            arrival = int(rec["arrival_ms"])
        admitted = first_ts("admitted")
        first_token = first_ts("first_token")
        finished = first_ts("finished")
        output_tokens: Optional[int] = None
        for ev in req_events:
            if ev["event"] == "finished":
                if "output_tokens" in ev:
                    output_tokens = int(ev["output_tokens"])
                break
        ttft: Optional[float] = None
        if first_token is not None:
            ttft = float(first_token - arrival)
        tpot: Optional[float] = None
        if (
            finished is not None
            and first_token is not None
            and output_tokens is not None
            and output_tokens > 1
        ):
            tpot = (finished - first_token) / float(output_tokens - 1)
        out[rid] = {
            "arrival_ms": arrival,
            "admitted_ms": admitted,
            "first_token_ms": first_token,
            "finished_ms": finished,
            "output_tokens": output_tokens,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
        }
    return out


def per_request_comparison(
    trace: Sequence[Dict[str, Any]],
    sim_result: Dict[str, Any],
    measured_events: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Per-request TTFT/TPOT sim vs measured in trace order."""
    measured = measured_per_request(trace, measured_events)
    sim_rows = {row["request_id"]: row for row in sim_result["requests"]}
    out: List[Dict[str, Any]] = []
    for rec in trace:
        rid = str(rec["request_id"])
        row = sim_rows.get(rid, {})
        meas = measured.get(rid, {})
        sim_ttft = row.get("ttft_ms")
        sim_tpot = row.get("tpot_ms")
        out.append(
            {
                "request_id": rid,
                "kind": rec.get("kind"),
                "prompt_tokens": int(rec["prompt_tokens"]),
                "max_output_tokens": int(rec["max_output_tokens"]),
                "sim": {
                    "status": row.get("status"),
                    "planned_mode": row.get("planned_mode"),
                    "workers": row.get("workers"),
                    "admitted_ms": row.get("admitted_ms"),
                    "first_token_ms": row.get("first_token_ms"),
                    "finished_ms": row.get("finished_ms"),
                    "ttft_ms": sim_ttft,
                    "tpot_ms": sim_tpot,
                },
                "measured": {
                    "admitted_ms": meas.get("admitted_ms"),
                    "first_token_ms": meas.get("first_token_ms"),
                    "finished_ms": meas.get("finished_ms"),
                    "ttft_ms": meas.get("ttft_ms"),
                    "tpot_ms": meas.get("tpot_ms"),
                },
                "ttft_err": compare_values(sim_ttft, meas.get("ttft_ms")),
                "tpot_err": compare_values(sim_tpot, meas.get("tpot_ms")),
            }
        )
    return out


def _run_arm(
    trace: Sequence[Dict[str, Any]],
    calibration: Dict[str, Any],
    worker_dicts: Sequence[Dict[str, Any]],
    dispatch: str,
    bandwidth: Optional[float],
) -> Dict[str, Any]:
    workers = [
        WorkerSpec(
            profile=str(w["profile"]),
            capacity_mb=int(w["capacity_mb"]),
            reserve_mb=int(w["reserve_mb"]),
        )
        for w in worker_dicts
    ]
    cfg = SimConfig(
        workers=workers,
        dispatch_mode=dispatch,
        policy="fcfs",
        slots_per_worker=1,
        bandwidth_kbytes_per_s=bandwidth,
    )
    cfg.validate()
    sim = simulate_with_metrics(trace, cfg, calibration)
    return {"config": cfg.to_dict(), "sim": sim}


def _arm_record(
    calib_rel: str,
    trace_rel: str,
    report_rel: str,
    events_rel: str,
    config: Dict[str, Any],
    sim: Dict[str, Any],
    measured_metrics: Dict[str, Any],
    measured_events: Sequence[Dict[str, Any]],
    trace: Sequence[Dict[str, Any]],
    self_consistency: bool,
) -> Dict[str, Any]:
    return {
        "source": {
            "calibration": calib_rel,
            "trace": trace_rel,
            "bench_report": report_rel,
            "events": events_rel,
        },
        "config": config,
        "sim_metrics": sim["metrics"],
        "measured_metrics": measured_metrics,
        "errors": compare_metrics(sim["metrics"], measured_metrics),
        "per_request": per_request_comparison(trace, sim, measured_events),
        "sim_summary": sim["summary"],
        "sim_warnings": sim["warnings"],
        "self_consistency": self_consistency,
    }


def validate(
    repo_root: str, expected_trace_sha256: str = TRACE_SHA256
) -> Dict[str, Any]:
    """Run the FR-1003 validation; missing/mismatched raw -> ``skipped``."""
    repo_root = os.path.abspath(repo_root)
    raw_005 = os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw")
    raw_009 = os.path.join(repo_root, "reports/009-e5-homogeneous-baseline/raw")
    calib_rel = "reports/010-e7-simulator/raw/sim_calibration.json"
    calib_path = os.path.join(repo_root, calib_rel)

    doc: Dict[str, Any] = {
        "schema": VALIDATION_SCHEMA_VERSION,
        "generated_at": _utc_now(),
        "commit": _git_commit(repo_root),
        "trace_sha256_expected": expected_trace_sha256,
        "arms": {},
        "skipped": [],
        "notes": [],
    }
    skipped: List[Dict[str, str]] = doc["skipped"]

    if not os.path.isfile(calib_path):
        skipped.append(
            {"item": "calibration", "reason": "raw/sim_calibration.json not found"}
        )
        return doc
    with open(calib_path, "r", encoding="utf-8") as fh:
        calibration = json.load(fh)
    doc["calibration"] = {
        "path": calib_rel,
        "sha256": sha256_file(calib_path),
        "schema": calibration.get("schema"),
    }
    ring = calibration.get("ring") or {}
    bandwidth_raw = ring.get("effective_bandwidth_kbytes_per_s")
    bandwidth: Optional[float] = (
        None if bandwidth_raw is None else float(bandwidth_raw)
    )

    # --- 005 two-node three arms -------------------------------------------
    trace_rel_005 = "reports/005-e2-dispatch-comparison/raw/e2_trace.jsonl"
    trace_005_path = os.path.join(repo_root, trace_rel_005)
    if not os.path.isfile(trace_005_path):
        skipped.append({"item": "005_trace", "reason": "e2_trace.jsonl not found"})
    else:
        actual_sha = sha256_file(trace_005_path)
        if actual_sha != expected_trace_sha256:
            skipped.append(
                {
                    "item": "005_trace",
                    "reason": "sha256 mismatch: %s != %s"
                    % (actual_sha, expected_trace_sha256),
                }
            )
        else:
            trace = load_trace(trace_005_path)
            for arm in ARMS_005:
                report_rel = (
                    "reports/005-e2-dispatch-comparison/raw/%s_bench_report.json"
                    % arm
                )
                events_rel = (
                    "reports/005-e2-dispatch-comparison/raw/%s_events.jsonl" % arm
                )
                report_path = os.path.join(repo_root, report_rel)
                events_path = os.path.join(repo_root, events_rel)
                missing = [
                    os.path.basename(p)
                    for p in (report_path, events_path)
                    if not os.path.isfile(p)
                ]
                if missing:
                    skipped.append(
                        {
                            "item": "005_%s" % arm,
                            "reason": "missing raw: " + ", ".join(missing),
                        }
                    )
                    continue
                with open(report_path, "r", encoding="utf-8") as fh:
                    measured_report = json.load(fh)
                measured_events = load_events(events_path)
                try:
                    run = _run_arm(
                        trace, calibration, TWO_NODE_WORKERS, arm, bandwidth
                    )
                except ValueError as exc:
                    skipped.append(
                        {
                            "item": "005_%s" % arm,
                            "reason": "simulation failed: %s" % exc,
                        }
                    )
                    continue
                doc["arms"][arm] = _arm_record(
                    calib_rel=calib_rel,
                    trace_rel=trace_rel_005,
                    report_rel=report_rel,
                    events_rel=events_rel,
                    config=run["config"],
                    sim=run["sim"],
                    measured_metrics=measured_report.get("metrics") or {},
                    measured_events=measured_events,
                    trace=trace,
                    self_consistency=False,
                )

    # --- 009 single domain (self-consistency) ------------------------------
    trace_rel_009 = "reports/009-e5-homogeneous-baseline/raw/e5_trace.jsonl"
    report_rel_009 = (
        "reports/009-e5-homogeneous-baseline/raw/e5_single_bench_report.json"
    )
    events_rel_009 = (
        "reports/009-e5-homogeneous-baseline/raw/e5_single_events.jsonl"
    )
    trace_009_path = os.path.join(repo_root, trace_rel_009)
    if not os.path.isfile(trace_009_path):
        skipped.append({"item": "009_trace", "reason": "e5_trace.jsonl not found"})
    else:
        actual_sha = sha256_file(trace_009_path)
        if actual_sha != expected_trace_sha256:
            skipped.append(
                {
                    "item": "009_trace",
                    "reason": "sha256 mismatch: %s != %s"
                    % (actual_sha, expected_trace_sha256),
                }
            )
        else:
            report_path = os.path.join(repo_root, report_rel_009)
            events_path = os.path.join(repo_root, events_rel_009)
            missing = [
                os.path.basename(p)
                for p in (report_path, events_path)
                if not os.path.isfile(p)
            ]
            if missing:
                skipped.append(
                    {
                        "item": "single_4090",
                        "reason": "missing raw: " + ", ".join(missing),
                    }
                )
            else:
                trace_009 = load_trace(trace_009_path)
                with open(report_path, "r", encoding="utf-8") as fh:
                    measured_report_009 = json.load(fh)
                measured_events_009 = load_events(events_path)
                try:
                    run_009 = _run_arm(
                        trace_009,
                        calibration,
                        SINGLE_4090_WORKERS,
                        "cp1",
                        bandwidth,
                    )
                except ValueError as exc:
                    skipped.append(
                        {
                            "item": "single_4090",
                            "reason": "simulation failed: %s" % exc,
                        }
                    )
                else:
                    doc["arms"]["single_4090"] = _arm_record(
                        calib_rel=calib_rel,
                        trace_rel=trace_rel_009,
                        report_rel=report_rel_009,
                        events_rel=events_rel_009,
                        config=run_009["config"],
                        sim=run_009["sim"],
                        measured_metrics=measured_report_009.get("metrics") or {},
                        measured_events=measured_events_009,
                        trace=trace_009,
                        self_consistency=True,
                    )

    doc["notes"] = [
        "simulator outputs are model-level only (data_source=simulator:e7-discrete-event); measured metrics come from 005 raw/<arm>_bench_report.json and 009 raw/e5_single_bench_report.json",
        "two-node config: mac-mps 8192 MiB + laptop-4060 6485 MiB (005 cp1 workers_before; the three measured 005 arms recorded 6485/6505/6325 MiB), reserve 1536 MiB each, policy fcfs, slots 1, bandwidth from calibration ring.effective_bandwidth_kbytes_per_s",
        "single_4090 carries self_consistency=true: the white-4090 profile was fitted from the same 009 single events (same trace), so this arm checks engine/model consistency rather than out-of-sample accuracy",
        "simplifications: no coordinator serialization / cold start / capacity jitter; ring decode compute is not exported by 006 (modelled as 0); no parameter tuning was applied to reduce error",
    ]
    return doc


def write_validation(validation: Dict[str, Any], out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(validation, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_path
