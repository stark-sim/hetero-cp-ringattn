"""FR-1004 E7 policy-space sweep: 5 axes x 3 dispatch + policy table.

All outputs are model-level only (calibrated parameters + synthetic traces
from ``experiments.bench.trace_gen``); nothing here is a physical measurement.

Grid (one axis varied at a time, all other dimensions at base)::

    workers    {1, 2, 4, 8}                    white-4090 workers
    hetero     {1, 2, 4, 8}                    slow-worker speed_scale (last of 4)
    bandwidth  {50, 145.438, 500, 1500, 5000, 50000} kB/s
    long_ratio {0.0, 0.25, 0.5, 0.75, 1.0}     trace regenerated per ratio
    quota      {1, 2, 4}                       slots_per_worker

Each point runs dispatch in {cp1, adaptive, ring} with policy fcfs.  Base
scenario: 4 x white-4090 (22406 MiB, reserve 1536 MiB), bw 1500 kB/s,
long_ratio 0.25, slots 1, policy fcfs, dispatch adaptive; trace = gen-trace
seed 101, 64 requests (short 32-64 / 2-4 tok, long 2048-8192 / 4-8 tok,
arrival 0.5/s, long SLO ttft 5000 ms / tpot 200 ms).

Policy table: base scenario x policy {fcfs, capacity-greedy, slo-aware}
x dispatch {cp1, adaptive}.

Missing/invalid calibration (no white-4090 profile, no ring params, ...)
-> recorded under ``skipped`` with empty ``points``/``policy_table``, never
raises.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench.trace_gen import (
    TraceConfig,
    config_to_dict,
    dump_jsonl,
    generate_trace,
)
from sim import SWEEP_SCHEMA_VERSION
from sim.calibrate import _git_commit, _utc_now, sha256_file
from sim.config import SimConfig, WorkerSpec
from sim.engine import simulate_with_metrics

BASE_PROFILE = "white-4090"
BASE_CAPACITY_MB = 22406
BASE_RESERVE_MB = 1536
BASE_WORKERS = 4
BASE_HETERO = 1.0
BASE_BANDWIDTH_KBPS = 1500.0
BASE_LONG_RATIO = 0.25
BASE_SLOTS = 1
BASE_POLICY = "fcfs"
BASE_DISPATCH = "adaptive"

BASE_TRACE_PARAMS: Dict[str, Any] = {
    "seed": 101,
    "num_requests": 64,
    "long_ratio": BASE_LONG_RATIO,
    "short_prompt_tokens": (32, 64),
    "long_prompt_tokens": (2048, 8192),
    "short_output_tokens": (2, 4),
    "long_output_tokens": (4, 8),
    "arrival_rate_per_s": 0.5,
    "start_ms": 0,
    "long_slo_ttft_ms": 5000,
    "long_slo_tpot_ms": 200,
}

AXES: Tuple[Tuple[str, Tuple[Any, ...]], ...] = (
    ("workers", (1, 2, 4, 8)),
    ("hetero", (1.0, 2.0, 4.0, 8.0)),
    ("bandwidth", (50.0, 145.438, 500.0, 1500.0, 5000.0, 50000.0)),
    ("long_ratio", (0.0, 0.25, 0.5, 0.75, 1.0)),
    ("quota", (1, 2, 4)),
)
DISPATCH_AXIS = ("cp1", "adaptive", "ring")
POLICY_AXIS = ("fcfs", "capacity-greedy", "slo-aware")
POLICY_TABLE_DISPATCH = ("cp1", "adaptive")

METRIC_FIELDS = (
    "window_ms",
    "goodput_per_s",
    "slo_met",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "completed",
    "long_acceptance",
    "rejected",
)

NOTES = [
    "synthetic traces from experiments.bench.trace_gen (seed=101, 64 requests, "
    "arrival 0.5/s, long SLO ttft 5000 ms / tpot 200 ms); model-level only, "
    "never physical measurements",
    "base scenario: 4 x white-4090 (22406 MiB, reserve 1536 MiB), bandwidth "
    "1500 kB/s, long_ratio 0.25, slots_per_worker 1, policy fcfs, dispatch "
    "adaptive; each axis varies one dimension and keeps the rest at base, so "
    "the base configuration appears once per axis at its base value",
    "hetero axis: 4 workers, the last worker speed_scale = value (service "
    "times multiplied by speed_scale; 1.0 = homogeneous)",
    "long_ratio axis regenerates the trace per ratio with the same seed=101 "
    "and other trace params; params.trace_sha256 identifies each trace",
    "ring fan-out defaults to all workers (ring_k = workers); ring with k=1 "
    "has zero inter-domain communication in the model (prefill = "
    "prefill_compute_ms, decode step = 0) - a degenerate edge",
    "metrics subset keys: goodput_per_s, slo_met, ttft_p50_ms, ttft_p99_ms, "
    "tpot_p50_ms, completed (=counts.finished), rejected (=counts.rejected), "
    "long_acceptance (=counts.long_acceptance_rate, null when no long "
    "requests), window_ms",
    "slots_per_worker > 1 is a pure concurrency quota; no compute or "
    "bandwidth contention slowdown is modelled",
    "single deterministic seed; no confidence intervals and no parameter tuning",
]


def trace_config(long_ratio: float = BASE_LONG_RATIO) -> TraceConfig:
    """Synthetic sweep trace config (seed 101) with ``long_ratio`` override."""
    params = dict(BASE_TRACE_PARAMS)
    params["long_ratio"] = float(long_ratio)
    return TraceConfig(**params)


def trace_sha256(trace: Sequence[Dict[str, Any]]) -> str:
    """sha256 of the canonical JSONL form of a trace (matches gen-trace)."""
    text = dump_jsonl(list(trace))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_workers(
    n_workers: int = BASE_WORKERS, hetero_ratio: float = BASE_HETERO
) -> List[WorkerSpec]:
    """``n_workers`` white-4090 workers; the last has speed_scale=hetero."""
    n = int(n_workers)
    if n < 1:
        raise ValueError("n_workers must be >= 1")
    slow = float(hetero_ratio)
    return [
        WorkerSpec(
            profile=BASE_PROFILE,
            capacity_mb=BASE_CAPACITY_MB,
            reserve_mb=BASE_RESERVE_MB,
            speed_scale=1.0 if index < n - 1 else slow,
        )
        for index in range(n)
    ]


def _pick(mapping: Any, *path: str) -> Any:
    cur = mapping
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def metrics_subset(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Compact sweep metrics view (``METRIC_FIELDS``, None-safe)."""
    return {
        "window_ms": _pick(metrics, "window_ms"),
        "goodput_per_s": _pick(metrics, "throughput", "goodput_per_s"),
        "slo_met": _pick(metrics, "throughput", "slo_met"),
        "ttft_p50_ms": _pick(metrics, "latency", "ttft_ms", "p50"),
        "ttft_p99_ms": _pick(metrics, "latency", "ttft_ms", "p99"),
        "tpot_p50_ms": _pick(metrics, "latency", "tpot_ms", "p50"),
        "completed": _pick(metrics, "counts", "finished"),
        "rejected": _pick(metrics, "counts", "rejected"),
        "long_acceptance": _pick(metrics, "counts", "long_acceptance_rate"),
    }


def run_scenario(
    trace: Sequence[Dict[str, Any]],
    calibration: Dict[str, Any],
    n_workers: int = BASE_WORKERS,
    hetero_ratio: float = BASE_HETERO,
    bandwidth: float = BASE_BANDWIDTH_KBPS,
    slots: int = BASE_SLOTS,
    policy: str = BASE_POLICY,
    dispatch: str = BASE_DISPATCH,
) -> Dict[str, Any]:
    """Run one sweep scenario and return ``metrics_subset`` of the result."""
    cfg = SimConfig(
        workers=build_workers(n_workers, hetero_ratio),
        dispatch_mode=dispatch,
        policy=policy,
        slots_per_worker=int(slots),
        bandwidth_kbytes_per_s=float(bandwidth),
    )
    cfg.validate()
    result = simulate_with_metrics(trace, cfg, calibration)
    return metrics_subset(result["metrics"])


def _scenario_params(
    n_workers: int,
    hetero_ratio: float,
    bandwidth: float,
    long_ratio: float,
    slots: int,
    policy: str,
    dispatch: str,
    trace_digest: str,
) -> Dict[str, Any]:
    return {
        "workers": int(n_workers),
        "hetero_ratio": float(hetero_ratio),
        "bandwidth_kbytes_per_s": float(bandwidth),
        "long_ratio": float(long_ratio),
        "slots_per_worker": int(slots),
        "policy": policy,
        "dispatch": dispatch,
        "trace_sha256": trace_digest,
    }


def _base_doc(repo_root: str) -> Dict[str, Any]:
    base_trace = generate_trace(trace_config(BASE_LONG_RATIO))
    base_sha = trace_sha256(base_trace)
    return {
        "schema": SWEEP_SCHEMA_VERSION,
        "generated_at": _utc_now(),
        "commit": _git_commit(repo_root),
        "base": {
            "profile": BASE_PROFILE,
            "capacity_mb": BASE_CAPACITY_MB,
            "reserve_mb": BASE_RESERVE_MB,
            "workers": BASE_WORKERS,
            "hetero_ratio": BASE_HETERO,
            "bandwidth_kbytes_per_s": BASE_BANDWIDTH_KBPS,
            "long_ratio": BASE_LONG_RATIO,
            "slots_per_worker": BASE_SLOTS,
            "policy": BASE_POLICY,
            "dispatch": BASE_DISPATCH,
            "trace": config_to_dict(trace_config(BASE_LONG_RATIO)),
            "trace_sha256": base_sha,
        },
        "axes": {name: list(values) for name, values in AXES},
        "dispatch_axis": list(DISPATCH_AXIS),
        "trace_sha256": base_sha,
        "points": [],
        "policy_table": [],
        "skipped": [],
        "notes": list(NOTES),
    }


def sweep(repo_root: str) -> Dict[str, Any]:
    """Run the FR-1004 sweep; missing/invalid calibration -> ``skipped``."""
    repo_root = os.path.abspath(repo_root)
    doc = _base_doc(repo_root)
    calib_rel = "reports/010-e7-simulator/raw/sim_calibration.json"
    calib_path = os.path.join(repo_root, calib_rel)
    if not os.path.isfile(calib_path):
        doc["skipped"].append(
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

    traces: Dict[float, Tuple[List[Dict[str, Any]], str]] = {}

    def trace_for(long_ratio: float) -> Tuple[List[Dict[str, Any]], str]:
        key = float(long_ratio)
        if key not in traces:
            trace = generate_trace(trace_config(key))
            traces[key] = (trace, trace_sha256(trace))
        return traces[key]

    points: List[Dict[str, Any]] = []
    policy_table: List[Dict[str, Any]] = []
    try:
        for axis_name, values in AXES:
            for value in values:
                n_workers = BASE_WORKERS
                hetero_ratio = BASE_HETERO
                bandwidth = BASE_BANDWIDTH_KBPS
                long_ratio = BASE_LONG_RATIO
                slots = BASE_SLOTS
                if axis_name == "workers":
                    n_workers = int(value)
                elif axis_name == "hetero":
                    hetero_ratio = float(value)
                elif axis_name == "bandwidth":
                    bandwidth = float(value)
                elif axis_name == "long_ratio":
                    long_ratio = float(value)
                elif axis_name == "quota":
                    slots = int(value)
                trace, digest = trace_for(long_ratio)
                for dispatch in DISPATCH_AXIS:
                    metrics = run_scenario(
                        trace,
                        calibration,
                        n_workers=n_workers,
                        hetero_ratio=hetero_ratio,
                        bandwidth=bandwidth,
                        slots=slots,
                        policy=BASE_POLICY,
                        dispatch=dispatch,
                    )
                    params = _scenario_params(
                        n_workers,
                        hetero_ratio,
                        bandwidth,
                        long_ratio,
                        slots,
                        BASE_POLICY,
                        dispatch,
                        digest,
                    )
                    points.append(
                        {
                            "axis": axis_name,
                            "value": value,
                            "dispatch": dispatch,
                            "policy": BASE_POLICY,
                            "params": params,
                            "metrics": metrics,
                        }
                    )

        base_trace, base_sha = trace_for(BASE_LONG_RATIO)
        for dispatch in POLICY_TABLE_DISPATCH:
            for policy in POLICY_AXIS:
                metrics = run_scenario(
                    base_trace,
                    calibration,
                    policy=policy,
                    dispatch=dispatch,
                )
                params = _scenario_params(
                    BASE_WORKERS,
                    BASE_HETERO,
                    BASE_BANDWIDTH_KBPS,
                    BASE_LONG_RATIO,
                    BASE_SLOTS,
                    policy,
                    dispatch,
                    base_sha,
                )
                policy_table.append(
                    {
                        "policy": policy,
                        "dispatch": dispatch,
                        "params": params,
                        "metrics": metrics,
                    }
                )
    except ValueError as exc:
        doc["skipped"].append(
            {"item": "sweep", "reason": "simulation failed: %s" % exc}
        )
        return doc

    doc["points"] = points
    doc["policy_table"] = policy_table
    return doc


def write_sweep(sweep_doc: Dict[str, Any], out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sweep_doc, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_path
