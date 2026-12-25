"""FR-1001 E7 calibration: derive simulator parameters from measured raw.

Sources (all read-only, local, git-ignored raw/):
  * reports/005-e2-dispatch-comparison/raw/cp1_{events.jsonl,coordinator.log,workers_before.json}
  * reports/009-e5-homogeneous-baseline/raw/e5_single_{events.jsonl,workers.json}
  * reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json
  * experiments/bench/capacity.py geometry constants

Per-worker CP=1 profiles are fit as ``prefill_ms = intercept + ms_per_token *
prompt_tokens`` (least squares; single-sample -> origin single point) plus
``decode_ms_per_step = median(decode_ms / max(1, output_tokens - 1))``.  The
intercept may be negative (empirical linear approximation, not a physical
first-token cost); the engine clamps prefill to ``MIN_PREFILL_MS``.

Missing raw files are recorded under ``skipped`` and never raise.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from experiments.bench.capacity import (
    DEFAULT_RESERVE_MB,
    capacity_geometry,
)
from sim import CALIBRATION_SCHEMA_VERSION

DEMAND_FORMULA = "(prompt_tokens + max_output_tokens) * bytes_per_token"

_STANDALONE_DOMAIN_RE = re.compile(r"standalone request (\d+) domain (\d+)")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit(repo_root: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # pragma: no cover - defensive
        pass
    return "unknown"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_cp1_domain_map(log_text: str) -> Dict[int, int]:
    """Parse ``standalone request <id> domain <d>`` lines (1-based request id)."""
    out: Dict[int, int] = {}
    for match in _STANDALONE_DOMAIN_RE.finditer(log_text):
        out[int(match.group(1))] = int(match.group(2))
    return out


def parse_bench_events(events: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Group bench-event-v1 events per request into timestamps and token counts."""
    by_req: Dict[str, Dict[str, Any]] = {}
    for ev in events:
        rid = str(ev["request_id"])
        rec = by_req.setdefault(
            rid,
            {
                "request_id": rid,
                "kind": None,
                "prompt_tokens": None,
                "output_tokens": None,
                "arrival_ms": None,
                "admitted_ms": None,
                "first_token_ms": None,
                "finished_ms": None,
            },
        )
        event = ev.get("event")
        ts = int(ev["ts_ms"])
        if event == "arrival":
            rec["arrival_ms"] = ts
            if ev.get("kind") is not None:
                rec["kind"] = ev["kind"]
            if ev.get("prompt_tokens") is not None:
                rec["prompt_tokens"] = int(ev["prompt_tokens"])
        elif event == "admitted":
            rec["admitted_ms"] = ts
        elif event == "first_token":
            rec["first_token_ms"] = ts
        elif event == "finished":
            rec["finished_ms"] = ts
            if ev.get("output_tokens") is not None:
                rec["output_tokens"] = int(ev["output_tokens"])
    return by_req


def ordered_request_ids(by_req: Dict[str, Dict[str, Any]]) -> List[str]:
    """Request ids ordered by (arrival_ms, first seen order)."""
    order = {rid: i for i, rid in enumerate(by_req)}
    return sorted(
        by_req,
        key=lambda rid: (
            by_req[rid]["arrival_ms"] if by_req[rid]["arrival_ms"] is not None else 0,
            order[rid],
        ),
    )


def samples_from_events(
    by_req: Dict[str, Dict[str, Any]],
    domain_by_rid: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Extract (prompt_tokens, prefill_ms, decode_ms, steps) per completed request."""
    samples: List[Dict[str, Any]] = []
    for rid in ordered_request_ids(by_req):
        rec = by_req[rid]
        if (
            rec["prompt_tokens"] is None
            or rec["admitted_ms"] is None
            or rec["first_token_ms"] is None
            or rec["finished_ms"] is None
        ):
            continue
        output_tokens = rec["output_tokens"] if rec["output_tokens"] is not None else 1
        steps = max(1, int(output_tokens) - 1)
        sample: Dict[str, Any] = {
            "request_id": rid,
            "prompt_tokens": int(rec["prompt_tokens"]),
            "output_tokens": int(output_tokens),
            "prefill_ms": float(rec["first_token_ms"] - rec["admitted_ms"]),
            "decode_ms": float(rec["finished_ms"] - rec["first_token_ms"]),
            "steps": steps,
        }
        if domain_by_rid is not None and rid in domain_by_rid:
            sample["domain"] = int(domain_by_rid[rid])
        samples.append(sample)
    return samples


def fit_profile(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit the empirical CP=1 service-time profile from per-request samples."""
    if not samples:
        raise ValueError("fit_profile requires at least one sample")
    xs = [float(s["prompt_tokens"]) for s in samples]
    ys = [float(s["prefill_ms"]) for s in samples]
    n = len(samples)
    if n == 1:
        slope = ys[0] / xs[0] if xs[0] > 0 else 0.0
        intercept = 0.0
        fit = "origin_single_point"
    else:
        xbar = sum(xs) / n
        ybar = sum(ys) / n
        sxx = sum((x - xbar) ** 2 for x in xs)
        sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
        if sxx == 0.0:
            slope = 0.0
            intercept = ybar
            fit = "constant_mean"
        else:
            slope = sxy / sxx
            intercept = ybar - slope * xbar
            fit = "least_squares"

    residuals: List[Dict[str, Any]] = []
    abs_errs: List[float] = []
    for s in samples:
        predicted = intercept + slope * float(s["prompt_tokens"])
        abs_err = abs(predicted - float(s["prefill_ms"]))
        abs_errs.append(abs_err)
        residuals.append(
            {
                "request_id": s["request_id"],
                "prompt_tokens": int(s["prompt_tokens"]),
                "observed_ms": round(float(s["prefill_ms"]), 3),
                "predicted_ms": round(predicted, 3),
                "abs_err_ms": round(abs_err, 3),
            }
        )
    decode_steps = [float(s["decode_ms"]) / max(1, int(s["steps"])) for s in samples]
    return {
        "fit": fit,
        "n": n,
        "intercept_ms": round(intercept, 4),
        "ms_per_token": round(slope, 6),
        "decode_ms_per_step": round(float(statistics.median(decode_steps)), 4),
        "residuals": residuals,
        "mean_abs_err_ms": round(sum(abs_errs) / len(abs_errs), 3),
        "max_abs_err_ms": round(max(abs_errs), 3),
        "samples": [
            {
                "request_id": s["request_id"],
                "prompt_tokens": int(s["prompt_tokens"]),
                "output_tokens": int(s.get("output_tokens", 1)),
                "prefill_ms": round(float(s["prefill_ms"]), 3),
                "decode_ms": round(float(s["decode_ms"]), 3),
                "steps": int(s["steps"]),
                **({"domain": int(s["domain"])} if "domain" in s else {}),
            }
            for s in samples
        ],
    }


def _add_source(sources: List[Dict[str, str]], repo_root: str, path: str) -> str:
    """Record one source file (relative path + sha256), deduplicated."""
    rel = os.path.relpath(path, repo_root)
    for entry in sources:
        if entry["path"] == rel:
            return rel
    sources.append({"path": rel, "sha256": sha256_file(path)})
    return rel


def _profile_name_005(backend: str) -> str:
    backend = (backend or "").lower()
    if backend == "mps":
        return "mac-mps"
    if backend == "cuda":
        return "laptop-4060"
    return "005-%s" % (backend or "unknown")


def _calibrate_005(
    repo_root: str,
    raw_dir: str,
    sources: List[Dict[str, str]],
    skipped: List[Dict[str, str]],
    warnings: List[str],
) -> Dict[str, Any]:
    """Calibrate mac-mps + laptop-4060 profiles from the 005 cp1 arm."""
    events_path = os.path.join(raw_dir, "cp1_events.jsonl")
    log_path = os.path.join(raw_dir, "cp1_coordinator.log")
    workers_path = os.path.join(raw_dir, "cp1_workers_before.json")
    missing = [
        p
        for p in (events_path, log_path, workers_path)
        if not os.path.exists(p)
    ]
    if missing:
        skipped.append(
            {
                "item": "005_cp1_profiles",
                "reason": "missing raw: "
                + ", ".join(os.path.relpath(p, repo_root) for p in missing),
            }
        )
        return {}

    _add_source(sources, repo_root, events_path)
    _add_source(sources, repo_root, log_path)
    _add_source(sources, repo_root, workers_path)
    by_req = parse_bench_events(_load_jsonl(events_path))
    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        domain_map = parse_cp1_domain_map(fh.read())
    ordered = ordered_request_ids(by_req)
    expected_ids = set(range(1, len(ordered) + 1))
    if set(domain_map) != expected_ids:
        # fail-closed: the request -> domain attribution is ambiguous without
        # the complete ``standalone request <id> domain <d>`` map.
        skipped.append(
            {
                "item": "005_cp1_domain_map",
                "reason": "parsed %d unique request ids, expected %d (ids %s)"
                % (
                    len(domain_map),
                    len(ordered),
                    sorted(domain_map),
                ),
            }
        )
        return {}
    domain_by_rid: Dict[str, int] = {
        rid: domain_map[idx + 1] for idx, rid in enumerate(ordered)
    }
    samples = samples_from_events(by_req, domain_by_rid)
    workers = _load_json(workers_path)
    worker_by_domain = {int(w["domain_id"]): w for w in workers}

    profiles: Dict[str, Any] = {}
    for domain_id in sorted(worker_by_domain):
        dom_samples = [s for s in samples if s.get("domain") == domain_id]
        if not dom_samples:
            warnings.append("005 cp1 domain %d has no samples" % domain_id)
            continue
        w = worker_by_domain[domain_id]
        name = _profile_name_005(str(w.get("backend", "")))
        profile = fit_profile(dom_samples)
        profile.update(
            {
                "name": name,
                "backend": w.get("backend"),
                "capacity_mb": w.get("capacity_mb"),
                "effective_capacity_mb": w.get("effective_capacity_mb"),
                "domain_id": domain_id,
                "source_arm": "005-e2-dispatch-comparison/cp1",
                "sample_sources": [
                    os.path.relpath(events_path, repo_root),
                    os.path.relpath(log_path, repo_root),
                    os.path.relpath(workers_path, repo_root),
                ],
            }
        )
        profiles[name] = profile
    return profiles


def _calibrate_009(
    repo_root: str,
    raw_dir: str,
    sources: List[Dict[str, str]],
    skipped: List[Dict[str, str]],
    warnings: List[str],
) -> Dict[str, Any]:
    """Calibrate the white-4090 profile from the 009 single-domain arm."""
    events_path = os.path.join(raw_dir, "e5_single_events.jsonl")
    workers_path = os.path.join(raw_dir, "e5_single_workers.json")
    missing = [p for p in (events_path, workers_path) if not os.path.exists(p)]
    if missing:
        skipped.append(
            {
                "item": "009_single_white4090_profile",
                "reason": "missing raw: "
                + ", ".join(os.path.relpath(p, repo_root) for p in missing),
            }
        )
        return {}
    _add_source(sources, repo_root, events_path)
    _add_source(sources, repo_root, workers_path)
    by_req = parse_bench_events(_load_jsonl(events_path))
    samples = samples_from_events(by_req)
    workers = _load_json(workers_path)
    w = workers[0] if workers else {}
    profile = fit_profile(samples)
    profile.update(
        {
            "name": "white-4090",
            "backend": w.get("backend"),
            "capacity_mb": w.get("capacity_mb"),
            "effective_capacity_mb": w.get("effective_capacity_mb"),
            "domain_id": w.get("domain_id", 0),
            "source_arm": "009-e5-homogeneous-baseline/single",
            "sample_sources": [
                os.path.relpath(events_path, repo_root),
                os.path.relpath(workers_path, repo_root),
            ],
        }
    )
    return {"white-4090": profile}


def _calibrate_ring(
    repo_root: str,
    raw_dir: str,
    sources: List[Dict[str, str]],
    skipped: List[Dict[str, str]],
    warnings: List[str],
) -> Optional[Dict[str, Any]]:
    """Read ring model parameters from the 006 E4 overhead report."""
    report_path = os.path.join(raw_dir, "e4_overhead_report.json")
    if not os.path.exists(report_path):
        skipped.append(
            {
                "item": "006_ring_params",
                "reason": "missing raw: " + os.path.relpath(report_path, repo_root),
            }
        )
        return None
    _add_source(sources, repo_root, report_path)
    report = _load_json(report_path)
    bandwidth = report.get("bandwidth", {}).get("calibration", {})
    wire = report.get("wire_check", {})
    layers: Optional[int] = None
    compute_values: List[float] = []
    for worker in (report.get("workers") or {}).values():
        for block in worker.get("blocks", []):
            if layers is None and block.get("layers") is not None:
                layers = int(block["layers"])
            if block.get("compute_ms_total") is not None:
                compute_values.append(float(block["compute_ms_total"]))
    if layers is None or not compute_values or bandwidth.get("kbytes_per_s") is None:
        warnings.append("006 e4_overhead_report missing layers/compute/bandwidth")
        skipped.append(
            {"item": "006_ring_params", "reason": "incomplete e4 report fields"}
        )
        return None
    return {
        "layers": layers,
        "wire_bytes_per_token_per_layer": wire.get(
            "wire_bytes_per_token_per_layer_expanded"
        ),
        "bytes_per_token_per_layer_kv": wire.get("bytes_per_token_per_layer_kv"),
        "gqa_expansion": wire.get("gqa_expansion"),
        "effective_bandwidth_kbytes_per_s": round(
            float(bandwidth["kbytes_per_s"]), 3
        ),
        "prefill_compute_ms": round(
            float(statistics.median(compute_values)), 3
        ),
        "compute_samples": len(compute_values),
        "decode_compute_ms": None,
        "bandwidth_sample_n": bandwidth.get("n"),
        "source": os.path.relpath(report_path, repo_root),
    }


def calibrate(repo_root: str) -> Dict[str, Any]:
    """Build the full e7-calibration-v0 payload from local measured raw."""
    repo_root = os.path.abspath(repo_root)
    raw_005 = os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw")
    raw_006 = os.path.join(repo_root, "reports/006-e4-overhead-bandwidth/raw")
    raw_009 = os.path.join(repo_root, "reports/009-e5-homogeneous-baseline/raw")

    sources: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []
    warnings: List[str] = []

    profiles: Dict[str, Any] = {}
    profiles.update(_calibrate_005(repo_root, raw_005, sources, skipped, warnings))
    profiles.update(_calibrate_009(repo_root, raw_009, sources, skipped, warnings))
    ring = _calibrate_ring(repo_root, raw_006, sources, skipped, warnings)

    geom = capacity_geometry()
    capacity = {
        "layers": geom["layers"],
        "bytes_per_token_per_layer": geom["bytes_per_token_per_layer"],
        "bytes_per_token": geom["bytes_per_token_all_layers"],
        "reserve_mb": DEFAULT_RESERVE_MB,
        "demand_formula": DEMAND_FORMULA,
        "geometry_source": "experiments/bench/capacity.py::capacity_geometry",
    }

    return {
        "schema": CALIBRATION_SCHEMA_VERSION,
        "generated_at": _utc_now(),
        "commit": _git_commit(repo_root),
        "repo_root": repo_root,
        "profiles": profiles,
        "ring": ring,
        "capacity": capacity,
        "sources": sources,
        "skipped": skipped,
        "warnings": warnings,
        "notes": (
            "profiles are empirical CP=1 fits (prefill_ms = intercept + slope * "
            "prompt_tokens; decode per step median); intercept may be negative "
            "and is clamped to MIN_PREFILL_MS in the engine; ring bytes model "
            "follows 006 GQA-expanded wire (3584 B/token/layer) with the "
            "measured effective bandwidth; capacity demand follows 005 total_kv "
            "(prompt + max_output_tokens) * 12288 B"
        ),
    }


def write_calibration(calibration: Dict[str, Any], out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(calibration, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_path
