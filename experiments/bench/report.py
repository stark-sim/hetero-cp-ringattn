"""Report rendering with reproducibility header and artifact hashes (FR-204)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence

from experiments.bench import METRICS_VERSION


def sha256_file(path: str) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _metric_rows(metrics: Dict[str, Any]) -> List[tuple]:
    counts = metrics.get("counts", {})
    latency = metrics.get("latency", {})
    ttft = latency.get("ttft_ms", {})
    tpot = latency.get("tpot_ms", {})
    throughput = metrics.get("throughput", {})
    resources = metrics.get("resources", {})
    notes = metrics.get("notes", {})
    return [
        ("window_ms", metrics.get("window_ms")),
        ("counts.total", counts.get("total")),
        ("counts.finished", counts.get("finished")),
        ("counts.error", counts.get("error")),
        ("counts.rejected", counts.get("rejected")),
        ("counts.completed_rate", counts.get("completed_rate")),
        ("counts.long_total", counts.get("long_total")),
        ("counts.long_accepted", counts.get("long_accepted")),
        ("counts.long_acceptance_rate", counts.get("long_acceptance_rate")),
        ("counts.long_finished", counts.get("long_finished")),
        ("counts.long_completion_rate", counts.get("long_completion_rate")),
        ("throughput.goodput_per_s", throughput.get("goodput_per_s")),
        ("throughput.slo_met", throughput.get("slo_met")),
        ("throughput.slo_violated", throughput.get("slo_violated")),
        ("latency.ttft_ms.count", ttft.get("count")),
        ("latency.ttft_ms.mean", ttft.get("mean")),
        ("latency.ttft_ms.p50", ttft.get("p50")),
        ("latency.ttft_ms.p90", ttft.get("p90")),
        ("latency.ttft_ms.p99", ttft.get("p99")),
        ("latency.tpot_ms.count", tpot.get("count")),
        ("latency.tpot_ms.mean", tpot.get("mean")),
        ("latency.tpot_ms.p50", tpot.get("p50")),
        ("latency.tpot_ms.p90", tpot.get("p90")),
        ("latency.tpot_ms.p99", tpot.get("p99")),
        ("resources.peak_mem_mb", resources.get("peak_mem_mb")),
        ("resources.bytes_in", resources.get("bytes_in")),
        ("resources.bytes_out", resources.get("bytes_out")),
        ("resources.inject_count", resources.get("inject_count")),
        ("notes.ttft_excluded", notes.get("ttft_excluded")),
        ("notes.tpot_excluded", notes.get("tpot_excluded")),
        ("notes.unmatched_events", notes.get("unmatched_events")),
    ]


def render_markdown(
    metrics: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render a Markdown report: metadata header, metrics table, hashes."""
    meta = dict(meta or {})
    lines: List[str] = []
    lines.append("# Bench report")
    lines.append("")
    lines.append(f"Metrics schema: `{metrics.get('schema_version', METRICS_VERSION)}`")
    lines.append("")
    lines.append("## Metadata")
    lines.append("")
    lines.append("| key | value |")
    lines.append("|---|---|")
    header_keys = [
        "generated_at",
        "commit",
        "command",
        "model",
        "hardware",
        "data_source",
    ]
    extra_keys = [k for k in meta if k not in header_keys and k != "params"]
    for key in header_keys + extra_keys:
        if key in meta:
            lines.append(f"| {key} | {_fmt(meta[key])} |")
    params = meta.get("params")
    if params:
        for key in sorted(params):
            lines.append(f"| params.{key} | {_fmt(params[key])} |")
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    for name, value in _metric_rows(metrics):
        lines.append(f"| {name} | {_fmt(value)} |")
    lines.append("")
    if artifacts:
        lines.append("## Artifacts")
        lines.append("")
        lines.append("| path | sha256 |")
        lines.append("|---|---|")
        for art in artifacts:
            lines.append(f"| {art.get('path', '')} | {art.get('sha256', '')} |")
        lines.append("")
    return "\n".join(lines)


def build_artifacts(paths: Iterable[str]) -> List[Dict[str, str]]:
    """Compute [{path, sha256}] for existing input files."""
    out: List[Dict[str, str]] = []
    for path in paths:
        out.append({"path": path, "sha256": sha256_file(path)})
    return out


def write_report(
    metrics: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Sequence[Dict[str, Any]]] = None,
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
) -> str:
    """Write JSON and/or Markdown report; returns the Markdown text."""
    markdown = render_markdown(metrics, meta=meta, artifacts=artifacts)
    if out_json:
        payload = {
            "meta": meta or {},
            "artifacts": list(artifacts or []),
            "metrics": metrics,
        }
        with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
    if out_md:
        with open(out_md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(markdown)
    return markdown
