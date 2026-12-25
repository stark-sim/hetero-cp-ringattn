"""Multi-arm bench report comparison (FR-503).

Reads bench report JSON payloads (``{meta, artifacts, metrics}``), extracts a
fixed field list per arm, and renders a Markdown comparison table.  Missing
fields stay ``None`` and render as ``n/a`` -- values are never back-filled or
recomputed.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

COMPARE_SCHEMA_VERSION = "bench-compare-v0"

COMPARE_FIELDS = (
    "counts.total",
    "counts.finished",
    "counts.error",
    "counts.rejected",
    "counts.completed_rate",
    "counts.long_total",
    "counts.long_acceptance_rate",
    "counts.long_completion_rate",
    "throughput.goodput_per_s",
    "throughput.slo_met",
    "throughput.slo_violated",
    "latency.ttft_ms.count",
    "latency.ttft_ms.p50",
    "latency.ttft_ms.p99",
    "latency.tpot_ms.count",
    "latency.tpot_ms.p50",
    "latency.tpot_ms.p99",
    "window_ms",
)

_META_FIELDS = ("commit", "data_source", "params")


def load_report(path: str) -> Dict[str, Any]:
    """Load a bench report JSON payload (``{meta, metrics, artifacts}``)."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            payload = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: report must be a JSON object")
    if not isinstance(payload.get("metrics"), dict):
        raise ValueError(f"{path}: report missing 'metrics' object")
    if "meta" in payload and not isinstance(payload["meta"], dict):
        raise ValueError(f"{path}: 'meta' must be an object")
    return payload


def _lookup_metric(metrics: Dict[str, Any], field: str) -> Any:
    node: Any = metrics
    for part in field.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def compare_reports(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Extract fixed fields from each arm's report; missing values -> None."""
    out_arms: Dict[str, Any] = {}
    for arm, report in arms.items():
        if not isinstance(report, dict):
            raise ValueError(f"arm {arm!r} report must be a JSON object")
        metrics = report.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"arm {arm!r} report missing 'metrics' object")
        meta = report.get("meta")
        if not isinstance(meta, dict):
            meta = {}
        out_arms[arm] = {
            "meta": {key: meta.get(key) for key in _META_FIELDS},
            "metrics": {
                field: _lookup_metric(metrics, field)
                for field in COMPARE_FIELDS
            },
        }
    return {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "fields": list(COMPARE_FIELDS),
        "arms": out_arms,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def render_compare_markdown(comparison: Dict[str, Any]) -> str:
    """Render a comparison dict as a Markdown table (arms as columns)."""
    arms = comparison.get("arms")
    if not isinstance(arms, dict):
        arms = {}
    arm_names = list(arms.keys())
    fields = comparison.get("fields")
    if not isinstance(fields, list):
        fields = list(COMPARE_FIELDS)
    lines: List[str] = ["# Bench comparison", ""]
    lines.append(
        f"Schema: `{comparison.get('schema_version', COMPARE_SCHEMA_VERSION)}`"
    )
    lines.append("")
    if not arm_names:
        lines.append("n/a")
        lines.append("")
        return "\n".join(lines)
    lines.append("| field | " + " | ".join(arm_names) + " |")
    lines.append("|---|" + "|".join("---" for _ in arm_names) + "|")
    for key in _META_FIELDS:
        row = [f"meta.{key}"] + [
            _fmt(arms[arm].get("meta", {}).get(key)) for arm in arm_names
        ]
        lines.append("| " + " | ".join(row) + " |")
    for field in fields:
        row = [field] + [
            _fmt(arms[arm].get("metrics", {}).get(field)) for arm in arm_names
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def write_comparison(
    comparison: Dict[str, Any],
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
) -> Optional[str]:
    """Write comparison JSON and/or Markdown; returns the Markdown text."""
    if out_json:
        parent = os.path.dirname(os.path.abspath(out_json))
        os.makedirs(parent, exist_ok=True)
        with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(comparison, fh, indent=2, sort_keys=True)
            fh.write("\n")
    markdown: Optional[str] = None
    if out_md:
        markdown = render_compare_markdown(comparison)
        parent = os.path.dirname(os.path.abspath(out_md))
        os.makedirs(parent, exist_ok=True)
        with open(out_md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(markdown)
    return markdown
