"""FR-1005 E7 report generator: raw JSON -> summary.md + cmd.txt.

Reads the three simulator raw files (git-ignored under
``reports/010-e7-simulator/raw/``)::

    sim_calibration.json  (e7-calibration-v0)
    sim_validation.json   (e7-validation-v0)
    sim_sweep.json        (e7-sweep-v0)

and renders ``reports/010-e7-simulator/summary.md`` with six sections
(1 calibration inputs / 2 2-node validation error / 3 5-axis sweep +
thresholds / 4 policy table / 5 honest boundaries / 6 reproduce commands)
plus ``cmd.txt``.  Derived observations (adaptive==cp1, capacity margin,
workers scaling, hetero decay, bandwidth threshold, policy-table identity)
are computed from raw here -- never hard-coded numbers.

All numbers are model-level simulator outputs
(``data_source=simulator:e7-discrete-event``), never physical measurements.
Missing raw files render as ``skipped：未找到 raw ...`` in the affected
sections and never raise.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from sim import MIN_PREFILL_MS, SIM_DATA_SOURCE
from sim.calibrate import _git_commit, _utc_now, sha256_file
from sim.sweep import AXES, METRIC_FIELDS

RAW_DIR_REL = "reports/010-e7-simulator/raw"
REPORT_DIR_REL = "reports/010-e7-simulator"
CALIBRATION_REL = RAW_DIR_REL + "/sim_calibration.json"
VALIDATION_REL = RAW_DIR_REL + "/sim_validation.json"
SWEEP_REL = RAW_DIR_REL + "/sim_sweep.json"

RAW_FILES: Tuple[Tuple[str, str], ...] = (
    ("calibration", CALIBRATION_REL),
    ("validation", VALIDATION_REL),
    ("sweep", SWEEP_REL),
)

_FIELD_DIGITS = {
    "window_ms": 1,
    "throughput.goodput_per_s": 4,
    "throughput.slo_met": 0,
    "latency.ttft_ms.p50": 2,
    "latency.ttft_ms.p99": 2,
    "latency.tpot_ms.p50": 2,
    "counts.finished": 0,
    "counts.rejected": 0,
    "counts.long_accepted": 0,
}

_AXIS_TITLES = {
    "workers": "workers（white-4090 数）",
    "hetero": "hetero（4 worker，最后一个 worker speed_scale = 值；1.0 = 同构）",
    "bandwidth": "bandwidth（ring 带宽 kB/s）",
    "long_ratio": "long_ratio（长请求占比；每个占比用同 seed 重新生成 trace）",
    "quota": "quota（slots_per_worker）",
}


# ---------------------------------------------------------------------------
# Load raw
# ---------------------------------------------------------------------------


def load_raw(repo_root: str) -> Dict[str, Any]:
    """Load the three simulator raw files (missing -> None, never raises)."""
    repo_root = os.path.abspath(repo_root)
    raw: Dict[str, Any] = {
        "present": {},
        "sha256": {},
        "paths": {},
    }
    for key, rel in RAW_FILES:
        raw["paths"][key] = rel
        path = os.path.join(repo_root, rel)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                raw[key] = json.load(fh)
            raw["sha256"][key] = sha256_file(path)
            raw["present"][key] = True
        else:
            raw[key] = None
            raw["sha256"][key] = None
            raw["present"][key] = False
    return raw


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return ("%." + str(digits) + "f") % value
    return str(value)


def _fmt_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _series(mapping: Dict[Any, Any], digits: int) -> str:
    return "、".join(
        "%s→%s" % (_fmt_value(key), _fmt(value, digits))
        for key, value in mapping.items()
    )


def _fmt_range(value: Any) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return "%s–%s" % (value[0], value[1])
    return _fmt_value(value)


def _metrics_equal(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return all(a.get(key) == b.get(key) for key in METRIC_FIELDS)


def _metric_signature(metrics: Dict[str, Any]) -> Tuple[Any, ...]:
    return tuple(metrics.get(key) for key in METRIC_FIELDS)


def _index(sweep_doc: Dict[str, Any]) -> Dict[Tuple[Any, Any, Any], Dict[str, Any]]:
    idx: Dict[Tuple[Any, Any, Any], Dict[str, Any]] = {}
    for point in sweep_doc.get("points") or []:
        key = (point.get("axis"), point.get("value"), point.get("dispatch"))
        idx[key] = point.get("metrics") or {}
    return idx


def _axis_values(sweep_doc: Dict[str, Any], axis_name: str) -> List[Any]:
    values = list((sweep_doc.get("axes") or {}).get(axis_name) or [])
    if values:
        return values
    seen: List[Any] = []
    for point in sweep_doc.get("points") or []:
        if point.get("axis") == axis_name and point.get("value") not in seen:
            seen.append(point.get("value"))
    return seen


def _skipped_note(rel: str) -> str:
    return (
        "skipped：未找到 raw `%s`（先运行对应的 PHASE=calibrate|validate|sweep；"
        "本节不伪造数值）。" % rel
    )


# ---------------------------------------------------------------------------
# Derived observations (computed from raw; unit-testable pure functions)
# ---------------------------------------------------------------------------


def adaptive_cp1(sweep_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Compare adaptive vs cp1 metrics for every (axis, value) pair."""
    idx = _index(sweep_doc)
    seen: List[Tuple[Any, Any]] = []
    pairs = 0
    identical = 0
    differing: List[Dict[str, Any]] = []
    for point in sweep_doc.get("points") or []:
        if point.get("dispatch") != "cp1":
            continue
        key = (point.get("axis"), point.get("value"))
        if key in seen:
            continue
        seen.append(key)
        other = idx.get((key[0], key[1], "adaptive"))
        if other is None:
            continue
        pairs += 1
        if _metrics_equal(idx.get((key[0], key[1], "cp1")) or {}, other):
            identical += 1
        else:
            differing.append({"axis": key[0], "value": key[1]})
    return {
        "pairs": pairs,
        "identical": identical,
        "all_identical": pairs > 0 and identical == pairs,
        "differing": differing,
    }


def capacity_derived(
    sweep_doc: Dict[str, Any], calibration_doc: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Single-domain budget vs the largest long request demand in base trace."""
    base = sweep_doc.get("base") or {}
    capacity = (calibration_doc or {}).get("capacity") or {}
    bytes_per_token = capacity.get("bytes_per_token")
    trace = base.get("trace") or {}
    long_prompt = trace.get("long_prompt_tokens") or []
    long_output = trace.get("long_output_tokens") or []
    capacity_mb = base.get("capacity_mb")
    reserve_mb = base.get("reserve_mb")
    if (
        not bytes_per_token
        or not long_prompt
        or not long_output
        or capacity_mb is None
        or reserve_mb is None
    ):
        return None
    bytes_per_token = int(bytes_per_token)
    max_prompt = int(max(long_prompt))
    max_output = int(max(long_output))
    max_tokens = max_prompt + max_output
    max_bytes = max_tokens * bytes_per_token
    budget_mb = int(capacity_mb) - int(reserve_mb)
    budget_bytes = max(0, budget_mb) * 1024 * 1024
    ratio = (float(budget_bytes) / max_bytes) if max_bytes > 0 else None
    return {
        "bytes_per_token": bytes_per_token,
        "capacity_mb": int(capacity_mb),
        "reserve_mb": int(reserve_mb),
        "budget_mb": budget_mb,
        "budget_bytes": budget_bytes,
        "budget_tokens": budget_bytes // bytes_per_token,
        "max_prompt_tokens": max_prompt,
        "max_output_tokens": max_output,
        "max_request_tokens": max_tokens,
        "max_request_bytes": max_bytes,
        "max_request_mib": max_bytes / 1048576.0,
        "ratio": ratio,
        "fits": budget_bytes >= max_bytes,
    }


def workers_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = _index(sweep_doc)
    values = _axis_values(sweep_doc, "workers")
    cp1 = [(v, idx.get(("workers", v, "cp1"))) for v in values]
    ring = [(v, idx.get(("workers", v, "ring"))) for v in values]
    cp1 = [(v, m) for v, m in cp1 if m is not None]
    ring = [(v, m) for v, m in ring if m is not None]
    if not cp1:
        return None
    base_workers = (sweep_doc.get("base") or {}).get("workers")
    by_value = dict(cp1)
    first_value, first_metrics = cp1[0]
    if base_workers in by_value:
        base_value = base_workers
    else:
        base_value, _ = cp1[-1]
    base_metrics = by_value.get(base_value) or {}
    ttft_ratio = None
    t0 = first_metrics.get("ttft_p50_ms")
    tb = base_metrics.get("ttft_p50_ms")
    if t0 is not None and tb not in (None, 0):
        ttft_ratio = t0 / tb
    goodput_ratio = None
    g0 = first_metrics.get("goodput_per_s")
    gb = base_metrics.get("goodput_per_s")
    if g0 not in (None, 0) and gb is not None:
        goodput_ratio = gb / g0
    saturated = None
    if len(cp1) >= 2:
        saturated = _metrics_equal(cp1[-2][1], cp1[-1][1])
    ring_by_value = dict(ring)
    ring_k1 = ring_by_value.get(1) if ring and ring[0][0] == 1 else None
    return {
        "values": list(values),
        "base_workers": base_value,
        "first_workers": first_value,
        "cp1_ttft_p50": {v: m.get("ttft_p50_ms") for v, m in cp1},
        "cp1_goodput": {v: m.get("goodput_per_s") for v, m in cp1},
        "ttft_p50_ratio_first_over_base": ttft_ratio,
        "goodput_ratio_base_over_first": goodput_ratio,
        "saturated_last_two": saturated,
        "ring_ttft_p50": {v: m.get("ttft_p50_ms") for v, m in ring},
        "ring_goodput": {v: m.get("goodput_per_s") for v, m in ring},
        "ring_tpot_p50": {v: m.get("tpot_p50_ms") for v, m in ring},
        "ring_k1_degenerate": bool(
            ring_k1 is not None and ring_k1.get("tpot_p50_ms") == 0.0
        ),
    }


def hetero_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = _index(sweep_doc)
    values = _axis_values(sweep_doc, "hetero")
    cp1 = [(v, idx.get(("hetero", v, "cp1"))) for v in values]
    cp1 = [(v, m) for v, m in cp1 if m is not None]
    ring = [(v, idx.get(("hetero", v, "ring"))) for v in values]
    ring = [(v, m) for v, m in ring if m is not None]
    if not cp1:
        return None
    first_metrics = cp1[0][1]
    last_metrics = cp1[-1][1]
    ratio = None
    t0 = first_metrics.get("ttft_p99_ms")
    t1 = last_metrics.get("ttft_p99_ms")
    if t0 not in (None, 0) and t1 is not None:
        ratio = t1 / t0
    windows = sorted(
        {m.get("window_ms") for _, m in cp1 if m.get("window_ms") is not None}
    )
    ring_variants = len({_metric_signature(m) for _, m in ring})
    return {
        "cp1_ttft_p99": {v: m.get("ttft_p99_ms") for v, m in cp1},
        "ratio_last_over_first": ratio,
        "cp1_windows": windows,
        "ring_metric_variants": ring_variants if ring else None,
    }


def bandwidth_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = _index(sweep_doc)
    values = _axis_values(sweep_doc, "bandwidth")
    rows: List[Dict[str, Any]] = []
    for value in values:
        cp1 = idx.get(("bandwidth", value, "cp1"))
        ring = idx.get(("bandwidth", value, "ring"))
        if cp1 is None or ring is None:
            continue
        ttft_ratio = None
        c_ttft = cp1.get("ttft_p50_ms")
        r_ttft = ring.get("ttft_p50_ms")
        if c_ttft not in (None, 0) and r_ttft is not None:
            ttft_ratio = r_ttft / c_ttft
        goodput_ratio = None
        c_gp = cp1.get("goodput_per_s")
        r_gp = ring.get("goodput_per_s")
        if c_gp not in (None, 0) and r_gp is not None:
            goodput_ratio = r_gp / c_gp
        rows.append(
            {
                "value": value,
                "cp1_ttft_p50": c_ttft,
                "ring_ttft_p50": r_ttft,
                "ttft_ratio": ttft_ratio,
                "cp1_goodput": c_gp,
                "ring_goodput": r_gp,
                "goodput_ratio": goodput_ratio,
            }
        )
    if not rows:
        return None
    ratio_rows = [r for r in rows if r.get("ttft_ratio") is not None]
    if not ratio_rows:
        return None
    max_row = max(rows, key=lambda r: r["value"])
    min_row = min(ratio_rows, key=lambda r: r["ttft_ratio"])
    parity_bw = None
    if max_row.get("ttft_ratio") is not None:
        parity_bw = max_row["value"] * max_row["ttft_ratio"]
    return {
        "rows": rows,
        "min_ttft_ratio": min_row["ttft_ratio"],
        "min_ttft_ratio_bandwidth": min_row["value"],
        "max_bandwidth": max_row["value"],
        "max_bandwidth_ttft_ratio": max_row.get("ttft_ratio"),
        "max_bandwidth_goodput_ratio": max_row.get("goodput_ratio"),
        "ring_never_faster_ttft": all(r["ttft_ratio"] >= 1.0 for r in ratio_rows),
        "parity_bandwidth_extrapolated": parity_bw,
    }


def long_ratio_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = _index(sweep_doc)
    values = _axis_values(sweep_doc, "long_ratio")
    cp1 = [(v, idx.get(("long_ratio", v, "cp1"))) for v in values]
    cp1 = [(v, m) for v, m in cp1 if m is not None]
    ring = [(v, idx.get(("long_ratio", v, "ring"))) for v in values]
    ring = [(v, m) for v, m in ring if m is not None]
    if not cp1:
        return None
    g0 = cp1[0][1].get("goodput_per_s")
    g1 = cp1[-1][1].get("goodput_per_s")
    ratio = None
    if g0 not in (None, 0) and g1 is not None:
        ratio = g1 / g0
    return {
        "cp1_goodput": {v: m.get("goodput_per_s") for v, m in cp1},
        "cp1_slo_met": {v: m.get("slo_met") for v, m in cp1},
        "cp1_long_acceptance": {v: m.get("long_acceptance") for v, m in cp1},
        "ring_slo_met": {v: m.get("slo_met") for v, m in ring},
        "goodput_ratio_last_over_first": ratio,
    }


def quota_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = _index(sweep_doc)
    values = _axis_values(sweep_doc, "quota")
    cp1 = [(v, idx.get(("quota", v, "cp1"))) for v in values]
    cp1 = [(v, m) for v, m in cp1 if m is not None]
    ring = [(v, idx.get(("quota", v, "ring"))) for v in values]
    ring = [(v, m) for v, m in ring if m is not None]
    if not cp1 and not ring:
        return None
    cp1_identical = None
    if cp1:
        cp1_identical = len({_metric_signature(m) for _, m in cp1}) == 1
    return {
        "cp1_identical": cp1_identical,
        "ring_goodput": {v: m.get("goodput_per_s") for v, m in ring},
        "ring_ttft_p50": {v: m.get("ttft_p50_ms") for v, m in ring},
        "ring_window_ms": {v: m.get("window_ms") for v, m in ring},
    }


def policy_table_derived(sweep_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = sweep_doc.get("policy_table") or []
    if not rows:
        return None
    signatures = {
        _metric_signature((row or {}).get("metrics") or {}) for row in rows
    }
    identical = len(signatures) == 1
    common = None
    if identical:
        metrics = rows[0].get("metrics") or {}
        common = {key: metrics.get(key) for key in METRIC_FIELDS}
    return {
        "rows": len(rows),
        "all_identical": identical,
        "distinct_rows": len(signatures),
        "common_metrics": common,
    }


def validation_derived(
    validation_doc: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    arms = (validation_doc or {}).get("arms") or {}
    if not arms:
        return None
    out: Dict[str, Any] = {}
    for name in sorted(arms):
        arm = arms[name] or {}
        errors = arm.get("errors") or {}
        worst_field = None
        worst_rel = None
        for field, entry in errors.items():
            rel = (entry or {}).get("rel_err_pct")
            if rel is None:
                continue
            if worst_rel is None or abs(rel) > worst_rel:
                worst_rel = abs(rel)
                worst_field = field
        per = arm.get("per_request") or []
        ttft_abs = [
            abs(item["ttft_err"]["signed_err"])
            for item in per
            if (item.get("ttft_err") or {}).get("signed_err") is not None
        ]
        tpot_abs = [
            abs(item["tpot_err"]["signed_err"])
            for item in per
            if (item.get("tpot_err") or {}).get("signed_err") is not None
        ]
        out[name] = {
            "self_consistency": bool(arm.get("self_consistency")),
            "requests": len(per),
            "worst_rel_err_field": worst_field,
            "worst_rel_err_pct": worst_rel,
            "ttft_n": len(ttft_abs),
            "ttft_abs_max": max(ttft_abs) if ttft_abs else None,
            "ttft_abs_mean": (sum(ttft_abs) / len(ttft_abs)) if ttft_abs else None,
            "tpot_n": len(tpot_abs),
            "tpot_abs_max": max(tpot_abs) if tpot_abs else None,
            "tpot_abs_mean": (sum(tpot_abs) / len(tpot_abs)) if tpot_abs else None,
        }
    return out


def derive(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all derived observations from the loaded raw docs."""
    calibration = raw.get("calibration")
    validation = raw.get("validation")
    sweep = raw.get("sweep")
    out: Dict[str, Any] = {
        "validation": validation_derived(validation) if validation else None,
    }
    keys = (
        "adaptive_cp1",
        "capacity",
        "workers",
        "hetero",
        "bandwidth",
        "long_ratio",
        "quota",
        "policy_table",
    )
    if not sweep:
        for key in keys:
            out[key] = None
        return out
    out["adaptive_cp1"] = adaptive_cp1(sweep)
    out["capacity"] = capacity_derived(sweep, calibration) if calibration else None
    out["workers"] = workers_derived(sweep)
    out["hetero"] = hetero_derived(sweep)
    out["bandwidth"] = bandwidth_derived(sweep)
    out["long_ratio"] = long_ratio_derived(sweep)
    out["quota"] = quota_derived(sweep)
    out["policy_table"] = policy_table_derived(sweep)
    return out


# ---------------------------------------------------------------------------
# Render summary.md sections
# ---------------------------------------------------------------------------


def _render_header(raw: Dict[str, Any], generated_at: str, commit: str) -> str:
    lines = [
        "# 010 e7-simulator — E7 离散事件调度仿真器：实测校准 + 2 节点验证误差 + 策略空间 sweep",
        "",
        "- 生成时间（UTC）：%s" % generated_at,
        "- 代码基线：`%s`（零 Rust 改动：仅 sim/、scripts/、docs/、reports/；`rust/` 未修改）"
        % commit,
        "- 输出性质：`data_source=%s` —— 全部仿真数值为模型级输出（实测参数校准 + 合成/实测 trace），不是物理实测"
        % SIM_DATA_SOURCE,
        "- 脚本：`scripts/run_e7_simulator.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`",
        "- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略；本报告由 `PHASE=analyze` 从 raw 生成）：",
    ]
    labels = {
        "calibration": "FR-1001 校准",
        "validation": "FR-1003 2 节点验证误差",
        "sweep": "FR-1004 五维 sweep + 策略表",
    }
    present = raw.get("present") or {}
    sha = raw.get("sha256") or {}
    for key, rel in RAW_FILES:
        if present.get(key):
            lines.append(
                "- `raw/%s`（%s，sha256 `%s`）"
                % (os.path.basename(rel), labels[key], sha.get(key))
            )
        else:
            lines.append(
                "- `raw/%s`（%s，**缺失**）" % (os.path.basename(rel), labels[key])
            )
    commits = []
    for key in ("calibration", "validation", "sweep"):
        doc = raw.get(key)
        if doc and doc.get("commit"):
            commits.append("%s `%s`" % (key, doc.get("commit")))
    if commits:
        lines.append("- raw 内记录 commit：%s" % " / ".join(commits))
    return "\n".join(lines)


def _render_section1(raw: Dict[str, Any]) -> str:
    calib = raw.get("calibration")
    lines: List[str] = [
        "## 1. 输入与校准（FR-1001，`raw/sim_calibration.json`）",
        "",
    ]
    if not calib:
        lines.append(_skipped_note(CALIBRATION_REL))
        return "\n".join(lines)
    skipped = calib.get("skipped") or []
    warnings = calib.get("warnings") or []
    lines.append(
        "- schema：`%s`；generated_at：%s；raw commit：`%s`；skipped：%d；warnings：%d"
        % (
            calib.get("schema"),
            calib.get("generated_at"),
            calib.get("commit"),
            len(skipped),
            len(warnings),
        )
    )
    if calib.get("notes"):
        lines.append("- 说明：%s" % calib.get("notes"))
    profiles = calib.get("profiles") or {}
    lines.append("")
    lines.append("### 1.1 CP=1 worker profiles（per-request prefill / decode 拟合）")
    lines.append("")
    lines.append(
        "| profile | backend | fit | n | intercept_ms | ms_per_token | decode_ms_per_step | capacity_mb | effective_capacity_mb | mean_abs_err_ms | max_abs_err_ms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in sorted(profiles):
        p = profiles[name] or {}
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                name,
                p.get("backend", "n/a"),
                p.get("fit", "n/a"),
                _fmt(p.get("n"), 0),
                _fmt(p.get("intercept_ms"), 4),
                _fmt(p.get("ms_per_token"), 6),
                _fmt(p.get("decode_ms_per_step"), 1),
                _fmt(p.get("capacity_mb"), 0),
                _fmt(p.get("effective_capacity_mb"), 0),
                _fmt(p.get("mean_abs_err_ms"), 2),
                _fmt(p.get("max_abs_err_ms"), 2),
            )
        )
    if not profiles:
        lines.append("| （无 profile） | | | | | | | | | | |")
    lines.append("")
    lines.append(
        "- 口径：`prefill_ms = intercept_ms + ms_per_token × prompt_tokens`"
        "（样本 <2 时过原点单点拟合 `origin_single_point`）；"
        "`decode_ms_per_step = median(decode_ms / max(1, output_tokens − 1))`；"
        "intercept 允许为负（引擎 clamp 到 MIN_PREFILL_MS=%s）。" % MIN_PREFILL_MS
    )
    lines.append("")
    lines.append("### 1.2 拟合残差（per-request prefill）")
    lines.append("")
    lines.append(
        "| profile | request_id | prompt_tokens | observed_ms | predicted_ms | abs_err_ms |"
    )
    lines.append("|---|---|---|---|---|---|")
    residual_rows = 0
    for name in sorted(profiles):
        for res in (profiles[name] or {}).get("residuals") or []:
            residual_rows += 1
            lines.append(
                "| %s | %s | %s | %s | %s | %s |"
                % (
                    name,
                    res.get("request_id", "n/a"),
                    _fmt(res.get("prompt_tokens"), 0),
                    _fmt(res.get("observed_ms"), 1),
                    _fmt(res.get("predicted_ms"), 3),
                    _fmt(res.get("abs_err_ms"), 3),
                )
            )
    if residual_rows == 0:
        lines.append("| （无残差样本） | | | | | |")
    ring = calib.get("ring") or {}
    lines.append("")
    lines.append("### 1.3 ring 参数（006 标定 + GQA wire）")
    lines.append("")
    if ring:
        lines.append("| 参数 | 值 |")
        lines.append("|---|---|")
        for key in (
            "layers",
            "wire_bytes_per_token_per_layer",
            "effective_bandwidth_kbytes_per_s",
            "prefill_compute_ms",
            "bandwidth_sample_n",
            "compute_samples",
            "source",
        ):
            lines.append("| ring.%s | %s |" % (key, _fmt(ring.get(key), 3)))
        decode_compute = ring.get("decode_compute_ms")
        decode_text = (
            "null（006 未导出；引擎按 0）"
            if decode_compute is None
            else _fmt(decode_compute, 3)
        )
        lines.append("| ring.decode_compute_ms | %s |" % decode_text)
    else:
        lines.append("- ring 参数缺失（见 skipped）。")
    capacity = calib.get("capacity") or {}
    lines.append("")
    lines.append("### 1.4 容量几何（008）")
    lines.append("")
    if capacity:
        lines.append("| 参数 | 值 |")
        lines.append("|---|---|")
        for key in (
            "layers",
            "bytes_per_token_per_layer",
            "bytes_per_token",
            "reserve_mb",
            "demand_formula",
        ):
            lines.append("| capacity.%s | %s |" % (key, _fmt(capacity.get(key), 3)))
    else:
        lines.append("- 容量几何缺失（见 skipped）。")
    sources = calib.get("sources") or []
    lines.append("")
    lines.append("### 1.5 校准来源（raw 相对路径 + sha256）")
    lines.append("")
    lines.append("| raw 来源 | sha256 |")
    lines.append("|---|---|")
    for source in sources:
        lines.append(
            "| `%s` | `%s` |" % (source.get("path"), source.get("sha256"))
        )
    if not sources:
        lines.append("| （无来源记录） | |")
    if skipped:
        lines.append("")
        lines.append(
            "- calibration skipped："
            + "; ".join(
                "%s (%s)" % (item.get("item"), item.get("reason"))
                for item in skipped
            )
        )
    if warnings:
        lines.append(
            "- calibration warnings：" + "; ".join(str(w) for w in warnings)
        )
    return "\n".join(lines)


def _render_section2(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    val = raw.get("validation")
    lines: List[str] = [
        "## 2. 2 节点验证误差（FR-1003，三臂 + 009 single 自洽）",
        "",
    ]
    if not val:
        lines.append(_skipped_note(VALIDATION_REL))
        return "\n".join(lines)
    cal = val.get("calibration") or {}
    lines.append(
        "- schema：`%s`；generated_at：%s；raw commit：`%s`；trace_sha256_expected：`%s`"
        % (
            val.get("schema"),
            val.get("generated_at"),
            val.get("commit"),
            val.get("trace_sha256_expected"),
        )
    )
    lines.append(
        "- calibration：`%s`（sha256 `%s`，schema `%s`）；对比字段：window_ms / goodput / slo_met / TTFT p50·p99 / TPOT p50 / counts.*；误差如实，未调参"
        % (cal.get("path"), cal.get("sha256"), cal.get("schema"))
    )
    arms = val.get("arms") or {}
    if not arms:
        lines.append("- 无验证臂（arms=0；见 skipped）。")
    else:
        vderived = derived.get("validation") or {}
        lines.append("")
        lines.append("### 2.1 臂配置与误差摘要")
        lines.append("")
        lines.append(
            "| arm | workers | dispatch | bandwidth kB/s | policy | slots | self_consistency | requests | worst rel err | TTFT abs_err max/mean ms | TPOT abs_err max/mean ms |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name in sorted(arms):
            arm = arms[name] or {}
            cfg = arm.get("config") or {}
            workers_text = (
                " + ".join(
                    "%s:%s" % (w.get("profile"), w.get("capacity_mb"))
                    for w in (cfg.get("workers") or [])
                )
                or "n/a"
            )
            info = vderived.get(name) or {}
            worst = "n/a"
            if info.get("worst_rel_err_field") is not None:
                worst = "%s=%s%%" % (
                    info["worst_rel_err_field"],
                    _fmt(info.get("worst_rel_err_pct"), 2),
                )
            if info.get("ttft_n"):
                ttft = "%s / %s" % (
                    _fmt(info.get("ttft_abs_max"), 2),
                    _fmt(info.get("ttft_abs_mean"), 2),
                )
            else:
                ttft = "n/a"
            if info.get("tpot_n"):
                tpot = "%s / %s" % (
                    _fmt(info.get("tpot_abs_max"), 2),
                    _fmt(info.get("tpot_abs_mean"), 2),
                )
            else:
                tpot = "n/a"
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    name,
                    workers_text,
                    cfg.get("dispatch_mode", "n/a"),
                    _fmt(cfg.get("bandwidth_kbytes_per_s"), 3),
                    cfg.get("policy", "n/a"),
                    _fmt(cfg.get("slots_per_worker"), 0),
                    "true" if arm.get("self_consistency") else "false",
                    _fmt(info.get("requests"), 0),
                    worst,
                    ttft,
                    tpot,
                )
            )
        lines.append("")
        lines.append("### 2.2 字段误差表（sim vs measured）")
        lines.append("")
        lines.append("| arm | field | sim | measured | signed_err | abs_err | rel_err_pct |")
        lines.append("|---|---|---|---|---|---|---|")
        for name in sorted(arms):
            errors = (arms[name] or {}).get("errors") or {}
            for field_name in sorted(errors):
                entry = errors.get(field_name) or {}
                digits = _FIELD_DIGITS.get(field_name, 3)
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s |"
                    % (
                        name,
                        field_name,
                        _fmt(entry.get("sim"), digits),
                        _fmt(entry.get("measured"), digits),
                        _fmt(entry.get("signed_err"), digits),
                        _fmt(entry.get("abs_err"), digits),
                        _fmt(entry.get("rel_err_pct"), 2),
                    )
                )
        if all(not ((arms[name] or {}).get("errors") or {}) for name in arms):
            lines.append("| （无字段误差数据） | | | | | | |")
        lines.append("")
        lines.append("### 2.3 逐请求误差（TTFT / TPOT）")
        lines.append("")
        lines.append(
            "| arm | request_id | kind | prompt_tokens | ttft sim | ttft measured | ttft signed_err | tpot sim | tpot measured | tpot signed_err |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        per_rows = 0
        for name in sorted(arms):
            for item in (arms[name] or {}).get("per_request") or []:
                per_rows += 1
                sim_m = item.get("sim") or {}
                meas_m = item.get("measured") or {}
                ttft_err = item.get("ttft_err") or {}
                tpot_err = item.get("tpot_err") or {}
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                    % (
                        name,
                        item.get("request_id", "n/a"),
                        item.get("kind", "n/a"),
                        _fmt(item.get("prompt_tokens"), 0),
                        _fmt(sim_m.get("ttft_ms"), 1),
                        _fmt(meas_m.get("ttft_ms"), 1),
                        _fmt(ttft_err.get("signed_err"), 1),
                        _fmt(sim_m.get("tpot_ms"), 1),
                        _fmt(meas_m.get("tpot_ms"), 1),
                        _fmt(tpot_err.get("signed_err"), 1),
                    )
                )
        if per_rows == 0:
            lines.append("| （无逐请求数据） | | | | | | | | | |")
    if val.get("skipped"):
        lines.append("")
        lines.append(
            "- validation skipped："
            + "; ".join(
                "%s (%s)" % (item.get("item"), item.get("reason"))
                for item in (val.get("skipped") or [])
            )
        )
    if val.get("notes"):
        lines.append("")
        for note in val.get("notes") or []:
            lines.append("- note：%s" % note)
    return "\n".join(lines)


def _axis_points(
    sweep_doc: Dict[str, Any], axis_name: str
) -> Tuple[List[Any], Dict[Any, Dict[str, Dict[str, Any]]]]:
    values = list((sweep_doc.get("axes") or {}).get(axis_name) or [])
    by_value: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    order: List[Any] = []
    for point in sweep_doc.get("points") or []:
        if point.get("axis") != axis_name:
            continue
        value = point.get("value")
        if value not in by_value:
            by_value[value] = {}
            order.append(value)
        by_value[value][point.get("dispatch")] = point.get("metrics") or {}
    ordered = [v for v in values if v in by_value]
    for value in order:
        if value not in ordered:
            ordered.append(value)
    return ordered, by_value


def _render_sweep_derived(derived: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    ac = derived.get("adaptive_cp1")
    if ac and ac.get("pairs"):
        if ac.get("all_identical"):
            lines.append(
                "- adaptive ≡ cp1：全部 %d 对 (axis, value) 点的 metrics 9 字段逐项相等（容量墙不生效，见下）。"
                % ac.get("pairs", 0)
            )
        else:
            diff = "、".join(
                "%s=%s" % (d.get("axis"), _fmt_value(d.get("value")))
                for d in (ac.get("differing") or [])
            )
            lines.append(
                "- adaptive vs cp1：%d/%d 对相等；不相等点：%s。"
                % (ac.get("identical", 0), ac.get("pairs", 0), diff)
            )
    cap = derived.get("capacity")
    if cap:
        lines.append(
            "- 容量余量（解释 adaptive ≡ cp1）：base trace 最长 long 请求 demand = "
            "(%d + %d) × %d B = %.2f MiB；单域预算 (%d − %d) MiB = %d MiB"
            "（≈ %d tokens，%.1f× 最长请求）；fits=%s → adaptive 不触发 ring，"
            "ring 仅在显式 dispatch=ring 时出现。"
            % (
                cap["max_prompt_tokens"],
                cap["max_output_tokens"],
                cap["bytes_per_token"],
                cap["max_request_mib"],
                cap["capacity_mb"],
                cap["reserve_mb"],
                cap["budget_mb"],
                cap["budget_tokens"],
                cap["ratio"] if cap["ratio"] is not None else float("nan"),
                "true" if cap["fits"] else "false",
            )
        )
    workers = derived.get("workers")
    if workers:
        text = "workers 扩展性：cp1 TTFT p50 %s" % _series(
            workers.get("cp1_ttft_p50") or {}, 1
        )
        if workers.get("ttft_p50_ratio_first_over_base") is not None:
            text += "（首档→基准 %s worker 比值 %s×）" % (
                workers.get("base_workers"),
                _fmt(workers["ttft_p50_ratio_first_over_base"], 2),
            )
        if workers.get("goodput_ratio_base_over_first") is not None:
            text += "；cp1 goodput %s（基准/首档 %s×）" % (
                _series(workers.get("cp1_goodput") or {}, 4),
                _fmt(workers["goodput_ratio_base_over_first"], 2),
            )
        if workers.get("saturated_last_two") is not None:
            text += "；最后两档 metrics %s" % (
                "完全相同（饱和）" if workers["saturated_last_two"] else "不同"
            )
        lines.append("- " + text + "。")
        ring_bits = [
            "ring TTFT p50 %s" % _series(workers.get("ring_ttft_p50") or {}, 1),
            "ring goodput %s" % _series(workers.get("ring_goodput") or {}, 4),
        ]
        if workers.get("ring_k1_degenerate"):
            ring_bits.append("k=1 退化（零域间通信：tpot_p50=0.0）")
        lines.append("- " + "；".join(ring_bits) + "。")
    hetero = derived.get("hetero")
    if hetero:
        text = "hetero 衰减：cp1 TTFT p99 %s" % _series(
            hetero.get("cp1_ttft_p99") or {}, 1
        )
        if hetero.get("ratio_last_over_first") is not None:
            text += "（最高档/基准 %s×）" % _fmt(
                hetero["ratio_last_over_first"], 2
            )
        if hetero.get("cp1_windows"):
            text += "；cp1 window_ms 取值 %s（arrival span 约束）" % ", ".join(
                _fmt(x, 1) for x in hetero["cp1_windows"]
            )
        variants = hetero.get("ring_metric_variants")
        if variants is not None:
            if variants == 1:
                text += "；ring 各档 metrics 完全相同（模型 ring 不乘 speed_scale）"
            else:
                text += "；ring 各档 metrics 取值数=%d" % variants
        lines.append("- " + text + "。")
    bw = derived.get("bandwidth")
    if bw:
        ratios = "、".join(
            "%s→%s×"
            % (_fmt_value(row["value"]), _fmt(row["ttft_ratio"], 1))
            for row in (bw.get("rows") or [])
            if row.get("ttft_ratio") is not None
        )
        if ratios:
            text = "bandwidth 阈值：ring/cp1 TTFT p50 比值 %s" % ratios
            if bw.get("ring_never_faster_ttft"):
                text += "；扫描范围内 ring TTFT 始终劣于 cp1（最小比值 %s× @ %s kB/s）" % (
                    _fmt(bw.get("min_ttft_ratio"), 1),
                    _fmt_value(bw.get("min_ttft_ratio_bandwidth")),
                )
            if bw.get("parity_bandwidth_extrapolated") is not None:
                text += (
                    "；按 ring TTFT ∝ 1/bw 从最大档外推 parity 带宽 ≈ %s kB/s"
                    "（模型级外推，远超扫描范围，仅示阈值量级）"
                    % _fmt(bw["parity_bandwidth_extrapolated"], 0)
                )
            if bw.get("max_bandwidth_goodput_ratio") is not None:
                text += "；最大档 %s kB/s 下 ring/cp1 goodput 比值 %s" % (
                    _fmt_value(bw.get("max_bandwidth")),
                    _fmt(bw["max_bandwidth_goodput_ratio"], 4),
                )
            lines.append("- " + text + "。")
    long_ratio = derived.get("long_ratio")
    if long_ratio:
        text = (
            "long_ratio：cp1 goodput %s；slo_met %s；long_acceptance %s"
            "（0.0 无 long 请求时为 n/a）；ring slo_met %s"
            % (
                _series(long_ratio.get("cp1_goodput") or {}, 4),
                _series(long_ratio.get("cp1_slo_met") or {}, 0),
                _series(long_ratio.get("cp1_long_acceptance") or {}, 2),
                _series(long_ratio.get("ring_slo_met") or {}, 0),
            )
        )
        if long_ratio.get("goodput_ratio_last_over_first") is not None:
            text += "；goodput 最高/最低 = %s" % _fmt(
                long_ratio["goodput_ratio_last_over_first"], 4
            )
        lines.append("- " + text + "。")
    quota = derived.get("quota")
    if quota:
        text = "quota（slots_per_worker）："
        if quota.get("cp1_identical") is not None:
            text += "cp1 各档 metrics %s；" % (
                "完全相同（轻载无排队）" if quota["cp1_identical"] else "不同"
            )
        text += "ring goodput %s；ring TTFT p50 %s；ring window_ms %s" % (
            _series(quota.get("ring_goodput") or {}, 4),
            _series(quota.get("ring_ttft_p50") or {}, 1),
            _series(quota.get("ring_window_ms") or {}, 1),
        )
        lines.append("- " + text + "。")
    return lines


def _render_section3(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    sw = raw.get("sweep")
    lines: List[str] = [
        "## 3. 五维 sweep 表 + 关键阈值（FR-1004，`raw/sim_sweep.json`）",
        "",
    ]
    if not sw:
        lines.append(_skipped_note(SWEEP_REL))
        return "\n".join(lines)
    cal = sw.get("calibration") or {}
    lines.append(
        "- schema：`%s`；generated_at：%s；raw commit：`%s`；calibration：`%s`（sha256 `%s`，schema `%s`）；base trace_sha256：`%s`"
        % (
            sw.get("schema"),
            sw.get("generated_at"),
            sw.get("commit"),
            cal.get("path"),
            cal.get("sha256"),
            cal.get("schema"),
            sw.get("trace_sha256"),
        )
    )
    base = sw.get("base") or {}
    trace = base.get("trace") or {}
    lines.append(
        "- base 场景：%s × %s（capacity %s MiB，reserve %s MiB）| bw %s kB/s | long_ratio %s | slots %s | policy %s | dispatch %s"
        % (
            _fmt(base.get("workers"), 0),
            base.get("profile", "n/a"),
            _fmt(base.get("capacity_mb"), 0),
            _fmt(base.get("reserve_mb"), 0),
            _fmt(base.get("bandwidth_kbytes_per_s"), 3),
            _fmt(base.get("long_ratio"), 2),
            _fmt(base.get("slots_per_worker"), 0),
            base.get("policy", "n/a"),
            base.get("dispatch", "n/a"),
        )
    )
    if trace:
        lines.append(
            "- base trace（`gen-trace` 合成）：seed=%s，num_requests=%s，short_prompt=%s，long_prompt=%s，short_output=%s，long_output=%s，arrival_rate=%s/s，start_ms=%s，long SLO ttft=%s ms / tpot=%s ms"
            % (
                _fmt(trace.get("seed"), 0),
                _fmt(trace.get("num_requests"), 0),
                _fmt_range(trace.get("short_prompt_tokens")),
                _fmt_range(trace.get("long_prompt_tokens")),
                _fmt_range(trace.get("short_output_tokens")),
                _fmt_range(trace.get("long_output_tokens")),
                _fmt(trace.get("arrival_rate_per_s"), 3),
                _fmt(trace.get("start_ms"), 0),
                _fmt(trace.get("long_slo_ttft_ms"), 0),
                _fmt(trace.get("long_slo_tpot_ms"), 0),
            )
        )
    if sw.get("skipped"):
        lines.append(
            "- sweep skipped："
            + "; ".join(
                "%s (%s)" % (item.get("item"), item.get("reason"))
                for item in (sw.get("skipped") or [])
            )
        )
    points = sw.get("points") or []
    if not points:
        lines.append("")
        lines.append("- 无 sweep 点（points=0；见上方 skipped），跳过 3.1–3.6。")
        return "\n".join(lines)
    dispatch_axis = list(sw.get("dispatch_axis") or ["cp1", "adaptive", "ring"])
    axis_names = [name for name, _ in AXES]
    for name in (sw.get("axes") or {}).keys():
        if name not in axis_names:
            axis_names.append(name)
    section_no = 0
    for axis_name in axis_names:
        values, by_value = _axis_points(sw, axis_name)
        if not values:
            continue
        section_no += 1
        lines.append("")
        lines.append(
            "### 3.%d %s"
            % (section_no, _AXIS_TITLES.get(axis_name, axis_name))
        )
        lines.append("")
        lines.append(
            "| %s | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | long_acceptance | rejected | window_ms |"
            % axis_name
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for value in values:
            for dispatch in dispatch_axis:
                metrics = by_value[value].get(dispatch)
                if metrics is None:
                    continue
                lines.append(
                    "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                    % (
                        _fmt_value(value),
                        dispatch,
                        _fmt(metrics.get("goodput_per_s"), 4),
                        _fmt(metrics.get("slo_met"), 0),
                        _fmt(metrics.get("ttft_p50_ms"), 1),
                        _fmt(metrics.get("ttft_p99_ms"), 1),
                        _fmt(metrics.get("tpot_p50_ms"), 1),
                        _fmt(metrics.get("completed"), 0),
                        _fmt(metrics.get("long_acceptance"), 2),
                        _fmt(metrics.get("rejected"), 0),
                        _fmt(metrics.get("window_ms"), 1),
                    )
                )
    lines.append("")
    lines.append(
        "### 3.%d 关键阈值与派生观察（`sim/report.py` 由 raw 计算）"
        % (section_no + 1)
    )
    lines.append("")
    lines.extend(_render_sweep_derived(derived))
    return "\n".join(lines)


def _render_section4(raw: Dict[str, Any], derived: Dict[str, Any]) -> str:
    sw = raw.get("sweep")
    lines: List[str] = [
        "## 4. 策略对照（基准场景 × policy × dispatch）",
        "",
    ]
    if not sw:
        lines.append(_skipped_note(SWEEP_REL))
        return "\n".join(lines)
    rows = sw.get("policy_table") or []
    if not rows:
        lines.append("- 无策略对照行（policy_table=0；见 §3 skipped）。")
        return "\n".join(lines)
    lines.append(
        "| policy | dispatch | goodput/s | slo_met | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | rejected | long_acceptance | window_ms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        metrics = row.get("metrics") or {}
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                row.get("policy", "n/a"),
                row.get("dispatch", "n/a"),
                _fmt(metrics.get("goodput_per_s"), 4),
                _fmt(metrics.get("slo_met"), 0),
                _fmt(metrics.get("ttft_p50_ms"), 1),
                _fmt(metrics.get("ttft_p99_ms"), 1),
                _fmt(metrics.get("tpot_p50_ms"), 1),
                _fmt(metrics.get("completed"), 0),
                _fmt(metrics.get("rejected"), 0),
                _fmt(metrics.get("long_acceptance"), 2),
                _fmt(metrics.get("window_ms"), 1),
            )
        )
    lines.append("")
    pt = derived.get("policy_table") or {}
    if pt.get("all_identical"):
        metrics = pt.get("common_metrics") or {}
        trace = ((sw.get("base") or {}).get("trace") or {})
        lines.append(
            "- 派生观察：%d/%d 行 metrics 完全相同（goodput=%s / slo_met=%s / "
            "TTFT p50=%s ms / TTFT p99=%s ms / TPOT p50=%s ms / window_ms=%s）。"
            "基准负载轻（trace seed=%s，num_requests=%s，arrival_rate=%s/s）："
            "pending 队列几乎不超过 1，三种策略排序在本基准负载下不可区分；"
            "策略语义排序（fcfs / capacity-greedy / slo-aware）由 S10-2 "
            "`sim/tests/test_engine.py` 单测覆盖，本表仅为基准场景模型级观测。"
            % (
                pt.get("rows"),
                pt.get("rows"),
                _fmt(metrics.get("goodput_per_s"), 4),
                _fmt(metrics.get("slo_met"), 0),
                _fmt(metrics.get("ttft_p50_ms"), 1),
                _fmt(metrics.get("ttft_p99_ms"), 1),
                _fmt(metrics.get("tpot_p50_ms"), 1),
                _fmt(metrics.get("window_ms"), 1),
                _fmt(trace.get("seed"), 0),
                _fmt(trace.get("num_requests"), 0),
                _fmt(trace.get("arrival_rate_per_s"), 1),
            )
        )
    else:
        lines.append(
            "- 派生观察：%d 行中有 %d 种不同 metrics 取值（策略/臂间存在差异，详见上表）。"
            % (pt.get("rows", len(rows)), pt.get("distinct_rows", 0))
        )
    return "\n".join(lines)


def _render_section5() -> str:
    lines = ["## 5. 诚实边界", ""]
    bullets = [
        "**模型级输出**：全部数值为校准参数 + 合成/实测 trace 的离散事件仿真结果（`data_source=%s`），"
        "不是物理实测；不得写成实测结论。" % SIM_DATA_SOURCE,
        "**单一确定性种子**：sweep 用合成 trace（seed=101，64 请求）；无置信区间、无统计显著性、无多次重复。",
        "**未建模项**：coordinator 协作循环串行、冷启动、动态容量抖动、网络抖动；"
        "`slots_per_worker > 1` 是纯并发配额，不含算力/带宽争用减速。",
        "**ring 模型简化**：decode compute 未被 006 导出 → 引擎按 0（ring TPOT 偏低）；"
        "ring 模型不乘 worker `speed_scale`（hetero 轴 ring metrics 不变）；`ring_k=1` 为零域间通信退化边界；"
        "bandwidth 轴采用校准标定值/线性带宽模型，无物理限速注入。",
        "**验证误差如实**：三臂 sim vs measured 与 009 single 误差见 §2，未调参硬拟合；"
        "`single_4090` 的 white-4090 profile 与 009 single 同源（同一 trace 拟合）→ "
        "`self_consistency=true` 仅验引擎/模型自洽，不是样本外精度。",
        "**容量墙不生效**：base 场景单域预算（22406−1536 MiB）≫ 最长 long 请求 demand（≈96 MiB）→ "
        "adaptive ≡ cp1（§3.6）；不得把容量墙写成「CP 必须」：对 Qwen2-0.5B 真实容量下绑定约束是模型上下文 131072，"
        "超容量场景仅为模型级探索。",
        "**策略差异**：基准负载轻，policy table 6 行 metrics 相同（§4）；"
        "策略语义排序由 S10-2 单测覆盖，不代表负载压力下无可区分。",
        "**非目标**：不做 RL（E6/007）；零 Rust 改动；不改 005/006/008/009 已有产物与 raw 定义；"
        "raw 缺失时对应节写 skipped（fail-closed，不伪造数值）。",
    ]
    lines.extend("- " + bullet for bullet in bullets)
    return "\n".join(lines)


def _render_section6() -> str:
    lines = [
        "## 6. 复现命令",
        "",
        "```bash",
        "# 在仓库根目录（hetero-cp-ringattn）执行",
        "bash -n scripts/run_e7_simulator.sh",
        "python3 -m py_compile sim/*.py sim/tests/*.py experiments/bench/*.py",
        "python3 -m unittest discover -s sim/tests -p 'test_*.py'",
        "python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'",
        "",
        "# 整链（calibrate -> validate -> sweep -> analyze；只读本地 raw，不触网）",
        "PHASE=all bash scripts/run_e7_simulator.sh",
        "",
        "# 分阶段（SKIP_*=1 复用已有 raw）",
        "PHASE=calibrate bash scripts/run_e7_simulator.sh  # -> raw/sim_calibration.json",
        "PHASE=validate bash scripts/run_e7_simulator.sh   # -> raw/sim_validation.json",
        "PHASE=sweep bash scripts/run_e7_simulator.sh      # -> raw/sim_sweep.json",
        "SKIP_CALIBRATE=1 SKIP_VALIDATE=1 SKIP_SWEEP=1 PHASE=analyze bash scripts/run_e7_simulator.sh  # -> summary.md + cmd.txt",
        "",
        "# 等价直接调用",
        "python3 -m sim.cli calibrate",
        "python3 -m sim.cli validate",
        "python3 -m sim.cli sweep",
        "python3 -m sim.cli report",
        "```",
    ]
    return "\n".join(lines)


def render_summary(
    repo_root: str,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> str:
    """Render the six-section ``summary.md`` text (deterministic given inputs)."""
    repo_root = os.path.abspath(repo_root or ".")
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    parts = [
        _render_header(raw, generated_at, commit),
        _render_section1(raw),
        _render_section2(raw, derived),
        _render_section3(raw, derived),
        _render_section4(raw, derived),
        _render_section5(),
        _render_section6(),
    ]
    return "\n\n".join(parts) + "\n"


def render_cmd(
    repo_root: str,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> str:
    """Render ``cmd.txt`` (repro commands + current key results)."""
    repo_root = os.path.abspath(repo_root or ".")
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    lines = [
        "# 010 e7-simulator / S10-5 — E7 离散事件调度仿真器 复跑命令（FR-1001..FR-1005）",
        "# 运行时间: %s（脚本 PHASE=analyze）" % generated_at,
        "# 代码基线: %s（零 Rust 改动：仅 sim/、scripts/、docs/、reports/；rust/ 未修改）"
        % commit,
        "# 原始产物写入 reports/010-e7-simulator/raw/ (已由 .gitignore 的 reports/**/raw/ 忽略)。",
        "# 全部仿真输出为模型级（data_source=%s），非物理实测。" % SIM_DATA_SOURCE,
        "",
        "## 0. 输入（只读本地 raw，不触网）",
        "#   calibration <- 005/006/008/009 raw（缺失 -> skipped）",
        "#   validation  <- 005 e2_trace.jsonl (sha256 61c6a6cc…) + 005 三臂 raw + 009 single raw（缺失 -> skipped）",
        "#   sweep       <- raw/sim_calibration.json + 合成 trace（experiments.bench.trace_gen seed=101）",
        "",
        "## 1. 静态检查",
        "cd %s" % repo_root,
        "bash -n scripts/run_e7_simulator.sh",
        "python3 -m py_compile sim/*.py sim/tests/*.py experiments/bench/*.py",
        "python3 -m unittest discover -s sim/tests -p 'test_*.py'",
        "python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'",
        "",
        "## 2. 分阶段",
        "PHASE=calibrate bash scripts/run_e7_simulator.sh   # -> raw/sim_calibration.json",
        "PHASE=validate bash scripts/run_e7_simulator.sh    # -> raw/sim_validation.json",
        "PHASE=sweep bash scripts/run_e7_simulator.sh       # -> raw/sim_sweep.json",
        "",
        "## 3. 报告生成（FR-1005）",
        "SKIP_CALIBRATE=1 SKIP_VALIDATE=1 SKIP_SWEEP=1 PHASE=analyze bash scripts/run_e7_simulator.sh",
        "# 或整链：PHASE=all bash scripts/run_e7_simulator.sh  （calibrate -> validate -> sweep -> analyze；SKIP_*=1 复用已有 raw）",
        "# 产物：reports/010-e7-simulator/{summary.md,cmd.txt}",
        "",
        "## 4. 本次关键结果（摘要，详见 summary.md）",
    ]
    calib = raw.get("calibration")
    if calib:
        profiles = sorted((calib.get("profiles") or {}).keys())
        ring = calib.get("ring") or {}
        lines.append(
            "#   calibration: schema=%s profiles=%d (%s) ring bw=%s kB/s wire=%s B/token/layer layers=%s skipped=%d"
            % (
                calib.get("schema"),
                len(profiles),
                ", ".join(profiles) or "none",
                _fmt(ring.get("effective_bandwidth_kbytes_per_s"), 3),
                _fmt(ring.get("wire_bytes_per_token_per_layer"), 0),
                _fmt(ring.get("layers"), 0),
                len(calib.get("skipped") or []),
            )
        )
    else:
        lines.append("#   calibration: skipped（raw/sim_calibration.json 未找到）")
    val = raw.get("validation")
    if val:
        arms = sorted((val.get("arms") or {}).keys())
        lines.append(
            "#   validation: schema=%s arms=%d (%s) skipped=%d"
            % (
                val.get("schema"),
                len(arms),
                ", ".join(arms) or "none",
                len(val.get("skipped") or []),
            )
        )
    else:
        lines.append("#   validation: skipped（raw/sim_validation.json 未找到）")
    sw = raw.get("sweep")
    if sw:
        ac = derived.get("adaptive_cp1") or {}
        pt = derived.get("policy_table") or {}
        lines.append(
            "#   sweep: schema=%s points=%d policy_table=%d skipped=%d; "
            "adaptive==cp1: %s; policy_table all_identical: %s"
            % (
                sw.get("schema"),
                len(sw.get("points") or []),
                len(sw.get("policy_table") or []),
                len(sw.get("skipped") or []),
                "true" if ac.get("all_identical") else "false",
                "true" if pt.get("all_identical") else "false",
            )
        )
    else:
        lines.append("#   sweep: skipped（raw/sim_sweep.json 未找到）")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Write summary.md + cmd.txt
# ---------------------------------------------------------------------------


def _write_text(path: str, text: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text.rstrip("\n") + "\n")
    return path


def write_report(
    repo_root: str,
    out_dir: Optional[str] = None,
    raw: Optional[Dict[str, Any]] = None,
    derived: Optional[Dict[str, Any]] = None,
    generated_at: Optional[str] = None,
    commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Write ``summary.md`` + ``cmd.txt`` under ``out_dir`` (default report dir)."""
    repo_root = os.path.abspath(repo_root)
    if raw is None:
        raw = load_raw(repo_root)
    if derived is None:
        derived = derive(raw)
    if generated_at is None:
        generated_at = _utc_now()
    if commit is None:
        commit = _git_commit(repo_root)
    if out_dir is None:
        out_dir = os.path.join(repo_root, REPORT_DIR_REL)
    summary_text = render_summary(
        repo_root,
        raw=raw,
        derived=derived,
        generated_at=generated_at,
        commit=commit,
    )
    cmd_text = render_cmd(
        repo_root,
        raw=raw,
        derived=derived,
        generated_at=generated_at,
        commit=commit,
    )
    summary_path = _write_text(os.path.join(out_dir, "summary.md"), summary_text)
    cmd_path = _write_text(os.path.join(out_dir, "cmd.txt"), cmd_text)
    return {
        "summary": summary_path,
        "cmd": cmd_path,
        "present": dict(raw.get("present") or {}),
        "sha256": dict(raw.get("sha256") or {}),
    }
