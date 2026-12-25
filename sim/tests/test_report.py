"""Unit tests for E7 report generator (010, FR-1005)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim import (
    CALIBRATION_SCHEMA_VERSION,
    SIM_DATA_SOURCE,
    SWEEP_SCHEMA_VERSION,
    VALIDATION_SCHEMA_VERSION,
)
from sim.cli import main as cli_main
from sim.report import (
    CALIBRATION_REL,
    RAW_FILES,
    REPORT_DIR_REL,
    SWEEP_REL,
    VALIDATION_REL,
    adaptive_cp1,
    bandwidth_derived,
    capacity_derived,
    derive,
    hetero_derived,
    load_raw,
    long_ratio_derived,
    policy_table_derived,
    quota_derived,
    render_cmd,
    render_summary,
    validation_derived,
    workers_derived,
    write_report,
)

FIXED_AT = "2026-12-25T12:00:00Z"
FIXED_COMMIT = "abc1234deadbeef"

CALIBRATION = {
    "schema": CALIBRATION_SCHEMA_VERSION,
    "commit": FIXED_COMMIT,
    "generated_at": FIXED_AT,
    "notes": "synthetic calibration fixture",
    "profiles": {
        "white-4090": {
            "backend": "cuda",
            "capacity_mb": 22406,
            "decode_ms_per_step": 13.0,
            "effective_capacity_mb": 20870,
            "fit": "least_squares",
            "intercept_ms": -38.0,
            "max_abs_err_ms": 80.0,
            "mean_abs_err_ms": 40.0,
            "ms_per_token": 1.5,
            "n": 2,
            "name": "white-4090",
            "residuals": [
                {
                    "abs_err_ms": 1.0,
                    "observed_ms": 19.0,
                    "predicted_ms": 18.0,
                    "prompt_tokens": 38,
                    "request_id": "r00000",
                }
            ],
        }
    },
    "ring": {
        "layers": 24,
        "wire_bytes_per_token_per_layer": 3584,
        "effective_bandwidth_kbytes_per_s": 145.438,
        "prefill_compute_ms": 57.5,
        "decode_compute_ms": None,
        "bandwidth_sample_n": 10,
        "compute_samples": 8,
        "source": "reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json",
    },
    "capacity": {
        "bytes_per_token": 12288,
        "bytes_per_token_per_layer": 512,
        "reserve_mb": 1536,
        "layers": 24,
        "demand_formula": "(prompt_tokens + max_output_tokens) * bytes_per_token",
    },
    "sources": [
        {
            "path": "reports/005-e2-dispatch-comparison/raw/cp1_events.jsonl",
            "sha256": "aa11",
        }
    ],
    "skipped": [],
    "warnings": [],
}


def _error(sim, measured, rel):
    signed = None if sim is None or measured is None else sim - measured
    abs_err = None if signed is None else abs(signed)
    return {
        "sim": sim,
        "measured": measured,
        "signed_err": signed,
        "abs_err": abs_err,
        "rel_err_pct": rel,
    }


VALIDATION = {
    "schema": VALIDATION_SCHEMA_VERSION,
    "commit": FIXED_COMMIT,
    "generated_at": FIXED_AT,
    "trace_sha256_expected": "tracehash",
    "calibration": {
        "path": CALIBRATION_REL,
        "sha256": "calibsha",
        "schema": CALIBRATION_SCHEMA_VERSION,
    },
    "notes": ["synthetic validation fixture"],
    "skipped": [],
    "arms": {
        "cp1": {
            "config": {
                "bandwidth_kbytes_per_s": 145.438,
                "dispatch_mode": "cp1",
                "policy": "fcfs",
                "slots_per_worker": 1,
                "workers": [
                    {"capacity_mb": 8192, "profile": "mac-mps", "speed_scale": 1.0},
                    {"capacity_mb": 6485, "profile": "laptop-4060", "speed_scale": 1.0},
                ],
            },
            "self_consistency": False,
            "errors": {
                "counts.finished": _error(4, 4, 0.0),
                "counts.rejected": _error(0, 0, None),
                "latency.ttft_ms.p50": _error(102.0, 100.0, 2.0),
                "latency.ttft_ms.p99": _error(250.0, 100.0, 150.0),
                "latency.tpot_ms.p50": _error(50.0, 40.0, 25.0),
                "throughput.goodput_per_s": _error(0.5, 0.4, 25.0),
            },
            "per_request": [
                {
                    "request_id": "r00000",
                    "kind": "short",
                    "prompt_tokens": 38,
                    "max_output_tokens": 2,
                    "sim": {"ttft_ms": 112.0, "tpot_ms": 51.0},
                    "measured": {"ttft_ms": 105.0, "tpot_ms": 50.0},
                    "ttft_err": {"signed_err": 7.0},
                    "tpot_err": {"signed_err": 1.0},
                },
                {
                    "request_id": "r00001",
                    "kind": "long",
                    "prompt_tokens": 2048,
                    "max_output_tokens": 4,
                    "sim": {"ttft_ms": 300.0, "tpot_ms": None},
                    "measured": {"ttft_ms": 280.0, "tpot_ms": None},
                    "ttft_err": {"signed_err": 20.0},
                    "tpot_err": {"signed_err": None},
                },
            ],
        },
        "single_4090": {
            "config": {
                "bandwidth_kbytes_per_s": 1500.0,
                "dispatch_mode": "cp1",
                "policy": "fcfs",
                "slots_per_worker": 1,
                "workers": [
                    {"capacity_mb": 22406, "profile": "white-4090", "speed_scale": 1.0}
                ],
            },
            "self_consistency": True,
            "errors": {
                "counts.finished": _error(4, 4, 0.0),
                "window_ms": _error(101.0, 100.0, 1.0),
            },
            "per_request": [
                {
                    "request_id": "r00000",
                    "kind": "short",
                    "prompt_tokens": 38,
                    "max_output_tokens": 2,
                    "sim": {"ttft_ms": 20.0, "tpot_ms": 13.0},
                    "measured": {"ttft_ms": 24.5, "tpot_ms": 13.0},
                    "ttft_err": {"signed_err": -4.5},
                    "tpot_err": {"signed_err": 0.0},
                }
            ],
        },
    },
}


def _metrics(**overrides):
    base = {
        "goodput_per_s": 0.5,
        "slo_met": 4,
        "ttft_p50_ms": 100.0,
        "ttft_p99_ms": 200.0,
        "tpot_p50_ms": 10.0,
        "completed": 4,
        "long_acceptance": 1.0,
        "rejected": 0,
        "window_ms": 1000.0,
    }
    base.update(overrides)
    return base


def _sweep_doc(policy_identical=True, ring_faster=False):
    points = []

    def add(axis_name, value, cp1=None, ring=None):
        cp1_metrics = _metrics(**(cp1 or {}))
        points.append(
            {
                "axis": axis_name,
                "value": value,
                "dispatch": "cp1",
                "params": {},
                "metrics": cp1_metrics,
            }
        )
        # adaptive duplicates cp1 (capacity wall inactive in the model)
        points.append(
            {
                "axis": axis_name,
                "value": value,
                "dispatch": "adaptive",
                "params": {},
                "metrics": dict(cp1_metrics),
            }
        )
        points.append(
            {
                "axis": axis_name,
                "value": value,
                "dispatch": "ring",
                "params": {},
                "metrics": _metrics(**(ring or {})),
            }
        )

    # workers [1, 2, 4]: 2 and 4 identical -> saturated; base workers = 4
    add(
        "workers",
        1,
        cp1={"ttft_p50_ms": 1000.0, "goodput_per_s": 0.25},
        ring={"ttft_p50_ms": 50.0, "tpot_p50_ms": 0.0, "goodput_per_s": 0.4},
    )
    add(
        "workers",
        2,
        cp1={"ttft_p50_ms": 40.0, "goodput_per_s": 0.45},
        ring={"ttft_p50_ms": 200.0, "tpot_p50_ms": 5.0, "goodput_per_s": 0.1},
    )
    add(
        "workers",
        4,
        cp1={"ttft_p50_ms": 40.0, "goodput_per_s": 0.45},
        ring={"ttft_p50_ms": 200.0, "tpot_p50_ms": 5.0, "goodput_per_s": 0.1},
    )
    # hetero [1.0, 4.0]: cp1 degrades, ring ignores speed_scale
    add("hetero", 1.0, cp1={"ttft_p99_ms": 100.0}, ring={"ttft_p99_ms": 500.0})
    add("hetero", 4.0, cp1={"ttft_p99_ms": 250.0}, ring={"ttft_p99_ms": 500.0})
    # bandwidth [100.0, 1000.0]: ring TTFT scales ~1/bw
    ring_100 = 50.0 if ring_faster else 1000.0
    add(
        "bandwidth",
        100.0,
        cp1={"ttft_p50_ms": 100.0, "goodput_per_s": 0.5},
        ring={"ttft_p50_ms": ring_100, "goodput_per_s": 0.05},
    )
    add(
        "bandwidth",
        1000.0,
        cp1={"ttft_p50_ms": 100.0, "goodput_per_s": 0.5},
        ring={"ttft_p50_ms": 200.0, "goodput_per_s": 0.25},
    )
    # long_ratio [0.0, 1.0]
    add(
        "long_ratio",
        0.0,
        cp1={"goodput_per_s": 0.8, "slo_met": 4, "long_acceptance": None},
        ring={"slo_met": 4},
    )
    add(
        "long_ratio",
        1.0,
        cp1={"goodput_per_s": 0.2, "slo_met": 1, "long_acceptance": 1.0},
        ring={"slo_met": 1},
    )
    # quota [1, 2]: cp1 identical, ring speeds up with slots
    add(
        "quota",
        1,
        cp1={},
        ring={"goodput_per_s": 0.1, "ttft_p50_ms": 200.0, "window_ms": 2000.0},
    )
    add(
        "quota",
        2,
        cp1={},
        ring={"goodput_per_s": 0.2, "ttft_p50_ms": 150.0, "window_ms": 1800.0},
    )

    policy_table = []
    for policy in ("fcfs", "capacity-greedy", "slo-aware"):
        for dispatch in ("cp1", "adaptive"):
            metrics = _metrics(goodput_per_s=0.5)
            if not policy_identical and policy == "slo-aware":
                metrics["goodput_per_s"] = 0.6
            policy_table.append(
                {
                    "dispatch": dispatch,
                    "policy": policy,
                    "params": {"dispatch": dispatch, "policy": policy},
                    "metrics": metrics,
                }
            )

    return {
        "schema": SWEEP_SCHEMA_VERSION,
        "commit": FIXED_COMMIT,
        "generated_at": FIXED_AT,
        "calibration": {
            "path": CALIBRATION_REL,
            "sha256": "calibsha",
            "schema": CALIBRATION_SCHEMA_VERSION,
        },
        "base": {
            "bandwidth_kbytes_per_s": 1500.0,
            "capacity_mb": 22406,
            "dispatch": "adaptive",
            "hetero_ratio": 1.0,
            "long_ratio": 0.25,
            "policy": "fcfs",
            "profile": "white-4090",
            "reserve_mb": 1536,
            "slots_per_worker": 1,
            "workers": 4,
            "trace": {
                "seed": 101,
                "num_requests": 64,
                "short_prompt_tokens": [32, 64],
                "long_prompt_tokens": [2048, 8192],
                "short_output_tokens": [2, 4],
                "long_output_tokens": [4, 8],
                "arrival_rate_per_s": 0.5,
                "start_ms": 0,
                "long_slo_ttft_ms": 5000,
                "long_slo_tpot_ms": 200,
                "long_ratio": 0.25,
            },
            "trace_sha256": "deadbeef",
        },
        "axes": {
            "workers": [1, 2, 4],
            "hetero": [1.0, 4.0],
            "bandwidth": [100.0, 1000.0],
            "long_ratio": [0.0, 1.0],
            "quota": [1, 2],
        },
        "dispatch_axis": ["cp1", "adaptive", "ring"],
        "points": points,
        "policy_table": policy_table,
        "trace_sha256": "deadbeef",
        "skipped": [],
        "notes": ["synthetic sweep fixture"],
    }


def _write_json(root, rel, doc):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, sort_keys=True)
        fh.write("\n")
    return path


def _write_raw(root, include=("calibration", "validation", "sweep"), sweep_doc=None):
    if "calibration" in include:
        _write_json(root, CALIBRATION_REL, CALIBRATION)
    if "validation" in include:
        _write_json(root, VALIDATION_REL, VALIDATION)
    if "sweep" in include:
        _write_json(root, SWEEP_REL, sweep_doc if sweep_doc is not None else _sweep_doc())


def _h2(text):
    return [line for line in text.splitlines() if line.startswith("## ")]


H2_PREFIXES = (
    "## 1. 输入与校准",
    "## 2. 2 节点验证误差",
    "## 3. 五维 sweep 表 + 关键阈值",
    "## 4. 策略对照",
    "## 5. 诚实边界",
    "## 6. 复现命令",
)


def _find_point(doc, axis, value, dispatch):
    for point in doc["points"]:
        if (
            point["axis"] == axis
            and point["value"] == value
            and point["dispatch"] == dispatch
        ):
            return point
    raise AssertionError("point not found: %s %s %s" % (axis, value, dispatch))


# ---------------------------------------------------------------------------
# load_raw
# ---------------------------------------------------------------------------


class TestLoadRaw(unittest.TestCase):
    def test_empty_root_all_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = load_raw(tmp)
        self.assertEqual(
            raw["present"],
            {"calibration": False, "validation": False, "sweep": False},
        )
        self.assertEqual(
            raw["sha256"],
            {"calibration": None, "validation": None, "sweep": None},
        )
        self.assertIsNone(raw["calibration"])
        self.assertIsNone(raw["validation"])
        self.assertIsNone(raw["sweep"])
        self.assertEqual(
            raw["paths"],
            {
                "calibration": CALIBRATION_REL,
                "validation": VALIDATION_REL,
                "sweep": SWEEP_REL,
            },
        )
        self.assertEqual(
            [rel for _, rel in RAW_FILES],
            [CALIBRATION_REL, VALIDATION_REL, SWEEP_REL],
        )

    def test_partial_raw_and_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(tmp, CALIBRATION_REL, CALIBRATION)
            with open(path, "rb") as fh:
                expected = hashlib.sha256(fh.read()).hexdigest()
            raw = load_raw(tmp)
        self.assertEqual(
            raw["present"],
            {"calibration": True, "validation": False, "sweep": False},
        )
        self.assertEqual(raw["sha256"]["calibration"], expected)
        self.assertIsNone(raw["sha256"]["validation"])
        self.assertEqual(raw["calibration"], CALIBRATION)
        self.assertIsNone(raw["sweep"])


# ---------------------------------------------------------------------------
# Derived pure functions
# ---------------------------------------------------------------------------


class TestDerived(unittest.TestCase):
    def test_adaptive_equals_cp1_all_pairs(self):
        doc = _sweep_doc()
        result = adaptive_cp1(doc)
        self.assertEqual(result["pairs"], 11)
        self.assertEqual(result["identical"], 11)
        self.assertTrue(result["all_identical"])
        self.assertEqual(result["differing"], [])

    def test_adaptive_differs_single_point(self):
        doc = _sweep_doc()
        point = _find_point(doc, "quota", 2, "adaptive")
        point["metrics"]["goodput_per_s"] = 0.99
        result = adaptive_cp1(doc)
        self.assertEqual(result["pairs"], 11)
        self.assertEqual(result["identical"], 10)
        self.assertFalse(result["all_identical"])
        self.assertEqual(result["differing"], [{"axis": "quota", "value": 2}])

    def test_capacity_derived_fits(self):
        doc = _sweep_doc()
        result = capacity_derived(doc, CALIBRATION)
        self.assertEqual(result["bytes_per_token"], 12288)
        self.assertEqual(result["capacity_mb"], 22406)
        self.assertEqual(result["reserve_mb"], 1536)
        self.assertEqual(result["budget_mb"], 20870)
        self.assertEqual(result["max_prompt_tokens"], 8192)
        self.assertEqual(result["max_output_tokens"], 8)
        self.assertEqual(result["max_request_tokens"], 8200)
        self.assertEqual(result["max_request_bytes"], 8200 * 12288)
        self.assertAlmostEqual(result["max_request_mib"], 100761600 / 1048576.0)
        self.assertTrue(result["fits"])
        self.assertEqual(result["budget_tokens"], 20870 * 1048576 // 12288)
        self.assertGreater(result["ratio"], 200.0)

    def test_capacity_derived_not_fits(self):
        doc = _sweep_doc()
        doc["base"]["capacity_mb"] = 1600  # budget 64 MiB < 96.09 MiB demand
        result = capacity_derived(doc, CALIBRATION)
        self.assertEqual(result["budget_mb"], 64)
        self.assertFalse(result["fits"])

    def test_capacity_derived_none_without_inputs(self):
        doc = _sweep_doc()
        self.assertIsNone(capacity_derived(doc, None))
        self.assertIsNone(capacity_derived(doc, {"capacity": {}}))

    def test_workers_derived(self):
        result = workers_derived(_sweep_doc())
        self.assertEqual(result["values"], [1, 2, 4])
        self.assertEqual(result["base_workers"], 4)
        self.assertEqual(result["first_workers"], 1)
        self.assertAlmostEqual(result["ttft_p50_ratio_first_over_base"], 25.0)
        self.assertAlmostEqual(result["goodput_ratio_base_over_first"], 1.8)
        self.assertTrue(result["saturated_last_two"])
        self.assertEqual(result["ring_tpot_p50"][1], 0.0)
        self.assertTrue(result["ring_k1_degenerate"])
        self.assertEqual(result["cp1_ttft_p50"], {1: 1000.0, 2: 40.0, 4: 40.0})

    def test_workers_derived_not_saturated(self):
        doc = _sweep_doc()
        _find_point(doc, "workers", 4, "cp1")["metrics"]["ttft_p50_ms"] = 30.0
        result = workers_derived(doc)
        self.assertFalse(result["saturated_last_two"])

    def test_hetero_derived(self):
        result = hetero_derived(_sweep_doc())
        self.assertEqual(result["cp1_ttft_p99"], {1.0: 100.0, 4.0: 250.0})
        self.assertAlmostEqual(result["ratio_last_over_first"], 2.5)
        self.assertEqual(result["cp1_windows"], [1000.0])
        self.assertEqual(result["ring_metric_variants"], 1)

    def test_bandwidth_derived(self):
        result = bandwidth_derived(_sweep_doc())
        self.assertEqual(len(result["rows"]), 2)
        self.assertAlmostEqual(result["rows"][0]["ttft_ratio"], 10.0)
        self.assertAlmostEqual(result["rows"][1]["ttft_ratio"], 2.0)
        self.assertAlmostEqual(result["min_ttft_ratio"], 2.0)
        self.assertEqual(result["min_ttft_ratio_bandwidth"], 1000.0)
        self.assertEqual(result["max_bandwidth"], 1000.0)
        self.assertAlmostEqual(result["max_bandwidth_goodput_ratio"], 0.5)
        self.assertTrue(result["ring_never_faster_ttft"])
        # parity extrapolated from the max bandwidth row: 1000 * 2.0
        self.assertAlmostEqual(result["parity_bandwidth_extrapolated"], 2000.0)

    def test_bandwidth_derived_ring_faster_flag(self):
        result = bandwidth_derived(_sweep_doc(ring_faster=True))
        self.assertFalse(result["ring_never_faster_ttft"])
        self.assertAlmostEqual(result["min_ttft_ratio"], 0.5)

    def test_long_ratio_derived(self):
        result = long_ratio_derived(_sweep_doc())
        self.assertEqual(result["cp1_goodput"], {0.0: 0.8, 1.0: 0.2})
        self.assertEqual(result["cp1_slo_met"], {0.0: 4, 1.0: 1})
        self.assertEqual(result["cp1_long_acceptance"], {0.0: None, 1.0: 1.0})
        self.assertEqual(result["ring_slo_met"], {0.0: 4, 1.0: 1})
        self.assertAlmostEqual(result["goodput_ratio_last_over_first"], 0.25)

    def test_quota_derived(self):
        result = quota_derived(_sweep_doc())
        self.assertTrue(result["cp1_identical"])
        self.assertEqual(result["ring_goodput"], {1: 0.1, 2: 0.2})
        self.assertEqual(result["ring_ttft_p50"], {1: 200.0, 2: 150.0})
        self.assertEqual(result["ring_window_ms"], {1: 2000.0, 2: 1800.0})

    def test_quota_derived_cp1_differs(self):
        doc = _sweep_doc()
        _find_point(doc, "quota", 2, "cp1")["metrics"]["ttft_p50_ms"] = 90.0
        result = quota_derived(doc)
        self.assertFalse(result["cp1_identical"])

    def test_policy_table_identical(self):
        result = policy_table_derived(_sweep_doc())
        self.assertEqual(result["rows"], 6)
        self.assertTrue(result["all_identical"])
        self.assertEqual(result["distinct_rows"], 1)
        self.assertEqual(result["common_metrics"]["goodput_per_s"], 0.5)

    def test_policy_table_differs(self):
        result = policy_table_derived(_sweep_doc(policy_identical=False))
        self.assertEqual(result["rows"], 6)
        self.assertFalse(result["all_identical"])
        self.assertEqual(result["distinct_rows"], 2)
        self.assertIsNone(result["common_metrics"])

    def test_policy_table_derived_none_when_empty(self):
        self.assertIsNone(policy_table_derived({"policy_table": []}))
        self.assertIsNone(policy_table_derived({}))

    def test_validation_derived(self):
        result = validation_derived(VALIDATION)
        self.assertEqual(sorted(result.keys()), ["cp1", "single_4090"])
        cp1 = result["cp1"]
        self.assertFalse(cp1["self_consistency"])
        self.assertEqual(cp1["requests"], 2)
        self.assertEqual(cp1["worst_rel_err_field"], "latency.ttft_ms.p99")
        self.assertAlmostEqual(cp1["worst_rel_err_pct"], 150.0)
        self.assertEqual(cp1["ttft_n"], 2)
        self.assertAlmostEqual(cp1["ttft_abs_max"], 20.0)
        self.assertAlmostEqual(cp1["ttft_abs_mean"], 13.5)
        self.assertEqual(cp1["tpot_n"], 1)
        self.assertAlmostEqual(cp1["tpot_abs_max"], 1.0)
        self.assertAlmostEqual(cp1["tpot_abs_mean"], 1.0)
        single = result["single_4090"]
        self.assertTrue(single["self_consistency"])
        self.assertEqual(single["worst_rel_err_field"], "window_ms")
        self.assertAlmostEqual(single["worst_rel_err_pct"], 1.0)
        self.assertEqual(single["tpot_abs_max"], 0.0)

    def test_validation_derived_none(self):
        self.assertIsNone(validation_derived(None))
        self.assertIsNone(validation_derived({}))
        self.assertIsNone(validation_derived({"arms": {}}))

    def test_derive_without_sweep(self):
        raw = {
            "present": {},
            "sha256": {},
            "paths": {},
            "calibration": None,
            "validation": VALIDATION,
            "sweep": None,
        }
        result = derive(raw)
        self.assertIsNotNone(result["validation"])
        for key in (
            "adaptive_cp1",
            "capacity",
            "workers",
            "hetero",
            "bandwidth",
            "long_ratio",
            "quota",
            "policy_table",
        ):
            self.assertIsNone(result[key])


# ---------------------------------------------------------------------------
# render_text: summary.md / cmd.txt
# ---------------------------------------------------------------------------


class TestRenderSummary(unittest.TestCase):
    def test_six_sections_and_subsections(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        h2 = _h2(text)
        self.assertEqual(len(h2), 6, h2)
        for line, prefix in zip(h2, H2_PREFIXES):
            self.assertTrue(line.startswith(prefix), line)
        for sub in (
            "### 1.1 ",
            "### 1.2 ",
            "### 1.3 ",
            "### 1.4 ",
            "### 1.5 ",
            "### 2.1 ",
            "### 2.2 ",
            "### 2.3 ",
            "### 3.1 workers",
            "### 3.2 hetero",
            "### 3.3 bandwidth",
            "### 3.4 long_ratio",
            "### 3.5 quota",
            "### 3.6 关键阈值与派生观察",
        ):
            self.assertIn(sub, text)
        self.assertNotIn("skipped：未找到 raw", text)

    def test_header_metadata_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        self.assertIn("- 生成时间（UTC）：%s" % FIXED_AT, text)
        self.assertIn(FIXED_COMMIT, text)
        self.assertIn("data_source=%s" % SIM_DATA_SOURCE, text)
        self.assertIn("`%s`" % CALIBRATION_REL, text)
        self.assertIn(raw["sha256"]["calibration"], text)
        self.assertIn(raw["sha256"]["sweep"], text)
        # null decode compute rendered explicitly, not crashed
        self.assertIn("null（006 未导出；引擎按 0）", text)
        # notes propagated
        self.assertIn("synthetic calibration fixture", text)
        self.assertIn("synthetic validation fixture", text)

    def test_deterministic_given_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            raw = load_raw(tmp)
            first = render_summary(
                tmp, raw=raw, generated_at=FIXED_AT, commit=FIXED_COMMIT
            )
            second = render_summary(
                tmp, raw=raw, generated_at=FIXED_AT, commit=FIXED_COMMIT
            )
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))

    def test_derived_observations_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        self.assertIn("- adaptive ≡ cp1：全部 11 对", text)
        self.assertIn("fits=true", text)
        self.assertIn("完全相同（饱和）", text)
        self.assertIn("k=1 退化（零域间通信：tpot_p50=0.0）", text)
        self.assertIn("ring 各档 metrics 完全相同", text)
        self.assertIn("parity 带宽 ≈ 2000 kB/s", text)
        self.assertIn("- 派生观察：6/6 行 metrics 完全相同", text)
        self.assertIn("cp1 各档 metrics 完全相同（轻载无排队）", text)

    def test_adaptive_diff_and_policy_diff_rendered(self):
        sweep_doc = _sweep_doc(policy_identical=False)
        _find_point(sweep_doc, "quota", 2, "adaptive")["metrics"][
            "goodput_per_s"
        ] = 0.99
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp, sweep_doc=sweep_doc)
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        self.assertIn("- adaptive vs cp1：10/11 对相等；不相等点：quota=2", text)
        self.assertIn("6 行中有 2 种不同 metrics 取值", text)
        self.assertNotIn("6/6 行 metrics 完全相同", text)

    def test_missing_all_raw_writes_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        for rel in (CALIBRATION_REL, VALIDATION_REL, SWEEP_REL):
            self.assertIn("skipped：未找到 raw `%s`" % rel, text)
        h2 = _h2(text)
        self.assertEqual(len(h2), 6)
        for line, prefix in zip(h2, H2_PREFIXES):
            self.assertTrue(line.startswith(prefix), line)
        # header lists raw as missing
        self.assertIn("**缺失**", text)
        self.assertNotIn("### 3.1 ", text)
        # sections 5 and 6 are static and still rendered
        self.assertIn("## 5. 诚实边界", text)
        self.assertIn("PHASE=all bash scripts/run_e7_simulator.sh", text)

    def test_missing_sweep_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp, include=("calibration", "validation"))
            raw = load_raw(tmp)
            text = render_summary(
                tmp,
                raw=raw,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
            self.assertFalse(raw["present"]["sweep"])
        self.assertNotIn(
            "skipped：未找到 raw `%s`" % CALIBRATION_REL, text
        )
        self.assertNotIn(
            "skipped：未找到 raw `%s`" % VALIDATION_REL, text
        )
        note = "skipped：未找到 raw `%s`" % SWEEP_REL
        # section 3 and section 4 both report the missing sweep raw
        self.assertEqual(text.count(note), 2)
        self.assertIn("### 1.1 ", text)
        self.assertIn("### 2.1 ", text)
        self.assertNotIn("### 3.1 ", text)

    def test_section5_honest_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = render_summary(
                tmp,
                raw=load_raw(tmp),
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        self.assertIn("**模型级输出**", text)
        self.assertIn("**单一确定性种子**", text)
        self.assertIn("**未建模项**", text)
        self.assertIn("**ring 模型简化**", text)
        self.assertIn("**验证误差如实**", text)
        self.assertIn("**容量墙不生效**", text)
        self.assertIn("**非目标**", text)
        self.assertIn("data_source=%s" % SIM_DATA_SOURCE, text)


class TestRenderCmd(unittest.TestCase):
    def test_cmd_with_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            raw = load_raw(tmp)
            text = render_cmd(
                tmp, raw=raw, generated_at=FIXED_AT, commit=FIXED_COMMIT
            )
        self.assertTrue(text.endswith("\n"))
        self.assertIn("# 010 e7-simulator / S10-5", text)
        self.assertIn("# 运行时间: %s" % FIXED_AT, text)
        self.assertIn(FIXED_COMMIT, text)
        self.assertIn(
            "SKIP_CALIBRATE=1 SKIP_VALIDATE=1 SKIP_SWEEP=1 PHASE=analyze",
            text,
        )
        self.assertIn(
            "#   calibration: schema=e7-calibration-v0 profiles=1 (white-4090)",
            text,
        )
        self.assertIn("ring bw=145.438 kB/s wire=3584 B/token/layer layers=24", text)
        self.assertIn(
            "#   validation: schema=e7-validation-v0 arms=2 (cp1, single_4090)",
            text,
        )
        self.assertIn(
            "#   sweep: schema=e7-sweep-v0 points=33 policy_table=6 skipped=0; "
            "adaptive==cp1: true; policy_table all_identical: true",
            text,
        )

    def test_cmd_without_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = render_cmd(
                tmp,
                raw=load_raw(tmp),
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
        self.assertIn(
            "#   calibration: skipped（raw/sim_calibration.json 未找到）", text
        )
        self.assertIn(
            "#   validation: skipped（raw/sim_validation.json 未找到）", text
        )
        self.assertIn(
            "#   sweep: skipped（raw/sim_sweep.json 未找到）", text
        )


# ---------------------------------------------------------------------------
# write_report / CLI
# ---------------------------------------------------------------------------


class TestWriteReport(unittest.TestCase):
    def test_default_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            result = write_report(
                tmp, generated_at=FIXED_AT, commit=FIXED_COMMIT
            )
            expected_dir = os.path.join(tmp, REPORT_DIR_REL)
            self.assertEqual(
                result["summary"], os.path.join(expected_dir, "summary.md")
            )
            self.assertEqual(
                result["cmd"], os.path.join(expected_dir, "cmd.txt")
            )
            self.assertEqual(
                result["present"],
                {"calibration": True, "validation": True, "sweep": True},
            )
            for path in (result["summary"], result["cmd"]):
                self.assertTrue(os.path.isfile(path), path)
                with open(path, "r", encoding="utf-8") as fh:
                    self.assertTrue(fh.read().endswith("\n"))

    def test_explicit_out_dir_nested(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            out_dir = os.path.join(tmp, "nested/out")
            result = write_report(
                tmp,
                out_dir=out_dir,
                generated_at=FIXED_AT,
                commit=FIXED_COMMIT,
            )
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "summary.md")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "cmd.txt")))
            self.assertEqual(
                result["summary"], os.path.join(out_dir, "summary.md")
            )


class TestReportCli(unittest.TestCase):
    def test_cli_report_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["report", "--repo-root", tmp])
            self.assertEqual(rc, 0)
            stdout = buf.getvalue()
            default_dir = os.path.join(tmp, REPORT_DIR_REL)
            self.assertTrue(os.path.isfile(os.path.join(default_dir, "summary.md")))
            self.assertTrue(os.path.isfile(os.path.join(default_dir, "cmd.txt")))
            with open(os.path.join(default_dir, "summary.md"), encoding="utf-8") as fh:
                summary = fh.read()
        self.assertIn(
            "report: calibration=yes validation=yes sweep=yes raw=3/3", stdout
        )
        self.assertIn(os.path.join(default_dir, "summary.md"), stdout)
        self.assertIn(os.path.join(default_dir, "cmd.txt"), stdout)
        self.assertIn("## 1. 输入与校准", summary)
        self.assertIn("## 6. 复现命令", summary)

    def test_cli_report_missing_raw_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["report", "--repo-root", tmp])
            self.assertEqual(rc, 0)
            stdout = buf.getvalue()
            summary_path = os.path.join(tmp, REPORT_DIR_REL, "summary.md")
            self.assertTrue(os.path.isfile(summary_path))
            with open(summary_path, encoding="utf-8") as fh:
                summary = fh.read()
        self.assertIn(
            "report: calibration=skipped validation=skipped sweep=skipped raw=0/3",
            stdout,
        )
        self.assertIn("skipped calibration: raw not found", stdout)
        self.assertIn("skipped sweep: raw not found", stdout)
        self.assertIn("skipped：未找到 raw `%s`" % CALIBRATION_REL, summary)
        self.assertIn("skipped：未找到 raw `%s`" % SWEEP_REL, summary)
        self.assertIn("## 6. 复现命令", summary)

    def test_cli_report_explicit_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_raw(tmp)
            out_dir = os.path.join(tmp, "custom/report")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["report", "--repo-root", tmp, "--out-dir", out_dir]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "summary.md")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "cmd.txt")))
            self.assertIn(out_dir, buf.getvalue())


# ---------------------------------------------------------------------------
# Smoke test against real raws (skipped on clean checkouts)
# ---------------------------------------------------------------------------


REAL_CALIBRATION = REPO_ROOT / "reports/010-e7-simulator/raw/sim_calibration.json"
REAL_VALIDATION = REPO_ROOT / "reports/010-e7-simulator/raw/sim_validation.json"
REAL_SWEEP = REPO_ROOT / "reports/010-e7-simulator/raw/sim_sweep.json"


@unittest.skipUnless(
    REAL_CALIBRATION.is_file()
    and REAL_VALIDATION.is_file()
    and REAL_SWEEP.is_file(),
    "simulator raws are git-ignored and not present in this checkout",
)
class TestRealRawReport(unittest.TestCase):
    def test_real_raw_report(self):
        raw = load_raw(str(REPO_ROOT))
        self.assertEqual(
            raw["present"],
            {"calibration": True, "validation": True, "sweep": True},
        )
        derived = derive(raw)

        ac = derived["adaptive_cp1"]
        self.assertEqual(ac["pairs"], 22)
        self.assertEqual(ac["identical"], 22)
        self.assertTrue(ac["all_identical"])
        self.assertEqual(ac["differing"], [])

        self.assertTrue(derived["capacity"]["fits"])
        self.assertEqual(derived["capacity"]["bytes_per_token"], 12288)
        self.assertEqual(derived["capacity"]["max_request_tokens"], 8200)

        workers = derived["workers"]
        self.assertTrue(workers["saturated_last_two"])
        self.assertTrue(workers["ring_k1_degenerate"])

        hetero = derived["hetero"]
        self.assertEqual(hetero["ring_metric_variants"], 1)
        self.assertEqual(len(hetero["cp1_windows"]), 1)

        bw = derived["bandwidth"]
        self.assertTrue(bw["ring_never_faster_ttft"])
        self.assertEqual(bw["max_bandwidth"], 50000.0)
        self.assertEqual(len(bw["rows"]), 6)

        self.assertTrue(derived["quota"]["cp1_identical"])

        pt = derived["policy_table"]
        self.assertEqual(pt["rows"], 6)
        self.assertTrue(pt["all_identical"])

        val = derived["validation"]
        self.assertEqual(
            sorted(val.keys()), ["adaptive", "cp1", "ring", "single_4090"]
        )
        self.assertTrue(val["single_4090"]["self_consistency"])
        for name in ("adaptive", "cp1", "ring"):
            self.assertFalse(val[name]["self_consistency"])

        text = render_summary(
            str(REPO_ROOT),
            raw=raw,
            derived=derived,
            generated_at=FIXED_AT,
            commit=FIXED_COMMIT,
        )
        h2 = _h2(text)
        self.assertEqual(len(h2), 6)
        for line, prefix in zip(h2, H2_PREFIXES):
            self.assertTrue(line.startswith(prefix), line)
        self.assertNotIn("skipped：未找到 raw", text)
        self.assertIn("- adaptive ≡ cp1：全部 22 对", text)
        self.assertIn("fits=true", text)
        self.assertIn("- 派生观察：6/6 行 metrics 完全相同", text)
        self.assertIn("data_source=%s" % SIM_DATA_SOURCE, text)

        cmd = render_cmd(
            str(REPO_ROOT),
            raw=raw,
            derived=derived,
            generated_at=FIXED_AT,
            commit=FIXED_COMMIT,
        )
        self.assertIn(
            "#   sweep: schema=e7-sweep-v0 points=66 policy_table=6 skipped=0; "
            "adaptive==cp1: true; policy_table all_identical: true",
            cmd,
        )


if __name__ == "__main__":
    unittest.main()
