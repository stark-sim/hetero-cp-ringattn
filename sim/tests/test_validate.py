"""Unit tests for E7 validation (010, FR-1003)."""

from __future__ import annotations

import contextlib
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

from experiments.bench.metrics import aggregate
from experiments.bench.schema import make_event, write_events
from experiments.bench.trace_gen import dump_jsonl
from sim import VALIDATION_SCHEMA_VERSION
from sim.calibrate import sha256_file
from sim.cli import main as cli_main
from sim.config import SimConfig, WorkerSpec
from sim.engine import simulate_with_metrics
from sim.validate import (
    ARMS_005,
    COMPARE_FIELDS,
    SINGLE_4090_WORKERS,
    TRACE_SHA256,
    TWO_NODE_WORKERS,
    _get_path,
    compare_metrics,
    compare_values,
    measured_per_request,
    per_request_comparison,
    validate,
    write_validation,
)

# ---------------------------------------------------------------------------
# Synthetic calibration / trace / measured raw fixtures
# ---------------------------------------------------------------------------

CALIBRATION = {
    "schema": "e7-calibration-v0",
    "profiles": {
        "mac-mps": {
            "intercept_ms": 10.0,
            "ms_per_token": 2.0,
            "decode_ms_per_step": 20.0,
        },
        "laptop-4060": {
            "intercept_ms": 0.0,
            "ms_per_token": 4.0,
            "decode_ms_per_step": 40.0,
        },
        "white-4090": {
            "intercept_ms": 0.0,
            "ms_per_token": 1.0,
            "decode_ms_per_step": 5.0,
        },
    },
    "ring": {
        "layers": 2,
        "wire_bytes_per_token_per_layer": 100,
        "effective_bandwidth_kbytes_per_s": 10.0,
        "prefill_compute_ms": 5.0,
        "decode_compute_ms": None,
    },
    "capacity": {
        "bytes_per_token": 1000,
        "bytes_per_token_per_layer": 500,
        "reserve_mb": 0,
        "layers": 2,
    },
}

TRACE_ROWS = [
    {
        "request_id": "r00000",
        "arrival_ms": 0,
        "kind": "long",
        "prompt_tokens": 100,
        "max_output_tokens": 2,
        "slo_ttft_ms": 5000,
        "slo_tpot_ms": 1000,
    },
    {
        "request_id": "r00001",
        "arrival_ms": 10,
        "kind": "long",
        "prompt_tokens": 50,
        "max_output_tokens": 2,
        "slo_ttft_ms": 5000,
        "slo_tpot_ms": 1000,
    },
    {
        "request_id": "r00002",
        "arrival_ms": 20,
        "kind": "short",
        "prompt_tokens": 20,
        "max_output_tokens": 2,
    },
    {
        "request_id": "r00003",
        "arrival_ms": 30,
        "kind": "short",
        "prompt_tokens": 10,
        "max_output_tokens": 2,
    },
]

MEASURED_TIMES = {
    "r00000": {"admitted": 0, "first_token": 100, "finished": 200},
    "r00001": {"admitted": 10, "first_token": 60, "finished": 160},
    "r00002": {"admitted": 20, "first_token": 40, "finished": 140},
    "r00003": {"admitted": 30, "first_token": 40, "finished": 140},
}


def _trace_by_id():
    return {rec["request_id"]: rec for rec in TRACE_ROWS}


def _measured_events(request_ids=("r00000", "r00001", "r00002", "r00003")):
    by_id = _trace_by_id()
    events = []
    for rid in request_ids:
        rec = by_id[rid]
        times = MEASURED_TIMES[rid]
        events.append(
            make_event(
                rid,
                "arrival",
                int(rec["arrival_ms"]),
                kind=rec["kind"],
                prompt_tokens=int(rec["prompt_tokens"]),
            )
        )
        events.append(make_event(rid, "admitted", times["admitted"]))
        events.append(make_event(rid, "first_token", times["first_token"]))
        events.append(
            make_event(
                rid,
                "finished",
                times["finished"],
                output_tokens=int(rec["max_output_tokens"]),
            )
        )
    return events


def _write_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.write("\n")


def _write_events_file(path: str, events) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_events(path, events)


def build_fixture(
    root: str,
    calibration=None,
    arms=ARMS_005,
    with_009: bool = True,
) -> str:
    """Write a synthetic repo layout; returns the trace sha256."""
    raw_005 = os.path.join(root, "reports/005-e2-dispatch-comparison/raw")
    raw_009 = os.path.join(root, "reports/009-e5-homogeneous-baseline/raw")
    raw_010 = os.path.join(root, "reports/010-e7-simulator/raw")

    if calibration is None:
        calibration = CALIBRATION
    _write_json(os.path.join(raw_010, "sim_calibration.json"), calibration)

    trace_text = dump_jsonl(TRACE_ROWS)
    os.makedirs(raw_005, exist_ok=True)
    os.makedirs(raw_009, exist_ok=True)
    trace_005 = os.path.join(raw_005, "e2_trace.jsonl")
    with open(trace_005, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(trace_text)
    with open(
        os.path.join(raw_009, "e5_trace.jsonl"), "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(trace_text)

    events = _measured_events()
    measured = aggregate(TRACE_ROWS, events)
    for arm in arms:
        _write_events_file(os.path.join(raw_005, "%s_events.jsonl" % arm), events)
        _write_json(
            os.path.join(raw_005, "%s_bench_report.json" % arm),
            {"schema": "bench-report-v0", "metrics": measured},
        )
    if with_009:
        _write_events_file(os.path.join(raw_009, "e5_single_events.jsonl"), events)
        _write_json(
            os.path.join(raw_009, "e5_single_bench_report.json"),
            {"schema": "bench-report-v0", "metrics": measured},
        )
    return sha256_file(trace_005)


def _two_node_config(dispatch: str, bandwidth: float) -> SimConfig:
    return SimConfig(
        workers=[
            WorkerSpec(**w) for w in TWO_NODE_WORKERS  # type: ignore[arg-type]
        ],
        dispatch_mode=dispatch,
        policy="fcfs",
        slots_per_worker=1,
        bandwidth_kbytes_per_s=bandwidth,
    )


# ---------------------------------------------------------------------------
# compare_values / compare_metrics / _get_path
# ---------------------------------------------------------------------------


class TestCompareValues(unittest.TestCase):
    def test_basic(self):
        res = compare_values(5, 4)
        self.assertEqual(res["sim"], 5)
        self.assertEqual(res["measured"], 4)
        self.assertEqual(res["signed_err"], 1.0)
        self.assertEqual(res["abs_err"], 1.0)
        self.assertAlmostEqual(res["rel_err_pct"], 25.0)

    def test_negative_direction(self):
        res = compare_values(3, 4)
        self.assertEqual(res["signed_err"], -1.0)
        self.assertEqual(res["abs_err"], 1.0)
        self.assertAlmostEqual(res["rel_err_pct"], 25.0)

    def test_measured_zero_rel_none(self):
        res = compare_values(2, 0)
        self.assertEqual(res["signed_err"], 2.0)
        self.assertEqual(res["abs_err"], 2.0)
        self.assertIsNone(res["rel_err_pct"])

    def test_zero_vs_zero(self):
        res = compare_values(0, 0)
        self.assertEqual(res["signed_err"], 0.0)
        self.assertEqual(res["abs_err"], 0.0)
        self.assertIsNone(res["rel_err_pct"])

    def test_none_safe(self):
        for sim, measured in ((None, 3), (3, None), (None, None)):
            res = compare_values(sim, measured)
            self.assertEqual(res["sim"], sim)
            self.assertEqual(res["measured"], measured)
            self.assertIsNone(res["signed_err"])
            self.assertIsNone(res["abs_err"])
            self.assertIsNone(res["rel_err_pct"])


class TestCompareMetrics(unittest.TestCase):
    def test_all_fields_present(self):
        sim = {
            "window_ms": 200,
            "throughput": {"goodput_per_s": 0.02, "slo_met": 4},
            "latency": {"ttft_ms": {"p50": 50.0, "p99": 120.0}, "tpot_ms": {"p50": 40.0}},
            "counts": {"finished": 4, "rejected": 0, "long_accepted": 2},
        }
        measured = json.loads(json.dumps(sim))
        measured["window_ms"] = 250
        errors = compare_metrics(sim, measured)
        self.assertEqual(sorted(errors), sorted(COMPARE_FIELDS))
        for field_name in COMPARE_FIELDS:
            self.assertEqual(
                sorted(errors[field_name]),
                ["abs_err", "measured", "rel_err_pct", "signed_err", "sim"],
            )
        self.assertEqual(errors["window_ms"]["signed_err"], -50.0)
        self.assertAlmostEqual(errors["window_ms"]["rel_err_pct"], 20.0)
        self.assertEqual(errors["latency.ttft_ms.p99"]["abs_err"], 0.0)

    def test_missing_fields_are_none_safe(self):
        errors = compare_metrics({}, {})
        self.assertEqual(sorted(errors), sorted(COMPARE_FIELDS))
        for field_name in COMPARE_FIELDS:
            self.assertIsNone(errors[field_name]["sim"])
            self.assertIsNone(errors[field_name]["measured"])
            self.assertIsNone(errors[field_name]["signed_err"])


class TestGetPath(unittest.TestCase):
    def test_nested_and_missing(self):
        data = {"a": {"b": {"c": 1}}, "x": 5}
        self.assertEqual(_get_path(data, "a.b.c"), 1)
        self.assertIsNone(_get_path(data, "a.b.missing"))
        self.assertIsNone(_get_path(data, "x.y"))
        self.assertIsNone(_get_path(data, "nope"))


# ---------------------------------------------------------------------------
# measured_per_request / per_request_comparison
# ---------------------------------------------------------------------------


class TestMeasuredPerRequest(unittest.TestCase):
    def test_full_events(self):
        out = measured_per_request(TRACE_ROWS, _measured_events())
        self.assertEqual(sorted(out), ["r00000", "r00001", "r00002", "r00003"])
        r0 = out["r00000"]
        self.assertEqual(r0["arrival_ms"], 0)
        self.assertEqual(r0["admitted_ms"], 0)
        self.assertEqual(r0["first_token_ms"], 100)
        self.assertEqual(r0["finished_ms"], 200)
        self.assertEqual(r0["output_tokens"], 2)
        self.assertEqual(r0["ttft_ms"], 100.0)
        self.assertEqual(r0["tpot_ms"], 100.0)
        r3 = out["r00003"]
        self.assertEqual(r3["ttft_ms"], 10.0)
        self.assertEqual(r3["tpot_ms"], 100.0)

    def test_single_output_token_has_no_tpot(self):
        events = [
            make_event("r00000", "first_token", 50),
            make_event("r00000", "finished", 60, output_tokens=1),
        ]
        out = measured_per_request(TRACE_ROWS[:1], events)
        r0 = out["r00000"]
        # no arrival event -> falls back to trace arrival_ms (0)
        self.assertEqual(r0["arrival_ms"], 0)
        self.assertEqual(r0["ttft_ms"], 50.0)
        self.assertIsNone(r0["tpot_ms"])

    def test_missing_arrival_falls_back_to_trace(self):
        events = [
            make_event("r00001", "admitted", 15),
            make_event("r00001", "first_token", 65),
            make_event("r00001", "finished", 165, output_tokens=2),
        ]
        out = measured_per_request(TRACE_ROWS, events)
        r1 = out["r00001"]
        self.assertEqual(r1["arrival_ms"], 10)
        self.assertEqual(r1["ttft_ms"], 55.0)
        self.assertEqual(r1["tpot_ms"], 100.0)

    def test_missing_request_all_none(self):
        out = measured_per_request(TRACE_ROWS, _measured_events(("r00000",)))
        r1 = out["r00001"]
        self.assertEqual(r1["arrival_ms"], 10)
        self.assertIsNone(r1["admitted_ms"])
        self.assertIsNone(r1["first_token_ms"])
        self.assertIsNone(r1["finished_ms"])
        self.assertIsNone(r1["ttft_ms"])
        self.assertIsNone(r1["tpot_ms"])
        self.assertIsNone(r1["output_tokens"])

    def test_finished_without_output_tokens_has_no_tpot(self):
        events = [
            make_event("r00000", "first_token", 10),
            make_event("r00000", "finished", 20),
        ]
        out = measured_per_request(TRACE_ROWS[:1], events)
        self.assertEqual(out["r00000"]["ttft_ms"], 10.0)
        self.assertIsNone(out["r00000"]["tpot_ms"])


class TestPerRequestComparison(unittest.TestCase):
    def test_merges_sim_and_measured(self):
        cfg = _two_node_config("cp1", 10.0)
        cfg.validate()
        sim = simulate_with_metrics(TRACE_ROWS, cfg, CALIBRATION)
        rows = {row["request_id"]: row for row in sim["requests"]}
        per = per_request_comparison(TRACE_ROWS, sim, _measured_events())
        self.assertEqual(len(per), 4)
        self.assertEqual(
            [item["request_id"] for item in per],
            ["r00000", "r00001", "r00002", "r00003"],
        )
        first = per[0]
        self.assertEqual(first["kind"], "long")
        self.assertEqual(first["prompt_tokens"], 100)
        self.assertEqual(first["max_output_tokens"], 2)
        self.assertEqual(first["sim"]["status"], "finished")
        self.assertEqual(first["sim"]["planned_mode"], "cp1")
        self.assertEqual(first["sim"]["ttft_ms"], rows["r00000"]["ttft_ms"])
        self.assertEqual(first["measured"]["ttft_ms"], 100.0)
        self.assertEqual(first["measured"]["tpot_ms"], 100.0)
        self.assertAlmostEqual(
            first["ttft_err"]["signed_err"],
            float(rows["r00000"]["ttft_ms"]) - 100.0,
        )
        self.assertAlmostEqual(
            first["tpot_err"]["signed_err"],
            float(rows["r00000"]["tpot_ms"]) - 100.0,
        )

    def test_missing_measured_request_is_none_safe(self):
        cfg = _two_node_config("cp1", 10.0)
        cfg.validate()
        sim = simulate_with_metrics(TRACE_ROWS, cfg, CALIBRATION)
        per = per_request_comparison(
            TRACE_ROWS, sim, _measured_events(("r00000",))
        )
        second = per[1]
        self.assertIsNone(second["measured"]["ttft_ms"])
        self.assertIsNone(second["ttft_err"]["signed_err"])
        self.assertIsNone(second["tpot_err"]["signed_err"])
        self.assertEqual(second["sim"]["status"], "finished")


# ---------------------------------------------------------------------------
# validate() end-to-end on synthetic fixture
# ---------------------------------------------------------------------------


class TestValidateSynthetic(unittest.TestCase):
    def test_full_fixture_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            doc = validate(tmp, expected_trace_sha256=expected_sha)

        self.assertEqual(doc["schema"], VALIDATION_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(doc["trace_sha256_expected"], expected_sha)
        self.assertEqual(len(doc["notes"]), 4)
        self.assertEqual(
            sorted(doc["arms"]),
            ["adaptive", "cp1", "ring", "single_4090"],
        )
        self.assertEqual(doc["calibration"]["path"], "reports/010-e7-simulator/raw/sim_calibration.json")
        self.assertEqual(len(doc["calibration"]["sha256"]), 64)
        self.assertEqual(doc["calibration"]["schema"], "e7-calibration-v0")

        for name, arm in doc["arms"].items():
            self.assertEqual(
                sorted(arm),
                [
                    "config",
                    "errors",
                    "measured_metrics",
                    "per_request",
                    "self_consistency",
                    "sim_metrics",
                    "sim_summary",
                    "sim_warnings",
                    "source",
                ],
                name,
            )
            self.assertEqual(sorted(arm["errors"]), sorted(COMPARE_FIELDS))
            self.assertEqual(sorted(arm["source"]), ["bench_report", "calibration", "events", "trace"])
            self.assertFalse(os.path.isabs(arm["source"]["trace"]))
            self.assertEqual(len(arm["per_request"]), 4)

    def test_configs_and_self_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            doc = validate(tmp, expected_trace_sha256=expected_sha)

        for arm_name in ARMS_005:
            arm = doc["arms"][arm_name]
            self.assertFalse(arm["self_consistency"])
            cfg = arm["config"]
            self.assertEqual(cfg["dispatch_mode"], arm_name)
            self.assertEqual(cfg["policy"], "fcfs")
            self.assertEqual(cfg["slots_per_worker"], 1)
            self.assertEqual(cfg["bandwidth_kbytes_per_s"], 10.0)
            self.assertEqual(
                [(w["profile"], w["capacity_mb"], w["reserve_mb"]) for w in cfg["workers"]],
                [("mac-mps", 8192, 1536), ("laptop-4060", 6485, 1536)],
            )

        single = doc["arms"]["single_4090"]
        self.assertTrue(single["self_consistency"])
        cfg = single["config"]
        self.assertEqual(cfg["dispatch_mode"], "cp1")
        self.assertEqual(len(cfg["workers"]), 1)
        self.assertEqual(
            (cfg["workers"][0]["profile"], cfg["workers"][0]["capacity_mb"], cfg["workers"][0]["reserve_mb"]),
            ("white-4090", 22406, 1536),
        )
        self.assertEqual(
            single["source"]["events"],
            "reports/009-e5-homogeneous-baseline/raw/e5_single_events.jsonl",
        )

    def test_sim_metrics_match_direct_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            doc = validate(tmp, expected_trace_sha256=expected_sha)

        for arm_name in ARMS_005:
            cfg = _two_node_config(arm_name, 10.0)
            cfg.validate()
            direct = simulate_with_metrics(TRACE_ROWS, cfg, CALIBRATION)
            arm = doc["arms"][arm_name]
            self.assertEqual(arm["sim_metrics"], direct["metrics"])
            self.assertEqual(arm["sim_summary"], direct["summary"])
            self.assertEqual(arm["sim_warnings"], direct["warnings"])

        single_cfg = SimConfig(
            workers=[WorkerSpec(**w) for w in SINGLE_4090_WORKERS],  # type: ignore[arg-type]
            dispatch_mode="cp1",
            policy="fcfs",
            slots_per_worker=1,
            bandwidth_kbytes_per_s=10.0,
        )
        single_cfg.validate()
        single_direct = simulate_with_metrics(TRACE_ROWS, single_cfg, CALIBRATION)
        self.assertEqual(
            doc["arms"]["single_4090"]["sim_metrics"], single_direct["metrics"]
        )

    def test_measured_metrics_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            doc = validate(tmp, expected_trace_sha256=expected_sha)

        measured = aggregate(TRACE_ROWS, _measured_events())
        for arm_name in ARMS_005:
            arm = doc["arms"][arm_name]
            self.assertEqual(arm["measured_metrics"], measured)
            for field_name in COMPARE_FIELDS:
                entry = arm["errors"][field_name]
                expected = compare_values(
                    _get_path(arm["sim_metrics"], field_name),
                    _get_path(measured, field_name),
                )
                self.assertEqual(entry, expected)

        arm = doc["arms"]["cp1"]
        first = arm["per_request"][0]
        self.assertEqual(first["measured"]["ttft_ms"], 100.0)
        row = next(r for r in arm["per_request"] if r["request_id"] == "r00000")
        cfg = _two_node_config("cp1", 10.0)
        cfg.validate()
        direct = simulate_with_metrics(TRACE_ROWS, cfg, CALIBRATION)
        direct_row = next(
            r for r in direct["requests"] if r["request_id"] == "r00000"
        )
        self.assertEqual(row["sim"]["status"], "finished")
        self.assertEqual(row["sim"]["ttft_ms"], direct_row["ttft_ms"])
        self.assertEqual(row["sim"]["planned_mode"], "cp1")

    def test_deterministic_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            first = validate(tmp, expected_trace_sha256=expected_sha)
            second = validate(tmp, expected_trace_sha256=expected_sha)
        self.assertEqual(first["arms"], second["arms"])
        self.assertEqual(first["skipped"], second["skipped"])

    def test_missing_calibration_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = validate(tmp)
        self.assertEqual(doc["schema"], VALIDATION_SCHEMA_VERSION)
        self.assertEqual(doc["arms"], {})
        self.assertEqual(
            doc["skipped"],
            [{"item": "calibration", "reason": "raw/sim_calibration.json not found"}],
        )

    def test_trace_sha_mismatch_skips_both_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_fixture(tmp)
            doc = validate(tmp, expected_trace_sha256="0" * 64)
        items = [entry["item"] for entry in doc["skipped"]]
        self.assertEqual(items, ["005_trace", "009_trace"])
        for entry in doc["skipped"]:
            self.assertIn("sha256 mismatch", entry["reason"])
        self.assertEqual(doc["arms"], {})
        self.assertIn("calibration", doc)

    def test_missing_trace_files_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_010 = os.path.join(tmp, "reports/010-e7-simulator/raw")
            _write_json(os.path.join(raw_010, "sim_calibration.json"), CALIBRATION)
            doc = validate(tmp)
        self.assertEqual(
            [entry["item"] for entry in doc["skipped"]],
            ["005_trace", "009_trace"],
        )
        self.assertEqual(doc["arms"], {})

    def test_missing_arm_raw_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            report = os.path.join(
                tmp,
                "reports/005-e2-dispatch-comparison/raw/cp1_bench_report.json",
            )
            os.remove(report)
            doc = validate(tmp, expected_trace_sha256=expected_sha)
        self.assertEqual(
            sorted(doc["arms"]), ["adaptive", "ring", "single_4090"]
        )
        self.assertEqual(len(doc["skipped"]), 1)
        self.assertEqual(doc["skipped"][0]["item"], "005_cp1")
        self.assertIn("cp1_bench_report.json", doc["skipped"][0]["reason"])

    def test_missing_009_raw_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp, with_009=False)
            doc = validate(tmp, expected_trace_sha256=expected_sha)
        self.assertEqual(sorted(doc["arms"]), ["adaptive", "cp1", "ring"])
        self.assertEqual(doc["skipped"][0]["item"], "single_4090")
        self.assertIn("e5_single_bench_report.json", doc["skipped"][0]["reason"])

    def test_simulation_failure_skipped(self):
        calibration = json.loads(json.dumps(CALIBRATION))
        calibration["profiles"].pop("mac-mps")
        calibration["profiles"].pop("laptop-4060")
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp, calibration=calibration)
            doc = validate(tmp, expected_trace_sha256=expected_sha)
        skipped_by_item = {entry["item"]: entry["reason"] for entry in doc["skipped"]}
        self.assertEqual(
            sorted(skipped_by_item), ["005_adaptive", "005_cp1", "005_ring"]
        )
        for reason in skipped_by_item.values():
            self.assertIn("simulation failed", reason)
        self.assertEqual(sorted(doc["arms"]), ["single_4090"])


# ---------------------------------------------------------------------------
# write_validation
# ---------------------------------------------------------------------------


class TestWriteValidation(unittest.TestCase):
    def test_write_nested_sorted_newline(self):
        doc = {"schema": VALIDATION_SCHEMA_VERSION, "arms": {}, "b": 1, "a": 2}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nested/dir/sim_validation.json")
            written = write_validation(doc, out)
            self.assertEqual(written, out)
            with open(out, "r", encoding="utf-8") as fh:
                text = fh.read()
        self.assertTrue(text.endswith("\n"))
        self.assertLess(text.index('"a"'), text.index('"b"'))
        self.assertEqual(json.loads(text), doc)


# ---------------------------------------------------------------------------
# CLI validate
# ---------------------------------------------------------------------------


class TestValidateCli(unittest.TestCase):
    def test_cli_validate_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected_sha = build_fixture(tmp)
            out = os.path.join(tmp, "out/validation.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["validate", "--repo-root", tmp, "--out", out]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            stdout = buf.getvalue()
        # synthetic trace sha differs from the real TRACE_SHA256 -> skipped
        self.assertEqual(doc["schema"], VALIDATION_SCHEMA_VERSION)
        self.assertNotEqual(expected_sha, TRACE_SHA256)
        self.assertEqual(doc["arms"], {})
        self.assertIn("validate: schema=e7-validation-v0 arms=0 skipped=2", stdout)
        self.assertIn("skipped 005_trace", stdout)
        self.assertIn("wrote", stdout)

    def test_cli_validate_missing_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "validation.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["validate", "--repo-root", tmp, "--out", out]
                )
            self.assertEqual(rc, 0)
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            stdout = buf.getvalue()
        self.assertEqual(doc["arms"], {})
        self.assertEqual(doc["skipped"][0]["item"], "calibration")
        self.assertIn("validate: schema=e7-validation-v0 arms=0 skipped=1", stdout)
        self.assertIn("skipped calibration", stdout)

    def test_cli_default_out_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_fixture(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["validate", "--repo-root", tmp])
            self.assertEqual(rc, 0)
            default_out = os.path.join(
                tmp, "reports/010-e7-simulator/raw/sim_validation.json"
            )
            self.assertTrue(os.path.isfile(default_out))
            self.assertIn(default_out, buf.getvalue())


# ---------------------------------------------------------------------------
# Smoke test against real measured raw (skipped on clean checkouts)
# ---------------------------------------------------------------------------


REAL_RAW = [
    REPO_ROOT / "reports/010-e7-simulator/raw/sim_calibration.json",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/e2_trace.jsonl",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/ring_bench_report.json",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/ring_events.jsonl",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/cp1_bench_report.json",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/cp1_events.jsonl",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/adaptive_bench_report.json",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/adaptive_events.jsonl",
    REPO_ROOT / "reports/009-e5-homogeneous-baseline/raw/e5_trace.jsonl",
    REPO_ROOT / "reports/009-e5-homogeneous-baseline/raw/e5_single_bench_report.json",
    REPO_ROOT / "reports/009-e5-homogeneous-baseline/raw/e5_single_events.jsonl",
]


@unittest.skipUnless(
    all(p.is_file() for p in REAL_RAW),
    "measured raw is git-ignored and not present in this checkout",
)
class TestRealRawValidation(unittest.TestCase):
    def test_real_raw(self):
        doc = validate(str(REPO_ROOT))
        self.assertEqual(doc["schema"], VALIDATION_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(doc["trace_sha256_expected"], TRACE_SHA256)
        self.assertEqual(
            sorted(doc["arms"]),
            ["adaptive", "cp1", "ring", "single_4090"],
        )
        self.assertEqual(len(doc["notes"]), 4)
        for name, arm in doc["arms"].items():
            self.assertEqual(sorted(arm["errors"]), sorted(COMPARE_FIELDS), name)
            self.assertEqual(len(arm["per_request"]), 4, name)
            self.assertEqual(arm["errors"]["counts.finished"]["sim"], 4)
            self.assertEqual(arm["errors"]["counts.finished"]["measured"], 4)
            self.assertEqual(arm["errors"]["counts.rejected"]["sim"], 0)
        self.assertFalse(doc["arms"]["ring"]["self_consistency"])
        self.assertFalse(doc["arms"]["cp1"]["self_consistency"])
        self.assertFalse(doc["arms"]["adaptive"]["self_consistency"])
        self.assertTrue(doc["arms"]["single_4090"]["self_consistency"])

        # measured per-request anchors from 005 / 009 raw
        cp1_first = doc["arms"]["cp1"]["per_request"][0]
        self.assertEqual(cp1_first["request_id"], "r00000")
        self.assertEqual(cp1_first["measured"]["ttft_ms"], 1705.0)
        self.assertEqual(cp1_first["measured"]["tpot_ms"], 387.0)
        ring_first = doc["arms"]["ring"]["per_request"][0]
        self.assertEqual(ring_first["measured"]["ttft_ms"], 33497.0)
        single_first = doc["arms"]["single_4090"]["per_request"][0]
        self.assertEqual(single_first["measured"]["ttft_ms"], 191.0)

    def test_real_raw_cli_prints_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sim_validation.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "validate",
                        "--repo-root",
                        str(REPO_ROOT),
                        "--out",
                        out,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            stdout = buf.getvalue()
        self.assertIn("validate: schema=e7-validation-v0 arms=4 skipped=0", stdout)
        self.assertIn("arm ring", stdout)
        self.assertIn("arm cp1", stdout)
        self.assertIn("arm adaptive", stdout)
        self.assertIn("arm single_4090", stdout)
        self.assertIn("self_consistency=true", stdout)
        self.assertIn("per-request TTFT abs_err", stdout)
        self.assertIn("wrote", stdout)


if __name__ == "__main__":
    unittest.main()
