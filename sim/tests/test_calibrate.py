"""Unit tests for E7 calibration (010, FR-1001)."""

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

from sim import CALIBRATION_SCHEMA_VERSION
from sim.calibrate import (
    calibrate,
    fit_profile,
    ordered_request_ids,
    parse_bench_events,
    parse_cp1_domain_map,
    samples_from_events,
    sha256_file,
    write_calibration,
)
from sim.cli import main as cli_main

# ---------------------------------------------------------------------------
# Synthetic raw fixtures
# ---------------------------------------------------------------------------

CP1_LOG = """
[coordinator] accepted worker on domain 0
[coordinator] standalone request 1 domain 0
[coordinator] standalone request 2 domain 0
[coordinator] standalone request 3 domain 1
[coordinator] standalone request 4 domain 0
"""

CP1_WORKERS = [
    {
        "domain_id": 0,
        "capacity_mb": 8192,
        "effective_capacity_mb": 6656,
        "backend": "mps",
    },
    {
        "domain_id": 1,
        "capacity_mb": 6485,
        "effective_capacity_mb": 4949,
        "backend": "cuda",
    },
]

CP1_EVENTS = [
    # r00000: domain 0, prompt 100, prefill 500, decode 200
    {"event": "arrival", "request_id": "r00000", "ts_ms": 0, "kind": "long", "prompt_tokens": 100, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00000", "ts_ms": 1, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00000", "ts_ms": 501, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00000", "ts_ms": 701, "output_tokens": 2, "v": "bench-event-v1"},
    # r00001: domain 0, prompt 50, prefill 200, decode 200
    {"event": "arrival", "request_id": "r00001", "ts_ms": 0, "kind": "long", "prompt_tokens": 50, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00001", "ts_ms": 10, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00001", "ts_ms": 210, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00001", "ts_ms": 410, "output_tokens": 2, "v": "bench-event-v1"},
    # r00002: domain 1, prompt 20, prefill 100, decode 100
    {"event": "arrival", "request_id": "r00002", "ts_ms": 0, "kind": "short", "prompt_tokens": 20, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00002", "ts_ms": 20, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00002", "ts_ms": 120, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00002", "ts_ms": 220, "output_tokens": 2, "v": "bench-event-v1"},
    # r00003: domain 0, prompt 30, prefill 150, decode 100
    {"event": "arrival", "request_id": "r00003", "ts_ms": 0, "kind": "short", "prompt_tokens": 30, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00003", "ts_ms": 30, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00003", "ts_ms": 180, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00003", "ts_ms": 280, "output_tokens": 2, "v": "bench-event-v1"},
]

E5_WORKERS = [
    {
        "domain_id": 0,
        "capacity_mb": 22406,
        "effective_capacity_mb": 20870,
        "backend": "cuda",
    },
]

E5_EVENTS = [
    # r00000: prompt 100, prefill 80, decode 50
    {"event": "arrival", "request_id": "r00000", "ts_ms": 0, "kind": "long", "prompt_tokens": 100, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00000", "ts_ms": 0, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00000", "ts_ms": 80, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00000", "ts_ms": 130, "output_tokens": 2, "v": "bench-event-v1"},
    # r00001: prompt 50, prefill 30, decode 40
    {"event": "arrival", "request_id": "r00001", "ts_ms": 1000, "kind": "short", "prompt_tokens": 50, "v": "bench-event-v1"},
    {"event": "admitted", "request_id": "r00001", "ts_ms": 1000, "v": "bench-event-v1"},
    {"event": "first_token", "request_id": "r00001", "ts_ms": 1030, "v": "bench-event-v1"},
    {"event": "finished", "request_id": "r00001", "ts_ms": 1070, "output_tokens": 2, "v": "bench-event-v1"},
]

E4_REPORT = {
    "bandwidth": {"calibration": {"kbytes_per_s": 145.438, "n": 186}},
    "wire_check": {
        "bytes_per_token_per_layer_kv": 512,
        "wire_bytes_per_token_per_layer_expanded": 3584,
        "gqa_expansion": 7,
    },
    "workers": {
        "worker0": {
            "blocks": [
                {"layers": 24, "compute_ms_total": 40.0},
                {"layers": 24, "compute_ms_total": 60.0},
            ]
        },
        "worker1": {
            "blocks": [
                {"layers": 24, "compute_ms_total": 50.0},
            ]
        },
    },
}


def _write_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.write("\n")


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row))
            fh.write("\n")


def build_fixture(root: str) -> None:
    raw_005 = os.path.join(root, "reports/005-e2-dispatch-comparison/raw")
    _write_jsonl(os.path.join(raw_005, "cp1_events.jsonl"), CP1_EVENTS)
    _write_text(os.path.join(raw_005, "cp1_coordinator.log"), CP1_LOG)
    _write_json(os.path.join(raw_005, "cp1_workers_before.json"), CP1_WORKERS)

    raw_009 = os.path.join(root, "reports/009-e5-homogeneous-baseline/raw")
    _write_jsonl(os.path.join(raw_009, "e5_single_events.jsonl"), E5_EVENTS)
    _write_json(os.path.join(raw_009, "e5_single_workers.json"), E5_WORKERS)

    raw_006 = os.path.join(root, "reports/006-e4-overhead-bandwidth/raw")
    _write_json(os.path.join(raw_006, "e4_overhead_report.json"), E4_REPORT)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


class TestParsing(unittest.TestCase):
    def test_parse_cp1_domain_map(self):
        text = "noise\n[coordinator] standalone request 1 domain 0\n" + CP1_LOG
        self.assertEqual(parse_cp1_domain_map(text), {1: 0, 2: 0, 3: 1, 4: 0})

    def test_parse_cp1_domain_map_empty(self):
        self.assertEqual(parse_cp1_domain_map("nothing here"), {})

    def test_parse_bench_events_groups_per_request(self):
        by_req = parse_bench_events(CP1_EVENTS)
        self.assertEqual(sorted(by_req), ["r00000", "r00001", "r00002", "r00003"])
        r0 = by_req["r00000"]
        self.assertEqual(r0["kind"], "long")
        self.assertEqual(r0["prompt_tokens"], 100)
        self.assertEqual(r0["output_tokens"], 2)
        self.assertEqual(r0["arrival_ms"], 0)
        self.assertEqual(r0["admitted_ms"], 1)
        self.assertEqual(r0["first_token_ms"], 501)
        self.assertEqual(r0["finished_ms"], 701)

    def test_ordered_request_ids_tiebreak_by_first_seen(self):
        events = [
            {"event": "arrival", "request_id": "b", "ts_ms": 5, "prompt_tokens": 1},
            {"event": "arrival", "request_id": "a", "ts_ms": 5, "prompt_tokens": 1},
            {"event": "arrival", "request_id": "c", "ts_ms": 1, "prompt_tokens": 1},
        ]
        by_req = parse_bench_events(events)
        self.assertEqual(ordered_request_ids(by_req), ["c", "b", "a"])

    def test_samples_from_events(self):
        by_req = parse_bench_events(CP1_EVENTS)
        samples = samples_from_events(by_req, {"r00000": 0, "r00002": 1})
        self.assertEqual(len(samples), 4)
        s0 = samples[0]
        self.assertEqual(s0["request_id"], "r00000")
        self.assertEqual(s0["prefill_ms"], 500.0)
        self.assertEqual(s0["decode_ms"], 200.0)
        self.assertEqual(s0["steps"], 1)
        self.assertEqual(s0["domain"], 0)
        self.assertNotIn("domain", samples[1])
        self.assertEqual(samples[2]["domain"], 1)

    def test_samples_missing_output_tokens_defaults(self):
        events = [
            {"event": "arrival", "request_id": "x", "ts_ms": 0, "prompt_tokens": 8},
            {"event": "admitted", "request_id": "x", "ts_ms": 2},
            {"event": "first_token", "request_id": "x", "ts_ms": 10},
            {"event": "finished", "request_id": "x", "ts_ms": 15},
        ]
        samples = samples_from_events(parse_bench_events(events))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["output_tokens"], 1)
        self.assertEqual(samples[0]["steps"], 1)
        self.assertEqual(samples[0]["prefill_ms"], 8.0)
        self.assertEqual(samples[0]["decode_ms"], 5.0)

    def test_samples_skip_incomplete_requests(self):
        events = [
            {"event": "arrival", "request_id": "x", "ts_ms": 0, "prompt_tokens": 8},
            {"event": "admitted", "request_id": "x", "ts_ms": 2},
        ]
        self.assertEqual(samples_from_events(parse_bench_events(events)), [])

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "f.txt")
            _write_text(path, "hello e7\n")
            expected = hashlib.sha256(b"hello e7\n").hexdigest()
            self.assertEqual(sha256_file(path), expected)


# ---------------------------------------------------------------------------
# Fit profile
# ---------------------------------------------------------------------------


def _sample(rid, prompt, prefill, decode, output_tokens=2):
    return {
        "request_id": rid,
        "prompt_tokens": prompt,
        "output_tokens": output_tokens,
        "prefill_ms": float(prefill),
        "decode_ms": float(decode),
        "steps": max(1, output_tokens - 1),
    }


class TestFitProfile(unittest.TestCase):
    def test_least_squares(self):
        res = fit_profile([_sample("a", 10, 100, 50), _sample("b", 20, 200, 60)])
        self.assertEqual(res["fit"], "least_squares")
        self.assertEqual(res["n"], 2)
        self.assertAlmostEqual(res["ms_per_token"], 10.0, places=6)
        self.assertAlmostEqual(res["intercept_ms"], 0.0, places=4)
        self.assertAlmostEqual(res["decode_ms_per_step"], 55.0, places=4)
        self.assertEqual(len(res["residuals"]), 2)
        self.assertAlmostEqual(res["max_abs_err_ms"], 0.0, places=3)

    def test_least_squares_negative_intercept_and_residuals(self):
        res = fit_profile(
            [
                _sample("a", 100, 500, 200),
                _sample("b", 50, 200, 200),
                _sample("c", 30, 150, 100),
            ]
        )
        self.assertEqual(res["fit"], "least_squares")
        self.assertAlmostEqual(res["ms_per_token"], 5.192308, places=5)
        self.assertAlmostEqual(res["intercept_ms"], -28.2051, places=3)
        self.assertAlmostEqual(res["decode_ms_per_step"], 200.0, places=4)
        self.assertAlmostEqual(res["mean_abs_err_ms"], 20.94, places=2)
        self.assertAlmostEqual(res["max_abs_err_ms"], 31.41, places=2)
        self.assertEqual(
            [r["request_id"] for r in res["residuals"]], ["a", "b", "c"]
        )

    def test_single_point_origin(self):
        res = fit_profile([_sample("a", 20, 100, 100)])
        self.assertEqual(res["fit"], "origin_single_point")
        self.assertEqual(res["n"], 1)
        self.assertAlmostEqual(res["ms_per_token"], 5.0, places=6)
        self.assertEqual(res["intercept_ms"], 0.0)

    def test_single_point_zero_prompt(self):
        res = fit_profile([_sample("a", 0, 50, 10)])
        self.assertEqual(res["fit"], "origin_single_point")
        self.assertEqual(res["ms_per_token"], 0.0)
        self.assertEqual(res["intercept_ms"], 0.0)

    def test_constant_prompt_constant_mean(self):
        res = fit_profile([_sample("a", 10, 50, 10), _sample("b", 10, 70, 20)])
        self.assertEqual(res["fit"], "constant_mean")
        self.assertEqual(res["ms_per_token"], 0.0)
        self.assertAlmostEqual(res["intercept_ms"], 60.0, places=4)

    def test_decode_steps_use_output_tokens_minus_one(self):
        # output_tokens=3 -> steps 2 -> decode per step = 100/2 = 50
        res = fit_profile(
            [
                _sample("a", 10, 10, 100, output_tokens=3),
                _sample("b", 20, 20, 30, output_tokens=2),
            ]
        )
        # decode per step values: 50 and 30 -> median 40
        self.assertAlmostEqual(res["decode_ms_per_step"], 40.0, places=4)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            fit_profile([])


# ---------------------------------------------------------------------------
# Calibrate end-to-end on synthetic fixture
# ---------------------------------------------------------------------------


class TestCalibrate(unittest.TestCase):
    def test_full_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_fixture(tmp)
            doc = calibrate(tmp)

        self.assertEqual(doc["schema"], CALIBRATION_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(doc["warnings"], [])
        self.assertEqual(doc["repo_root"], os.path.abspath(tmp))
        self.assertIn("profiles", doc)
        self.assertEqual(
            sorted(doc["profiles"]),
            ["laptop-4060", "mac-mps", "white-4090"],
        )

        mps = doc["profiles"]["mac-mps"]
        self.assertEqual(mps["fit"], "least_squares")
        self.assertEqual(mps["n"], 3)
        self.assertAlmostEqual(mps["ms_per_token"], 5.192308, places=5)
        self.assertAlmostEqual(mps["intercept_ms"], -28.2051, places=3)
        self.assertAlmostEqual(mps["decode_ms_per_step"], 200.0, places=4)
        self.assertEqual(mps["capacity_mb"], 8192)
        self.assertEqual(mps["effective_capacity_mb"], 6656)
        self.assertEqual(mps["backend"], "mps")
        self.assertEqual(mps["domain_id"], 0)
        self.assertEqual(len(mps["samples"]), 3)
        self.assertEqual(len(mps["residuals"]), 3)

        lap = doc["profiles"]["laptop-4060"]
        self.assertEqual(lap["fit"], "origin_single_point")
        self.assertEqual(lap["n"], 1)
        self.assertAlmostEqual(lap["ms_per_token"], 5.0, places=6)
        self.assertEqual(lap["intercept_ms"], 0.0)
        self.assertAlmostEqual(lap["decode_ms_per_step"], 100.0, places=4)
        self.assertEqual(lap["capacity_mb"], 6485)
        self.assertEqual(lap["effective_capacity_mb"], 4949)
        self.assertEqual(lap["backend"], "cuda")
        self.assertEqual(lap["domain_id"], 1)

        w4090 = doc["profiles"]["white-4090"]
        self.assertEqual(w4090["fit"], "least_squares")
        self.assertEqual(w4090["n"], 2)
        self.assertAlmostEqual(w4090["ms_per_token"], 1.0, places=6)
        self.assertAlmostEqual(w4090["intercept_ms"], -20.0, places=4)
        self.assertAlmostEqual(w4090["decode_ms_per_step"], 45.0, places=4)
        self.assertEqual(w4090["capacity_mb"], 22406)
        self.assertEqual(w4090["effective_capacity_mb"], 20870)

        ring = doc["ring"]
        self.assertEqual(ring["layers"], 24)
        self.assertEqual(ring["wire_bytes_per_token_per_layer"], 3584)
        self.assertEqual(ring["bytes_per_token_per_layer_kv"], 512)
        self.assertEqual(ring["gqa_expansion"], 7)
        self.assertAlmostEqual(ring["effective_bandwidth_kbytes_per_s"], 145.438, places=3)
        self.assertAlmostEqual(ring["prefill_compute_ms"], 50.0, places=3)
        self.assertEqual(ring["compute_samples"], 3)
        self.assertIsNone(ring["decode_compute_ms"])
        self.assertEqual(ring["bandwidth_sample_n"], 186)

        cap = doc["capacity"]
        self.assertEqual(cap["bytes_per_token"], 12288)
        self.assertEqual(cap["reserve_mb"], 1536)
        self.assertEqual(cap["layers"], 24)
        self.assertEqual(cap["bytes_per_token_per_layer"], 512)
        self.assertIn("capacity_geometry", cap["geometry_source"])

        # 3 (005) + 2 (009) + 1 (006) unique source files with sha256
        self.assertEqual(len(doc["sources"]), 6)
        for entry in doc["sources"]:
            self.assertFalse(os.path.isabs(entry["path"]))
            self.assertEqual(len(entry["sha256"]), 64)

    def test_missing_raw_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = calibrate(tmp)
        self.assertEqual(doc["profiles"], {})
        self.assertIsNone(doc["ring"])
        self.assertEqual(
            sorted(item["item"] for item in doc["skipped"]),
            ["005_cp1_profiles", "006_ring_params", "009_single_white4090_profile"],
        )
        # capacity geometry constants come from code, not raw
        self.assertEqual(doc["capacity"]["bytes_per_token"], 12288)
        self.assertEqual(doc["capacity"]["reserve_mb"], 1536)

    def test_incomplete_domain_map_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_fixture(tmp)
            log_path = os.path.join(
                tmp,
                "reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log",
            )
            _write_text(
                log_path,
                "standalone request 1 domain 0\nstandalone request 2 domain 0\n",
            )
            doc = calibrate(tmp)
        items = [item["item"] for item in doc["skipped"]]
        self.assertIn("005_cp1_domain_map", items)
        self.assertNotIn("mac-mps", doc["profiles"])
        self.assertNotIn("laptop-4060", doc["profiles"])
        # the 009 profile is independent and still produced
        self.assertIn("white-4090", doc["profiles"])

    def test_write_calibration(self):
        doc = {"schema": CALIBRATION_SCHEMA_VERSION, "value": 1}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nested/dir/cal.json")
            written = write_calibration(doc, out)
            self.assertEqual(written, out)
            with open(out, "r", encoding="utf-8") as fh:
                text = fh.read()
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(json.loads(text), doc)

    def test_cli_calibrate_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_fixture(tmp)
            out = os.path.join(tmp, "out/calibration.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["calibrate", "--repo-root", tmp, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["schema"], CALIBRATION_SCHEMA_VERSION)
            self.assertIn("mac-mps", doc["profiles"])
            self.assertIn("wrote", buf.getvalue())

    def test_cli_calibrate_missing_raw_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "calibration.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["calibrate", "--repo-root", tmp, "--out", out])
            self.assertEqual(rc, 0)
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["profiles"], {})
            self.assertEqual(len(doc["skipped"]), 3)


# ---------------------------------------------------------------------------
# Smoke test against real measured raw (skipped on clean checkouts)
# ---------------------------------------------------------------------------


REAL_RAW = [
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/cp1_events.jsonl",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log",
    REPO_ROOT / "reports/005-e2-dispatch-comparison/raw/cp1_workers_before.json",
    REPO_ROOT / "reports/009-e5-homogeneous-baseline/raw/e5_single_events.jsonl",
    REPO_ROOT / "reports/009-e5-homogeneous-baseline/raw/e5_single_workers.json",
    REPO_ROOT / "reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.json",
]


@unittest.skipUnless(
    all(p.is_file() for p in REAL_RAW),
    "measured raw is git-ignored and not present in this checkout",
)
class TestRealRawCalibration(unittest.TestCase):
    def test_real_raw(self):
        doc = calibrate(str(REPO_ROOT))
        self.assertEqual(doc["schema"], CALIBRATION_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(doc["warnings"], [])
        self.assertEqual(
            sorted(doc["profiles"]),
            ["laptop-4060", "mac-mps", "white-4090"],
        )

        mps = doc["profiles"]["mac-mps"]
        self.assertEqual(mps["fit"], "least_squares")
        self.assertEqual(mps["n"], 3)
        self.assertAlmostEqual(mps["ms_per_token"], 8.274658, places=3)
        self.assertAlmostEqual(mps["intercept_ms"], 475.1447, places=1)
        self.assertAlmostEqual(mps["decode_ms_per_step"], 387.0, places=1)
        self.assertEqual(mps["capacity_mb"], 8192)

        lap = doc["profiles"]["laptop-4060"]
        self.assertEqual(lap["fit"], "origin_single_point")
        self.assertEqual(lap["n"], 1)
        self.assertAlmostEqual(lap["ms_per_token"], 37.763158, places=3)
        self.assertEqual(lap["intercept_ms"], 0.0)
        self.assertAlmostEqual(lap["decode_ms_per_step"], 972.0, places=1)
        self.assertEqual(lap["capacity_mb"], 6485)

        w4090 = doc["profiles"]["white-4090"]
        self.assertEqual(w4090["fit"], "least_squares")
        self.assertEqual(w4090["n"], 4)
        self.assertAlmostEqual(w4090["decode_ms_per_step"], 13.0, places=1)
        self.assertGreater(w4090["ms_per_token"], 1.0)
        self.assertLess(w4090["ms_per_token"], 2.0)
        self.assertEqual(w4090["capacity_mb"], 22406)

        ring = doc["ring"]
        self.assertEqual(ring["layers"], 24)
        self.assertEqual(ring["wire_bytes_per_token_per_layer"], 3584)
        self.assertAlmostEqual(
            ring["effective_bandwidth_kbytes_per_s"], 145.438, places=3
        )
        self.assertAlmostEqual(ring["prefill_compute_ms"], 57.515, places=3)
        self.assertEqual(ring["compute_samples"], 8)
        self.assertIsNone(ring["decode_compute_ms"])

        self.assertEqual(doc["capacity"]["bytes_per_token"], 12288)
        self.assertEqual(doc["capacity"]["reserve_mb"], 1536)
        self.assertEqual(len(doc["sources"]), 6)


if __name__ == "__main__":
    unittest.main()
