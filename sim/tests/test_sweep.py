"""Unit tests for E7 policy-space sweep (010, FR-1004)."""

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

from experiments.bench.trace_gen import dump_jsonl, generate_trace
from sim import SWEEP_SCHEMA_VERSION
from sim.cli import main as cli_main
from sim.config import SimConfig, WorkerSpec
from sim.engine import simulate_with_metrics
from sim.sweep import (
    AXES,
    BASE_BANDWIDTH_KBPS,
    BASE_CAPACITY_MB,
    BASE_DISPATCH,
    BASE_HETERO,
    BASE_LONG_RATIO,
    BASE_POLICY,
    BASE_PROFILE,
    BASE_RESERVE_MB,
    BASE_SLOTS,
    BASE_WORKERS,
    DISPATCH_AXIS,
    METRIC_FIELDS,
    NOTES,
    POLICY_AXIS,
    POLICY_TABLE_DISPATCH,
    build_workers,
    metrics_subset,
    run_scenario,
    sweep,
    trace_config,
    trace_sha256,
    write_sweep,
)

CALIBRATION = {
    "schema": "e7-calibration-v0",
    "profiles": {
        "white-4090": {
            "intercept_ms": 15.0,
            "ms_per_token": 1.5,
            "decode_ms_per_step": 13.0,
        }
    },
    "ring": {
        "layers": 24,
        "wire_bytes_per_token_per_layer": 3584,
        "effective_bandwidth_kbytes_per_s": 145.438,
        "prefill_compute_ms": 50.0,
        "decode_compute_ms": None,
    },
    "capacity": {
        "bytes_per_token": 12288,
        "bytes_per_token_per_layer": 512,
        "reserve_mb": 1536,
        "layers": 24,
    },
}

BASE_TRACE_SHA256 = "5107820a2abff78c7ced8f6f426ae6a995aafc49af8b33e2be05c209c8d38249"


def _write_calibration(root: str, calibration=None) -> None:
    if calibration is None:
        calibration = CALIBRATION
    path = os.path.join(root, "reports/010-e7-simulator/raw/sim_calibration.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(calibration, fh)
        fh.write("\n")


def _points_for(doc, axis, value, dispatch):
    return [
        p
        for p in doc["points"]
        if p["axis"] == axis
        and p["value"] == value
        and p["dispatch"] == dispatch
    ]


# ---------------------------------------------------------------------------
# Trace config / sha / workers
# ---------------------------------------------------------------------------


class TestTraceConfig(unittest.TestCase):
    def test_base_trace_config(self):
        cfg = trace_config()
        self.assertEqual(cfg.seed, 101)
        self.assertEqual(cfg.num_requests, 64)
        self.assertEqual(cfg.long_ratio, 0.25)
        self.assertEqual(tuple(cfg.short_prompt_tokens), (32, 64))
        self.assertEqual(tuple(cfg.long_prompt_tokens), (2048, 8192))
        self.assertEqual(tuple(cfg.short_output_tokens), (2, 4))
        self.assertEqual(tuple(cfg.long_output_tokens), (4, 8))
        self.assertEqual(cfg.arrival_rate_per_s, 0.5)
        self.assertEqual(cfg.start_ms, 0)
        self.assertEqual(cfg.long_slo_ttft_ms, 5000)
        self.assertEqual(cfg.long_slo_tpot_ms, 200)

    def test_override_long_ratio_keeps_seed(self):
        cfg = trace_config(0.5)
        self.assertEqual(cfg.long_ratio, 0.5)
        self.assertEqual(cfg.seed, 101)
        self.assertEqual(cfg.num_requests, 64)

    def test_generate_trace_deterministic_and_ratio(self):
        first = generate_trace(trace_config())
        second = generate_trace(trace_config())
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        long_count = sum(1 for rec in first if rec["kind"] == "long")
        self.assertGreater(long_count, 0)
        self.assertLess(long_count, 64)
        for rec in first:
            if rec["kind"] == "long":
                self.assertEqual(rec.get("slo_ttft_ms"), 5000)
                self.assertEqual(rec.get("slo_tpot_ms"), 200)
            else:
                self.assertNotIn("slo_ttft_ms", rec)
                self.assertNotIn("slo_tpot_ms", rec)

        all_short = generate_trace(trace_config(0.0))
        self.assertTrue(all(rec["kind"] == "short" for rec in all_short))
        all_long = generate_trace(trace_config(1.0))
        self.assertTrue(all(rec["kind"] == "long" for rec in all_long))

    def test_trace_sha256(self):
        trace = generate_trace(trace_config())
        digest = trace_sha256(trace)
        self.assertEqual(len(digest), 64)
        expected = hashlib.sha256(dump_jsonl(trace).encode("utf-8")).hexdigest()
        self.assertEqual(digest, expected)
        self.assertEqual(digest, trace_sha256(generate_trace(trace_config())))
        self.assertEqual(digest, BASE_TRACE_SHA256)
        other = trace_sha256(generate_trace(trace_config(0.0)))
        self.assertNotEqual(digest, other)


class TestBuildWorkers(unittest.TestCase):
    def test_homogeneous_workers(self):
        workers = build_workers(4, 1.0)
        self.assertEqual(len(workers), 4)
        for worker in workers:
            self.assertEqual(worker.profile, BASE_PROFILE)
            self.assertEqual(worker.capacity_mb, BASE_CAPACITY_MB)
            self.assertEqual(worker.reserve_mb, BASE_RESERVE_MB)
            self.assertEqual(worker.speed_scale, 1.0)

    def test_hetero_last_worker_is_slow(self):
        workers = build_workers(4, 8.0)
        self.assertEqual([w.speed_scale for w in workers], [1.0, 1.0, 1.0, 8.0])

    def test_single_worker_and_invalid(self):
        self.assertEqual([w.speed_scale for w in build_workers(1, 1.0)], [1.0])
        self.assertEqual([w.speed_scale for w in build_workers(1, 4.0)], [4.0])
        with self.assertRaises(ValueError):
            build_workers(0, 1.0)


# ---------------------------------------------------------------------------
# metrics_subset / run_scenario
# ---------------------------------------------------------------------------


class TestMetricsSubset(unittest.TestCase):
    def test_extracts_fields(self):
        metrics = {
            "window_ms": 1000.0,
            "throughput": {"goodput_per_s": 0.5, "slo_met": 12},
            "latency": {
                "ttft_ms": {"p50": 10.0, "p99": 20.0},
                "tpot_ms": {"p50": 5.0},
            },
            "counts": {
                "finished": 64,
                "rejected": 1,
                "long_acceptance_rate": 0.75,
            },
        }
        subset = metrics_subset(metrics)
        self.assertEqual(sorted(subset), sorted(METRIC_FIELDS))
        self.assertEqual(subset["window_ms"], 1000.0)
        self.assertEqual(subset["goodput_per_s"], 0.5)
        self.assertEqual(subset["slo_met"], 12)
        self.assertEqual(subset["ttft_p50_ms"], 10.0)
        self.assertEqual(subset["ttft_p99_ms"], 20.0)
        self.assertEqual(subset["tpot_p50_ms"], 5.0)
        self.assertEqual(subset["completed"], 64)
        self.assertEqual(subset["rejected"], 1)
        self.assertEqual(subset["long_acceptance"], 0.75)

    def test_none_safe(self):
        subset = metrics_subset({})
        self.assertEqual(sorted(subset), sorted(METRIC_FIELDS))
        for key in METRIC_FIELDS:
            self.assertIsNone(subset[key])


class TestRunScenario(unittest.TestCase):
    def test_matches_direct_engine(self):
        trace = generate_trace(trace_config())
        scenarios = [
            (2, 1.0, 1500.0, 1, "fcfs", "adaptive"),
            (4, 8.0, 1500.0, 1, "capacity-greedy", "cp1"),
            (4, 1.0, 500.0, 2, "slo-aware", "ring"),
        ]
        for n_workers, hetero, bandwidth, slots, policy, dispatch in scenarios:
            got = run_scenario(
                trace,
                CALIBRATION,
                n_workers=n_workers,
                hetero_ratio=hetero,
                bandwidth=bandwidth,
                slots=slots,
                policy=policy,
                dispatch=dispatch,
            )
            cfg = SimConfig(
                workers=build_workers(n_workers, hetero),
                dispatch_mode=dispatch,
                policy=policy,
                slots_per_worker=slots,
                bandwidth_kbytes_per_s=bandwidth,
            )
            cfg.validate()
            direct = simulate_with_metrics(trace, cfg, CALIBRATION)
            self.assertEqual(got, metrics_subset(direct["metrics"]))

    def test_invalid_profile_raises(self):
        trace = generate_trace(trace_config())
        with self.assertRaises(ValueError):
            run_scenario(trace, {"profiles": {}, "ring": CALIBRATION["ring"]})


# ---------------------------------------------------------------------------
# sweep() end-to-end on synthetic calibration fixture
# ---------------------------------------------------------------------------


class TestSweep(unittest.TestCase):
    def test_full_sweep_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            doc = sweep(tmp)

        self.assertEqual(doc["schema"], SWEEP_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(doc["notes"], NOTES)
        self.assertEqual(doc["axes"], {name: list(values) for name, values in AXES})
        self.assertEqual(doc["dispatch_axis"], list(DISPATCH_AXIS))
        self.assertEqual(doc["trace_sha256"], BASE_TRACE_SHA256)
        self.assertEqual(doc["calibration"]["path"], "reports/010-e7-simulator/raw/sim_calibration.json")
        self.assertEqual(len(doc["calibration"]["sha256"]), 64)
        self.assertEqual(doc["calibration"]["schema"], "e7-calibration-v0")

        base = doc["base"]
        self.assertEqual(base["profile"], BASE_PROFILE)
        self.assertEqual(base["capacity_mb"], BASE_CAPACITY_MB)
        self.assertEqual(base["reserve_mb"], BASE_RESERVE_MB)
        self.assertEqual(base["workers"], BASE_WORKERS)
        self.assertEqual(base["hetero_ratio"], BASE_HETERO)
        self.assertEqual(base["bandwidth_kbytes_per_s"], BASE_BANDWIDTH_KBPS)
        self.assertEqual(base["long_ratio"], BASE_LONG_RATIO)
        self.assertEqual(base["slots_per_worker"], BASE_SLOTS)
        self.assertEqual(base["policy"], BASE_POLICY)
        self.assertEqual(base["dispatch"], BASE_DISPATCH)
        self.assertEqual(base["trace_sha256"], BASE_TRACE_SHA256)
        self.assertEqual(base["trace"]["seed"], 101)
        self.assertEqual(base["trace"]["num_requests"], 64)

        self.assertEqual(len(doc["points"]), 66)
        self.assertEqual(len(doc["policy_table"]), 6)
        counts = {}
        for point in doc["points"]:
            counts[point["axis"]] = counts.get(point["axis"], 0) + 1
            self.assertEqual(
                sorted(point),
                ["axis", "dispatch", "metrics", "params", "policy", "value"],
            )
            self.assertEqual(point["policy"], "fcfs")
            self.assertEqual(sorted(point["metrics"]), sorted(METRIC_FIELDS))
            self.assertEqual(
                sorted(point["params"]),
                [
                    "bandwidth_kbytes_per_s",
                    "dispatch",
                    "hetero_ratio",
                    "long_ratio",
                    "policy",
                    "slots_per_worker",
                    "trace_sha256",
                    "workers",
                ],
            )
        self.assertEqual(
            counts,
            {"workers": 12, "hetero": 12, "bandwidth": 18, "long_ratio": 15, "quota": 9},
        )
        axis_order = [p["axis"] for p in doc["points"]]
        self.assertEqual(
            axis_order,
            ["workers"] * 12
            + ["hetero"] * 12
            + ["bandwidth"] * 18
            + ["long_ratio"] * 15
            + ["quota"] * 9,
        )
        dispatch_order = [p["dispatch"] for p in doc["points"][:3]]
        self.assertEqual(dispatch_order, list(DISPATCH_AXIS))

    def test_axis_values_recorded_in_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            doc = sweep(tmp)

        workers_axis = [p for p in doc["points"] if p["axis"] == "workers"]
        self.assertEqual(
            [p["value"] for p in workers_axis],
            [1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8],
        )
        for point in workers_axis:
            self.assertEqual(point["params"]["workers"], point["value"])
            self.assertEqual(point["params"]["hetero_ratio"], BASE_HETERO)
            self.assertEqual(point["params"]["bandwidth_kbytes_per_s"], BASE_BANDWIDTH_KBPS)
            self.assertEqual(point["params"]["long_ratio"], BASE_LONG_RATIO)
            self.assertEqual(point["params"]["slots_per_worker"], BASE_SLOTS)
            self.assertEqual(point["params"]["trace_sha256"], BASE_TRACE_SHA256)

        hetero_axis = [p for p in doc["points"] if p["axis"] == "hetero"]
        self.assertEqual([p["value"] for p in hetero_axis], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 8.0, 8.0, 8.0])
        for point in hetero_axis:
            self.assertEqual(point["params"]["hetero_ratio"], point["value"])
            self.assertEqual(point["params"]["workers"], BASE_WORKERS)

        bandwidth_axis = [p for p in doc["points"] if p["axis"] == "bandwidth"]
        self.assertEqual(
            [p["value"] for p in bandwidth_axis[::3]],
            [50.0, 145.438, 500.0, 1500.0, 5000.0, 50000.0],
        )
        for point in bandwidth_axis:
            self.assertEqual(point["params"]["bandwidth_kbytes_per_s"], point["value"])

        quota_axis = [p for p in doc["points"] if p["axis"] == "quota"]
        self.assertEqual([p["value"] for p in quota_axis], [1, 1, 1, 2, 2, 2, 4, 4, 4])
        for point in quota_axis:
            self.assertEqual(point["params"]["slots_per_worker"], point["value"])

        long_ratio_axis = [p for p in doc["points"] if p["axis"] == "long_ratio"]
        self.assertEqual(
            [p["value"] for p in long_ratio_axis[::3]],
            [0.0, 0.25, 0.5, 0.75, 1.0],
        )
        sha_by_ratio = {}
        for point in long_ratio_axis:
            ratio = point["value"]
            self.assertEqual(point["params"]["long_ratio"], ratio)
            sha = point["params"]["trace_sha256"]
            self.assertEqual(len(sha), 64)
            if ratio in sha_by_ratio:
                self.assertEqual(sha_by_ratio[ratio], sha)
            else:
                sha_by_ratio[ratio] = sha
        self.assertEqual(sha_by_ratio[0.25], BASE_TRACE_SHA256)
        self.assertNotEqual(sha_by_ratio[0.0], BASE_TRACE_SHA256)
        self.assertEqual(len(set(sha_by_ratio.values())), 5)
        # long_ratio 0.0 has no long requests -> long_acceptance is null
        for point in long_ratio_axis:
            if point["value"] == 0.0:
                self.assertIsNone(point["metrics"]["long_acceptance"])
            else:
                self.assertIsNotNone(point["metrics"]["long_acceptance"])

    def test_baseline_points_identical_across_axes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            doc = sweep(tmp)

        baseline_coords = (
            ("workers", 4),
            ("hetero", 1.0),
            ("bandwidth", 1500.0),
            ("long_ratio", 0.25),
            ("quota", 1),
        )
        for dispatch in DISPATCH_AXIS:
            found = []
            for axis, value in baseline_coords:
                matches = _points_for(doc, axis, value, dispatch)
                self.assertEqual(len(matches), 1)
                found.append(matches[0])
            first = found[0]
            self.assertEqual(first["params"]["workers"], BASE_WORKERS)
            self.assertEqual(first["params"]["hetero_ratio"], BASE_HETERO)
            self.assertEqual(first["params"]["bandwidth_kbytes_per_s"], BASE_BANDWIDTH_KBPS)
            self.assertEqual(first["params"]["long_ratio"], BASE_LONG_RATIO)
            self.assertEqual(first["params"]["slots_per_worker"], BASE_SLOTS)
            for other in found[1:]:
                self.assertEqual(other["params"], first["params"])
                self.assertEqual(other["metrics"], first["metrics"])

    def test_policy_table_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            doc = sweep(tmp)

        table = doc["policy_table"]
        self.assertEqual(len(table), 6)
        got = [(row["dispatch"], row["policy"]) for row in table]
        expected = [
            (dispatch, policy)
            for dispatch in POLICY_TABLE_DISPATCH
            for policy in POLICY_AXIS
        ]
        self.assertEqual(got, expected)
        for row in table:
            self.assertEqual(sorted(row), ["dispatch", "metrics", "params", "policy"])
            self.assertEqual(row["params"]["policy"], row["policy"])
            self.assertEqual(row["params"]["dispatch"], row["dispatch"])
            self.assertEqual(row["params"]["workers"], BASE_WORKERS)
            self.assertEqual(row["params"]["bandwidth_kbytes_per_s"], BASE_BANDWIDTH_KBPS)
            self.assertEqual(row["params"]["long_ratio"], BASE_LONG_RATIO)
            self.assertEqual(row["params"]["slots_per_worker"], BASE_SLOTS)
            self.assertEqual(row["params"]["trace_sha256"], BASE_TRACE_SHA256)
            self.assertEqual(sorted(row["metrics"]), sorted(METRIC_FIELDS))

    def test_point_matches_direct_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            doc = sweep(tmp)

        picks = [
            ("workers", 2, "ring"),
            ("hetero", 8.0, "cp1"),
            ("quota", 4, "ring"),
            ("long_ratio", 0.5, "cp1"),
            ("bandwidth", 500.0, "ring"),
            ("long_ratio", 1.0, "adaptive"),
        ]
        for axis, value, dispatch in picks:
            point = _points_for(doc, axis, value, dispatch)[0]
            params = point["params"]
            trace = generate_trace(trace_config(params["long_ratio"]))
            cfg = SimConfig(
                workers=build_workers(params["workers"], params["hetero_ratio"]),
                dispatch_mode=params["dispatch"],
                policy=params["policy"],
                slots_per_worker=params["slots_per_worker"],
                bandwidth_kbytes_per_s=params["bandwidth_kbytes_per_s"],
            )
            cfg.validate()
            direct = simulate_with_metrics(trace, cfg, CALIBRATION)
            self.assertEqual(point["metrics"], metrics_subset(direct["metrics"]))

        row = next(
            r
            for r in doc["policy_table"]
            if r["policy"] == "slo-aware" and r["dispatch"] == "adaptive"
        )
        trace = generate_trace(trace_config(BASE_LONG_RATIO))
        cfg = SimConfig(
            workers=build_workers(BASE_WORKERS, BASE_HETERO),
            dispatch_mode="adaptive",
            policy="slo-aware",
            slots_per_worker=BASE_SLOTS,
            bandwidth_kbytes_per_s=BASE_BANDWIDTH_KBPS,
        )
        cfg.validate()
        direct = simulate_with_metrics(trace, cfg, CALIBRATION)
        self.assertEqual(row["metrics"], metrics_subset(direct["metrics"]))

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            first = sweep(tmp)
            second = sweep(tmp)
        self.assertEqual(first["points"], second["points"])
        self.assertEqual(first["policy_table"], second["policy_table"])
        self.assertEqual(first["trace_sha256"], second["trace_sha256"])
        self.assertEqual(first["base"], second["base"])
        self.assertEqual(first["axes"], second["axes"])

    def test_missing_calibration_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = sweep(tmp)
        self.assertEqual(doc["schema"], SWEEP_SCHEMA_VERSION)
        self.assertEqual(doc["points"], [])
        self.assertEqual(doc["policy_table"], [])
        self.assertEqual(
            doc["skipped"],
            [{"item": "calibration", "reason": "raw/sim_calibration.json not found"}],
        )
        self.assertEqual(doc["trace_sha256"], BASE_TRACE_SHA256)
        self.assertEqual(doc["base"]["workers"], BASE_WORKERS)
        self.assertEqual(doc["notes"], NOTES)

    def test_missing_profile_skipped(self):
        calibration = json.loads(json.dumps(CALIBRATION))
        calibration["profiles"] = {}
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp, calibration)
            doc = sweep(tmp)
        self.assertEqual(doc["points"], [])
        self.assertEqual(doc["policy_table"], [])
        self.assertEqual(len(doc["skipped"]), 1)
        self.assertEqual(doc["skipped"][0]["item"], "sweep")
        self.assertIn("simulation failed", doc["skipped"][0]["reason"])
        self.assertIn("white-4090", doc["skipped"][0]["reason"])

    def test_missing_ring_skipped(self):
        calibration = json.loads(json.dumps(CALIBRATION))
        calibration.pop("ring")
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp, calibration)
            doc = sweep(tmp)
        self.assertEqual(doc["points"], [])
        self.assertEqual(doc["policy_table"], [])
        self.assertEqual(len(doc["skipped"]), 1)
        self.assertEqual(doc["skipped"][0]["item"], "sweep")
        self.assertIn("simulation failed", doc["skipped"][0]["reason"])
        self.assertIn("ring", doc["skipped"][0]["reason"])


# ---------------------------------------------------------------------------
# write_sweep / CLI
# ---------------------------------------------------------------------------


class TestWriteSweep(unittest.TestCase):
    def test_write_nested_sorted_newline(self):
        doc = {"schema": SWEEP_SCHEMA_VERSION, "points": [], "b": 1, "a": 2}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nested/dir/sim_sweep.json")
            written = write_sweep(doc, out)
            self.assertEqual(written, out)
            with open(out, "r", encoding="utf-8") as fh:
                text = fh.read()
        self.assertTrue(text.endswith("\n"))
        self.assertLess(text.index('"a"'), text.index('"b"'))
        self.assertEqual(json.loads(text), doc)


class TestSweepCli(unittest.TestCase):
    def test_cli_sweep_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            out = os.path.join(tmp, "out/sweep.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["sweep", "--repo-root", tmp, "--out", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            stdout = buf.getvalue()
        self.assertEqual(doc["schema"], SWEEP_SCHEMA_VERSION)
        self.assertEqual(len(doc["points"]), 66)
        self.assertEqual(len(doc["policy_table"]), 6)
        self.assertIn(
            "sweep: schema=e7-sweep-v0 points=66 policy_table=6 skipped=0", stdout
        )
        self.assertIn(
            "points per axis: workers=12, hetero=12, bandwidth=18, long_ratio=15, quota=9",
            stdout,
        )
        self.assertIn("base: workers=4 profile=white-4090", stdout)
        self.assertIn("policy fcfs", stdout)
        self.assertIn("policy slo-aware", stdout)
        self.assertIn("wrote", stdout)

    def test_cli_sweep_missing_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sweep.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["sweep", "--repo-root", tmp, "--out", out])
            self.assertEqual(rc, 0)
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            stdout = buf.getvalue()
        self.assertEqual(doc["points"], [])
        self.assertEqual(doc["skipped"][0]["item"], "calibration")
        self.assertIn(
            "sweep: schema=e7-sweep-v0 points=0 policy_table=0 skipped=1", stdout
        )
        self.assertIn("skipped calibration", stdout)
        self.assertIn("wrote", stdout)

    def test_cli_default_out_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_calibration(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["sweep", "--repo-root", tmp])
            self.assertEqual(rc, 0)
            default_out = os.path.join(
                tmp, "reports/010-e7-simulator/raw/sim_sweep.json"
            )
            self.assertTrue(os.path.isfile(default_out))
            self.assertIn(default_out, buf.getvalue())


# ---------------------------------------------------------------------------
# Smoke test against real calibration raw (skipped on clean checkouts)
# ---------------------------------------------------------------------------


REAL_CALIBRATION = REPO_ROOT / "reports/010-e7-simulator/raw/sim_calibration.json"


@unittest.skipUnless(
    REAL_CALIBRATION.is_file(),
    "calibrated raw is git-ignored and not present in this checkout",
)
class TestRealSweep(unittest.TestCase):
    def test_real_sweep(self):
        doc = sweep(str(REPO_ROOT))
        self.assertEqual(doc["schema"], SWEEP_SCHEMA_VERSION)
        self.assertEqual(doc["skipped"], [])
        self.assertEqual(len(doc["points"]), 66)
        self.assertEqual(len(doc["policy_table"]), 6)
        self.assertEqual(doc["trace_sha256"], BASE_TRACE_SHA256)
        for point in doc["points"]:
            self.assertEqual(point["metrics"]["completed"], 64)
            self.assertEqual(point["metrics"]["rejected"], 0)
        for row in doc["policy_table"]:
            self.assertEqual(row["metrics"]["completed"], 64)
            self.assertEqual(row["metrics"]["rejected"], 0)
        # model-level sanity: at base bw=1500 kB/s ring is far slower than cp1
        cp1 = _points_for(doc, "workers", 4, "cp1")[0]["metrics"]
        ring = _points_for(doc, "workers", 4, "ring")[0]["metrics"]
        self.assertGreater(ring["ttft_p50_ms"], cp1["ttft_p50_ms"])
        # ring with k=1 has zero modelled decode step time
        degenerate = _points_for(doc, "workers", 1, "ring")[0]["metrics"]
        self.assertEqual(degenerate["tpot_p50_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
