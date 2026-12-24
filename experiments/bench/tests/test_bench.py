"""Unit tests for bench harness v0 (002-bench-harness-v0, FR-201..206)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench import METRICS_VERSION, SCHEMA_VERSION
from experiments.bench.metrics import aggregate, percentile
from experiments.bench.report import (
    build_artifacts,
    render_markdown,
    sha256_file,
    write_report,
)
from experiments.bench.schema import (
    EVENT_TYPES,
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    EventValidationError,
    events_to_jsonl,
    load_events,
    make_event,
    validate_event,
    write_events,
)
from experiments.bench.synth import synthesize_events
from experiments.bench.trace_gen import (
    TraceConfig,
    config_to_dict,
    dump_jsonl,
    generate_trace,
    load_trace,
    write_trace,
)


def _ev(rid, event, ts_ms, **payload):
    return make_event(rid, event, ts_ms, **payload)


def _write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")


SAMPLE_TRACE = [
    {
        "request_id": "r1",
        "arrival_ms": 0,
        "kind": "short",
        "prompt_tokens": 100,
        "max_output_tokens": 10,
    },
    {
        "request_id": "r2",
        "arrival_ms": 1000,
        "kind": "long",
        "prompt_tokens": 4096,
        "max_output_tokens": 10,
        "slo_ttft_ms": 300,
        "slo_tpot_ms": 50,
    },
    {
        "request_id": "r3",
        "arrival_ms": 1200,
        "kind": "long",
        "prompt_tokens": 4096,
        "max_output_tokens": 10,
        "slo_ttft_ms": 300,
        "slo_tpot_ms": 50,
    },
    {
        "request_id": "r4",
        "arrival_ms": 1500,
        "kind": "short",
        "prompt_tokens": 100,
        "max_output_tokens": 10,
    },
]

SAMPLE_EVENTS = [
    _ev("r1", "arrival", 0, kind="short"),
    _ev("r1", "admitted", 1),
    _ev("r1", "first_token", 100),
    _ev(
        "r1",
        "finished",
        190,
        output_tokens=5,
        bytes_in=1000,
        bytes_out=2000,
        peak_mem_mb=512,
        inject_count=1,
    ),
    _ev("r2", "arrival", 1000, kind="long"),
    _ev("r2", "admitted", 1002),
    _ev("r2", "first_token", 1150),
    _ev(
        "r2",
        "finished",
        1350,
        output_tokens=5,
        bytes_in=2000,
        bytes_out=800,
        peak_mem_mb=1024,
        inject_count=2,
    ),
    _ev("r3", "arrival", 1200, kind="long"),
    _ev("r3", "rejected", 1210, reason="capacity"),
    _ev("r4", "arrival", 1500, kind="short"),
    _ev("r4", "error", 1520, error="boom"),
]


class TraceGenTest(unittest.TestCase):
    def test_deterministic_bytes(self):
        cfg = TraceConfig(seed=7, num_requests=50, long_ratio=0.3)
        first = generate_trace(cfg)
        second = generate_trace(cfg)
        self.assertEqual(first, second)
        self.assertEqual(dump_jsonl(first), dump_jsonl(second))

    def test_structure_and_ranges(self):
        cfg = TraceConfig(
            seed=11,
            num_requests=200,
            long_ratio=0.25,
            short_prompt_tokens=(32, 64),
            long_prompt_tokens=(1000, 2000),
            short_output_tokens=(4, 8),
            long_output_tokens=(16, 32),
            long_slo_ttft_ms=500,
            long_slo_tpot_ms=40,
            start_ms=100,
        )
        recs = generate_trace(cfg)
        self.assertEqual(len(recs), 200)
        self.assertEqual(
            [r["request_id"] for r in recs],
            [f"r{i:05d}" for i in range(200)],
        )
        prev = 100
        for rec in recs:
            self.assertGreaterEqual(rec["arrival_ms"], prev)
            prev = rec["arrival_ms"]
            if rec["kind"] == "long":
                self.assertTrue(1000 <= rec["prompt_tokens"] <= 2000)
                self.assertTrue(16 <= rec["max_output_tokens"] <= 32)
                self.assertEqual(rec["slo_ttft_ms"], 500)
                self.assertEqual(rec["slo_tpot_ms"], 40)
            else:
                self.assertEqual(rec["kind"], "short")
                self.assertTrue(32 <= rec["prompt_tokens"] <= 64)
                self.assertTrue(4 <= rec["max_output_tokens"] <= 8)
                self.assertNotIn("slo_ttft_ms", rec)
                self.assertNotIn("slo_tpot_ms", rec)

    def test_long_ratio_statistical(self):
        recs = generate_trace(
            TraceConfig(seed=3, num_requests=4000, long_ratio=0.25)
        )
        longs = sum(1 for r in recs if r["kind"] == "long")
        self.assertGreaterEqual(longs, 840)
        self.assertLessEqual(longs, 1160)

    def test_default_trace_has_no_slo_keys(self):
        recs = generate_trace(TraceConfig(seed=1, num_requests=20))
        for rec in recs:
            self.assertNotIn("slo_ttft_ms", rec)
            self.assertNotIn("slo_tpot_ms", rec)

    def test_zero_requests(self):
        recs = generate_trace(TraceConfig(num_requests=0))
        self.assertEqual(recs, [])
        self.assertEqual(dump_jsonl([]), "")

    def test_write_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "a.jsonl")
            p2 = os.path.join(tmp, "b.jsonl")
            cfg = TraceConfig(seed=21, num_requests=30, long_ratio=0.3)
            recs1 = write_trace(p1, cfg)
            recs2 = write_trace(p2, cfg)
            self.assertEqual(recs1, recs2)
            self.assertEqual(recs1, generate_trace(cfg))
            self.assertEqual(Path(p1).read_bytes(), Path(p2).read_bytes())
            self.assertTrue(Path(p1).read_bytes().endswith(b"\n"))
            self.assertEqual(load_trace(p1), recs1)

    def test_invalid_configs_rejected(self):
        bad = [
            {"num_requests": -1},
            {"long_ratio": -0.1},
            {"long_ratio": 1.1},
            {"arrival_rate_per_s": 0},
            {"start_ms": -1},
            {"short_prompt_tokens": (0, 10)},
            {"long_prompt_tokens": (100, 50)},
            {"short_output_tokens": (1.0, 2)},
            {"long_slo_ttft_ms": 0},
            {"long_slo_tpot_ms": -5},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TraceConfig(**kwargs).validate()
                with self.assertRaises(ValueError):
                    generate_trace(TraceConfig(**kwargs))

    def test_load_trace_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "trace.jsonl")
            _write_text(p, "not json\n")
            with self.assertRaises(ValueError) as ctx:
                load_trace(p)
            self.assertIn("invalid JSON", str(ctx.exception))

            _write_text(
                p,
                '{"request_id":"r1","arrival_ms":0,"kind":"short",'
                '"prompt_tokens":5}\n',
            )
            with self.assertRaises(ValueError) as ctx:
                load_trace(p)
            self.assertIn("max_output_tokens", str(ctx.exception))

            _write_text(
                p,
                '{"request_id":"r1","arrival_ms":0,"kind":"medium",'
                '"prompt_tokens":5,"max_output_tokens":2}\n',
            )
            with self.assertRaises(ValueError):
                load_trace(p)

            _write_text(p, "[1, 2]\n")
            with self.assertRaises(ValueError):
                load_trace(p)

    def test_config_to_dict(self):
        cfg = TraceConfig(seed=2, short_prompt_tokens=(1, 2))
        d = config_to_dict(cfg)
        self.assertEqual(d["seed"], 2)
        self.assertEqual(d["short_prompt_tokens"], [1, 2])
        self.assertIsInstance(d["short_prompt_tokens"], list)
        self.assertIsNone(d["long_slo_ttft_ms"])


class SchemaTest(unittest.TestCase):
    def test_all_event_types_valid(self):
        for event_type in EVENT_TYPES:
            with self.subTest(event_type=event_type):
                ev = _ev("r1", event_type, 5)
                self.assertEqual(validate_event(ev)["event"], event_type)

    def test_optional_field_sample_coverage(self):
        samples = {
            "kind": "long",
            "domain": "mac-mps:0",
            "tokens": 5,
            "prompt_tokens": 6,
            "output_tokens": 7,
            "bytes_in": 1.5,
            "bytes_out": 2,
            "peak_mem_mb": 3.5,
            "inject_count": 1,
            "error": "boom",
            "reason": "capacity",
        }
        self.assertEqual(set(samples), set(OPTIONAL_FIELDS))
        for field_name, value in samples.items():
            with self.subTest(field=field_name):
                ev = make_event("r1", "finished", 10, **{field_name: value})
                self.assertEqual(ev[field_name], value)
                validate_event(ev)

    def test_optional_none_omitted(self):
        ev = make_event("r1", "arrival", 0, tokens=None, domain=None)
        self.assertNotIn("tokens", ev)
        self.assertNotIn("domain", ev)

    def test_missing_required_fields(self):
        base = make_event("r1", "arrival", 0)
        for field_name in REQUIRED_FIELDS:
            with self.subTest(field=field_name):
                bad = dict(base)
                bad.pop(field_name)
                with self.assertRaises(EventValidationError):
                    validate_event(bad)

    def test_invalid_events_rejected(self):
        base = make_event("r1", "finished", 10)
        variants = [
            dict(base, v="bench-event-v0"),
            dict(base, event="weird"),
            dict(base, bogus="x"),
            dict(base, ts_ms=-1),
            dict(base, ts_ms="10"),
            dict(base, ts_ms=True),
            dict(base, request_id=""),
            dict(base, request_id=7),
            dict(base, kind="medium"),
            dict(base, domain=3),
            dict(base, error=5),
            dict(base, reason=None),
            dict(base, output_tokens=-1),
            dict(base, output_tokens=1.5),
            dict(base, output_tokens=True),
            dict(base, bytes_in="10"),
            dict(base, bytes_in=-0.5),
            dict(base, peak_mem_mb=False),
            dict(base, inject_count=-1),
            dict(base, tokens=-2),
        ]
        for bad in variants:
            with self.subTest(bad=bad):
                with self.assertRaises(EventValidationError):
                    validate_event(bad)
        for bad in (None, [], "x"):
            with self.assertRaises(EventValidationError):
                validate_event(bad)

    def test_make_event_rejects_unknown_payload_and_bad_event(self):
        with self.assertRaises(EventValidationError):
            make_event("r1", "arrival", 0, bogus=1)
        with self.assertRaises(EventValidationError):
            make_event("r1", "weird", 0)

    def test_jsonl_roundtrip_and_determinism(self):
        events = [
            _ev("r1", "arrival", 0),
            _ev("r1", "finished", 100, output_tokens=2, peak_mem_mb=64.5),
        ]
        text = events_to_jsonl(events)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            lines[0],
            '{"event":"arrival","request_id":"r1","ts_ms":0,'
            '"v":"bench-event-v1"}',
        )
        self.assertTrue(text.endswith("\n"))
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "events.jsonl")
            validated = write_events(p, events)
            self.assertEqual(validated, events)
            self.assertEqual(load_events(p), events)
            self.assertEqual(Path(p).read_text(encoding="utf-8"), text)

    def test_load_events_error_reports_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "events.jsonl")
            _write_text(p, "{bad json}\n")
            with self.assertRaises(EventValidationError) as ctx:
                load_events(p)
            self.assertIn(":1:", str(ctx.exception))

            good = (
                '{"event":"arrival","request_id":"r1","ts_ms":0,'
                '"v":"bench-event-v1"}\n'
            )
            bad_ev = (
                '{"event":"bogus","request_id":"r1","ts_ms":1,'
                '"v":"bench-event-v1"}\n'
            )
            _write_text(p, good + bad_ev)
            with self.assertRaises(EventValidationError) as ctx:
                load_events(p)
            self.assertIn(":2:", str(ctx.exception))


class MetricsTest(unittest.TestCase):
    def _trace(self, rid, arrival_ms, kind="short", **extra):
        rec = {
            "request_id": rid,
            "arrival_ms": arrival_ms,
            "kind": kind,
            "prompt_tokens": 10,
            "max_output_tokens": 8,
        }
        rec.update(extra)
        return rec

    def test_handcrafted_sample_exact_values(self):
        m = aggregate(SAMPLE_TRACE, SAMPLE_EVENTS)
        self.assertEqual(m["schema_version"], METRICS_VERSION)
        self.assertEqual(m["event_schema_version"], SCHEMA_VERSION)
        self.assertEqual(m["window_ms"], 1520)
        self.assertEqual(
            m["counts"],
            {
                "total": 4,
                "finished": 2,
                "error": 1,
                "rejected": 1,
                "completed_rate": 0.5,
                "long_total": 2,
                "long_accepted": 1,
                "long_acceptance_rate": 0.5,
                "long_finished": 1,
                "long_completion_rate": 0.5,
            },
        )
        ttft = m["latency"]["ttft_ms"]
        self.assertEqual(ttft["count"], 2)
        self.assertAlmostEqual(ttft["mean"], 125.0)
        self.assertAlmostEqual(ttft["p50"], 125.0)
        self.assertAlmostEqual(ttft["p90"], 145.0)
        self.assertAlmostEqual(ttft["p99"], 149.5)
        tpot = m["latency"]["tpot_ms"]
        self.assertEqual(tpot["count"], 2)
        self.assertAlmostEqual(tpot["mean"], 36.25)
        self.assertAlmostEqual(tpot["p50"], 36.25)
        self.assertAlmostEqual(tpot["p90"], 47.25)
        self.assertAlmostEqual(tpot["p99"], 49.725)
        self.assertEqual(m["throughput"]["slo_met"], 2)
        self.assertEqual(m["throughput"]["slo_violated"], 0)
        self.assertAlmostEqual(m["throughput"]["goodput_per_s"], 2 / 1.52)
        self.assertEqual(m["resources"]["peak_mem_mb"], 1024.0)
        self.assertEqual(m["resources"]["bytes_in"], 3000.0)
        self.assertEqual(m["resources"]["bytes_out"], 2800.0)
        self.assertEqual(m["resources"]["inject_count"], 3)
        self.assertEqual(
            m["notes"],
            {"ttft_excluded": 2, "tpot_excluded": 2, "unmatched_events": 0},
        )

    def test_slo_violation_and_fail_closed(self):
        trace = [
            self._trace("v1", 0, "long", slo_ttft_ms=100, slo_tpot_ms=40),
            self._trace("v2", 0, "long", slo_ttft_ms=100),
            self._trace("v3", 100, "long", slo_ttft_ms=300, slo_tpot_ms=100),
            self._trace("v4", 200, "long", slo_ttft_ms=300, slo_tpot_ms=100),
        ]
        events = [
            _ev("v1", "arrival", 0),
            _ev("v1", "first_token", 150),
            _ev("v1", "finished", 350, output_tokens=5),
            _ev("v2", "arrival", 0),
            _ev("v2", "finished", 300, output_tokens=5),
            _ev("v3", "arrival", 100),
            _ev("v3", "first_token", 200),
            _ev("v3", "finished", 400, output_tokens=1),
            _ev("v4", "arrival", 200),
            _ev("v4", "first_token", 300),
            _ev("v4", "finished", 600, output_tokens=5),
        ]
        m = aggregate(trace, events)
        # v1: ttft/tpot over; v2: missing first_token -> fail closed;
        # v3: output_tokens=1 -> tpot missing -> fail closed; v4: met.
        self.assertEqual(m["throughput"]["slo_met"], 1)
        self.assertEqual(m["throughput"]["slo_violated"], 3)
        self.assertEqual(m["window_ms"], 600)
        self.assertAlmostEqual(m["throughput"]["goodput_per_s"], 1 / 0.6)
        self.assertEqual(m["latency"]["ttft_ms"]["count"], 3)
        self.assertEqual(m["latency"]["tpot_ms"]["count"], 2)
        self.assertEqual(m["counts"]["finished"], 4)
        self.assertEqual(m["counts"]["long_completion_rate"], 1.0)
        self.assertEqual(m["notes"]["ttft_excluded"], 1)
        self.assertEqual(m["notes"]["tpot_excluded"], 2)

    def test_empty_input(self):
        m = aggregate([], [])
        self.assertEqual(m["window_ms"], 1)
        self.assertEqual(m["counts"]["total"], 0)
        self.assertIsNone(m["counts"]["completed_rate"])
        self.assertIsNone(m["counts"]["long_acceptance_rate"])
        self.assertIsNone(m["counts"]["long_completion_rate"])
        self.assertEqual(m["counts"]["long_total"], 0)
        self.assertEqual(
            m["latency"]["ttft_ms"],
            {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None},
        )
        self.assertEqual(
            m["latency"]["tpot_ms"],
            {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None},
        )
        self.assertEqual(
            m["throughput"],
            {"goodput_per_s": 0.0, "slo_met": 0, "slo_violated": 0},
        )
        self.assertEqual(
            m["resources"],
            {
                "peak_mem_mb": None,
                "bytes_in": None,
                "bytes_out": None,
                "inject_count": None,
            },
        )
        self.assertEqual(
            m["notes"],
            {"ttft_excluded": 0, "tpot_excluded": 0, "unmatched_events": 0},
        )

    def test_all_error_and_single_output_token(self):
        trace = [
            self._trace("e1", 0),
            self._trace("e2", 10),
            self._trace("s1", 20),
        ]
        events = [
            _ev("e1", "arrival", 0),
            _ev("e1", "error", 5, error="x"),
            _ev("e2", "arrival", 10),
            _ev("e2", "error", 15, error="y"),
            _ev("s1", "arrival", 20),
            _ev("s1", "first_token", 30),
            _ev("s1", "finished", 40, output_tokens=1, bytes_in=7, peak_mem_mb=64),
        ]
        m = aggregate(trace, events)
        self.assertEqual(m["counts"]["total"], 3)
        self.assertEqual(m["counts"]["error"], 2)
        self.assertEqual(m["counts"]["finished"], 1)
        self.assertAlmostEqual(m["counts"]["completed_rate"], 1 / 3)
        self.assertEqual(m["latency"]["tpot_ms"]["count"], 0)
        self.assertIsNone(m["latency"]["tpot_ms"]["mean"])
        self.assertEqual(m["notes"]["tpot_excluded"], 3)
        self.assertEqual(m["latency"]["ttft_ms"]["count"], 1)
        self.assertAlmostEqual(m["latency"]["ttft_ms"]["mean"], 10.0)
        self.assertEqual(m["resources"]["peak_mem_mb"], 64.0)
        self.assertEqual(m["resources"]["bytes_in"], 7.0)
        self.assertIsNone(m["resources"]["bytes_out"])
        self.assertIsNone(m["resources"]["inject_count"])

    def test_missing_arrival_event_and_unmatched_events(self):
        trace = [self._trace("a1", 10)]
        events = [
            _ev("a1", "first_token", 110),
            _ev("a1", "finished", 150, output_tokens=2),
            _ev(
                "ghost",
                "finished",
                5000,
                output_tokens=2,
                peak_mem_mb=9999,
                bytes_in=1234,
            ),
        ]
        m = aggregate(trace, events)
        self.assertEqual(m["notes"]["unmatched_events"], 1)
        self.assertEqual(m["window_ms"], 4990)
        self.assertEqual(m["latency"]["ttft_ms"]["count"], 1)
        self.assertAlmostEqual(m["latency"]["ttft_ms"]["mean"], 100.0)
        self.assertEqual(m["latency"]["tpot_ms"]["count"], 1)
        self.assertAlmostEqual(m["latency"]["tpot_ms"]["mean"], 40.0)
        self.assertIsNone(m["resources"]["peak_mem_mb"])
        self.assertIsNone(m["resources"]["bytes_in"])
        self.assertEqual(m["counts"]["finished"], 1)

    def test_percentile_boundaries(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([5], 90), 5)
        self.assertEqual(percentile([0, 10], 50), 5)
        self.assertEqual(percentile([0, 10, 20], 50), 10)
        self.assertEqual(percentile([3, 1, 2], 0), 1)
        self.assertEqual(percentile([3, 1, 2], 100), 3)
        self.assertEqual(percentile([3, 1, 2], 50), 2)


class ReportTest(unittest.TestCase):
    def test_sha256_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.txt")
            Path(p).write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(sha256_file(p), digest)
            arts = build_artifacts([p, p])
            self.assertEqual(len(arts), 2)
            self.assertEqual(arts[0], {"path": p, "sha256": digest})

    def test_render_markdown_full(self):
        metrics = aggregate(SAMPLE_TRACE, SAMPLE_EVENTS)
        meta = {
            "generated_at": "2026-12-24T00:00:00Z",
            "commit": "abc123",
            "command": "python3 -m experiments.bench.cli aggregate",
            "model": "qwen-test",
            "hardware": "cpu-only",
            "data_source": "synthetic-fixture",
            "extra_key": "x",
            "params": {"seed": 3},
        }
        artifacts = [{"path": "/tmp/trace.jsonl", "sha256": "deadbeef"}]
        md = render_markdown(metrics, meta=meta, artifacts=artifacts)
        needles = [
            "# Bench report",
            "Metrics schema: `bench-metrics-v0`",
            "## Metadata",
            "## Metrics",
            "## Artifacts",
            "| generated_at | 2026-12-24T00:00:00Z |",
            "| commit | abc123 |",
            "| command | python3 -m experiments.bench.cli aggregate |",
            "| model | qwen-test |",
            "| hardware | cpu-only |",
            "| data_source | synthetic-fixture |",
            "| extra_key | x |",
            "| params.seed | 3 |",
            "| window_ms | 1520 |",
            "| counts.total | 4 |",
            "| counts.completed_rate | 0.500 |",
            "| counts.long_finished | 1 |",
            "| latency.ttft_ms.p50 | 125.000 |",
            "| latency.tpot_ms.p99 | 49.7",
            "| throughput.goodput_per_s | 1.316 |",
            "| resources.peak_mem_mb | 1024.000 |",
            "| notes.unmatched_events | 0 |",
            "| /tmp/trace.jsonl | deadbeef |",
        ]
        for needle in needles:
            with self.subTest(needle=needle):
                self.assertIn(needle, md)

    def test_none_values_render_as_na(self):
        md = render_markdown(aggregate([], []))
        self.assertIn("| latency.ttft_ms.mean | n/a |", md)
        self.assertIn("| throughput.goodput_per_s | 0.000 |", md)
        self.assertIn("| counts.completed_rate | n/a |", md)

    def test_write_report_json_and_md(self):
        metrics = aggregate(SAMPLE_TRACE, SAMPLE_EVENTS)
        with tempfile.TemporaryDirectory() as tmp:
            j = os.path.join(tmp, "metrics.json")
            m = os.path.join(tmp, "report.md")
            text = write_report(
                metrics,
                meta={"commit": "abc123"},
                artifacts=[{"path": "x", "sha256": "y"}],
                out_json=j,
                out_md=m,
            )
            payload = json.loads(Path(j).read_text(encoding="utf-8"))
            self.assertEqual(set(payload), {"meta", "artifacts", "metrics"})
            self.assertEqual(payload["meta"], {"commit": "abc123"})
            self.assertEqual(
                payload["artifacts"], [{"path": "x", "sha256": "y"}]
            )
            self.assertEqual(payload["metrics"], metrics)
            self.assertEqual(Path(m).read_text(encoding="utf-8"), text)
            self.assertIn("| commit | abc123 |", text)
            self.assertIn("| x | y |", text)


class CliTest(unittest.TestCase):
    def _run(self, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        return subprocess.run(
            [sys.executable, "-m", "experiments.bench.cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )

    def test_gen_trace_aggregate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            events_path = os.path.join(tmp, "events.jsonl")
            out_json = os.path.join(tmp, "out", "metrics.json")
            out_md = os.path.join(tmp, "out", "report.md")

            proc = self._run(
                "gen-trace",
                "--out",
                trace_path,
                "--seed",
                "4",
                "--num-requests",
                "6",
                "--long-ratio",
                "0.5",
                "--long-slo-ttft-ms",
                "500",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("wrote 6 requests", proc.stdout)
            trace = load_trace(trace_path)
            self.assertEqual(len(trace), 6)

            events = synthesize_events(trace, seed=9)
            write_events(events_path, events)

            proc = self._run(
                "aggregate",
                "--trace",
                trace_path,
                "--events",
                events_path,
                "--out-json",
                out_json,
                "--out-md",
                out_md,
                "--model",
                "qwen-test",
                "--hardware",
                "cpu",
                "--data-source",
                "synthetic-fixture",
                "--meta",
                "param.seed=4",
                "--meta",
                "operator=tester",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(Path(out_json).read_text(encoding="utf-8"))
            self.assertEqual(set(payload), {"meta", "artifacts", "metrics"})
            meta = payload["meta"]
            self.assertEqual(meta["model"], "qwen-test")
            self.assertEqual(meta["hardware"], "cpu")
            self.assertEqual(meta["data_source"], "synthetic-fixture")
            self.assertEqual(meta["operator"], "tester")
            self.assertEqual(meta["params"], {"seed": "4"})
            self.assertTrue(meta["generated_at"].endswith("Z"))
            self.assertTrue(meta["commit"])
            self.assertIn(" aggregate ", meta["command"])
            self.assertEqual(payload["metrics"]["counts"]["total"], 6)
            arts = payload["artifacts"]
            self.assertEqual(len(arts), 2)
            self.assertEqual(arts[0]["sha256"], sha256_file(trace_path))
            self.assertEqual(arts[1]["sha256"], sha256_file(events_path))
            md = Path(out_md).read_text(encoding="utf-8")
            self.assertIn("# Bench report", md)
            self.assertIn("| model | qwen-test |", md)
            self.assertIn("| params.seed | 4 |", md)
            self.assertIn("| counts.total | 6 |", md)
            self.assertIn(arts[0]["sha256"], md)

            proc = self._run(
                "aggregate", "--trace", trace_path, "--events", events_path
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(proc.stdout.startswith("# Bench report"))
            self.assertIn("| counts.total | 6 |", proc.stdout)

    def test_demo_is_tagged_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(
                "demo", "--out-dir", tmp, "--seed", "5", "--num-requests", "10"
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            trace_path = os.path.join(tmp, "trace.jsonl")
            events_path = os.path.join(tmp, "events.jsonl")
            metrics_path = os.path.join(tmp, "metrics.json")
            report_path = os.path.join(tmp, "report.md")
            for path in (trace_path, events_path, metrics_path, report_path):
                self.assertTrue(os.path.exists(path), path)
            self.assertEqual(len(load_trace(trace_path)), 10)
            events = load_events(events_path)
            self.assertGreater(len(events), 0)
            payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"]["counts"]["total"], 10)
            self.assertEqual(
                payload["meta"]["data_source"], "synthetic-fixture"
            )
            self.assertEqual(payload["meta"]["params"]["seed"], 5)
            self.assertEqual(payload["meta"]["params"]["synth_seed"], 5)
            for art in payload["artifacts"]:
                self.assertEqual(art["sha256"], sha256_file(art["path"]))
            md = Path(report_path).read_text(encoding="utf-8")
            self.assertIn("# Bench report", md)
            self.assertIn("| data_source | synthetic-fixture |", md)
            self.assertIn("| counts.total | 10 |", md)

    def test_gen_trace_rejects_bad_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "trace.jsonl")
            proc = self._run(
                "gen-trace", "--out", out, "--long-ratio", "2.0"
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("long_ratio", proc.stderr)
            self.assertFalse(os.path.exists(out))

    def test_aggregate_rejects_bad_meta_and_invalid_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            events_path = os.path.join(tmp, "events.jsonl")
            write_trace(trace_path, TraceConfig(seed=1, num_requests=2))
            _write_text(
                events_path,
                '{"event":"bogus","request_id":"r00000","ts_ms":0,'
                '"v":"bench-event-v1"}\n',
            )
            proc = self._run(
                "aggregate", "--trace", trace_path, "--events", events_path
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(":1:", proc.stderr)
            write_events(events_path, synthesize_events(load_trace(trace_path)))
            proc = self._run(
                "aggregate",
                "--trace",
                trace_path,
                "--events",
                events_path,
                "--meta",
                "noequals",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--meta expects key=value", proc.stderr)


if __name__ == "__main__":
    unittest.main()
