"""Unit tests for runtime event producer (005-e2-dispatch-comparison, FR-501)."""

from __future__ import annotations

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

from experiments.bench.metrics import aggregate
from experiments.bench.runtime import (
    coord_trace_to_events,
    coord_trace_to_events_with_stats,
    load_coord_trace,
    load_request_map,
)
from experiments.bench.schema import (
    EventValidationError,
    load_events,
    validate_event,
    write_events,
)
from experiments.bench.trace_gen import dump_jsonl


def _trace(rid, arrival_ms, kind="short", prompt_tokens=32, max_out=2, **extra):
    rec = {
        "request_id": rid,
        "arrival_ms": arrival_ms,
        "kind": kind,
        "prompt_tokens": prompt_tokens,
        "max_output_tokens": max_out,
    }
    rec.update(extra)
    return rec


def _coord(cid, **overrides):
    rec = {
        "request_id": cid,
        "enqueued_elapsed_ms": 0,
        "prefill_accepted_elapsed_ms": 0,
        "first_token_elapsed_ms": 0,
        "completed_elapsed_ms": 0,
        "reserved_bytes": [],
        "released_bytes": [],
        "decode_steps": 0,
        "prompt_tokens": 0,
        "max_tokens": 0,
        "finish_reason": None,
        "error": None,
        "prefill_hops": 0,
        "decode_hops": 0,
        "cp_degree": 1,
        "group_state": "released",
        "group_formed_elapsed_ms": 0,
        "group_released_elapsed_ms": 0,
        "reject_reason": None,
    }
    rec.update(overrides)
    return rec


def _triples(events):
    return [(ev["request_id"], ev["event"], ev["ts_ms"]) for ev in events]


class RuntimeMappingTest(unittest.TestCase):
    def test_success_mapping_and_clock_alignment(self):
        trace = [
            _trace("r00000", 0, "short", 32),
            _trace("r00001", 500, "long", 128),
        ]
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=100,
                group_formed_elapsed_ms=120,
                prefill_accepted_elapsed_ms=400,
                first_token_elapsed_ms=600,
                completed_elapsed_ms=700,
                decode_steps=2,
                finish_reason="length",
                group_state="released",
            ),
            _coord(
                2,
                enqueued_elapsed_ms=150,
                group_formed_elapsed_ms=0,
                prefill_accepted_elapsed_ms=500,
                first_token_elapsed_ms=800,
                completed_elapsed_ms=900,
                decode_steps=0,
                finish_reason="length",
                group_state="formed",
            ),
        ]
        events, matched, skipped = coord_trace_to_events_with_stats(trace, coord)
        self.assertEqual((matched, skipped), (2, 0))
        self.assertEqual(
            _triples(events),
            [
                ("r00000", "arrival", 0),
                ("r00000", "admitted", 20),
                ("r00001", "arrival", 50),
                ("r00000", "first_token", 300),
                ("r00001", "admitted", 400),
                ("r00001", "first_token", 400),
                ("r00000", "finished", 600),
                ("r00001", "finished", 800),
            ],
        )
        by_key = {(ev["request_id"], ev["event"]): ev for ev in events}
        # arrival carries trace metadata
        self.assertEqual(by_key[("r00000", "arrival")]["kind"], "short")
        self.assertEqual(by_key[("r00000", "arrival")]["prompt_tokens"], 32)
        self.assertEqual(by_key[("r00001", "arrival")]["kind"], "long")
        self.assertEqual(by_key[("r00001", "arrival")]["prompt_tokens"], 128)
        # first_token uses prefill_accepted (300), not first_token_elapsed (500)
        self.assertNotEqual(
            by_key[("r00000", "first_token")]["ts_ms"],
            600 - 100,
        )
        # output_tokens = decode_steps + 1
        self.assertEqual(by_key[("r00000", "finished")]["output_tokens"], 3)
        self.assertEqual(by_key[("r00001", "finished")]["output_tokens"], 1)
        # admitted falls back to prefill_accepted when formed == 0
        self.assertEqual(by_key[("r00001", "admitted")]["ts_ms"], 400)
        for ev in events:
            validate_event(ev)
            self.assertGreaterEqual(ev["ts_ms"], 0)
            self.assertNotIn("bytes_in", ev)
            self.assertNotIn("bytes_out", ev)
            self.assertNotIn(
                ev["event"],
                ("prefill_start", "prefill_end", "decode_start", "decode_end"),
            )

    def test_rejected_does_not_emit_error(self):
        trace = [_trace("r00000", 0)]
        reason = "capacity: no single domain fits request"
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=50,
                completed_elapsed_ms=0,
                group_state="rejected",
                error=reason,
                reject_reason=reason,
            )
        ]
        events = coord_trace_to_events(trace, coord)
        self.assertEqual(
            _triples(events),
            [("r00000", "arrival", 0), ("r00000", "rejected", 0)],
        )
        self.assertEqual(events[1]["reason"], reason)
        # rejected records that also carry error must not produce an error event
        self.assertNotIn("error", [ev["event"] for ev in events])

    def test_rejected_completed_timestamp_and_fallback_reason(self):
        trace = [_trace("r00000", 0)]
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=100,
                completed_elapsed_ms=300,
                group_state="rejected",
                error="over capacity",
                reject_reason=None,
            )
        ]
        events = coord_trace_to_events(trace, coord)
        self.assertEqual(
            _triples(events),
            [("r00000", "arrival", 0), ("r00000", "rejected", 200)],
        )
        self.assertEqual(events[1]["reason"], "rejected")

    def test_error_after_first_token_and_before_admission(self):
        trace = [
            _trace("r00000", 0),
            _trace("r00001", 100),
        ]
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=100,
                group_formed_elapsed_ms=101,
                prefill_accepted_elapsed_ms=400,
                completed_elapsed_ms=600,
                group_state="active",
                error="decode boom",
            ),
            _coord(
                2,
                enqueued_elapsed_ms=200,
                group_formed_elapsed_ms=0,
                prefill_accepted_elapsed_ms=0,
                completed_elapsed_ms=250,
                group_state="queued",
                error="backend down",
            ),
        ]
        events = coord_trace_to_events(trace, coord)
        self.assertEqual(
            _triples(events),
            [
                ("r00000", "arrival", 0),
                ("r00000", "admitted", 1),
                ("r00001", "arrival", 100),
                ("r00001", "error", 150),
                ("r00000", "first_token", 300),
                ("r00000", "error", 500),
            ],
        )
        by_key = {(ev["request_id"], ev["event"]): ev for ev in events}
        self.assertEqual(by_key[("r00000", "error")]["error"], "decode boom")
        self.assertEqual(by_key[("r00001", "error")]["error"], "backend down")
        self.assertNotIn(("r00000", "finished"), by_key)
        self.assertNotIn(("r00001", "admitted"), by_key)
        self.assertNotIn(("r00001", "first_token"), by_key)

    def test_default_mapping_formula(self):
        trace = [_trace("r00004", 0)]
        coord = [
            _coord(
                5,
                enqueued_elapsed_ms=10,
                group_formed_elapsed_ms=11,
                prefill_accepted_elapsed_ms=50,
                completed_elapsed_ms=80,
                decode_steps=1,
                finish_reason="length",
            )
        ]
        events = coord_trace_to_events(trace, coord)
        self.assertEqual({ev["request_id"] for ev in events}, {"r00004"})
        self.assertEqual(len(events), 4)
        # clock offset shifts enqueued 10 -> trace arrival 0
        self.assertEqual(events[0]["ts_ms"], 0)

    def test_explicit_id_map_dict_and_rows(self):
        trace = [
            _trace("r00000", 0),
            _trace("r00001", 100),
            _trace("r00002", 200),
        ]
        coord = [
            _coord(
                3,
                enqueued_elapsed_ms=100,
                group_formed_elapsed_ms=101,
                prefill_accepted_elapsed_ms=150,
                completed_elapsed_ms=200,
                decode_steps=1,
                finish_reason="length",
            ),
            _coord(
                2,
                enqueued_elapsed_ms=100,
                group_formed_elapsed_ms=101,
                prefill_accepted_elapsed_ms=150,
                completed_elapsed_ms=200,
                decode_steps=1,
                finish_reason="length",
            ),
        ]
        # dict map: coord 3 -> r00000; coord 2 is unmapped (explicit map is
        # authoritative, no default fallback).
        events, matched, skipped = coord_trace_to_events_with_stats(
            trace, coord, id_map={3: "r00000"}
        )
        self.assertEqual((matched, skipped), (1, 1))
        self.assertEqual({ev["request_id"] for ev in events}, {"r00000"})
        self.assertEqual(_triples(events), [
            ("r00000", "arrival", 0),
            ("r00000", "admitted", 1),
            ("r00000", "first_token", 50),
            ("r00000", "finished", 100),
        ])

        # driver request_map.jsonl rows: coord 2 -> r00001; row with None ignored
        rows = [
            {"trace_request_id": "r00001", "coord_request_id": 2},
            {"trace_request_id": "r00002", "coord_request_id": None},
        ]
        events, matched, skipped = coord_trace_to_events_with_stats(
            trace, coord, id_map=rows
        )
        self.assertEqual((matched, skipped), (1, 1))
        self.assertEqual({ev["request_id"] for ev in events}, {"r00001"})

        # mapping to a trace id absent from the trace is skipped
        events, matched, skipped = coord_trace_to_events_with_stats(
            trace,
            [coord[0]],
            id_map=[{"trace_request_id": "r99999", "coord_request_id": 3}],
        )
        self.assertEqual((events, matched, skipped), ([], 0, 1))

    def test_empty_inputs(self):
        self.assertEqual(coord_trace_to_events_with_stats([], []), ([], 0, 0))
        trace = [_trace("r00000", 0)]
        self.assertEqual(
            coord_trace_to_events_with_stats(trace, []), ([], 0, 0)
        )
        events, matched, skipped = coord_trace_to_events_with_stats(
            [], [_coord(1, enqueued_elapsed_ms=5)]
        )
        self.assertEqual((events, matched, skipped), ([], 0, 1))

    def test_negative_ts_rejected(self):
        trace = [_trace("r00000", 0)]
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=100,
                completed_elapsed_ms=5,
                group_state="rejected",
                reject_reason="capacity",
            )
        ]
        with self.assertRaises(EventValidationError):
            coord_trace_to_events(trace, coord)


class RuntimeAggregateEndToEndTest(unittest.TestCase):
    def test_aggregate_matches_hand_computed_expectations(self):
        trace = [
            _trace("r00000", 0, "short", 32),
            _trace(
                "r00001",
                1000,
                "long",
                128,
                slo_ttft_ms=500,
                slo_tpot_ms=100,
            ),
            _trace(
                "r00002",
                2000,
                "long",
                96,
                slo_ttft_ms=500,
                slo_tpot_ms=100,
            ),
        ]
        coord = [
            _coord(
                1,
                enqueued_elapsed_ms=200,
                group_formed_elapsed_ms=201,
                prefill_accepted_elapsed_ms=500,
                first_token_elapsed_ms=700,
                completed_elapsed_ms=900,
                decode_steps=1,
                finish_reason="length",
            ),
            _coord(
                2,
                enqueued_elapsed_ms=1200,
                group_formed_elapsed_ms=1201,
                prefill_accepted_elapsed_ms=1700,
                first_token_elapsed_ms=1900,
                completed_elapsed_ms=2200,
                decode_steps=1,
                finish_reason="length",
            ),
            _coord(
                3,
                enqueued_elapsed_ms=2200,
                completed_elapsed_ms=2400,
                group_state="rejected",
                error="capacity: no single domain fits request",
                reject_reason="capacity: no single domain fits request",
            ),
        ]
        events = coord_trace_to_events(trace, coord)
        for ev in events:
            validate_event(ev)
        m = aggregate(trace, events)
        self.assertEqual(m["window_ms"], 2200)
        self.assertEqual(
            m["counts"],
            {
                "total": 3,
                "finished": 2,
                "error": 0,
                "rejected": 1,
                "completed_rate": 2 / 3,
                "long_total": 2,
                "long_accepted": 1,
                "long_acceptance_rate": 0.5,
                "long_finished": 1,
                "long_completion_rate": 0.5,
            },
        )
        ttft = m["latency"]["ttft_ms"]
        self.assertEqual(ttft["count"], 2)
        self.assertAlmostEqual(ttft["mean"], 400.0)
        self.assertAlmostEqual(ttft["p50"], 400.0)
        self.assertAlmostEqual(ttft["p99"], 498.0)
        tpot = m["latency"]["tpot_ms"]
        self.assertEqual(tpot["count"], 2)
        self.assertAlmostEqual(tpot["mean"], 450.0)
        # r00000: ttft 300, tpot 400, no SLO -> met
        # r00001: ttft 500, tpot 500 -> ttft ok, tpot > 100 -> violated
        # r00002: rejected -> neither
        self.assertEqual(m["throughput"]["slo_met"], 1)
        self.assertEqual(m["throughput"]["slo_violated"], 1)
        self.assertAlmostEqual(m["throughput"]["goodput_per_s"], 1 / 2.2)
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
            {"ttft_excluded": 1, "tpot_excluded": 1, "unmatched_events": 0},
        )


class RuntimeLoaderAndCliTest(unittest.TestCase):
    def test_load_coord_trace_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "coord.jsonl")
            Path(p).write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_coord_trace(p)
            self.assertIn(":1:", str(ctx.exception))

            Path(p).write_text(
                '{"enqueued_elapsed_ms":1}\n', encoding="utf-8"
            )
            with self.assertRaises(ValueError) as ctx:
                load_coord_trace(p)
            self.assertIn("request_id", str(ctx.exception))

            Path(p).write_text("[1, 2]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_coord_trace(p)

            Path(p).write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_request_map(p)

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

    def test_cli_runtime_events_default_and_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = [
                _trace("r00000", 0, "short", 32),
                _trace("r00001", 500, "long", 128),
            ]
            trace_path = os.path.join(tmp, "trace.jsonl")
            Path(trace_path).write_text(dump_jsonl(trace), encoding="utf-8")

            coord = [
                _coord(
                    1,
                    enqueued_elapsed_ms=100,
                    group_formed_elapsed_ms=120,
                    prefill_accepted_elapsed_ms=400,
                    completed_elapsed_ms=700,
                    decode_steps=2,
                    finish_reason="length",
                ),
                _coord(
                    7,
                    enqueued_elapsed_ms=150,
                    group_formed_elapsed_ms=151,
                    prefill_accepted_elapsed_ms=500,
                    completed_elapsed_ms=900,
                    decode_steps=2,
                    finish_reason="length",
                ),
            ]
            coord_path = os.path.join(tmp, "coord.jsonl")
            Path(coord_path).write_text(dump_jsonl(coord), encoding="utf-8")

            out_path = os.path.join(tmp, "out", "events.jsonl")
            # default mapping: coord 7 -> r00006 is absent from trace -> skipped
            proc = self._run(
                "runtime-events",
                "--trace",
                trace_path,
                "--coord-trace",
                coord_path,
                "--out",
                out_path,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("events 4 (matched 1 / skipped 1)", proc.stdout)
            self.assertEqual(
                load_events(out_path),
                coord_trace_to_events(trace, coord),
            )

            map_path = os.path.join(tmp, "request_map.jsonl")
            Path(map_path).write_text(
                dump_jsonl(
                    [
                        {"trace_request_id": "r00000", "coord_request_id": 1},
                        {"trace_request_id": "r00001", "coord_request_id": 7},
                    ]
                ),
                encoding="utf-8",
            )
            mapped_path = os.path.join(tmp, "out", "events_mapped.jsonl")
            proc = self._run(
                "runtime-events",
                "--trace",
                trace_path,
                "--coord-trace",
                coord_path,
                "--map",
                map_path,
                "--out",
                mapped_path,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("events 8 (matched 2 / skipped 0)", proc.stdout)
            events = load_events(mapped_path)
            self.assertEqual(len(events), 8)
            self.assertEqual(
                events,
                coord_trace_to_events(
                    trace,
                    coord,
                    id_map=load_request_map(map_path),
                ),
            )
            # roundtrip write_events equals CLI output
            rewrite = os.path.join(tmp, "rewrite.jsonl")
            write_events(rewrite, events)
            self.assertEqual(
                Path(rewrite).read_text(encoding="utf-8"),
                Path(mapped_path).read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
