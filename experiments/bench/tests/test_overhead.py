"""Unit tests for E4 overhead decomposition (006-e4-overhead-bandwidth, FR-601)."""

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

from experiments.bench.overhead import (
    OVERHEAD_SCHEMA_VERSION,
    build_overhead_report,
    group_ring_blocks,
    parse_ring_worker_log,
    parse_worker_log_specs,
    phase_breakdown,
    render_overhead_markdown,
    summarize_ring_blocks,
)


def _layer_pair(
    layer: int,
    nbytes: int,
    recv_ms: float,
    compute_ms: float,
    ratio: float = 10.0,
    idx: int = 1,
    total: int = 1,
    micro_blocks: int = 1,
    round_idx: int = 0,
) -> str:
    return (
        f"[ring_attention] round {round_idx} layer {layer}: received "
        f"micro_block {idx}/{total}, {nbytes} bytes (last)\n"
        f"[ring_attention] layer {layer} Phase 2 summary: {micro_blocks} "
        f"micro blocks, avg recv={recv_ms:.2f}ms, avg compute="
        f"{compute_ms:.2f}ms, recv/compute={ratio:.2f}x\n"
    )


def _two_block_log() -> str:
    """Two blocks of 4 layers each, with unrelated noise lines."""
    parts = ["[worker 0] waiting for command...\n"]
    for layer in range(4):
        parts.append(_layer_pair(layer, 1000 + layer, 10.0 + layer, 1.0, 10.0 + layer))
    parts.append("[worker 0] received command: Prefill { request_id: 1 }\n")
    for layer in range(4):
        parts.append(_layer_pair(layer, 2000 + layer, 20.0 + layer, 2.0, 5.0))
    return "".join(parts)


def _trace_records():
    return [
        {
            "request_id": 1,
            "enqueued_elapsed_ms": 1529,
            "group_formed_elapsed_ms": 1531,
            "prefill_accepted_elapsed_ms": 35026,
            "first_token_elapsed_ms": 38673,
            "completed_elapsed_ms": 38673,
            "decode_steps": 1,
            "prompt_tokens": 105,
            "max_tokens": 2,
            "prefill_hops": 24,
            "decode_hops": 24,
            "cp_degree": 2,
            "group_state": "released",
            "reject_reason": None,
        },
        {
            "request_id": 2,
            "enqueued_elapsed_ms": 0,
            "group_formed_elapsed_ms": 0,
            "prefill_accepted_elapsed_ms": 0,
            "completed_elapsed_ms": 5,
            "decode_steps": 0,
            "prompt_tokens": 200000,
            "max_tokens": 2,
            "group_state": "rejected",
            "reject_reason": "capacity",
        },
        {
            "request_id": 3,
            "enqueued_elapsed_ms": 100,
            "group_formed_elapsed_ms": 102,
            "prefill_accepted_elapsed_ms": 1002,
            "first_token_elapsed_ms": 1200,
            "completed_elapsed_ms": 1200,
            "decode_steps": 1,
            "prompt_tokens": 38,
            "max_tokens": 2,
            "group_state": "released",
            "reject_reason": None,
        },
    ]


class ParseRingWorkerLogTest(unittest.TestCase):
    def test_pairs_layers_and_splits_blocks_on_layer_wrap(self):
        receipts = parse_ring_worker_log(_two_block_log())
        self.assertEqual(len(receipts), 8)
        self.assertEqual([r["block"] for r in receipts], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual([r["layer"] for r in receipts], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(receipts[0]["bytes"], 1000)
        self.assertEqual(receipts[0]["recv_ms"], 10.0)
        self.assertEqual(receipts[0]["compute_ms"], 1.0)
        self.assertEqual(receipts[0]["micro_blocks"], 1)
        self.assertEqual(receipts[4]["block"], 1)
        self.assertEqual(receipts[4]["bytes"], 2000)
        self.assertEqual(receipts[4]["recv_ms"], 20.0)

    def test_empty_text_returns_empty_list(self):
        self.assertEqual(parse_ring_worker_log("[worker 0] nothing here\n"), [])

    def test_dangling_micro_block_raises(self):
        text = _layer_pair(0, 10, 1.0, 0.5)
        text += (
            "[ring_attention] round 0 layer 1: received micro_block 1/1, "
            "12 bytes (last)\n"
        )
        with self.assertRaises(ValueError):
            parse_ring_worker_log(text)

    def test_summary_without_pending_raises(self):
        text = (
            "[ring_attention] layer 0 Phase 2 summary: 1 micro blocks, "
            "avg recv=1.00ms, avg compute=0.50ms, recv/compute=2.00x\n"
        )
        with self.assertRaises(ValueError):
            parse_ring_worker_log(text)

    def test_layer_mismatch_raises(self):
        text = (
            "[ring_attention] round 0 layer 0: received micro_block 1/1, "
            "10 bytes (last)\n"
            "[ring_attention] layer 1 Phase 2 summary: 1 micro blocks, "
            "avg recv=1.00ms, avg compute=0.50ms, recv/compute=2.00x\n"
        )
        with self.assertRaises(ValueError):
            parse_ring_worker_log(text)

    def test_layer_jump_raises(self):
        text = _layer_pair(0, 10, 1.0, 0.5) + _layer_pair(2, 10, 1.0, 0.5)
        with self.assertRaises(ValueError):
            parse_ring_worker_log(text)

    def test_invalid_micro_block_index_raises(self):
        text = _layer_pair(0, 10, 1.0, 0.5, idx=2, total=1)
        with self.assertRaises(ValueError):
            parse_ring_worker_log(text)

    def test_group_blocks_non_contiguous_raises(self):
        receipts = [
            {"block": 0, "layer": 0},
            {"block": 2, "layer": 1},
        ]
        with self.assertRaises(ValueError):
            group_ring_blocks(receipts)

    def test_parse_worker_log_specs(self):
        self.assertEqual(
            parse_worker_log_specs(["w0=/a.log", "w1=/b.log"]),
            [("w0", "/a.log"), ("w1", "/b.log")],
        )
        with self.assertRaises(ValueError):
            parse_worker_log_specs(["/a.log"])
        with self.assertRaises(ValueError):
            parse_worker_log_specs(["w0=/a.log", "w0=/b.log"])


class PhaseBreakdownTest(unittest.TestCase):
    def test_phase_deltas_from_trace(self):
        rows = phase_breakdown(_trace_records())
        self.assertEqual(len(rows), 3)
        r1 = rows[0]
        self.assertEqual(r1["admit_ms"], 2)
        self.assertEqual(r1["prefill_ms"], 33495)
        self.assertEqual(r1["decode_ms"], 3647)
        self.assertEqual(r1["total_ms"], 37144)
        self.assertEqual(r1["enqueued_ms"], 1529)
        self.assertEqual(r1["formed_ms"], 1531)
        self.assertEqual(r1["prefill_accepted_ms"], 35026)
        self.assertEqual(r1["completed_ms"], 38673)

    def test_missing_coordinates_become_none(self):
        rows = phase_breakdown(_trace_records())
        rejected = rows[1]
        self.assertTrue(rejected["rejected"])
        self.assertIsNone(rejected["enqueued_ms"])
        self.assertIsNone(rejected["admit_ms"])
        self.assertIsNone(rejected["prefill_ms"])
        self.assertIsNone(rejected["decode_ms"])
        self.assertIsNone(rejected["total_ms"])

    def test_negative_delta_raises(self):
        rec = {
            "request_id": 9,
            "enqueued_elapsed_ms": 100,
            "group_formed_elapsed_ms": 90,
            "prefill_accepted_elapsed_ms": 200,
            "completed_elapsed_ms": 300,
        }
        with self.assertRaises(ValueError):
            phase_breakdown([rec])

    def test_missing_request_id_raises(self):
        with self.assertRaises(ValueError):
            phase_breakdown([{"enqueued_elapsed_ms": 1}])


class SummarizeRingBlocksTest(unittest.TestCase):
    def test_sums_align_to_completed_requests(self):
        receipts = parse_ring_worker_log(_two_block_log())
        blocks = group_ring_blocks(receipts)
        out = summarize_ring_blocks(blocks, _trace_records(), 4)
        self.assertEqual([row["request_id"] for row in out], [1, 3])
        first = out[0]
        self.assertEqual(first["layers"], 4)
        self.assertEqual(first["bytes_recv_total"], 1000 + 1001 + 1002 + 1003)
        self.assertEqual(first["recv_ms_total"], 10.0 + 11.0 + 12.0 + 13.0)
        self.assertEqual(first["compute_ms_total"], 4.0)
        self.assertEqual(first["recv_compute_ratio_total"], 11.5)
        self.assertAlmostEqual(first["compute_share"], 4.0 / 50.0, places=6)
        second = out[1]
        self.assertEqual(second["bytes_recv_total"], 2000 + 2001 + 2002 + 2003)
        self.assertEqual(second["recv_ms_total"], 20.0 + 21.0 + 22.0 + 23.0)
        self.assertEqual(second["compute_ms_total"], 8.0)

    def test_block_count_mismatch_raises(self):
        receipts = parse_ring_worker_log(_two_block_log())
        blocks = group_ring_blocks(receipts)
        with self.assertRaises(ValueError):
            summarize_ring_blocks(blocks[:1], _trace_records(), 4)

    def test_layer_count_mismatch_raises(self):
        receipts = parse_ring_worker_log(_two_block_log())
        blocks = group_ring_blocks(receipts)
        with self.assertRaises(ValueError):
            summarize_ring_blocks(blocks, _trace_records(), 24)

    def test_zero_compute_yields_none_ratios(self):
        text = _layer_pair(0, 10, 5.0, 0.0)
        receipts = parse_ring_worker_log(text)
        blocks = group_ring_blocks(receipts)
        trace = [
            {
                "request_id": 1,
                "enqueued_elapsed_ms": 1,
                "group_formed_elapsed_ms": 2,
                "prefill_accepted_elapsed_ms": 3,
                "completed_elapsed_ms": 4,
            }
        ]
        out = summarize_ring_blocks(blocks, trace, 1)
        self.assertIsNone(out[0]["recv_compute_ratio_total"])
        self.assertEqual(out[0]["compute_share"], 0.0)

    def test_layer_distribution_fields(self):
        receipts = parse_ring_worker_log(_two_block_log())
        blocks = group_ring_blocks(receipts)
        out = summarize_ring_blocks(blocks, _trace_records(), 4)
        first = out[0]
        self.assertEqual(first["recv_ms_layer_min"], 10.0)
        self.assertEqual(first["recv_ms_layer_median"], 11.5)
        self.assertEqual(first["recv_ms_layer_max"], 13.0)
        self.assertEqual(first["peak_recv_layer"], 3)
        self.assertEqual(first["compute_ms_layer_min"], 1.0)
        self.assertEqual(first["compute_ms_layer_median"], 1.0)
        self.assertEqual(first["compute_ms_layer_max"], 1.0)
        self.assertEqual(len(first["layer_events"]), 4)
        self.assertEqual(
            first["layer_events"][1],
            {
                "layer": 1,
                "micro_blocks": 1,
                "bytes": 1001,
                "recv_ms": 11.0,
                "compute_ms": 1.0,
            },
        )


class BuildAndRenderTest(unittest.TestCase):
    def test_build_overhead_report_structure(self):
        report = build_overhead_report(
            _trace_records(),
            {"worker0": _two_block_log(), "worker1": _two_block_log()},
            geometry={"layers": 4},
        )
        self.assertEqual(report["schema"], OVERHEAD_SCHEMA_VERSION)
        self.assertEqual(report["meta"]["geometry"]["layers"], 4)
        self.assertEqual(len(report["phase_breakdown"]), 3)
        self.assertEqual(sorted(report["workers"]), ["worker0", "worker1"])
        worker0 = report["workers"]["worker0"]
        self.assertEqual(worker0["layer_event_count"], 8)
        self.assertEqual(worker0["block_count"], 2)
        self.assertEqual(len(worker0["blocks"]), 2)

    def test_render_markdown_tables_and_n_a(self):
        report = build_overhead_report(
            _trace_records(), {"worker0": _two_block_log()}, geometry={"layers": 4}
        )
        md = render_overhead_markdown(report)
        self.assertIn("Phase breakdown", md)
        self.assertIn("| 1 | 105 | 1529 | 1531 | 35026 | 38673 | 2 | 33495 | 3647 | 37144 |", md)
        self.assertIn("| 2 | 200000 | n/a | n/a | n/a | 5 | n/a | n/a | n/a | n/a |", md)
        self.assertIn("| worker0 | 1 | 4 | 4006 | 46.0 | 4.0 | 11.5 | 0.08 |", md)
        self.assertIn("Per-layer recv/compute distribution", md)
        self.assertIn(
            "| worker0 | 1 | 4 | 10.0 | 11.5 | 13.0 | 3 | 1.0 | 1.0 | 1.0 |", md
        )


class CliOverheadTest(unittest.TestCase):
    def test_cli_overhead_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            with open(trace_path, "w", encoding="utf-8") as handle:
                for rec in _trace_records():
                    handle.write(json.dumps(rec) + "\n")
            log_path = os.path.join(tmp, "w0.log")
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write(_two_block_log())
            out_json = os.path.join(tmp, "ov.json")
            out_md = os.path.join(tmp, "ov.md")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.bench.cli",
                    "overhead",
                    "--coord-trace",
                    trace_path,
                    "--worker-log",
                    f"worker0={log_path}",
                    "--out-json",
                    out_json,
                    "--out-md",
                    out_md,
                    "--layers",
                    "4",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("request 1: admit=2 prefill=33495 decode=3647 total=37144", proc.stdout)
            self.assertIn("worker0 request 1: bytes=4006", proc.stdout)
            with open(out_json, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["schema"], OVERHEAD_SCHEMA_VERSION)
            self.assertIn("command", report["meta"])
            self.assertEqual(report["workers"]["worker0"]["block_count"], 2)
            self.assertTrue(os.path.exists(out_md))

    def test_cli_overhead_rejects_bad_worker_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.jsonl")
            with open(trace_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(_trace_records()[0]) + "\n")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.bench.cli",
                    "overhead",
                    "--coord-trace",
                    trace_path,
                    "--worker-log",
                    "bad-spec-without-equals",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("NAME=PATH", proc.stderr)


if __name__ == "__main__":
    unittest.main()
