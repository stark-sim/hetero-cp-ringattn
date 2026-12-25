"""Unit tests for E4 GQA wire model + bandwidth sensitivity (006, FR-602)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench.overhead import (
    OVERHEAD_SCHEMA_VERSION,
    build_overhead_report,
    render_overhead_markdown,
)
from experiments.bench.wire import (
    DEFAULT_SWEEP_KBYTES_PER_S,
    UNITS_NOTE,
    build_wire_section,
    calibrate_bandwidth,
    check_wire_for_block,
    crossover_bandwidth_kbytes_per_s,
    decode_step_bytes,
    geometry_derived,
    gqa_wire_expansion,
    infer_observed_expansion,
    kv_bytes_per_token_per_layer,
    predict_ring_ms,
    sweep_bandwidth,
    wire_bytes_per_hop,
    wire_bytes_per_token_per_layer,
)


def _receipt(nbytes: int, recv_ms: float, micro_blocks: int = 1):
    return {"bytes": nbytes, "recv_ms": recv_ms, "micro_blocks": micro_blocks}


def _summary(request_id: int, bytes_total: int, compute_ms: float, layers: int = 24):
    return {
        "request_id": request_id,
        "layers": layers,
        "bytes_recv_total": bytes_total,
        "compute_ms_total": compute_ms,
    }


class GeometryFormulaTest(unittest.TestCase):
    def test_qwen2_0_5b_compact_and_expanded_bytes(self):
        bptpl = kv_bytes_per_token_per_layer(2, 64, 2)
        self.assertEqual(bptpl, 512)
        self.assertEqual(gqa_wire_expansion(14, 2), 7)
        expanded = wire_bytes_per_token_per_layer(7, 2, 64, 2)
        self.assertEqual(expanded, 3584)
        self.assertEqual(
            wire_bytes_per_hop(52, 7, 2, 64, 2), 52 * 512 * 7
        )
        self.assertEqual(wire_bytes_per_hop(52, 7, 2, 64, 2), 186368)

    def test_infer_observed_expansion(self):
        self.assertEqual(infer_observed_expansion(186368, 52, 512), 7.0)
        self.assertAlmostEqual(infer_observed_expansion(189952, 53, 512), 7.0)

    def test_decode_step_bytes_model(self):
        # 24 layers split across 2 domains -> 12 layers owned per domain.
        self.assertEqual(decode_step_bytes(12, 7, 2, 64, 2), 43008)
        self.assertEqual(decode_step_bytes(12, 1, 2, 64, 2), 6144)

    def test_geometry_derived_defaults_and_overrides(self):
        derived = geometry_derived()
        self.assertEqual(derived["layers"], 24)
        self.assertEqual(derived["heads"], 14)
        self.assertEqual(derived["kv_heads"], 2)
        self.assertEqual(derived["head_dim"], 64)
        self.assertEqual(derived["elem_bytes"], 2)
        self.assertEqual(derived["bytes_per_token_per_layer_kv"], 512)
        self.assertEqual(derived["gqa_expansion"], 7)
        self.assertEqual(derived["wire_bytes_per_token_per_layer_expanded"], 3584)

        custom = geometry_derived(
            {"heads": 16, "kv_heads": 4, "head_dim": 32, "elem_bytes": 4}
        )
        self.assertEqual(custom["bytes_per_token_per_layer_kv"], 2 * 4 * 32 * 4)
        self.assertEqual(custom["gqa_expansion"], 4)
        self.assertEqual(
            custom["wire_bytes_per_token_per_layer_expanded"], 2 * 4 * 32 * 4 * 4
        )

    def test_invalid_geometry_raises(self):
        with self.assertRaises(ValueError):
            kv_bytes_per_token_per_layer(0, 64, 2)
        with self.assertRaises(ValueError):
            kv_bytes_per_token_per_layer(2, -1, 2)
        with self.assertRaises(ValueError):
            kv_bytes_per_token_per_layer(True, 64, 2)
        with self.assertRaises(ValueError):
            gqa_wire_expansion(15, 2)
        with self.assertRaises(ValueError):
            wire_bytes_per_token_per_layer(0, 2, 64, 2)
        with self.assertRaises(ValueError):
            wire_bytes_per_hop(0, 7, 2, 64, 2)
        with self.assertRaises(ValueError):
            infer_observed_expansion(0, 52, 512)
        with self.assertRaises(ValueError):
            infer_observed_expansion(186368, 0, 512)
        with self.assertRaises(ValueError):
            decode_step_bytes(0, 7, 2, 64, 2)
        with self.assertRaises(ValueError):
            geometry_derived({"heads": 15, "kv_heads": 2})


class CalibrationTest(unittest.TestCase):
    def test_through_origin_least_squares_exact(self):
        cal = calibrate_bandwidth([(1000, 100.0), (2000, 200.0)])
        self.assertEqual(cal["n"], 2)
        self.assertEqual(cal["bytes_per_s"], 10000.0)
        self.assertEqual(cal["kbytes_per_s"], 10.0)
        self.assertEqual(cal["aggregate_kbytes_per_s"], 10.0)
        self.assertEqual(cal["median_point_kbytes_per_s"], 10.0)
        self.assertEqual(cal["points_kbytes_per_s"], [10.0, 10.0])
        self.assertEqual(cal["points_min_kbytes_per_s"], 10.0)
        self.assertEqual(cal["points_max_kbytes_per_s"], 10.0)
        self.assertEqual(cal["mean_abs_rel_error"], 0.0)
        self.assertEqual(cal["max_abs_rel_error"], 0.0)

    def test_through_origin_least_squares_mixed_points(self):
        # b = 1e6, t = 2s (500 kB/s); b = 4e6, t = 4s (1000 kB/s).
        # V = sum(b^2) / sum(b * t_s) = (1e12 + 16e12) / (2e6 + 16e6)
        #   = 17e12 / 18e6 = 944444.444... B/s = 944.444 kB/s.
        cal = calibrate_bandwidth([(1_000_000, 2000.0), (4_000_000, 4000.0)])
        self.assertEqual(cal["bytes_per_s"], round(17e12 / 18e6, 3))
        self.assertEqual(cal["kbytes_per_s"], round(17e12 / 18e6 / 1000.0, 3))
        self.assertEqual(cal["points_kbytes_per_s"], [500.0, 1000.0])
        self.assertEqual(cal["points_min_kbytes_per_s"], 500.0)
        self.assertEqual(cal["points_max_kbytes_per_s"], 1000.0)
        self.assertEqual(cal["median_point_kbytes_per_s"], 750.0)
        self.assertEqual(cal["aggregate_kbytes_per_s"], 833.333)
        self.assertGreater(cal["max_abs_rel_error"], 0.0)
        self.assertGreater(cal["mean_abs_rel_error"], 0.0)

    def test_calibration_invalid_samples_raise(self):
        with self.assertRaises(ValueError):
            calibrate_bandwidth([])
        with self.assertRaises(ValueError):
            calibrate_bandwidth([(0, 100.0)])
        with self.assertRaises(ValueError):
            calibrate_bandwidth([(1000, 0.0)])
        with self.assertRaises(ValueError):
            calibrate_bandwidth([(1000, 100.0), (2000, -1.0)])


class PredictSweepCrossoverTest(unittest.TestCase):
    def test_predict_ring_ms(self):
        # 100 kB at 50 kB/s -> 2 s; plus 50 ms compute.
        self.assertEqual(predict_ring_ms(100_000, 50.0, 50_000.0), 2050.0)
        self.assertEqual(predict_ring_ms(0, 12.5, 50_000.0), 12.5)
        with self.assertRaises(ValueError):
            predict_ring_ms(-1, 1.0, 1000.0)
        with self.assertRaises(ValueError):
            predict_ring_ms(1, -1.0, 1000.0)
        with self.assertRaises(ValueError):
            predict_ring_ms(1, 1.0, 0.0)

    def test_sweep_bandwidth_monotonic_and_shape(self):
        rows = sweep_bandwidth(1_000_000, 100.0, [100, 500, 1000])
        self.assertEqual(
            [row["kbytes_per_s"] for row in rows], [100.0, 500.0, 1000.0]
        )
        self.assertEqual(rows[0]["pred_ms"], 10100.0)
        self.assertEqual(rows[1]["pred_ms"], 2100.0)
        self.assertEqual(rows[2]["pred_ms"], 1100.0)
        self.assertGreater(rows[0]["pred_ms"], rows[1]["pred_ms"])
        self.assertGreater(rows[1]["pred_ms"], rows[2]["pred_ms"])

    def test_sweep_default_bandwidths(self):
        rows = sweep_bandwidth(1_000_000, 0.0)
        self.assertEqual(
            [row["kbytes_per_s"] for row in rows],
            [float(b) for b in DEFAULT_SWEEP_KBYTES_PER_S],
        )
        with self.assertRaises(ValueError):
            sweep_bandwidth(1_000_000, 0.0, [])
        with self.assertRaises(ValueError):
            sweep_bandwidth(1_000_000, 0.0, [100, 0])

    def test_crossover_analytic_value(self):
        # 1 MB / (2100 - 100) ms = 1e6 / 2000 B/ms = 500 kB/s.
        bw = crossover_bandwidth_kbytes_per_s(1_000_000, 100.0, 2100.0)
        self.assertEqual(bw, 500.0)
        # Plugging the crossover back in reproduces the baseline exactly.
        self.assertAlmostEqual(
            predict_ring_ms(1_000_000, 100.0, bw * 1000.0), 2100.0, places=6
        )

    def test_crossover_no_solution_when_compute_bound(self):
        self.assertIsNone(crossover_bandwidth_kbytes_per_s(1_000_000, 100.0, 100.0))
        self.assertIsNone(crossover_bandwidth_kbytes_per_s(1_000_000, 100.0, 50.0))

    def test_crossover_invalid_args(self):
        with self.assertRaises(ValueError):
            crossover_bandwidth_kbytes_per_s(0, 100.0, 200.0)
        with self.assertRaises(ValueError):
            crossover_bandwidth_kbytes_per_s(1000, -1.0, 200.0)
        with self.assertRaises(ValueError):
            crossover_bandwidth_kbytes_per_s(1000, 100.0, 0.0)


class CheckWireForBlockTest(unittest.TestCase):
    def setUp(self):
        self.derived = geometry_derived()

    def test_observed_block_matches_expanded_model(self):
        checked = check_wire_for_block(186368 * 24, 24, self.derived)
        self.assertEqual(checked["observed_bytes_per_layer"], 186368.0)
        self.assertEqual(checked["inferred_peer_tokens"], 52)
        self.assertEqual(checked["expanded_model_bytes_per_layer"], 186368)
        self.assertEqual(checked["expanded_model_bytes_total"], 186368 * 24)
        self.assertEqual(checked["compact_model_bytes_per_layer"], 26624)
        self.assertEqual(checked["compact_model_bytes_total"], 26624 * 24)
        self.assertEqual(checked["observed_expansion"], 7.0)
        self.assertTrue(checked["expanded_matches"])

    def test_observed_block_rounds_to_peer_token_count(self):
        checked = check_wire_for_block(189952 * 24, 24, self.derived)
        self.assertEqual(checked["inferred_peer_tokens"], 53)
        self.assertTrue(checked["expanded_matches"])

    def test_non_integer_tokens_fails_closed(self):
        checked = check_wire_for_block(1001 * 24, 24, self.derived)
        self.assertIsNone(checked["inferred_peer_tokens"])
        self.assertIsNone(checked["expanded_model_bytes_total"])
        self.assertIsNone(checked["compact_model_bytes_total"])
        self.assertIsNone(checked["observed_expansion"])
        self.assertFalse(checked["expanded_matches"])

    def test_invalid_block_args_raise(self):
        with self.assertRaises(ValueError):
            check_wire_for_block(0, 24, self.derived)
        with self.assertRaises(ValueError):
            check_wire_for_block(1000, 0, self.derived)


class BuildWireSectionTest(unittest.TestCase):
    def _section(self, with_cp1: bool = True):
        # 24 layers, compact 512 B/token/layer, expanded 3584 B/token/layer.
        layers = 24
        w0_tokens = [12, 6]
        w1_tokens = [8, 4]
        prompt_tokens = [20, 10]
        receipts = {
            "worker0": [_receipt(35840, 100.0), _receipt(71680, 200.0)],
            "worker1": [_receipt(35840, 100.0)],  # same effective rate
        }
        summaries = {
            "worker0": [
                _summary(
                    rid,
                    tokens * 3584 * layers,
                    compute_ms=10.0 * idx,
                )
                for idx, (rid, tokens) in enumerate(zip([1, 3], w0_tokens))
            ],
            "worker1": [
                _summary(
                    rid,
                    tokens * 3584 * layers,
                    compute_ms=5.0 * idx,
                )
                for idx, (rid, tokens) in enumerate(zip([1, 3], w1_tokens))
            ],
        }
        trace = [
            {"request_id": 1, "prompt_tokens": prompt_tokens[0]},
            {"request_id": 3, "prompt_tokens": prompt_tokens[1]},
        ]
        cp1 = (
            [
                {
                    "request_id": 1,
                    "group_formed_elapsed_ms": 100,
                    "prefill_accepted_elapsed_ms": 1100,
                }
            ]
            if with_cp1
            else None
        )
        return build_wire_section(
            receipts, summaries, trace, cp1_trace=cp1
        )

    def test_wire_check_structure_and_matches(self):
        section = self._section()
        wc = section["wire_check"]
        self.assertEqual(wc["bytes_per_token_per_layer_kv"], 512)
        self.assertEqual(wc["gqa_expansion"], 7)
        self.assertEqual(wc["wire_bytes_per_token_per_layer_expanded"], 3584)
        self.assertTrue(wc["expanded_matches"])
        self.assertEqual(sorted(wc["per_worker"]), ["worker0", "worker1"])
        row = wc["per_worker"]["worker0"][0]
        self.assertEqual(row["request_id"], 1)
        self.assertEqual(row["inferred_peer_tokens"], 12)
        self.assertEqual(row["compact_model_bytes_total"], 12 * 512 * 24)
        self.assertEqual(row["observed_expansion"], 7.0)
        self.assertEqual(
            wc["two_worker_chunk_sum"],
            [
                {"request_id": 1, "prompt_tokens": 20, "peer_tokens_sum": 20, "matches": True},
                {"request_id": 3, "prompt_tokens": 10, "peer_tokens_sum": 10, "matches": True},
            ],
        )
        self.assertTrue(wc["two_worker_chunk_sum_matches"])
        self.assertEqual(wc["decode_model"]["layers_owned_per_domain"], 12)
        self.assertEqual(wc["decode_model"]["expanded_bytes_per_domain_per_step"], 43008)
        self.assertEqual(wc["decode_model"]["compact_bytes_per_domain_per_step"], 6144)

    def test_chunk_sum_mismatch_is_reported_false(self):
        receipts = {"worker0": [_receipt(35840, 100.0)]}
        summaries = {
            "worker0": [_summary(1, 12 * 3584 * 24, 1.0)],
            "worker1": [_summary(1, 8 * 3584 * 24, 1.0)],
        }
        trace = [{"request_id": 1, "prompt_tokens": 21}]
        section = build_wire_section(receipts, summaries, trace)
        self.assertFalse(section["wire_check"]["two_worker_chunk_sum_matches"])

    def test_bandwidth_calibration_and_per_request(self):
        section = self._section()
        bw = section["bandwidth"]
        self.assertEqual(bw["units"], UNITS_NOTE)
        cal = bw["calibration"]
        self.assertEqual(cal["n"], 3)
        # Every sample is 358.4 kB/s.
        self.assertEqual(cal["kbytes_per_s"], 358.4)
        self.assertEqual(cal["points_kbytes_per_s"], [358.4, 358.4, 358.4])
        self.assertEqual(
            bw["sweep_bandwidths_kbytes_per_s"],
            [float(b) for b in DEFAULT_SWEEP_KBYTES_PER_S],
        )
        first, second = bw["per_request"]
        self.assertEqual(first["request_id"], 1)
        self.assertEqual(first["prompt_tokens"], 20)
        # worker0 has more peer tokens (12 vs 8) -> bottleneck worker.
        self.assertEqual(first["bottleneck_worker"], "worker0")
        self.assertEqual(first["bytes_total"], 12 * 3584 * 24)
        self.assertEqual(first["compact_bytes_total"], 12 * 512 * 24)
        self.assertEqual(first["compute_ms_total"], 0.0)
        self.assertEqual(first["cp1_prefill_ms"], 1000)
        # 1032192 B / 1000 ms = 1032.192 kB/s; compact = 147.456 kB/s.
        self.assertEqual(first["crossover_kbytes_per_s_expanded"], 1032.192)
        self.assertEqual(first["crossover_kbytes_per_s_compact"], 147.456)
        self.assertEqual(len(first["sweep"]), len(DEFAULT_SWEEP_KBYTES_PER_S))
        # At 100 kB/s expanded: 1032192 / 100000 * 1000 = 10321.92 ms.
        row_100 = next(r for r in first["sweep"] if r["kbytes_per_s"] == 100.0)
        self.assertEqual(row_100["expanded_ms"], 10321.92)
        self.assertEqual(row_100["compact_ms"], 1474.56)
        # Request 3 has no CP=1 baseline -> no crossover.
        self.assertEqual(second["request_id"], 3)
        self.assertEqual(second["bottleneck_worker"], "worker0")
        self.assertIsNone(second["cp1_prefill_ms"])
        self.assertIsNone(second["crossover_kbytes_per_s_expanded"])
        self.assertIsNone(second["crossover_kbytes_per_s_compact"])
        self.assertEqual(second["compute_ms_total"], 10.0)
        # worker1-derived request 3 chunk sum uses worker1's 4 tokens for second
        # request (worker0 has 6), bottleneck remains worker0 at 6 tokens.
        self.assertEqual(second["bytes_total"], 6 * 3584 * 24)

    def test_empty_workers_yield_empty_sections(self):
        section = build_wire_section({}, {}, [])
        self.assertFalse(section["wire_check"]["expanded_matches"])
        self.assertIsNone(section["wire_check"]["two_worker_chunk_sum_matches"])
        self.assertIsNone(section["bandwidth"]["calibration"])
        self.assertEqual(section["bandwidth"]["per_request"], [])

    def test_zero_recv_receipts_are_excluded_from_calibration(self):
        receipts = {"worker0": [_receipt(35840, 100.0), _receipt(35840, 0.0)]}
        summaries = {"worker0": [_summary(1, 12 * 3584 * 24, 1.0)]}
        section = build_wire_section(
            receipts, summaries, [{"request_id": 1, "prompt_tokens": 12}]
        )
        bw = section["bandwidth"]
        self.assertEqual(bw["calibration"]["n"], 1)
        self.assertEqual(bw["calibration"]["kbytes_per_s"], 358.4)
        self.assertEqual(bw["calibration"]["excluded_non_positive_samples"], 1)
        self.assertEqual(bw["calibration_excluded_samples"], 1)
        # All-zero timing -> no calibration at all, but exclusion is reported.
        empty = build_wire_section(
            {"worker0": [_receipt(35840, 0.0)]}, summaries,
            [{"request_id": 1, "prompt_tokens": 12}],
        )
        self.assertIsNone(empty["bandwidth"]["calibration"])
        self.assertEqual(empty["bandwidth"]["calibration_excluded_samples"], 1)


class OverheadIntegrationTest(unittest.TestCase):
    def _log(self, worker_tokens):
        """Build a 4-layer ring worker log for two blocks (rides on geometry.layers=4)."""
        parts = []
        for tokens in worker_tokens:
            nbytes = tokens * 3584  # expanded bptpl for default geometry
            for layer in range(4):
                parts.append(
                    f"[ring_attention] round 0 layer {layer}: received "
                    f"micro_block 1/1, {nbytes} bytes (last)\n"
                    f"[ring_attention] layer {layer} Phase 2 summary: 1 micro "
                    f"blocks, avg recv=10.00ms, avg compute=1.00ms, "
                    f"recv/compute=10.00x\n"
                )
        return "".join(parts)

    def _trace(self):
        return [
            {
                "request_id": 1,
                "enqueued_elapsed_ms": 100,
                "group_formed_elapsed_ms": 102,
                "prefill_accepted_elapsed_ms": 1002,
                "completed_elapsed_ms": 1200,
                "prompt_tokens": 5,
            },
            {
                "request_id": 2,
                "enqueued_elapsed_ms": 0,
                "completed_elapsed_ms": 5,
                "prompt_tokens": 999,
                "group_state": "rejected",
                "reject_reason": "capacity",
            },
            {
                "request_id": 3,
                "enqueued_elapsed_ms": 100,
                "group_formed_elapsed_ms": 102,
                "prefill_accepted_elapsed_ms": 502,
                "completed_elapsed_ms": 600,
                "prompt_tokens": 3,
            },
        ]

    def test_build_overhead_report_includes_wire_and_bandwidth(self):
        report = build_overhead_report(
            self._trace(),
            {
                "worker0": self._log([3, 2]),
                "worker1": self._log([2, 1]),
            },
            geometry={"layers": 4},
        )
        self.assertEqual(report["schema"], OVERHEAD_SCHEMA_VERSION)
        wc = report["wire_check"]
        self.assertTrue(wc["expanded_matches"])
        self.assertTrue(wc["two_worker_chunk_sum_matches"])
        w0 = wc["per_worker"]["worker0"]
        self.assertEqual([r["inferred_peer_tokens"] for r in w0], [3, 2])
        self.assertEqual(w0[0]["observed_expansion"], 7.0)
        bw = report["bandwidth"]
        self.assertEqual(bw["calibration"]["n"], 16)
        # Through-origin fit over 16 receipts (4 layers x 2 blocks x 2 workers)
        # with 10 ms each: V = 225 * 3584 B/s = 806.4 kB/s.
        self.assertEqual(bw["calibration"]["kbytes_per_s"], 806.4)
        self.assertEqual(len(bw["per_request"]), 2)
        first = bw["per_request"][0]
        self.assertEqual(first["bottleneck_worker"], "worker0")
        self.assertEqual(first["bytes_total"], 3 * 3584 * 4)
        self.assertEqual(first["compact_bytes_total"], 3 * 512 * 4)
        self.assertEqual(first["compute_ms_total"], 4.0)
        self.assertIsNone(first["cp1_prefill_ms"])

    def test_wire_check_marks_mismatch_false(self):
        # Same 4-layer log but geometry kv_heads=4 -> expansion 14/4 not integral.
        with self.assertRaises(ValueError):
            build_overhead_report(
                self._trace(),
                {"worker0": self._log([3, 2])},
                geometry={"layers": 4, "kv_heads": 4},
            )
        report = build_overhead_report(
            self._trace(),
            {"worker0": self._log([3, 2])},
            geometry={"layers": 4, "head_dim": 48},
        )
        # head_dim=48 -> expanded bptpl=2688; block 2 (7168 B/layer) is not an
        # integer multiple of 2688, so the wire check must fail closed.
        self.assertFalse(report["wire_check"]["expanded_matches"])

    def test_render_markdown_includes_wire_and_bandwidth_sections(self):
        report = build_overhead_report(
            self._trace(),
            {
                "worker0": self._log([3, 2]),
                "worker1": self._log([2, 1]),
            },
            geometry={"layers": 4},
        )
        md = render_overhead_markdown(report)
        self.assertIn("GQA wire check", md)
        self.assertIn("Bandwidth sensitivity", md)
        self.assertIn("expanded_matches=True", md)
        self.assertIn("kbytes_per_s=806.4", md)
        self.assertIn("| 1 | 5 | worker0 | 43008 | 6144 | 4.0 | n/a |", md)
        self.assertIn("| 1 | 100.0 | 434.08 | 65.44 |", md)


if __name__ == "__main__":
    unittest.main()
