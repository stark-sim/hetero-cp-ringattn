"""Unit tests for E3 capacity boundary model + scan (008, FR-801)."""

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

from experiments.bench.capacity import (
    BYTES_PER_MIB,
    CAPACITY_SCHEMA_VERSION,
    DEFAULT_CONTEXT_LIMIT,
    CapacityExceeded,
    StandaloneCapacityExceeded,
    allocate_by_capacity,
    assignee_for,
    capacity_geometry,
    capacity_scan,
    evaluate_demand,
    evaluate_standalone_demand,
    frozen_assignee_sequence,
    kv_budgets_bytes,
    plan_chunk_sizes,
    raw_capacity_bytes,
    render_capacity_markdown,
    service_layer_capacities_sd,
    standalone_layer_capacities,
    worker_tickets_mib,
    workspace_bytes,
    write_capacity_report,
)

QWEN_GEOM = {
    "layers": 24,
    "heads": 14,
    "kv_heads": 2,
    "head_dim": 64,
    "elem_bytes": 2,
}


class GeometryBudgetTest(unittest.TestCase):
    def test_qwen_geometry_constants(self):
        geo = capacity_geometry()
        self.assertEqual(geo["bytes_per_token_per_layer"], 512)
        self.assertEqual(geo["bytes_per_token_all_layers"], 12288)
        geo2 = capacity_geometry(QWEN_GEOM)
        self.assertEqual(geo2["bytes_per_token_per_layer"], 512)

    def test_invalid_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            capacity_geometry({"kv_heads": 0})
        with self.assertRaises(ValueError):
            capacity_geometry({"head_dim": -1})
        with self.assertRaises(ValueError):
            capacity_geometry({"elem_bytes": True})

    def test_mib_budget_math(self):
        self.assertEqual(BYTES_PER_MIB, 1048576)
        self.assertEqual(raw_capacity_bytes(8192), 8589934592)
        self.assertEqual(workspace_bytes(1536), 1610612736)
        self.assertEqual(kv_budgets_bytes(8192, 1536), 6979321856)
        self.assertEqual(kv_budgets_bytes(8192, 6000), 2298478592)
        self.assertEqual(worker_tickets_mib(6505, 1536), 4969)
        self.assertEqual(worker_tickets_mib(8192, 6000), 2192)
        # Saturation: reserve larger than raw yields zero.
        self.assertEqual(kv_budgets_bytes(100, 200), 0)
        self.assertEqual(worker_tickets_mib(100, 200), 0)
        with self.assertRaises(ValueError):
            raw_capacity_bytes(0)
        with self.assertRaises(ValueError):
            workspace_bytes(-1)

    def test_raw_004_and_005_worker_fixtures(self):
        # 004 raw cp1_workers_before: [8192, 6125], reserve 6000 -> tickets.
        self.assertEqual(
            [worker_tickets_mib(mb, 6000) for mb in (8192, 6125)], [2192, 125]
        )
        # 005 cp1: [8192, 6485] reserve 1536.
        self.assertEqual(
            [worker_tickets_mib(mb, 1536) for mb in (8192, 6485)], [6656, 4949]
        )
        # 005 ring: [8192, 6505] reserve 1536.
        self.assertEqual(
            [worker_tickets_mib(mb, 1536) for mb in (8192, 6505)], [6656, 4969]
        )


class AllocateChunkTest(unittest.TestCase):
    def test_allocate_matches_rust_cases(self):
        # Cases mirrored from rust/src/capacity.rs unit tests.
        self.assertEqual(allocate_by_capacity(10, [4096, 4096]), [5, 5])
        self.assertEqual(allocate_by_capacity(9, [8192, 4096]), [6, 3])
        chunks = allocate_by_capacity(10, [12288, 4096])
        self.assertEqual(sum(chunks), 10)
        self.assertGreaterEqual(chunks[0], chunks[1])
        self.assertEqual(allocate_by_capacity(14, [4096, 2048, 1024]), [8, 4, 2])
        self.assertEqual(allocate_by_capacity(5, [0, 4096]), [1, 4])
        self.assertEqual(allocate_by_capacity(3, [100, 100, 100]), [1, 1, 1])
        self.assertEqual(allocate_by_capacity(8, [0, 0, 0]), [3, 3, 2])
        self.assertEqual(allocate_by_capacity(11, [8192, 12288]), [4, 7])
        self.assertEqual(allocate_by_capacity(11, [8192, 12288, 6144]), [3, 5, 3])
        self.assertEqual(
            allocate_by_capacity(16, [8192, 20480, 16384]), [3, 7, 6]
        )

    def test_allocate_30k_m03_golden_case(self):
        # coordinator.rs test: tickets [6656, 5097], 30k prompt, max_tokens 20.
        self.assertEqual(
            allocate_by_capacity(30000, [6656, 5097]), [16990, 13010]
        )

    def test_allocate_005_ring_tickets(self):
        # tickets [6656, 4969], prompt 105 -> proportional [60, 45].
        self.assertEqual(allocate_by_capacity(105, [6656, 4969]), [60, 45])

    def test_allocate_invalid_inputs(self):
        with self.assertRaises(ValueError):
            allocate_by_capacity(1, [100, 100])
        with self.assertRaises(ValueError):
            allocate_by_capacity(5, [])
        with self.assertRaises(ValueError):
            allocate_by_capacity(5, [-1, 2])

    def test_plan_chunk_sizes_even(self):
        self.assertEqual(plan_chunk_sizes(5, 2), [3, 2])
        self.assertEqual(plan_chunk_sizes(105, 2), [53, 52])
        self.assertEqual(plan_chunk_sizes(102, 2), [51, 51])
        self.assertEqual(plan_chunk_sizes(39, 2), [20, 19])
        self.assertEqual(plan_chunk_sizes(38, 2), [19, 19])
        self.assertEqual(plan_chunk_sizes(10, 3), [4, 4, 2])
        with self.assertRaises(ValueError) as ctx:
            plan_chunk_sizes(1, 2)
        self.assertIn("domain 1 received 0 tokens", str(ctx.exception))

    def test_plan_chunk_sizes_capacity_aware(self):
        self.assertEqual(
            plan_chunk_sizes(105, 2, capacity_aware=True, tickets=[6656, 4969]),
            [60, 45],
        )
        # capacity_aware with prompt < domains falls back to even path and fails.
        with self.assertRaises(ValueError):
            plan_chunk_sizes(1, 2, capacity_aware=True, tickets=[100, 100])
        # Missing tickets is fail-closed.
        with self.assertRaises(ValueError):
            plan_chunk_sizes(10, 2, capacity_aware=True, tickets=None)
        with self.assertRaises(ValueError):
            plan_chunk_sizes(10, 2, capacity_aware=True, tickets=[5])
        # Zero tickets fall back to even distribution inside allocate.
        self.assertEqual(
            plan_chunk_sizes(8, 3, capacity_aware=True, tickets=[0, 0, 0]),
            [3, 3, 2],
        )


class FrozenScheduleTest(unittest.TestCase):
    def test_005_ring_req1_decode_ledger(self):
        # 005 ring raw req1: tickets [6656, 4969], request_id 1, max_tokens 2,
        # layers 24 -> counts [27, 21] -> d_kv [13824, 10752].
        tickets = [6656, 4969]
        schedule = frozen_assignee_sequence(tickets, 1, 2 * 24)
        self.assertEqual(schedule["counts"], [27, 21])
        self.assertEqual(schedule["phase"], 1)
        self.assertEqual(len(schedule["sequence"]), 48)
        self.assertEqual(sum(schedule["counts"]), 48)
        caps = service_layer_capacities_sd(
            tickets, 1, [53, 52], 2, 24, None
        )
        self.assertEqual([len(row) for row in caps], [24, 24])
        d_kv = [
            sum(caps[d][layer] - [53, 52][d] for layer in range(24)) * 512
            for d in range(2)
        ]
        self.assertEqual(d_kv, [13824, 10752])

    def test_tie_break_smaller_domain_and_phase(self):
        schedule = frozen_assignee_sequence([1, 1], 0, 2)
        self.assertEqual(schedule["counts"], [1, 1])
        self.assertEqual(schedule["sequence"], [0, 1])
        self.assertEqual(schedule["phase"], 0)
        self.assertEqual(assignee_for(schedule, 0, 0, 1), 0)
        self.assertEqual(assignee_for(schedule, 1, 0, 1), 1)
        # request_id 1 shifts phase by 1.
        shifted = frozen_assignee_sequence([1, 1], 1, 2)
        self.assertEqual(shifted["phase"], 1)
        self.assertEqual(assignee_for(shifted, 0, 0, 1), 1)

    def test_owned_sum_per_layer_is_max_tokens(self):
        # Golden shape from coordinator.rs: tickets [1, 3], request 82, 2 tokens.
        tickets = [1, 3]
        caps = service_layer_capacities_sd(tickets, 82, [1, 3], 2, 24, None)
        schedule = frozen_assignee_sequence(tickets, 82, 2 * 24)
        for layer_idx in range(24):
            owned0 = sum(
                1
                for t in range(2)
                if assignee_for(schedule, t, layer_idx, 24) == 0
            )
            owned1 = sum(
                1
                for t in range(2)
                if assignee_for(schedule, t, layer_idx, 24) == 1
            )
            self.assertEqual(caps[0][layer_idx], 1 + owned0)
            self.assertEqual(caps[1][layer_idx], 3 + owned1)
            self.assertEqual(owned0 + owned1, 2)
        total = sum(sum(row) for row in caps)
        self.assertEqual(total, 24 * (1 + 3) + 2 * 24)
        # Headroom adds per-domain per-layer positions.
        with_headroom = service_layer_capacities_sd(
            tickets, 82, [1, 3], 2, 24, [2, 1]
        )
        for layer_idx in range(24):
            self.assertEqual(with_headroom[0][layer_idx], caps[0][layer_idx] + 2)
            self.assertEqual(with_headroom[1][layer_idx], caps[1][layer_idx] + 1)

    def test_schedule_fail_closed(self):
        with self.assertRaises(ValueError):
            frozen_assignee_sequence([], 0, 4)
        with self.assertRaises(ValueError):
            frozen_assignee_sequence([0, 0], 0, 4)
        with self.assertRaises(ValueError):
            frozen_assignee_sequence([1, 1], 0, 0)
        with self.assertRaises(ValueError):
            frozen_assignee_sequence([1, 1], -1, 4)
        with self.assertRaises(ValueError):
            service_layer_capacities_sd([1], 1, [1, 1], 2, 24, None)
        with self.assertRaises(ValueError):
            service_layer_capacities_sd([1, 1], 1, [1, 1], 2, 24, [1])

    def test_assignee_bounds(self):
        schedule = frozen_assignee_sequence([1, 1], 0, 4)
        self.assertIsNotNone(assignee_for(schedule, 1, 0, 2))
        self.assertIsNone(assignee_for(schedule, 0, 1, 1))  # layer out of range
        self.assertIsNone(assignee_for(schedule, 0, 2, 2))  # layer out of range
        self.assertIsNone(assignee_for(schedule, 2, 0, 2))  # ordinal 4 >= 4
        self.assertIsNone(assignee_for(schedule, -1, 0, 2))

    def test_standalone_layer_capacities(self):
        caps = standalone_layer_capacities(64, 3, 24)
        self.assertEqual(caps, [67] * 24)
        self.assertEqual(sum(caps) * 512, 24 * 67 * 512)
        d_kv = (sum(caps) - 24 * 64) * 512
        self.assertEqual(d_kv, 36864)


class EvaluateDemandTest(unittest.TestCase):
    def test_004_standalone_requests_match_raw_log(self):
        raw = [8192, 6125]
        # 004 req1: 64 tokens, max_tokens 3, domain 0.
        est = evaluate_standalone_demand(
            raw, [0, 0], 0, 64, 3, 24, QWEN_GEOM, 6000
        )
        self.assertEqual(est["p_kv_bytes_per_domain"], [786432])
        self.assertEqual(est["d_kv_bytes_per_domain"], [36864])
        self.assertEqual(est["total_kv_bytes_per_domain"], [823296])
        self.assertEqual(est["workspace_bytes_per_domain"], [6291456000])
        # 004 req2: 128 tokens on domain 1 with active [823296, 0].
        est2 = evaluate_standalone_demand(
            raw, [823296, 0], 1, 128, 3, 24, QWEN_GEOM, 6000
        )
        self.assertEqual(est2["p_kv_bytes_per_domain"], [1572864])
        self.assertEqual(est2["d_kv_bytes_per_domain"], [36864])
        self.assertEqual(est2["total_kv_bytes_per_domain"], [1609728])

    def test_004_200k_rejected(self):
        raw = [8192, 6125]
        with self.assertRaises(StandaloneCapacityExceeded) as ctx:
            evaluate_standalone_demand(
                raw, [0, 0], 0, 200000, 1, 24, QWEN_GEOM, 6000
            )
        err = ctx.exception
        self.assertEqual(err.domain, 0)
        self.assertEqual(err.required_kv_bytes, 2457612288)
        self.assertEqual(err.workspace_bytes, 6291456000)
        self.assertEqual(err.capacity_bytes, 8589934592)
        self.assertTrue(
            str(err).startswith("capacity: no single domain fits request: ")
        )
        self.assertIn(
            "KV admission domain 0: active=0 + required_kv=2457612288 + "
            "workspace=6291456000 > capacity=8589934592 bytes",
            str(err),
        )

    def test_005_ring_service_matches_raw_log(self):
        raw = [8192, 6505]
        tickets = [6656, 4969]
        chunks = plan_chunk_sizes(105, 2, capacity_aware=False)
        self.assertEqual(chunks, [53, 52])
        caps = service_layer_capacities_sd(tickets, 1, chunks, 2, 24, None)
        est = evaluate_demand(raw, [0, 0], chunks, caps, QWEN_GEOM, 1536)
        self.assertEqual(est["p_kv_bytes_per_domain"], [651264, 638976])
        self.assertEqual(est["d_kv_bytes_per_domain"], [13824, 10752])
        self.assertEqual(est["workspace_bytes_per_domain"], [1610612736, 1610612736])
        self.assertEqual(est["total_kv_bytes_per_domain"], [665088, 649728])

    def test_one_byte_boundary(self):
        # layers=1, kv_heads=1, head_dim=1, elem=1 -> bptpl=2.
        # capacity 1 MiB, reserve 0, active 0:
        # chunk=1, layer_capacity=524288 -> total = 524288 * 2 = 1048576 exact.
        geom = {"layers": 1, "heads": 1, "kv_heads": 1, "head_dim": 1, "elem_bytes": 1}
        est = evaluate_demand(
            [1], [0], [1], [[524288]], geom, 0
        )
        self.assertEqual(est["total_kv_bytes_per_domain"], [1048576])
        self.assertEqual(est["bytes_per_token_per_layer"], 2)
        with self.assertRaises(CapacityExceeded) as ctx:
            evaluate_demand([1], [1], [1], [[524288]], geom, 0)
        self.assertEqual(ctx.exception.domain, 0)
        self.assertEqual(ctx.exception.active_kv_bytes, 1)
        self.assertEqual(ctx.exception.required_kv_bytes, 1048576)
        self.assertEqual(ctx.exception.workspace_bytes, 0)
        self.assertEqual(ctx.exception.capacity_bytes, 1048576)
        # One extra layer position also rejects.
        with self.assertRaises(CapacityExceeded):
            evaluate_demand([1], [0], [1], [[524289]], geom, 0)

    def test_invalid_layer_plan_and_shapes(self):
        geom = QWEN_GEOM
        with self.assertRaises(ValueError) as ctx:
            evaluate_demand([1], [0], [5], [[4] * 24], geom, 0)
        self.assertIn("chunk 5 tokens exceeds layer capacity 4", str(ctx.exception))
        with self.assertRaises(ValueError):
            evaluate_demand([], [], [], [], geom, 0)
        with self.assertRaises(ValueError):
            evaluate_demand([1, 2], [0], [1, 1], [[1] * 24, [1] * 24], geom, 0)
        with self.assertRaises(ValueError):
            evaluate_demand([1, 2], [0, 0], [1, 1], [[1] * 24], geom, 0)
        with self.assertRaises(ValueError):
            evaluate_demand(
                [1, 2], [0, 0], [1, 1], [[1] * 24, [1] * 23], geom, 0
            )
        with self.assertRaises(ValueError):
            evaluate_standalone_demand([1, 2], [0, 0], 2, 1, 1, 24, geom, 0)
        with self.assertRaises(ValueError):
            evaluate_standalone_demand([1, 2], [0], 0, 1, 1, 24, geom, 0)

    def test_atomic_reject_across_domains(self):
        # Domain 0 would fit by a wide margin, domain 1 exceeds -> rejected.
        raw = [8192, 1]
        with self.assertRaises(CapacityExceeded) as ctx:
            evaluate_demand(
                raw,
                [0, 0],
                [1, 1],
                [[2] * 24, [100] * 24],
                QWEN_GEOM,
                0,
            )
        self.assertEqual(ctx.exception.domain, 1)


class CapacityScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = capacity_scan(
            raw_capacities_mib=[8192, 6505],
            reserve_mb=1536,
            geometry=QWEN_GEOM,
            contexts=[1024, 30000, 131072, 200000, 1048576],
            max_tokens=1,
            request_id=1,
        )

    def test_schema_and_meta(self):
        report = self.report
        self.assertEqual(report["schema"], CAPACITY_SCHEMA_VERSION)
        meta = report["meta"]
        self.assertEqual(meta["bytes_per_token_per_layer"], 512)
        self.assertEqual(meta["bytes_per_token_all_layers"], 12288)
        self.assertEqual(meta["raw_capacities_mib"], [8192, 6505])
        self.assertEqual(meta["reserve_mb"], 1536)
        self.assertEqual(meta["tickets_mib"], [6656, 4969])
        self.assertEqual(meta["context_limit"], DEFAULT_CONTEXT_LIMIT)
        self.assertEqual(meta["source"], "model")
        self.assertIn("MiB", meta["units_note"])

    def test_context_limit_flag(self):
        by_ctx = {row["context"]: row for row in self.report["scan"]}
        self.assertFalse(by_ctx[131072]["beyond_model_context"])
        self.assertTrue(by_ctx[200000]["beyond_model_context"])
        self.assertTrue(by_ctx[1048576]["beyond_model_context"])

    def test_ceilings_analytic_and_ratio(self):
        ceilings = self.report["ceilings"]
        ceilings_map = {c["domain"]: c["max_prompt_tokens"] for c in ceilings["cp1_by_domain"]}
        self.assertEqual(ceilings_map[0], 567977)
        self.assertEqual(ceilings_map[1], 424020)
        self.assertEqual(ceilings["cp1_best_domain"], 0)
        self.assertEqual(ceilings["cp1_max_prompt_tokens"], 567977)
        self.assertEqual(ceilings["ring_capacity_aware_max_prompt_tokens"], 991998)
        self.assertEqual(ceilings["ring_even_max_prompt_tokens"], 848041)
        self.assertAlmostEqual(
            ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"], 1.7465, places=3
        )
        self.assertEqual(ceilings["decode_counts"], [14, 10])
        # Ring-aware ceiling equals the per-domain budget sum minus each
        # domain's decode bytes at 12288 bytes/token.
        counts = ceilings["decode_counts"]
        expected_aware = sum(
            (c["budget_bytes"] - counts[c["domain"]] * 512) // 12288
            for c in ceilings["cp1_by_domain"]
        )
        self.assertEqual(ceilings["ring_capacity_aware_max_prompt_tokens"], expected_aware)

    def test_scan_verdicts_monotone(self):
        rows = self.report["scan"]
        for key in ("cp1", "ring_even", "ring_capacity_aware"):
            verdicts = [row[key]["verdict"] for row in rows]
            # Accepted prefix then rejected suffix.
            seen_rejected = False
            for verdict in verdicts:
                if verdict == "rejected":
                    seen_rejected = True
                elif seen_rejected:
                    self.fail(f"{key} verdict went back to accepted")
        by_ctx = {row["context"]: row for row in rows}
        self.assertEqual(by_ctx[1048576]["cp1"]["verdict"], "rejected")
        self.assertEqual(by_ctx[1048576]["ring_even"]["verdict"], "rejected")
        self.assertEqual(by_ctx[1048576]["ring_capacity_aware"]["verdict"], "rejected")
        self.assertEqual(by_ctx[200000]["ring_capacity_aware"]["verdict"], "accepted")
        self.assertEqual(by_ctx[200000]["cp1"]["verdict"], "accepted")
        # CP=1 row bytes match analytic p/d/total for 1024.
        cp1 = by_ctx[1024]["cp1"]
        self.assertEqual(cp1["p_kv_bytes"], 24 * 1024 * 512)
        self.assertEqual(cp1["d_kv_bytes"], 24 * 1 * 512)
        self.assertEqual(cp1["total_kv_bytes"], cp1["p_kv_bytes"] + cp1["d_kv_bytes"])
        # Ring even chunks split evenly; capacity-aware follows tickets.
        self.assertEqual(by_ctx[1024]["ring_even"]["chunks"], [512, 512])
        self.assertEqual(by_ctx[1024]["ring_capacity_aware"]["chunks"], [586, 438])
        self.assertEqual(
            sum(by_ctx[1024]["ring_capacity_aware"]["chunks"]), 1024
        )
        # d_kv per domain = decode counts * 512.
        self.assertEqual(by_ctx[1024]["ring_even"]["d_kv_bytes"], [7168, 5120])

    def test_ceilings_are_exact_boundaries(self):
        ceilings = self.report["ceilings"]
        raw = [8192, 6505]
        tickets = [6656, 4969]
        geom = QWEN_GEOM
        # CP=1: accepted at ceiling, rejected at ceiling + 1.
        n = ceilings["cp1_max_prompt_tokens"]
        evaluate_standalone_demand(raw, [0, 0], 0, n, 1, 24, geom, 1536)
        with self.assertRaises(StandaloneCapacityExceeded):
            evaluate_standalone_demand(raw, [0, 0], 0, n + 1, 1, 24, geom, 1536)
        # Ring modes: accepted at ceiling, rejected at ceiling + 1.
        for key, aware in (
            ("ring_even_max_prompt_tokens", False),
            ("ring_capacity_aware_max_prompt_tokens", True),
        ):
            limit = ceilings[key]
            for probe, should_fit in ((limit, True), (limit + 1, False)):
                chunks = plan_chunk_sizes(
                    probe, 2, capacity_aware=aware, tickets=tickets
                )
                caps = service_layer_capacities_sd(
                    tickets, 1, chunks, 1, 24, None
                )
                if should_fit:
                    evaluate_demand(raw, [0, 0], chunks, caps, geom, 1536)
                else:
                    with self.assertRaises(CapacityExceeded):
                        evaluate_demand(raw, [0, 0], chunks, caps, geom, 1536)

    def test_ledger_concurrency(self):
        conc = self.report["ledger_concurrency"]
        self.assertIn("not an implemented concurrency limit", conc["note"])
        rows = conc["rows"]
        cp1_1024 = [
            row for row in rows if row["context"] == 1024 and row["mode"] == "cp1"
        ][0]
        self.assertEqual(cp1_1024["total_kv_request_bytes"], 24 * 1025 * 512)
        expected = 6979321856 // (24 * 1025 * 512)
        self.assertEqual(cp1_1024["concurrency_with_budget"], expected)
        ring_rows = [
            row
            for row in rows
            if row["context"] == 1024 and row["mode"] == "ring_capacity_aware"
        ]
        self.assertEqual(len(ring_rows), 1)
        self.assertEqual(len(ring_rows[0]["per_domain"]), 2)

    def test_invalid_scan_inputs(self):
        with self.assertRaises(ValueError):
            capacity_scan(raw_capacities_mib=[8192, 6505], contexts=[1])
        with self.assertRaises(ValueError):
            capacity_scan(raw_capacities_mib=[8192], contexts=[1024])
        with self.assertRaises(ValueError):
            capacity_scan(raw_capacities_mib=[-1, 6505], contexts=[1024])
        with self.assertRaises(ValueError):
            capacity_scan(contexts=[1024, 1024], max_tokens=0)

    def test_markdown_and_writer(self):
        text = render_capacity_markdown(self.report)
        self.assertIn("e3-capacity-v0", text)
        self.assertIn("Capacity scan", text)
        self.assertIn("Ceilings", text)
        self.assertIn("Ledger concurrency", text)
        self.assertIn("991998", text)
        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "cs.json")
            out_md = os.path.join(tmp, "cs.md")
            write_capacity_report(self.report, out_json=out_json, out_md=out_md)
            with open(out_json, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["schema"], CAPACITY_SCHEMA_VERSION)
            with open(out_md, "r", encoding="utf-8") as handle:
                self.assertIn("e3-capacity-v0", handle.read())


class CliCapacityScanTest(unittest.TestCase):
    def test_cli_capacity_scan_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "cs.json")
            out_md = os.path.join(tmp, "cs.md")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.bench.cli",
                    "capacity-scan",
                    "--raw-capacity-mb",
                    "8192,6505",
                    "--reserve-mb",
                    "1536",
                    "--contexts",
                    "1024,30000,200000",
                    "--max-tokens",
                    "1",
                    "--out-json",
                    out_json,
                    "--out-md",
                    out_md,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("ceilings:", proc.stdout)
            self.assertIn("beyond_ctx=True", proc.stdout)
            with open(out_json, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["schema"], CAPACITY_SCHEMA_VERSION)
            self.assertIn("commit", report["meta"])
            self.assertIn("generated_at", report["meta"])
            self.assertTrue(os.path.exists(out_md))

    def test_cli_capacity_scan_rejects_bad_context(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.bench.cli",
                "capacity-scan",
                "--raw-capacity-mb",
                "8192,6505",
                "--contexts",
                "1",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("capacity-scan:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
