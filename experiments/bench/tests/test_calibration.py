"""Unit tests for 013 capacity calibration helpers (FR-1301..FR-1303)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench.calibration import (
    BYTES_PER_MIB,
    DEFAULT_RESERVE_MB,
    DEVICE_PROFILE_SCHEMA,
    LINK_PROFILE_SCHEMA,
    MODEL_REGISTRY,
    build_capacity_ledger,
    build_device_profile,
    build_link_profile,
    correct_timing,
    model_geometry,
    parse_iperf3_json,
    parse_ping,
    parse_ssh_pipe,
    summarize_admission_checks,
    summarize_timing,
)

PING_LINUX = """PING 100.111.242.55 (100.111.242.55) 56(84) bytes of data.
64 bytes from 100.111.242.55: icmp_seq=1 ttl=64 time=4.21 ms
64 bytes from 100.111.242.55: icmp_seq=2 ttl=64 time=5.48 ms
64 bytes from 100.111.242.55: icmp_seq=3 ttl=64 time=6.70 ms

--- 100.111.242.55 ping statistics ---
3 packets transmitted, 3 received, 0% packet loss, time 402ms
rtt min/avg/max/mdev = 4.210/5.463/6.700/1.018 ms
"""

PING_MAC = """PING 100.118.253.68 (100.118.253.68): 56 data bytes
Request timeout for icmp_seq 0
64 bytes from 100.118.253.68: icmp_seq=1 ttl=64 time=12.345 ms
64 bytes from 100.118.253.68: icmp_seq=2 ttl=64 time=14.000 ms

--- 100.118.253.68 ping statistics ---
3 packets transmitted, 2 packets received, 33.3% packet loss
round-trip min/avg/max/stddev = 12.345/13.173/14.000/0.828 ms
"""

IPERF_JSON = json.dumps(
    {
        "end": {
            "sum_received": {
                "bytes": 300000000,
                "seconds": 3.0,
                "bits_per_second": 800000000.0,
            }
        }
    }
)


def _entries():
    return [
        {
            "host": "white",
            "backend": "cuda",
            "device": "RTX 4090",
            "memory_total_mib": 24564,
            "memory_used_mib": 245,
            "memory_free_mib": 23886,
            "system_ram_mib": 91000,
            "cpu": "x",
            "models": [
                {"model_key": "qwen2-0.5b-1m", "weights_bytes": 988097824},
                {"model_key": "qwen2.5-3b-instruct", "weights_bytes": 6171926992},
            ],
            "measured_raw_mib": {"qwen2-0.5b-1m": 22406},
        },
        {
            "host": "mac",
            "backend": "mps",
            "device": "Apple M1 Pro",
            "memory_total_mib": None,
            "memory_free_mib": None,
            "memory_used_mib": None,
            "system_ram_mib": 16384,
            "cpu": "m1",
            "models": [{"model_key": "qwen2-0.5b"}],
        },
    ]


class GeometryTests(unittest.TestCase):
    def test_registry_geometries(self):
        g = model_geometry("qwen2-0.5b")
        self.assertEqual(g["bytes_per_token_per_layer"], 512)
        self.assertEqual(g["bytes_per_token_all_layers"], 12288)
        self.assertEqual(g["max_position_embeddings"], 131072)
        self.assertEqual(model_geometry("qwen2-0.5b-1m")["max_position_embeddings"], 1048576)
        g3 = model_geometry("qwen2.5-3b-instruct")
        self.assertEqual(g3["bytes_per_token_per_layer"], 1024)
        self.assertEqual(g3["bytes_per_token_all_layers"], 36864)
        self.assertEqual(g3["max_position_embeddings"], 32768)
        g7 = model_geometry("qwen2.5-7b-instruct")
        self.assertEqual(g7["bytes_per_token_per_layer"], 2048)
        self.assertEqual(g7["bytes_per_token_all_layers"], 57344)
        self.assertEqual(g7["weights_bytes"], 15231271888)
        self.assertAlmostEqual(g["weights_mib"], 988097824 / BYTES_PER_MIB, places=2)

    def test_unknown_model_fails(self):
        with self.assertRaises(ValueError):
            model_geometry("nope")

    def test_registry_has_expected_models(self):
        self.assertEqual(
            sorted(MODEL_REGISTRY),
            ["qwen2-0.5b", "qwen2-0.5b-1m", "qwen2.5-3b-instruct", "qwen2.5-7b-instruct"],
        )


class ProfileParsingTests(unittest.TestCase):
    def test_parse_ping_linux(self):
        r = parse_ping(PING_LINUX)
        self.assertEqual(r["transmitted"], 3)
        self.assertEqual(r["received"], 3)
        self.assertEqual(r["loss_pct"], 0.0)
        self.assertEqual(r["min_ms"], 4.21)
        self.assertEqual(r["avg_ms"], 5.463)
        self.assertEqual(r["max_ms"], 6.7)

    def test_parse_ping_mac_with_loss(self):
        r = parse_ping(PING_MAC)
        self.assertEqual(r["transmitted"], 3)
        self.assertEqual(r["received"], 2)
        self.assertEqual(r["loss_pct"], 33.33)
        self.assertEqual(r["avg_ms"], 13.173)

    def test_parse_ping_empty_fails(self):
        with self.assertRaises(ValueError):
            parse_ping("")

    def test_parse_iperf_json(self):
        r = parse_iperf3_json(IPERF_JSON)
        self.assertEqual(r["method"], "iperf3")
        self.assertEqual(r["bytes"], 300000000)
        self.assertAlmostEqual(r["bytes_per_s"], 100000000.0)
        self.assertAlmostEqual(r["mb_per_s"], 100.0)
        self.assertAlmostEqual(r["kb_per_s"], 100000.0)

    def test_parse_iperf_invalid(self):
        with self.assertRaises(ValueError):
            parse_iperf3_json("{}")
        with self.assertRaises(ValueError):
            parse_iperf3_json("not json")

    def test_parse_ssh_pipe(self):
        r = parse_ssh_pipe(4 * 1024 * 1024, 2.0)
        self.assertEqual(r["method"], "ssh-pipe")
        self.assertAlmostEqual(r["bytes_per_s"], 2 * 1024 * 1024)
        self.assertAlmostEqual(r["mb_per_s"], 2.0972, places=3)
        with self.assertRaises(ValueError):
            parse_ssh_pipe(0, 1.0)
        with self.assertRaises(ValueError):
            parse_ssh_pipe(10, 0)

    def test_build_device_profile_ok(self):
        prof = build_device_profile(_entries(), captured_at="2026-12-27T00:00:00Z")
        self.assertEqual(prof["schema"], DEVICE_PROFILE_SCHEMA)
        by_host = {d["host"]: d for d in prof["devices"]}
        self.assertEqual(by_host["white"]["raw_capacity_rule"], "cuda_free_vram")
        self.assertEqual(by_host["mac"]["raw_capacity_rule"], "mps_total_ram_over_2")
        self.assertTrue(by_host["white"]["models"]["qwen2-0.5b-1m"]["weights_fit"])
        self.assertTrue(by_host["mac"]["models"]["qwen2-0.5b"]["weights_fit"])

    def test_build_device_profile_fail_closed(self):
        bad = _entries()
        bad[0]["host"] = ""
        with self.assertRaises(ValueError):
            build_device_profile(bad)
        dup = _entries()
        dup[1]["host"] = "white"
        with self.assertRaises(ValueError):
            build_device_profile(dup)
        bad_mps = [dict(_entries()[1], system_ram_mib=None)]
        with self.assertRaises(ValueError):
            build_device_profile(bad_mps)
        bad_raw = _entries()
        bad_raw[0]["measured_raw_mib"] = {"qwen2.5-7b-instruct": 100}
        with self.assertRaises(ValueError):
            build_device_profile(bad_raw)
        with self.assertRaises(ValueError):
            build_device_profile([])

    def test_build_link_profile(self):
        link = build_link_profile(
            [{"a": "white", "b": "pearl", "rtt": {"avg_ms": 5.0}, "bandwidth": {"method": "iperf3", "mb_per_s": 100.0}}]
        )
        self.assertEqual(link["schema"], LINK_PROFILE_SCHEMA)
        self.assertEqual(len(link["pairs"]), 1)
        with self.assertRaises(ValueError):
            build_link_profile([{"a": "x", "b": "x"}])


class TimingTests(unittest.TestCase):
    def setUp(self):
        # Mirrors E2 ring r00000/r00001 shape: coord clock starts at first enqueue.
        self.trace = [
            {"request_id": "r00000", "arrival_ms": 0},
            {"request_id": "r00001", "arrival_ms": 1052},
            {"request_id": "r00002", "arrival_ms": 1927},
        ]
        self.coord = [
            {
                "request_id": 1,
                "enqueued_elapsed_ms": 1529,
                "group_formed_elapsed_ms": 1531,
                "prefill_accepted_elapsed_ms": 35026,
                "completed_elapsed_ms": 38673,
                "prompt_tokens": 105,
            },
            {
                "request_id": 2,
                "enqueued_elapsed_ms": 38674,
                "group_formed_elapsed_ms": 38675,
                "prefill_accepted_elapsed_ms": 69952,
                "completed_elapsed_ms": 72405,
                "prompt_tokens": 102,
            },
            {
                "request_id": 3,
                "enqueued_elapsed_ms": 38675,
                "group_formed_elapsed_ms": 72406,
                "prefill_accepted_elapsed_ms": 84098,
                "completed_elapsed_ms": 87403,
                "prompt_tokens": 38,
            },
        ]
        self.responses = [
            {"trace_request_id": "r00000", "coord_request_id": 1, "send_at_ms": 0, "http_code": 200, "wall_ms": 37161.5, "finish_reason": "length", "usage": {"completion_tokens": 2}},
            {"trace_request_id": "r00001", "coord_request_id": 2, "send_at_ms": 1052, "http_code": 200, "wall_ms": 69835.368, "finish_reason": "length", "usage": {"completion_tokens": 2}},
            {"trace_request_id": "r00002", "coord_request_id": 3, "send_at_ms": 1927, "http_code": 200, "wall_ms": 83958.1, "finish_reason": "length", "usage": {"completion_tokens": 2}},
        ]

    def test_hand_checked_ring(self):
        res = correct_timing(self.trace, self.coord, self.responses)
        self.assertEqual(res["alignment"]["offset_ms"], -1529)
        self.assertEqual(res["alignment"]["matched"], 3)
        r0, r1 = res["requests"][0], res["requests"][1]
        self.assertEqual(r0["enqueued_ms"], 0)
        self.assertEqual(r0["pre_enqueue_wait_ms"], 0)
        self.assertEqual(r0["queue_ms"], 2)
        self.assertEqual(r0["prefill_ms"], 33495)
        self.assertEqual(r0["decode_ms"], 3647)
        self.assertEqual(r0["coordinator_ttft_ms"], 33497)
        self.assertEqual(r0["client_perceived_ttft_ms"], 33497)
        self.assertEqual(r0["coordinator_service_ms"], 37144)
        self.assertEqual(r0["client_perceived_total_ms"], 37144)
        self.assertEqual(r0["residual_ms"], 17.5)
        # r00001 waited before enqueue: trace arrival 1052 -> enqueued 37145.
        self.assertEqual(r1["enqueued_ms"], 37145)
        self.assertEqual(r1["pre_enqueue_wait_ms"], 36093)
        self.assertEqual(r1["coordinator_ttft_ms"], 69952 - 38674)
        self.assertEqual(r1["client_perceived_ttft_ms"], 36093 + 31278)
        self.assertEqual(r1["client_perceived_ttft_ms"], 67371)

    def test_summary_percentiles(self):
        res = correct_timing(self.trace, self.coord, self.responses)
        s = res["summary"]
        self.assertEqual(s["count"], 3)
        self.assertEqual(s["coordinator_ttft_ms"]["count"], 3)
        self.assertEqual(s["coordinator_ttft_ms"]["max"], 45423)
        self.assertIsNotNone(s["client_perceived_ttft_ms"]["p50"])

    def test_unmatched_and_non200_excluded(self):
        responses = self.responses + [
            {"trace_request_id": "r99999", "coord_request_id": 9, "http_code": 200, "wall_ms": 1.0},
            {"trace_request_id": "r00000", "coord_request_id": 1, "http_code": 500, "wall_ms": 1.0},
        ]
        res = correct_timing(self.trace, self.coord, responses)
        self.assertEqual(res["alignment"]["matched"], 3)
        self.assertIn("r99999", res["alignment"]["excluded"])

    def test_fail_closed_no_match(self):
        with self.assertRaises(ValueError):
            correct_timing(self.trace, self.coord, [{"trace_request_id": "x", "coord_request_id": 99}])
        with self.assertRaises(ValueError):
            correct_timing([], self.coord, self.responses)
        with self.assertRaises(ValueError):
            correct_timing(
                [{"request_id": "r00000", "arrival_ms": 0}],
                [{"request_id": 1, "prefill_accepted_elapsed_ms": 10, "completed_elapsed_ms": 20}],
                [{"trace_request_id": "r00000", "coord_request_id": 1, "http_code": 200, "wall_ms": 1.0}],
            )


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.profile = build_device_profile(_entries())

    def test_ledger_white_and_mps(self):
        ledger = build_capacity_ledger(self.profile, reserve_mb=DEFAULT_RESERVE_MB, max_tokens=1)
        rows = {(r["host"], r["model_key"]): r for r in ledger["ledger"]}
        w = rows[("white", "qwen2-0.5b-1m")]
        self.assertEqual(w["raw_capacity_mib"], 22406)
        self.assertEqual(w["raw_source"], "measured_handshake")
        self.assertEqual(w["workspace_mib"], 1536)
        self.assertEqual(w["kv_budget_mib"], 22406 - 1536)
        # floor(20870 MiB / 12288 B) - 1
        self.assertEqual(w["ledger_prompt_ceiling_tokens"], (20870 * BYTES_PER_MIB) // 12288 - 1)
        self.assertEqual(w["model_context_limit"], 1048576)
        self.assertGreater(w["ledger_prompt_ceiling_tokens"], 1048576)
        self.assertEqual(w["binding_wall"], "model_context")
        self.assertEqual(w["effective_max_prompt_tokens"], 1048576)
        # 3B projected from measured 0.5B-1M overhead on white.
        w3 = rows[("white", "qwen2.5-3b-instruct")]
        self.assertIn("projected", w3["raw_source"])
        self.assertEqual(w3["model_context_limit"], 32768)
        self.assertEqual(w3["binding_wall"], "model_context")
        # MPS rule: raw = 16384 / 2 = 8192 regardless of weights.
        m = rows[("mac", "qwen2-0.5b")]
        self.assertEqual(m["raw_capacity_mib"], 8192)
        self.assertIn("mps", m["raw_source"])
        self.assertEqual(m["kv_budget_mib"], 8192 - 1536)
        # Output growth monotonic.
        og = m["output_growth_prompt_ceiling_tokens"]
        self.assertGreater(og["1"], og["128"])
        self.assertEqual(
            og["1"] - og["128"], 127
        )

    def test_binding_model_context_when_ledger_huge(self):
        entries = _entries()
        entries[0]["measured_raw_mib"] = {"qwen2-0.5b-1m": 40000}
        prof = build_device_profile(entries)
        ledger = build_capacity_ledger(prof, reserve_mb=1536, max_tokens=1)
        row = [r for r in ledger["ledger"] if (r["host"], r["model_key"]) == ("white", "qwen2-0.5b-1m")][0]
        self.assertEqual(row["binding_wall"], "model_context")
        self.assertEqual(row["effective_max_prompt_tokens"], 1048576)

    def test_strategy_comparison_single_and_pair(self):
        ledger = build_capacity_ledger(self.profile, reserve_mb=1536, max_tokens=1)
        strata = {(tuple(s["devices"]), s["model_key"]): s for s in ledger["strategy_comparison"]}
        single = strata[(("white",), "qwen2-0.5b-1m")]
        row512 = [r for r in single["scan"] if r["context"] == 512][0]
        self.assertEqual(row512["cp1"]["white"]["verdict"], "accepted")
        self.assertFalse(row512["safe_reject"])
        # No shared model between white and mac in the base fixture -> no pair entry.
        self.assertNotIn((("mac", "white"), "qwen2-0.5b"), strata)
        self.assertNotIn((("white", "mac"), "qwen2-0.5b-1m"), strata)
        # Add a shared model to mac: pair comparison is emitted.
        entries = _entries()
        entries[1]["models"].append({"model_key": "qwen2-0.5b-1m"})
        prof = build_device_profile(entries)
        ledger2 = build_capacity_ledger(prof, reserve_mb=1536, max_tokens=1)
        strata2 = {(tuple(s["devices"]), s["model_key"]): s for s in ledger2["strategy_comparison"]}
        pair2 = strata2[(("white", "mac"), "qwen2-0.5b-1m")]
        self.assertNotIn("status", pair2)
        row_32k = [r for r in pair2["scan"] if r["context"] == 32768][0]
        self.assertEqual(row_32k["cp1"]["verdict"], "accepted")
        self.assertIn("verdict", row_32k["ring_even"])
        self.assertIn("verdict", row_32k["ring_capacity_aware"])
        self.assertFalse(row_32k["safe_reject"])
        self.assertTrue(pair2["ceilings"]["cp1_by_domain"])

    def test_strategy_beyond_context_flag(self):
        entries = _entries()
        entries[1]["models"].append({"model_key": "qwen2-0.5b-1m"})
        prof = build_device_profile(entries)
        ledger = build_capacity_ledger(prof, reserve_mb=1536, max_tokens=1, contexts=[512, 2000000])
        pair = [s for s in ledger["strategy_comparison"] if s["devices"] == ["white", "mac"] and s["model_key"] == "qwen2-0.5b-1m"][0]
        rows = {r["context"]: r for r in pair["scan"]}
        self.assertFalse(rows[512]["beyond_model_context"])
        self.assertTrue(rows[2000000]["beyond_model_context"])
        # 2M > 1M context wall; ledger may still accept -> model_context wall is separate.
        self.assertEqual(pair["context_limit"], 1048576)

    def test_strategy_skipped_without_raw(self):
        entries = _entries()
        entries.append(
            {
                "host": "bare",
                "backend": "cuda",
                "device": "unknown gpu",
                "memory_total_mib": None,
                "memory_free_mib": None,
                "system_ram_mib": 32000,
                "models": [{"model_key": "qwen2-0.5b-1m"}],
            }
        )
        prof = build_device_profile(entries)
        ledger = build_capacity_ledger(
            prof, reserve_mb=1536, max_tokens=1, device_sets=[["white", "bare"]]
        )
        pair = [s for s in ledger["strategy_comparison"] if s["devices"] == ["white", "bare"]][0]
        self.assertEqual(pair["status"], "skipped_no_raw_capacity")
        bare_row = [r for r in ledger["ledger"] if r["host"] == "bare"][0]
        self.assertIsNone(bare_row["raw_capacity_mib"])
        self.assertEqual(bare_row["binding_wall"], "unknown")

    def test_admission_error_summary(self):
        s = summarize_admission_checks(
            [
                {"name": "004", "checked": 4, "mismatches": 0, "skipped": 0, "unparsed_admission_lines": 1},
                {"name": "005", "checked": 15, "mismatches": 0, "skipped": 2},
            ]
        )
        self.assertEqual(s["total_checked"], 19)
        self.assertEqual(s["total_mismatches"], 0)
        self.assertEqual(s["total_skipped"], 2)
        self.assertEqual(s["prediction_error_rate"], 0.0)
        self.assertEqual(summarize_admission_checks([])["prediction_error_rate"], None)

    def test_ledger_fail_closed(self):
        with self.assertRaises(ValueError):
            build_capacity_ledger({"schema": "wrong"})
        with self.assertRaises(ValueError):
            build_capacity_ledger(self.profile, reserve_mb=-1)
        with self.assertRaises(ValueError):
            build_capacity_ledger(self.profile, max_tokens=0)
        with self.assertRaises(ValueError):
            build_capacity_ledger(self.profile, contexts=[])


if __name__ == "__main__":
    unittest.main()
