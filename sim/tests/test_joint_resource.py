"""Unit + integration tests for sim.joint.resource (FR-1501, S15-1)."""

from __future__ import annotations

import os
import unittest

from sim.joint import RESOURCE_VIEW_SCHEMA_VERSION
from sim.joint.resource import DevicePool, load_pool_from_repo
from sim.joint.schema import JointSchemaError

RAW_DIR = "reports/013-capacity-calibration/raw"


def _model(bpt=12288, ctx=131072):
    return {
        "bytes_per_token_all_layers": bpt,
        "layers": 24,
        "kv_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": ctx,
    }


def _device_profile():
    return {
        "schema": "hcp-device-profile-v0",
        "devices": [
            {
                "host": "mac",
                "backend": "mps",
                "raw_capacity_rule": "mps_total_ram_over_2",
                "system_ram_mib": 16384,
                "measured_raw_mib": {},
                "models": {"0.5b": _model()},
            },
            {
                "host": "white",
                "backend": "cuda",
                "raw_capacity_rule": "cuda_free_vram",
                "memory_total_mib": 24564,
                "memory_used_mib": 678,
                "memory_free_mib": 23886,
                "measured_raw_mib": {"0.5b": 22406},
                "models": {"0.5b": _model(bpt=24576), "3b": _model(bpt=98304)},
            },
            {
                "host": "pearl",
                "backend": "hip",
                "raw_capacity_rule": "rocm_free_vram",
                "memory_free_mib": 16215,
                "measured_raw_mib": {},
                "models": {"0.5b": _model()},
            },
        ],
    }


def _link_profile():
    return {
        "schema": "hcp-link-profile-v0",
        "pairs": [
            {
                "a": "mac",
                "b": "white",
                "bandwidth": {
                    "a_to_b": {"kb_per_s": 50000, "method": "ssh-pipe", "ok": True},
                    "b_to_a": None,
                },
                "rtt": {
                    "from": "mac",
                    "to": "white",
                    "method": "ping",
                    "result": {"avg_ms": 12.5, "min_ms": 9.0, "max_ms": 40.0, "loss_pct": 0.0},
                },
            }
        ],
    }


def _recheck():
    return {
        "schema": "hcp-network-recheck-v0",
        "ping_ms": {
            "white_to_pearl_direct": {"loss_pct": 0.0, "min": 0.3, "avg": 0.4, "max": 1.2},
            "bogus_entry": {"avg": 1.0},
        },
        "iperf3_tailscale_5s_1stream": {
            "white_to_pearl_mbps": [
                {"wire": 1228.7, "recv": 1215.3, "retransmits": 777},
                {"wire": 283.0, "recv": 274.4, "retransmits": 355},
                {"wire": 900.0, "recv": 900.0, "retransmits": 0},
            ],
            "pearl_to_white_mbps": [{"wire": 2200.0, "recv": 2190.0, "retransmits": 0}],
            "white_to_pearl_4stream_mbps": [{"wire": 1500.0, "recv": 1490.0}],
            "nonsense": "not-a-sample-list",
        },
        "iperf3_direct_white_to_pearl_192_168_100_2": [
            {"wire": 2358.2, "recv": 2353.3, "retransmits": 0},
            {"wire": 2360.1, "recv": 2352.1, "retransmits": 0},
        ],
        "iperf3_mac_to_gpu_tailscale_2s": {
            "mac_to_white": {"wire_mbps": 4.7, "recv_mbps": 3.9},
        },
    }


def _pool(**kwargs):
    return DevicePool.from_profile(
        _device_profile(),
        link_profile=_link_profile(),
        recheck=kwargs.pop("recheck", _recheck()),
        **kwargs,
    )


class DeviceIngestTests(unittest.TestCase):
    def test_rejects_bad_profile(self):
        with self.assertRaises(JointSchemaError):
            DevicePool().ingest_device_profile({"schema": "nope"})
        bad = _device_profile()
        bad["devices"][0]["backend"] = "npu"
        with self.assertRaises(JointSchemaError):
            DevicePool().ingest_device_profile(bad)
        bad = _device_profile()
        bad["devices"].append(dict(bad["devices"][0], host="mac"))
        with self.assertRaises(JointSchemaError):
            DevicePool().ingest_device_profile(bad)
        bad = _device_profile()
        bad["devices"][0]["models"] = {"0.5b": {"layers": 24}}
        with self.assertRaises(JointSchemaError):
            DevicePool().ingest_device_profile(bad)

    def test_reserve_validation(self):
        with self.assertRaises(JointSchemaError):
            DevicePool(reserve_mb=-1)
        with self.assertRaises(JointSchemaError):
            DevicePool(reserve_mb=True)

    def test_device_ids_and_supports(self):
        pool = _pool()
        self.assertEqual(pool.device_ids(), ["mac", "pearl", "white"])
        self.assertTrue(pool.supports("white", "3b"))
        self.assertFalse(pool.supports("mac", "3b"))
        with self.assertRaises(JointSchemaError):
            pool.model_info("unknown", "0.5b")
        with self.assertRaises(JointSchemaError):
            pool.model_info("mac", "3b")


class RawCapacityTests(unittest.TestCase):
    def test_resolution_order(self):
        pool = _pool()
        # measured probe wins over the cuda_free_vram rule
        raw = pool.raw_mib("white", "0.5b")
        self.assertEqual(raw["value_mib"], 22406.0)
        self.assertEqual(raw["source"], "measured:013_probe")
        # rule fallback for mac
        raw = pool.raw_mib("mac", "0.5b")
        self.assertEqual(raw["value_mib"], 8192.0)
        self.assertEqual(raw["source"], "rule:mps_total_ram_over_2")
        # rocm free fallback
        raw = pool.raw_mib("pearl", "0.5b")
        self.assertEqual(raw["value_mib"], 16215.0)

    def test_fail_closed_without_any_source(self):
        profile = _device_profile()
        ghost = {
            "host": "ghost",
            "backend": "cuda",
            "raw_capacity_rule": "cuda_free_vram",
            "memory_free_mib": None,
            "measured_raw_mib": {},
            "models": {"0.5b": _model()},
        }
        profile["devices"].append(ghost)
        pool = DevicePool.from_profile(profile, recheck=None)
        with self.assertRaises(JointSchemaError):
            pool.raw_mib("ghost", "0.5b")
        # snapshot must not raise, only record the error for that model
        snap = pool.snapshot(0)
        ghost_view = next(d for d in snap["devices"] if d["device_id"] == "ghost")
        self.assertIsNone(ghost_view["models"]["0.5b"]["raw_capacity_mib"])
        self.assertIn("error", ghost_view["models"]["0.5b"])

    def test_kv_budget_and_ledger_agreement(self):
        ledger = {
            "ledger": [
                {"host": "mac", "model_key": "0.5b", "raw_capacity_mib": 8192,
                 "raw_source": "rule:mps_total_ram_over_2", "kv_budget_mib": 6656},
                {"host": "white", "model_key": "0.5b", "raw_capacity_mib": 20000,
                 "raw_source": "measured:p2", "kv_budget_mib": 18464},
            ]
        }
        pool = _pool(capacity_ledger=ledger)
        budget = pool.kv_budget_mib("mac", "0.5b")
        self.assertEqual(budget["value_mib"], 6656.0)
        self.assertTrue(budget["ledger_agrees"])
        self.assertEqual(budget["reserve_mb"], 1536)
        # measured probe still beats a (disagreeing) measured ledger row
        budget = pool.kv_budget_mib("white", "0.5b")
        self.assertEqual(budget["raw_mib"], 22406.0)
        self.assertFalse(budget["ledger_agrees"])

    def test_measured_leder_fallback_when_no_probe(self):
        profile = _device_profile()
        for d in profile["devices"]:
            if d["host"] == "white":
                d["measured_raw_mib"] = {}
        pool = DevicePool.from_profile(
            profile,
            capacity_ledger={"ledger": [
                {"host": "white", "model_key": "0.5b", "raw_capacity_mib": 21000,
                 "raw_source": "measured:p1", "kv_budget_mib": 19464},
            ]},
            recheck=None,
        )
        raw = pool.raw_mib("white", "0.5b")
        self.assertEqual(raw["source"], "measured:013_ledger")
        self.assertEqual(raw["value_mib"], 21000.0)


class LinkTests(unittest.TestCase):
    def test_profile_bandwidth_and_directionality(self):
        pool = _pool(recheck=None)
        samples = pool.link_samples("mac", "white")
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["bytes_per_s"], 50000 * 1000.0)
        self.assertEqual(samples[0]["path"], "013_profile")
        # reverse direction was null in the profile: no invented mirror
        self.assertEqual(pool.link_samples("white", "mac"), [])
        self.assertIsNone(pool.link_summary("white", "mac"))

    def test_rtt_recorded_for_measured_direction_only(self):
        pool = _pool(recheck=None)
        summary = pool.link_summary("mac", "white")
        self.assertEqual(summary["rtt"]["avg_ms"], 12.5)
        self.assertEqual(pool.link_pairs(), [("mac", "white")])

    def test_recheck_median_and_paths(self):
        pool = _pool()
        summary = pool.link_summary("white", "pearl", path="tailscale")
        rates = [s["bytes_per_s"] for s in pool.link_samples("white", "pearl")
                 if s["path"] == "tailscale"]
        # 1stream recv (1215.3, 274.4, 900.0) plus 4stream recv 1490.0
        self.assertEqual(len(rates), 4)
        self.assertEqual(summary["n_samples"], 4)
        expected_median = (900.0 * 125000.0 + 1215.3 * 125000.0) / 2
        self.assertEqual(summary["bytes_per_s_median"], expected_median)
        self.assertEqual(summary["bytes_per_s_min"], 274.4 * 125000.0)
        self.assertEqual(summary["bytes_per_s_max"], 1490.0 * 125000.0)
        direct = pool.link_summary("white", "pearl", path="direct")
        self.assertEqual(direct["n_samples"], 2)
        # 4stream key must not poison the destination name
        self.assertTrue(all(s["path"] in ("tailscale", "direct")
                            for s in pool.link_samples("white", "pearl")))
        self.assertEqual(pool.link_samples("pearl", "4stream"), [])

    def test_recheck_directionality_preserved(self):
        pool = _pool()
        pw = pool.link_summary("pearl", "white", path="tailscale")
        self.assertEqual(pw["n_samples"], 1)
        self.assertEqual(pw["bytes_per_s_median"], 2190.0 * 125000.0)

    def test_recheck_ping_and_mac_samples(self):
        pool = _pool()
        rtt = pool.link_summary("white", "pearl")["rtt"] if pool.link_summary("white", "pearl") else None
        # ping white_to_pearl_direct set rtt on that direction
        entry_rtt = pool._links[("white", "pearl")]["rtt"]
        self.assertEqual(entry_rtt["avg_ms"], 0.4)
        self.assertEqual(entry_rtt["path"], "direct")
        self.assertIsNotNone(rtt)
        mac = pool.link_samples("mac", "white")
        self.assertTrue(any(s["method"] == "iperf3_2s" for s in mac))

    def test_unknown_recheck_keys_skipped(self):
        pool = _pool()
        self.assertIn("ping_ms.bogus_entry", pool.recheck_skipped_keys)
        self.assertIn("iperf3_ts.nonsense", pool.recheck_skipped_keys)

    def test_bad_recheck_schema(self):
        with self.assertRaises(JointSchemaError):
            DevicePool().ingest_recheck({"schema": "hcp-network-recheck-v9"})


class PendingNodeTests(unittest.TestCase):
    def test_pending_has_no_capacity(self):
        pool = _pool()
        pool.add_pending_node("thor128g", "rented node, not yet profiled")
        self.assertEqual(pool.pending_node_ids(), ["thor128g"])
        self.assertNotIn("thor128g", pool.device_ids())
        snap = pool.snapshot(10)
        pending = snap["pending_nodes"][0]
        self.assertEqual(pending["status"], "profile_pending")
        self.assertEqual(set(pending), {"device_id", "status", "note"})
        with self.assertRaises(JointSchemaError):
            pool.add_pending_node("thor128g", "again")
        with self.assertRaises(JointSchemaError):
            pool.add_pending_node("white", "already a device")
        with self.assertRaises(JointSchemaError):
            pool.add_pending_node("x", "")


class SpeedProfileTests(unittest.TestCase):
    def _calibration(self):
        return {"profiles": {"4090": {"intercept_ms": 120.0, "ms_per_token": 0.02,
                                      "decode_ms_per_step": 30.0}}}

    def test_attach_and_lookup(self):
        pool = _pool()
        pool.attach_speed_profiles({"white": "4090"}, self._calibration())
        speed = pool.speed_profile("white")
        self.assertEqual(speed["profile"], "4090")
        self.assertEqual(speed["ms_per_token"], 0.02)
        self.assertIsNone(pool.speed_profile("mac"))

    def test_attach_validation(self):
        pool = _pool()
        with self.assertRaises(JointSchemaError):
            pool.attach_speed_profiles({"white": "missing"}, self._calibration())
        with self.assertRaises(JointSchemaError):
            pool.attach_speed_profiles({"unknown": "4090"}, self._calibration())
        broken = {"profiles": {"4090": {"intercept_ms": 1.0, "ms_per_token": 2.0}}}
        with self.assertRaises(JointSchemaError):
            pool.attach_speed_profiles({"white": "4090"}, broken)


class OccupancyTests(unittest.TestCase):
    def test_commit_release_bookkeeping(self):
        pool = _pool()
        pool.commit("t1", {"white": 1024.0, "mac": 512})
        pool.commit("t2", {"white": 256.5})
        self.assertEqual(pool.used_mib("white"), 1280.5)
        self.assertEqual(pool.active_count("white"), 2)
        self.assertEqual(pool.active_count("mac"), 1)
        pool.release("t2")
        self.assertEqual(pool.used_mib("white"), 1024.0)
        self.assertEqual(pool.active_count("white"), 1)

    def test_errors(self):
        pool = _pool()
        with self.assertRaises(JointSchemaError):
            pool.commit("", {"white": 1})
        with self.assertRaises(JointSchemaError):
            pool.commit("t1", {})
        with self.assertRaises(JointSchemaError):
            pool.commit("t1", {"ghost": 10})
        with self.assertRaises(JointSchemaError):
            pool.commit("t1", {"white": -5})
        with self.assertRaises(JointSchemaError):
            pool.commit("t1", {"white": True})
        pool.commit("t1", {"white": 10})
        with self.assertRaises(JointSchemaError):
            pool.commit("t1", {"white": 20})
        with self.assertRaises(JointSchemaError):
            pool.release("t9")
        with self.assertRaises(JointSchemaError):
            pool.used_mib("ghost")


class SnapshotTests(unittest.TestCase):
    def test_snapshot_shape_and_validation(self):
        pool = _pool()
        snap = pool.snapshot(1234)
        self.assertEqual(snap["schema"], RESOURCE_VIEW_SCHEMA_VERSION)
        self.assertEqual(snap["now_ms"], 1234)
        self.assertEqual([d["device_id"] for d in snap["devices"]],
                         ["mac", "pearl", "white"])
        white = next(d for d in snap["devices"] if d["device_id"] == "white")
        self.assertEqual(sorted(white["models"]), ["0.5b", "3b"])
        self.assertEqual(white["models"]["0.5b"]["kv_budget_mib"], 22406.0 - 1536)
        with self.assertRaises(JointSchemaError):
            pool.snapshot(-1)
        with self.assertRaises(JointSchemaError):
            pool.snapshot(True)

    def test_canonical_bytes_replay_identical(self):
        first = _pool()
        second = _pool()
        first.commit("t1", {"white": 2048.0})
        second.commit("t1", {"white": 2048.0})
        self.assertEqual(first.canonical_bytes(99), second.canonical_bytes(99))
        self.assertNotEqual(first.canonical_bytes(99), first.canonical_bytes(100))
        # occupancy changes must alter the digest
        first.release("t1")
        self.assertNotEqual(first.canonical_bytes(99), second.canonical_bytes(99))


@unittest.skipUnless(
    os.path.exists(os.path.join(RAW_DIR, "device_profile.json")),
    "013 raw artifacts not present",
)
class RepoIntegrationTests(unittest.TestCase):
    def test_load_pool_from_repo(self):
        pool = load_pool_from_repo(RAW_DIR)
        self.assertEqual(pool.device_ids(), ["laptop", "mac", "pearl", "white"])
        budget = pool.kv_budget_mib("mac", "qwen2-0.5b")
        self.assertEqual(budget["value_mib"], 6656.0)
        self.assertTrue(budget["ledger_agrees"])
        paths = {s["path"] for s in pool.link_samples("white", "pearl")}
        self.assertIn("direct", paths)
        self.assertIn("tailscale", paths)
        direct = pool.link_summary("white", "pearl", path="direct")
        self.assertGreater(direct["bytes_per_s_median"], 2000 * 125000.0)
        # snapshot over real data must be byte-stable
        self.assertEqual(pool.canonical_bytes(0), load_pool_from_repo(RAW_DIR).canonical_bytes(0))


if __name__ == "__main__":
    unittest.main()
