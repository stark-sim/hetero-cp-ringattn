"""Hand-computed unit tests for sim.joint.cost (FR-1502, S15-2).

Fixture arithmetic is deliberately exact: bpt = 1,032,192 B/token (63/64 MiB),
link median = 516,096,000 B/s so the 600-token ring tail is exactly 100 ms.
"""

from __future__ import annotations

import unittest

from sim.joint import ESTIMATE_SCHEMA_VERSION
from sim.joint.cost import (
    calibrate_profiles,
    estimate,
    link_rate,
    term_errors,
)
from sim.joint.resource import DevicePool
from sim.joint.schema import (
    JointSchemaError,
    make_inference_task,
    make_plan_candidate,
    make_rl_stage_task,
)

BPT = 1_032_192  # 0.984375 MiB per token
RATE_KB = 516_096  # kb_per_s -> 516,096,000 B/s median


def _device_profile():
    geom = {
        "bytes_per_token_all_layers": BPT,
        "layers": 24,
        "max_position_embeddings": 200000,
        "weights_mib": 1000,
    }
    return {
        "schema": "hcp-device-profile-v0",
        "devices": [
            {
                "host": "fast",
                "backend": "cuda",
                "raw_capacity_rule": "cuda_free_vram",
                "memory_free_mib": 8192,
                "measured_raw_mib": {"m": 8192},
                "models": {"m": dict(geom)},
            },
            {
                "host": "slow",
                "backend": "cuda",
                "raw_capacity_rule": "cuda_free_vram",
                "memory_free_mib": 4096,
                "measured_raw_mib": {"m": 4096},
                "models": {"m": dict(geom)},
            },
            {
                "host": "heavy",
                "backend": "cuda",
                "raw_capacity_rule": "cuda_free_vram",
                "memory_free_mib": 4096,
                "measured_raw_mib": {"m": 4096},
                "models": {"m": dict(geom, weights_mib=9000)},
            },
        ],
    }


def _link_profile():
    return {
        "schema": "hcp-link-profile-v0",
        "pairs": [
            {
                "a": "fast",
                "b": "slow",
                "bandwidth": {
                    "a_to_b": {"kb_per_s": RATE_KB, "method": "ssh-pipe", "ok": True},
                    "b_to_a": {"kb_per_s": RATE_KB, "method": "ssh-pipe", "ok": True},
                },
                "rtt": {},
            }
        ],
    }


def _recheck():
    return {
        "schema": "hcp-network-recheck-v0",
        "ping_ms": {
            "fast_to_slow_tailscale": {"loss_pct": 0.0, "min": 1.0, "avg": 2.0, "max": 3.0},
        },
        "iperf3_tailscale_5s_1stream": {
            # pushes fast->slow median to 516,096,000 (with the 013 sample)
            # and min to 303,984,000 -> risk scale 1.7 on that direction
            "fast_to_slow_mbps": [
                {"wire": 2432.0, "recv": 2431.872, "retransmits": 10},
                {"wire": 8107.0, "recv": 8106.24, "retransmits": 0},
            ],
        },
    }


def _ledger():
    return {"ledger": [
        {"host": "fast", "model_key": "m", "raw_capacity_mib": 8192,
         "raw_source": "measured:p1", "workspace_mib": 10, "kv_budget_mib": 6656},
        {"host": "slow", "model_key": "m", "raw_capacity_mib": 4096,
         "raw_source": "measured:p1", "workspace_mib": 10, "kv_budget_mib": 2560},
    ]}


CALIBRATION = {"profiles": {
    "f": {"intercept_ms": 100.0, "ms_per_token": 1.0, "decode_ms_per_step": 10.0},
    "s": {"intercept_ms": 200.0, "ms_per_token": 2.0, "decode_ms_per_step": 20.0},
}}

RING = {"layers": 24, "wire_bytes_per_token_per_layer": 3584,
        "prefill_compute_ms": 57.515, "decode_compute_ms": None}


def _pool(with_recheck=True):
    pool = DevicePool.from_profile(
        _device_profile(),
        link_profile=_link_profile(),
        capacity_ledger=_ledger(),
        recheck=_recheck() if with_recheck else None,
        reserve_mb=1536,
    )
    pool.attach_speed_profiles({"fast": "f", "slow": "s"}, CALIBRATION)
    return pool


def _inference(task_id="t1", prompt=1000, output=11, slo_ttft=None, arrival=0):
    return make_inference_task(task_id, arrival, "m", prompt, output,
                               slo_ttft_ms=slo_ttft, load_class="batch")


class LinkRateTests(unittest.TestCase):
    def test_median_min_and_source(self):
        pool = _pool()
        med = link_rate(pool, "fast", "slow", stat="median")
        self.assertEqual(med["bytes_per_s"], RATE_KB * 1000.0)
        self.assertEqual(med["source"], "measured")  # recheck samples present
        worst = link_rate(pool, "fast", "slow", stat="min")
        self.assertEqual(worst["bytes_per_s"], 2431.872 * 125000.0)
        self.assertIsNone(link_rate(pool, "slow", "fast", path="direct"))
        self.assertIsNone(link_rate(pool, "fast", "nobody"))
        with self.assertRaises(JointSchemaError):
            link_rate(pool, "fast", "slow", stat="mean")


class StandaloneEstimateTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = _inference()
        self.plan = make_plan_candidate("c1", "t1", "standalone", devices=["fast"],
                                        predicted={"queue_ms": 0, "finish_ms": 1,
                                                   "mem_peak_mib": 1})

    def test_hand_computed_numbers(self):
        est = estimate(self.task, self.plan, self.pool, 0)
        self.assertTrue(est["feasible"], est.get("reject_reasons"))
        self.assertEqual(est["schema"], ESTIMATE_SCHEMA_VERSION)
        t = est["terms"]
        # prefill 100 + 1.0*1000 = 1100; decode (11-1)*10 = 100
        self.assertAlmostEqual(t["compute_ms"], 1200.0, places=6)
        self.assertEqual(t["comm_ms"], 0.0)
        self.assertEqual(t["sync_ms"], 0.0)
        self.assertAlmostEqual(t["finish_ms"], 1200.0, places=6)
        # (1000+11) * 63/64 MiB + workspace 10
        self.assertAlmostEqual(t["mem_peak_mib"], 1011 * 0.984375 + 10, places=6)
        self.assertAlmostEqual(t["occupied_device_seconds"], 1.2, places=6)
        self.assertAlmostEqual(
            est["per_device"]["fast"]["first_token_ms"], 1100.0, places=6)

    def test_queue_shifts_finish_only(self):
        est = estimate(self.task, self.plan, self.pool, 0, queue_ms=150.0)
        self.assertAlmostEqual(est["terms"]["finish_ms"], 1350.0, places=6)
        self.assertAlmostEqual(est["terms"]["compute_ms"], 1200.0, places=6)

    def test_unknown_device_is_reject_reason(self):
        plan = make_plan_candidate("c2", "t1", "standalone", devices=["ghost"],
                                   predicted={"finish_ms": 1, "mem_peak_mib": 1})
        est = estimate(self.task, plan, self.pool, 0)
        self.assertFalse(est["feasible"])
        self.assertIn("device_unknown:ghost", est["reject_reasons"])

    def test_missing_speed_profile(self):
        pool = DevicePool.from_profile(
            _device_profile(), link_profile=_link_profile(),
            capacity_ledger=_ledger(), recheck=None, reserve_mb=1536,
        )
        est = estimate(self.task, self.plan, pool, 0)
        self.assertFalse(est["feasible"])
        self.assertIn("speed_profile_pending:fast", est["reject_reasons"])

    def test_model_unprofiled(self):
        task = make_inference_task("t1", 0, "unheard-model", 10, 1)
        est = estimate(task, self.plan, self.pool, 0)
        self.assertIn("model_unprofiled:fast/unheard-model", est["reject_reasons"])

    def test_weights_exceed_raw_capacity(self):
        plan = make_plan_candidate("c3", "t1", "standalone", devices=["heavy"],
                                   predicted={"finish_ms": 1, "mem_peak_mib": 1})
        est = estimate(self.task, plan, self.pool, 0)
        self.assertTrue(any(r.startswith("weights_exceed_raw_capacity:heavy")
                            for r in est["reject_reasons"]))

    def test_kv_budget_exceeded_after_occupancy(self):
        self.pool.commit("hog", {"fast": 6100.0})
        est = estimate(self.task, self.plan, self.pool, 0)
        self.assertFalse(est["feasible"])
        self.assertTrue(any(r.startswith("kv_budget_exceeded:fast")
                            for r in est["reject_reasons"]))

    def test_context_wall(self):
        task = _inference(prompt=200000, output=1)
        est = estimate(task, self.plan, self.pool, 0)
        self.assertTrue(any(r.startswith("context_wall_exceeded:fast")
                            for r in est["reject_reasons"]))

    def test_slots_limit(self):
        est = estimate(self.task, self.plan, self.pool, 0,
                       slots_available={"fast": 0})
        self.assertIn("slots_exceeded:fast", est["reject_reasons"])

    def test_workspace_fail_closed_then_projected(self):
        pool = DevicePool.from_profile(_device_profile(), link_profile=_link_profile(),
                                       recheck=None, reserve_mb=1536)
        pool.attach_speed_profiles({"fast": "f", "slow": "s"}, CALIBRATION)
        est = estimate(self.task, self.plan, pool, 0)
        self.assertIn("workspace_profile_pending:fast/m", est["reject_reasons"])
        est = estimate(self.task, self.plan, pool, 0, allow_projected=True)
        self.assertTrue(est["feasible"], est.get("reject_reasons"))
        self.assertEqual(est["params"]["fast.workspace_mib"]["source"], "projected")

    def test_provenance_tags(self):
        est = estimate(self.task, self.plan, self.pool, 0)
        params = est["params"]
        self.assertEqual(params["fast.ms_per_token"]["source"], "e7-calibration")
        self.assertEqual(params["fast.weights_mib"]["source"], "measured")
        self.assertEqual(params["fast.kv_budget_mib"]["source"], "measured")
        self.assertEqual(params["fast.workspace_mib"]["source"], "measured")

    def test_slo_risk_and_score(self):
        task = _inference(slo_ttft=1000)
        est = estimate(task, self.plan, self.pool, 0, lam=1.0, mu=2.0,
                       pending_tasks={"fast": 3})
        self.assertAlmostEqual(est["risk_ms"], 100.0, places=6)  # ttft 1100 > 1000
        self.assertAlmostEqual(est["externality_ms"], 1200.0 * 3, places=6)
        self.assertAlmostEqual(est["score_ms"],
                               1200.0 + 1.0 * 3600.0 + 2.0 * 100.0, places=6)


class IntraTaskEstimateTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = _inference()
        self.plan = make_plan_candidate(
            "ci", "t1", "intra_task", devices=["fast", "slow"], chunks=[600, 400],
            predicted={"queue_ms": 0, "finish_ms": 1, "mem_peak_mib": 1, "comm_ms": 1},
        )

    def test_critical_path_uses_max_not_sum(self):
        est = estimate(self.task, self.plan, self.pool, 0, ring=RING)
        t = est["terms"]
        self.assertTrue(est["feasible"], est.get("reject_reasons"))
        # prefill max(700, 1000)=1000, decode 10*max(10,20)=200 -> NOT 1700+...
        self.assertAlmostEqual(t["compute_ms"], 1200.0, places=6)
        # tail comm 600 tokens * 3584 * 24 / 516,096,000 B/s = 100 ms exactly
        comm_step = 43_008 / (RATE_KB * 1000.0) * 1000.0
        self.assertAlmostEqual(t["comm_ms"], 100.0 + comm_step * 10, places=4)
        self.assertAlmostEqual(t["sync_ms"], 2.0, places=6)  # (k-1)*rtt 2 ms
        self.assertAlmostEqual(
            t["finish_ms"], t["queue_ms"] + t["compute_ms"] + t["comm_ms"]
            + t["sync_ms"], places=4)
        self.assertAlmostEqual(t["mem_peak_mib"], 611 * 0.984375 + 10, places=6)
        self.assertEqual(est["per_device"]["fast"]["chunk_tokens"], 600)
        self.assertEqual(est["per_device"]["slow"]["chunk_tokens"], 400)

    def test_missing_ring_profile(self):
        est = estimate(self.task, self.plan, self.pool, 0)
        self.assertIn("ring_profile_pending", est["reject_reasons"])

    def test_missing_link_profile(self):
        pool = DevicePool.from_profile(_device_profile(), capacity_ledger=_ledger(),
                                       reserve_mb=1536)
        pool.attach_speed_profiles({"fast": "f", "slow": "s"}, CALIBRATION)
        est = estimate(self.task, self.plan, pool, 0, ring=RING)
        self.assertIn("link_profile_pending:fast->slow", est["reject_reasons"])

    def test_chunks_mismatch(self):
        plan = make_plan_candidate(
            "cbad", "t1", "intra_task", devices=["fast", "slow"], chunks=[600, 300],
            predicted={"finish_ms": 1, "mem_peak_mib": 1},
        )
        est = estimate(self.task, plan, self.pool, 0, ring=RING)
        self.assertIn("chunks_mismatch:900!=1000", est["reject_reasons"])

    def test_bandwidth_risk_from_distribution(self):
        est = estimate(self.task, self.plan, self.pool, 0, ring=RING)
        # median/min on fast->slow drives the worst-rate comm inflation
        scale = (RATE_KB * 1000.0) / (2431.872 * 125000.0)
        expected_extra = est["terms"]["comm_ms"] * (scale - 1.0)
        self.assertAlmostEqual(est["risk_ms"], expected_extra, places=4)
        self.assertGreater(est["risk_ms"], 0.0)

    def test_no_risk_when_no_recheck_spread(self):
        pool = _pool(with_recheck=False)
        est = estimate(self.task, self.plan, pool, 0, ring=RING)
        self.assertTrue(est["feasible"], est.get("reject_reasons"))
        self.assertEqual(est["risk_ms"], 0.0)


class StageSplitTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = make_rl_stage_task("r1", "rollout", samples=10,
                                       prompt_tokens=10, max_output_tokens=5,
                                       deadline_ms=None)
        self.plan = make_plan_candidate(
            "cs", "r1", "stage_split", devices=["fast", "slow"],
            placements={"rollout": "fast", "reward": "slow", "data": "slow",
                        "update": "fast"},
            predicted={"finish_ms": 1, "mem_peak_mib": 1},
        )

    def test_stage_costs_and_migration(self):
        stage_ms = {"reward": 300.0, "data": 50.0, "update": 900.0}
        est = estimate(self.task, self.plan, self.pool, 0, model_key="m",
                       stage_ms=stage_ms)
        t = est["terms"]
        self.assertTrue(est["feasible"], est.get("reject_reasons"))
        # rollout: prefill 100+100=200, decode steps (50-10)*10=400 -> 600
        # + reward 300 + data 50 + update 900
        self.assertAlmostEqual(t["compute_ms"], 1850.0, places=6)
        # rollout->reward crosses devices: 50 out tokens * BPT / 516,096,000 B/s
        self.assertAlmostEqual(t["migrate_ms"], 100.0, places=6)
        self.assertAlmostEqual(t["finish_ms"], 1950.0, places=6)
        self.assertAlmostEqual(t["occupied_device_seconds"], 1.85, places=6)
        self.assertEqual(est["per_device"]["fast"]["stages"], ["rollout", "update"])
        self.assertEqual(est["params"]["reward.stage_ms"]["source"], "calibrated")

    def test_missing_stage_ms_rejects_only_for_active_stage(self):
        task = make_rl_stage_task("r2", "update", samples=0, prompt_tokens=0,
                                  max_output_tokens=0)
        plan = make_plan_candidate(
            "cs2", "r2", "stage_split", devices=["fast"],
            placements={"update": "fast"},
            predicted={"finish_ms": 1, "mem_peak_mib": 1},
        )
        est = estimate(task, plan, self.pool, 0, stage_ms={})
        self.assertIn("stage_ms_profile_pending:update", est["reject_reasons"])

    def test_rollout_requires_model_key(self):
        with self.assertRaises(JointSchemaError):
            estimate(self.task, self.plan, self.pool, 0,
                     stage_ms={"reward": 1, "data": 1, "update": 1})


class DeferRejectTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = _inference()

    def test_defer(self):
        plan = make_plan_candidate("cd", "t1", "defer", ready_ms=1200)
        est = estimate(self.task, plan, self.pool, 0)
        self.assertTrue(est["feasible"])
        self.assertEqual(est["terms"]["finish_ms"], 1200.0)
        self.assertEqual(est["score_ms"], 1200.0)

    def test_reject(self):
        plan = make_plan_candidate("cr", "t1", "reject", reject_reason="capacity_exceeded")
        est = estimate(self.task, plan, self.pool, 0)
        self.assertFalse(est["feasible"])
        self.assertIn("reject_candidate:capacity_exceeded", est["reject_reasons"])
        self.assertIsNone(est["score_ms"])


class EstimateGuardsTests(unittest.TestCase):
    def test_cross_task_plan_rejected(self):
        pool = _pool()
        task = _inference("t1")
        plan = make_plan_candidate("c", "other", "standalone", devices=["fast"],
                                   predicted={"finish_ms": 1, "mem_peak_mib": 1})
        with self.assertRaises(JointSchemaError):
            estimate(task, plan, pool, 0)

    def test_negative_queue_rejected(self):
        pool = _pool()
        with self.assertRaises(JointSchemaError):
            estimate(_inference(),
                     make_plan_candidate("c", "t1", "standalone", devices=["fast"],
                                         predicted={"finish_ms": 1, "mem_peak_mib": 1}),
                     pool, 0, queue_ms=-1)

    def test_deterministic_canonical_output(self):
        from sim.joint.schema import canonical_json
        task = _inference()
        plan = make_plan_candidate("c", "t1", "standalone", devices=["fast"],
                                   predicted={"finish_ms": 1, "mem_peak_mib": 1})
        a = canonical_json(estimate(task, plan, _pool(), 0))
        b = canonical_json(estimate(task, plan, _pool(), 0))
        self.assertEqual(a, b)


class CalibrateProfilesTests(unittest.TestCase):
    def _rows(self, n=8):
        rows = []
        for i in range(n):
            prompt = 200 * (i + 1)
            rows.append({
                "request_id": "req%d" % i,
                "prompt_tokens": prompt,
                "output_tokens": 11,
                "prefill_ms": 100.0 + 1.0 * prompt,
                "decode_ms": 10.0 * 10,
                "steps": 10,
            })
        return rows

    def test_fit_and_holdout_split(self):
        report = calibrate_profiles({"dev-a": self._rows()})
        self.assertEqual(report["schema"], "hcp-cost-calibration-v0")
        entry = report["devices"]["dev-a"]
        self.assertAlmostEqual(entry["profile"]["intercept_ms"], 100.0, places=3)
        self.assertAlmostEqual(entry["profile"]["ms_per_token"], 1.0, places=4)
        self.assertAlmostEqual(entry["profile"]["decode_ms_per_step"], 10.0, places=3)
        val = entry["validation"]["prefill"]
        self.assertEqual(val["n"], 4)  # holdout_step=2 over 8 rows
        self.assertLess(val["mae_ms"], 0.5)
        self.assertEqual(abs(val["bias_ms"]), val["bias_ms"])
        self.assertEqual(entry["source"], "calibrated")

    def test_validation_rows_disjoint_from_fit(self):
        # exact linear data would let an in-sample fit hide mistakes; verify
        # the reported validation stats come from held-out indices only
        rows = self._rows()
        rows[0]["prefill_ms"] += 500.0  # corrupt a validation row only
        report = calibrate_profiles({"dev-a": rows})
        entry = report["devices"]["dev-a"]
        self.assertGreater(entry["validation"]["prefill"]["mae_ms"], 100.0)
        self.assertLess(entry["profile"]["ms_per_token"], 1.1)

    def test_requires_enough_samples(self):
        with self.assertRaises(JointSchemaError):
            calibrate_profiles({"dev": self._rows(2)})
        with self.assertRaises(JointSchemaError):
            calibrate_profiles({"dev": self._rows()}, holdout_step=1)


class TermErrorsTests(unittest.TestCase):
    def test_grouping_and_stats(self):
        rows = [
            {"predicted": {"finish_ms": 1100, "comm_ms": 100},
             "realized": {"finish_ms": 1000, "comm_ms": 120},
             "params_source": {"finish_ms": "calibrated", "comm_ms": "measured"}},
            {"predicted": {"finish_ms": 900},
             "realized": {"finish_ms": 1000},
             "params_source": {"finish_ms": "calibrated"}},
            {"predicted": {"finish_ms": 500}, "realized": {}, "params_source": {}},
        ]
        out = term_errors(rows)
        cal = out["by_source"]["calibrated"]["finish_ms"]
        self.assertEqual(cal["n"], 2)
        self.assertAlmostEqual(cal["bias_ms"], 0.0, places=6)  # +100/-100
        self.assertEqual(cal["mae_ms"], 100.0)
        meas = out["by_source"]["measured"]["comm_ms"]
        self.assertEqual(meas["n"], 1)
        self.assertEqual(meas["bias_ms"], -20.0)


if __name__ == "__main__":
    unittest.main()
