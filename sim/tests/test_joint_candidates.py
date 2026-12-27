"""Unit tests for sim.joint.candidates (S15-3, FR-1503 support).

Reuses the exact-arithmetic fixture pool from ``test_joint_cost.py``:
bpt = 63/64 MiB, median link 516,096,000 B/s, devices fast/slow/heavy.
"""

from __future__ import annotations

import unittest

from sim.joint import PLAN_SCHEMA_VERSION
from sim.joint.candidates import (
    candidate_id,
    generate,
    make_reject_plan,
    static_feasible,
)
from sim.joint.cost import estimate
from sim.joint.resource import DevicePool
from sim.joint.schema import JointSchemaError, canonical_json, make_inference_task

from sim.tests.test_joint_cost import RING, _pool


def _task(task_id="t1", prompt=1000, output=11):
    return make_inference_task(task_id, 0, "m", prompt, output,
                               load_class="batch")


class GenerateStandaloneTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = _task()

    def _by_id(self, cands):
        return {c["plan"]["candidate_id"]: c for c in cands}

    def test_enumerates_every_supported_device(self):
        cands = generate(self.task, self.pool, 0, allow_intra=False)
        ids = sorted(c["plan"]["candidate_id"] for c in cands)
        self.assertEqual(ids, [
            "c-standalone-fast", "c-standalone-heavy", "c-standalone-slow",
        ])
        by = self._by_id(cands)
        self.assertTrue(by["c-standalone-fast"]["feasible"])
        self.assertTrue(by["c-standalone-slow"]["feasible"])
        # heavy loads weights 9000 MiB > raw 4096 -> fails, never dropped
        self.assertFalse(by["c-standalone-heavy"]["feasible"])
        self.assertIn("weights_exceed_raw_capacity",
                      by["c-standalone-heavy"]["plan"]["reject_reason"])

    def test_plan_matches_estimate_and_schema(self):
        cands = generate(self.task, self.pool, 0, allow_intra=False)
        for cand in cands:
            self.assertEqual(cand["plan"]["schema"], PLAN_SCHEMA_VERSION)
            est = estimate(self.task, cand["plan"], self.pool, 0)
            self.assertEqual(est["terms"], cand["estimate"]["terms"])
            self.assertEqual(est["feasible"], cand["feasible"])

    def test_provenance_aliasing(self):
        cands = generate(self.task, self.pool, 0, allow_intra=False)
        fast = next(c for c in cands if c["plan"]["devices"] == ["fast"])
        src = fast["plan"]["params_source"]
        self.assertEqual(src["compute_ms"], "calibrated")  # e7-calibration -> calibrated
        self.assertEqual(src["queue_ms"], "projected")
        self.assertEqual(src["mem_peak_mib"], "measured")
        self.assertNotIn("comm_ms", src)  # standalone has no comm term

    def test_device_restriction_and_unknown(self):
        cands = generate(self.task, self.pool, 0, devices=["slow"])
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["plan"]["devices"], ["slow"])
        with self.assertRaises(JointSchemaError):
            generate(self.task, self.pool, 0, devices=["ghost"])

    def test_occupancy_and_slots_flow_into_feasibility(self):
        self.pool.commit("hog", {"fast": 6100.0})
        cands = generate(self.task, self.pool, 0, allow_intra=False,
                         slots_available={"slow": 0})
        by = self._by_id(cands)
        self.assertFalse(by["c-standalone-fast"]["feasible"])
        self.assertTrue(any(r.startswith("kv_budget_exceeded:fast")
                            for r in
                            by["c-standalone-fast"]["estimate"]["reject_reasons"]))
        self.assertTrue(any(r.startswith("slots_exceeded:slow")
                            for r in
                            by["c-standalone-slow"]["estimate"]["reject_reasons"]))


class GenerateIntraTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.task = _task()

    def test_groups_enumerated_sorted(self):
        cands = generate(self.task, self.pool, 0, ring=RING, max_group=2)
        ids = [c["plan"]["candidate_id"] for c in cands]
        self.assertIn("c-standalone-fast", ids)
        self.assertIn("c-intra_task-fast+heavy", ids)
        self.assertIn("c-intra_task-fast+slow", ids)
        self.assertIn("c-intra_task-heavy+slow", ids)
        self.assertNotIn("c-intra_task-fast+heavy+slow", ids)  # max_group=2
        for c in cands:
            if c["plan"]["action"] == "intra_task":
                self.assertEqual(len(c["plan"]["chunks"]),
                                 len(c["plan"]["devices"]))

    def test_feasible_group_matches_hand_computed_estimate(self):
        cands = generate(self.task, self.pool, 0, ring=RING, max_group=2)
        pair = next(c for c in cands
                    if c["plan"]["candidate_id"] == "c-intra_task-fast+slow")
        self.assertTrue(pair["feasible"], pair["estimate"].get("reject_reasons"))
        # largest-remainder split on budgets 6656:2560 -> chunks [722, 278];
        # prefill max(100+722, 200+2*278) = 822; decode 10 steps * max(10, 20)
        self.assertEqual(pair["plan"]["chunks"], [722, 278])
        self.assertAlmostEqual(pair["estimate"]["terms"]["compute_ms"], 1022.0,
                               places=6)
        self.assertAlmostEqual(pair["estimate"]["terms"]["sync_ms"], 2.0,
                               places=6)
        src = pair["plan"]["params_source"]
        # the recheck fixture adds measured samples -> comm/sync inherit that
        self.assertEqual(src["comm_ms"], "measured")
        self.assertEqual(src["sync_ms"], "measured")

    def test_small_prompt_skips_intra(self):
        task = _task(prompt=1)
        cands = generate(task, self.pool, 0, ring=RING)
        self.assertEqual(
            [c for c in cands if c["plan"]["action"] == "intra_task"], [])

    def test_groups_with_unloadable_device_are_infeasible_not_dropped(self):
        cands = generate(self.task, self.pool, 0, ring=RING, max_group=2)
        by = {c["plan"]["candidate_id"]: c for c in cands}
        for key in ("c-intra_task-fast+heavy", "c-intra_task-heavy+slow"):
            self.assertFalse(by[key]["feasible"])
            self.assertIn("weights_exceed_raw_capacity",
                          ";".join(by[key]["estimate"]["reject_reasons"]))


class GenerateDeferTests(unittest.TestCase):
    def test_defer_candidate(self):
        pool = _pool()
        cands = generate(_task(), pool, 0, allow_intra=False,
                         allow_defer=True, defer_ready_ms=5000)
        defer = next(c for c in cands if c["plan"]["action"] == "defer")
        self.assertTrue(defer["feasible"])
        self.assertEqual(defer["plan"]["ready_ms"], 5000)
        self.assertEqual(defer["estimate"]["terms"]["finish_ms"], 5000.0)
        self.assertEqual(defer["plan"]["params_source"]["finish_ms"], "projected")

    def test_defer_requires_ready_time(self):
        pool = _pool()
        cands = generate(_task(), pool, 0, allow_intra=False, allow_defer=True)
        self.assertNotIn("defer", [c["plan"]["action"] for c in cands])


class RejectAndStaticTests(unittest.TestCase):
    def test_make_reject_plan(self):
        plan = make_reject_plan(_task(), "capacity_exceeded")
        self.assertEqual(plan["action"], "reject")
        self.assertEqual(plan["reject_reason"], "capacity_exceeded")
        self.assertEqual(plan["candidate_id"], candidate_id("reject", []))

    def test_static_feasible_mirrors_e7_budget_check(self):
        pool = _pool()
        self.assertTrue(static_feasible(_task(), pool, "m"))
        # demand > every single-device budget -> E7 would reject at arrival
        huge = _task(prompt=30000, output=10)  # 30010 * 63/64 MiB >> 6656
        self.assertFalse(static_feasible(huge, pool, "m"))

    def test_model_key_required(self):
        task = make_inference_task("t9", 0, "m", 10, 1)
        task_no_model = dict(task, model_key=None)
        with self.assertRaises(JointSchemaError):
            generate(task_no_model, _pool(), 0)


class DeterminismTests(unittest.TestCase):
    def test_same_view_same_bytes(self):
        pool = _pool()
        task = _task()
        a = canonical_json(generate(task, pool, 0, ring=RING,
                                    allow_defer=True, defer_ready_ms=700))
        b = canonical_json(generate(task, _pool(), 0, ring=RING,
                                    allow_defer=True, defer_ready_ms=700))
        self.assertEqual(a, b)

    def test_candidate_ids_are_unique_and_canonical(self):
        pool = _pool()
        cands = generate(_task(), pool, 0, ring=RING)
        ids = [c["plan"]["candidate_id"] for c in cands]
        self.assertEqual(len(ids), len(set(ids)))
        # id is keyed by (action, sorted devices), not by enumeration order
        fast = next(c for c in cands if c["plan"]["action"] == "standalone")
        self.assertEqual(fast["plan"]["candidate_id"],
                         candidate_id("standalone", fast["plan"]["devices"]))


if __name__ == "__main__":
    unittest.main()
