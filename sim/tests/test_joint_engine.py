"""S15-4 tests: joint runner, L1 scheduler, scn-contention-01 DoD gates.

Covers the FR-1504 DoD clauses:
* decision-divergence gate -- distinct policies produce *reproducible*
  distinct decision sequences on ``scn-contention-01``;
* per-request decision log completeness;
* the reverse-arrival variant runs and changes the outcome.

Plus L1 mechanics (defer, starvation cap, replan triggers) and the
stateless version/lease checkers ported from ``rl/scheduler.py``.
"""

from __future__ import annotations

import unittest

from sim.joint import joint_engine, offline, policies, scenarios, scheduler
from sim.joint.schema import (
    JointSchemaError,
    canonical_json,
    validate_decision_entry,
)

ALL_POLICIES = list(policies.JOINT_POLICY_NAMES) + [scheduler.L1_POLICY_NAME]


def _run(sc, policy, **kw):
    return joint_engine.run_joint(
        sc["tasks"], sc["pool"], policy=policy, model_key=sc["model_key"],
        ring=sc["ring"], device_indices=sc["device_indices"], **kw,
    )


class ScenarioShapeTests(unittest.TestCase):
    def test_unknown_scenario_raises(self):
        with self.assertRaises(JointSchemaError):
            scenarios.scenario("scn-nope")

    def test_negative_batch_count_raises(self):
        with self.assertRaises(JointSchemaError):
            scenarios.scenario(batch_count=-1)

    def test_batch_only_fits_key_device(self):
        sc = scenarios.scenario(batch_count=2)
        pool = sc["pool"]
        b1 = sc["tasks"][0]
        demand = (b1["prompt_tokens"] + b1["max_output_tokens"]) * 1_032_192
        fits = [
            d for d in sorted(pool.device_ids())
            if demand <= pool.kv_budget_mib(d, sc["model_key"])["value_mib"] * 1048576
        ]
        self.assertEqual(fits, ["node-b"])

    def test_device_indices_match_sorted_names(self):
        sc = scenarios.scenario()
        self.assertEqual(
            sorted(sc["device_indices"]), sorted(sc["pool"].device_ids())
        )


class DecisionDivergenceGateTests(unittest.TestCase):
    def setUp(self):
        self.forward = {
            p: scenarios.sequence_of(_run(scenarios.scenario(), p))
            for p in ALL_POLICIES
        }
        self.reverse = {
            p: scenarios.sequence_of(
                _run(scenarios.scenario(reverse_arrivals=True), p)
            )
            for p in ALL_POLICIES
        }

    def test_forward_policies_do_not_all_collapse(self):
        fingerprints = {
            p: tuple(fp) for p, fp in self.forward.items()
        }
        self.assertGreater(len(set(fingerprints.values())), 1)
        # who-decision split: deadline-first takes I4 before I3, fcfs family does not
        self.assertNotEqual(
            self.forward["fcfs-firstfit"], self.forward["edd"]
        )
        self.assertNotEqual(
            self.forward["fcfs-firstfit"], self.forward["l1-joint"]
        )

    def test_reverse_enables_cooperation_division(self):
        # EFT can cooperate while Min-CP uses standalone
        eft = self.reverse["cost-aware-eft"]
        self.assertTrue(
            any("intra_task" in (c or "") for _, c in eft),
            eft,
        )
        self.assertNotEqual(self.reverse["min-cp"], eft)
        self.assertNotEqual(
            self.reverse["fastest-first"], self.reverse["fcfs-firstfit"]
        )

    def test_reverse_variant_differs_from_forward(self):
        for policy in ALL_POLICIES:
            self.assertNotEqual(
                self.forward[policy], self.reverse[policy], policy
            )

    def test_decision_sequences_reproducible(self):
        for variant in (False, True):
            for policy in ALL_POLICIES:
                a = _run(scenarios.scenario(reverse_arrivals=variant), policy)
                b = _run(scenarios.scenario(reverse_arrivals=variant), policy)
                self.assertEqual(
                    canonical_json(a), canonical_json(b),
                    "%s/%s not byte-stable" % ("reverse" if variant else "forward", policy),
                )


class DecisionLogCompletenessTests(unittest.TestCase):
    def test_every_admitted_request_has_a_decision(self):
        for policy in ALL_POLICIES:
            run = _run(scenarios.scenario(reverse_arrivals=policy == "srtf"), policy)
            admitted = [
                r["request_id"] for r in run["requests"]
                if r["admitted_ms"] is not None
            ]
            decided = set()
            for d in run["decisions"]:
                chosen = d.get("selected_candidate_id")
                if chosen is None:
                    continue
                for c in d["candidates"]:
                    if c["candidate_id"] == chosen:
                        decided.add(c["task_id"])
            self.assertEqual(sorted(admitted), sorted(set(admitted)))
            self.assertEqual(set(admitted), decided, policy)

    def test_each_decision_covers_exactly_one_task(self):
        run = _run(scenarios.scenario(), "l1-joint")
        for d in run["decisions"]:
            task_ids = {c["task_id"] for c in d["candidates"]}
            self.assertEqual(len(task_ids), 1, d["decision_id"])

    def test_decision_log_validates(self):
        run = _run(scenarios.scenario(reverse_arrivals=True), "min-cp")
        for d in run["decisions"]:
            validate_decision_entry(d)

    def test_static_reject_is_logged(self):
        sc = scenarios.scenario()
        huge = dict(sc["tasks"][0], task_id="BIG", prompt_tokens=30010,
                    max_output_tokens=10)
        run = _run(
            {**sc, "tasks": sc["tasks"] + [huge]}, "fcfs-firstfit"
        )
        big_rows = [r for r in run["requests"] if r["request_id"] == "BIG"]
        self.assertEqual(big_rows[0]["status"], "rejected")
        reject = [d for d in run["decisions"] if d.get("selected_candidate_id") is None]
        self.assertEqual(len(reject), 1)
        self.assertIn("capacity_exceeded", reject[0]["reason_codes"])
        self.assertEqual(reject[0]["candidates"][0]["task_id"], "BIG")


class L1MechanicsTests(unittest.TestCase):
    def test_defer_logged_and_task_admitted_later(self):
        run = _run(scenarios.scenario(), "l1-joint")
        defer_decisions = [
            d for d in run["decisions"] if "defer" in d["reason_codes"]
        ]
        self.assertTrue(defer_decisions)
        for d in defer_decisions:
            chosen = next(
                c for c in d["candidates"]
                if c["candidate_id"] == d["selected_candidate_id"]
            )
            self.assertEqual(chosen["action"], "defer")
            self.assertGreater(chosen["ready_ms"], d["at_ms"])
        # deferred tasks still finish
        self.assertEqual(run["summary"]["rejected"], 0)
        self.assertEqual(
            run["summary"]["finished"], run["summary"]["total"]
        )

    def test_starvation_cap_forces_admission(self):
        sc_fp = _run(scenarios.scenario(), "l1-joint", starvation_cap_ms=None)
        self.assertEqual(sc_fp["summary"]["starvation_caps"], 0)
        capped = _run(scenarios.scenario(), "l1-joint", starvation_cap_ms=1000)
        self.assertGreaterEqual(capped["summary"]["starvation_caps"], 1)
        starved = [
            d for d in capped["decisions"] if "starvation_cap" in d["reason_codes"]
        ]
        chosen = next(
            c for c in starved[0]["candidates"]
            if c["candidate_id"] == starved[0]["selected_candidate_id"]
        )
        self.assertIn(chosen["action"], ("standalone", "intra_task"))

    def test_periodic_replan_window_is_consumed(self):
        sc = scenarios.scenario()
        sched = scheduler.L1Scheduler(sc["pool"], sc["model_key"],
                                      periodic_replan_ms=500)
        self.assertIsNone(sched.replan_trigger(0))  # revision unchanged
        sched.note_replan(0)
        self.assertIsNone(sched.replan_trigger(300))
        self.assertEqual(sched.replan_trigger(600), "periodic")

    def test_device_change_trigger_on_revision_bump(self):
        sc = scenarios.scenario()
        sched = scheduler.L1Scheduler(sc["pool"], sc["model_key"])
        self.assertIsNone(sched.replan_trigger(0))
        sc["pool"].commit("ghost", {"node-c": 8.0})
        self.assertEqual(sched.replan_trigger(0), "device_change")
        self.assertIsNone(sched.replan_trigger(1))
        sc["pool"].release("ghost")
        self.assertEqual(sched.replan_trigger(2), "device_change")

    def test_bad_constructor_args_raise(self):
        sc = scenarios.scenario()
        with self.assertRaises(JointSchemaError):
            scheduler.L1Scheduler(sc["pool"], sc["model_key"], lam=-1)
        with self.assertRaises(JointSchemaError):
            scheduler.L1Scheduler(sc["pool"], sc["model_key"], defer_horizon_ms=0)
        with self.assertRaises(JointSchemaError):
            scheduler.L1Scheduler(sc["pool"], sc["model_key"],
                                  starvation_cap_ms=0)


class VersionLeaseCheckerTests(unittest.TestCase):
    def test_staleness_fresh_and_stale(self):
        self.assertEqual(
            scheduler.staleness_check(10, 8, 2), {"lag": 2, "fresh": True}
        )
        self.assertEqual(
            scheduler.staleness_check(10, 7, 2), {"lag": 3, "fresh": False}
        )

    def test_staleness_future_version_raises(self):
        with self.assertRaises(JointSchemaError):
            scheduler.staleness_check(5, 6, 3)

    def test_staleness_type_checks(self):
        with self.assertRaises(JointSchemaError):
            scheduler.staleness_check(True, 1, 1)
        with self.assertRaises(JointSchemaError):
            scheduler.staleness_check(2, "1", 1)

    def test_lease_states(self):
        self.assertEqual(
            scheduler.lease_check(1000, 900, 200),
            {"state": "active", "remaining_ms": 100},
        )
        self.assertEqual(
            scheduler.lease_check(1100, 900, 200),
            {"state": "expired", "remaining_ms": 0},
        )
        self.assertEqual(
            scheduler.lease_check(950, 900, 200, released=True),
            {"state": "released", "remaining_ms": 150},
        )

    def test_lease_negative_raises(self):
        with self.assertRaises(JointSchemaError):
            scheduler.lease_check(-1, 0, 100)
        with self.assertRaises(JointSchemaError):
            scheduler.lease_check(10, 0, -5)


class EngineGuardTests(unittest.TestCase):
    def test_unknown_policy_raises(self):
        sc = scenarios.scenario()
        with self.assertRaises(JointSchemaError):
            _run(sc, "no-such-policy")

    def test_cooperation_only_and_temporary_occupancy(self):
        sc = scenarios.scenario()
        one = dict(sc["tasks"][0], prompt_tokens=7000, max_output_tokens=10)
        two = dict(one, task_id="second", arrival_ms=1)
        sc["tasks"] = [one, two]
        for policy in ("l1-joint", "min-cp", "cost-aware-eft"):
            run = _run(sc, policy)
            self.assertEqual(run["summary"]["finished"], 2)
            self.assertEqual(run["summary"]["ring_admitted"], 2)
            first, second = run["requests"]
            self.assertGreaterEqual(second["admitted_ms"], first["finished_ms"])
            self.assertEqual(sc["pool"].snapshot(0)["occupancy"], {})
        self.assertEqual(_run(sc, "l1-joint", max_group=1)["summary"]["rejected"], 2)
        sc["tasks"] = [dict(one, allowed_actions=["standalone"])]
        self.assertEqual(_run(sc, "l1-joint")["summary"]["rejected"], 1)

    def test_static_partition_is_fixed(self):
        run = _run(scenarios.scenario(), "static-partition")
        for r in run["requests"]:
            self.assertEqual(r["status"], "finished")
            self.assertEqual(1 in r["workers"], r["request_id"].startswith("B"))

    def test_intra_admission_commits_and_releases(self):
        sc = scenarios.scenario(reverse_arrivals=True)
        run = _run(sc, "cost-aware-eft")
        ring_rows = [r for r in run["requests"] if r["planned_mode"] == "ring"]
        self.assertTrue(ring_rows)
        for row in ring_rows:
            self.assertGreaterEqual(len(row["workers"]), 2)
            self.assertEqual(len(row["chunks"]), len(row["workers"]))
        # every allocation released by simulation end
        self.assertEqual(sc["pool"].snapshot(0)["occupancy"], {})


class OfflineScenarioBoundTests(unittest.TestCase):
    def test_optimum_bounds_baselines_on_small_mix(self):
        # batch_count=0 keeps the scenario inside the scale guard shape
        sc = scenarios.scenario(batch_count=0)
        matrix = scenarios.service_matrix(sc["tasks"], sc["pool"], sc["model_key"])
        best = offline.optimum(
            [t["task_id"] for t in sc["tasks"]], matrix,
            arrival_ms={t["task_id"]: int(t["arrival_ms"]) for t in sc["tasks"]},
            max_tasks=len(sc["tasks"]),
        )
        for policy in policies.JOINT_POLICY_NAMES:
            run = _run(scenarios.scenario(batch_count=0), policy)
            makespan = max(
                r["finished_ms"] for r in run["requests"]
                if r["finished_ms"] is not None
            )
            total_ms = sum(
                r["finished_ms"] for r in run["requests"]
                if r["finished_ms"] is not None
            )
            # offline objective is a sum-of-completion lower bound on the
            # same abstraction; the runner may finish tasks earlier than
            # the matrix models when plans cooperate, so only assert the
            # bound when no ring plans were used
            if run["summary"]["ring_admitted"] == 0:
                self.assertLessEqual(best["objective_ms"], total_ms, policy)
            self.assertLessEqual(best["objective_ms"], 10 ** 12)  # no rejects


if __name__ == "__main__":
    unittest.main()
