"""Offline optimum unit tests + DoD bound vs heuristic runs (S15-3)."""

from __future__ import annotations

import unittest

from sim.joint import joint_engine
from sim.joint.offline import OFFLINE_SCHEMA_VERSION, optimum
from sim.joint.schema import JointSchemaError, make_inference_task

from sim.tests.test_joint_policies import _anchor_pool

# hand-computed service matrix (fixture f/s profiles, O=11 -> 10 steps):
# fast: prefill 100 + 1.0*P, decode 10*steps;  slow: 200 + 2.0*P, 20*steps
SERVICES = {
    "ta": {"fast": 100 + 1000 + 100, "slow": 200 + 2000 + 200},
    "tb": {"fast": 100 + 2000 + 100, "slow": 200 + 4000 + 200},
    "tc": {"fast": 100 + 500 + 100, "slow": 200 + 1000 + 200},
}


def _task(task_id, prompt, output=11, arrival=0):
    return make_inference_task(task_id, arrival, "m", prompt, output,
                               load_class="batch")


def _engine_objective(run):
    finished = [r["finished_ms"] for r in run["requests"]
                if r["status"] == "finished"]
    return sum(finished), len(finished)


class ScaleGuardTests(unittest.TestCase):
    def test_too_many_tasks_raises(self):
        ids = ["t%d" % i for i in range(5)]
        services = {t: {"a": 1.0, "b": 1.0} for t in ids}
        with self.assertRaises(JointSchemaError):
            optimum(ids, services)

    def test_too_many_devices_raises(self):
        services = {"t": {d: 1.0 for d in "abcd"}}
        with self.assertRaises(JointSchemaError):
            optimum(["t"], services)

    def test_guard_is_overridable(self):
        services = {"t": {"a": 1.0}}
        record = optimum(["t"], services, max_tasks=1, max_devices=1)
        self.assertEqual(record["objective_ms"], 1.0)


class OptimumSemanticsTests(unittest.TestCase):
    def test_best_placement_and_order_beat_seq(self):
        # services: ta fast 1200 / slow 2400; tb fast 2200 / slow 4400.
        # optimum 4600 either both-on-fast (ta,tb) or ta-slow+tb-fast;
        # both-eagerly-on-slow would cost 6800.
        record = optimum(["ta", "tb"], SERVICES, device_ids=["fast", "slow"])
        self.assertEqual(record["schema"], OFFLINE_SCHEMA_VERSION)
        self.assertEqual(record["rejected"], [])
        self.assertEqual(record["objective_ms"], 4600.0)
        self.assertEqual(
            sum(record["finish_ms"].values()), record["objective_ms"])

    def test_reject_beats_penalty_for_huge_service(self):
        services = {
            "big": {"fast": 10 ** 15},
            "small": {"fast": 10.0},
        }
        record = optimum(["big", "small"], services, device_ids=["fast"],
                         reject_penalty_ms=10 ** 9)
        self.assertEqual(record["rejected"], ["big"])
        self.assertEqual(record["objective_ms"], 10 ** 9 + 10.0)

    def test_infeasible_devices_excluded(self):
        services = {"ta": {"fast": 1100.0, "slow": None}}
        record = optimum(["ta"], services)
        self.assertEqual(record["assignment"], {"ta": "fast"})

    def test_arrivals_shift_completions(self):
        record = optimum(["ta"], SERVICES, arrival_ms={"ta": 5000},
                         device_ids=["fast"])
        self.assertEqual(record["finish_ms"]["ta"], 6200)
        self.assertEqual(record["objective_ms"], 6200.0)

    def test_ordering_matters_with_arrivals(self):
        # late long job vs early short job on one device: ED order is optimal
        services = {
            "early": {"fast": 100.0},
            "late": {"fast": 1000.0},
        }
        record = optimum(["early", "late"], services,
                         arrival_ms={"early": 0, "late": 50},
                         device_ids=["fast"])
        self.assertEqual(record["finish_ms"], {"early": 100, "late": 1100})
        self.assertEqual(record["objective_ms"], 1200.0)

    def test_deterministic(self):
        a = optimum(["ta", "tb", "tc"], SERVICES)
        b = optimum(["tc", "tb", "ta"], SERVICES)
        self.assertEqual(a, b)

    def test_bad_inputs_raise(self):
        with self.assertRaises(JointSchemaError):
            optimum([], {})
        with self.assertRaises(JointSchemaError):
            optimum(["x"], {"x": {"a": -1.0}})
        with self.assertRaises(JointSchemaError):
            optimum(["x"], {})


class BoundVsHeuristicsTests(unittest.TestCase):
    """DoD: the offline optimum's objective <= every L0 heuristic's."""

    def setUp(self):
        self.tasks = [
            _task("ta", 1000),
            _task("tb", 2000, arrival=0),
            _task("tc", 500, arrival=100),
        ]

    def _services(self):
        return {t["task_id"]: dict(SERVICES[t["task_id"]]) for t in self.tasks}

    def test_optimum_bounds_each_baseline(self):
        record = optimum([t["task_id"] for t in self.tasks], self._services(),
                         device_ids=["fast", "slow"])
        saw_strict_improvement = False
        for policy in joint_engine_policies():
            run = joint_engine.run_joint(
                self.tasks, _anchor_pool(), policy=policy, model_key="m",
                slots_per_worker=1, device_indices={"fast": 0, "slow": 1},
            )
            total, done = _engine_objective(run)
            self.assertEqual(done, 3, policy)
            self.assertLessEqual(record["objective_ms"], float(total), policy)
            if record["objective_ms"] < float(total):
                saw_strict_improvement = True
        # FCFS head-blocking on this trace is dominated: the offline optimum
        # (tc first on fast) must strictly beat it
        self.assertTrue(saw_strict_improvement)


def joint_engine_policies():
    from sim.joint.policies import JOINT_POLICY_NAMES
    return JOINT_POLICY_NAMES


if __name__ == "__main__":
    unittest.main()
