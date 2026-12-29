"""L0 baseline behaviour + the E7 regression anchor (S15-3 DoD).

The anchor: ``run_joint(fcfs-firstfit)`` must reproduce ``sim.engine.simulate``
under ``dispatch_mode="cp1", policy="fcfs"`` event-for-event on the same
trace -- the joint runner changes nothing for the E7 semantics and is only
allowed to diverge when a different policy/plan is asked for.
"""

from __future__ import annotations

import unittest

from sim.config import SimConfig, WorkerSpec
from sim.engine import simulate
from sim.joint import joint_engine
from sim.joint import policies
from sim.joint.candidates import generate
from sim.joint.resource import DevicePool
from sim.joint.schema import JointSchemaError, make_inference_task

from sim.tests.test_joint_cost import (
    BPT,
    CALIBRATION,
    RING,
    _device_profile,
    _link_profile,
    _pool,
    _recheck,
)


def _anchor_ledger():
    return {"ledger": [
        {"host": "fast", "model_key": "m", "raw_capacity_mib": 8192,
         "raw_source": "measured:p1", "workspace_mib": 10, "kv_budget_mib": 6656},
        {"host": "slow", "model_key": "m", "raw_capacity_mib": 4096,
         "raw_source": "measured:p1", "workspace_mib": 10, "kv_budget_mib": 2560},
    ]}


def _anchor_pool():
    devices = [d for d in _device_profile()["devices"] if d["host"] != "heavy"]
    pool = DevicePool.from_profile(
        {"schema": "hcp-device-profile-v0", "devices": devices},
        link_profile=_link_profile(),
        capacity_ledger=_anchor_ledger(),
        recheck=_recheck(),
        reserve_mb=1536,
    )
    pool.attach_speed_profiles({"fast": "f", "slow": "s"}, CALIBRATION)
    return pool


def _entry(task_id, prompt, output, arrival=0, seq=None, cands=None):
    task = make_inference_task(task_id, arrival, "m", prompt, output,
                               load_class="batch")
    return policies.make_entry(
        task, cands or [], seq=seq if seq is not None else int(task_id[1:]),
        arrival_ms=arrival, demand=prompt + output,
    )


def _fake(device, finish, score=None, action="standalone", feasible=True,
          chunks=None):
    plan = {
        "candidate_id": "c-%s-%s" % (action, device),
        "action": action,
        "devices": [device] if isinstance(device, str) else list(device),
    }
    if chunks:
        plan["chunks"] = chunks
    est = {
        "feasible": feasible,
        "terms": {"finish_ms": float(finish)},
        "score_ms": float(finish) if score is None else score,
    }
    return {"plan": plan, "estimate": est, "feasible": feasible}


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.head = _entry("t1", 1000, 11)
        self.head["candidates"] = generate(self.head["task"], self.pool, 0,
                                           allow_intra=False)
        self.small = _entry("t2", 10, 2, seq=2)
        self.small["candidates"] = generate(self.small["task"], self.pool, 0,
                                            allow_intra=False)
        # make the FCFS head inadmissible right now (both budgets blocked)
        self.big = _entry("t3", 3000, 10, seq=3)
        self.big["candidates"] = generate(self.big["task"], self.pool, 0,
                                          allow_intra=False,
                                          slots_available={"fast": 0,
                                                           "slow": 0})

    def test_fcfs_head_blocking(self):
        entries = [self.big, self.small]
        self.assertIsNone(policies.select("fcfs-firstfit", entries))
        self.assertIsNone(policies.decide("fcfs-firstfit", entries))

    def test_capacity_greedy_skips_blocked_head(self):
        idx = policies.select("capacity-greedy", [self.big, self.small])
        self.assertEqual(idx, 1)  # skips the infeasible head

    def test_slo_and_edd_ordering(self):
        ttft_early = _entry("t4", 10, 2, arrival=0, seq=4, cands=[_fake("fast", 1)])
        ttft_early.update(slo_ttft_ms=500)
        late = _entry("t5", 10, 2, arrival=0, seq=5, cands=[_fake("fast", 1)])
        late.update(slo_ttft_ms=5000)
        self.assertEqual(policies.select("slo-aware", [late, ttft_early]), 1)
        self.assertEqual(policies.select("edd", [late, ttft_early]), 1)
        plain = _entry("t6", 10, 2, arrival=0, seq=6, cands=[_fake("fast", 1)])
        self.assertEqual(policies.select("slo-aware", [plain, ttft_early]), 1)

    def test_srtf_orders_by_service(self):
        long_c = _entry("t7", 10, 2, arrival=0, seq=7,
                        cands=[_fake("slow", 900)])
        short_c = _entry("t8", 10, 2, arrival=0, seq=8,
                         cands=[_fake("fast", 100)])
        self.assertEqual(policies.select("srtf", [long_c, short_c]), 1)

    def test_unknown_policy_raises(self):
        with self.assertRaises(JointSchemaError):
            policies.select("quantum-leap", [self.small])
        with self.assertRaises(JointSchemaError):
            policies.choose_plan("quantum-leap", self.small)

    def test_empty_pending_is_none(self):
        for name in policies.JOINT_POLICY_NAMES:
            self.assertIsNone(policies.select(name, []))

    def test_at_least_eight_baselines(self):
        self.assertGreaterEqual(len(policies.JOINT_POLICY_NAMES), 8)


class PlanChoiceTests(unittest.TestCase):
    def _entry(self, cands, seq=1):
        entry = _entry("t1", 1000, 11, seq=seq)
        entry["candidates"] = cands
        return entry

    def test_fastest_first_picks_min_finish_standalone(self):
        entry = self._entry([
            _fake("slow", 2400), _fake("fast", 1200),
        ])
        self.assertEqual(
            policies.choose_plan("fastest-first", entry)["plan"]["candidate_id"],
            "c-standalone-fast")

    def test_min_cp_minimizes_devices_even_when_cooperation_is_shorter(self):
        pool = _pool()
        task = make_inference_task("t1", 0, "m", 1000, 11, load_class="batch")
        cands = generate(task, pool, 0, ring=RING, max_group=2)
        entry = _entry("t1", 1000, 11, seq=1)
        entry["task"] = task
        entry["candidates"] = cands
        chosen = policies.choose_plan("min-cp", entry)
        self.assertEqual(chosen["plan"]["action"], "standalone")
        chosen = policies.choose_plan("cost-aware-eft", entry)
        self.assertEqual(chosen["plan"]["action"], "intra_task")
        self.assertEqual(chosen["plan"]["devices"], ["fast", "slow"])
        # standalone fastest stays the pick when cooperation cannot help
        entry["candidates"] = [c for c in cands
                               if c["plan"]["action"] == "standalone"]
        self.assertEqual(
            policies.choose_plan("min-cp", entry)["plan"]["devices"], ["fast"])

    def test_cost_aware_eft_excludes_l1_penalties(self):
        entry = self._entry([
            _fake("fast", 1200, score=9000.0),
            _fake("slow", 2400, score=3000.0),
        ])
        self.assertEqual(
            policies.choose_plan("cost-aware-eft", entry)["plan"]["candidate_id"],
            "c-standalone-fast")

    def test_static_partition_groups(self):
        entry = self._entry([_fake("fast", 1200), _fake("slow", 2400)], seq=1)
        chosen = policies.choose_plan("static-partition", entry,
                                     partitions=[["slow"], ["fast"]])
        self.assertEqual(chosen["plan"]["devices"], ["fast"])  # seq 1 -> group 1
        none = policies.choose_plan("static-partition", entry,
                                    partitions=[["ghost"]])
        self.assertIsNone(none)

    def test_firstfit_policies_take_enumeration_order(self):
        entry = self._entry([_fake("slow", 2400), _fake("fast", 1200)])
        for name in ("fcfs-firstfit", "capacity-greedy", "slo-aware", "edd",
                     "srtf"):
            self.assertEqual(
                policies.choose_plan(name, entry)["plan"]["candidate_id"],
                "c-standalone-slow", name)

    def test_infeasible_only_yields_none(self):
        entry = self._entry([_fake("fast", 1, feasible=False)])
        for name in policies.JOINT_POLICY_NAMES:
            self.assertIsNone(policies.choose_plan(name, entry), name)


class E7EquivalenceAnchorTests(unittest.TestCase):
    """fcfs-firstfit on the joint runner == E7 cp1+fcfs on the same trace."""

    def setUp(self):
        self.tasks = [
            make_inference_task("r1", 0, "m", 2000, 10, load_class="batch"),
            make_inference_task("r2", 0, "m", 2000, 10, load_class="batch"),
            make_inference_task("r3", 100, "m", 4000, 10, load_class="batch"),
            make_inference_task("r4", 0, "m", 20000, 10, load_class="batch"),
        ]
        self.e7_trace = [
            {
                "request_id": t["task_id"],
                "kind": None,
                "prompt_tokens": t["prompt_tokens"],
                "max_output_tokens": t["max_output_tokens"],
                "slo_ttft_ms": t.get("slo_ttft_ms"),
                "slo_tpot_ms": t.get("slo_tpot_ms"),
                "arrival_ms": t["arrival_ms"],
            }
            for t in self.tasks
        ]
        self.config = SimConfig(
            workers=[
                WorkerSpec(profile="f", capacity_mb=8192, reserve_mb=1536,
                           speed_scale=1.0, name="fast"),
                WorkerSpec(profile="s", capacity_mb=4096, reserve_mb=1536,
                           speed_scale=1.0, name="slow"),
            ],
            dispatch_mode="cp1",
            policy="fcfs",
            slots_per_worker=1,
        )
        self.calibration = {
            "profiles": CALIBRATION["profiles"],
            "capacity": {"bytes_per_token": BPT},
        }

    def test_same_trajectory_as_e7(self):
        e7 = simulate(self.e7_trace, self.config, self.calibration)
        joint = joint_engine.run_joint(
            self.tasks, _anchor_pool(), policy="fcfs-firstfit", model_key="m",
            slots_per_worker=1, device_indices={"fast": 0, "slow": 1},
        )
        self.assertEqual(joint["events"], e7["events"])
        self.assertEqual(joint["requests"], e7["requests"])
        self.assertEqual(joint["summary"]["finished"], e7["summary"]["finished"])
        self.assertEqual(joint["summary"]["rejected"], e7["summary"]["rejected"])
        from experiments.bench.metrics import aggregate
        self.assertEqual(joint["metrics"], aggregate(self.e7_trace, e7["events"]))

    def test_anchor_still_exercises_reject_and_queueing(self):
        joint = joint_engine.run_joint(
            self.tasks, _anchor_pool(), policy="fcfs-firstfit", model_key="m",
            slots_per_worker=1, device_indices={"fast": 0, "slow": 1},
        )
        self.assertEqual(joint["summary"]["rejected"], 1)  # r4
        self.assertEqual(joint["summary"]["finished"], 3)
        r3 = next(r for r in joint["requests"] if r["request_id"] == "r3")
        self.assertEqual(r3["admitted_ms"], 2190)  # waited behind r1 on fast
        self.assertEqual(r3["workers"], [0])

    def test_joint_emits_decision_log(self):
        joint = joint_engine.run_joint(
            self.tasks, _anchor_pool(), policy="fcfs-firstfit", model_key="m",
            slots_per_worker=1, device_indices={"fast": 0, "slow": 1},
        )
        self.assertEqual(joint["summary"]["decisions"], 4)  # 3 admits + 1 reject
        reject = joint["decisions"][2]
        self.assertIsNone(reject.get("selected_candidate_id"))
        self.assertEqual(reject["reason_codes"], ["capacity_exceeded"])
        admit = joint["decisions"][0]
        self.assertEqual(admit["selected_candidate_id"], "c-standalone-fast")
        self.assertEqual(admit["trigger"], "arrival")
        ids = [d["decision_id"] for d in joint["decisions"]]
        self.assertEqual(ids, ["d-1", "d-2", "d-3", "d-4"])

    def test_capacity_greedy_diverges_from_anchor(self):
        # same trace, different policy -> different event stream is the point
        joint = joint_engine.run_joint(
            self.tasks, _anchor_pool(), policy="capacity-greedy", model_key="m",
            slots_per_worker=1, device_indices={"fast": 0, "slow": 1},
        )
        admitted_fast = [r for r in joint["requests"]
                         if r["workers"] == [0] and r["status"] == "finished"]
        big = next(r for r in joint["requests"] if r["request_id"] == "r3")
        self.assertEqual(big["workers"], [0])  # r3 wins the fast slot first
        self.assertTrue(admitted_fast)


if __name__ == "__main__":
    unittest.main()
