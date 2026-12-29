"""Soft/hard scarcity, visible opportunity cost and arrival-visibility controls."""

from __future__ import annotations

import unittest

from sim.joint import joint_engine, policy_eval, scenarios, scheduler


class ScarcityCounterexampleTests(unittest.TestCase):
    def test_soft_subset_is_not_capacity_intersection(self):
        evidence = policy_eval.scarcity_evidence()
        soft = evidence["soft_scarcity"]
        self.assertEqual(soft["capacity_feasible_devices"], ["node-a", "node-b"])
        self.assertEqual(soft["slo_feasible_devices"], ["node-b"])
        hard = evidence["hard_scarcity"]
        self.assertEqual(hard["capacity_feasible_devices"], ["node-b"])
        probe = evidence["same_time_externality_probe"]
        self.assertEqual(probe["count"]["batch_required_devices"], [])
        self.assertEqual(probe["count"]["batch_on_node_b"]["externality_ms"], 0)
        self.assertEqual(probe["opportunity"]["batch_on_node_b"]["externality_ms"], 300)

    def test_future_arrival_does_not_change_first_decision(self):
        choices = {}
        for kind in ("batch-only", "future", "competition"):
            sc = scenarios.policy_counterexample(kind)
            run = joint_engine.run_joint(
                sc["tasks"], sc["pool"], policy=scheduler.L1_POLICY_NAME,
                model_key=sc["model_key"], max_group=1, lam=20, mu=0.5,
                externality_mode="opportunity", group_simultaneous_arrivals=True,
            )
            first = run["decision_details"][0]
            choices[kind] = first
        self.assertEqual(choices["batch-only"]["selected_candidate_id"],
                         choices["future"]["selected_candidate_id"])
        self.assertEqual(choices["future"]["visible_task_ids"], ["B-soft"])
        self.assertEqual(choices["competition"]["visible_task_ids"], ["B-soft", "I-soft"])
        self.assertNotEqual(choices["future"]["selected_candidate_id"],
                            choices["competition"]["selected_candidate_id"])

    def test_single_factor_placement_and_joint_opportunity(self):
        outcomes = {}
        for policy, mode in (("cost-aware-eft", "none"),
                             (scheduler.L1_POLICY_NAME, "count"),
                             (scheduler.L1_POLICY_NAME, "opportunity")):
            sc = scenarios.policy_counterexample("competition")
            run = joint_engine.run_joint(
                sc["tasks"], sc["pool"], policy=policy, model_key=sc["model_key"],
                max_group=1, lam=20, mu=0.5, externality_mode=mode,
                group_simultaneous_arrivals=True,
            )
            outcomes[policy, mode] = run
        failed = outcomes["cost-aware-eft", "none"]
        self.assertEqual(failed["requests"][0]["workers"], [1])
        self.assertGreater(failed["requests"][1]["ttft_ms"], 2200)
        counted = outcomes[scheduler.L1_POLICY_NAME, "count"]
        self.assertGreater(counted["requests"][1]["ttft_ms"], 2200)
        opportunity = outcomes[scheduler.L1_POLICY_NAME, "opportunity"]
        self.assertEqual(opportunity["requests"][0]["workers"], [0])
        self.assertLessEqual(opportunity["requests"][1]["ttft_ms"], 2200)
        self.assertTrue(all(r["planned_mode"] == "cp1" for r in opportunity["requests"]))

    def test_outcomes_keep_prediction_and_realization_separate(self):
        sc = scenarios.policy_counterexample("competition")
        run = joint_engine.run_joint(
            sc["tasks"], sc["pool"], policy=scheduler.L1_POLICY_NAME,
            model_key=sc["model_key"], max_group=1, externality_mode="opportunity",
            group_simultaneous_arrivals=True,
        )
        self.assertEqual(len(run["decision_outcomes"]), 2)
        for outcome in run["decision_outcomes"]:
            self.assertIsNotNone(outcome["predicted"]["service_ms"])
            self.assertIsNotNone(outcome["realized"]["service_ms"])
            self.assertEqual(outcome["predicted"]["service_ms"],
                             outcome["realized"]["service_ms"])


if __name__ == "__main__":
    unittest.main()
