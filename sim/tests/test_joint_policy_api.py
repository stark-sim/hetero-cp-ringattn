"""Public standalone policy entry point consumed by resident execution."""

from __future__ import annotations

import unittest

from sim.joint import candidates, policies, scenarios
from sim.joint.policy_api import StandalonePolicy


def _pending(sc):
    entries = []
    for seq, task in enumerate(sc["tasks"]):
        options = candidates.idle_options(
            task, sc["pool"], sc["model_key"], allow_intra=False,
            allow_projected=True,
        )
        entry = policies.make_entry(
            task, [], seq=seq, arrival_ms=task["arrival_ms"],
            demand=task["prompt_tokens"] + task["max_output_tokens"],
            slo_ttft_ms=task.get("slo_ttft_ms"),
        )
        entry["required_devices"] = set.intersection(*options)
        entries.append(entry)
    return entries


class StandalonePolicyTests(unittest.TestCase):
    def test_uniform_decision_fields_and_opportunity_choice(self):
        sc = scenarios.policy_counterexample("competition")
        policy = StandalonePolicy(sc["pool"], sc["model_key"], lam=20)
        decision = policy.decide(
            _pending(sc), 0, active={d: 0 for d in sc["pool"].device_ids()}
        )
        self.assertEqual(decision["task_id"], "B-soft")
        self.assertEqual(decision["devices"], ["node-a"])
        self.assertEqual(decision["decision_basis"]["externality_mode"], "opportunity")
        self.assertEqual(decision["visible_task_ids"], ["B-soft", "I-soft"])
        self.assertGreater(decision["predicted"]["finish_ms"], 0)
        self.assertGreaterEqual(decision["decision_ms"], 0)
        self.assertEqual(decision["candidate"]["plan"]["action"], "standalone")

    def test_no_future_peeking_and_no_choice_when_busy(self):
        sc = scenarios.policy_counterexample("batch-only")
        policy = StandalonePolicy(sc["pool"], sc["model_key"], lam=20)
        active = {d: 0 for d in sc["pool"].device_ids()}
        decision = policy.decide(_pending(sc), 0, active=active)
        self.assertEqual(decision["visible_task_ids"], ["B-soft"])
        self.assertEqual(decision["devices"], ["node-b"])
        active["node-a"] = active["node-b"] = active["node-c"] = 1
        self.assertIsNone(policy.decide(_pending(sc), 0, active=active))

    def test_baseline_uses_same_entry_shape(self):
        sc = scenarios.policy_counterexample("competition")
        policy = StandalonePolicy(
            sc["pool"], sc["model_key"], policy="cost-aware-eft"
        )
        decision = policy.decide(
            _pending(sc), 0, active={d: 0 for d in sc["pool"].device_ids()}
        )
        self.assertEqual(decision["reason_codes"], ["cost-aware-eft", "admit"])
        self.assertEqual(decision["devices"], ["node-b"])


if __name__ == "__main__":
    unittest.main()
