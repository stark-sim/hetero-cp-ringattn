from __future__ import annotations

import unittest

from rl.dynamic import PlacementController, SampleLedger, sample_lag


class TestPlacementController(unittest.TestCase):
    def test_dynamic_uses_live_service_state(self):
        policy = PlacementController("dynamic")
        self.assertEqual(policy.choose(0, False, 0)[:2], ("mps", "idle_fast_path"))
        device, reason, state = policy.choose(0, True, 0)
        self.assertEqual((device, reason), ("cpu", "learner_busy"))
        self.assertTrue(state["learner_busy"])
        self.assertEqual(policy.choose(1, False, 0)[0], "cpu")
        self.assertEqual(policy.choose(0, False, 1)[0], "cpu")

    def test_static_is_a_real_control(self):
        policy = PlacementController("static")
        for state in ((0, False, 0), (0, True, 0), (1, False, 0)):
            self.assertEqual(policy.choose(*state)[:2], ("cpu", "static_control"))

    def test_bounded_queue_backpressure_precedes_grant(self):
        policy = PlacementController("dynamic", queue_capacity=1, rollout_limit=1)
        self.assertEqual(policy.admission_error(1, 0), "ready_queue_full")
        self.assertEqual(policy.admission_error(0, 1), "rollout_quota_exhausted")
        self.assertIsNone(policy.admission_error(0, 0))


class TestSampleLedger(unittest.TestCase):
    def test_conservation_across_accept_discard_and_pending(self):
        ledger = SampleLedger()
        ledger.register(["a", "b", "c", "d"])
        ledger.accept(["a", "b"])
        ledger.discard(["c"])
        self.assertEqual(ledger.counts(), dict(generated=4, accepted=2, discarded=1,
                                               pending=1, ready=2, consumed=0))
        ledger.consume(["a"])
        ledger.validate()
        self.assertEqual(ledger.counts(), dict(generated=4, accepted=2, discarded=1,
                                               pending=1, ready=1, consumed=1))

    def test_duplicate_consumption_is_rejected(self):
        ledger = SampleLedger()
        ledger.register(["a", "b"])
        ledger.accept(["a", "b"])
        ledger.consume(["a"])
        with self.assertRaisesRegex(ValueError, "already consumed"):
            ledger.consume(["a"])
        with self.assertRaisesRegex(ValueError, "duplicate sample id"):
            ledger.consume(["b", "b"])

    def test_staleness_boundary(self):
        self.assertEqual(sample_lag(3, 4), 1)
        with self.assertRaisesRegex(ValueError, "future"):
            sample_lag(4, 3)


if __name__ == "__main__":
    unittest.main()
