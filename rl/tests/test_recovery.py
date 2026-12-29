from __future__ import annotations

import unittest

from rl.recovery import RecoveryLedger, injected_fault


class TestRecoveryLedger(unittest.TestCase):
    def test_expired_retry_preserves_identity_without_duplicate_acceptance(self):
        ledger = RecoveryLedger()
        ids = ["s0", "s1"]
        self.assertTrue(ledger.publish("a0", ids, "discarded_expired"))
        self.assertTrue(ledger.publish("a1", ids, "accepted"))
        ledger.consume(ids)
        self.assertEqual(ledger.counts(), dict(
            generated=4, accepted=2, discarded=2, discarded_expired=2,
            discarded_stale=0, pending=0, ready=0, consumed=2,
            duplicate_publications=0,
        ))
        with self.assertRaisesRegex(ValueError, "two attempts"):
            ledger.publish("a2", ids, "accepted")

    def test_unacked_replay_is_idempotent(self):
        ledger = RecoveryLedger()
        ids = ["s0", "s1"]
        self.assertTrue(ledger.publish("a0", ids, "accepted"))
        self.assertFalse(ledger.publish("a0", ids, "accepted"))
        self.assertEqual(ledger.counts()["generated"], 2)
        self.assertEqual(ledger.counts()["duplicate_publications"], 2)
        ledger.consume(ids)
        self.assertEqual(ledger.counts()["consumed"], 2)
        with self.assertRaisesRegex(ValueError, "duplicate sample consumption"):
            ledger.consume(ids)

    def test_conflicting_replay_is_rejected(self):
        ledger = RecoveryLedger()
        ledger.publish("a0", ["s0"], "accepted")
        with self.assertRaisesRegex(ValueError, "changed identity or outcome"):
            ledger.publish("a0", ["s0"], "discarded_expired")
        with self.assertRaisesRegex(ValueError, "changed identity or outcome"):
            ledger.publish("a0", ["other"], "accepted")

    def test_checkpoint_ledger_round_trip_retains_consumption(self):
        ledger = RecoveryLedger()
        ledger.publish("a0", ["s0"], "accepted")
        ledger.publish("a1", ["s1"], "discarded_expired")
        ledger.consume(["s0"])
        restored = RecoveryLedger.from_dict(ledger.to_dict())
        self.assertEqual(restored.counts(), ledger.counts())
        self.assertEqual(restored.consumed_identities, {"s0"})
        with self.assertRaisesRegex(ValueError, "duplicate sample consumption"):
            restored.consume(["s0"])


class TestFaultPreregistration(unittest.TestCase):
    def test_each_fault_fires_only_on_designated_first_attempt(self):
        expected = {0: "lease_ttl", 1: "before_publish", 2: "after_publish_unacked"}
        for batch, fault in expected.items():
            self.assertEqual(injected_fault("recovered", batch, 0), fault)
            self.assertIsNone(injected_fault("recovered", batch, 1))
            self.assertIsNone(injected_fault("control", batch, 0))
        self.assertIsNone(injected_fault("recovered", 3, 0))


if __name__ == "__main__":
    unittest.main()
