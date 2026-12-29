import tempfile
import unittest
from pathlib import Path

import torch

from rl.recovery import AcknowledgementFault, RecoveryLedger
from rl.shared_pool import CacheRegistry, now
from rl.shared_pool_recovery import (ExecutionBoundaryFault, SharedRecoveryRunner,
                                     injected_shared_fault)


class SharedRecoveryTests(unittest.TestCase):
    def test_faults_fire_only_on_preregistered_attempts(self):
        expected = {0: "lease_ttl", 1: "before_execute", 2: "before_publish",
                    3: "after_publish_unacked"}
        for batch, fault in expected.items():
            self.assertEqual(injected_shared_fault("recovered", batch, 0), fault)
            self.assertIsNone(injected_shared_fault("recovered", batch, 1))
            self.assertIsNone(injected_shared_fault("control", batch, 0))
        self.assertIsNone(injected_shared_fault("recovered", 4, 0))

    def bare_runner(self):
        runner = SharedRecoveryRunner.__new__(SharedRecoveryRunner)
        runner.arm = "recovered"
        runner.batches = [[{"prompt": "unused", "answer": 0}] for _ in range(5)]
        runner.seed = 7
        runner.version = 0
        runner.lease_counter = 0
        runner.quota = {"rollout": 0, "learner": 0}
        runner.active_lease = None
        runner.events = []
        runner.begin = now()
        runner.registry = CacheRegistry()
        runner.executed_samples = 0
        runner.unpublished_samples = 0
        runner.preexecute_failures = 0
        runner.ledger = RecoveryLedger()
        runner.publications = []
        runner.ready = []
        return runner

    def test_before_execute_releases_lease_without_samples_or_kv(self):
        runner = self.bare_runner()
        with self.assertRaises(ExecutionBoundaryFault) as caught:
            runner.execute_attempt(1, 0)
        self.assertEqual(caught.exception.boundary, "before_execute")
        self.assertEqual(runner.executed_samples, 0)
        self.assertEqual(runner.unpublished_samples, 0)
        self.assertEqual(runner.preexecute_failures, 1)
        self.assertIsNone(runner.active_lease)
        self.assertEqual(runner.quota["rollout"], 0)
        self.assertEqual(runner.registry.active_count(), 0)
        self.assertEqual(runner.ledger.counts()["generated"], 0)
        fault = next(e for e in runner.events if e["kind"] == "execution_fault")
        self.assertEqual(fault["executed"], 0)

    def test_ack_replay_deduplicates_publication_and_consumption(self):
        ledger = RecoveryLedger()
        ids = ["s0", "s1", "s2", "s3"]
        self.assertTrue(ledger.publish("b3-a0", ids, "accepted"))
        self.assertFalse(ledger.publish("b3-a0", ids, "accepted"))
        self.assertEqual(ledger.counts()["generated"], 4)
        self.assertEqual(ledger.counts()["duplicate_publications"], 4)
        ledger.consume(ids)
        self.assertEqual(ledger.counts()["consumed"], 4)
        with self.assertRaises(ValueError):
            ledger.consume(ids)

    def test_checkpoint_roundtrip_restores_optimizer_and_ready_without_regeneration(self):
        parameter = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3)
        parameter.sum().backward()
        optimizer.step()
        ledger = RecoveryLedger()
        ledger.publish("b2-a1", ["b2-s0"], "accepted")
        ready = [dict(batch=2, attempt_id="b2-a1", sample_ids=["b2-s0"],
                      samples=[dict(output_ids=[9], reward=0.)])]
        state = dict(adapter={"lora": torch.tensor([2.])}, optimizer=optimizer.state_dict(),
                     version=1, ledger=ledger.to_dict(), ready=ready, next_batch=2,
                     executed_samples=20)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(state, path)
            restored = torch.load(path, map_location="cpu", weights_only=False)
        new_parameter = torch.nn.Parameter(torch.tensor(1.))
        new_optimizer = torch.optim.AdamW([new_parameter], lr=1e-3)
        new_optimizer.load_state_dict(restored["optimizer"])
        self.assertEqual(int(new_optimizer.state[new_parameter]["step"]), 1)
        self.assertEqual(restored["adapter"]["lora"].item(), 2.)
        self.assertEqual(restored["next_batch"], 2)
        self.assertEqual(restored["executed_samples"], 20)
        self.assertEqual(restored["ready"][0]["samples"][0]["output_ids"], [9])
        self.assertEqual(RecoveryLedger.from_dict(restored["ledger"]).counts()["ready"], 1)


if __name__ == "__main__":
    unittest.main()
