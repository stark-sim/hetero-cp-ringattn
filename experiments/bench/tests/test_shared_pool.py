import threading
import time
import unittest

from experiments.bench.shared_pool import PlacementController, PoolState, summarize_run
from rl.dynamic import SampleLedger


def visible(*, pending=(), active=(), pressure=0., backlog=4, owner=None):
    return dict(pending=list(pending), active=list(active), slo_pressure=pressure,
                backlog=backlog, mps_owner=owner, version=0)


class FourArmPolicyTests(unittest.TestCase):
    def test_idle_choices_and_learner_placement_are_not_renames(self):
        state = visible()
        self.assertEqual(PlacementController.choose_rollout("fixed", state)["action"], "cpu")
        self.assertEqual(PlacementController.choose_rollout("online-priority", state)["action"], "cpu")
        self.assertEqual(PlacementController.choose_rollout("idle-borrow", state)["action"], "mps")
        self.assertEqual(PlacementController.choose_rollout("elastic-shared", state)["action"], "mps")
        self.assertEqual(PlacementController.choose_update("fixed", state, "cpu")["action"], "cpu")
        self.assertEqual(PlacementController.choose_update("online-priority", state, "cpu")["action"], "mps")

    def test_online_work_distinguishes_idle_and_elastic_pressure(self):
        low = visible(pending=["arrived"], pressure=.2)
        self.assertEqual(PlacementController.choose_rollout("idle-borrow", low)["action"], "pause")
        self.assertEqual(PlacementController.choose_rollout("elastic-shared", low)["action"], "cpu")
        high = visible(active=["arrived"], pressure=.6)
        self.assertEqual(PlacementController.choose_rollout("elastic-shared", high)["action"], "pause")
        self.assertEqual(PlacementController.choose_update("elastic-shared", high, "cpu")["action"], "mps")
        urgent = visible(active=["arrived"], pressure=.8)
        self.assertEqual(PlacementController.choose_update("elastic-shared", urgent, "cpu")["action"], "pause")

    def test_fixed_never_borrows_and_elastic_uses_backlog_without_future_trace(self):
        for state in (visible(), visible(pending=["a"], pressure=.9), visible(backlog=1)):
            self.assertEqual(PlacementController.choose_rollout("fixed", state)["action"], "cpu")
        tail = PlacementController.choose_rollout("elastic-shared", visible(backlog=1))
        self.assertEqual(tail["action"], "cpu")
        self.assertEqual(tail["reason"], "idle_tail_avoid_borrow")
        self.assertEqual(set(tail["basis"]),
                         {"pending", "active", "backlog", "slo_pressure", "mps_owner"})
        self.assertNotIn("future", tail["basis"])


class BoundaryLeaseTests(unittest.TestCase):
    def test_arrival_reclaims_mps_only_after_rl_boundary(self):
        events = []
        state = PoolState(1, lambda: time.perf_counter() * 1000,
                          lambda kind, **fields: events.append(dict(kind=kind, **fields)))
        rl = state.acquire_mps("rl-b000", "rl")
        state.arrive(dict(task_id="request", arrival_ms=0., actual_arrival_ms=0.,
                          slo_ttft_ms=1000., prompt_tokens=1, output_tokens=1))
        entry = state.next_online()
        acquired = threading.Event()
        result = []

        def use_online():
            lease = state.acquire_mps("request", "online")
            result.append(lease)
            acquired.set()

        thread = threading.Thread(target=use_online)
        thread.start()
        with state.condition:
            while state.mps_waiting_online != 1:
                state.condition.wait(timeout=1.)
        self.assertFalse(acquired.is_set())
        state.release_mps(rl)
        self.assertTrue(acquired.wait(1.))
        thread.join(1.)
        self.assertEqual(result[0]["blocked_by"], "rl-b000")
        self.assertGreaterEqual(result[0]["wait_ms"], 0.)
        self.assertTrue(any(e["kind"] == "reclaim_request" for e in events))
        self.assertTrue(any(e["kind"] == "reclaim_release" for e in events))
        state.release_mps(result[0])
        state.finish_online(entry["task_id"])
        self.assertIsNone(state.next_online())
        self.assertEqual(state.terminal()["mps_owner"], None)


class LedgerAndSummaryTests(unittest.TestCase):
    def test_sample_conservation_and_duplicate_consumption_guard(self):
        ledger = SampleLedger()
        ledger.register(["a", "b"])
        ledger.accept(["a", "b"])
        ledger.consume(["a"])
        self.assertEqual(ledger.counts(), dict(generated=2, accepted=2, discarded=0,
                                               pending=0, ready=1, consumed=1))
        with self.assertRaises(ValueError):
            ledger.consume(["a"])
        ledger.consume(["b"])
        ledger.validate()
        self.assertEqual(ledger.counts()["ready"], 0)

    def test_summary_uses_execution_device_seconds_and_fixed_goodput_window(self):
        run = dict(
            requests=[dict(status="finished", ttft_ms=50., slo_ttft_ms=100., finish_ms=1100.,
                           start_ms=100., device="mps", mps_wait_ms=10., reclaim_wait_ms=5.)],
            batches=[dict(nonzero_adv=4, optimizer_step=1, lag=0,
                          rollout_device="cpu", learner_device="mps",
                          rollout_start=0., rollout_end=2000.,
                          update_start=2000., update_end=3000.,
                          evaluation_start=3000., evaluation_end=3500.,
                          switch_wait_ms=20., adapter_sync_ms=3.)],
            terminal=dict(generated=4, consumed=4, online_queue_max=1),
            quality=[dict(score=.25), dict(score=.5)],
            events=[dict(kind="reclaim_request"), dict(kind="reclaim_release")],
            mps_intervals=[dict(grant_ms=0., release_ms=1000.)], wall_ms=9000.,
        )
        summary = summarize_run(run, 10000.)
        self.assertEqual(summary["slo_met"], 1)
        self.assertAlmostEqual(summary["goodput_per_s"], .1)
        self.assertAlmostEqual(summary["device_seconds"]["cpu"], 2.)
        self.assertAlmostEqual(summary["device_seconds"]["mps"], 2.5)
        self.assertAlmostEqual(summary["device_seconds_by_domain"]["evaluation"]["mps"], .5)
        self.assertNotAlmostEqual(summary["device_seconds"]["mps"], run["wall_ms"] / 1000.)
        self.assertEqual(summary["effective_samples"], 4)
        self.assertEqual(summary["reclaim_releases"], 1)


if __name__ == "__main__":
    unittest.main()
