import unittest

from experiments.bench.shared_pool_recovery import (OnlineTrace, online_eof_injected,
                                                     summarize_run)
from rl.shared_pool import CacheRegistry


class OnlineRecoveryTests(unittest.TestCase):
    def test_eof_only_fires_on_frozen_request_and_attempt(self):
        self.assertTrue(online_eof_injected("recovered", "burst-1", 0))
        self.assertFalse(online_eof_injected("recovered", "burst-1", 1))
        self.assertFalse(online_eof_injected("control", "burst-1", 0))
        self.assertFalse(online_eof_injected("recovered", "burst-0", 0))

    def test_retry_marks_same_model_and_mps_slot(self):
        model = object()
        trace = OnlineTrace("recovered", model, None, [], CacheRegistry())
        trace.state.active["burst-1"] = {"status": "running"}
        version = trace.state.version
        trace.mark_retry("burst-1", "burst-1-a000")
        self.assertEqual(trace.state.active["burst-1"]["status"], "retry_waiting_mps")
        self.assertEqual(trace.state.version, version + 1)
        event = trace.events[-1]
        self.assertEqual(event["kind"], "online_retry")
        self.assertEqual(event["same_instance"], id(model))
        self.assertEqual(event["same_slot"], "mps")

    def test_summary_retains_fault_slo_violation_and_recovery_accounting(self):
        prereg = dict(online_trace=dict(observation_window_ms=90000))
        run = dict(
            preregistration=prereg, wall_ms=76000.,
            online=dict(requests=[dict(slo_met=False, finish_ms=1000., ttft_ms=700.),
                                  dict(slo_met=True, finish_ms=1200., ttft_ms=100.)],
                        attempts=[dict(status="failed"), dict(status="finished"),
                                  dict(status="finished")]),
            rl=dict(terminal=dict(executed=28, generated=24, accepted=20, consumed=20,
                                  discarded_expired=4, unpublished=4,
                                  duplicate_publications=4, preexecute_failures=1),
                    batches=[dict(nonzero_adv=4, optimizer_step=1)],
                    eval_before=.125, eval_after=.125,
                    resume=dict(recovery_window_ms=1234., resume_load_ms=1000.)),
        )
        summary = summarize_run(run)
        self.assertEqual(summary["slo_met"], 1)
        self.assertEqual(summary["slo_violated"], 1)
        self.assertEqual(summary["online_failed_attempts"], 1)
        self.assertEqual(summary["executed"], 28)
        self.assertEqual(summary["generated"], 24)
        self.assertEqual(summary["consumed"], 20)
        self.assertEqual(summary["duplicate_publications"], 4)
        self.assertEqual(summary["resume_window_ms"], 1234.)
        self.assertAlmostEqual(summary["goodput_per_s"], 1 / 90.)


if __name__ == "__main__":
    unittest.main()
