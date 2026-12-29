"""Independent recomputation of frozen real-machine policy records."""

from __future__ import annotations

import unittest

from sim.joint.policy_online_analysis import audit


def _task(task_id, cls, arrival, slo=None):
    return {
        "task_id": task_id, "load_class": cls, "arrival_ms": arrival,
        "slo_ttft_ms": slo,
    }


def _request(task, device="mps"):
    arrival = task["arrival_ms"]
    return {
        "task_id": task["task_id"], "device": device, "status": "finished",
        "arrival_ms": arrival, "admission_ms": arrival + 10.0, "service_ms": 200.0,
        "predicted_service_ms": 190.0, "ttft_ms": 80.0, "decision_ms": 0.2,
        "first_token_ms": arrival + 80.0,
        # Decision-time absolute prediction (arrival clock): predicts the first
        # token 5 ms early, independent of the actual admission delay.
        "predicted": {"first_token_ms": arrival + 75.0, "service_ms": 190.0},
        "decision_basis": {"externality_mode": "opportunity", "lam": 0.0, "mu": 0.5},
        "candidates": [{
            "plan": {"devices": [device]},
            "estimate": {"per_device": {device: {"first_token_ms": 60.0}}},
        }],
    }


class PolicyOnlineAnalysisTests(unittest.TestCase):
    def test_recomputes_new_holdout_without_using_reported_table(self):
        tasks = [_task("b", "batch", 0), _task("i", "interactive", 20, 90)]
        runs = []
        for mode in ("count", "opportunity"):
            runs.append({
                "run_id": "h-r1-" + mode, "trace_id": "policy-holdout",
                "policy": "l1-joint", "repeat": 1, "lam": 0.0,
                "externality_mode": mode, "occupancy_after": {},
                "requests": [_request(t) for t in tasks],
            })
        real = {
            "traces": {"policy-holdout": tasks}, "runs": runs,
            "observation_window_ms": 1000, "first_table": [{"wrong": 999}],
            "mac_coordination": {"holder": "OnlineB"},
        }
        freeze = {"frozen_for_real_execution": {
            "externality_mode": "opportunity", "lam": 0.0, "mu": 0.5,
        }}
        original = {"traces": {"holdout": [_task("old", "batch", 0)]}}
        result = audit(real, freeze, original)
        self.assertEqual(result["verdict"], "recomputed-pass")
        self.assertEqual(result["runs"][0]["interactive_slo_met"], 1)
        self.assertEqual(result["runs"][0]["interactive_goodput_per_s"], 1.0)
        self.assertEqual(result["runs"][0]["batch_wait_max_ms"], 10.0)
        self.assertEqual(result["policy_holdout_prediction"]["service_signed_ms"]["bias_ms"], -10.0)
        # Decision-time prediction (predicted block) differs from the
        # admission-reconstructed figure, proving the two timepoints are kept
        # separate rather than mixing in the actual admission delay.
        self.assertEqual(result["policy_holdout_prediction"]["first_token_signed_ms"]["bias_ms"], -5.0)
        self.assertEqual(result["policy_holdout_prediction"]["ttft_signed_ms"]["bias_ms"], -5.0)
        self.assertEqual(result["policy_holdout_prediction"]["ttft_reconstruct_signed_ms"]["bias_ms"], -10.0)
        self.assertNotEqual(result["policy_holdout_prediction"]["ttft_signed_ms"]["bias_ms"],
                            result["policy_holdout_prediction"]["ttft_reconstruct_signed_ms"]["bias_ms"])
        self.assertNotEqual(result["first_table_recomputed"], real["first_table"])

    def test_legacy_record_without_predicted_block_falls_back(self):
        from sim.joint.policy_online_analysis import _prediction_rows
        task = _task("b", "batch", 0)
        req = _request(task)
        del req["predicted"]  # legacy archive shape
        run = {"run_id": "legacy-r1", "requests": [req]}
        row = _prediction_rows(run)[0]
        self.assertIsNone(row["first_token_signed_ms"])
        # ttft_signed degrades to the admission-reconstructed figure.
        self.assertEqual(row["ttft_signed_ms"], row["ttft_reconstruct_signed_ms"])


if __name__ == "__main__":
    unittest.main()
