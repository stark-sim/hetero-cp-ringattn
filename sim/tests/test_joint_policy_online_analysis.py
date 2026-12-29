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
    return {
        "task_id": task["task_id"], "device": device, "status": "finished",
        "admission_ms": task["arrival_ms"] + 10.0, "service_ms": 200.0,
        "predicted_service_ms": 190.0, "ttft_ms": 80.0, "decision_ms": 0.2,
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
        self.assertEqual(result["policy_holdout_prediction"]["ttft_signed_ms"]["bias_ms"], -10.0)
        self.assertNotEqual(result["first_table_recomputed"], real["first_table"])


if __name__ == "__main__":
    unittest.main()
