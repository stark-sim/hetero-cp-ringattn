"""Read-only audit of independently measured calibration/holdout records."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from sim.joint.online_analysis import audit


class OnlineAnalysisTests(unittest.TestCase):
    def test_holdout_ttft_error_uses_request_arrival(self):
        request = {
            "task_id": "holdout/i", "device": "mps", "status": "finished",
            "admission_ms": 160.0, "arrival_ms": 150.0,
            "predicted_service_ms": 200.0, "service_ms": 230.0,
            "ttft_ms": 170.0, "decision_id": "d1",
            "candidates": [{
                "plan": {"devices": ["mps"]},
                "estimate": {"per_device": {"mps": {"first_token_ms": 100.0}}},
            }],
        }
        doc = {
            "model": "m", "environment": "test", "observation_window_ms": 1000,
            "profiles": {"mps": {"source": "measured"}}, "slo_gap": {},
            "first_table": [{"run_ids": ["holdout-r1-l1-joint"]}],
            "runs": [{
                "run_id": "holdout-r1-l1-joint", "trace_id": "holdout",
                "policy": "l1-joint", "repeat": 1, "requests": [request],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "online.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            result = audit(path)
        row = result["rows"][0]
        self.assertEqual(row["predicted_ttft_ms"], 110.0)
        stats = result["errors"]["holdout"]["mps"]
        self.assertEqual(stats["ttft"]["bias_ms"], -60.0)
        self.assertEqual(stats["service"]["bias_ms"], -30.0)
        self.assertEqual(stats["service"]["n"], 1)
        self.assertIn("no real-machine holdout execution", result["boundary"])


if __name__ == "__main__":
    unittest.main()
