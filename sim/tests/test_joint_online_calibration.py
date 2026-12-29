"""Calibration-only selection and holdout exclusion guarantees."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from sim.joint import online_calibration


class OnlineCalibrationTests(unittest.TestCase):
    def test_extraction_does_not_carry_holdout(self):
        params = {
            "cpu.weights_mib": {"value": 100},
            "cpu.bytes_per_token_all_layers": {"value": 1024},
        }
        doc = {
            "model": "m", "profiles": {"cpu": {"source": "measured"}},
            "traces": {"calibration": [], "holdout": [{"task_id": "secret-holdout"}]},
            "runs": [{
                "trace_id": "calibration",
                "requests": [{
                    "candidates": [{
                        "plan": {"devices": ["cpu"]},
                        "estimate": {"params": params},
                    }],
                }],
            }],
        }
        extracted = online_calibration.calibration_input(doc)
        self.assertFalse(extracted["holdout_included"])
        self.assertNotIn("secret-holdout", str(extracted))

    def test_selection_rule_freezes_best_calibration_row(self):
        def fake_run(record, mode, lam):
            return {
                "externality_mode": mode, "lam": lam, "mu": 0.5,
                "interactive_slo_met": 2 if lam == 0 else 0,
                "interactive_slo_total": 2,
                "batch_wait_max_ms": 0 if lam == 0 else 75,
                "device_seconds": 1.0, "fingerprint": [], "run": {},
            }
        with patch.object(online_calibration, "_run", side_effect=fake_run):
            result = online_calibration.select({"holdout_included": False})
        self.assertEqual(result["selected"]["lam"], 0)
        self.assertEqual(result["frozen_for_real_execution"]["externality_mode"], "opportunity")
        with self.assertRaises(ValueError):
            online_calibration.select({"holdout_included": True})


if __name__ == "__main__":
    unittest.main()
