from __future__ import annotations

import unittest

from rl.audit import block_reason, classify_env, select_variant


class TestSelectVariant(unittest.TestCase):
    def test_first_with_signal(self):
        variants = [
            {"name": "two_digit_add", "pass_rate": 0.0},
            {"name": "small_add", "pass_rate": 0.219},
            {"name": "single_digit_add", "pass_rate": 0.562},
        ]
        chosen, signal, reason = select_variant(variants)
        self.assertEqual(chosen, "small_add")
        self.assertTrue(signal)

    def test_no_signal_closest_to_half(self):
        variants = [{"name": "a", "pass_rate": 1.0}, {"name": "b", "pass_rate": 0.0}]
        chosen, signal, reason = select_variant(variants)
        self.assertFalse(signal)
        self.assertIn(chosen, ("a", "b"))

    def test_empty(self):
        chosen, signal, reason = select_variant([])
        self.assertEqual(chosen, "")
        self.assertFalse(signal)


class TestClassifyEnv(unittest.TestCase):
    def test_learner_and_rollout(self):
        e = classify_env({
            "exe": "/x/py", "torch": "2.14.0", "transformers": "5.16.1",
            "peft": "0.20.0", "trl": "ERR:ModuleNotFoundError",
            "cuda": True, "cuda_device": "RTX 4090",
        })
        self.assertTrue(e["learner_capable"])
        self.assertTrue(e["rollout_capable"])

    def test_no_peft_rollout_only(self):
        e = classify_env({
            "exe": "/x/py", "torch": "2.11.0", "transformers": "5.14.1",
            "peft": "ERR:ModuleNotFoundError", "trl": "ERR:ModuleNotFoundError",
            "cuda": True,
        })
        self.assertFalse(e["learner_capable"])
        self.assertTrue(e["rollout_capable"])

    def test_no_cuda(self):
        e = classify_env({
            "exe": "/x/py", "torch": "2.14.0", "transformers": "5.16.1",
            "peft": "0.20.0", "cuda": False,
        })
        self.assertFalse(e["learner_capable"])
        self.assertFalse(e["rollout_capable"])

    def test_mlx(self):
        e = classify_env({
            "exe": "/x/py", "mlx": "ok", "mlx_lm": "0.32.2",
            "torch": "ERR:ImportError", "transformers": "5.27.1", "tokenizers": "0.23.3",
        })
        self.assertTrue(e["mlx_import_ok"])
        self.assertEqual(e["mlx_error"], "")
        e2 = classify_env({
            "exe": "/y/py", "mlx": "ok", "mlx_lm": "ERR:ImportError:dlopen",
            "torch": "ERR:ImportError:dlopen", "transformers": "5.8.0", "tokenizers": "0.22.2",
        })
        self.assertFalse(e2["mlx_import_ok"])
        self.assertIn("ImportError", e2["mlx_error"])


class TestBlockReason(unittest.TestCase):
    def test_reasons(self):
        self.assertEqual(block_reason([], True, False), "no_python_envs")
        self.assertEqual(
            block_reason([{"torch": "ERR:ModuleNotFoundError", "transformers": "ERR:ModuleNotFoundError"}], True, False),
            "no_torch",
        )
        self.assertEqual(
            block_reason([{"torch": "2.11.0", "transformers": "ERR:X", "cuda": True}], True, False),
            "no_transformers",
        )
        self.assertEqual(
            block_reason([{"torch": "2.11.0", "transformers": "5.14.1", "cuda": False}], True, False),
            "no_cuda",
        )
        self.assertEqual(
            block_reason([{"torch": "2.11.0", "transformers": "5.14.1", "cuda": True}], False, False),
            "model_missing",
        )
        self.assertEqual(
            block_reason([{"torch": "2.11.0", "transformers": "5.14.1", "cuda": True}], True, False),
            "smoke_failed",
        )
        self.assertEqual(
            block_reason([{"torch": "2.11.0", "transformers": "5.14.1", "cuda": True}], True, True),
            "not_capable",
        )


if __name__ == "__main__":
    unittest.main()
