from __future__ import annotations

import unittest

from rl import PROMPT_TEMPLATE, TASK_VARIANTS
from rl.task import eval_prompts, make_prompts, parse_answer, reward, train_prompts


class TestTaskPrompts(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = make_prompts(16, 7, "two_digit_add")
        b = make_prompts(16, 7, "two_digit_add")
        self.assertEqual(a, b)

    def test_counts_and_fields(self):
        tr = train_prompts("small_add")
        ev = eval_prompts("small_add", train=tr)
        self.assertEqual(len(tr), 64)
        self.assertEqual(len(ev), 32)
        for p in tr + ev:
            self.assertEqual(p["prompt"], PROMPT_TEMPLATE.format(a=p["a"], b=p["b"]))
            self.assertEqual(p["answer"], p["a"] + p["b"])
            self.assertTrue(p["prompt"].startswith("Compute "))

    def test_unique_pairs_and_disjoint_eval(self):
        for v in TASK_VARIANTS:
            tr = train_prompts(v)
            ev = eval_prompts(v, train=tr)
            tr_pairs = set((p["a"], p["b"]) for p in tr)
            ev_pairs = set((p["a"], p["b"]) for p in ev)
            self.assertEqual(len(tr_pairs), len(tr))
            self.assertEqual(len(ev_pairs), len(ev))
            self.assertEqual(tr_pairs & ev_pairs, set())

    def test_unknown_variant_raises(self):
        with self.assertRaises(ValueError):
            make_prompts(4, 1, "nope")


class TestReward(unittest.TestCase):
    def test_last_integer_rule(self):
        self.assertEqual(parse_answer(" 14 + 86 = 100"), (100, True))
        self.assertEqual(parse_answer(" 3 + 4 = 7."), (7, True))
        self.assertEqual(parse_answer(" no digits here"), (None, False))
        self.assertEqual(parse_answer(" -5"), (-5, True))

    def test_reward(self):
        self.assertEqual(reward(" 14 + 86 = 100", 100)["reward"], 1.0)
        self.assertEqual(reward(" 14 + 86 = 99", 100)["reward"], 0.0)
        r = reward("oops", 100)
        self.assertEqual(r["reward"], 0.0)
        self.assertFalse(r["parse_ok"])
        # echoed expression without answer -> parsed operand is not the answer
        r2 = reward(" 14 + 86 =", 100)
        self.assertEqual(r2["reward"], 0.0)
        self.assertTrue(r2["parse_ok"])


if __name__ == "__main__":
    unittest.main()
