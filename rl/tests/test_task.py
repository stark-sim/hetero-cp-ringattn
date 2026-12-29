from __future__ import annotations

import unittest

from rl import PROMPT_TEMPLATE, TASK_VARIANTS
from rl.task import (
    HOLDOUT_SEED, eval_prompts, holdout_prompts, make_prompts, parse_answer, reward,
    train_prompts,
)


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

    def test_holdout_is_fixed_across_training_seeds_and_excluded(self):
        held = holdout_prompts("small_add", n=32)
        self.assertEqual(held, make_prompts(32, HOLDOUT_SEED, "small_add"))
        held_pairs = {(p["a"], p["b"]) for p in held}
        for seed in (1, 7, 99):
            train = train_prompts("small_add", n=128, seed=seed, exclude=held_pairs)
            self.assertFalse({(p["a"], p["b"]) for p in train} & held_pairs)
            self.assertEqual(holdout_prompts("small_add", n=32), held)

    def test_small_add_ordered_pair_limit_and_explicit_repeats(self):
        all_pairs = make_prompts(441, 7, "small_add")
        self.assertEqual({(p["a"], p["b"]) for p in all_pairs},
                         {(a, b) for a in range(21) for b in range(21)})
        with self.assertRaisesRegex(ValueError, "441 ordered pairs"):
            make_prompts(442, 7, "small_add")
        held = holdout_prompts("small_add", n=32)
        held_pairs = {(p["a"], p["b"]) for p in held}
        with self.assertRaisesRegex(ValueError, "409 of 441"):
            train_prompts("small_add", n=410, seed=7, exclude=held_pairs)
        train = train_prompts(
            "small_add", n=450, seed=7, exclude=held_pairs, allow_repeat=True)
        self.assertEqual(len(train), 450)
        self.assertEqual(len({p["prompt_id"] for p in train}), 450)
        self.assertEqual(len({(p["a"], p["b"]) for p in train}), 409)
        self.assertEqual(sum(p["repeat"] for p in train), 41)
        self.assertFalse({(p["a"], p["b"]) for p in train} & held_pairs)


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
