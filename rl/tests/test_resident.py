"""Offline verification of the 018 batch and freshness contracts."""
import copy
import unittest

from rl import resident, task


class ResidentTests(unittest.TestCase):
    def setUp(self):
        train = task.train_prompts("small_add", n=2, seed=7)
        held = task.eval_prompts("small_add", n=1, seed=7, train=train)
        self.data = dict(seed=7, prompts=1, batches=2, group=2, held=1, evaluation=held, runs=[])
        for name in ("serial", "static", "pipeline"):
            run = dict(arm=name, initial="same", final="changed", batches=[], train_window_ms=12)
            self.data["runs"].append(run)
            for i, prompt in enumerate(train):
                samples = [dict(prompt_id=prompt["prompt_id"], prompt=prompt["prompt"],
                                prompt_ids=[1], output_ids=[2], completion=str(prompt["answer"] + j),
                                reward=float(j == 0)) for j in range(2)]
                lag = int(name == "pipeline" and i == 1)
                run["batches"].append(dict(
                    batch=i, sample_version=i-lag, lag=lag, samples=samples, nonzero_adv=2,
                    optimizer_step=i+1, rollout_start=6*i-2*lag, rollout_end=6*i+3,
                    update_start=6*i+3, update_end=6*i+6, wait_ms=3,
                ))

    def test_overlap_is_intersection_of_actual_intervals(self):
        resident.validate(self.data)
        self.assertEqual([resident.summarize(r)["overlap_ms"] for r in self.data["runs"]],
                         [0, 0, 2])

    def test_optimizer_reset_and_version_drift_rejected(self):
        batch = self.data["runs"][2]["batches"][1]
        for key, wrong in [("optimizer_step", 1), ("lag", 0), ("sample_version", 1)]:
            old = batch[key]
            batch[key] = wrong
            with self.assertRaises(ValueError):
                resident.validate(self.data)
            batch[key] = old

    def test_rewards_are_recomputed(self):
        self.data["runs"][1]["batches"][0]["samples"][0]["reward"] = 0.
        with self.assertRaises(ValueError):
            resident.validate(self.data)


class QualityProtocolTests(unittest.TestCase):
    @staticmethod
    def sample(prompt, completion, decode, advantage):
        judged = task.reward(completion, prompt["answer"])
        return dict(
            prompt_id=prompt["prompt_id"], prompt=prompt["prompt"], a=prompt["a"],
            b=prompt["b"], answer=prompt["answer"], completion=completion,
            prompt_ids=[1], output_ids=[2], reward=judged["reward"],
            parsed=judged["parsed"], parse_ok=judged["parse_ok"], terminated=False,
            truncated=False, decode=decode, advantage=advantage,
        )

    def make_data(self, seed):
        held = task.holdout_prompts("small_add", n=1)
        held_pairs = {(p["a"], p["b"]) for p in held}
        train = task.train_prompts("small_add", n=2, seed=seed, exclude=held_pairs)
        data = dict(
            protocol=resident.QUALITY_PROTOCOL, seed=seed, holdout_seed=task.HOLDOUT_SEED,
            prompts=1, batches=2, group=2, held=1, eval_every=1, evaluation=held,
            arms=["serial", "static", "pipeline"], ordered_pairs=441,
            available_train_pairs=440, allow_repeat=False,
            train_sampling="without replacement", unique_train_pairs=2,
            repeated_occurrences=0, quality_target=None, eos_token_id=151645,
            max_new_tokens=8, runs=[],
        )
        for name in data["arms"]:
            run = dict(
                arm=name, initial="same", final="changed", batches=[], quality=[],
                train_window_ms=12, eval_before=0., eval_after=0., eval_every=1, sync_ms=0.,
            )
            data["runs"].append(run)
            for i, prompt in enumerate(train):
                samples = [
                    self.sample(prompt, str(prompt["answer"]), "sample", 0.999800039992),
                    self.sample(prompt, str(prompt["answer"] + 1), "sample", -0.999800039992),
                ]
                # Every batch is an evaluation barrier in this fixture, so even
                # the pipeline samples the current rather than a stale adapter.
                lag = 0
                run["batches"].append(dict(
                    batch=i, sample_version=i-lag, lag=lag, samples=samples, nonzero_adv=2,
                    optimizer_step=i+1, sampling_score=.5, zero_reward_groups=0,
                    one_reward_groups=0, truncated=0, rollout_start=6*i-2*lag,
                    rollout_end=6*i+3, update_start=6*i+3, update_end=6*i+6, wait_ms=3,
                ))
            for i in range(3):
                evaluated = self.sample(held[0], str(held[0]["answer"] + 1), "greedy", 0.)
                run["quality"].append(dict(
                    batch=i, optimizer_step=i, sample_version=i,
                    adapter="same" if i == 0 else "changed", score=0.,
                    samples=[evaluated], decode="greedy",
                ))
        return data

    def setUp(self):
        self.data = self.make_data(7)

    def test_multi_seed_schedule_and_unreached_target_report(self):
        other = self.make_data(17)
        for run in self.data["runs"]:
            run["seed"] = 7
        for run in other["runs"]:
            run["seed"] = 17
        order = [(7, "serial"), (7, "static"), (7, "pipeline"),
                 (17, "static"), (17, "pipeline"), (17, "serial")]
        by_key = {(r["seed"], r["arm"]): r for r in self.data["runs"] + other["runs"]}
        multi = {k: copy.deepcopy(v) for k, v in self.data.items() if k not in {"runs", "seed"}}
        multi.update(
            seeds=[7, 17], run_order=[dict(seed=s, arm=a) for s, a in order],
            runs=[by_key[key] for key in order], quality_target=.25,
        )
        resident.validate(multi)
        text = resident.report(multi)
        self.assertIn("0/2", text)
        self.assertIn("未达标", text)
        multi["run_order"][0]["arm"] = "pipeline"
        with self.assertRaisesRegex(ValueError, "schedule"):
            resident.validate(multi)

    def test_quality_protocol_recomputes_judgments_and_advantages(self):
        resident.validate(self.data)
        self.data["runs"][0]["batches"][0]["samples"][0]["advantage"] = 0.
        with self.assertRaisesRegex(ValueError, "group advantage"):
            resident.validate(self.data)

    def test_fixed_holdout_and_truncation_are_validated(self):
        resident.validate(self.data)
        quality = self.data["runs"][0]["quality"][-1]["samples"][0]
        quality["truncated"] = True
        with self.assertRaisesRegex(ValueError, "truncation"):
            resident.validate(self.data)

    def test_quality_curve_contains_actual_steps_and_per_question_report(self):
        resident.validate(self.data)
        text = resident.report(self.data)
        self.assertIn("实际优化器步数/版本", text)
        self.assertIn("最终留出逐题判分", text)
        self.assertIn("441 个有序数对", text)
        self.assertIn("贪心得分未变化", text)
