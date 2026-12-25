from __future__ import annotations

import copy
import unittest

from rl.e6 import (
    E6Error,
    aggregate_from_events,
    arm_plan_from_audit,
    extract_result,
    percentile,
    replay_colocated_steps,
)
from rl.events import EVENT_KINDS, validate_stream
from rl.scheduler import Scheduler


class TestExtractResult(unittest.TestCase):
    def test_marker_with_noise(self):
        out = "loading model...\nwarning: x\n__RL_RESULT__ {\"ok\": true, \"n\": 3}\n"
        self.assertEqual(extract_result(out), {"ok": True, "n": 3})

    def test_last_marker_wins(self):
        out = "__RL_RESULT__ {\"a\": 1}\ntrailing\n__RL_RESULT__ {\"a\": 2}\n"
        self.assertEqual(extract_result(out), {"a": 2})

    def test_no_marker(self):
        with self.assertRaises(E6Error):
            extract_result("nothing here\n")

    def test_bad_json(self):
        with self.assertRaises(E6Error):
            extract_result("__RL_RESULT__ {not json}\n")

    def test_non_dict_json(self):
        with self.assertRaises(E6Error):
            extract_result("__RL_RESULT__ [1, 2]\n")


class TestPercentile(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(percentile([], 50), 0)

    def test_nearest_rank(self):
        vals = [5, 1, 4, 2, 3]
        self.assertEqual(percentile(vals, 50), 3)
        self.assertEqual(percentile(vals, 90), 5)
        self.assertEqual(percentile(vals, 100), 5)
        self.assertEqual(percentile(vals, 0), 1)
        self.assertEqual(percentile([10, 20], 50), 10)


class TestAggregateFromEvents(unittest.TestCase):
    def test_empty_events(self):
        doc = aggregate_from_events([])
        self.assertEqual(doc["schema"], "rl-run-v0")
        self.assertEqual(doc["data_source"], "measured:e6-rl")
        self.assertEqual(doc["window_ms"], 0)
        self.assertEqual(set(doc["counts"].keys()), set(EVENT_KINDS))
        self.assertEqual(doc["samples"]["accepted"], 0)
        self.assertEqual(doc["samples"]["samples_per_s"], 0.0)
        self.assertEqual(doc["learner"]["steps_completed"], 0)
        self.assertEqual(doc["learner"]["utilization"], 0.0)
        self.assertEqual(doc["staleness"]["n_consumed"], 0)
        self.assertEqual(doc["reward"]["curve"], [])
        self.assertEqual(doc["meta"], {})

    def test_scenario_with_lag_and_discard(self):
        s = Scheduler(max_staleness=2)
        s.publish_version("sha-1", 1, 100)
        s.grant_lease("worker-a", ["p000", "p001"], 60000, 110)
        s.rollout_start("s0", "lease-0001", "p000", 120)
        s.rollout_finish("s0", "3", 1.0, True, 125)
        self.assertTrue(s.ingest("s0", 125))
        s.publish_version("sha-2", 2, 130)
        s.begin_learner_step(1, 140)  # consumes s0 at consume_version=2, policy 1 -> lag 1
        s.finish_learner_step(1, 0.25, 160)  # busy 20
        s.grant_lease("worker-a", ["p000"], 60000, 170)
        s.rollout_start("s1", "lease-0002", "p000", 171)
        s.rollout_finish("s1", "5", 0.0, False, 175)
        self.assertTrue(s.ingest("s1", 175))  # lag 0
        s.rollout_start("s2", "lease-0002", "p000", 176)
        s.rollout_finish("s2", "7", 0.0, False, 177)
        s.publish_version("sha-3", 3, 180)
        s.publish_version("sha-4", 4, 181)
        s.publish_version("sha-5", 5, 182)
        self.assertFalse(s.ingest("s2", 190))  # lag 3 > 2 -> discard
        s.validate()

        eval_points = [{"step": 1, "eval_reward": 0.5, "eval_ms": 70, "eval_passed": 16, "eval_n": 32}]
        doc = aggregate_from_events(s.events, {"arm": "x"}, eval_points)

        self.assertEqual(doc["arm"], "x")
        self.assertEqual(doc["meta"], {"arm": "x"})
        self.assertEqual(sum(doc["counts"].values()), len(s.events))
        self.assertEqual(doc["counts"]["version_publish"], 5)
        self.assertEqual(doc["counts"]["lease_grant"], 2)
        self.assertEqual(doc["counts"]["rollout_finish"], 3)
        self.assertEqual(doc["counts"]["sample_discard_stale"], 1)
        self.assertEqual(doc["window_ms"], 90)
        self.assertEqual(doc["samples"]["finished"], 3)
        self.assertEqual(doc["samples"]["accepted"], 2)
        self.assertEqual(doc["samples"]["discarded_stale"], 1)
        self.assertAlmostEqual(doc["samples"]["samples_per_s"], round(2 / 0.09, 4))
        self.assertEqual(doc["learner"]["steps_completed"], 1)
        self.assertEqual(doc["learner"]["busy_ms"], 20)
        self.assertEqual(doc["learner"]["step_busy_ms"], [20])
        self.assertAlmostEqual(doc["learner"]["utilization"], round(20 / 90.0, 4))
        st = doc["staleness"]
        self.assertEqual(st["n_consumed"], 1)
        self.assertEqual(st["max"], 1)
        self.assertEqual(st["mean"], 1.0)
        self.assertEqual(st["p50"], 1)
        self.assertEqual(st["p90"], 1)
        self.assertEqual(st["histogram"], {"1": 1})
        self.assertEqual(st["discarded_count"], 1)
        self.assertEqual(st["discarded_lags"], [3])
        self.assertEqual(st["discarded_histogram"], {"3": 1})
        self.assertEqual(len(doc["reward"]["curve"]), 1)
        row = doc["reward"]["curve"][0]
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["train_reward_mean"], 0.25)
        self.assertEqual(row["n_samples"], 1)
        self.assertEqual(row["busy_ms"], 20)
        self.assertEqual(row["eval_reward"], 0.5)
        self.assertEqual(
            doc["reward"]["eval"],
            [{"step": 1, "eval_reward": 0.5, "eval_ms": 70, "eval_passed": 16, "eval_n": 32}],
        )

    def test_invalid_stream_rejected(self):
        with self.assertRaises(Exception):
            aggregate_from_events([{"kind": "nope"}])


class TestReplayColocatedSteps(unittest.TestCase):
    def _detail(self):
        return [
            {
                "step": 1,
                "rollout_ms": 100,
                "update_ms": 40,
                "eval_ms": 30,
                "eval_reward": 0.25,
                "adapter_sha256": "sha-1",
                "train_reward_mean": 0.5,
                "samples": [
                    {"prompt_id": "p000", "completion": " 3", "reward": 1.0, "parse_ok": True},
                    {"prompt_id": "p000", "completion": " 4", "reward": 0.0, "parse_ok": True},
                ],
            },
            {
                "step": 2,
                "rollout_ms": 80,
                "update_ms": 50,
                "eval_ms": 0,
                "adapter_sha256": "sha-2",
                "train_reward_mean": 0.25,
                "samples": [
                    {"prompt_id": "p001", "completion": " 5", "reward": 0.0, "parse_ok": True},
                    {"prompt_id": "p001", "completion": "no number", "reward": 0.0, "parse_ok": False},
                ],
            },
        ]

    def test_events_and_aggregation(self):
        events = replay_colocated_steps(self._detail(), arm="a")
        validate_stream(events)
        doc = aggregate_from_events(events, {"arm": "a"})
        counts = doc["counts"]
        self.assertEqual(counts["lease_grant"], 2)
        self.assertEqual(counts["lease_release"], 2)
        self.assertEqual(counts["rollout_start"], 4)
        self.assertEqual(counts["rollout_finish"], 4)
        self.assertEqual(counts["learner_step_start"], 2)
        self.assertEqual(counts["learner_step_finish"], 2)
        self.assertEqual(counts["version_publish"], 2)
        self.assertEqual(counts["sample_discard_stale"], 0)
        self.assertEqual(doc["samples"]["accepted"], 4)
        self.assertEqual(doc["learner"]["steps_completed"], 2)
        self.assertEqual(doc["learner"]["step_busy_ms"], [40, 50])
        self.assertEqual(doc["learner"]["busy_ms"], 90)
        self.assertEqual(doc["window_ms"], 300)
        self.assertAlmostEqual(doc["samples"]["samples_per_s"], round(4 / 0.3, 4))
        self.assertAlmostEqual(doc["learner"]["utilization"], round(90 / 300.0, 4))
        self.assertEqual(doc["staleness"]["max"], 0)
        self.assertEqual(doc["staleness"]["n_consumed"], 4)
        self.assertEqual(doc["staleness"]["histogram"], {"0": 4})

        pubs = [ev for ev in events if ev["kind"] == "version_publish"]
        self.assertEqual([ev["version"] for ev in pubs], [1, 2])
        self.assertEqual([ev["parent_version"] for ev in pubs], [0, 1])
        self.assertEqual([ev["adapter_sha256"] for ev in pubs], ["sha-1", "sha-2"])
        sids = [ev["sample_id"] for ev in events if ev["kind"] == "rollout_start"]
        self.assertEqual(sids, ["a-s01-000", "a-s01-001", "a-s02-000", "a-s02-001"])

    def test_ts_monotonic(self):
        events = replay_colocated_steps(self._detail(), arm="a")
        tss = [int(ev["ts_ms"]) for ev in events]
        self.assertEqual(tss, sorted(tss))


class TestArmPlanFromAudit(unittest.TestCase):
    def _audit(self):
        return {
            "hosts": [
                {
                    "name": "white",
                    "status": "ready",
                    "host": "stark@white",
                    "backend": "cuda",
                    "gpu": "RTX 4090",
                    "learner_env": "/py/white",
                    "rollout_env": "/py/white",
                    "model_paths": {"Qwen2-0.5B": "/models/qwen"},
                },
                {
                    "name": "laptop",
                    "status": "ready",
                    "host": "stark@laptop",
                    "backend": "cuda",
                    "gpu": "RTX 4060",
                    "rollout_env": "/py/laptop",
                    "model_paths": {"Qwen2-0.5B": "/models/qwen"},
                },
                {
                    "name": "local-mac",
                    "backend": "mps",
                    "rollout_env": "~/.venv-rl-mlx/bin/python",
                    "model_dir": "/local/qwen",
                    "mlx_rollout_ready": True,
                    "gpu": "Apple Silicon (MLX)",
                },
                {
                    "name": "pearl",
                    "status": "ready",
                    "host": "stark@pearl",
                    "backend": "hip",
                    "gpu": "MI300X",
                    "rollout_env": "/py/pearl",
                    "rollout_ready": True,
                    "model_paths": {"Qwen2-0.5B": "/models/qwen"},
                },
            ],
            "learnability": {"chosen_variant": "small_add"},
            "decisions": {
                "arms": {
                    "A_co_located_homo": {"status": "restored", "degrade_notes": []},
                    "B_decoupled_homo": {"status": "restored", "degrade_notes": ["note-b"]},
                    "C_decoupled_hetero": {"status": "restored", "degrade_notes": []},
                }
            },
        }

    def test_plan_all_arms(self):
        plan = arm_plan_from_audit(self._audit())
        self.assertEqual(plan["variant"], "small_add")
        self.assertEqual(plan["a"]["max_staleness"], 0)
        self.assertEqual(plan["a"]["learner"]["ssh"], "stark@white")
        self.assertEqual(plan["a"]["learner"]["py"], "/py/white")
        self.assertEqual(plan["a"]["learner"]["model_dir"], "/models/qwen")
        self.assertEqual(plan["a"]["rollout"]["mode"], "co_located_serial")
        self.assertTrue(plan["a"]["rollout"]["shares_gpu_with_learner"])
        self.assertEqual(plan["b"]["max_staleness"], 2)
        self.assertEqual(plan["b"]["rollout"]["ssh"], "stark@laptop")
        self.assertEqual(plan["b"]["rollout"]["py"], "/py/laptop")
        self.assertEqual(plan["b"]["rollout"]["runtime"], "transformers")
        self.assertEqual(plan["b"]["degrade_notes"], ["note-b"])
        pool = plan["c"]["rollout_pool"]
        self.assertEqual(len(pool), 2)
        self.assertEqual(pool[0]["host"], "laptop")
        self.assertEqual(pool[1]["host"], "local-mac")
        self.assertEqual(pool[1]["backend"], "mps")
        self.assertEqual(pool[1]["runtime"], "mlx_lm")
        self.assertEqual(pool[1]["py"], "~/.venv-rl-mlx/bin/python")
        self.assertEqual(pool[1]["model_dir"], "/local/qwen")
        self.assertEqual(plan["c"]["max_staleness"], 2)

    def test_blocked_arm_raises(self):
        audit = self._audit()
        audit["decisions"]["arms"]["B_decoupled_homo"]["status"] = "blocked:no peft"
        with self.assertRaises(E6Error):
            arm_plan_from_audit(audit)

    def test_missing_required_host_raises(self):
        audit = self._audit()
        audit["hosts"] = [h for h in audit["hosts"] if h["name"] != "white"]
        with self.assertRaises(E6Error):
            arm_plan_from_audit(audit)

    def test_missing_variant_raises(self):
        audit = self._audit()
        audit["learnability"] = {}
        with self.assertRaises(E6Error):
            arm_plan_from_audit(audit)

    def test_pearl_fallback_when_mlx_not_ready(self):
        audit = self._audit()
        for h in audit["hosts"]:
            if h["name"] == "local-mac":
                h["mlx_rollout_ready"] = False
        plan = arm_plan_from_audit(audit)
        pool = plan["c"]["rollout_pool"]
        self.assertEqual([w["host"] for w in pool], ["laptop", "pearl"])
        self.assertEqual(pool[1]["backend"], "hip")
        self.assertEqual(pool[1]["runtime"], "transformers")
        self.assertEqual(pool[1]["ssh"], "stark@pearl")
        self.assertTrue(any("local-mac MPS blocked" in n for n in plan["c"]["degrade_notes"]))

    def test_no_hetero_worker_raises(self):
        audit = self._audit()
        audit["hosts"] = [h for h in audit["hosts"] if h["name"] not in ("local-mac", "pearl")]
        with self.assertRaises(E6Error):
            arm_plan_from_audit(audit)


if __name__ == "__main__":
    unittest.main()
