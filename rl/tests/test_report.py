"""Unit tests for E6 report generator (007, FR-704)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.cli import main as cli_main
from rl.events import make_event, write_events
from rl.report import (
    ARM_ORDER,
    ARM_RELS,
    AUDIT_REL,
    EVENT_RELS,
    REPORT_DIR_REL,
    RAW_DIR_REL,
    derive,
    load_raw,
    render_cmd,
    render_summary,
    sha256_file,
    write_report,
)

FIXED_AT = "2026-12-25T12:00:00Z"
FIXED_COMMIT = "abc1234deadbeef"

COMMON_HPARAMS = {
    "steps": 4,
    "prompts_per_step": 2,
    "group_size": 4,
    "samples_per_step": 8,
    "max_new_tokens": 8,
    "temperature": 0.8,
    "top_p": 0.95,
    "eval_every": 2,
}

AUDIT = {
    "schema": "rl-audit-v0",
    "captured_at": FIXED_AT,
    "repo_commit": FIXED_COMMIT[:7],
    "model": "Qwen2-0.5B",
    "model_1_5b": "not_available",
    "task": {
        "prompt_template": "Compute {a} + {b}. Reply with the integer only.",
        "variants": [
            {"name": "two_digit_add", "range": [10, 99]},
            {"name": "small_add", "range": [0, 20]},
            {"name": "single_digit_add", "range": [0, 9]},
        ],
        "parse_rule": "last_integer_in_completion",
        "reward_rule": "1.0 if last integer in completion == a + b else 0.0",
        "train_n": 64,
        "eval_n": 32,
        "seed": 7,
    },
    "hosts": [
        {
            "name": "white",
            "backend": "cuda",
            "kind": "remote",
            "host": "stark@white",
            "role": "learner+rollout (RTX 4090)",
            "status": "restored",
            "blocked_reason": "",
            "gpu": "NVIDIA GeForce RTX 4090, 24564 MiB",
            "models": {"Qwen2-0.5B": True, "Qwen2.5-1.5B-Instruct": False},
            "envs": [
                {
                    "exe": "/envs/comfy/bin/python",
                    "torch": "2.14.0+cu130",
                    "transformers": "5.16.1",
                    "peft": "0.20.0",
                    "cuda": True,
                    "mlx": None,
                    "mlx_lm": None,
                },
                {
                    "exe": "/envs/other/bin/python",
                    "torch": "ERR:ModuleNotFoundError",
                    "transformers": "ERR:ModuleNotFoundError",
                    "peft": "ERR:ModuleNotFoundError",
                    "cuda": False,
                    "mlx": None,
                    "mlx_lm": None,
                },
            ],
            "learner_env": "/envs/comfy/bin/python",
            "rollout_env": "/envs/comfy/bin/python",
            "learner_ready": True,
            "rollout_ready": True,
            "smoke": {"ok": True, "output": "3 + 5 = 8", "error": ""},
        },
        {
            "name": "local-mac",
            "backend": "mps",
            "kind": "local",
            "host": "local-mac",
            "role": "non-CUDA rollout (MPS/MLX)",
            "status": "restored",
            "blocked_reason": "",
            "gpu": "Apple Silicon (mlx/mps)",
            "models": {"Qwen2-0.5B": True, "Qwen2.5-1.5B-Instruct": False},
            "envs": [
                {
                    "exe": "/Users/x/.venv-rl-mlx/bin/python",
                    "torch": "ERR:ModuleNotFoundError",
                    "transformers": "5.27.1",
                    "peft": "",
                    "cuda": False,
                    "mlx": "ok",
                    "mlx_lm": "0.32.2",
                },
            ],
            "learner_env": "",
            "rollout_env": "/Users/x/.venv-rl-mlx/bin/python",
            "learner_ready": False,
            "rollout_ready": True,
            "smoke": {"ok": True, "output": "3 + 5 = 8", "error": ""},
            "mlx_smoke": {"ok": True, "output": "3 + 5 = 8", "error": ""},
        },
    ],
    "learnability": {
        "status": "measured",
        "host": "white",
        "device": "cuda",
        "eval_n": 32,
        "seed": 7,
        "max_new_tokens": 8,
        "parse_rule": "last_integer_in_completion",
        "elapsed_s": 4.54,
        "pass_rates": {"two_digit_add": 0.0, "small_add": 0.21875, "single_digit_add": 0.4375},
        "probe": {
            "schema": "rl-probe-v0",
            "model_dir": "/models/Qwen2-0.5B",
            "device": "cuda",
            "elapsed_s": 4.54,
            "variants": [
                {
                    "name": "two_digit_add",
                    "n": 32,
                    "n_correct": 0,
                    "pass_rate": 0.0,
                    "samples": [
                        {"prompt_id": "p000", "prompt": "Compute 87 + 53. Reply with the integer only.", "answer": 140, "completion": " 87 + 53 =", "parsed": 53, "correct": False},
                    ],
                },
                {
                    "name": "small_add",
                    "n": 32,
                    "n_correct": 7,
                    "pass_rate": 0.21875,
                    "samples": [
                        {"prompt_id": "p000", "prompt": "Compute 1 + 19. Reply with the integer only.", "answer": 20, "completion": " 1 + 19 =", "parsed": 19, "correct": False},
                        {"prompt_id": "p001", "prompt": "Compute 2 + 2. Reply with the integer only.", "answer": 4, "completion": " 2 + 2 = 4", "parsed": 4, "correct": True},
                    ],
                },
                {
                    "name": "single_digit_add",
                    "n": 32,
                    "n_correct": 14,
                    "pass_rate": 0.4375,
                    "samples": [],
                },
            ],
        },
        "chosen_variant": "small_add",
        "chosen_pass_rate": 0.21875,
        "signal": True,
        "reason": "first variant with 0 < pass_rate < 1",
    },
    "decisions": {
        "homogeneous_definition": "same backend family (CUDA)",
        "heterogeneous_definition": "cross backend family (CUDA + MPS/MLX or CUDA + HIP)",
        "arms": {
            "A_co_located_homo": {
                "status": "restored",
                "learner": {"host": "white", "backend": "cuda", "gpu": "RTX 4090"},
                "rollout": {
                    "host": "white",
                    "backend": "cuda",
                    "mode": "co_located_serial",
                    "shares_gpu_with_learner": True,
                },
                "max_staleness": 0,
                "degrade_notes": [],
            },
            "B_decoupled_homo": {
                "status": "restored",
                "learner": {"host": "white", "backend": "cuda", "gpu": "RTX 4090"},
                "rollout": {"host": "laptop", "backend": "cuda", "peft": False},
                "max_staleness": 2,
                "degrade_notes": ["laptop has no peft"],
            },
            "C_decoupled_hetero": {
                "status": "restored",
                "learner": {"host": "white", "backend": "cuda", "gpu": "RTX 4090"},
                "rollout_pool": [
                    {"host": "laptop", "backend": "cuda", "peft": False},
                    {"host": "local-mac", "backend": "mps", "runtime": "mlx_lm"},
                ],
                "max_staleness": 2,
                "degrade_notes": [],
                "note": "true backend-heterogeneous rollout pool",
            },
        },
    },
    "summary": {
        "hosts_total": 2,
        "hosts_restored": ["white", "local-mac"],
        "hosts_blocked": {},
        "restored_backends": ["cuda", "mps"],
        "learnability": {
            "status": "measured",
            "chosen_variant": "small_add",
            "chosen_pass_rate": 0.21875,
            "signal": True,
        },
        "arms": {
            "A_co_located_homo": "restored",
            "B_decoupled_homo": "restored",
            "C_decoupled_hetero": "restored",
        },
    },
}


def _meta(arm, arm_name, hparams, extra=None):
    meta = {
        "arm": arm,
        "arm_name": arm_name,
        "commit": FIXED_COMMIT,
        "model": "Qwen2-0.5B",
        "task_variant": "small_add",
        "lora": {
            "format": "rl-lora-v0",
            "r": 8,
            "alpha": 16,
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "lr": 0.0001,
        "seed": 7,
        "hparams": dict(COMMON_HPARAMS, **hparams),
        "learner": {"host": "white", "backend": "cuda"},
        "rollout_workers": [],
        "degrade_notes": [],
        "honesty_notes": [],
    }
    if extra:
        meta.update(extra)
    return meta


def _run_doc(arm, meta, *, window_ms, counts, finished, accepted, discarded, sps,
             busy_ms, utilization, hist, disc_hist, discarded_count, eval_list, curve):
    return {
        "schema": "rl-run-v0",
        "data_source": "measured:e6-rl",
        "arm": arm,
        "window_ms": window_ms,
        "counts": counts,
        "samples": {
            "finished": finished,
            "accepted": accepted,
            "discarded_stale": discarded,
            "samples_per_s": sps,
        },
        "learner": {
            "steps_completed": 4,
            "busy_ms": busy_ms,
            "utilization": utilization,
            "step_busy_ms": [10, 20, 30, 40],
        },
        "staleness": {
            "n_consumed": accepted,
            "max": max([int(k) for k in hist] or [0]),
            "mean": 0.0,
            "p50": 0,
            "p90": 0,
            "histogram": hist,
            "discarded_count": discarded_count,
            "discarded_lags": [],
            "discarded_histogram": disc_hist,
        },
        "reward": {"curve": curve, "eval": eval_list},
        "meta": meta,
    }


def _curve(vals, eval_steps):
    out = []
    for idx, val in enumerate(vals):
        step = idx + 1
        point = {"step": step, "train_reward_mean": val, "n_samples": 8, "busy_ms": 10 * step}
        if step in eval_steps:
            point["eval_reward"] = eval_steps[step]
        out.append(point)
    return out


ARM_DOCS = {
    "a": _run_doc(
        "a",
        _meta(
            "a",
            "A_co_located_homo",
            {"max_staleness": 0, "mode": "co_located_serial", "prompts_per_lease": 2},
            {"honesty_notes": ["serial replay"]},
        ),
        window_ms=1000,
        counts={"lease_grant": 1, "version_publish": 1},
        finished=8,
        accepted=8,
        discarded=0,
        sps=8.0,
        busy_ms=100,
        utilization=0.1,
        hist={"0": 8},
        disc_hist={},
        discarded_count=0,
        eval_list=[
            {"step": 2, "eval_reward": 0.25, "eval_ms": 100},
            {"step": 4, "eval_reward": 0.5, "eval_ms": 100},
        ],
        curve=_curve([0.1, 0.2, 0.3, 0.4], {2: 0.25, 4: 0.5}),
    ),
    "b": _run_doc(
        "b",
        _meta(
            "b",
            "B_decoupled_homo",
            {"max_staleness": 2, "prompts_per_lease": 2, "rollout_lanes": 1},
            {
                "degrade_notes": ["laptop has no peft"],
                "honesty_notes": ["b-note"],
                "remote_calls": {
                    "n_rollout_calls": 4,
                    "n_learner_calls": 4,
                    "rollout_by_worker": {
                        "rollout-laptop": {
                            "calls": 4,
                            "samples": 8,
                            "backend": "cuda",
                            "runtime": "transformers",
                            "elapsed_ms_mean": 100.5,
                        }
                    },
                    "learner_train_ms_mean": 50.0,
                    "learner_elapsed_ms_mean": 400.0,
                },
            },
        ),
        window_ms=4000,
        counts={"lease_grant": 4, "rollout_start": 8, "sample_discard_stale": 0, "version_publish": 4},
        finished=8,
        accepted=8,
        discarded=0,
        sps=0.5,
        busy_ms=1600,
        utilization=0.4,
        hist={"0": 6, "1": 2},
        disc_hist={},
        discarded_count=0,
        eval_list=[
            {"step": 2, "eval_reward": 0.25, "eval_ms": 120, "eval_passed": 4, "eval_n": 16},
            {"step": 4, "eval_reward": 0.75, "eval_ms": 120, "eval_passed": 12, "eval_n": 16},
        ],
        curve=_curve([0.2, 0.25, 0.35, 0.45], {2: 0.25, 4: 0.75}),
    ),
    "c": _run_doc(
        "c",
        _meta(
            "c",
            "C_decoupled_hetero",
            {
                "max_staleness": 2,
                "prompts_per_lease": 2,
                "rollout_lanes": 2,
                "backlog_limit_samples": 16,
            },
            {
                "honesty_notes": ["bp", "dynamic pull"],
                "short_steps": [{"step": 4, "n_samples": 2}],
                "remote_calls": {
                    "n_rollout_calls": 4,
                    "n_learner_calls": 4,
                    "rollout_by_worker": {
                        "rollout-mac-mlx": {
                            "calls": 3,
                            "samples": 6,
                            "backend": "mps",
                            "runtime": "mlx_lm",
                            "elapsed_ms_mean": 80.0,
                        },
                        "rollout-laptop": {
                            "calls": 1,
                            "samples": 2,
                            "backend": "cuda",
                            "runtime": "transformers",
                            "elapsed_ms_mean": 90.0,
                        },
                    },
                    "learner_train_ms_mean": 50.0,
                    "learner_elapsed_ms_mean": 300.0,
                },
            },
        ),
        window_ms=2000,
        counts={"lease_grant": 4, "rollout_start": 8, "sample_discard_stale": 2, "version_publish": 4},
        finished=8,
        accepted=6,
        discarded=2,
        sps=2.0,
        busy_ms=800,
        utilization=0.8,
        hist={"0": 2, "1": 2, "2": 2},
        disc_hist={"3": 2},
        discarded_count=2,
        eval_list=[
            {"step": 2, "eval_reward": 0.25, "eval_ms": 130, "eval_passed": 4, "eval_n": 16},
            {"step": 4, "eval_reward": 0.75, "eval_ms": 130, "eval_passed": 12, "eval_n": 16},
        ],
        curve=_curve([0.15, 0.2, 0.25, 0.5], {2: 0.25, 4: 0.75}),
    ),
}


def _arm_events():
    return [
        make_event(
            "lease_grant",
            0,
            0,
            lease_id="lease-0001",
            worker_id="white-a",
            version=0,
            prompt_ids=["p000", "p001"],
            ttl_ms=60000,
        ),
        make_event(
            "version_publish",
            1,
            10,
            version=1,
            parent_version=0,
            adapter_sha256="sha-v1",
            train_steps=1,
        ),
    ]


def _write_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def _write_fixture_repo(root, arms=("a", "b", "c"), audit=True, events_for=("a",)):
    raw_dir = os.path.join(root, RAW_DIR_REL)
    os.makedirs(raw_dir, exist_ok=True)
    if audit:
        _write_json(os.path.join(root, AUDIT_REL), AUDIT)
    for arm in arms:
        _write_json(os.path.join(root, ARM_RELS[arm]), ARM_DOCS[arm])
    for arm in events_for:
        if arm in arms:
            write_events(os.path.join(root, EVENT_RELS[arm]), _arm_events())


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _TmpDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rl-report-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class TestLoadRaw(_TmpDirCase):
    def test_empty_root_all_missing(self):
        raw = load_raw(self.tmp)
        self.assertFalse(raw["present"]["audit"])
        for arm in ARM_ORDER:
            self.assertFalse(raw["present"][arm])
            self.assertFalse(raw["events"][arm]["present"])
            self.assertIsNone(raw["events"][arm]["sha256"])
            self.assertEqual(raw["events"][arm]["lines"], 0)
        self.assertIsNone(raw["audit"])
        self.assertEqual(raw["arms"], {})

    def test_fixture_loaded_with_sha_and_lines(self):
        _write_fixture_repo(self.tmp)
        raw = load_raw(self.tmp)
        self.assertTrue(raw["present"]["audit"])
        self.assertEqual(raw["audit"]["schema"], "rl-audit-v0")
        for arm in ARM_ORDER:
            self.assertTrue(raw["present"][arm])
            arm_path = os.path.join(self.tmp, ARM_RELS[arm])
            self.assertEqual(raw["sha256"][arm], _file_sha(arm_path))
            self.assertEqual(raw["sha256"][arm], sha256_file(arm_path))
        ev = raw["events"]["a"]
        self.assertTrue(ev["present"])
        self.assertEqual(ev["lines"], 2)
        self.assertEqual(ev["sha256"], _file_sha(os.path.join(self.tmp, EVENT_RELS["a"])))
        self.assertFalse(raw["events"]["b"]["present"])

    def test_bad_json_treated_as_missing(self):
        raw_dir = os.path.join(self.tmp, RAW_DIR_REL)
        os.makedirs(raw_dir, exist_ok=True)
        for rel in (AUDIT_REL, ARM_RELS["a"], ARM_RELS["b"], ARM_RELS["c"]):
            with open(os.path.join(self.tmp, rel), "w", encoding="utf-8") as fh:
                fh.write("{not json")
        raw = load_raw(self.tmp)
        self.assertFalse(raw["present"]["audit"])
        for arm in ARM_ORDER:
            self.assertFalse(raw["present"][arm])


class TestDerive(_TmpDirCase):
    def setUp(self):
        super().setUp()
        _write_fixture_repo(self.tmp)
        self.raw = load_raw(self.tmp)
        self.derived = derive(self.raw)

    def test_arm_metrics(self):
        arms = self.derived["arms"]
        self.assertEqual(arms["a"]["samples_per_s"], 8.0)
        self.assertEqual(arms["a"]["mean_step_busy_ms"], 25.0)
        self.assertEqual(arms["a"]["staleness_max"], 0)
        self.assertEqual(arms["b"]["staleness_max"], 1)
        self.assertEqual(arms["b"]["discarded_count"], 0)
        self.assertEqual(arms["c"]["discarded_count"], 2)
        self.assertEqual(arms["c"]["discarded_histogram"], {"3": 2})
        self.assertEqual(arms["c"]["short_steps"], [{"step": 4, "n_samples": 2}])
        self.assertEqual(arms["c"]["backlog_limit_samples"], 16)
        self.assertIsNone(arms["b"]["backlog_limit_samples"])
        self.assertIsNone(arms["a"]["backlog_limit_samples"])
        self.assertEqual(arms["a"]["eval_initial"], 0.25)
        self.assertEqual(arms["a"]["eval_final"], 0.5)
        self.assertEqual(arms["a"]["eval_delta"], 0.25)
        self.assertEqual(arms["b"]["eval_delta"], 0.5)
        self.assertEqual(arms["c"]["eval_delta"], 0.5)
        self.assertEqual(arms["a"]["eval_initial_step"], 2)
        self.assertEqual(arms["a"]["eval_final_step"], 4)
        self.assertEqual(arms["a"]["train_first"], 0.1)
        self.assertEqual(arms["a"]["train_last"], 0.4)
        self.assertEqual(arms["c"]["train_last"], 0.5)

    def test_obs_ratios_ranks_and_equality(self):
        obs = self.derived["obs"]
        self.assertEqual(obs["sps_rank"], ["a", "c", "b"])
        self.assertEqual(obs["util_rank"], ["c", "b", "a"])
        self.assertEqual(obs["sps_ratio_a_over_b"], 16.0)
        self.assertEqual(obs["sps_ratio_a_over_c"], 4.0)
        self.assertEqual(obs["sps_ratio_b_over_c"], 0.25)
        self.assertEqual(obs["sps_ratio_c_over_b"], 4.0)
        self.assertTrue(obs["eval_initial_all_equal"])
        self.assertFalse(obs["eval_final_all_equal"])
        self.assertTrue(obs["accepted_consistent_all"])
        self.assertEqual(obs["hist_lags"], [0, 1, 2])

    def test_events_consistency(self):
        arms = self.derived["arms"]
        self.assertTrue(arms["a"]["events_consistent"])
        self.assertEqual(arms["a"]["events_n"], 2)
        self.assertIsNone(arms["b"]["events_consistent"])
        self.assertTrue(self.derived["obs"]["events_consistent_all"])
        broken = copy.deepcopy(self.raw)
        broken["arms"]["a"]["counts"]["version_publish"] = 99
        d2 = derive(broken)
        self.assertFalse(d2["arms"]["a"]["events_consistent"])
        self.assertFalse(d2["obs"]["events_consistent_all"])

    def test_accepted_mismatch_detected(self):
        broken = copy.deepcopy(self.raw)
        broken["arms"]["c"]["samples"]["accepted"] = 7
        d2 = derive(broken)
        self.assertFalse(d2["arms"]["c"]["accepted_consistent"])
        self.assertFalse(d2["obs"]["accepted_consistent_all"])

    def test_missing_arm_gives_none(self):
        tmp2 = tempfile.mkdtemp(prefix="rl-report-partial-")
        self.addCleanup(shutil.rmtree, tmp2, ignore_errors=True)
        _write_fixture_repo(tmp2, arms=("a", "b"), events_for=("a",))
        raw2 = load_raw(tmp2)
        d2 = derive(raw2)
        self.assertIsNone(d2["arms"]["c"])
        self.assertIsNone(d2["obs"]["eval_final_all_equal"])
        self.assertIsNone(d2["obs"]["eval_initial_all_equal"])
        self.assertIsNone(d2["obs"]["sps_ratio_a_over_c"])
        self.assertEqual(d2["obs"]["sps_rank"], ["a", "b"])


class TestRenderSummary(_TmpDirCase):
    def setUp(self):
        super().setUp()
        _write_fixture_repo(self.tmp)
        self.raw = load_raw(self.tmp)
        self.derived = derive(self.raw)
        self.text = render_summary(
            self.tmp,
            raw=self.raw,
            derived=self.derived,
            generated_at=FIXED_AT,
            commit=FIXED_COMMIT,
        )

    def test_six_sections_in_order(self):
        headings = [
            "## 1. 环境与后端审计",
            "## 2. 调度原语与版本/租约/staleness 机制",
            "## 3. 三组对照表",
            "## 4. reward–steps 曲线",
            "## 5. 诚实边界",
            "## 6. 复现命令",
        ]
        positions = []
        for heading in headings:
            idx = self.text.find(heading)
            self.assertGreaterEqual(idx, 0, "missing heading: %s" % heading)
            positions.append(idx)
        self.assertEqual(positions, sorted(positions))

    def test_header_and_relative_paths(self):
        self.assertIn("data_source=measured:e6-rl", self.text)
        self.assertIn(FIXED_AT, self.text)
        self.assertIn("`%s`" % FIXED_COMMIT, self.text)
        self.assertIn("`raw/rl_backend_audit.json`", self.text)
        self.assertIn("`raw/rl_e6_a.json`", self.text)
        self.assertIn("`raw/rl_a_events.jsonl`（FR-703 臂 A 事件流，2 行", self.text)

    def test_audit_section_values(self):
        self.assertIn("chosen_variant=small_add", self.text)
        self.assertIn("chosen_pass_rate=0.21875", self.text)
        self.assertIn("| small_add | [0, 20] | 32 | 7 | 0.21875 | yes |", self.text)
        self.assertIn("Compute 1 + 19. Reply with the integer only.", self.text)
        self.assertIn("2.14.0+cu130", self.text)
        self.assertIn("0.32.2", self.text)
        self.assertIn("1.5B-Instruct=no", self.text)
        self.assertIn("pool: laptop/cuda (peft=false) + local-mac/mps (mlx_lm)", self.text)
        self.assertIn("mlx_smoke=ok", self.text)
        self.assertIn("laptop has no peft", self.text)

    def test_event_counts_and_timeline(self):
        self.assertIn("| lease_grant | 1 | 4 | 4 | 9 |", self.text)
        self.assertIn("| **events 行数（jsonl）** | 2 | skipped | skipped | 2 |", self.text)
        self.assertIn("| C | 2000 | 4 | 4 | 25 | 4 | 8 | 2 |", self.text)
        self.assertIn("C=16（= 2 × samples_per_step）", self.text)
        self.assertIn("C: step 4 n_samples 2", self.text)
        self.assertIn("C lag 3 × 2", self.text)
        self.assertIn("全部一致", self.text)

    def test_comparison_and_observations(self):
        self.assertIn("| A | A_co_located_homo | 0 | 1000 | 8 | 8 | 0 | 8 | 100 | 0.1 |", self.text)
        self.assertIn("| C | C_decoupled_hetero | 2 | 2000 | 8 | 6 | 2 | 2 | 800 | 0.8 |", self.text)
        self.assertIn("| lag | A | B | C |", self.text)
        self.assertIn("| 2 | 0 | 0 | 2 |", self.text)
        self.assertNotIn("| 3 | 0 | 0 | 0 |", self.text)
        self.assertIn("samples_per_s 排序：A 8, C 2, B 0.5", self.text)
        self.assertIn("a/b=16", self.text)
        self.assertIn("learner 利用率排序：C 0.8, B 0.4, A 0.1", self.text)
        self.assertIn("final 全等=false", self.text)
        self.assertIn("initial 全等=true", self.text)
        self.assertIn("C accepted 6 + discarded 2 == finished 8（成立）", self.text)
        self.assertIn("A 一致（2 条事件）", self.text)
        self.assertIn("B events 未核对", self.text)

    def test_reward_section(self):
        self.assertIn("| 2 | 0.25 | 0.25 (4/16) | 0.25 (4/16) |", self.text)
        self.assertIn("| 4 | 0.5 | 0.75 (12/16) | 0.75 (12/16) |", self.text)
        self.assertIn("A：initial=0.25（step 2）→ final=0.5（step 4），Δ +0.25", self.text)
        self.assertIn("B：initial=0.25（step 2）→ final=0.75（step 4），Δ +0.5", self.text)
        self.assertIn("| 1 | 0.1 | - | 0.2 | - | 0.15 | - |", self.text)
        self.assertIn("train mean（first→last）：A 0.1→0.4；B 0.2→0.45；C 0.15→0.5", self.text)

    def test_honesty_section(self):
        self.assertIn("- 不宣称 RL 算法创新", self.text)
        self.assertIn("n=1 无重复", self.text)
        self.assertIn("Arm C 丢弃归因", self.text)
        self.assertIn("占 finished 的 25.00%", self.text)
        self.assertIn("Arm C 过程记录", self.text)
        self.assertIn("backlog_limit_samples=16", self.text)
        self.assertIn("Arm B 为单 rollout lane", self.text)
        self.assertIn("- arm A honesty_notes：serial replay", self.text)
        self.assertIn("- arm C honesty_notes：bp", self.text)
        self.assertIn("- arm C honesty_notes：dynamic pull", self.text)
        self.assertIn("- arm B degrade_notes（1）：laptop has no peft", self.text)

    def test_repro_commands(self):
        self.assertIn("SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze bash scripts/run_e6_rl_scheduling.sh", self.text)
        self.assertIn("PHASE=e6 bash scripts/run_e6_rl_scheduling.sh", self.text)
        self.assertIn("cd %s" % os.path.abspath(self.tmp), self.text)

    def test_deterministic(self):
        again = render_summary(
            self.tmp,
            raw=self.raw,
            derived=self.derived,
            generated_at=FIXED_AT,
            commit=FIXED_COMMIT,
        )
        self.assertEqual(self.text, again)
        self.assertTrue(self.text.endswith("\n"))

    def test_missing_raw_renders_skipped(self):
        empty = tempfile.mkdtemp(prefix="rl-report-empty-")
        self.addCleanup(shutil.rmtree, empty, ignore_errors=True)
        text = render_summary(empty, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertIn("skipped：未找到 raw `%s`" % AUDIT_REL, text)
        self.assertIn("skipped：未找到任何 arm raw", text)
        for heading in ("## 1. 环境与后端审计", "## 2. 调度原语", "## 5. 诚实边界", "## 6. 复现命令"):
            self.assertIn(heading, text)
        self.assertIn("**缺失**", text)

    def test_partial_raw_only_audit(self):
        tmp2 = tempfile.mkdtemp(prefix="rl-report-auditonly-")
        self.addCleanup(shutil.rmtree, tmp2, ignore_errors=True)
        _write_fixture_repo(tmp2, arms=(), audit=True, events_for=())
        text = render_summary(tmp2, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertIn("chosen_variant=small_add", text)
        self.assertIn("skipped：未找到任何 arm raw", text)
        self.assertIn("arm a: skipped", render_cmd(tmp2, generated_at=FIXED_AT, commit=FIXED_COMMIT))

    def test_partial_arm_missing_c_column_skipped(self):
        tmp2 = tempfile.mkdtemp(prefix="rl-report-noc-")
        self.addCleanup(shutil.rmtree, tmp2, ignore_errors=True)
        _write_fixture_repo(tmp2, arms=("a", "b"), events_for=("a",))
        text = render_summary(tmp2, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertIn("| C | skipped | skipped | skipped |", text)
        self.assertIn("缺臂列写 skipped", text)
        self.assertIn("arm c: skipped", render_cmd(tmp2, generated_at=FIXED_AT, commit=FIXED_COMMIT))


class TestRenderCmd(_TmpDirCase):
    def test_full_fixture(self):
        _write_fixture_repo(self.tmp)
        raw = load_raw(self.tmp)
        text = render_cmd(self.tmp, raw=raw, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertIn("# 007 rl-scheduling / S7-4", text)
        self.assertIn("# 运行时间: %s" % FIXED_AT, text)
        self.assertIn(FIXED_COMMIT, text)
        self.assertIn(
            "#   audit: schema=rl-audit-v0 hosts=2 restored=2 blocked=0 variant=small_add pass_rate=0.21875 signal=true",
            text,
        )
        self.assertIn(
            "#   arm a: window_ms=1000 steps=4 accepted=8 discarded=0 staleness max=0 mean=0 samples_per_s=8 util=0.1 eval 0.25->0.5",
            text,
        )
        self.assertIn(
            "#   arm b: window_ms=4000 steps=4 accepted=8 discarded=0 staleness max=1 mean=0 samples_per_s=0.5 util=0.4 eval 0.25->0.75",
            text,
        )
        self.assertIn(
            "#   arm c: window_ms=2000 steps=4 accepted=6 discarded=2 staleness max=2 mean=0 samples_per_s=2 util=0.8 eval 0.25->0.75",
            text,
        )
        self.assertIn("SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze bash scripts/run_e6_rl_scheduling.sh", text)
        self.assertTrue(text.endswith("\n"))

    def test_empty_root(self):
        text = render_cmd(self.tmp, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertIn("#   audit: skipped（raw/rl_backend_audit.json 未找到）", text)
        for arm in ARM_ORDER:
            self.assertIn("#   arm %s: skipped（raw/rl_e6_%s.json 未找到）" % (arm, arm), text)


class TestWriteReport(_TmpDirCase):
    def test_write_explicit_out_dir(self):
        _write_fixture_repo(self.tmp)
        out_dir = os.path.join(self.tmp, "out")
        raw = load_raw(self.tmp)
        derived = derive(raw)
        res = write_report(
            self.tmp,
            out_dir=out_dir,
            raw=raw,
            derived=derived,
            generated_at=FIXED_AT,
            commit=FIXED_COMMIT,
        )
        self.assertEqual(res["summary"], os.path.join(out_dir, "summary.md"))
        self.assertEqual(res["cmd"], os.path.join(out_dir, "cmd.txt"))
        with open(res["summary"], "r", encoding="utf-8") as fh:
            summary_text = fh.read()
        self.assertEqual(
            summary_text,
            render_summary(self.tmp, raw=raw, derived=derived, generated_at=FIXED_AT, commit=FIXED_COMMIT),
        )
        with open(res["cmd"], "r", encoding="utf-8") as fh:
            self.assertTrue(fh.read().startswith("# 007 rl-scheduling"))
        self.assertTrue(res["present"]["audit"])
        self.assertTrue(res["present"]["a"])
        self.assertEqual(res["sha256"]["a"], _file_sha(os.path.join(self.tmp, ARM_RELS["a"])))
        self.assertTrue(summary_text.endswith("\n"))
        self.assertFalse(summary_text.endswith("\n\n"))

    def test_write_default_report_dir(self):
        _write_fixture_repo(self.tmp)
        res = write_report(self.tmp, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        expected_dir = os.path.join(os.path.abspath(self.tmp), REPORT_DIR_REL)
        self.assertEqual(res["summary"], os.path.join(expected_dir, "summary.md"))
        self.assertTrue(os.path.isfile(res["cmd"]))

    def test_write_empty_root_still_writes(self):
        out_dir = os.path.join(self.tmp, "out")
        res = write_report(self.tmp, out_dir=out_dir, generated_at=FIXED_AT, commit=FIXED_COMMIT)
        self.assertFalse(res["present"]["audit"])
        self.assertTrue(os.path.isfile(res["summary"]))
        with open(res["summary"], "r", encoding="utf-8") as fh:
            self.assertIn("skipped：未找到 raw", fh.read())


class TestCliReport(_TmpDirCase):
    def test_cli_report_full(self):
        _write_fixture_repo(self.tmp)
        out_dir = os.path.join(self.tmp, "out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["report", "--repo-root", self.tmp, "--out-dir", out_dir])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("report: audit=yes arma=yes armb=yes armc=yes", out)
        self.assertIn("wrote %s" % os.path.join(out_dir, "summary.md"), out)
        self.assertIn("wrote %s" % os.path.join(out_dir, "cmd.txt"), out)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "summary.md")))

    def test_cli_report_empty_root(self):
        out_dir = os.path.join(self.tmp, "out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["report", "--repo-root", self.tmp, "--out-dir", out_dir])
        self.assertEqual(rc, 0)
        self.assertIn("report: audit=skipped arma=skipped armb=skipped armc=skipped", buf.getvalue())

    def test_cli_no_subcommand_still_2(self):
        rc = cli_main([])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
