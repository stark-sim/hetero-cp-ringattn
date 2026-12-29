"""S15-5 tests: V2 replay attribution, V1 sweep grid, ablations, reporting."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from sim.joint import joint_engine, replay, reporting, scenarios, scheduler, sweep


def _l1_run(variant="forward", batch_count=1):
    sc = scenarios.scenario(reverse_arrivals=variant == "reverse",
                            batch_count=batch_count)
    run = joint_engine.run_joint(
        sc["tasks"], sc["pool"], policy=scheduler.L1_POLICY_NAME,
        model_key=sc["model_key"], ring=sc["ring"],
        device_indices=sc["device_indices"],
        lam=1.0, mu=0.5, max_group=3, starvation_cap_ms=60_000,
    )
    return sc, run


class ReplayRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc, cls.jrun = _l1_run()
        cls.tasks_by_id = {t["task_id"]: t for t in cls.sc["tasks"]}
        cls.rep = replay.replay_run(
            cls.jrun, tasks_by_id=cls.tasks_by_id, pool=cls.sc["pool"],
            model_key=cls.sc["model_key"], ring=cls.sc["ring"],
        )

    def test_schema_and_policy(self):
        self.assertEqual(self.rep["schema"], replay.REPLAY_SCHEMA_VERSION)
        self.assertEqual(self.rep["scope"], "simulation-run")
        self.assertEqual(self.rep["policy"], scheduler.L1_POLICY_NAME)

    def test_outcomes_match_exec_admitted_requests(self):
        expected = [
            r for r in self.jrun["requests"]
            if r["admitted_ms"] is not None and r["planned_mode"] in ("cp1", "ring")
        ]
        self.assertEqual(len(self.rep["outcomes"]), len(expected))
        for outcome in self.rep["outcomes"]:
            self.assertIn("realized", outcome)
            self.assertIn("admitted_ms", outcome["realized"])
            for term, value in outcome.get("mispredict", {}).items():
                self.assertIsInstance(value, float)
                self.assertIn(term, ("queue_ms", "finish_ms"))

    def test_attribution_shapes(self):
        feas = self.rep["attribution"]["feasibility"]
        for key in ("static_rejects", "static_rejects_with_cooperative_fit",
                    "reject_tasks", "deferred_admissions",
                    "predicted_feasible_realized_missing"):
            self.assertIn(key, feas)
        self.assertGreater(feas["deferred_admissions"], 0)
        cb = self.rep["attribution"]["cost_bias"]
        self.assertIn("by_source", cb)
        for terms in cb["by_source"].values():
            for stats in terms.values():
                for key in ("n", "mae_ms", "bias_ms"):
                    self.assertIn(key, stats)

    def test_digest_byte_stable(self):
        again = replay.replay_run(
            self.jrun, tasks_by_id=self.tasks_by_id, pool=self.sc["pool"],
            model_key=self.sc["model_key"], ring=self.sc["ring"],
        )
        self.assertEqual(replay.replay_digest(self.rep),
                         replay.replay_digest(again))


class SchedulingLossTests(unittest.TestCase):
    def test_loss_against_offline(self):
        sc, run = _l1_run(batch_count=0)
        tasks = sc["tasks"]
        service = scenarios.service_matrix(tasks, sc["pool"], sc["model_key"])
        loss = replay.scheduling_loss(
            {scheduler.L1_POLICY_NAME: run},
            [t["task_id"] for t in tasks],
            service,
            {t["task_id"]: int(t["arrival_ms"]) for t in tasks},
            max_tasks=len(tasks),
            max_devices=len(sc["device_indices"]),
        )
        self.assertEqual(loss["schema"], "hcp-scheduling-loss-v0")
        self.assertGreater(loss["offline_objective_ms"], 0)
        entry = loss["by_policy"][scheduler.L1_POLICY_NAME]
        self.assertIsNotNone(entry["makespan_ms"])
        self.assertAlmostEqual(entry["regret_vs_best_policy"], 0.0)
        # ring-executed plans may legitimately beat the standalone abstraction
        self.assertFalse(entry["offline_comparable"])
        self.assertIsNone(entry["loss_vs_offline"])


class ReplayE2Tests(unittest.TestCase):
    def _write_arm(self, root, arm, rows):
        d = os.path.join(root, "timing")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "%s.json" % arm), "w", encoding="utf-8") as fh:
            json.dump({"arms": {}, "requests": rows}, fh)

    def test_missing_raw_blocks_all_arms(self):
        with tempfile.TemporaryDirectory() as root:
            out = replay.replay_e2(root, raw_dir=".")
            self.assertEqual(set(out["arms"]), set(replay._E2_ARMS))
            for entry in out["arms"].values():
                self.assertEqual(entry["status"], "blocked")
                self.assertEqual(entry["reason"], "raw missing")

    def test_few_samples_blocked(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_arm(root, "cp1", [
                {"prompt_tokens": 512, "prefill_ms": 100.0, "decode_ms": 10.0,
                 "output_tokens": 2, "trace_request_id": "a"},
            ])
            out = replay.replay_e2(root, raw_dir=".")
            self.assertEqual(out["arms"]["cp1"]["status"], "blocked")
            self.assertIn("too few", out["arms"]["cp1"]["reason"])

    def test_replayed_arm_with_synthetic_rows(self):
        rows = [
            {"prompt_tokens": 100 * (i + 1), "prefill_ms": 20.0 + 5.0 * (i + 1),
             "decode_ms": 10.0, "output_tokens": 3,
             "trace_request_id": "r%d" % i, "queue_ms": 1.0,
             "client_perceived_ttft_ms": 30.0}
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as root:
            self._write_arm(root, "cp1", rows)
            out = replay.replay_e2(root, raw_dir=".", devices_by_arm={"cp1": "dev-x"})
            entry = out["arms"]["cp1"]
            self.assertEqual(entry["status"], "replayed")
            self.assertEqual(entry["device"], "dev-x")
            self.assertEqual(entry["n_samples"], 5)
            self.assertEqual(entry["cost_model_feasibility_replay"], "profile_pending")
            self.assertEqual(len(entry["requests"]), 5)
            held = [r for r in entry["requests"] if r["split"] == "validation"]
            self.assertEqual(len(held), 3)
            self.assertEqual(entry["n_validation"], 3)
            for r in entry["requests"]:
                self.assertAlmostEqual(
                    r["signed_err_ms"],
                    round(r["predicted_prefill_ms"] - r["measured_prefill_ms"], 3),
                )
            self.assertEqual(out["arms"]["ring"]["status"], "blocked")


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = sweep.sweep(
            variants=("forward",), batch_counts=(1,),
            policies_list=("fcfs-firstfit", "edd", scheduler.L1_POLICY_NAME),
        )

    def test_record_shape(self):
        self.assertEqual(self.rec["schema"], sweep.SWEEP_SCHEMA_VERSION)
        self.assertEqual(len(self.rec["cells"]), 1)
        cell = self.rec["cells"][0]
        self.assertEqual(cell["cell"], "forward/batch1")
        self.assertIsNone(cell["scheduling_loss"])  # 6 tasks > enumeration guard
        self.assertEqual(
            set(cell["by_policy"]),
            {"fcfs-firstfit", "edd", scheduler.L1_POLICY_NAME},
        )

    def test_gate_and_metrics(self):
        gate = self.rec["divergence_gate"]["forward/batch1"]
        self.assertEqual(gate["policies"], 3)
        self.assertGreaterEqual(gate["distinct_decision_sequences"], 2)
        self.assertTrue(gate["pass"])
        m = self.rec["cells"][0]["by_policy"][scheduler.L1_POLICY_NAME]
        for key in ("slo", "ttft_by_class", "wait_max_ms", "device_seconds",
                    "makespan_ms", "sum_finish_ms", "goodput_per_s", "fingerprint"):
            self.assertIn(key, m)
        self.assertIn("interactive", m["ttft_by_class"])
        self.assertGreater(m["device_seconds"], 0)

    def test_best_policy_is_a_policy(self):
        cell = self.rec["cells"][0]
        totals = {p: m["sum_finish_ms"] for p, m in cell["by_policy"].items()}
        self.assertEqual(cell["best_by_sum_finish"],
                         sorted(p for p in totals if totals[p] == min(totals.values())))
        self.assertGreater(len(cell["best_by_sum_finish"]), 1)


class AblationTests(unittest.TestCase):
    def test_reference_matches_main_and_strict_flips_only(self):
        grid = sweep.sweep(batch_counts=(1, 2))
        cells = {c["cell"]: c for c in grid["cells"]}
        for name, arms in sweep.ablations()["cells"].items():
            self.assertEqual(cells[name]["by_policy"]["l1-joint"], arms["l1-base"]["metrics"])
        for flip in grid["ranking_flips"]:
            a, b = flip["pair"]
            def diff(key):
                rows = cells[flip[key]]["by_policy"]
                return rows[a]["sum_finish_ms"] - rows[b]["sum_finish_ms"]
            self.assertLess(diff("from_cell") * diff("to_cell"), 0)

    def test_flexible_fixture_has_two_standalone_options(self):
        sc = scenarios.scenario("scn-flexible-02")
        matrix = scenarios.service_matrix(sc["tasks"], sc["pool"], sc["model_key"])
        self.assertEqual({d for d, value in matrix["B1"].items() if value}, {"node-a", "node-b"})

    def test_arms_and_effective_params(self):
        rec = sweep.ablations(variants=("reverse",), batch_count=1)
        self.assertEqual(rec["schema"], "hcp-joint-ablation-v0")
        arms = rec["cells"]["reverse/batch1"]
        self.assertEqual(set(arms), set(sweep.ABLATION_ARMS))
        self.assertEqual(arms["l1-no-risk"]["effective"]["mu"], 0.0)
        self.assertEqual(arms["l1-base"]["effective"]["mu"], 0.5)
        self.assertIsNone(arms["l1-no-starvation-cap"]["effective"]["starvation_cap_ms"])
        for entry in arms.values():
            self.assertIn("metrics", entry)
            self.assertIn("summary", entry["metrics"])


class ReportingTests(unittest.TestCase):
    def test_missing_raw_renders_skipped(self):
        md = reporting.render_summary(
            {key: None for key in reporting._RAW_FILES}, {"commit": "x"}
        )
        self.assertIn("(skipped: raw/joint_sweep_v1.json missing", md)
        self.assertIn("(skipped: raw/joint_ablation_v1.json missing)", md)
        self.assertIn("## 结论", md)
        self.assertNotIn("PASS", md)
        self.assertNotIn("5/0", md)

    def test_sweep_section_has_offline_caveat(self):
        sc, run = _l1_run(batch_count=0)
        loss = replay.scheduling_loss(
            {scheduler.L1_POLICY_NAME: run},
            [t["task_id"] for t in sc["tasks"]],
            scenarios.service_matrix(sc["tasks"], sc["pool"], sc["model_key"]),
            {t["task_id"]: int(t["arrival_ms"]) for t in sc["tasks"]},
            max_tasks=len(sc["tasks"]), max_devices=len(sc["device_indices"]),
        )
        rec = {
            "divergence_gate": {"forward/batch0": {
                "distinct_decision_sequences": 2, "policies": 1, "pass": True}},
            "cells": [{
                "cell": "forward/batch0",
                "best_by_sum_finish": [scheduler.L1_POLICY_NAME],
                "scheduling_loss": loss,
                "by_policy": {scheduler.L1_POLICY_NAME: {
                    "sum_finish_ms": 1.0,
                    "summary": {"ring_admitted": 5},
                }},
            }],
            "ranking_flips": [],
        }
        md = reporting.render_summary(
            {**{key: None for key in reporting._RAW_FILES}, "sweep": rec},
            {"commit": "x"},
        )
        self.assertIn("离线最优†", md)
        self.assertIn("单域独占", md)
        rows = [ln for ln in md.splitlines() if ln.startswith("| forward/batch0 | l1-joint ")]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].endswith("| 1 | 5 |"), rows[0])

    def test_write_summary_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            raw = os.path.join(root, reporting.REPORT_DIR_REL, "raw")
            os.makedirs(raw)
            paths = reporting.write_summary(root)
            for key in ("summary", "cmd"):
                self.assertTrue(os.path.exists(paths[key]))
            with open(paths["cmd"], encoding="utf-8") as fh:
                self.assertIn("joint-sweep", fh.read())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
