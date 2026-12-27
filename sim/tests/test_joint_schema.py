"""Unit tests for sim.joint.schema (FR-1501, S15-1)."""

from __future__ import annotations

import unittest

from sim.joint import (
    DECISION_SCHEMA_VERSION,
    PLAN_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION,
)
from sim.joint.schema import (
    JointSchemaError,
    canonical_json,
    make_decision_entry,
    make_decision_outcome,
    make_inference_task,
    make_plan_candidate,
    make_rl_stage_task,
    validate_decision_entry,
    validate_plan_candidate,
    validate_task,
)


def _predicted(**overrides):
    base = {"queue_ms": 100, "comm_ms": 0, "finish_ms": 5000, "mem_peak_mib": 1024.0}
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not None}


class TaskSchemaTests(unittest.TestCase):
    def test_inference_roundtrip(self):
        task = make_inference_task(
            "t1", 10, "qwen2-0.5b", 4096, 128, slo_ttft_ms=2000, load_class="batch"
        )
        self.assertEqual(task["schema"], TASK_SCHEMA_VERSION)
        self.assertEqual(task["kind"], "inference")
        self.assertIsNone(task["slo_tpot_ms"])
        self.assertEqual(len(task["allowed_actions"]), 6)
        self.assertIs(validate_task(task), task)

    def test_inference_rejects_bad_values(self):
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", -1, "m", 10, 1)
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", 0, "m", 0, 1)
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", 0, "", 10, 1)
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", True, "m", 10, 1)
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", 0, "m", 10, 1, load_class="greedy")
        with self.assertRaises(JointSchemaError):
            make_inference_task("t1", 0, "m", 10, 1, allowed_actions=["standalone", "teleport"])

    def test_missing_field_fail_closed(self):
        task = make_inference_task("t1", 0, "m", 10, 1)
        del task["prompt_tokens"]
        with self.assertRaises(JointSchemaError):
            validate_task(task)

    def test_unknown_field_fail_closed(self):
        task = make_inference_task("t1", 0, "m", 10, 1)
        task["priority"] = 3
        with self.assertRaises(JointSchemaError):
            validate_task(task)

    def test_rl_stage_roundtrip(self):
        task = make_rl_stage_task(
            "r1", "rollout", arrival_ms=5, depends_on=["g1"], policy_version=3,
            max_staleness=2, samples=64, prompt_tokens=512, max_output_tokens=256,
            deadline_ms=60000, allowed_actions=["standalone", "stage_split"],
        )
        self.assertEqual(task["kind"], "rl_stage")
        self.assertEqual(task["depends_on"], ["g1"])
        self.assertIs(validate_task(task), task)

    def test_rl_stage_rejects_bad_values(self):
        with self.assertRaises(JointSchemaError):
            make_rl_stage_task("r1", "pretrain")
        with self.assertRaises(JointSchemaError):
            make_rl_stage_task("r1", "rollout", depends_on=["r1"])
        with self.assertRaises(JointSchemaError):
            make_rl_stage_task("r1", "rollout", samples=-1)
        with self.assertRaises(JointSchemaError):
            make_rl_stage_task("r1", "rollout", policy_version=False)


class PlanCandidateTests(unittest.TestCase):
    def test_standalone_ok(self):
        cand = make_plan_candidate(
            "c1", "t1", "standalone", devices=["white"], predicted=_predicted(),
            params_source={"finish_ms": "calibrated", "comm_ms": "measured"},
        )
        self.assertEqual(cand["schema"], PLAN_SCHEMA_VERSION)
        self.assertEqual(cand["devices"], ["white"])
        self.assertNotIn("chunks", cand)

    def test_standalone_device_cardinality(self):
        with self.assertRaises(JointSchemaError):
            make_plan_candidate("c1", "t1", "standalone", devices=[], predicted=_predicted())
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c1", "t1", "standalone", devices=["a", "b"], predicted=_predicted()
            )

    def test_intra_task_chunks(self):
        cand = make_plan_candidate(
            "c2", "t1", "intra_task", devices=["white", "pearl"],
            chunks=[30000, 10000], predicted=_predicted(comm_ms=800.0),
        )
        self.assertEqual(cand["chunks"], [30000, 10000])
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c3", "t1", "intra_task", devices=["white", "pearl"],
                chunks=[100], predicted=_predicted(),
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c3", "t1", "intra_task", devices=["white"],
                chunks=[100], predicted=_predicted(),
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c4", "t1", "standalone", devices=["white"],
                chunks=[100], predicted=_predicted(),
            )

    def test_stage_split_placements(self):
        cand = make_plan_candidate(
            "c5", "r1", "stage_split", devices=["white", "mac"],
            placements={"rollout": "white", "update": "mac"},
            predicted=_predicted(),
        )
        self.assertEqual(cand["placements"]["update"], "mac")
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c6", "r1", "stage_split", devices=["white"],
                predicted=_predicted(),
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c7", "r1", "stage_split", devices=["white"],
                placements={"pretrain": "white"}, predicted=_predicted(),
            )

    def test_defer_and_reject(self):
        defer = make_plan_candidate("c8", "t1", "defer", ready_ms=1200)
        self.assertEqual(defer["ready_ms"], 1200)
        with self.assertRaises(JointSchemaError):
            make_plan_candidate("c9", "t1", "defer", devices=["white"], ready_ms=1)
        with self.assertRaises(JointSchemaError):
            make_plan_candidate("c10", "t1", "defer")
        reject = make_plan_candidate("c11", "t1", "reject", reject_reason="capacity_exceeded")
        self.assertEqual(reject["reject_reason"], "capacity_exceeded")
        with self.assertRaises(JointSchemaError):
            make_plan_candidate("c12", "t1", "reject")
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c13", "t1", "reject", predicted=_predicted(), reject_reason="x"
            )

    def test_feasibility_and_predicted(self):
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c15", "t1", "standalone", devices=["w"], predicted=_predicted(),
                feasible=False,
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c16", "t1", "standalone", devices=["w"], predicted=_predicted(),
                feasible="yes",
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c17", "t1", "standalone", devices=["w"],
                predicted=_predicted(finish_ms=50, queue_ms=100),
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c18", "t1", "standalone", devices=["w"],
                predicted=_predicted(bogus_ms=1),
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c19", "t1", "standalone", devices=["w"],
                predicted=_predicted(comm_ms=-2),
            )

    def test_params_source_tags(self):
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c20", "t1", "standalone", devices=["w"], predicted=_predicted(),
                params_source={"finish_ms": "guessed"},
            )
        with self.assertRaises(JointSchemaError):
            make_plan_candidate(
                "c21", "t1", "standalone", devices=["w"], predicted=_predicted(),
                params_source={"finish_ms": True},
            )

    def test_validate_rejects_bad_schema(self):
        cand = make_plan_candidate("c1", "t1", "standalone", devices=["w"], predicted=_predicted())
        bad = dict(cand, schema="hcp-plan-candidate-v9")
        with self.assertRaises(JointSchemaError):
            validate_plan_candidate(bad)


class DecisionLogTests(unittest.TestCase):
    def _candidates(self):
        return [
            make_plan_candidate("c-a", "t1", "standalone", devices=["white"], predicted=_predicted()),
            make_plan_candidate("c-b", "t1", "intra_task", devices=["white", "pearl"],
                                chunks=[20000, 5000], predicted=_predicted(comm_ms=900.0)),
            make_plan_candidate("c-c", "t1", "standalone", devices=["mac"],
                                predicted=_predicted(), feasible=False,
                                reject_reason="kv_budget_exceeded"),
        ]

    def test_selection_among_candidates(self):
        entry = make_decision_entry(
            "d1", 1000, "arrival", 7, self._candidates(), selected_candidate_id="c-b",
            reason_codes=["min_predicted_finish"],
        )
        self.assertEqual(entry["schema"], DECISION_SCHEMA_VERSION)
        self.assertIs(validate_decision_entry(entry), entry)

    def test_selection_must_be_feasible_and_present(self):
        cands = self._candidates()
        with self.assertRaises(JointSchemaError):
            make_decision_entry("d2", 0, "arrival", 1, cands, selected_candidate_id="c-c")
        with self.assertRaises(JointSchemaError):
            make_decision_entry("d3", 0, "arrival", 1, cands, selected_candidate_id="nope")
        with self.assertRaises(JointSchemaError):
            make_decision_entry("d4", 0, "arrival", 1, cands)

    def test_idle_selection_needs_reason(self):
        entry = make_decision_entry(
            "d5", 0, "periodic", 3, self._candidates(), selected_candidate_id=None,
            reason_codes=["idle"],
        )
        self.assertNotIn("selected_candidate_id", entry)
        with self.assertRaises(JointSchemaError):
            make_decision_entry("d6", 0, "periodic", 3, self._candidates())

    def test_duplicate_ids_and_mixed_tasks(self):
        cands = self._candidates()
        with self.assertRaises(JointSchemaError):
            dup = [cands[0], dict(cands[1], candidate_id="c-a")]
            make_decision_entry("d7", 0, "arrival", 1, dup, selected_candidate_id="c-a")
        with self.assertRaises(JointSchemaError):
            other = make_plan_candidate("c-z", "t2", "standalone", devices=["mac"],
                                        predicted=_predicted())
            make_decision_entry("d8", 0, "arrival", 1, [cands[0], other],
                                selected_candidate_id="c-a")

    def test_unknown_trigger(self):
        with self.assertRaises(JointSchemaError):
            make_decision_entry("d9", 0, "vibes", 1, self._candidates(),
                                selected_candidate_id="c-a")


class OutcomeTests(unittest.TestCase):
    def test_realized_and_mispredict(self):
        out = make_decision_outcome(
            "d1", "t1",
            {"admitted_ms": 120, "finish_ms": 5200, "comm_ms": 880, "mem_peak_mib": 999.0,
             "outcome": "finished"},
            {"finish_ms": 200, "comm_ms": -20},
        )
        self.assertEqual(sorted(out["realized"])[0], "admitted_ms")
        self.assertEqual(out["mispredict"]["comm_ms"], -20)

    def test_realized_validation(self):
        with self.assertRaises(JointSchemaError):
            make_decision_outcome("d1", "t1", {})
        with self.assertRaises(JointSchemaError):
            make_decision_outcome("d1", "t1", {"admitted_ms": -5})
        with self.assertRaises(JointSchemaError):
            make_decision_outcome("d1", "t1", {"wall_ms": 5})
        with self.assertRaises(JointSchemaError):
            make_decision_outcome("d1", "t1", {"finish_ms": 5}, mispredict={"x": "y"})


class CanonicalJsonTests(unittest.TestCase):
    def test_order_independent_bytes(self):
        a = {"z": [1, {"b": 2, "a": 3}], "y": "中文"}
        b = {"y": "中文", "z": [1, {"a": 3, "b": 2}]}
        self.assertEqual(canonical_json(a), canonical_json(b))

    def test_task_bytes_stable(self):
        t1 = make_inference_task("t1", 0, "m", 10, 1)
        t2 = validate_task(dict(sorted(t1.items(), reverse=True)))
        self.assertEqual(canonical_json(t1), canonical_json(t2))


if __name__ == "__main__":
    unittest.main()
