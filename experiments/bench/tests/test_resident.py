import time
import unittest
from types import SimpleNamespace

from experiments.bench.resident import (
    MODEL, clock_ms, dispatch, frozen_policy_arms, make_pool, summarize,
)
from sim.joint.schema import make_inference_task


class TimingWorker:
    device = "cpu"
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=2,
                               hidden_size=64, num_attention_heads=2,
                               max_position_embeddings=128),
        num_parameters=lambda: 1000,
    )

    def __init__(self, delay=0.02):
        self.delay = delay

    def run(self, ids, count):
        started = clock_ms()
        time.sleep(self.delay)
        first = clock_ms()
        return dict(started=started, first=first, ended=clock_ms(), tokens=[1] * count)


class FaultingWorker(TimingWorker):
    def run(self, ids, count):
        if ids[0] == 0:
            raise RuntimeError("injected failure")
        return super().run(ids, count)


class RealDispatchTests(unittest.TestCase):
    def pool(self, worker):
        return make_pool(
            {"cpu": worker},
            {"cpu": dict(intercept_ms=1, ms_per_token=2, decode_ms_per_step=3)},
        )

    def test_failure_releases_slot_for_next_request(self):
        workers = {"cpu": FaultingWorker()}
        inputs = {"fail": [0], "ok": [1], "too-long": [1] * 128}
        tasks = [make_inference_task(k, 0, MODEL, len(ids), 2) for k, ids in inputs.items()]
        for policy in ("l1-joint", "cost-aware-eft", "fcfs-firstfit"):
            result = dispatch(tasks, inputs, workers, self.pool(workers["cpu"]), policy)
            rows = {r["task_id"]: r for r in result["requests"]}
            self.assertEqual(rows["fail"]["status"], "failed")
            self.assertEqual(rows["too-long"]["status"], "rejected")
            self.assertEqual(rows["ok"]["output_ids"], [1, 1])
            self.assertLessEqual(rows["fail"]["released_ms"], rows["ok"]["admission_ms"])
            self.assertEqual(result["occupancy_after"], {})
            self.assertEqual(result["summary"]["failed"], 1)
            self.assertEqual(result["summary"]["rejected"], 1)
            self.assertEqual(result["summary"]["unfinished"], 0)

    def test_simultaneous_burst_regression(self):
        worker = TimingWorker(delay=0.005)
        workers = {"cpu": worker}
        inputs = {"a": [1], "b": [2], "c": [3]}
        tasks = [make_inference_task(k, 0, MODEL, 1, 3) for k in inputs]
        result = dispatch(tasks, inputs, workers, self.pool(worker), "fcfs-firstfit")
        self.assertEqual([r["status"] for r in result["requests"]], ["finished"] * 3)
        self.assertTrue(all(r["output_ids"] == [1, 1, 1] for r in result["requests"]))
        self.assertEqual(result["summary"]["finished"], 3)
        self.assertEqual(result["occupancy_after"], {})

    def test_empty_queue_waits_for_arrival_and_ttft_subtracts_it(self):
        worker = TimingWorker()
        tasks = [make_inference_task("late", 35, MODEL, 1, 2, slo_ttft_ms=500)]
        result = dispatch(tasks, {"late": [1]}, {"cpu": worker}, self.pool(worker),
                          "fcfs-firstfit", observation_window_ms=1000)
        row = result["requests"][0]
        self.assertGreaterEqual(row["admission_ms"], 30)  # scheduler/timer slack only below
        self.assertGreaterEqual(row["arrived_ms"], 30)
        self.assertAlmostEqual(row["ttft_ms"],
                               row["first_token_ms"] - row["arrival_ms"], places=6)
        self.assertLess(row["ttft_ms"], row["first_token_ms"])
        arrival = next(e for e in result["events"] if e["event"] == "arrival")
        admission = next(e for e in result["events"] if e["event"] == "admission")
        self.assertGreaterEqual(admission["at_ms"], arrival["at_ms"])
        self.assertEqual(result["summary"]["interactive_slo_met"], 1)

    def test_running_arrival_and_temporarily_busy_request_wait(self):
        worker = TimingWorker(delay=0.07)
        tasks = [
            make_inference_task("first", 0, MODEL, 1, 2),
            make_inference_task("during", 30, MODEL, 1, 2),
            make_inference_task("busy", 0, MODEL, 1, 2),
        ]
        result = dispatch(tasks, {t["task_id"]: [1] for t in tasks},
                          {"cpu": worker}, self.pool(worker), "fcfs-firstfit")
        rows = {r["task_id"]: r for r in result["requests"]}
        self.assertGreaterEqual(rows["during"]["admission_ms"], 30)
        self.assertGreaterEqual(rows["busy"]["admission_ms"], rows["first"]["released_ms"])
        self.assertTrue(all(r["status"] == "finished" for r in rows.values()))
        self.assertEqual(len({r["decision_id"] for r in rows.values()}), 3)

    def test_permanent_rejection_does_not_block_later_arrival(self):
        worker = TimingWorker(delay=0.005)
        tasks = [
            make_inference_task("impossible", 0, MODEL, 128, 2),
            make_inference_task("possible", 25, MODEL, 1, 2),
        ]
        result = dispatch(tasks, {"impossible": [1] * 128, "possible": [1]},
                          {"cpu": worker}, self.pool(worker), "l1-joint")
        rows = {r["task_id"]: r for r in result["requests"]}
        self.assertEqual(rows["impossible"]["status"], "rejected")
        self.assertEqual(rows["impossible"]["reason"], ["permanently_infeasible"])
        self.assertEqual(rows["possible"]["status"], "finished")
        self.assertGreaterEqual(rows["possible"]["admission_ms"], 20)

    def test_event_chain_and_no_early_dispatch(self):
        worker = TimingWorker(delay=0.005)
        tasks = [make_inference_task("x", 15, MODEL, 1, 1)]
        result = dispatch(tasks, {"x": [1]}, {"cpu": worker}, self.pool(worker),
                          "l1-joint", run_id="unit-run")
        row = result["requests"][0]
        expected = ["arrival", "decision", "admission", "start", "first_token", "finish", "release"]
        self.assertEqual([e["event"] for e in result["events"]], expected)
        self.assertTrue(all(e["run_id"] == "unit-run" for e in result["events"]))
        self.assertTrue(all(e.get("decision_id") == row["decision_id"]
                            for e in result["events"] if e["event"] != "arrival"))
        decision = result["events"][1]
        self.assertEqual(decision["selected_candidate_id"], "c-standalone-cpu")
        self.assertTrue(decision["candidates"])
        self.assertGreaterEqual(row["admission_ms"], row["arrival_ms"])
        self.assertLessEqual(row["admission_ms"], row["start_ms"])
        self.assertLessEqual(row["start_ms"], row["first_token_ms"])
        self.assertLessEqual(row["first_token_ms"], row["finish_ms"])
        self.assertLessEqual(row["finish_ms"], row["released_ms"])

    def test_standalone_policy_records_basis_predictions_and_no_future_peeking(self):
        worker = TimingWorker(delay=0.005)
        tasks = [
            make_inference_task("first", 0, MODEL, 1, 2),
            make_inference_task("future", 25, MODEL, 1, 2),
        ]
        result = dispatch(
            tasks, {"first": [1], "future": [2]}, {"cpu": worker}, self.pool(worker),
            "l1-joint", run_id="policy-api-unit",
            policy_options=dict(use_policy_api=True, externality_mode="opportunity",
                                lam=0.0, mu=0.5),
        )
        first, future = result["requests"]
        self.assertEqual(first["visible_task_ids"], ["first"])
        self.assertEqual(first["decision_basis"]["externality_mode"], "opportunity")
        self.assertEqual(first["decision_basis"]["mu"], 0.5)
        self.assertEqual(first["decision_basis"]["lam"], 0.0)
        self.assertEqual(first["device"], "cpu")
        self.assertIn("predicted", first)
        for field in ("start_ms", "first_token_ms", "finish_ms", "service_ms"):
            self.assertAlmostEqual(first["prediction_error_ms"][field],
                                   first["actual"][field] - first["predicted"][field], places=6)
        self.assertGreaterEqual(future["predicted"]["start_ms"], 25)
        decision = next(e for e in result["events"] if e["event"] == "decision")
        self.assertEqual(decision["decision_basis"], first["decision_basis"])
        self.assertEqual(decision["predicted"], first["predicted"])

    def test_frozen_arms_keep_joint_risk_fixed_and_legacy_references(self):
        arms = frozen_policy_arms({"frozen_for_real_execution": {
            "policy": "l1-joint", "externality_mode": "opportunity",
            "lam": 0.0, "mu": 0.5,
        }})
        self.assertEqual([a["arm_id"] for a in arms[:2]],
                         ["fcfs-firstfit", "cost-aware-eft"])
        self.assertEqual(arms[2]["lam"], 1.0)
        joint = [a for a in arms if a["arm_id"].startswith("joint-")]
        self.assertEqual({a["externality_mode"] for a in joint}, {"count", "opportunity"})
        self.assertTrue(all(a["lam"] == 0.0 and a["mu"] == 0.5 for a in joint))
        self.assertTrue(all(a["use_policy_api"] for a in arms))

    def test_no_slo_is_separate_and_goodput_uses_fixed_window(self):
        tasks = [
            make_inference_task("met", 0, MODEL, 1, 1, slo_ttft_ms=100),
            make_inference_task("late", 0, MODEL, 1, 1, slo_ttft_ms=100),
            make_inference_task("none", 0, MODEL, 1, 1),
            make_inference_task("batch", 0, MODEL, 1, 1, load_class="batch"),
        ]
        rows = [
            dict(task_id="met", status="finished", admission_ms=0, arrival_ms=0,
                 finish_ms=200, ttft_ms=50, decision_ms=2),
            dict(task_id="late", status="finished", admission_ms=0, arrival_ms=0,
                 finish_ms=300, ttft_ms=150, decision_ms=3),
            dict(task_id="none", status="finished", admission_ms=0, arrival_ms=0,
                 finish_ms=400, ttft_ms=1, decision_ms=4),
            dict(task_id="batch", status="finished", admission_ms=100, arrival_ms=0,
                 finish_ms=600, ttft_ms=500, decision_ms=5),
        ]
        summary = summarize(rows, tasks, 1000)
        self.assertEqual(summary["interactive_slo_met"], 1)
        self.assertEqual(summary["interactive_slo_violated"], 1)
        self.assertEqual(summary["interactive_goodput_per_s"], 1.0)
        self.assertEqual(summary["interactive_no_slo_finished"], 1)
        self.assertEqual(summary["batch_wait_max_ms"], 100)
        self.assertAlmostEqual(summary["device_seconds"], 1.4)
        self.assertEqual(summary["decision_total_ms"], 14)
        self.assertEqual(summary["ttft_by_load_class"]["interactive"]["p50_ms"], 50)


if __name__ == "__main__":
    unittest.main()
