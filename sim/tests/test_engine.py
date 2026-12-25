"""Unit tests for the E7 discrete-event engine, config, model and policy (010, FR-1002)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.bench.schema import events_to_jsonl, load_events, validate_event, write_events
from experiments.bench.trace_gen import TraceConfig, write_trace
from sim import SIM_DATA_SOURCE, SIM_SCHEMA_VERSION
from sim.cli import main as cli_main
from sim.config import SimConfig, WorkerSpec, parse_worker_specs
from sim.engine import simulate, simulate_with_metrics
from sim.model import (
    cp1_decode_step_ms,
    cp1_prefill_ms,
    demand_bytes,
    ring_decode_step_ms,
    ring_plan,
    ring_prefill_ms,
    worker_budget_bytes,
)
from sim.policy import PendingView, select

# ---------------------------------------------------------------------------
# Synthetic calibration / trace helpers
# ---------------------------------------------------------------------------

CALIBRATION = {
    "schema": "e7-calibration-v0",
    "profiles": {
        "fast": {
            "intercept_ms": 10.0,
            "ms_per_token": 1.0,
            "decode_ms_per_step": 5.0,
        },
        "slow": {
            "intercept_ms": 0.0,
            "ms_per_token": 2.0,
            "decode_ms_per_step": 10.0,
        },
    },
    "ring": {
        "layers": 2,
        "wire_bytes_per_token_per_layer": 100,
        "effective_bandwidth_kbytes_per_s": 10.0,
        "prefill_compute_ms": 5.0,
        "decode_compute_ms": None,
    },
    "capacity": {
        "bytes_per_token": 1000,
        "bytes_per_token_per_layer": 500,
        "reserve_mb": 0,
        "layers": 2,
    },
}

ONE_MIB = 1048576


def _calibration_without(key: str) -> dict:
    clone = json.loads(json.dumps(CALIBRATION))
    clone.pop(key, None)
    return clone


def _worker(profile: str = "fast", capacity_mb: int = 1, reserve_mb: int = 0, speed_scale: float = 1.0) -> WorkerSpec:
    return WorkerSpec(
        profile=profile,
        capacity_mb=capacity_mb,
        reserve_mb=reserve_mb,
        speed_scale=speed_scale,
    )


def _config(workers, dispatch_mode="cp1", policy="fcfs", slots_per_worker=1, ring_k=None, bandwidth=None):
    return SimConfig(
        workers=list(workers),
        dispatch_mode=dispatch_mode,
        policy=policy,
        slots_per_worker=slots_per_worker,
        ring_k=ring_k,
        bandwidth_kbytes_per_s=bandwidth,
    )


def _req(rid, arrival_ms, prompt, max_out=4, kind="short", **extra):
    rec = {
        "request_id": rid,
        "arrival_ms": arrival_ms,
        "kind": kind,
        "prompt_tokens": prompt,
        "max_output_tokens": max_out,
    }
    rec.update(extra)
    return rec


def _events_for(events, request_id):
    return [ev for ev in events if ev["request_id"] == request_id]


def _types_and_ts(events, request_id):
    return [(ev["event"], ev["ts_ms"]) for ev in _events_for(events, request_id)]


def _row(result, request_id):
    for row in result["requests"]:
        if row["request_id"] == request_id:
            return row
    raise KeyError(request_id)


def _view(
    prompt=100,
    max_tokens=10,
    slo_ttft=None,
    slo_tpot=None,
    enqueue_seq=0,
    enqueue_ms=0,
    admissible=True,
    request_id="r",
):
    return PendingView(
        request_id=request_id,
        prompt_tokens=prompt,
        max_tokens=max_tokens,
        slo_ttft_ms=slo_ttft,
        slo_tpot_ms=slo_tpot,
        enqueue_seq=enqueue_seq,
        enqueue_ms=enqueue_ms,
        admissible_now=admissible,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig(unittest.TestCase):
    def test_parse_worker_specs_defaults(self):
        specs = parse_worker_specs("mac-mps:8192,laptop-4060:6485:1024:0.5")
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].profile, "mac-mps")
        self.assertEqual(specs[0].capacity_mb, 8192)
        self.assertEqual(specs[0].reserve_mb, 1536)
        self.assertEqual(specs[0].speed_scale, 1.0)
        self.assertEqual(specs[1].profile, "laptop-4060")
        self.assertEqual(specs[1].capacity_mb, 6485)
        self.assertEqual(specs[1].reserve_mb, 1024)
        self.assertEqual(specs[1].speed_scale, 0.5)

    def test_parse_worker_specs_invalid(self):
        for text in ("bad", "a:b", "fast:0", ""):
            with self.assertRaises(ValueError):
                parse_worker_specs(text)

    def test_worker_spec_validation(self):
        for kwargs in (
            {"profile": ""},
            {"capacity_mb": 0},
            {"reserve_mb": -1},
            {"speed_scale": 0.0},
        ):
            with self.assertRaises(ValueError):
                _worker(**kwargs).validate()

    def test_worker_budget_bytes(self):
        spec = WorkerSpec(profile="mac-mps", capacity_mb=8192, reserve_mb=1536)
        self.assertEqual(spec.budget_bytes(), (8192 - 1536) * ONE_MIB)
        self.assertEqual(worker_budget_bytes(spec), spec.budget_bytes())
        # reserve larger than capacity saturates at zero
        self.assertEqual(WorkerSpec(profile="x", capacity_mb=1, reserve_mb=2).budget_bytes(), 0)

    def test_sim_config_validate_errors(self):
        with self.assertRaises(ValueError):
            _config([]).validate()
        with self.assertRaises(ValueError):
            _config([_worker()], dispatch_mode="bogus").validate()
        with self.assertRaises(ValueError):
            _config([_worker()], policy="bogus").validate()
        with self.assertRaises(ValueError):
            _config([_worker()], slots_per_worker=0).validate()
        with self.assertRaises(ValueError):
            _config([_worker(), _worker()], ring_k=0).validate()
        with self.assertRaises(ValueError):
            _config([_worker(), _worker()], ring_k=3).validate()
        with self.assertRaises(ValueError):
            _config([_worker()], bandwidth=-1.0).validate()

    def test_sim_config_roundtrip_and_ring_k(self):
        cfg = _config(
            [_worker(), _worker()],
            dispatch_mode="ring",
            policy="slo-aware",
            slots_per_worker=2,
            ring_k=1,
            bandwidth=500.0,
        )
        cfg.validate()
        self.assertEqual(cfg.effective_ring_k(), 1)
        self.assertEqual(cfg.ring_group_indices(), [0])
        data = cfg.to_dict()
        self.assertEqual(data["effective_ring_k"], 1)
        again = SimConfig.from_dict(data)
        self.assertEqual(again.to_dict(), data)
        self.assertEqual(cfg.workers[0].name, "w0")
        self.assertEqual(cfg.workers[1].name, "w1")

    def test_effective_ring_k_defaults_to_all_workers(self):
        cfg = _config([_worker(), _worker(), _worker()])
        cfg.validate()
        self.assertEqual(cfg.effective_ring_k(), 3)
        self.assertEqual(cfg.ring_group_indices(), [0, 1, 2])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class TestModel(unittest.TestCase):
    def test_cp1_prefill_fit_and_scale(self):
        p = CALIBRATION["profiles"]["fast"]
        self.assertEqual(cp1_prefill_ms(p, 100), 110.0)
        self.assertEqual(cp1_prefill_ms(p, 100, speed_scale=0.5), 55.0)

    def test_cp1_prefill_clamped_to_min_prefill(self):
        # white-4090 fit has a negative intercept; tiny prompts clamp to 1.0
        fit = {"intercept_ms": -38.8612, "ms_per_token": 1.455792, "decode_ms_per_step": 13.0}
        self.assertEqual(cp1_prefill_ms(fit, 10), 1.0)
        self.assertEqual(cp1_prefill_ms(fit, 10, speed_scale=2.0), 2.0)
        self.assertAlmostEqual(cp1_prefill_ms(fit, 100), 106.718)

    def test_cp1_decode_step_scale(self):
        p = CALIBRATION["profiles"]["fast"]
        self.assertEqual(cp1_decode_step_ms(p), 5.0)
        self.assertEqual(cp1_decode_step_ms(p, speed_scale=2.0), 10.0)

    def test_demand_bytes(self):
        self.assertEqual(demand_bytes(100, 4, 12288), 104 * 12288)
        self.assertEqual(demand_bytes(105, 2, 1000), 107000)

    def test_ring_plan_capacity_aware_chunks(self):
        plan = ring_plan(105, 2, [100, 50], 1)
        self.assertEqual(plan["chunks"], [70, 35])
        self.assertEqual(plan["demands"], [72, 37])

    def test_ring_plan_overflow_and_short_prompt(self):
        self.assertIsNone(ring_plan(105, 40, [100, 50], 1))
        self.assertIsNone(ring_plan(1, 1, [10, 10], 1))
        self.assertIsNone(ring_plan(10, 1, [], 1))
        self.assertEqual(ring_plan(10, 1, [100], 1), {"chunks": [10], "demands": [11]})

    def test_ring_plan_matches_engine_scale(self):
        plan = ring_plan(2000, 10, [ONE_MIB, ONE_MIB], 1000)
        self.assertEqual(plan["chunks"], [1000, 1000])
        self.assertEqual(plan["demands"], [1010000, 1010000])

    def test_ring_prefill_formula(self):
        ring = {"layers": 2, "wire_bytes_per_token_per_layer": 100, "prefill_compute_ms": 5.0}
        # worst peer recv = prompt - min(chunk) = 10 - 2 = 8 tokens
        self.assertEqual(ring_prefill_ms(10, [4, 4, 2], ring, 10.0), 165.0)
        ring_no_compute = {"layers": 2, "wire_bytes_per_token_per_layer": 100, "prefill_compute_ms": None}
        self.assertEqual(ring_prefill_ms(10, [4, 4, 2], ring_no_compute, 10.0), 160.0)
        with self.assertRaises(ValueError):
            ring_prefill_ms(10, [4, 4, 2], ring, 0.0)

    def test_ring_decode_step_formula(self):
        ring = {"layers": 2, "wire_bytes_per_token_per_layer": 100}
        self.assertEqual(ring_decode_step_ms(2, ring, 10.0), 10.0)
        self.assertEqual(ring_decode_step_ms(1, ring, 10.0), 0.0)
        self.assertAlmostEqual(ring_decode_step_ms(3, ring, 10.0), 400.0 / 3.0 / 10.0)
        ring_compute = {"layers": 2, "wire_bytes_per_token_per_layer": 100, "decode_compute_ms": 1.5}
        self.assertEqual(ring_decode_step_ms(2, ring_compute, 10.0), 11.5)
        with self.assertRaises(ValueError):
            ring_decode_step_ms(0, ring, 10.0)
        with self.assertRaises(ValueError):
            ring_decode_step_ms(2, ring, 0.0)


# ---------------------------------------------------------------------------
# Policy (isomorphic to rust/src/distributed/policy.rs)
# ---------------------------------------------------------------------------


class TestPolicy(unittest.TestCase):
    def test_empty_returns_none(self):
        for policy in ("fcfs", "capacity-greedy", "slo-aware"):
            self.assertIsNone(select(policy, []))

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            select("bogus", [_view()])

    def test_fcfs_head_blocks_queue(self):
        views = [
            _view(enqueue_seq=1, admissible=False),
            _view(enqueue_seq=2, admissible=True),
        ]
        self.assertIsNone(select("fcfs", views))

    def test_fcfs_selects_head(self):
        views = [_view(enqueue_seq=1), _view(enqueue_seq=2)]
        self.assertEqual(select("fcfs", views), 0)

    def test_capacity_greedy_largest_and_tie_break(self):
        views = [
            _view(prompt=50, max_tokens=10, enqueue_seq=1, admissible=False),
            _view(prompt=100, max_tokens=10, enqueue_seq=2),
            _view(prompt=200, max_tokens=10, enqueue_seq=3),
            _view(prompt=200, max_tokens=10, enqueue_seq=4),
        ]
        self.assertEqual(select("capacity-greedy", views), 2)

    def test_capacity_greedy_all_inadmissible(self):
        views = [_view(admissible=False), _view(admissible=False)]
        self.assertIsNone(select("capacity-greedy", views))

    def test_slo_aware_uses_absolute_deadline(self):
        views = [
            _view(enqueue_seq=2, enqueue_ms=10, slo_ttft=50),  # deadline 60
            _view(enqueue_seq=1, enqueue_ms=0, slo_ttft=100),  # deadline 100
        ]
        self.assertEqual(select("slo-aware", views), 0)

    def test_slo_aware_secondary_predicted_decode(self):
        views = [
            _view(enqueue_seq=1, enqueue_ms=0, slo_ttft=100),  # deadline 100, no tpot -> inf
            _view(
                enqueue_seq=2,
                enqueue_ms=0,
                slo_ttft=100,
                slo_tpot=20,
                max_tokens=10,
            ),  # deadline 100, secondary 200
        ]
        self.assertEqual(select("slo-aware", views), 1)

    def test_slo_aware_ranks_ttft_before_tpot_only(self):
        views = [
            _view(enqueue_seq=1, slo_tpot=1, max_tokens=10),  # rank 1, key 10
            _view(enqueue_seq=2, enqueue_ms=0, slo_ttft=5000),  # rank 0, deadline 5000
        ]
        self.assertEqual(select("slo-aware", views), 1)

    def test_slo_aware_tpot_only_ordering(self):
        views = [
            _view(enqueue_seq=1, slo_tpot=5, max_tokens=10),  # 50
            _view(enqueue_seq=2, slo_tpot=1, max_tokens=100),  # 100
        ]
        self.assertEqual(select("slo-aware", views), 0)

    def test_slo_aware_no_slo_is_fcfs(self):
        views = [
            _view(enqueue_seq=2),
            _view(enqueue_seq=1),
        ]
        self.assertEqual(select("slo-aware", views), 1)

    def test_slo_aware_skips_inadmissible(self):
        views = [
            _view(enqueue_seq=1, slo_ttft=100, admissible=False),
            _view(enqueue_seq=2),
        ]
        self.assertEqual(select("slo-aware", views), 1)

    def test_slo_aware_all_inadmissible(self):
        views = [_view(admissible=False), _view(slo_ttft=1, admissible=False)]
        self.assertIsNone(select("slo-aware", views))


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class TestEngine(unittest.TestCase):
    def test_cp1_two_requests_slots_one(self):
        cfg = _config([_worker()], dispatch_mode="cp1")
        trace = [
            _req("r00000", 0, 100, 4, kind="long"),
            _req("r00001", 50, 100, 2),
        ]
        result = simulate_with_metrics(trace, cfg, CALIBRATION)
        events = result["events"]

        self.assertEqual(
            _types_and_ts(events, "r00000"),
            [("arrival", 0), ("admitted", 0), ("first_token", 110), ("finished", 125)],
        )
        self.assertEqual(
            _types_and_ts(events, "r00001"),
            [("arrival", 50), ("admitted", 125), ("first_token", 235), ("finished", 240)],
        )
        admitted0 = _events_for(events, "r00000")[1]
        self.assertEqual(admitted0["domain"], "domain0")
        finished0 = _events_for(events, "r00000")[-1]
        self.assertEqual(finished0["output_tokens"], 4)

        row0 = _row(result, "r00000")
        row1 = _row(result, "r00001")
        self.assertEqual(row0["status"], "finished")
        self.assertEqual(row0["planned_mode"], "cp1")
        self.assertEqual(row0["workers"], [0])
        self.assertEqual(row0["ttft_ms"], 110)
        self.assertEqual(row0["tpot_ms"], 5.0)
        self.assertEqual(row1["ttft_ms"], 185)
        self.assertEqual(row1["tpot_ms"], 5.0)

        self.assertEqual(
            result["summary"],
            {
                "total": 2,
                "finished": 2,
                "rejected": 0,
                "cp1_admitted": 2,
                "ring_admitted": 0,
            },
        )
        metrics = result["metrics"]
        self.assertEqual(metrics["window_ms"], 240)
        self.assertEqual(metrics["counts"]["finished"], 2)
        self.assertEqual(metrics["counts"]["rejected"], 0)
        self.assertEqual(metrics["latency"]["ttft_ms"]["p50"], 147.5)
        self.assertEqual(metrics["latency"]["tpot_ms"]["p50"], 5.0)
        self.assertEqual(metrics["throughput"]["slo_met"], 2)

        for ev in events:
            validate_event(ev)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "events.jsonl")
            write_events(path, events)
            self.assertEqual(load_events(path), events)

    def test_lowest_index_free_worker_preferred(self):
        cfg = _config([_worker(), _worker()], dispatch_mode="cp1")
        trace = [
            _req("r0", 0, 100, 4),
            _req("r1", 10, 100, 4),
            _req("r2", 20, 100, 4),
        ]
        result = simulate(trace, cfg, CALIBRATION)
        self.assertEqual(_row(result, "r0")["workers"], [0])
        self.assertEqual(_row(result, "r1")["workers"], [1])
        self.assertEqual(_row(result, "r2")["workers"], [0])
        self.assertEqual(_row(result, "r0")["admitted_ms"], 0)
        self.assertEqual(_row(result, "r1")["admitted_ms"], 10)
        self.assertEqual(_row(result, "r2")["admitted_ms"], 125)
        domains = [
            ev["domain"] for ev in result["events"] if ev["event"] == "admitted"
        ]
        self.assertEqual(domains, ["domain0", "domain1", "domain0"])
        self.assertEqual(_row(result, "r2")["ttft_ms"], 235 - 20)

    def test_speed_scale_heterogeneous_worker(self):
        workers = [_worker(speed_scale=1.0), _worker(speed_scale=2.0)]
        cfg = _config(workers, dispatch_mode="cp1")
        trace = [_req("r0", 0, 100, 4), _req("r1", 10, 100, 4)]
        result = simulate(trace, cfg, CALIBRATION)
        row1 = _row(result, "r1")
        self.assertEqual(row1["workers"], [1])
        self.assertEqual(row1["admitted_ms"], 10)
        self.assertEqual(row1["first_token_ms"], 10 + 220)
        self.assertEqual(row1["finished_ms"], 230 + 3 * 10)
        self.assertEqual(row1["ttft_ms"], 220)
        self.assertEqual(row1["tpot_ms"], 10.0)

    def test_slots_quota_allows_concurrent_admission(self):
        cfg = _config([_worker()], dispatch_mode="cp1", slots_per_worker=2)
        trace = [
            _req("r0", 0, 100, 4),
            _req("r1", 0, 100, 4),
            _req("r2", 0, 100, 4),
        ]
        result = simulate(trace, cfg, CALIBRATION)
        self.assertEqual(_row(result, "r0")["admitted_ms"], 0)
        self.assertEqual(_row(result, "r1")["admitted_ms"], 0)
        self.assertEqual(_row(result, "r2")["admitted_ms"], 125)
        self.assertEqual(_row(result, "r2")["ttft_ms"], 235)
        self.assertTrue(any("slots_per_worker=2" in w for w in result["warnings"]))

    def test_capacity_rejection_cp1(self):
        cfg = _config([_worker()], dispatch_mode="cp1")
        trace = [
            _req("r0", 0, 100, 4),
            _req("r1", 0, 2000, 10, kind="long"),
        ]
        result = simulate_with_metrics(trace, cfg, CALIBRATION)
        row1 = _row(result, "r1")
        self.assertEqual(row1["status"], "rejected")
        self.assertEqual(row1["planned_mode"], "rejected")
        self.assertEqual(row1["workers"], [])
        self.assertEqual(
            _types_and_ts(result["events"], "r1"),
            [("arrival", 0), ("rejected", 0)],
        )
        rejected = _events_for(result["events"], "r1")[1]
        self.assertEqual(rejected["reason"], "capacity_exceeded")
        self.assertNotIn("output_tokens", rejected)
        self.assertEqual(result["summary"]["rejected"], 1)
        self.assertEqual(result["summary"]["finished"], 1)
        self.assertEqual(result["metrics"]["counts"]["rejected"], 1)
        self.assertEqual(result["metrics"]["counts"]["long_accepted"], 0)

    def test_ring_dispatch_times_and_domain(self):
        cfg = _config([_worker(), _worker()], dispatch_mode="ring")
        trace = [_req("r0", 0, 2000, 10, kind="long")]
        result = simulate_with_metrics(trace, cfg, CALIBRATION)
        row = _row(result, "r0")
        self.assertEqual(row["status"], "finished")
        self.assertEqual(row["planned_mode"], "ring")
        self.assertEqual(row["workers"], [0, 1])
        self.assertEqual(row["chunks"], [1000, 1000])
        self.assertEqual(
            _types_and_ts(result["events"], "r0"),
            [("arrival", 0), ("admitted", 0), ("first_token", 20005), ("finished", 20095)],
        )
        admitted = _events_for(result["events"], "r0")[1]
        self.assertEqual(admitted["domain"], "ring:0+1")
        self.assertEqual(row["ttft_ms"], 20005)
        self.assertAlmostEqual(row["tpot_ms"], 10.0)
        self.assertEqual(result["summary"]["ring_admitted"], 1)

    def test_ring_insufficient_capacity_rejects(self):
        cfg = _config([_worker(), _worker()], dispatch_mode="ring")
        trace = [_req("r0", 0, 5000, 100, kind="long")]
        result = simulate(trace, cfg, CALIBRATION)
        row = _row(result, "r0")
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["planned_mode"], "rejected")
        self.assertEqual(result["summary"]["rejected"], 1)

    def test_ring_capacity_aware_unequal_budgets(self):
        workers = [_worker(capacity_mb=1), _worker(capacity_mb=2)]
        cfg = _config(workers, dispatch_mode="ring")
        trace = [_req("r0", 0, 3000, 10, kind="long")]
        result = simulate(trace, cfg, CALIBRATION)
        row = _row(result, "r0")
        self.assertEqual(row["status"], "finished")
        self.assertEqual(row["chunks"], [1000, 2000])
        # worst peer recv = prompt - min(chunk) = 2000 tokens
        self.assertEqual(row["first_token_ms"], 2000 * 100 * 2 // 10 + 5)
        self.assertEqual(row["finished_ms"], row["first_token_ms"] + 9 * 10)

    def test_ring_k_subset_uses_first_workers(self):
        cfg = _config(
            [_worker(), _worker(), _worker()], dispatch_mode="ring", ring_k=2
        )
        trace = [_req("r0", 0, 2000, 10, kind="long")]
        result = simulate(trace, cfg, CALIBRATION)
        row = _row(result, "r0")
        self.assertEqual(row["workers"], [0, 1])
        self.assertEqual(row["chunks"], [1000, 1000])
        admitted = _events_for(result["events"], "r0")[1]
        self.assertEqual(admitted["domain"], "ring:0+1")

    def test_adaptive_cp1_then_ring_then_reject(self):
        cfg = _config([_worker(), _worker()], dispatch_mode="adaptive")
        trace = [
            _req("r0", 0, 100, 4),  # fits single -> cp1
            _req("r1", 200, 1500, 10, kind="long"),  # only ring fits
            _req("r2", 300, 5000, 100, kind="long"),  # fits nowhere -> rejected
        ]
        result = simulate_with_metrics(trace, cfg, CALIBRATION)
        row0 = _row(result, "r0")
        row1 = _row(result, "r1")
        row2 = _row(result, "r2")
        self.assertEqual(row0["planned_mode"], "cp1")
        self.assertEqual(row0["workers"], [0])
        self.assertEqual(row0["finished_ms"], 125)
        self.assertEqual(row1["planned_mode"], "ring")
        self.assertEqual(row1["workers"], [0, 1])
        self.assertEqual(row1["chunks"], [750, 750])
        self.assertEqual(row1["admitted_ms"], 200)
        # worst recv = 750 tokens -> 750*100*2/10 + 5 = 15005
        self.assertEqual(row1["first_token_ms"], 200 + 15005)
        self.assertEqual(row1["finished_ms"], 200 + 15005 + 9 * 10)
        admitted1 = [ev for ev in _events_for(result["events"], "r1") if ev["event"] == "admitted"][0]
        self.assertEqual(admitted1["domain"], "ring:0+1")
        self.assertEqual(row2["status"], "rejected")
        self.assertEqual(row2["planned_mode"], "rejected")
        self.assertEqual(_types_and_ts(result["events"], "r2"), [("arrival", 300), ("rejected", 300)])
        self.assertEqual(
            result["summary"],
            {
                "total": 3,
                "finished": 2,
                "rejected": 1,
                "cp1_admitted": 1,
                "ring_admitted": 1,
            },
        )

    def test_bandwidth_override(self):
        cfg = _config(
            [_worker(), _worker()], dispatch_mode="ring", bandwidth=20.0
        )
        trace = [_req("r0", 0, 2000, 10, kind="long")]
        result = simulate(trace, cfg, CALIBRATION)
        row = _row(result, "r0")
        # 1000 tokens * 100 * 2 bytes / 20 kB/s + 5 ms compute = 10005
        self.assertEqual(row["first_token_ms"], 10005)

    def test_fcfs_head_of_line_blocking_vs_capacity_greedy(self):
        trace = [
            _req("r0", 0, 600, 4),  # demand 604000
            _req("r1", 10, 580, 20),  # demand 600000, not admissible while r0 active
            _req("r2", 20, 100, 4),  # demand 104000, admissible now
        ]
        fcfs_cfg = _config([_worker()], dispatch_mode="cp1", policy="fcfs", slots_per_worker=2)
        fcfs = simulate(trace, fcfs_cfg, CALIBRATION)
        self.assertEqual(_row(fcfs, "r0")["admitted_ms"], 0)
        self.assertEqual(_row(fcfs, "r0")["finished_ms"], 625)
        self.assertEqual(_row(fcfs, "r1")["admitted_ms"], 625)
        self.assertEqual(_row(fcfs, "r2")["admitted_ms"], 625)

        greedy_cfg = _config(
            [_worker()], dispatch_mode="cp1", policy="capacity-greedy", slots_per_worker=2
        )
        greedy = simulate(trace, greedy_cfg, CALIBRATION)
        self.assertEqual(_row(greedy, "r2")["admitted_ms"], 20)
        self.assertEqual(_row(greedy, "r2")["finished_ms"], 145)
        self.assertEqual(_row(greedy, "r1")["admitted_ms"], 625)
        self.assertEqual(_row(greedy, "r1")["first_token_ms"], 625 + 590)
        self.assertEqual(_row(greedy, "r1")["finished_ms"], 625 + 590 + 19 * 5)

    def test_slo_aware_engine_reorders_pending_queue(self):
        trace = [
            _req("r0", 0, 100, 4),
            _req("r1", 10, 600, 4),
            _req("r2", 20, 100, 4, slo_ttft_ms=200),  # deadline 20 + 200 = 220
            _req("r3", 30, 100, 4),
        ]
        fcfs_cfg = _config([_worker()], dispatch_mode="cp1", policy="fcfs")
        fcfs = simulate(trace, fcfs_cfg, CALIBRATION)
        self.assertEqual(_row(fcfs, "r1")["admitted_ms"], 125)
        # r1 (head, prompt 600) runs 125..750; r2 only starts after it finishes
        self.assertEqual(_row(fcfs, "r1")["finished_ms"], 750)
        self.assertEqual(_row(fcfs, "r2")["admitted_ms"], 750)

        slo_cfg = _config([_worker()], dispatch_mode="cp1", policy="slo-aware")
        slo = simulate(trace, slo_cfg, CALIBRATION)
        self.assertEqual(_row(slo, "r2")["admitted_ms"], 125)
        self.assertEqual(_row(slo, "r1")["admitted_ms"], 250)
        self.assertEqual(_row(slo, "r3")["admitted_ms"], 875)

    def test_requests_sorted_by_arrival_and_zero_step_request(self):
        cfg = _config([_worker()], dispatch_mode="cp1")
        trace = [_req("r0", 0, 100, 1)]  # max_out 1 -> steps 0, finished at first_token
        result = simulate_with_metrics(trace, cfg, CALIBRATION)
        self.assertEqual(
            _types_and_ts(result["events"], "r0"),
            [("arrival", 0), ("admitted", 0), ("first_token", 110), ("finished", 110)],
        )
        row = _row(result, "r0")
        self.assertEqual(row["finished_ms"], row["first_token_ms"])
        self.assertIsNone(row["tpot_ms"])
        self.assertEqual(result["metrics"]["notes"]["tpot_excluded"], 1)

    def test_determinism_byte_identical(self):
        cfg = _config(
            [_worker(), _worker()],
            dispatch_mode="adaptive",
            policy="slo-aware",
            slots_per_worker=1,
        )
        trace = [
            _req("r0", 0, 100, 4, kind="long", slo_ttft_ms=5000, slo_tpot_ms=1000),
            _req("r1", 1052, 102, 2, kind="long", slo_ttft_ms=5000),
            _req("r2", 1927, 38, 2),
            _req("r3", 2017, 39, 2, slo_tpot_ms=50),
            _req("r4", 2100, 1500, 10, kind="long", slo_ttft_ms=500),
        ]
        first = simulate_with_metrics(trace, cfg, CALIBRATION)
        second = simulate_with_metrics(trace, cfg, CALIBRATION)
        self.assertEqual(
            events_to_jsonl(first["events"]), events_to_jsonl(second["events"])
        )
        self.assertEqual(first["requests"], second["requests"])
        self.assertEqual(
            json.dumps(first["metrics"], sort_keys=True),
            json.dumps(second["metrics"], sort_keys=True),
        )
        self.assertEqual(
            json.dumps(first["summary"], sort_keys=True),
            json.dumps(second["summary"], sort_keys=True),
        )

    def test_result_metadata(self):
        cfg = _config([_worker(), _worker()], dispatch_mode="adaptive")
        result = simulate([_req("r0", 0, 100, 4)], cfg, CALIBRATION)
        self.assertEqual(result["schema"], SIM_SCHEMA_VERSION)
        self.assertEqual(result["config"]["dispatch_mode"], "adaptive")
        self.assertEqual(result["config"]["effective_ring_k"], 2)
        self.assertEqual(result["warnings"], [])

    def test_parameter_validation_errors(self):
        trace = [_req("r0", 0, 100, 4)]
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker(profile="ghost")]), CALIBRATION)
        no_ring = _calibration_without("ring")
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker()], dispatch_mode="ring"), no_ring)
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker()], dispatch_mode="adaptive"), no_ring)
        # cp1 does not need ring parameters
        ok = simulate(trace, _config([_worker()], dispatch_mode="cp1"), no_ring)
        self.assertEqual(ok["summary"]["finished"], 1)

        no_bw = _calibration_without("ring")
        no_bw["ring"] = {
            "layers": 2,
            "wire_bytes_per_token_per_layer": 100,
            "prefill_compute_ms": 5.0,
        }
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker()], dispatch_mode="ring"), no_bw)

        missing_fit = json.loads(json.dumps(CALIBRATION))
        del missing_fit["profiles"]["fast"]["ms_per_token"]
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker()]), missing_fit)

        negative_decode = json.loads(json.dumps(CALIBRATION))
        negative_decode["profiles"]["fast"]["decode_ms_per_step"] = -1.0
        with self.assertRaises(ValueError):
            simulate(trace, _config([_worker()]), negative_decode)

    def test_calibration_capacity_fallback(self):
        # without calibration capacity block the geometry default (12288 B/token) is used
        calib = _calibration_without("capacity")
        cfg = _config([_worker()], dispatch_mode="cp1")
        trace = [_req("r0", 0, 100, 4)]  # 104 * 12288 = 1,277,952 > 1 MiB
        result = simulate(trace, cfg, calib)
        self.assertEqual(result["summary"]["rejected"], 1)

    def test_invalid_trace_records(self):
        cfg = _config([_worker()])
        with self.assertRaises(ValueError):
            simulate([_req("r0", 0, 100, 4), _req("r0", 0, 100, 4)], cfg, CALIBRATION)
        with self.assertRaises(ValueError):
            simulate([_req("r0", 0, 0, 4)], cfg, CALIBRATION)
        with self.assertRaises(ValueError):
            simulate([_req("r0", 0, 100, -1)], cfg, CALIBRATION)


# ---------------------------------------------------------------------------
# CLI run
# ---------------------------------------------------------------------------


class TestCliRun(unittest.TestCase):
    def _write_fixture(self, td, calibration=None, num_requests=4):
        trace_path = os.path.join(td, "trace.jsonl")
        write_trace(
            trace_path,
            TraceConfig(
                seed=3,
                num_requests=num_requests,
                long_ratio=0.0,
                short_prompt_tokens=(16, 32),
                short_output_tokens=(2, 4),
                arrival_rate_per_s=5.0,
            ),
        )
        calib_path = os.path.join(td, "calibration.json")
        with open(calib_path, "w", encoding="utf-8") as fh:
            json.dump(calibration or CALIBRATION, fh)
        return trace_path, calib_path

    def test_cli_run_writes_events_and_report(self):
        with tempfile.TemporaryDirectory() as td:
            trace_path, calib_path = self._write_fixture(td)
            out_dir = os.path.join(td, "out")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli_main(
                    [
                        "run",
                        "--trace",
                        trace_path,
                        "--calibration",
                        calib_path,
                        "--repo-root",
                        td,
                        "--workers",
                        "fast:1:0",
                        "--dispatch",
                        "cp1",
                        "--policy",
                        "slo-aware",
                        "--out-dir",
                        out_dir,
                    ]
                )
            self.assertEqual(rc, 0, stderr.getvalue())
            self.assertIn("run: dispatch=cp1", stdout.getvalue())

            events_path = os.path.join(out_dir, "sim_run_events.jsonl")
            report_path = os.path.join(out_dir, "sim_run_report.json")
            self.assertTrue(os.path.isfile(events_path))
            self.assertTrue(os.path.isfile(report_path))

            events = load_events(events_path)
            self.assertEqual(len(events), 4 * 4)

            with open(report_path, "r", encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(report["meta"]["data_source"], SIM_DATA_SOURCE)
            self.assertEqual(
                report["meta"]["sim_config"]["workers"][0]["profile"], "fast"
            )
            self.assertEqual(report["metrics"]["counts"]["total"], 4)
            self.assertEqual(report["metrics"]["counts"]["finished"], 4)
            self.assertEqual(report["metrics"]["counts"]["rejected"], 0)
            self.assertEqual(len(report["artifacts"]), 2)
            artifact_paths = [art["path"] for art in report["artifacts"]]
            self.assertIn("trace.jsonl", artifact_paths)
            self.assertIn("calibration.json", artifact_paths)
            for art in report["artifacts"]:
                self.assertEqual(len(art["sha256"]), 64)

    def test_cli_run_missing_calibration_returns_1(self):
        with tempfile.TemporaryDirectory() as td:
            trace_path, _ = self._write_fixture(td)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = cli_main(
                    [
                        "run",
                        "--trace",
                        trace_path,
                        "--calibration",
                        os.path.join(td, "nope.json"),
                        "--repo-root",
                        td,
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("calibration not found", stderr.getvalue())

    def test_cli_run_missing_trace_returns_1(self):
        with tempfile.TemporaryDirectory() as td:
            _, calib_path = self._write_fixture(td)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = cli_main(
                    [
                        "run",
                        "--trace",
                        os.path.join(td, "missing.jsonl"),
                        "--calibration",
                        calib_path,
                        "--repo-root",
                        td,
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("trace not found", stderr.getvalue())

    def test_cli_run_unknown_profile_returns_2(self):
        with tempfile.TemporaryDirectory() as td:
            calib = json.loads(json.dumps(CALIBRATION))
            del calib["profiles"]["fast"]
            trace_path, calib_path = self._write_fixture(td, calibration=calib)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(
                    [
                        "run",
                        "--trace",
                        trace_path,
                        "--calibration",
                        calib_path,
                        "--repo-root",
                        td,
                        "--workers",
                        "fast:1:0",
                        "--dispatch",
                        "cp1",
                        "--out-dir",
                        os.path.join(td, "out"),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("run: error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
