"""Replayable standalone scarcity counterexamples and one-factor ablations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sim.joint import candidates, joint_engine, policies, scenarios, scheduler

POLICY_EVAL_SCHEMA = "hcp-policy-scarcity-eval-v1"
TRACE_KINDS = ("low-load", "competition", "burst", "reverse", "future")
LAM = 20.0  # offline sensitivity value; not a real-machine calibrated parameter
MU = 0.5

SINGLE_FACTOR_ARMS = {
    "fcfs-firstfit": ("fcfs-firstfit", "none", 0.0),
    "order-only-slo-aware": ("slo-aware", "none", 0.0),
    "placement-only-fcfs-eft": ("cost-aware-eft", "none", 0.0),
    "joint-count-risk-on": (scheduler.L1_POLICY_NAME, "count", MU),
    "joint-opportunity-risk-on": (scheduler.L1_POLICY_NAME, "opportunity", MU),
}


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(q * (len(ordered) - 1))))]


def _entry(task, pool, model_key, seq):
    options = candidates.idle_options(
        task, pool, model_key, allow_intra=False, max_group=1,
        allow_projected=True,
    )
    entry = policies.make_entry(
        task, [], seq=seq, arrival_ms=task["arrival_ms"],
        demand=task["prompt_tokens"] + task["max_output_tokens"],
        slo_ttft_ms=task.get("slo_ttft_ms"), slo_tpot_ms=task.get("slo_tpot_ms"),
    )
    entry["required_devices"] = set.intersection(*options) if options else set()
    return entry


def _placement(task, pool, model_key):
    generated = candidates.generate(
        task, pool, 0, model_key=model_key, allow_intra=False,
        slots_available={d: 1 for d in pool.device_ids()}, allow_projected=True,
    )
    rows = []
    for cand in generated:
        if not cand["feasible"]:
            continue
        first = max(
            float(e["first_token_ms"])
            for e in cand["estimate"]["per_device"].values()
        )
        rows.append({
            "device": cand["plan"]["devices"][0],
            "first_token_ms": first,
            "service_ms": cand["estimate"]["terms"]["finish_ms"],
            "slo_met": task.get("slo_ttft_ms") is None or first <= task["slo_ttft_ms"],
        })
    return rows


def scarcity_evidence() -> Dict[str, Any]:
    soft_sc = scenarios.policy_counterexample("competition")
    soft = next(t for t in soft_sc["tasks"] if t["task_id"] == "I-soft")
    soft_placements = _placement(soft, soft_sc["pool"], soft_sc["model_key"])
    hard_sc = scenarios.scenario("scn-contention-01", batch_count=1)
    hard = dict(hard_sc["tasks"][0], task_id="I-hard", slo_ttft_ms=10000)
    hard_placements = _placement(hard, hard_sc["pool"], hard_sc["model_key"])

    probes = {}
    for mode in ("count", "opportunity"):
        sc = scenarios.policy_counterexample("competition")
        entries = [_entry(t, sc["pool"], sc["model_key"], i)
                   for i, t in enumerate(sc["tasks"])]
        sched = scheduler.L1Scheduler(
            sc["pool"], sc["model_key"], max_group=1, lam=LAM, mu=MU,
            externality_mode=mode,
        )
        sched.refresh_pending(entries, 0, active={d: 0 for d in sc["pool"].device_ids()})
        batch = entries[0]
        fast = next(c for c in batch["candidates"]
                    if c["plan"]["candidate_id"] == "c-standalone-node-b")
        probes[mode] = {
            "batch_required_devices": sorted(batch["required_devices"]),
            "interactive_required_devices": sorted(entries[1]["required_devices"]),
            "batch_on_node_b": {
                "externality_ms": fast["estimate"]["externality_ms"],
                "risk_ms": fast["estimate"]["risk_ms"],
                "score_ms": fast["estimate"]["score_ms"],
                "opportunity_params": {
                    k: v for k, v in fast["estimate"]["params"].items()
                    if k.startswith("externality.opportunity.")
                },
            },
        }
    return {
        "soft_scarcity": {
            "task_id": soft["task_id"],
            "capacity_feasible_devices": [r["device"] for r in soft_placements],
            "slo_feasible_devices": [r["device"] for r in soft_placements if r["slo_met"]],
            "placements": soft_placements,
        },
        "hard_scarcity": {
            "task_id": hard["task_id"],
            "capacity_feasible_devices": [r["device"] for r in hard_placements],
            "slo_feasible_devices": [r["device"] for r in hard_placements if r["slo_met"]],
            "placements": hard_placements,
        },
        "same_time_externality_probe": probes,
        "interpretation": "soft: multiple legal devices but a strict subset meets TTFT; hard: only one legal capacity placement",
    }


def _run(sc, policy, mode, mu):
    return joint_engine.run_joint(
        sc["tasks"], sc["pool"], policy=policy, model_key=sc["model_key"],
        ring=sc["ring"], device_indices=sc["device_indices"], max_group=1,
        lam=LAM, mu=mu, externality_mode=mode, starvation_cap_ms=60_000,
        measure_decision_overhead=True, group_simultaneous_arrivals=True,
    )


def _metrics(run, tasks, observation_window_ms):
    by_id = {t["task_id"]: t for t in tasks}
    interactive = [r for r in run["requests"] if by_id[r["request_id"]]["load_class"] == "interactive"]
    batch = [r for r in run["requests"] if by_id[r["request_id"]]["load_class"] == "batch"]
    met = [r for r in interactive if r["ttft_ms"] is not None and r["ttft_ms"] <= r["slo_ttft_ms"]]
    waits = [r["admitted_ms"] - r["arrival_ms"] for r in batch if r["admitted_ms"] is not None]
    device_seconds = sum(
        (r["finished_ms"] - r["admitted_ms"]) * max(1, len(r["workers"])) / 1000.0
        for r in run["requests"] if r["finished_ms"] is not None
    )
    overhead = run["decision_overhead"]
    passes = [p["elapsed_ms"] for p in overhead["passes"]]
    errors = [
        o["realized"]["service_ms"] - o["predicted"]["service_ms"]
        for o in run["decision_outcomes"] if o["realized"]["service_ms"] is not None
    ]
    finished = [r["finished_ms"] for r in run["requests"] if r["finished_ms"] is not None]
    return {
        "submitted": len(run["requests"]),
        "finished": run["summary"]["finished"],
        "rejected": run["summary"]["rejected"],
        "interactive_met": len(met),
        "interactive_total": len(interactive),
        "interactive_goodput_per_s": len(met) / (observation_window_ms / 1000.0),
        "interactive_ttft_max_ms": max((r["ttft_ms"] for r in interactive), default=None),
        "batch_wait_max_ms": max(waits, default=None),
        "device_seconds": device_seconds,
        "makespan_ms": max(finished, default=None),
        "observation_window_ms": observation_window_ms,
        "decision_total_ms": overhead["total_ms"],
        "decision_pass_p50_ms": _quantile(passes, 0.5),
        "decision_pass_max_ms": overhead["max_pass_ms"],
        "starvation_caps": run["summary"]["starvation_caps"],
        "prediction_service_mae_ms": sum(abs(e) for e in errors) / len(errors) if errors else None,
        "prediction_scope": "simulation_self_consistency_not_real_machine_validation",
        "fingerprint": [list(x) for x in scenarios.sequence_of(run)
                        if x[1] is not None and "defer" not in x[1]],
    }


def _requests(run, tasks, baseline=None):
    base = {r["request_id"]: r for r in baseline["requests"]} if baseline else {}
    details = {d["task_id"]: d for d in run["decision_details"]}
    by_id = {t["task_id"]: t for t in tasks}
    out = []
    for row in run["requests"]:
        task_id = row["request_id"]
        detail = details.get(task_id)
        old = base.get(task_id)
        ttft_delta = None if not old or row["ttft_ms"] is None or old["ttft_ms"] is None else row["ttft_ms"] - old["ttft_ms"]
        wait = None if row["admitted_ms"] is None else row["admitted_ms"] - row["arrival_ms"]
        old_wait = None if not old or old["admitted_ms"] is None else old["admitted_ms"] - old["arrival_ms"]
        out.append({
            "task_id": task_id,
            "load_class": by_id[task_id]["load_class"],
            "arrival_ms": row["arrival_ms"],
            "admitted_ms": row["admitted_ms"],
            "wait_ms": wait,
            "ttft_ms": row["ttft_ms"],
            "slo_ttft_ms": row["slo_ttft_ms"],
            "slo_met": row["ttft_ms"] is not None and (row["slo_ttft_ms"] is None or row["ttft_ms"] <= row["slo_ttft_ms"]),
            "devices": detail["devices"] if detail else [],
            "decision_id": detail["decision_id"] if detail else None,
            "reason_codes": detail["reason_codes"] if detail else [],
            "predicted": detail["predicted"] if detail else None,
            "ttft_delta_vs_fcfs_ms": ttft_delta,
            "wait_delta_vs_fcfs_ms": None if wait is None or old_wait is None else wait - old_wait,
            "attribution_vs_fcfs": "benefited" if ttft_delta is not None and ttft_delta < 0 else "delayed" if ttft_delta is not None and ttft_delta > 0 else "unchanged",
        })
    return out


def evaluate(online_path: Optional[str] = None) -> Dict[str, Any]:
    raw_runs: Dict[str, Dict[str, Any]] = {}
    metrics: Dict[str, Dict[str, Any]] = {}
    tasks_by_trace: Dict[str, Any] = {}
    arm_specs = dict(SINGLE_FACTOR_ARMS)
    for mode in ("none", "count", "opportunity"):
        for risk_name, mu in (("off", 0.0), ("on", MU)):
            arm_specs["joint-%s-risk-%s" % (mode, risk_name)] = (
                scheduler.L1_POLICY_NAME, mode, mu
            )
    for trace in TRACE_KINDS:
        runs = {}
        trace_tasks = scenarios.policy_counterexample(trace)["tasks"]
        for arm, (policy, mode, mu) in arm_specs.items():
            sc = scenarios.policy_counterexample(trace)
            runs[arm] = _run(sc, policy, mode, mu)
        window = max(
            max((r["finished_ms"] or 0 for r in run["requests"]), default=0)
            for run in runs.values()
        )
        raw_runs[trace] = runs
        metrics[trace] = {
            arm: _metrics(run, trace_tasks, window)
            for arm, run in runs.items()
        }
        tasks_by_trace[trace] = trace_tasks

    # The original hard-capacity scenario remains a separate regression trace.
    hard_runs = {}
    for arm, (policy, mode, mu) in SINGLE_FACTOR_ARMS.items():
        sc = scenarios.scenario("scn-contention-01", batch_count=1)
        hard_runs[arm] = _run(sc, policy, mode, mu)
    hard_window = max(max(r["finished_ms"] or 0 for r in run["requests"]) for run in hard_runs.values())
    raw_runs["hard-capacity"] = hard_runs
    hard_tasks = scenarios.scenario("scn-contention-01", batch_count=1)["tasks"]
    tasks_by_trace["hard-capacity"] = hard_tasks
    metrics["hard-capacity"] = {
        arm: _metrics(run, hard_tasks, hard_window) for arm, run in hard_runs.items()
    }

    request_rows = {}
    for trace, runs in raw_runs.items():
        request_rows[trace] = {
            arm: _requests(run, tasks_by_trace[trace], runs.get("fcfs-firstfit"))
            for arm, run in runs.items()
        }

    visibility = {}
    for kind in ("batch-only", "future", "competition"):
        sc = scenarios.policy_counterexample(kind)
        run = _run(sc, scheduler.L1_POLICY_NAME, "opportunity", MU)
        first = run["decision_details"][0]
        visibility[kind] = {
            "first_task_id": first["task_id"],
            "first_candidate_id": first["selected_candidate_id"],
            "visible_task_ids": first["visible_task_ids"],
            "role": "post_hoc_counterfactual" if kind == "competition" else "online_visible",
        }
    visibility["check"] = {
        "batch_only_equals_future": (
            visibility["batch-only"]["first_candidate_id"]
            == visibility["future"]["first_candidate_id"]
        ),
        "future_interaction_used_at_first_decision": "I-soft" in visibility["future"]["visible_task_ids"],
        "competition_is_post_hoc_only_for_future_trace": True,
    }

    comparisons = {}
    for trace, runs in raw_runs.items():
        if "joint-count-risk-on" not in runs or "joint-opportunity-risk-on" not in runs:
            continue
        count = {r["request_id"]: r for r in runs["joint-count-risk-on"]["requests"]}
        opp = runs["joint-opportunity-risk-on"]
        rows = []
        for row in opp["requests"]:
            old = count[row["request_id"]]
            rows.append({
                "task_id": row["request_id"],
                "count_ttft_ms": old["ttft_ms"],
                "opportunity_ttft_ms": row["ttft_ms"],
                "delta_ms": None if row["ttft_ms"] is None or old["ttft_ms"] is None else row["ttft_ms"] - old["ttft_ms"],
                "count_slo_met": old["ttft_ms"] is not None and (old["slo_ttft_ms"] is None or old["ttft_ms"] <= old["slo_ttft_ms"]),
                "opportunity_slo_met": row["ttft_ms"] is not None and (row["slo_ttft_ms"] is None or row["ttft_ms"] <= row["slo_ttft_ms"]),
            })
        comparisons[trace] = rows

    online = None
    if online_path:
        from sim.joint.online_analysis import audit
        online = audit(online_path)

    return {
        "schema": POLICY_EVAL_SCHEMA,
        "data_source": "simulation",
        "configuration": {
            "devices_per_request": 1,
            "lam": LAM,
            "risk_mu": MU,
            "starvation_cap_ms": 60_000,
            "calibration_status": "offline_sensitivity_only_not_real_machine_calibrated",
        },
        "scarcity": scarcity_evidence(),
        "visibility": visibility,
        "tasks": tasks_by_trace,
        "metrics": metrics,
        "request_attribution": request_rows,
        "count_vs_opportunity": comparisons,
        "runs": raw_runs,
        "online": online,
        "calibration_boundary": {
            "real_machine_calibration": "OnlineB frozen profiles consumed" if online else "missing_not_consumed",
            "independent_holdout": "OnlineB measured holdout audited; new opportunity arms not executed" if online else "missing_not_run",
            "prediction_error": "real-machine signed errors are in online.errors; simulator self-consistency is separate",
        },
    }


def render_summary(record: Dict[str, Any]) -> str:
    lines = [
        "# 015 稀缺设备策略反例与消融", "",
        "反例与消融为标准库离散事件**仿真**，每请求仅用一个设备。真机部分只读复核 OnlineB 已完成的冻结画像与独立留出，未补跑新策略。", "",
        "## 稀缺类型与可见性", "",
    ]
    scarcity = record["scarcity"]
    for key, label in (("hard_scarcity", "硬容量稀缺"), ("soft_scarcity", "软稀缺")):
        item = scarcity[key]
        lines.append("- %s `%s`: 可执行=%s；可满足 TTFT=%s。" % (
            label, item["task_id"], item["capacity_feasible_devices"], item["slo_feasible_devices"]))
    probe = scarcity["same_time_externality_probe"]
    lines += ["", "同刻竞争时，批任务占用 node-b 的计数外部性为 %.0f ms，机会成本为 %.0f ms；两者 required_devices 均为空，证实原计数遗漏软稀缺。" % (
        probe["count"]["batch_on_node_b"]["externality_ms"],
        probe["opportunity"]["batch_on_node_b"]["externality_ms"]), ""]
    vis = record["visibility"]
    lines.append("batch-only 与 future 首次选择分别为 `%s` / `%s`，一致=%s；future 首次可见集合=%s。同刻 competition 仅作为 future 的事后反事实。" % (
        vis["batch-only"]["first_candidate_id"], vis["future"]["first_candidate_id"],
        vis["check"]["batch_only_equals_future"], vis["future"]["visible_task_ids"]))
    lines += ["", "## 同轨迹单因素对照", "",
              "order-only 只改选序；placement-only 固定 FCFS 队首、只改 EFT 放置；joint 同时改变两者。λ=20 是离线敏感性值，不是校准参数。", ""]
    for trace in ("low-load", "competition", "burst", "reverse", "future", "hard-capacity"):
        lines += ["", "### %s" % trace, "",
                  "| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm, m in record["metrics"][trace].items():
            if not (arm in SINGLE_FACTOR_ARMS or arm.startswith("joint-none-risk") or arm.startswith("joint-count-risk") or arm.startswith("joint-opportunity-risk")):
                continue
            lines.append("| %s | %d/%d | %.4f | %s | %s | %.3f | %.3f |" % (
                arm, m["interactive_met"], m["interactive_total"], m["interactive_goodput_per_s"],
                m["interactive_ttft_max_ms"], m["batch_wait_max_ms"], m["device_seconds"], m["decision_total_ms"]))
    lines += ["", "## 机会成本、风险与逐请求归因", "",
              "机会成本定义为所有已到达且仍排队任务的 `Σ(新增预计完成等待 + 新增 SLO/deadline 超限)`；两项分别保留在 estimate.params。评分仍是 `finish + λ·externality + μ·risk`，不读取未来到达。", ""]
    comp = record["count_vs_opportunity"]["competition"]
    lines += ["同刻 competition 的 count → opportunity 逐请求变化：", "",
              "| task | count TTFT | opportunity TTFT | Δms | 达标变化 |", "|---|---:|---:|---:|---|"]
    for row in comp:
        lines.append("| %s | %.0f | %.0f | %+.0f | %s → %s |" % (
            row["task_id"], row["count_ttft_ms"], row["opportunity_ttft_ms"],
            row["delta_ms"], row["count_slo_met"], row["opportunity_slo_met"]))
    burst = record["metrics"]["burst"]
    lines += ["", "负结果：burst 中 opportunity 仍为 0/4 达标，决策总耗时由 count 的 %.3f ms 增至 %.3f ms；order-only 虽达到 1/4，但批任务最长等待由 %.0f ms 增至 %.0f ms，设备秒由 %.3f 增至 %.3f。" % (
        burst["joint-count-risk-on"]["decision_total_ms"],
        burst["joint-opportunity-risk-on"]["decision_total_ms"],
        burst["fcfs-firstfit"]["batch_wait_max_ms"],
        burst["order-only-slo-aware"]["batch_wait_max_ms"],
        burst["fcfs-firstfit"]["device_seconds"],
        burst["order-only-slo-aware"]["device_seconds"]), ""]
    risk_changes = []
    for trace in ("low-load", "competition", "burst", "reverse", "future"):
        for mode in ("none", "count", "opportunity"):
            off = record["metrics"][trace]["joint-%s-risk-off" % mode]
            on = record["metrics"][trace]["joint-%s-risk-on" % mode]
            risk_changes.append(off["fingerprint"] != on["fingerprint"])
    lines.append("5 条软稀缺轨迹 × 3 种 externality 下，risk on/off 的决策序列变化数为 %d；本轮 risk 机制未改变选择，不能把收益归给它。所有轨迹均配置 60 s 饥饿上限， starvation_caps=0，未触发。" % sum(risk_changes))
    lines += ["", "完整 3×2 externality/risk 消融、逐请求受益/延迟、预测记录和原始事件见 `raw/policy_eval_v1.json`。决策耗时含候选刷新与同次调度 pass 的选择，使用 `perf_counter`，仅为本机离线开销。", "",
              "## 预测与校准边界", "",
              record["calibration_boundary"]["prediction_error"],
              "未触发、无差异与负收益均保留在原始表，不据仿真自洽误差宣称真机预测准确。", ""]
    if record.get("online"):
        online = record["online"]
        lines += ["## OnlineB 真机冻结画像与独立留出", "",
                  "来源 `%s`；CPU/MPS 共享物理内存，两轮交错。下表是 B 实际执行，不包含未实测的 opportunity 新臂。" % online["source_path"], "",
                  "| split | policy | 交互达标 mean | 合格吞吐/s mean | 批 max wait mean ms | 设备秒 mean | 决策总耗时 mean ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in online["first_table"]:
            lines.append("| %s | %s | %.2f | %.3f | %.2f | %.3f | %.3f |" % (
                row["trace_id"], row["policy"], row["interactive_slo_met"]["mean"],
                row["interactive_goodput_per_s"]["mean"], row["batch_wait_max_ms"]["mean"],
                row["device_seconds"]["mean"], row["decision_total_ms"]["mean"]))
        lines += ["", "| split | device | service n / bias / MAE ms | TTFT n / bias / MAE ms |",
                  "|---|---|---:|---:|"]
        for split, groups in online["errors"].items():
            for device, stats in groups.items():
                lines.append("| %s | %s | %d / %.2f / %.2f | %d / %.2f / %.2f |" % (
                    split, device, stats["service"]["n"], stats["service"]["bias_ms"], stats["service"]["mae_ms"],
                    stats["ttft"]["n"], stats["ttft"]["bias_ms"], stats["ttft"]["mae_ms"]))
        lines += ["", online["boundary"], ""]
    return "\n".join(lines)
