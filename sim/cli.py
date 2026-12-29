"""Command-line entry for the E7 discrete-event simulator (010-e7-simulator).

Subcommands::

    python3 -m sim.cli calibrate [--repo-root DIR] [--out PATH]
    python3 -m sim.cli run --trace TRACE [--calibration PATH] [--workers SPECS] ...
    python3 -m sim.cli validate [--repo-root DIR] [--out PATH]
    python3 -m sim.cli sweep [--repo-root DIR] [--out PATH]
    python3 -m sim.cli report [--repo-root DIR] [--out-dir DIR]
    python3 -m sim.cli joint-run [--scenario NAME] [--policy P] [--reverse] ...
    python3 -m sim.cli joint-offline [--scenario NAME] [--reverse] ...
    python3 -m sim.cli joint-sweep [--repo-root DIR]
    python3 -m sim.cli joint-replay [--policy P] [--reverse] ...
    python3 -m sim.cli joint-replay-e2
    python3 -m sim.cli joint-report [--repo-root DIR]

``calibrate`` reads local measured raw (005/006/008/009, git-ignored under
``reports/*/raw/``) and writes ``raw/sim_calibration.json`` (schema
``e7-calibration-v0``).  Missing raw files are recorded under ``skipped`` and
never fail the run.

``run`` executes the discrete-event engine on a bench trace and writes
``bench-event-v1`` events + a bench report tagged
``data_source=simulator:e7-discrete-event`` (FR-1002).

``validate`` compares the simulator against the measured 005 three arms and
009 single domain and writes ``raw/sim_validation.json`` (schema
``e7-validation-v0``, FR-1003).

``sweep`` runs the 5-axis policy-space grid + policy table and writes
``raw/sim_sweep.json`` (schema ``e7-sweep-v0``, FR-1004).

``report`` reads the three raw files and renders ``summary.md`` (6 sections)
``cmd.txt`` under ``reports/010-e7-simulator/`` (FR-1005).  Missing raw
files render as ``skipped`` and never fail the run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from experiments.bench.report import build_artifacts, write_report
from experiments.bench.schema import write_events
from experiments.bench.trace_gen import load_trace
from sim import SIM_DATA_SOURCE
from sim.calibrate import calibrate, write_calibration
from sim.config import SimConfig, parse_worker_specs
from sim.engine import simulate_with_metrics
from sim.report import write_report as write_sim_report
from sim.sweep import AXES, sweep, write_sweep
from sim.validate import validate, write_validation

DEFAULT_RUN_WORKERS = "mac-mps:8192,laptop-4060:6485"


def _repo_root_default() -> str:
    # sim/cli.py -> parents[1] is the repository root
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cmd_calibrate(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    out_path = args.out or os.path.join(
        repo_root, "reports/010-e7-simulator/raw/sim_calibration.json"
    )
    doc = calibrate(repo_root)
    write_calibration(doc, out_path)

    profiles = doc.get("profiles") or {}
    print(
        "calibrate: schema=%s profiles=%d skipped=%d warnings=%d"
        % (
            doc.get("schema"),
            len(profiles),
            len(doc.get("skipped") or []),
            len(doc.get("warnings") or []),
        )
    )
    for name in sorted(profiles):
        p = profiles[name]
        print(
            "  profile %-12s fit=%-19s n=%d intercept_ms=%s ms_per_token=%s "
            "decode_ms_per_step=%s"
            % (
                name,
                p.get("fit"),
                p.get("n", 0),
                p.get("intercept_ms"),
                p.get("ms_per_token"),
                p.get("decode_ms_per_step"),
            )
        )
    ring = doc.get("ring")
    if ring:
        print(
            "  ring: layers=%s wire_bptpl=%s bw_kBps=%s prefill_compute_ms=%s"
            % (
                ring.get("layers"),
                ring.get("wire_bytes_per_token_per_layer"),
                ring.get("effective_bandwidth_kbytes_per_s"),
                ring.get("prefill_compute_ms"),
            )
        )
    else:
        print("  ring: missing (see skipped)")
    cap = doc.get("capacity") or {}
    print(
        "  capacity: bytes_per_token=%s reserve_mb=%s"
        % (cap.get("bytes_per_token"), cap.get("reserve_mb"))
    )
    for item in doc.get("skipped") or []:
        print("  skipped %s: %s" % (item.get("item"), item.get("reason")))
    for warning in doc.get("warnings") or []:
        print("  warning: %s" % warning)
    print("wrote %s" % out_path)
    return 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit(repo_root: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return proc.stdout.strip() or "unknown"


def _display_path(path: str, repo_root: str) -> str:
    abs_path = os.path.abspath(path)
    rel = os.path.relpath(abs_path, repo_root)
    if rel.startswith(".."):
        return abs_path
    return rel


def _cmd_run(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    calibration_path = args.calibration or os.path.join(
        repo_root, "reports/010-e7-simulator/raw/sim_calibration.json"
    )
    if not os.path.isfile(calibration_path):
        print(
            "run: calibration not found: %s (run `python3 -m sim.cli calibrate` first)"
            % calibration_path,
            file=sys.stderr,
        )
        return 1
    trace_path = os.path.abspath(args.trace)
    if not os.path.isfile(trace_path):
        print("run: trace not found: %s" % trace_path, file=sys.stderr)
        return 1
    try:
        with open(calibration_path, "r", encoding="utf-8") as fh:
            calibration = json.load(fh)
        trace = load_trace(trace_path)
        workers = parse_worker_specs(args.workers or DEFAULT_RUN_WORKERS)
        config = SimConfig(
            workers=workers,
            dispatch_mode=args.dispatch,
            policy=args.policy,
            slots_per_worker=args.slots_per_worker,
            ring_k=args.ring_k,
            bandwidth_kbytes_per_s=args.bandwidth_kbytes_per_s,
        )
        config.validate()
        result = simulate_with_metrics(trace, config, calibration)
    except ValueError as exc:
        print("run: error: %s" % exc, file=sys.stderr)
        return 2

    out_dir = args.out_dir or os.path.join(repo_root, "reports/010-e7-simulator/raw")
    out_events = args.out_events or os.path.join(out_dir, "sim_run_events.jsonl")
    out_report = args.out_report or os.path.join(out_dir, "sim_run_report.json")
    for path in (out_events, out_report):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    write_events(out_events, result["events"])

    meta: Dict[str, Any] = {
        "generated_at": _utc_now(),
        "commit": _git_commit(repo_root),
        "command": command,
        "data_source": SIM_DATA_SOURCE,
        "sim_config": config.to_dict(),
    }
    artifacts = build_artifacts([trace_path, calibration_path])
    for art, raw_path in zip(artifacts, (trace_path, calibration_path)):
        art["path"] = _display_path(raw_path, repo_root)
    write_report(
        result["metrics"],
        meta=meta,
        artifacts=artifacts,
        out_json=out_report,
    )

    metrics = result["metrics"]
    summary = result["summary"]
    print(
        "run: dispatch=%s policy=%s slots=%d requests=%d finished=%d rejected=%d "
        "cp1=%d ring=%d"
        % (
            config.dispatch_mode,
            config.policy,
            config.slots_per_worker,
            summary["total"],
            summary["finished"],
            summary["rejected"],
            summary["cp1_admitted"],
            summary["ring_admitted"],
        )
    )
    print(
        "  metrics: window_ms=%s goodput_per_s=%s slo_met=%s slo_violated=%s "
        "ttft_p50=%s ttft_p99=%s tpot_p50=%s"
        % (
            metrics["window_ms"],
            metrics["throughput"]["goodput_per_s"],
            metrics["throughput"]["slo_met"],
            metrics["throughput"]["slo_violated"],
            metrics["latency"]["ttft_ms"]["p50"],
            metrics["latency"]["ttft_ms"]["p99"],
            metrics["latency"]["tpot_ms"]["p50"],
        )
    )
    for warning in result["warnings"]:
        print("  warning: %s" % warning)
    print("wrote %s" % out_events)
    print("wrote %s" % out_report)
    return 0


def _joint_out_default(repo_root: str, filename: str) -> str:
    return os.path.join(repo_root, "reports/015-round2/raw", filename)


def _cmd_joint_run(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import joint_engine, scenarios

    try:
        sc = scenarios.scenario(
            args.scenario,
            reverse_arrivals=args.reverse,
            batch_count=args.batch_count,
        )
        result = joint_engine.run_joint(
            sc["tasks"],
            sc["pool"],
            policy=args.policy,
            model_key=sc["model_key"],
            ring=sc["ring"],
            slots_per_worker=args.slots_per_worker,
            max_group=args.max_group,
            lam=args.lam,
            mu=args.mu,
            device_indices=sc["device_indices"],
            starvation_cap_ms=args.starvation_cap_ms,
            defer_horizon_ms=args.defer_horizon_ms,
            periodic_replan_ms=args.periodic_replan_ms,
        )
    except Exception as exc:  # JointSchemaError and engine ValueErrors
        print("joint-run: error: %s" % exc, file=sys.stderr)
        return 2

    out_path = args.out or _joint_out_default(
        repo_root,
        "joint_run_%s_%s_%s.json"
        % (sc["name"], args.policy, sc["variant"]),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    record = {
        "meta": {
            "generated_at": _utc_now(),
            "commit": _git_commit(repo_root),
            "command": command,
        },
        "scenario": {
            "name": sc["name"],
            "variant": sc["variant"],
            "batch_count": sc["batch_count"],
        },
        "run": result,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")

    summary = result["summary"]
    print(
        "joint-run: scenario=%s/%s policy=%s tasks=%d finished=%d rejected=%d "
        "cp1=%d ring=%d decisions=%d defers=%d starvation_caps=%d"
        % (
            sc["name"],
            sc["variant"],
            args.policy,
            summary["total"],
            summary["finished"],
            summary["rejected"],
            summary["cp1_admitted"],
            summary["ring_admitted"],
            summary["decisions"],
            summary["defers"],
            summary["starvation_caps"],
        )
    )
    for warning in result["warnings"]:
        print("  warning: %s" % warning)
    print("wrote %s" % out_path)
    return 0


def _cmd_joint_policy_online_audit(args: argparse.Namespace, command: str) -> int:
    from sim.joint.policy_online_analysis import audit
    try:
        with open(args.online_raw, "r", encoding="utf-8") as fh:
            real = json.load(fh)
        with open(args.original_raw, "r", encoding="utf-8") as fh:
            original = json.load(fh)
        with open(args.freeze, "r", encoding="utf-8") as fh:
            freeze = json.load(fh)
        result = audit(real, freeze, original)
    except Exception as exc:
        print("joint-policy-online-audit: error: %s" % exc, file=sys.stderr)
        return 2
    result["command"] = command
    result["source_online_raw"] = args.online_raw
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    print(
        "joint-policy-online-audit: verdict=%s runs=%d errors=%d"
        % (result["verdict"], len(result["runs"]), len(result["validation_errors"]))
    )
    print("wrote %s" % args.out)
    return 0 if result["verdict"] == "recomputed-pass" else 1


def _cmd_joint_policy_freeze(args: argparse.Namespace, command: str) -> int:
    from sim.joint import online_calibration
    try:
        with open(args.online_raw, "r", encoding="utf-8") as fh:
            online = json.load(fh)
        calibration = online_calibration.calibration_input(online)
        frozen = online_calibration.select(calibration)
    except Exception as exc:
        print("joint-policy-freeze: error: %s" % exc, file=sys.stderr)
        return 2
    calibration["command"] = command
    frozen["command"] = command
    frozen["source_online_raw"] = args.online_raw
    frozen["frozen_at_utc"] = _utc_now()
    for path, record in ((args.out_calibration, calibration), (args.out, frozen)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
    print(
        "joint-policy-freeze: mode=%s lam=%g mu=%g calibration_slo=%d/%d"
        % (
            frozen["frozen_for_real_execution"]["externality_mode"],
            frozen["frozen_for_real_execution"]["lam"],
            frozen["frozen_for_real_execution"]["mu"],
            frozen["selected"]["interactive_slo_met"],
            frozen["selected"]["interactive_slo_total"],
        )
    )
    print("wrote %s" % args.out_calibration)
    print("wrote %s" % args.out)
    return 0


def _cmd_joint_policy_eval(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import policy_eval
    try:
        record = policy_eval.evaluate(online_path=args.online_raw)
    except Exception as exc:
        print("joint-policy-eval: error: %s" % exc, file=sys.stderr)
        return 2
    out_path = args.out or os.path.join(
        repo_root, "reports/015-policy/raw/policy_eval_v1.json"
    )
    summary_path = args.summary or os.path.join(
        repo_root, "reports/015-policy/summary.md"
    )
    for path in (out_path, summary_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wrapped = {
        "meta": {
            "generated_at": _utc_now(),
            "commit": _git_commit(repo_root),
            "command": command,
        },
        "record": record,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(wrapped, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(policy_eval.render_summary(record))
    print(
        "joint-policy-eval: traces=%d arms=%d online=%s"
        % (len(record["metrics"]), len(record["metrics"]["competition"]),
           "audited" if record.get("online") else "missing")
    )
    print("wrote %s" % out_path)
    print("wrote %s" % summary_path)
    return 0


def _cmd_joint_offline(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import offline, scenarios

    try:
        sc = scenarios.scenario(
            args.scenario,
            reverse_arrivals=args.reverse,
            batch_count=args.batch_count,
        )
        matrix = scenarios.service_matrix(sc["tasks"], sc["pool"], sc["model_key"])
        record_opt = offline.optimum(
            [t["task_id"] for t in sc["tasks"]],
            matrix,
            arrival_ms={t["task_id"]: int(t["arrival_ms"]) for t in sc["tasks"]},
            max_tasks=args.max_tasks,
            max_devices=args.max_devices,
        )
    except Exception as exc:
        print("joint-offline: error: %s" % exc, file=sys.stderr)
        return 2

    out_path = args.out or _joint_out_default(
        repo_root,
        "joint_offline_%s_%s.json" % (sc["name"], sc["variant"]),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    record = {
        "meta": {
            "generated_at": _utc_now(),
            "commit": _git_commit(repo_root),
            "command": command,
        },
        "scenario": {
            "name": sc["name"],
            "variant": sc["variant"],
            "batch_count": sc["batch_count"],
        },
        "service_matrix": matrix,
        "optimum": record_opt,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")

    print(
        "joint-offline: scenario=%s/%s tasks=%d objective_ms=%s rejected=%s"
        % (
            sc["name"],
            sc["variant"],
            len(matrix),
            record_opt["objective_ms"],
            record_opt["rejected"],
        )
    )
    print("wrote %s" % out_path)
    return 0


def _cmd_joint_sweep(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import sweep

    try:
        record = {
            "meta": {
                "generated_at": _utc_now(),
                "commit": _git_commit(repo_root),
                "command": command,
            },
            "sweep": sweep.sweep(),
            "flexible": sweep.sweep(scenario_name="scn-flexible-02", batch_counts=(1, 2)),
        }
    except Exception as exc:
        print("joint-sweep: error: %s" % exc, file=sys.stderr)
        return 2
    out_path = args.out or _joint_out_default(repo_root, "joint_sweep_v1.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    gates = record["sweep"]["divergence_gate"]
    print(
        "joint-sweep: cells=%d gate_pass=%d/%d flips=%d"
        % (
            len(record["sweep"]["cells"]),
            sum(1 for g in gates.values() if g["pass"]),
            len(gates),
            len(record["sweep"]["ranking_flips"]),
        )
    )
    print("wrote %s" % out_path)

    try:
        abl_record = {
            "meta": {
                "generated_at": _utc_now(),
                "commit": _git_commit(repo_root),
                "command": command,
            },
            "ablations": sweep.ablations(),
        }
    except Exception as exc:
        print("joint-sweep: ablation error: %s" % exc, file=sys.stderr)
        return 2
    abl_path = args.out_ablations or _joint_out_default(
        repo_root, "joint_ablation_v1.json"
    )
    with open(abl_path, "w", encoding="utf-8") as fh:
        json.dump(abl_record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    print("wrote %s" % abl_path)
    return 0


def _cmd_joint_replay(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import joint_engine, replay, scenarios

    try:
        sc = scenarios.scenario(
            reverse_arrivals=args.reverse, batch_count=args.batch_count
        )
        run = joint_engine.run_joint(
            sc["tasks"], sc["pool"], policy=args.policy,
            model_key=sc["model_key"], ring=sc["ring"],
            device_indices=sc["device_indices"],
        )
        record = {
            "meta": {
                "generated_at": _utc_now(),
                "commit": _git_commit(repo_root),
                "command": command,
            },
            "replay": replay.replay_run(
                run,
                tasks_by_id={t["task_id"]: t for t in sc["tasks"]},
                pool=sc["pool"],
                model_key=sc["model_key"],
                ring=sc["ring"],
            ),
        }
    except Exception as exc:
        print("joint-replay: error: %s" % exc, file=sys.stderr)
        return 2
    out_path = args.out or _joint_out_default(
        repo_root, "joint_replay_%s_%s.json"
        % (args.policy, sc["variant"])
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    feas = record["replay"]["attribution"]["feasibility"]
    print(
        "joint-replay: policy=%s outcomes=%d rejects=%d coop_fit=%d defers=%d"
        % (
            args.policy,
            len(record["replay"]["outcomes"]),
            feas["static_rejects"],
            feas["static_rejects_with_cooperative_fit"],
            feas["deferred_admissions"],
        )
    )
    print("wrote %s" % out_path)
    return 0


def _cmd_joint_replay_e2(args: argparse.Namespace, command: str) -> int:
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import replay

    record = {
        "meta": {
            "generated_at": _utc_now(),
            "commit": _git_commit(repo_root),
            "command": command,
        },
        "replay": replay.replay_e2(repo_root),
    }
    out_path = args.out or _joint_out_default(repo_root, "joint_replay_e2.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    arms = record["replay"]["arms"]
    print(
        "joint-replay-e2: "
        + " ".join(
            "%s=%s(bias=%s)" % (a, e["status"], _fmt(e.get("prefill_bias_ms")))
            for a, e in sorted(arms.items())
        )
    )
    print("wrote %s" % out_path)
    return 0


def _cmd_joint_report(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    from sim.joint import reporting

    paths = reporting.write_summary(repo_root)
    print("joint-report: summary=%s cmd=%s" % (paths["summary"], paths["cmd"]))
    return 0


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return ("%." + str(digits) + "f") % value
    return str(value)


_VALIDATE_LABELS = (
    ("window_ms", "window_ms"),
    ("throughput.goodput_per_s", "goodput/s"),
    ("latency.ttft_ms.p50", "ttft_p50"),
    ("latency.tpot_ms.p50", "tpot_p50"),
    ("counts.finished", "finished"),
)


def _cmd_validate(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    out_path = args.out or os.path.join(
        repo_root, "reports/010-e7-simulator/raw/sim_validation.json"
    )
    doc = validate(repo_root)
    write_validation(doc, out_path)

    arms = doc.get("arms") or {}
    print(
        "validate: schema=%s arms=%d skipped=%d"
        % (
            doc.get("schema"),
            len(arms),
            len(doc.get("skipped") or []),
        )
    )
    for name in sorted(arms):
        arm = arms[name]
        errors = arm.get("errors") or {}
        parts = []
        for field_name, label in _VALIDATE_LABELS:
            entry = errors.get(field_name) or {}
            parts.append(
                "%s %s vs %s (rel %s%%)"
                % (
                    label,
                    _fmt(entry.get("sim"), 2),
                    _fmt(entry.get("measured"), 2),
                    _fmt(entry.get("rel_err_pct"), 1),
                )
            )
        print(
            "  arm %-12s self_consistency=%s"
            % (name, "true" if arm.get("self_consistency") else "false")
        )
        print("    " + " | ".join(parts))
        per = arm.get("per_request") or []
        ttft_abs = [
            abs(item["ttft_err"]["signed_err"])
            for item in per
            if item["ttft_err"].get("signed_err") is not None
        ]
        tpot_abs = [
            abs(item["tpot_err"]["signed_err"])
            for item in per
            if item["tpot_err"].get("signed_err") is not None
        ]
        if ttft_abs:
            print(
                "    per-request TTFT abs_err: max=%s mean=%s n=%d; "
                "TPOT abs_err: max=%s mean=%s n=%d"
                % (
                    _fmt(max(ttft_abs), 1),
                    _fmt(sum(ttft_abs) / len(ttft_abs), 1),
                    len(ttft_abs),
                    _fmt(max(tpot_abs), 1) if tpot_abs else "n/a",
                    (_fmt(sum(tpot_abs) / len(tpot_abs), 1) if tpot_abs else "n/a"),
                    len(tpot_abs),
                )
            )
    for item in doc.get("skipped") or []:
        print("  skipped %s: %s" % (item.get("item"), item.get("reason")))
    print("wrote %s" % out_path)
    return 0


def _cmd_sweep(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    out_path = args.out or os.path.join(
        repo_root, "reports/010-e7-simulator/raw/sim_sweep.json"
    )
    doc = sweep(repo_root)
    write_sweep(doc, out_path)

    points = doc.get("points") or []
    policy_table = doc.get("policy_table") or []
    print(
        "sweep: schema=%s points=%d policy_table=%d skipped=%d"
        % (
            doc.get("schema"),
            len(points),
            len(policy_table),
            len(doc.get("skipped") or []),
        )
    )
    counts: Dict[str, int] = {}
    for point in points:
        counts[point["axis"]] = counts.get(point["axis"], 0) + 1
    if counts:
        print(
            "  points per axis: "
            + ", ".join(
                "%s=%d" % (name, counts[name])
                for name, _ in AXES
                if name in counts
            )
        )
    base = doc.get("base") or {}
    if base:
        print(
            "  base: workers=%s profile=%s bw=%s long_ratio=%s slots=%s "
            "policy=%s dispatch=%s trace_sha256=%s"
            % (
                base.get("workers"),
                base.get("profile"),
                base.get("bandwidth_kbytes_per_s"),
                base.get("long_ratio"),
                base.get("slots_per_worker"),
                base.get("policy"),
                base.get("dispatch"),
                doc.get("trace_sha256"),
            )
        )
    for row in policy_table:
        metrics = row.get("metrics") or {}
        print(
            "  policy %-16s dispatch %-8s goodput=%s slo_met=%s ttft_p50=%s "
            "ttft_p99=%s tpot_p50=%s completed=%s window_ms=%s"
            % (
                row.get("policy"),
                row.get("dispatch"),
                _fmt(metrics.get("goodput_per_s"), 4),
                _fmt(metrics.get("slo_met")),
                _fmt(metrics.get("ttft_p50_ms"), 1),
                _fmt(metrics.get("ttft_p99_ms"), 1),
                _fmt(metrics.get("tpot_p50_ms"), 1),
                _fmt(metrics.get("completed")),
                _fmt(metrics.get("window_ms"), 1),
            )
        )
    for item in doc.get("skipped") or []:
        print("  skipped %s: %s" % (item.get("item"), item.get("reason")))
    print("wrote %s" % out_path)
    return 0


def _cmd_report(args: argparse.Namespace, command: str) -> int:
    del command
    repo_root = os.path.abspath(args.repo_root or _repo_root_default())
    out_dir = args.out_dir or os.path.join(
        repo_root, "reports/010-e7-simulator"
    )
    result = write_sim_report(repo_root, out_dir=out_dir)

    present = result.get("present") or {}
    flags = []
    missing = []
    for key in ("calibration", "validation", "sweep"):
        if present.get(key):
            flags.append("%s=yes" % key)
        else:
            flags.append("%s=skipped" % key)
            missing.append(key)
    print(
        "report: %s raw=%d/3"
        % (" ".join(flags), 3 - len(missing))
    )
    for key in missing:
        print("  skipped %s: raw not found" % key)
    print("wrote %s" % result["summary"])
    print("wrote %s" % result["cmd"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m sim.cli",
        description=(
            "E7 discrete-event scheduler simulator (010-e7-simulator); "
            "outputs are model-level and tagged simulator:e7-discrete-event"
        ),
    )
    sub = parser.add_subparsers(dest="subcommand")

    cal = sub.add_parser(
        "calibrate",
        help=(
            "derive calibration parameters from measured 005/006/008/009 raw "
            "(FR-1001) -> e7-calibration-v0"
        ),
    )
    cal.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    cal.add_argument(
        "--out",
        default=None,
        help="output JSON path (default: <repo>/reports/010-e7-simulator/raw/sim_calibration.json)",
    )
    cal.set_defaults(func=_cmd_calibrate)

    run = sub.add_parser(
        "run",
        help=(
            "run the discrete-event engine on a bench trace (FR-1002) -> "
            "bench-event-v1 events + bench report"
        ),
    )
    run.add_argument("--trace", required=True, help="bench trace JSONL path")
    run.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    run.add_argument(
        "--calibration",
        default=None,
        help=(
            "calibration JSON path (default: "
            "<repo>/reports/010-e7-simulator/raw/sim_calibration.json)"
        ),
    )
    run.add_argument(
        "--workers",
        default=None,
        help=(
            "worker specs profile:capacity_mb[:reserve_mb[:speed_scale]],... "
            "(default: %s)" % DEFAULT_RUN_WORKERS
        ),
    )
    run.add_argument(
        "--dispatch",
        choices=("cp1", "ring", "adaptive"),
        default="adaptive",
        help="dispatch mode (default: adaptive)",
    )
    run.add_argument(
        "--policy",
        choices=("fcfs", "capacity-greedy", "slo-aware"),
        default="fcfs",
        help="scheduling policy (default: fcfs)",
    )
    run.add_argument(
        "--slots-per-worker",
        type=int,
        default=1,
        help="concurrent request slots per worker (default: 1)",
    )
    run.add_argument(
        "--ring-k",
        type=int,
        default=None,
        help="ring fan-out in domains (default: all workers)",
    )
    run.add_argument(
        "--bandwidth-kbytes-per-s",
        type=float,
        default=None,
        help=(
            "ring bandwidth in kB/s = 10^3 B/s (default: calibration "
            "ring.effective_bandwidth_kbytes_per_s)"
        ),
    )
    run.add_argument(
        "--out-dir",
        default=None,
        help=(
            "output directory (default: "
            "<repo>/reports/010-e7-simulator/raw)"
        ),
    )
    run.add_argument(
        "--out-events",
        default=None,
        help="events JSONL path (default: <out-dir>/sim_run_events.jsonl)",
    )
    run.add_argument(
        "--out-report",
        default=None,
        help="report JSON path (default: <out-dir>/sim_run_report.json)",
    )
    run.set_defaults(func=_cmd_run)

    val = sub.add_parser(
        "validate",
        help=(
            "compare simulator vs measured 005 three arms + 009 single "
            "(FR-1003) -> e7-validation-v0"
        ),
    )
    val.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    val.add_argument(
        "--out",
        default=None,
        help=(
            "output JSON path (default: "
            "<repo>/reports/010-e7-simulator/raw/sim_validation.json)"
        ),
    )
    val.set_defaults(func=_cmd_validate)

    sw = sub.add_parser(
        "sweep",
        help=(
            "5-axis policy-space sweep x 3 dispatch + policy table "
            "(FR-1004) -> e7-sweep-v0"
        ),
    )
    sw.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    sw.add_argument(
        "--out",
        default=None,
        help=(
            "output JSON path (default: "
            "<repo>/reports/010-e7-simulator/raw/sim_sweep.json)"
        ),
    )
    sw.set_defaults(func=_cmd_sweep)

    rep = sub.add_parser(
        "report",
        help=(
            "render summary.md (6 sections) + cmd.txt from simulator raw "
            "(FR-1005)"
        ),
    )
    rep.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of sim/)",
    )
    rep.add_argument(
        "--out-dir",
        default=None,
        help=(
            "output directory (default: "
            "<repo>/reports/010-e7-simulator)"
        ),
    )
    rep.set_defaults(func=_cmd_report)

    jr = sub.add_parser(
        "joint-run",
        help=(
            "run the 015 joint scheduler on a named scenario (FR-1504) -> "
            "joint run record with per-request decision log"
        ),
    )
    jr.add_argument(
        "--scenario", default="scn-contention-01",
        help="scenario name (default: scn-contention-01)",
    )
    jr.add_argument(
        "--policy", default="l1-joint",
        help="joint policy (9 L0 baselines or l1-joint)",
    )
    jr.add_argument(
        "--reverse", action="store_true",
        help="use the reverse-arrival variant of the scenario",
    )
    jr.add_argument(
        "--batch-count", type=int, default=1,
        help="number of batch tasks in the scenario mix (default: 1)",
    )
    jr.add_argument("--slots-per-worker", type=int, default=1)
    jr.add_argument("--max-group", type=int, default=3)
    jr.add_argument("--lam", type=float, default=1.0)
    jr.add_argument("--mu", type=float, default=0.5)
    jr.add_argument("--starvation-cap-ms", type=int, default=60000)
    jr.add_argument("--defer-horizon-ms", type=int, default=250)
    jr.add_argument("--periodic-replan-ms", type=int, default=None)
    jr.add_argument("--repo-root", default=None, help="repository root")
    jr.add_argument(
        "--out", default=None,
        help="output JSON path (default: <repo>/reports/015-round2/raw/...)",
    )
    jr.set_defaults(func=_cmd_joint_run)

    jpa = sub.add_parser(
        "joint-policy-online-audit",
        help="independently recompute OnlineB frozen policy calibration and new holdout",
    )
    jpa.add_argument("--online-raw", required=True)
    jpa.add_argument("--original-raw", required=True)
    jpa.add_argument("--freeze", required=True)
    jpa.add_argument("--out", required=True)
    jpa.set_defaults(func=_cmd_joint_policy_online_audit)

    jpf = sub.add_parser(
        "joint-policy-freeze",
        help="select lambda using only OnlineB frozen profiles and calibration trace",
    )
    jpf.add_argument("--online-raw", required=True)
    jpf.add_argument("--out-calibration", required=True)
    jpf.add_argument("--out", required=True)
    jpf.set_defaults(func=_cmd_joint_policy_freeze)

    jpe = sub.add_parser(
        "joint-policy-eval",
        help="standalone scarcity counterexamples, one-factor ablations and optional OnlineB holdout audit",
    )
    jpe.add_argument("--repo-root", default=None, help="repository root")
    jpe.add_argument("--online-raw", default=None, help="OnlineB online_v2.json to audit read-only")
    jpe.add_argument("--out", default=None, help="output JSON path")
    jpe.add_argument("--summary", default=None, help="output Markdown summary path")
    jpe.set_defaults(func=_cmd_joint_policy_eval)

    jo = sub.add_parser(
        "joint-offline",
        help=(
            "exact offline optimum for a scenario's standalone service "
            "matrix (FR-1503); scale-guarded"
        ),
    )
    jo.add_argument(
        "--scenario", default="scn-contention-01",
        help="scenario name (default: scn-contention-01)",
    )
    jo.add_argument(
        "--reverse", action="store_true",
        help="use the reverse-arrival variant of the scenario",
    )
    jo.add_argument("--batch-count", type=int, default=1)
    jo.add_argument("--max-tasks", type=int, default=4)
    jo.add_argument("--max-devices", type=int, default=3)
    jo.add_argument("--repo-root", default=None, help="repository root")
    jo.add_argument(
        "--out", default=None,
        help="output JSON path (default: <repo>/reports/015-round2/raw/...)",
    )
    jo.set_defaults(func=_cmd_joint_offline)

    jsw = sub.add_parser(
        "joint-sweep",
        help=(
            "V1 scenario grid + divergence gate + L1 ablations (FR-1505) -> "
            "raw/joint_sweep_v1.json + raw/joint_ablation_v1.json"
        ),
    )
    jsw.add_argument("--repo-root", default=None, help="repository root")
    jsw.add_argument("--out", default=None, help="sweep output JSON path")
    jsw.add_argument("--out-ablations", default=None, help="ablation output path")
    jsw.set_defaults(func=_cmd_joint_sweep)

    jrp = sub.add_parser(
        "joint-replay",
        help=(
            "V2 replay of a joint run: decision outcomes + three-class "
            "error attribution (FR-1505)"
        ),
    )
    jrp.add_argument("--policy", default="l1-joint")
    jrp.add_argument("--reverse", action="store_true")
    jrp.add_argument("--batch-count", type=int, default=1)
    jrp.add_argument("--repo-root", default=None, help="repository root")
    jrp.add_argument("--out", default=None, help="output JSON path")
    jrp.set_defaults(func=_cmd_joint_replay)

    jre = sub.add_parser(
        "joint-replay-e2",
        help=(
            "V2 replay of 013/E2 measured timing arms (fit/validation kept; "
            "unreplayable arms recorded blocked)"
        ),
    )
    jre.add_argument("--repo-root", default=None, help="repository root")
    jre.add_argument("--out", default=None, help="output JSON path")
    jre.set_defaults(func=_cmd_joint_replay_e2)

    jrt = sub.add_parser(
        "joint-report",
        help=(
            "render reports/015-round2/{summary.md,cmd.txt} from "
            "joint raw (missing raw renders skipped)"
        ),
    )
    jrt.add_argument("--repo-root", default=None, help="repository root")
    jrt.set_defaults(func=_cmd_joint_report)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    ns = parser.parse_args(raw_argv)
    if getattr(ns, "func", None) is None:
        parser.print_usage()
        return 2
    command = " ".join(["python3", "-m", "sim.cli"] + raw_argv)
    return int(ns.func(ns, command))


if __name__ == "__main__":
    sys.exit(main())
