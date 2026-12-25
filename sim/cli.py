"""Command-line entry for the E7 discrete-event simulator (010-e7-simulator).

Subcommands::

    python3 -m sim.cli calibrate [--repo-root DIR] [--out PATH]
    python3 -m sim.cli run --trace TRACE [--calibration PATH] [--workers SPECS] ...
    python3 -m sim.cli validate [--repo-root DIR] [--out PATH]
    python3 -m sim.cli sweep [--repo-root DIR] [--out PATH]
    python3 -m sim.cli report [--repo-root DIR] [--out-dir DIR]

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
