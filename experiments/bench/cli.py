"""Command-line entry for bench harness v0 (FR-206).

Subcommands::

    python3 -m experiments.bench.cli gen-trace --out trace.jsonl [options]
    python3 -m experiments.bench.cli aggregate --trace trace.jsonl --events events.jsonl [options]
    python3 -m experiments.bench.cli runtime-events --trace trace.jsonl --coord-trace coord.jsonl --out events.jsonl [--map request_map.jsonl]
    python3 -m experiments.bench.cli drive --trace trace.jsonl --base-url URL --prompt-dir DIR --out-dir DIR [--timeout-s S] [--max-wall-s S] [--dry-run]
    python3 -m experiments.bench.cli compare-arms --out-json cmp.json --out-md cmp.md ARM=report.json ...
    python3 -m experiments.bench.cli overhead --coord-trace coord.jsonl [--worker-log NAME=PATH ...] [--cp1-trace cp1.jsonl] [--out-json ov.json] [--out-md ov.md]
    python3 -m experiments.bench.cli capacity-scan [--raw-capacity-mb A,B] [--reserve-mb N] [--contexts ...] [--max-tokens N] [--source model] [--out-json cs.json] [--out-md cs.md]
    python3 -m experiments.bench.cli capacity-check --coordinator-log LOG --raw-capacity-mb A,B --reserve-mb N [--max-tokens N] [--prompts ...] [--rejected-prompts ...] [--out-json cc.json]
    python3 -m experiments.bench.cli demo --out-dir DIR [--seed N] [--num-requests N]

``demo`` writes a synthetic fixture tagged ``data_source=synthetic-fixture``;
it exercises the pipeline and is NOT a runtime measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from experiments.bench.capacity import (
    DEFAULT_RAW_CAPACITIES_MIB,
    DEFAULT_RESERVE_MB,
    capacity_scan,
    check_admission_log,
    write_capacity_report,
)
from experiments.bench.calibration import (
    DEFAULT_LEDGER_CONTEXTS,
    build_capacity_ledger,
    build_device_profile,
    build_link_profile,
    correct_timing,
    load_jsonl as load_calibration_jsonl,
    render_ledger_markdown,
    render_timing_markdown,
)
from experiments.bench.compare import (
    compare_reports,
    load_report,
    render_compare_markdown,
    write_comparison,
)
from experiments.bench.driver import run_drive
from experiments.bench.metrics import aggregate
from experiments.bench.overhead import (
    build_overhead_report,
    parse_worker_log_specs,
    write_overhead_report,
)
from experiments.bench.report import build_artifacts, render_markdown, write_report
from experiments.bench.runtime import (
    coord_trace_to_events_with_stats,
    load_coord_trace,
    load_request_map,
)
from experiments.bench.schema import load_events, write_events
from experiments.bench.synth import synthesize_events
from experiments.bench.trace_gen import (
    TraceConfig,
    config_to_dict,
    load_trace,
    write_trace,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = proc.stdout.strip()
    return commit or "unknown"


def _base_meta(command: str) -> Dict[str, Any]:
    return {
        "generated_at": _utc_now(),
        "commit": _git_commit(),
        "command": command,
    }


def _parse_meta(pairs: List[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    params: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--meta expects key=value, got {pair!r}")
        key, val = pair.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"--meta key must be non-empty in {pair!r}")
        if key.startswith("param."):
            params[key[len("param."):]] = val
        elif key.startswith("params."):
            params[key[len("params."):]] = val
        else:
            meta[key] = val
    return meta, params


def _ensure_parent(path: Optional[str]) -> None:
    if path:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)


def _cmd_gen_trace(args: argparse.Namespace, command: str) -> int:
    del command
    cfg = TraceConfig(
        seed=args.seed,
        num_requests=args.num_requests,
        long_ratio=args.long_ratio,
        short_prompt_tokens=(args.short_prompt_min, args.short_prompt_max),
        long_prompt_tokens=(args.long_prompt_min, args.long_prompt_max),
        short_output_tokens=(args.short_output_min, args.short_output_max),
        long_output_tokens=(args.long_output_min, args.long_output_max),
        arrival_rate_per_s=args.arrival_rate,
        start_ms=args.start_ms,
        long_slo_ttft_ms=args.long_slo_ttft_ms,
        long_slo_tpot_ms=args.long_slo_tpot_ms,
    )
    _ensure_parent(args.out)
    requests = write_trace(args.out, cfg)
    print(f"wrote {len(requests)} requests to {args.out}")
    return 0


def _cmd_aggregate(args: argparse.Namespace, command: str) -> int:
    _ensure_parent(args.out_json)
    _ensure_parent(args.out_md)
    trace = load_trace(args.trace)
    events = load_events(args.events)
    metrics = aggregate(trace, events)
    meta = _base_meta(command)
    extra_meta, params = _parse_meta(args.meta or [])
    meta.update(extra_meta)
    for key in ("model", "hardware", "data_source"):
        val = getattr(args, key)
        if val is not None:
            meta[key] = val
    if params:
        meta["params"] = params
    artifacts = build_artifacts([args.trace, args.events])
    if args.out_json or args.out_md:
        write_report(
            metrics,
            meta=meta,
            artifacts=artifacts,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        if args.out_json:
            print(f"wrote json report: {args.out_json}")
        if args.out_md:
            print(f"wrote markdown report: {args.out_md}")
    else:
        print(render_markdown(metrics, meta=meta, artifacts=artifacts))
    return 0


def _cmd_runtime_events(args: argparse.Namespace, command: str) -> int:
    del command
    trace = load_trace(args.trace)
    coord_records = load_coord_trace(args.coord_trace)
    id_map = load_request_map(args.map) if args.map else None
    events, matched, skipped = coord_trace_to_events_with_stats(
        trace, coord_records, id_map=id_map
    )
    _ensure_parent(args.out)
    write_events(args.out, events)
    print(f"events {len(events)} (matched {matched} / skipped {skipped})")
    print(f"wrote events: {args.out}")
    return 0


def _cmd_drive(args: argparse.Namespace, command: str) -> int:
    del command
    trace = load_trace(args.trace)
    run_drive(
        trace,
        args.base_url,
        args.prompt_dir,
        args.out_dir,
        timeout_s=args.timeout_s,
        max_wall_s=args.max_wall_s,
        dry_run=args.dry_run,
    )
    return 0


def _parse_arm_specs(specs: List[str]) -> List[Tuple[str, str]]:
    arms: List[Tuple[str, str]] = []
    seen = set()
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(
                f"compare-arms expects ARM=REPORT_JSON, got {spec!r}"
            )
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise SystemExit(
                f"compare-arms expects ARM=REPORT_JSON, got {spec!r}"
            )
        if name in seen:
            raise SystemExit(f"duplicate arm name: {name!r}")
        seen.add(name)
        arms.append((name, path))
    return arms


def _cmd_compare_arms(args: argparse.Namespace, command: str) -> int:
    del command
    arms = {
        name: load_report(path)
        for name, path in _parse_arm_specs(args.arms)
    }
    comparison = compare_reports(arms)
    if args.out_json or args.out_md:
        write_comparison(
            comparison, out_json=args.out_json, out_md=args.out_md
        )
        if args.out_json:
            print(f"wrote comparison json: {args.out_json}")
        if args.out_md:
            print(f"wrote comparison markdown: {args.out_md}")
    else:
        print(render_compare_markdown(comparison))
    return 0


def _cmd_overhead(args: argparse.Namespace, command: str) -> int:
    trace = load_coord_trace(args.coord_trace)
    try:
        specs = parse_worker_log_specs(args.worker_log)
    except ValueError as exc:
        raise SystemExit(f"overhead: {exc}")
    worker_log_texts: Dict[str, str] = {}
    for name, path in specs:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            worker_log_texts[name] = handle.read()
    geometry = {
        "layers": args.layers,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "elem_bytes": args.elem_bytes,
    }
    cp1_trace = load_coord_trace(args.cp1_trace) if args.cp1_trace else None
    try:
        report = build_overhead_report(
            trace, worker_log_texts, geometry=geometry, cp1_trace=cp1_trace
        )
    except ValueError as exc:
        raise SystemExit(f"overhead: {exc}")
    report["meta"].update(_base_meta(command))
    write_overhead_report(report, out_json=args.out_json, out_md=args.out_md)
    for row in report["phase_breakdown"]:
        print(
            "request {rid}: admit={admit} prefill={prefill} decode={decode} "
            "total={total}".format(
                rid=row["request_id"],
                admit=row["admit_ms"],
                prefill=row["prefill_ms"],
                decode=row["decode_ms"],
                total=row["total_ms"],
            )
        )
    for name in sorted(report["workers"]):
        for block in report["workers"][name]["blocks"]:
            print(
                "{name} request {rid}: bytes={bytes_} recv={recv} "
                "compute={compute} ratio={ratio}".format(
                    name=name,
                    rid=block["request_id"],
                    bytes_=block["bytes_recv_total"],
                    recv=block["recv_ms_total"],
                    compute=block["compute_ms_total"],
                    ratio=block["recv_compute_ratio_total"],
                )
            )
    if args.out_json:
        print(f"wrote overhead json: {args.out_json}")
    if args.out_md:
        print(f"wrote overhead markdown: {args.out_md}")
    wc = report["wire_check"]
    print(
        "wire check: expanded_matches={match} "
        "two_worker_chunk_sum_matches={chunks} gqa_expansion={exp}".format(
            match=wc["expanded_matches"],
            chunks=wc["two_worker_chunk_sum_matches"],
            exp=wc["gqa_expansion"],
        )
    )
    cal = report["bandwidth"]["calibration"]
    if cal:
        print(
            "bandwidth calibration: kbytes_per_s={bw} n={n} "
            "excluded_non_positive={excl}".format(
                bw=cal["kbytes_per_s"],
                n=cal["n"],
                excl=cal.get("excluded_non_positive_samples", 0),
            )
        )
    for row in report["bandwidth"]["per_request"]:
        print(
            "bandwidth request {rid}: bottleneck={bw} bytes={bytes_} "
            "compact={compact} crossover_expanded={xexp} "
            "crossover_compact={xcomp}".format(
                rid=row["request_id"],
                bw=row["bottleneck_worker"],
                bytes_=row["bytes_total"],
                compact=row["compact_bytes_total"],
                xexp=row["crossover_kbytes_per_s_expanded"],
                xcomp=row["crossover_kbytes_per_s_compact"],
            )
        )
    return 0


def _parse_int_list_csv(text: str, name: str) -> List[int]:
    values: List[int] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError:
            raise SystemExit(f"{name}: expected comma-separated ints, got {text!r}")
        if value <= 0:
            raise SystemExit(f"{name}: values must be positive ints, got {value}")
        values.append(value)
    if not values:
        raise SystemExit(f"{name}: must contain at least one positive int")
    return values


def _cmd_capacity_scan(args: argparse.Namespace, command: str) -> int:
    raw_caps = _parse_int_list_csv(args.raw_capacity_mb, "--raw-capacity-mb")
    contexts = (
        _parse_int_list_csv(args.contexts, "--contexts")
        if args.contexts
        else None
    )
    geometry = {
        "layers": args.layers,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "elem_bytes": args.elem_bytes,
    }
    kwargs: Dict[str, Any] = {
        "raw_capacities_mib": raw_caps,
        "reserve_mb": args.reserve_mb,
        "geometry": geometry,
        "max_tokens": args.max_tokens,
        "request_id": args.request_id,
        "source": args.source,
    }
    if contexts is not None:
        kwargs["contexts"] = contexts
    try:
        report = capacity_scan(**kwargs)
    except ValueError as exc:
        raise SystemExit(f"capacity-scan: {exc}")
    report["meta"].update(_base_meta(command))
    write_capacity_report(report, out_json=args.out_json, out_md=args.out_md)
    for row in report["scan"]:
        print(
            "context {ctx}: cp1={cp1} ring_even={even} ring_aware={aware} "
            "beyond_ctx={beyond}".format(
                ctx=row["context"],
                cp1=row["cp1"]["verdict"],
                even=row["ring_even"]["verdict"],
                aware=row["ring_capacity_aware"]["verdict"],
                beyond=row["beyond_model_context"],
            )
        )
    ceilings = report["ceilings"]
    print(
        "ceilings: cp1={cp1} ring_even={even} ring_aware={aware} "
        "ratio_aware={ra} ratio_even={re}".format(
            cp1=ceilings["cp1_max_prompt_tokens"],
            even=ceilings["ring_even_max_prompt_tokens"],
            aware=ceilings["ring_capacity_aware_max_prompt_tokens"],
            ra=ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"],
            re=ceilings["aggregate_ratio_ring_even_over_cp1"],
        )
    )
    if args.out_json:
        print(f"wrote capacity json: {args.out_json}")
    if args.out_md:
        print(f"wrote capacity markdown: {args.out_md}")
    return 0


def _cmd_capacity_check(args: argparse.Namespace, command: str) -> int:
    try:
        with open(
            args.coordinator_log, "r", encoding="utf-8", errors="replace"
        ) as handle:
            text = handle.read()
    except OSError as exc:
        raise SystemExit(
            f"capacity-check: cannot read {args.coordinator_log}: {exc}"
        )
    raw_caps = _parse_int_list_csv(args.raw_capacity_mb, "--raw-capacity-mb")
    geometry = {
        "layers": args.layers,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "elem_bytes": args.elem_bytes,
    }
    kwargs: Dict[str, Any] = {
        "raw_capacities_mib": raw_caps,
        "reserve_mb": args.reserve_mb,
        "geometry": geometry,
    }
    if args.max_tokens is not None:
        kwargs["max_tokens"] = args.max_tokens
    if args.prompts:
        kwargs["prompts"] = _parse_int_list_csv(args.prompts, "--prompts")
    if args.rejected_prompts:
        kwargs["rejected_prompts"] = _parse_int_list_csv(
            args.rejected_prompts, "--rejected-prompts"
        )
    try:
        result = check_admission_log(text, **kwargs)
    except ValueError as exc:
        raise SystemExit(f"capacity-check: {exc}")
    result["meta"] = _base_meta(command)
    result["meta"]["inputs"] = {
        "coordinator_log": args.coordinator_log,
        "raw_capacities_mib": raw_caps,
        "reserve_mb": args.reserve_mb,
        "max_tokens": args.max_tokens,
        "prompts": kwargs.get("prompts"),
        "rejected_prompts": kwargs.get("rejected_prompts"),
    }
    if args.out_json:
        _ensure_parent(args.out_json)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(
        "capacity-check: checked={c} mismatches={m} skipped={s} unparsed={u}".format(
            c=result["checked"],
            m=result["mismatches"],
            s=result["skipped"],
            u=result["unparsed_admission_lines"],
        )
    )
    for detail in result["details"]:
        label = detail.get("log_kind", detail["kind"])
        rid = detail.get("request_id")
        suffix = f" request {rid}" if rid is not None else ""
        if detail["ok"]:
            print(f"ok {label}{suffix}")
        else:
            for msg in detail.get("mismatches", []):
                print(f"MISMATCH {label}{suffix}: {msg}")
    for note in result["skipped_details"]:
        print(f"skipped: {note}")
    if args.out_json:
        print(f"wrote capacity-check json: {args.out_json}")
    return 1 if result["mismatches"] > 0 else 0


def _cmd_calibration_profile(args: argparse.Namespace, command: str) -> int:
    with open(args.device_entries, "r", encoding="utf-8") as handle:
        entries_doc = json.load(handle)
    entries = entries_doc.get("devices") if isinstance(entries_doc, dict) else entries_doc
    if not isinstance(entries, list):
        raise SystemExit("calibration-profile: device entries JSON must be a list or {devices:[...]}")
    captured_at = entries_doc.get("captured_at", "") if isinstance(entries_doc, dict) else ""
    try:
        profile = build_device_profile(entries, captured_at=captured_at)
    except ValueError as exc:
        raise SystemExit(f"calibration-profile: {exc}")
    profile["meta"] = _base_meta(command)
    _ensure_parent(args.out_device)
    with open(args.out_device, "w", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote device profile: {args.out_device} ({len(profile['devices'])} devices)")
    if args.link_pairs:
        with open(args.link_pairs, "r", encoding="utf-8") as handle:
            pairs_doc = json.load(handle)
        pairs = pairs_doc.get("pairs") if isinstance(pairs_doc, dict) else pairs_doc
        if not isinstance(pairs, list):
            raise SystemExit("calibration-profile: link pairs JSON must be a list or {pairs:[...]}")
        link_captured = pairs_doc.get("captured_at", "") if isinstance(pairs_doc, dict) else ""
        try:
            link = build_link_profile(pairs, captured_at=link_captured)
        except ValueError as exc:
            raise SystemExit(f"calibration-profile: {exc}")
        link["meta"] = _base_meta(command)
        _ensure_parent(args.out_link)
        with open(args.out_link, "w", encoding="utf-8") as handle:
            json.dump(link, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"wrote link profile: {args.out_link} ({len(link['pairs'])} pairs)")
    return 0


def _cmd_timing_correct(args: argparse.Namespace, command: str) -> int:
    try:
        trace_requests = load_calibration_jsonl(args.trace)
        coord_trace = load_coord_trace(args.coord_trace)
        responses = load_calibration_jsonl(args.responses)
        result = correct_timing(trace_requests, coord_trace, responses)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"timing-correct: {exc}")
    result["arm"] = args.arm
    result["meta"] = _base_meta(command)
    result["meta"]["inputs"] = {
        "trace": args.trace,
        "coord_trace": args.coord_trace,
        "responses": args.responses,
        "arm": args.arm,
    }
    if args.check_bench_report:
        with open(args.check_bench_report, "r", encoding="utf-8") as handle:
            bench = json.load(handle)
        reported = (bench.get("latency") or {}).get("ttft_ms") or {}
        ours = result["summary"]["coordinator_ttft_ms"]
        checks = {
            "count": (reported.get("count"), ours.get("count")),
            "p50": (reported.get("p50"), ours.get("p50")),
            "p99": (reported.get("p99"), ours.get("p99")),
        }
        bad = {
            k: {"reported": v[0], "recomputed": v[1]}
            for k, v in checks.items()
            if v[0] is not None and abs(float(v[0]) - float(v[1])) > 0.05
        }
        result["coordinate_ttft_check"] = {
            "bench_report": args.check_bench_report,
            "ok": not bad,
            "mismatches": bad,
        }
        if bad:
            print(f"timing-correct: coordinator TTFT self-check FAILED: {bad}", file=sys.stderr)
            if args.out_json:
                _ensure_parent(args.out_json)
                with open(args.out_json, "w", encoding="utf-8") as handle:
                    json.dump(result, handle, indent=2, sort_keys=True)
                    handle.write("\n")
            return 1
    if args.out_json:
        _ensure_parent(args.out_json)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if args.out_md:
        _ensure_parent(args.out_md)
        with open(args.out_md, "w", encoding="utf-8") as handle:
            handle.write(render_timing_markdown(result))
    s = result["summary"]
    print(
        "timing-correct [{arm}]: matched={m} coord_ttft_p50={tc} client_ttft_p50={tcl} "
        "wait_p50={w} service_p50={sv} wall_p50={wl}".format(
            arm=args.arm,
            m=result["alignment"]["matched"],
            tc=s["coordinator_ttft_ms"]["p50"],
            tcl=s["client_perceived_ttft_ms"]["p50"],
            w=s["pre_enqueue_wait_ms"]["p50"],
            sv=s["coordinator_service_ms"]["p50"],
            wl=s["client_wall_ms"]["p50"],
        )
    )
    if args.out_json:
        print(f"wrote timing json: {args.out_json}")
    if args.out_md:
        print(f"wrote timing markdown: {args.out_md}")
    return 0


def _cmd_capacity_ledger(args: argparse.Namespace, command: str) -> int:
    with open(args.device_profile, "r", encoding="utf-8") as handle:
        profile = json.load(handle)
    contexts = (
        _parse_int_list_csv(args.contexts, "--contexts")
        if args.contexts
        else list(DEFAULT_LEDGER_CONTEXTS)
    )
    growth = (
        _parse_int_list_csv(args.output_growth_tokens, "--output-growth-tokens")
        if args.output_growth_tokens
        else None
    )
    device_sets = None
    if args.device_sets:
        device_sets = []
        for spec in args.device_sets:
            device_sets.append([part.strip() for part in spec.split(",") if part.strip()])
    try:
        kwargs: Dict[str, Any] = {
            "reserve_mb": args.reserve_mb,
            "max_tokens": args.max_tokens,
            "contexts": contexts,
        }
        if growth is not None:
            kwargs["output_growth_tokens"] = growth
        if device_sets is not None:
            kwargs["device_sets"] = device_sets
        ledger = build_capacity_ledger(profile, **kwargs)
    except ValueError as exc:
        raise SystemExit(f"capacity-ledger: {exc}")
    ledger["meta"]["command"] = command
    ledger["meta"].update(_base_meta(command))
    if args.out_json:
        _ensure_parent(args.out_json)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True)
            handle.write("\n")
    if args.out_md:
        _ensure_parent(args.out_md)
        with open(args.out_md, "w", encoding="utf-8") as handle:
            handle.write(render_ledger_markdown(ledger))
    print(f"capacity-ledger: rows={len(ledger['ledger'])} strategy_sets={len(ledger['strategy_comparison'])}")
    for row in ledger["ledger"]:
        print(
            "  {host}/{model}: raw={raw} ({src}) w={w} kv={kv} ceiling={lc} ctx={ctx} binding={bind} eff={eff}".format(
                host=row["host"],
                model=row["model_key"],
                raw=row["raw_capacity_mib"],
                src=row["raw_source"],
                w=row["weights_mib"],
                kv=row["kv_budget_mib"],
                lc=row["ledger_prompt_ceiling_tokens"],
                ctx=row["model_context_limit"],
                bind=row["binding_wall"],
                eff=row["effective_max_prompt_tokens"],
            )
        )
    if args.out_json:
        print(f"wrote ledger json: {args.out_json}")
    if args.out_md:
        print(f"wrote ledger markdown: {args.out_md}")
    return 0


def _cmd_demo(args: argparse.Namespace, command: str) -> int:
    os.makedirs(args.out_dir, exist_ok=True)
    trace_path = os.path.join(args.out_dir, "trace.jsonl")
    events_path = os.path.join(args.out_dir, "events.jsonl")
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    report_path = os.path.join(args.out_dir, "report.md")
    cfg = TraceConfig(seed=args.seed, num_requests=args.num_requests)
    trace = write_trace(trace_path, cfg)
    events = synthesize_events(trace, seed=args.seed)
    write_events(events_path, events)
    metrics = aggregate(trace, events)
    meta = _base_meta(command)
    meta.update(
        {
            "model": "none",
            "hardware": "none",
            "data_source": "synthetic-fixture",
            "params": dict(config_to_dict(cfg), synth_seed=args.seed),
        }
    )
    artifacts = build_artifacts([trace_path, events_path])
    write_report(
        metrics,
        meta=meta,
        artifacts=artifacts,
        out_json=metrics_path,
        out_md=report_path,
    )
    print(
        f"wrote {len(trace)} trace requests and {len(events)} synthetic events "
        f"to {args.out_dir}"
    )
    print(f"wrote json report: {metrics_path}")
    print(f"wrote markdown report: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m experiments.bench.cli",
        description=(
            "Bench harness v0 (002-bench-harness-v0): deterministic trace "
            "generator, bench-event-v1 schema, metrics aggregator and reports."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    gen = sub.add_parser(
        "gen-trace",
        help="generate a deterministic mixed short/long trace JSONL",
    )
    gen.add_argument("--out", required=True, help="output trace JSONL path")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--num-requests", type=int, default=100)
    gen.add_argument("--long-ratio", type=float, default=0.1)
    gen.add_argument("--short-prompt-min", type=int, default=64)
    gen.add_argument("--short-prompt-max", type=int, default=512)
    gen.add_argument("--long-prompt-min", type=int, default=4096)
    gen.add_argument("--long-prompt-max", type=int, default=32768)
    gen.add_argument("--short-output-min", type=int, default=16)
    gen.add_argument("--short-output-max", type=int, default=128)
    gen.add_argument("--long-output-min", type=int, default=64)
    gen.add_argument("--long-output-max", type=int, default=512)
    gen.add_argument(
        "--arrival-rate",
        type=float,
        default=2.0,
        help="mean arrivals per second",
    )
    gen.add_argument("--start-ms", type=int, default=0)
    gen.add_argument("--long-slo-ttft-ms", type=int, default=None)
    gen.add_argument("--long-slo-tpot-ms", type=int, default=None)
    gen.set_defaults(func=_cmd_gen_trace)

    agg = sub.add_parser(
        "aggregate",
        help="aggregate trace + bench-event-v1 events into metrics/report",
    )
    agg.add_argument("--trace", required=True)
    agg.add_argument("--events", required=True)
    agg.add_argument("--out-json", default=None)
    agg.add_argument("--out-md", default=None)
    agg.add_argument("--model", default=None)
    agg.add_argument("--hardware", default=None)
    agg.add_argument("--data-source", default=None)
    agg.add_argument(
        "--meta",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra metadata (repeatable); param.X=... goes to meta.params.X",
    )
    agg.set_defaults(func=_cmd_aggregate)

    rt = sub.add_parser(
        "runtime-events",
        help=(
            "convert coordinator --trace-jsonl records into bench-event-v1 "
            "events (FR-501)"
        ),
    )
    rt.add_argument("--trace", required=True, help="bench trace JSONL path")
    rt.add_argument(
        "--coord-trace",
        required=True,
        help="coordinator --trace-jsonl output path",
    )
    rt.add_argument(
        "--map",
        default=None,
        help="optional driver request_map.jsonl (trace id <-> coord id)",
    )
    rt.add_argument("--out", required=True, help="output events JSONL path")
    rt.set_defaults(func=_cmd_runtime_events)

    drv = sub.add_parser(
        "drive",
        help=(
            "drive a trace against an HTTP coordinator /v1/completions "
            "endpoint (FR-502)"
        ),
    )
    drv.add_argument("--trace", required=True, help="bench trace JSONL path")
    drv.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:29710")
    drv.add_argument(
        "--prompt-dir",
        required=True,
        help="directory containing prompt_<prompt_tokens>.txt",
    )
    drv.add_argument("--out-dir", required=True, help="output directory")
    drv.add_argument(
        "--timeout-s",
        type=float,
        default=600.0,
        help="per-request socket timeout in seconds",
    )
    drv.add_argument(
        "--max-wall-s",
        type=float,
        default=900.0,
        help="stop dispatching new requests after this wall time",
    )
    drv.add_argument(
        "--dry-run",
        action="store_true",
        help="only print/write the send plan; no prompt reads, no HTTP",
    )
    drv.set_defaults(func=_cmd_drive)

    cmp_parser = sub.add_parser(
        "compare-arms",
        help="compare fixed metrics across bench report JSON files (FR-503)",
    )
    cmp_parser.add_argument(
        "--out-json", default=None, help="output comparison JSON path"
    )
    cmp_parser.add_argument(
        "--out-md", default=None, help="output comparison Markdown path"
    )
    cmp_parser.add_argument(
        "arms",
        nargs="+",
        metavar="ARM=REPORT_JSON",
        help="arm name and bench report JSON path (repeatable)",
    )
    cmp_parser.set_defaults(func=_cmd_compare_arms)

    ov = sub.add_parser(
        "overhead",
        help=(
            "E4 overhead decomposition from coordinator trace + ring worker "
            "logs (FR-601)"
        ),
    )
    ov.add_argument(
        "--coord-trace", required=True, help="coordinator --trace-jsonl path"
    )
    ov.add_argument(
        "--worker-log",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="ring worker log file (repeatable)",
    )
    ov.add_argument("--out-json", default=None)
    ov.add_argument("--out-md", default=None)
    ov.add_argument(
        "--cp1-trace",
        default=None,
        help="optional CP=1 coordinator trace for crossover baselines (FR-602)",
    )
    ov.add_argument("--layers", type=int, default=24)
    ov.add_argument("--heads", type=int, default=14)
    ov.add_argument("--kv-heads", type=int, default=2)
    ov.add_argument("--head-dim", type=int, default=64)
    ov.add_argument("--elem-bytes", type=int, default=2)
    ov.set_defaults(func=_cmd_overhead)

    cs = sub.add_parser(
        "capacity-scan",
        help=(
            "E3 capacity boundary scan: CP=1 vs CP=2 ring admission + ceilings "
            "(FR-801)"
        ),
    )
    cs.add_argument(
        "--raw-capacity-mb",
        default=",".join(str(v) for v in DEFAULT_RAW_CAPACITIES_MIB),
        help="comma-separated raw per-domain capacities in MiB",
    )
    cs.add_argument("--reserve-mb", type=int, default=DEFAULT_RESERVE_MB)
    cs.add_argument(
        "--contexts",
        default=None,
        help="optional comma-separated prompt token lengths",
    )
    cs.add_argument("--max-tokens", type=int, default=1)
    cs.add_argument("--request-id", type=int, default=1)
    cs.add_argument(
        "--source",
        default="model",
        help="report meta source label (e.g. model or measured_handshake)",
    )
    cs.add_argument("--out-json", default=None)
    cs.add_argument("--out-md", default=None)
    cs.add_argument("--layers", type=int, default=24)
    cs.add_argument("--heads", type=int, default=14)
    cs.add_argument("--kv-heads", type=int, default=2)
    cs.add_argument("--head-dim", type=int, default=64)
    cs.add_argument("--elem-bytes", type=int, default=2)
    cs.set_defaults(func=_cmd_capacity_scan)

    cc = sub.add_parser(
        "capacity-check",
        help=(
            "recompute coordinator KV byte admission log lines with the E3 "
            "capacity model (FR-802)"
        ),
    )
    cc.add_argument(
        "--coordinator-log", required=True, help="coordinator log path"
    )
    cc.add_argument(
        "--raw-capacity-mb",
        default=",".join(str(v) for v in DEFAULT_RAW_CAPACITIES_MIB),
        help="comma-separated raw per-domain capacities in MiB",
    )
    cc.add_argument("--reserve-mb", type=int, default=DEFAULT_RESERVE_MB)
    cc.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="expected max_tokens for the service SD d_kv check",
    )
    cc.add_argument(
        "--prompts",
        default=None,
        help="comma-separated expected prompt tokens in admission order",
    )
    cc.add_argument(
        "--rejected-prompts",
        default=None,
        help="comma-separated expected prompt tokens in rejection order",
    )
    cc.add_argument("--out-json", default=None)
    cc.add_argument("--layers", type=int, default=24)
    cc.add_argument("--heads", type=int, default=14)
    cc.add_argument("--kv-heads", type=int, default=2)
    cc.add_argument("--head-dim", type=int, default=64)
    cc.add_argument("--elem-bytes", type=int, default=2)
    cc.set_defaults(func=_cmd_capacity_check)

    cp = sub.add_parser(
        "calibration-profile",
        help="validate raw device/link collection into hcp-device-profile-v0 / hcp-link-profile-v0 (FR-1301)",
    )
    cp.add_argument("--device-entries", required=True, help="raw device entries JSON")
    cp.add_argument("--link-pairs", default=None, help="raw link pairs JSON (optional)")
    cp.add_argument("--out-device", required=True, help="output device profile JSON")
    cp.add_argument("--out-link", default=None, help="output link profile JSON")
    cp.set_defaults(func=_cmd_calibration_profile)

    tc = sub.add_parser(
        "timing-correct",
        help="decompose E2 coordinator trace + driver responses into client-perceived TTFT / queue / service (FR-1302)",
    )
    tc.add_argument("--trace", required=True, help="bench trace JSONL (trace requests)")
    tc.add_argument("--coord-trace", required=True, help="coordinator trace JSONL")
    tc.add_argument("--responses", required=True, help="driver responses.jsonl")
    tc.add_argument("--arm", default="arm", help="arm label")
    tc.add_argument("--check-bench-report", default=None, help="optional bench report JSON for coordinator TTFT self-check")
    tc.add_argument("--out-json", default=None)
    tc.add_argument("--out-md", default=None)
    tc.set_defaults(func=_cmd_timing_correct)

    cl = sub.add_parser(
        "capacity-ledger",
        help="five-element capacity ledger + single/even/aware/reject strategy comparison (FR-1303)",
    )
    cl.add_argument("--device-profile", required=True, help="hcp-device-profile-v0 JSON")
    cl.add_argument("--reserve-mb", type=int, default=DEFAULT_RESERVE_MB)
    cl.add_argument("--max-tokens", type=int, default=1)
    cl.add_argument("--contexts", default=None, help="optional comma-separated prompt lengths")
    cl.add_argument("--output-growth-tokens", default=None, help="optional comma-separated max_tokens values")
    cl.add_argument("--device-sets", action="append", default=None, help="optional host[,host] sets; repeatable")
    cl.add_argument("--out-json", default=None)
    cl.add_argument("--out-md", default=None)
    cl.set_defaults(func=_cmd_capacity_ledger)

    demo = sub.add_parser(
        "demo",
        help=(
            "run gen-trace -> synthetic events -> aggregate; writes a "
            "synthetic fixture tagged data_source=synthetic-fixture "
            "(NOT measurements)"
        ),
    )
    demo.add_argument("--out-dir", required=True)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--num-requests", type=int, default=20)
    demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    ns = parser.parse_args(raw_argv)
    command = " ".join(["python3", "-m", "experiments.bench.cli"] + raw_argv)
    return int(ns.func(ns, command))


if __name__ == "__main__":
    sys.exit(main())
