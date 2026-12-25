"""E4 overhead decomposition (FR-601).

Parses coordinator ``--trace-jsonl`` phase coordinates and ring worker
``[ring_attention]`` layer receipts to produce:

* phase breakdown per request (admit / prefill / decode from trace deltas),
* per-worker block summaries (bytes received, recv ms, compute ms).

Only the serial single-request ring runs observed in 004/005 are supported:
worker logs carry no request id, so blocks are aligned to completed requests
in ascending ``request_id`` order.  Any mismatch fails closed with ValueError.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from experiments.bench import wire as wire_model

OVERHEAD_SCHEMA_VERSION = "e4-overhead-v0"

_RX_BYTES = re.compile(
    r"\[ring_attention\] round (\d+) layer (\d+): received micro_block "
    r"(\d+)/(\d+), (\d+) bytes"
)
_RX_SUMMARY = re.compile(
    r"\[ring_attention\] layer (\d+) Phase 2 summary: (\d+) micro blocks, "
    r"avg recv=([0-9.]+)ms, avg compute=([0-9.]+)ms, recv/compute=([0-9.]+)x"
)

DEFAULT_GEOMETRY: Dict[str, int] = {
    "layers": 24,
    "heads": 14,
    "kv_heads": 2,
    "head_dim": 64,
    "elem_bytes": 2,
}


def parse_ring_worker_log(text: str) -> List[Dict[str, Any]]:
    """Parse ``[ring_attention]`` layer receipts from a ring worker log.

    Each layer emits a ``received micro_block`` line followed by a
    ``Phase 2 summary`` line.  A new block starts whenever the layer index
    wraps back to 0.  Dangling lines, layer mismatches and non-monotonic
    layer sequences raise ``ValueError`` (fail-closed).
    """
    receipts: List[Dict[str, Any]] = []
    pending: Optional[Dict[str, Any]] = None
    block = 0
    prev_layer: Optional[int] = None

    for lineno, line in enumerate(text.splitlines(), start=1):
        m = _RX_BYTES.search(line)
        if m:
            if pending is not None:
                raise ValueError(
                    f"line {lineno}: received micro_block line without "
                    f"preceding Phase 2 summary"
                )
            round_idx, layer, idx, total, nbytes = (int(g) for g in m.groups())
            if total <= 0 or idx <= 0 or idx > total:
                raise ValueError(
                    f"line {lineno}: invalid micro_block {idx}/{total}"
                )
            if prev_layer is None:
                block = 0
            elif layer == 0:
                block += 1
            elif layer != prev_layer + 1:
                raise ValueError(
                    f"line {lineno}: unexpected layer {layer} after "
                    f"layer {prev_layer}"
                )
            pending = {
                "block": block,
                "round": round_idx,
                "layer": layer,
                "micro_block_index": idx,
                "micro_block_total": total,
                "bytes": nbytes,
            }
            continue
        m = _RX_SUMMARY.search(line)
        if m:
            if pending is None:
                raise ValueError(
                    f"line {lineno}: Phase 2 summary without pending "
                    f"received micro_block line"
                )
            layer = int(m.group(1))
            if layer != pending["layer"]:
                raise ValueError(
                    f"line {lineno}: summary layer {layer} does not match "
                    f"pending layer {pending['layer']}"
                )
            micro_blocks = int(m.group(2))
            if micro_blocks <= 0:
                raise ValueError(
                    f"line {lineno}: micro blocks must be > 0, got {micro_blocks}"
                )
            recv_ms = float(m.group(3))
            compute_ms = float(m.group(4))
            if recv_ms < 0.0 or compute_ms < 0.0:
                raise ValueError(
                    f"line {lineno}: negative timing recv={recv_ms} "
                    f"compute={compute_ms}"
                )
            receipt = dict(pending)
            receipt.update(
                {
                    "micro_blocks": micro_blocks,
                    "recv_ms": recv_ms,
                    "compute_ms": compute_ms,
                    "ratio": float(m.group(5)),
                }
            )
            receipts.append(receipt)
            prev_layer = pending["layer"]
            pending = None
            continue

    if pending is not None:
        raise ValueError(
            f"dangling received micro_block line for block {pending['block']} "
            f"layer {pending['layer']} (missing Phase 2 summary)"
        )
    return receipts


def group_ring_blocks(receipts: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group layer receipts by their ``block`` index (ordered)."""
    blocks: List[List[Dict[str, Any]]] = []
    current: Optional[List[Dict[str, Any]]] = None
    current_block: Optional[int] = None
    for receipt in receipts:
        block = receipt["block"]
        if current_block is None or block != current_block:
            if current_block is not None and block != current_block + 1:
                raise ValueError(
                    f"non-contiguous block index {block} after {current_block}"
                )
            current = []
            blocks.append(current)
            current_block = block
        assert current is not None
        current.append(receipt)
    return blocks


def load_ring_worker_log(path: str) -> List[Dict[str, Any]]:
    """Read and parse a ring worker log file."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return parse_ring_worker_log(handle.read())


def _coord(rec: Dict[str, Any], key: str) -> Optional[int]:
    value = rec.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"request {rec.get('request_id')}: {key} is not numeric")
    ivalue = int(value)
    return ivalue if ivalue > 0 else None


def _delta(start: Optional[int], end: Optional[int], *, ctx: str) -> Optional[int]:
    if start is None or end is None:
        return None
    diff = end - start
    if diff < 0:
        raise ValueError(f"{ctx}: negative duration {end} - {start}")
    return diff


def _is_rejected(rec: Dict[str, Any]) -> bool:
    if rec.get("group_state") == "rejected":
        return True
    reason = rec.get("reject_reason")
    return bool(reason)


def phase_breakdown(trace_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Derive admit/prefill/decode deltas from coordinator trace coordinates.

    Missing (0/None) coordinates yield ``None`` segments instead of guessed
    values; negative deltas raise ``ValueError``.
    """
    rows: List[Dict[str, Any]] = []
    for rec in trace_records:
        if "request_id" not in rec:
            raise ValueError("trace record missing 'request_id'")
        rid = rec["request_id"]
        rejected = _is_rejected(rec)
        enq = _coord(rec, "enqueued_elapsed_ms")
        formed = _coord(rec, "group_formed_elapsed_ms")
        prefill = _coord(rec, "prefill_accepted_elapsed_ms")
        completed = _coord(rec, "completed_elapsed_ms")
        ctx = f"request {rid}"
        rows.append(
            {
                "request_id": rid,
                "trace_id": rec.get("trace_id"),
                "prompt_tokens": rec.get("prompt_tokens"),
                "max_tokens": rec.get("max_tokens"),
                "decode_steps": rec.get("decode_steps"),
                "prefill_hops": rec.get("prefill_hops"),
                "decode_hops": rec.get("decode_hops"),
                "cp_degree": rec.get("cp_degree"),
                "group_state": rec.get("group_state"),
                "rejected": rejected,
                "enqueued_ms": enq,
                "formed_ms": formed,
                "prefill_accepted_ms": prefill,
                "first_token_ms": _coord(rec, "first_token_elapsed_ms"),
                "completed_ms": completed,
                "admit_ms": _delta(enq, formed, ctx=f"{ctx} admit"),
                "prefill_ms": _delta(formed, prefill, ctx=f"{ctx} prefill"),
                "decode_ms": _delta(prefill, completed, ctx=f"{ctx} decode"),
                "total_ms": _delta(enq, completed, ctx=f"{ctx} total"),
            }
        )
    return rows


def _completed_requests(trace_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    eligible = []
    for rec in trace_records:
        if _is_rejected(rec):
            continue
        if "request_id" not in rec:
            raise ValueError("trace record missing 'request_id'")
        if (
            _coord(rec, "group_formed_elapsed_ms") is not None
            and _coord(rec, "prefill_accepted_elapsed_ms") is not None
            and _coord(rec, "completed_elapsed_ms") is not None
        ):
            eligible.append(rec)
    eligible.sort(key=lambda r: r["request_id"])
    return eligible


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def summarize_ring_blocks(
    blocks: List[List[Dict[str, Any]]],
    trace_records: List[Dict[str, Any]],
    n_layers: int,
) -> List[Dict[str, Any]]:
    """Align worker blocks to completed requests and aggregate receipts."""
    if n_layers <= 0:
        raise ValueError(f"n_layers must be > 0, got {n_layers}")
    eligible = _completed_requests(trace_records)
    if len(blocks) != len(eligible):
        raise ValueError(
            f"block count {len(blocks)} does not match completed requests "
            f"{len(eligible)}"
        )
    summaries: List[Dict[str, Any]] = []
    for block, rec in zip(blocks, eligible):
        rid = rec["request_id"]
        if len(block) != n_layers:
            raise ValueError(
                f"request {rid}: block has {len(block)} layers, expected {n_layers}"
            )
        bytes_total = 0
        recv_total = 0.0
        compute_total = 0.0
        recv_layers: List[float] = []
        compute_layers: List[float] = []
        layer_events: List[Dict[str, Any]] = []
        for receipt in block:
            micro = int(receipt["micro_blocks"])
            layer_bytes = int(receipt["bytes"])
            layer_recv = float(receipt["recv_ms"])
            layer_compute = float(receipt["compute_ms"])
            bytes_total += layer_bytes * micro
            recv_total += layer_recv * micro
            compute_total += layer_compute * micro
            recv_layers.append(layer_recv)
            compute_layers.append(layer_compute)
            layer_events.append(
                {
                    "layer": receipt["layer"],
                    "micro_blocks": micro,
                    "bytes": layer_bytes,
                    "recv_ms": layer_recv,
                    "compute_ms": layer_compute,
                }
            )
        ratio_total = (
            recv_total / compute_total if compute_total > 0.0 else None
        )
        denom = recv_total + compute_total
        compute_share = compute_total / denom if denom > 0.0 else None
        peak_layer = max(block, key=lambda r: float(r["recv_ms"]))
        summaries.append(
            {
                "request_id": rid,
                "trace_id": rec.get("trace_id"),
                "prompt_tokens": rec.get("prompt_tokens"),
                "layers": len(block),
                "bytes_recv_total": bytes_total,
                "recv_ms_total": round(recv_total, 3),
                "compute_ms_total": round(compute_total, 3),
                "recv_compute_ratio_total": (
                    round(ratio_total, 3) if ratio_total is not None else None
                ),
                "compute_share": (
                    round(compute_share, 6) if compute_share is not None else None
                ),
                "recv_ms_layer_min": round(min(recv_layers), 3),
                "recv_ms_layer_median": round(_median(recv_layers), 3),
                "recv_ms_layer_max": round(max(recv_layers), 3),
                "peak_recv_layer": peak_layer["layer"],
                "compute_ms_layer_min": round(min(compute_layers), 3),
                "compute_ms_layer_median": round(_median(compute_layers), 3),
                "compute_ms_layer_max": round(max(compute_layers), 3),
                "layer_events": layer_events,
            }
        )
    return summaries


def parse_worker_log_specs(specs: List[str]) -> List[Tuple[str, str]]:
    """Parse repeated ``NAME=PATH`` worker log specs."""
    parsed: List[Tuple[str, str]] = []
    seen = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"worker log expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"worker log expects NAME=PATH, got {spec!r}")
        if name in seen:
            raise ValueError(f"duplicate worker log name: {name!r}")
        seen.add(name)
        parsed.append((name, path))
    return parsed


def build_overhead_report(
    coord_trace: List[Dict[str, Any]],
    worker_log_texts: Dict[str, str],
    geometry: Optional[Dict[str, int]] = None,
    cp1_trace: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build the ``e4-overhead-v0`` payload (phases, workers, wire, bandwidth)."""
    derived = wire_model.geometry_derived(geometry)
    layers = int(derived["layers"])
    phases = phase_breakdown(coord_trace)
    workers: Dict[str, Any] = {}
    receipts_by_name: Dict[str, List[Dict[str, Any]]] = {}
    summaries_by_name: Dict[str, List[Dict[str, Any]]] = {}
    for name, text in worker_log_texts.items():
        receipts = parse_ring_worker_log(text)
        blocks = group_ring_blocks(receipts)
        summaries = summarize_ring_blocks(blocks, coord_trace, layers)
        receipts_by_name[name] = receipts
        summaries_by_name[name] = summaries
        workers[name] = {
            "layer_event_count": len(receipts),
            "block_count": len(blocks),
            "blocks": summaries,
        }
    sections = wire_model.build_wire_section(
        receipts_by_name,
        summaries_by_name,
        coord_trace,
        geometry=geometry,
        cp1_trace=cp1_trace,
    )
    return {
        "schema": OVERHEAD_SCHEMA_VERSION,
        "meta": {"geometry": derived},
        "phase_breakdown": phases,
        "workers": workers,
        "wire_check": sections["wire_check"],
        "bandwidth": sections["bandwidth"],
    }


def _cell(value: Any) -> str:
    return "n/a" if value is None else str(value)


def _render_wire_section(wire_check: Dict[str, Any]) -> List[str]:
    lines: List[str] = [""]
    lines.append("## GQA wire check (FR-602)")
    lines.append("")
    lines.append(
        "- bytes_per_token_per_layer_kv={kv}; gqa_expansion={exp}; "
        "wire_bytes_per_token_per_layer_expanded={wired}; "
        "expanded_matches={match}".format(
            kv=wire_check.get("bytes_per_token_per_layer_kv"),
            exp=wire_check.get("gqa_expansion"),
            wired=wire_check.get("wire_bytes_per_token_per_layer_expanded"),
            match=wire_check.get("expanded_matches"),
        )
    )
    lines.append("")
    lines.append(
        "| worker | request_id | layers | observed_bytes_total | "
        "observed_bytes_per_layer | inferred_peer_tokens | "
        "expanded_model_bytes_total | compact_model_bytes_total | "
        "observed_expansion | expanded_matches |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name in sorted(wire_check.get("per_worker") or {}):
        for row in wire_check["per_worker"][name]:
            lines.append(
                "| {name} | {rid} | {layers} | {obs} | {obs_layer} | {tok} | "
                "{exp} | {compact} | {ratio} | {match} |".format(
                    name=name,
                    rid=_cell(row.get("request_id")),
                    layers=_cell(row.get("layers")),
                    obs=_cell(row.get("observed_bytes_total")),
                    obs_layer=_cell(row.get("observed_bytes_per_layer")),
                    tok=_cell(row.get("inferred_peer_tokens")),
                    exp=_cell(row.get("expanded_model_bytes_total")),
                    compact=_cell(row.get("compact_model_bytes_total")),
                    ratio=_cell(row.get("observed_expansion")),
                    match=_cell(row.get("expanded_matches")),
                )
            )
    chunk_rows = wire_check.get("two_worker_chunk_sum") or []
    if chunk_rows:
        lines.append("")
        lines.append("| request_id | prompt_tokens | peer_tokens_sum | matches |")
        lines.append("|---|---|---|---|")
        for row in chunk_rows:
            lines.append(
                "| {rid} | {ptok} | {tok} | {match} |".format(
                    rid=_cell(row.get("request_id")),
                    ptok=_cell(row.get("prompt_tokens")),
                    tok=_cell(row.get("peer_tokens_sum")),
                    match=_cell(row.get("matches")),
                )
            )
    decode = wire_check.get("decode_model") or {}
    if decode:
        lines.append("")
        lines.append(
            "- decode step model: layers_owned_per_domain={owned}, "
            "expanded_bytes_per_domain_per_step={exp}, "
            "compact_bytes_per_domain_per_step={compact} ({note})".format(
                owned=_cell(decode.get("layers_owned_per_domain")),
                exp=_cell(decode.get("expanded_bytes_per_domain_per_step")),
                compact=_cell(decode.get("compact_bytes_per_domain_per_step")),
                note=decode.get("note", ""),
            )
        )
    return lines


def _render_bandwidth_section(bandwidth: Dict[str, Any]) -> List[str]:
    lines: List[str] = [""]
    lines.append(
        "## Bandwidth sensitivity (model, not physical rate-limit injection)"
    )
    lines.append("")
    lines.append(f"- units: {bandwidth.get('units')}")
    cal = bandwidth.get("calibration")
    if cal:
        lines.append(
            "- calibration: n={n}, kbytes_per_s={bw}, "
            "aggregate_kbytes_per_s={agg}, median_point_kbytes_per_s={med}, "
            "points_min_kbytes_per_s={pmin}, points_max_kbytes_per_s={pmax}, "
            "mean_abs_rel_error={mean}, max_abs_rel_error={maxe}, "
            "excluded_non_positive_samples={excl}".format(
                n=_cell(cal.get("n")),
                bw=_cell(cal.get("kbytes_per_s")),
                agg=_cell(cal.get("aggregate_kbytes_per_s")),
                med=_cell(cal.get("median_point_kbytes_per_s")),
                pmin=_cell(cal.get("points_min_kbytes_per_s")),
                pmax=_cell(cal.get("points_max_kbytes_per_s")),
                mean=_cell(cal.get("mean_abs_rel_error")),
                maxe=_cell(cal.get("max_abs_rel_error")),
                excl=_cell(cal.get("excluded_non_positive_samples")),
            )
        )
    else:
        lines.append("- calibration: n/a (no worker receipts)")
    per_request = bandwidth.get("per_request") or []
    if per_request:
        lines.append("")
        lines.append(
            "| request_id | prompt_tokens | bottleneck_worker | bytes_total | "
            "compact_bytes_total | compute_ms_total | cp1_prefill_ms | "
            "crossover_kbytes_per_s_expanded | crossover_kbytes_per_s_compact |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for row in per_request:
            lines.append(
                "| {rid} | {ptok} | {bw} | {bytes_} | {compact} | {compute} | "
                "{cp1} | {xexp} | {xcomp} |".format(
                    rid=_cell(row.get("request_id")),
                    ptok=_cell(row.get("prompt_tokens")),
                    bw=_cell(row.get("bottleneck_worker")),
                    bytes_=_cell(row.get("bytes_total")),
                    compact=_cell(row.get("compact_bytes_total")),
                    compute=_cell(row.get("compute_ms_total")),
                    cp1=_cell(row.get("cp1_prefill_ms")),
                    xexp=_cell(row.get("crossover_kbytes_per_s_expanded")),
                    xcomp=_cell(row.get("crossover_kbytes_per_s_compact")),
                )
            )
        lines.append("")
        lines.append("| request_id | kbytes_per_s | expanded_ms | compact_ms |")
        lines.append("|---|---|---|---|")
        for row in per_request:
            for sweep in row.get("sweep", []):
                lines.append(
                    "| {rid} | {bw} | {exp} | {compact} |".format(
                        rid=_cell(row.get("request_id")),
                        bw=_cell(sweep.get("kbytes_per_s")),
                        exp=_cell(sweep.get("expanded_ms")),
                        compact=_cell(sweep.get("compact_ms")),
                    )
                )
    return lines


def render_overhead_markdown(report: Dict[str, Any]) -> str:
    """Render phase breakdown and worker block tables as Markdown."""
    lines: List[str] = []
    lines.append(f"# E4 overhead report ({report.get('schema')})")
    lines.append("")
    meta = report.get("meta") or {}
    if meta.get("commit"):
        lines.append(f"- commit: `{meta.get('commit')}`")
    geom = meta.get("geometry") or {}
    if geom:
        lines.append(
            "- geometry: "
            + ", ".join(f"{key}={value}" for key, value in sorted(geom.items()))
        )
    lines.append("")
    lines.append("## Phase breakdown (coordinator trace)")
    lines.append("")
    lines.append(
        "| request_id | prompt_tokens | enqueued_ms | formed_ms | "
        "prefill_accepted_ms | completed_ms | admit_ms | prefill_ms | "
        "decode_ms | total_ms |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in report.get("phase_breakdown", []):
        def fmt(value: Any) -> str:
            return "n/a" if value is None else str(value)

        lines.append(
            "| {rid} | {ptok} | {enq} | {formed} | {prefill} | {done} | "
            "{admit} | {prefill_ms} | {decode_ms} | {total} |".format(
                rid=fmt(row.get("request_id")),
                ptok=fmt(row.get("prompt_tokens")),
                enq=fmt(row.get("enqueued_ms")),
                formed=fmt(row.get("formed_ms")),
                prefill=fmt(row.get("prefill_accepted_ms")),
                done=fmt(row.get("completed_ms")),
                admit=fmt(row.get("admit_ms")),
                prefill_ms=fmt(row.get("prefill_ms")),
                decode_ms=fmt(row.get("decode_ms")),
                total=fmt(row.get("total_ms")),
            )
        )
    workers = report.get("workers") or {}
    if workers:
        lines.append("")
        lines.append("## Worker communication vs compute")
        lines.append("")
        lines.append(
            "| worker | request_id | layers | bytes_recv_total | "
            "recv_ms_total | compute_ms_total | recv/compute | compute_share |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for name in sorted(workers):
            for block in workers[name].get("blocks", []):
                def fmt2(value: Any) -> str:
                    return "n/a" if value is None else str(value)

                lines.append(
                    "| {name} | {rid} | {layers} | {bytes} | {recv} | "
                    "{compute} | {ratio} | {share} |".format(
                        name=name,
                        rid=fmt2(block.get("request_id")),
                        layers=fmt2(block.get("layers")),
                        bytes=fmt2(block.get("bytes_recv_total")),
                        recv=fmt2(block.get("recv_ms_total")),
                        compute=fmt2(block.get("compute_ms_total")),
                        ratio=fmt2(block.get("recv_compute_ratio_total")),
                        share=fmt2(block.get("compute_share")),
                    )
                )
        lines.append("")
        lines.append("## Per-layer recv/compute distribution (worker receipts)")
        lines.append("")
        lines.append(
            "| worker | request_id | layers | recv_ms_min | recv_ms_median | "
            "recv_ms_max | peak_recv_layer | compute_ms_min | "
            "compute_ms_median | compute_ms_max |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for name in sorted(workers):
            for block in workers[name].get("blocks", []):
                lines.append(
                    "| {name} | {rid} | {layers} | {rmin} | {rmed} | {rmax} | "
                    "{peak} | {cmin} | {cmed} | {cmax} |".format(
                        name=name,
                        rid=_cell(block.get("request_id")),
                        layers=_cell(block.get("layers")),
                        rmin=_cell(block.get("recv_ms_layer_min")),
                        rmed=_cell(block.get("recv_ms_layer_median")),
                        rmax=_cell(block.get("recv_ms_layer_max")),
                        peak=_cell(block.get("peak_recv_layer")),
                        cmin=_cell(block.get("compute_ms_layer_min")),
                        cmed=_cell(block.get("compute_ms_layer_median")),
                        cmax=_cell(block.get("compute_ms_layer_max")),
                    )
                )
    wire_check = report.get("wire_check")
    if wire_check:
        lines.extend(_render_wire_section(wire_check))
    bandwidth = report.get("bandwidth")
    if bandwidth:
        lines.extend(_render_bandwidth_section(bandwidth))
    lines.append("")
    return "\n".join(lines)


def write_overhead_report(
    report: Dict[str, Any],
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
) -> None:
    """Write JSON and/or Markdown overhead report files."""
    if out_json:
        parent = os.path.dirname(os.path.abspath(out_json))
        os.makedirs(parent, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
    if out_md:
        parent = os.path.dirname(os.path.abspath(out_md))
        os.makedirs(parent, exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as handle:
            handle.write(render_overhead_markdown(report))
