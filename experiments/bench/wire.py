"""E4 GQA wire bytes + bandwidth sensitivity model (FR-602).

Pure stdlib helpers that turn Qwen2-0.5B geometry and measured ring worker
receipts into:

* compact KV wire bytes vs attention-head-expanded wire bytes (observed 7x),
* an effective-bandwidth calibration through the origin from (bytes, recv_ms)
  samples,
* a linear ring-time model, a bandwidth sweep and the crossover bandwidth
  against a compute-only baseline (CP=1 prefill).

The bandwidth sweep is a *model* calibrated on measured points; it is not a
physical rate-limit injection (no root / link shaper is available).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_WIRE_GEOMETRY: Dict[str, int] = {
    "layers": 24,
    "heads": 14,
    "kv_heads": 2,
    "head_dim": 64,
    "elem_bytes": 2,
}

DEFAULT_SWEEP_KBYTES_PER_S: Tuple[int, ...] = (
    50,
    100,
    150,
    200,
    500,
    1000,
    10000,
    100000,
)

UNITS_NOTE = "kbytes_per_s = 10^3 bytes/s"


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def kv_bytes_per_token_per_layer(
    num_kv_heads: int, head_dim: int, element_size_bytes: int
) -> int:
    """Compact KV bytes per token per layer: 2 * kv_heads * head_dim * elem."""
    return (
        2
        * _pos_int(num_kv_heads, "num_kv_heads")
        * _pos_int(head_dim, "head_dim")
        * _pos_int(element_size_bytes, "element_size_bytes")
    )


def gqa_wire_expansion(num_attention_heads: int, num_kv_heads: int) -> int:
    """Attention-head / KV-head ratio (must divide evenly)."""
    heads = _pos_int(num_attention_heads, "num_attention_heads")
    kv_heads = _pos_int(num_kv_heads, "num_kv_heads")
    if heads % kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({heads}) must be divisible by "
            f"num_kv_heads ({kv_heads})"
        )
    return heads // kv_heads


def wire_bytes_per_token_per_layer(
    expansion: int,
    num_kv_heads: int,
    head_dim: int,
    element_size_bytes: int,
) -> int:
    """Wire bytes per token per layer under a given head expansion factor."""
    return _pos_int(expansion, "expansion") * kv_bytes_per_token_per_layer(
        num_kv_heads, head_dim, element_size_bytes
    )


def wire_bytes_per_hop(
    peer_tokens: int,
    expansion: int,
    num_kv_heads: int,
    head_dim: int,
    element_size_bytes: int,
) -> int:
    """One layer, one direction hop bytes for a peer chunk of peer_tokens."""
    return _pos_int(peer_tokens, "peer_tokens") * wire_bytes_per_token_per_layer(
        expansion, num_kv_heads, head_dim, element_size_bytes
    )


def infer_observed_expansion(
    observed_bytes: int,
    peer_tokens: int,
    compact_bytes_per_token_per_layer: int,
) -> float:
    """Observed bytes divided by compact bytes for the same token count."""
    if observed_bytes <= 0:
        raise ValueError(f"observed_bytes must be > 0, got {observed_bytes!r}")
    tokens = _pos_int(peer_tokens, "peer_tokens")
    compact = _pos_int(
        compact_bytes_per_token_per_layer,
        "compact_bytes_per_token_per_layer",
    )
    return observed_bytes / (tokens * compact)


def decode_step_bytes(
    layers_owned: int,
    expansion: int,
    num_kv_heads: int,
    head_dim: int,
    element_size_bytes: int,
) -> int:
    """Model-derived bytes sent per domain for one 1-token decode step."""
    return _pos_int(layers_owned, "layers_owned") * wire_bytes_per_token_per_layer(
        expansion, num_kv_heads, head_dim, element_size_bytes
    )


def calibrate_bandwidth(
    samples: Sequence[Tuple[float, float]]
) -> Dict[str, Any]:
    """Through-origin least-squares fit of bytes_per_s from (bytes, recv_ms).

    Model: recv_s = bytes / bytes_per_s.  The fit minimises sum((t - b/V)^2)
    over V, giving V = sum(b^2) / sum(b * t).
    """
    if not samples:
        raise ValueError("samples must be non-empty")
    parsed: List[Tuple[float, float]] = []
    for idx, (nbytes, recv_ms) in enumerate(samples):
        b = float(nbytes)
        t = float(recv_ms)
        if b <= 0.0 or t <= 0.0:
            raise ValueError(
                f"sample {idx}: bytes and recv_ms must be > 0, got "
                f"({nbytes!r}, {recv_ms!r})"
            )
        parsed.append((b, t / 1000.0))
    denom = sum(b * b for b, _ in parsed)
    num = sum(b * t_s for b, t_s in parsed)
    bytes_per_s = denom / num
    points = [b / t_s for b, t_s in parsed]
    sorted_points = sorted(points)
    mid = len(sorted_points) // 2
    if len(sorted_points) % 2 == 1:
        median_point = sorted_points[mid]
    else:
        median_point = (sorted_points[mid - 1] + sorted_points[mid]) / 2.0
    total_bytes = sum(b for b, _ in parsed)
    total_s = sum(t_s for _, t_s in parsed)
    aggregate_bytes_per_s = total_bytes / total_s
    rel_errors = []
    for b, t_s in parsed:
        actual_ms = t_s * 1000.0
        pred_ms = b / bytes_per_s * 1000.0
        rel_errors.append(abs(pred_ms - actual_ms) / actual_ms)
    return {
        "n": len(parsed),
        "bytes_per_s": round(bytes_per_s, 3),
        "kbytes_per_s": round(bytes_per_s / 1000.0, 3),
        "aggregate_bytes_per_s": round(aggregate_bytes_per_s, 3),
        "aggregate_kbytes_per_s": round(aggregate_bytes_per_s / 1000.0, 3),
        "median_point_kbytes_per_s": round(median_point / 1000.0, 3),
        "points_kbytes_per_s": [round(p / 1000.0, 3) for p in points],
        "points_min_kbytes_per_s": round(min(points) / 1000.0, 3),
        "points_max_kbytes_per_s": round(max(points) / 1000.0, 3),
        "mean_abs_rel_error": round(sum(rel_errors) / len(rel_errors), 6),
        "max_abs_rel_error": round(max(rel_errors), 6),
    }


def predict_ring_ms(bytes_total: float, compute_ms: float, bytes_per_s: float) -> float:
    """Linear model: transfer time (bytes / bandwidth) + compute floor."""
    if bytes_total < 0:
        raise ValueError(f"bytes_total must be >= 0, got {bytes_total!r}")
    if compute_ms < 0:
        raise ValueError(f"compute_ms must be >= 0, got {compute_ms!r}")
    if bytes_per_s <= 0:
        raise ValueError(f"bytes_per_s must be > 0, got {bytes_per_s!r}")
    return float(bytes_total) / float(bytes_per_s) * 1000.0 + float(compute_ms)


def sweep_bandwidth(
    bytes_total: float,
    compute_ms: float,
    bandwidths_kbytes_per_s: Sequence[float] = DEFAULT_SWEEP_KBYTES_PER_S,
) -> List[Dict[str, Any]]:
    """Predicted ring time across bandwidths (10^3 bytes/s)."""
    if not bandwidths_kbytes_per_s:
        raise ValueError("bandwidths_kbytes_per_s must be non-empty")
    rows: List[Dict[str, Any]] = []
    for bw in bandwidths_kbytes_per_s:
        bw_f = float(bw)
        if bw_f <= 0.0:
            raise ValueError(f"bandwidth must be > 0, got {bw!r}")
        rows.append(
            {
                "kbytes_per_s": bw_f,
                "pred_ms": round(predict_ring_ms(bytes_total, compute_ms, bw_f * 1000.0), 3),
            }
        )
    return rows


def crossover_bandwidth_kbytes_per_s(
    bytes_total: float,
    compute_ms: float,
    baseline_ms: float,
) -> Optional[float]:
    """Bandwidth where ring time equals baseline_ms; None if compute-bound.

    Answers ``bytes_total / bw + compute_ms == baseline_ms``.  Returning
    ``None`` means ``baseline_ms <= compute_ms`` so no finite bandwidth makes
    the ring outperform the baseline.
    """
    if bytes_total <= 0:
        raise ValueError(f"bytes_total must be > 0, got {bytes_total!r}")
    if compute_ms < 0:
        raise ValueError(f"compute_ms must be >= 0, got {compute_ms!r}")
    if baseline_ms <= 0:
        raise ValueError(f"baseline_ms must be > 0, got {baseline_ms!r}")
    if baseline_ms <= compute_ms:
        return None
    return round(float(bytes_total) / (float(baseline_ms) - float(compute_ms)), 3)


def geometry_derived(geom: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Validate geometry and return derived wire constants."""
    merged = dict(DEFAULT_WIRE_GEOMETRY)
    if geom:
        merged.update(geom)
    layers = _pos_int(merged["layers"], "layers")
    heads = _pos_int(merged["heads"], "heads")
    kv_heads = _pos_int(merged["kv_heads"], "kv_heads")
    head_dim = _pos_int(merged["head_dim"], "head_dim")
    elem_bytes = _pos_int(merged["elem_bytes"], "elem_bytes")
    bptpl = kv_bytes_per_token_per_layer(kv_heads, head_dim, elem_bytes)
    expansion = gqa_wire_expansion(heads, kv_heads)
    expanded_bptpl = wire_bytes_per_token_per_layer(
        expansion, kv_heads, head_dim, elem_bytes
    )
    return {
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "elem_bytes": elem_bytes,
        "bytes_per_token_per_layer_kv": bptpl,
        "gqa_expansion": expansion,
        "wire_bytes_per_token_per_layer_expanded": expanded_bptpl,
    }


def check_wire_for_block(
    observed_bytes_total: int,
    layers: int,
    derived: Dict[str, int],
) -> Dict[str, Any]:
    """Compare one worker block's observed bytes to expanded/compact models."""
    n_layers = _pos_int(layers, "layers")
    if observed_bytes_total <= 0:
        raise ValueError(
            f"observed_bytes_total must be > 0, got {observed_bytes_total!r}"
        )
    expanded_bptpl = derived["wire_bytes_per_token_per_layer_expanded"]
    compact_bptpl = derived["bytes_per_token_per_layer_kv"]
    observed_per_layer = observed_bytes_total / n_layers
    inferred = observed_per_layer / expanded_bptpl
    inferred_int = int(round(inferred))
    is_integer = inferred_int >= 1 and abs(inferred - inferred_int) < 1e-9
    if is_integer:
        peer_tokens: Optional[int] = inferred_int
        expanded_model = peer_tokens * expanded_bptpl
        compact_model = peer_tokens * compact_bptpl
        observed_expansion: Optional[float] = round(
            observed_per_layer / (peer_tokens * compact_bptpl), 6
        )
        matches = abs(expanded_model - observed_per_layer) < 1e-6
    else:
        peer_tokens = None
        expanded_model = None
        compact_model = None
        observed_expansion = None
        matches = False
    return {
        "observed_bytes_per_layer": round(observed_per_layer, 3),
        "inferred_peer_tokens": peer_tokens,
        "expanded_model_bytes_per_layer": expanded_model,
        "expanded_model_bytes_total": (
            expanded_model * n_layers if expanded_model is not None else None
        ),
        "compact_model_bytes_per_layer": compact_model,
        "compact_model_bytes_total": (
            compact_model * n_layers if compact_model is not None else None
        ),
        "observed_expansion": observed_expansion,
        "expanded_matches": matches,
    }


def build_wire_section(
    worker_receipts_by_name: Dict[str, List[Dict[str, Any]]],
    worker_summaries_by_name: Dict[str, List[Dict[str, Any]]],
    trace_records: List[Dict[str, Any]],
    geometry: Optional[Dict[str, int]] = None,
    cp1_trace: Optional[List[Dict[str, Any]]] = None,
    bandwidths_kbytes_per_s: Sequence[float] = DEFAULT_SWEEP_KBYTES_PER_S,
) -> Dict[str, Any]:
    """Build ``wire_check`` and ``bandwidth`` report sections."""
    derived = geometry_derived(geometry)
    expanded_bptpl = derived["wire_bytes_per_token_per_layer_expanded"]

    per_worker: Dict[str, List[Dict[str, Any]]] = {}
    all_match = True
    seen_any = False
    for name in sorted(worker_summaries_by_name):
        rows = []
        for block in worker_summaries_by_name[name]:
            seen_any = True
            checked = check_wire_for_block(
                int(block["bytes_recv_total"]), int(block["layers"]), derived
            )
            if not checked["expanded_matches"]:
                all_match = False
            row = {
                "request_id": block.get("request_id"),
                "layers": block.get("layers"),
                "observed_bytes_total": block["bytes_recv_total"],
            }
            row.update(checked)
            rows.append(row)
        per_worker[name] = rows

    # Decode wire bytes are model-derived: worker logs only emit sends/recvs
    # counts for StationaryDecode (starter_layers/finisher_layers), no bytes.
    layers = derived["layers"]
    owned = layers // 2 if layers % 2 == 0 else None
    decode_model = {
        "layers_owned_per_domain": owned,
        "expanded_bytes_per_domain_per_step": (
            decode_step_bytes(
                owned,
                derived["gqa_expansion"],
                derived["kv_heads"],
                derived["head_dim"],
                derived["elem_bytes"],
            )
            if owned
            else None
        ),
        "compact_bytes_per_domain_per_step": (
            owned * derived["bytes_per_token_per_layer_kv"] if owned else None
        ),
        "note": "model derived; worker log has StationaryDecode sends/recvs counts only",
    }

    prompt_by_id = {
        rec["request_id"]: rec.get("prompt_tokens")
        for rec in trace_records
        if "request_id" in rec
    }
    chunk_sum_checks: List[Dict[str, Any]] = []
    worker_names = sorted(per_worker)
    if len(worker_names) == 2:
        first, second = per_worker[worker_names[0]], per_worker[worker_names[1]]
        if len(first) == len(second):
            for a, b in zip(first, second):
                rid = a.get("request_id")
                prompt_tokens = prompt_by_id.get(rid)
                ta = a.get("inferred_peer_tokens")
                tb = b.get("inferred_peer_tokens")
                if ta is not None and tb is not None and prompt_tokens is not None:
                    total = ta + tb
                    chunk_sum_checks.append(
                        {
                            "request_id": rid,
                            "prompt_tokens": prompt_tokens,
                            "peer_tokens_sum": total,
                            "matches": total == prompt_tokens,
                        }
                    )
    chunk_sum_ok: Optional[bool] = None
    if chunk_sum_checks:
        chunk_sum_ok = all(item["matches"] for item in chunk_sum_checks)

    wire_check: Dict[str, Any] = {
        "bytes_per_token_per_layer_kv": derived["bytes_per_token_per_layer_kv"],
        "gqa_expansion": derived["gqa_expansion"],
        "wire_bytes_per_token_per_layer_expanded": expanded_bptpl,
        "per_worker": per_worker,
        "expanded_matches": bool(seen_any and all_match),
        "two_worker_chunk_sum": chunk_sum_checks,
        "two_worker_chunk_sum_matches": chunk_sum_ok,
        "decode_model": decode_model,
    }

    samples: List[Tuple[float, float]] = []
    excluded_non_positive = 0
    for name in sorted(worker_receipts_by_name):
        for receipt in worker_receipts_by_name[name]:
            micro = float(receipt["micro_blocks"])
            nbytes = receipt["bytes"] * micro
            recv_ms = receipt["recv_ms"] * micro
            # Real worker logs round sub-0.01ms layer receipts to 0.00ms;
            # those points carry no bandwidth information and are excluded.
            if nbytes <= 0.0 or recv_ms <= 0.0:
                excluded_non_positive += 1
                continue
            samples.append((nbytes, recv_ms))
    calibration = calibrate_bandwidth(samples) if samples else None
    if calibration is not None:
        calibration["excluded_non_positive_samples"] = excluded_non_positive

    cp1_prefill_by_id: Dict[Any, Optional[int]] = {}
    if cp1_trace:
        for rec in cp1_trace:
            if "request_id" not in rec:
                continue
            formed = rec.get("group_formed_elapsed_ms") or 0
            prefill = rec.get("prefill_accepted_elapsed_ms") or 0
            cp1_prefill_by_id[rec["request_id"]] = (
                int(prefill) - int(formed) if formed > 0 and prefill >= formed else None
            )

    # Per-request sweep uses the bottleneck worker (largest bytes received).
    per_request: List[Dict[str, Any]] = []
    if worker_names:
        base_rows = per_worker[worker_names[0]]
        for idx, base in enumerate(base_rows):
            rid = base.get("request_id")
            candidates = []
            for name in worker_names:
                rows = per_worker[name]
                if idx < len(rows):
                    candidates.append((rows[idx]["observed_bytes_total"], name, rows[idx]))
            if not candidates:
                continue
            candidates.sort(key=lambda item: (-item[0], item[1]))
            bytes_total = candidates[0][0]
            bottleneck_worker = candidates[0][1]
            summary_block = next(
                (
                    blk
                    for blk in worker_summaries_by_name[bottleneck_worker]
                    if blk.get("request_id") == rid
                ),
                None,
            )
            compute_ms = float(summary_block["compute_ms_total"]) if summary_block else 0.0
            compact_bytes_total = int(
                round(bytes_total * derived["bytes_per_token_per_layer_kv"] / expanded_bptpl)
            )
            cp1_baseline = cp1_prefill_by_id.get(rid)
            sweep_rows = []
            for bw in bandwidths_kbytes_per_s:
                bw_f = float(bw)
                sweep_rows.append(
                    {
                        "kbytes_per_s": bw_f,
                        "expanded_ms": round(
                            predict_ring_ms(bytes_total, compute_ms, bw_f * 1000.0), 3
                        ),
                        "compact_ms": round(
                            predict_ring_ms(compact_bytes_total, compute_ms, bw_f * 1000.0),
                            3,
                        ),
                    }
                )
            per_request.append(
                {
                    "request_id": rid,
                    "prompt_tokens": prompt_by_id.get(rid),
                    "bottleneck_worker": bottleneck_worker,
                    "bytes_total": bytes_total,
                    "compact_bytes_total": compact_bytes_total,
                    "compute_ms_total": round(compute_ms, 3),
                    "cp1_prefill_ms": cp1_baseline,
                    "crossover_kbytes_per_s_expanded": (
                        crossover_bandwidth_kbytes_per_s(bytes_total, compute_ms, float(cp1_baseline))
                        if cp1_baseline is not None
                        else None
                    ),
                    "crossover_kbytes_per_s_compact": (
                        crossover_bandwidth_kbytes_per_s(
                            compact_bytes_total, compute_ms, float(cp1_baseline)
                        )
                        if cp1_baseline is not None
                        else None
                    ),
                    "sweep": sweep_rows,
                }
            )

    bandwidth: Dict[str, Any] = {
        "units": UNITS_NOTE,
        "calibration": calibration,
        "calibration_excluded_samples": excluded_non_positive,
        "per_request": per_request,
        "sweep_bandwidths_kbytes_per_s": [float(b) for b in bandwidths_kbytes_per_s],
    }
    return {"wire_check": wire_check, "bandwidth": bandwidth}
