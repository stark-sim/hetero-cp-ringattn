"""Metric aggregation for bench harness v0 (FR-203).

Definitions (also documented in docs/METRICS.md):

* ``window_ms``: ``max(ts) - min(arrival_ms)`` over all trace arrivals and
  event timestamps, floored at 1 ms.
* ``TTFT``: ``first_token.ts_ms - arrival.ts_ms`` where ``arrival`` is the
  first ``arrival`` event for the request, falling back to
  ``trace.arrival_ms``.
* ``TPOT``: ``(finished.ts_ms - first_token.ts_ms) / (output_tokens - 1)``
  for finished requests with ``output_tokens > 1`` (otherwise excluded).
* ``goodput_per_s``: SLO-satisfying finished requests / window seconds.
  Requests without SLO thresholds count as SLO-satisfied when finished; a
  request with an SLO threshold that cannot be evaluated fails closed.
* ``percentile``: linear interpolation on sorted samples,
  ``rank = (n - 1) * p / 100``.
* Uncollected fields are reported as ``null`` (never estimated).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench import METRICS_VERSION, SCHEMA_VERSION


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (numpy-style); None for empty input."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    if p <= 0:
        return vals[0]
    if p >= 100:
        return vals[-1]
    rank = (len(vals) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(vals) - 1)
    frac = rank - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def _stat_block(values: Sequence[float]) -> Dict[str, Any]:
    vals = list(values)
    if not vals:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
        }
    return {
        "count": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": percentile(vals, 50),
        "p90": percentile(vals, 90),
        "p99": percentile(vals, 99),
    }


def _first_ts(by_type: Dict[str, List[int]], event_type: str) -> Optional[int]:
    stamps = by_type.get(event_type)
    return min(stamps) if stamps else None


def aggregate(
    trace: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate a trace + bench-event-v1 events into a metrics dict."""
    trace_ids = {str(rec["request_id"]) for rec in trace}
    by_request: Dict[str, Dict[str, List[int]]] = {}
    per_request_events: Dict[str, List[Dict[str, Any]]] = {}
    unmatched_events = 0
    all_ts: List[int] = [int(rec["arrival_ms"]) for rec in trace]

    for ev in events:
        rid = str(ev["request_id"])
        ts = int(ev["ts_ms"])
        all_ts.append(ts)
        if rid not in trace_ids:
            unmatched_events += 1
            continue
        per_request_events.setdefault(rid, []).append(ev)
        by_request.setdefault(rid, {}).setdefault(ev["event"], []).append(ts)

    if all_ts:
        window_ms = max(1, max(all_ts) - min(all_ts))
    else:
        window_ms = 1

    ttft_values: List[float] = []
    tpot_values: List[float] = []
    ttft_excluded = 0
    tpot_excluded = 0

    total = len(trace)
    finished = 0
    error = 0
    rejected = 0
    long_total = 0
    long_accepted = 0
    long_finished = 0
    slo_met = 0
    slo_violated = 0

    peak_mem_mb: Optional[float] = None
    bytes_in: Optional[float] = None
    bytes_out: Optional[float] = None
    inject_count: Optional[int] = None

    for rec in trace:
        rid = str(rec["request_id"])
        events_by_type = by_request.get(rid, {})
        req_events = per_request_events.get(rid, [])
        is_long = rec.get("kind") == "long"

        has_admitted = _first_ts(events_by_type, "admitted") is not None
        has_rejected = _first_ts(events_by_type, "rejected") is not None
        has_finished = _first_ts(events_by_type, "finished") is not None
        has_error = _first_ts(events_by_type, "error") is not None

        if is_long:
            long_total += 1
            if has_admitted or has_finished:
                long_accepted += 1
            if has_finished:
                long_finished += 1

        if has_finished:
            finished += 1
        if has_rejected:
            rejected += 1
        if has_error:
            error += 1

        arrival_ts = _first_ts(events_by_type, "arrival")
        if arrival_ts is None:
            arrival_ts = int(rec["arrival_ms"])
        first_token_ts = _first_ts(events_by_type, "first_token")
        finished_ts = _first_ts(events_by_type, "finished")

        ttft: Optional[float] = None
        if first_token_ts is not None:
            ttft = float(first_token_ts - arrival_ts)
            ttft_values.append(ttft)
        else:
            ttft_excluded += 1

        output_tokens: Optional[int] = None
        tpot: Optional[float] = None
        for ev in req_events:
            if ev["event"] == "finished":
                if "output_tokens" in ev:
                    output_tokens = int(ev["output_tokens"])
                break
        if finished_ts is not None and first_token_ts is not None:
            if output_tokens is not None and output_tokens > 1:
                tpot = (finished_ts - first_token_ts) / float(output_tokens - 1)
                tpot_values.append(tpot)
            else:
                tpot_excluded += 1
        else:
            tpot_excluded += 1

        if has_finished:
            slo_ok = True
            slo_ttft = rec.get("slo_ttft_ms")
            slo_tpot = rec.get("slo_tpot_ms")
            if slo_ttft is not None:
                if ttft is None or ttft > float(slo_ttft):
                    slo_ok = False
            if slo_tpot is not None:
                if tpot is None or tpot > float(slo_tpot):
                    slo_ok = False
            if slo_ok:
                slo_met += 1
            else:
                slo_violated += 1

        for ev in req_events:
            if "peak_mem_mb" in ev:
                val = float(ev["peak_mem_mb"])
                peak_mem_mb = val if peak_mem_mb is None else max(peak_mem_mb, val)
            if "inject_count" in ev:
                val_i = int(ev["inject_count"])
                inject_count = (
                    val_i if inject_count is None else inject_count + val_i
                )
        if has_finished:
            for ev in req_events:
                if ev["event"] != "finished":
                    continue
                if "bytes_in" in ev:
                    val_b = float(ev["bytes_in"])
                    bytes_in = val_b if bytes_in is None else bytes_in + val_b
                if "bytes_out" in ev:
                    val_b = float(ev["bytes_out"])
                    bytes_out = val_b if bytes_out is None else bytes_out + val_b
                break

    window_s = window_ms / 1000.0
    goodput_per_s = slo_met / window_s if window_s > 0 else None

    return {
        "schema_version": METRICS_VERSION,
        "event_schema_version": SCHEMA_VERSION,
        "window_ms": window_ms,
        "counts": {
            "total": total,
            "finished": finished,
            "error": error,
            "rejected": rejected,
            "completed_rate": finished / total if total else None,
            "long_total": long_total,
            "long_accepted": long_accepted,
            "long_acceptance_rate": (
                long_accepted / long_total if long_total else None
            ),
            "long_finished": long_finished,
            "long_completion_rate": (
                long_finished / long_total if long_total else None
            ),
        },
        "latency": {
            "ttft_ms": _stat_block(ttft_values),
            "tpot_ms": _stat_block(tpot_values),
        },
        "throughput": {
            "goodput_per_s": goodput_per_s,
            "slo_met": slo_met,
            "slo_violated": slo_violated,
        },
        "resources": {
            "peak_mem_mb": peak_mem_mb,
            "bytes_in": bytes_in,
            "bytes_out": bytes_out,
            "inject_count": inject_count,
        },
        "notes": {
            "ttft_excluded": ttft_excluded,
            "tpot_excluded": tpot_excluded,
            "unmatched_events": unmatched_events,
        },
    }
