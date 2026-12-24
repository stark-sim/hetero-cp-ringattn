"""Deterministic *synthetic* event generator for pipeline tests and demos.

WARNING: these events are NOT runtime measurements.  Latencies and resource
numbers come from a simple deterministic model and must never be reported as
benchmark results.  The CLI demo tags its report with
``data_source=synthetic-fixture``.  Real runtime instrumentation is wired in
``003-scheduler-v1``.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence

from experiments.bench.schema import make_event, validate_event

_EVENT_ORDER = {
    name: idx
    for idx, name in enumerate(
        (
            "arrival",
            "admitted",
            "rejected",
            "prefill_start",
            "prefill_end",
            "first_token",
            "decode_start",
            "decode_end",
            "finished",
            "error",
        )
    )
}


def synthesize_events(
    trace: Sequence[Dict[str, Any]],
    seed: int = 0,
    *,
    reject_ratio: float = 0.05,
    error_ratio: float = 0.02,
    base_prefill_ms: float = 20.0,
    prefill_ms_per_1k_tokens: float = 40.0,
    decode_ms_per_token: float = 15.0,
    peak_mem_mb: float = 512.0,
) -> List[Dict[str, Any]]:
    """Build synthetic bench-event-v1 events for a trace (fixture only)."""
    rng = random.Random(seed)
    events: List[Dict[str, Any]] = []
    for rec in trace:
        rid = str(rec["request_id"])
        arrival = int(rec["arrival_ms"])
        kind = rec.get("kind", "short")
        prompt_tokens = int(rec["prompt_tokens"])
        max_out = int(rec["max_output_tokens"])

        events.append(
            make_event(rid, "arrival", arrival, kind=kind, domain="synthetic:0")
        )
        if rng.random() < reject_ratio:
            events.append(
                make_event(
                    rid,
                    "rejected",
                    arrival + 5,
                    reason="capacity",
                    domain="synthetic:0",
                )
            )
            continue

        admitted = arrival + 2
        events.append(make_event(rid, "admitted", admitted, domain="synthetic:0"))
        prefill_start = admitted + 1
        prefill_ms = base_prefill_ms + prefill_ms_per_1k_tokens * (
            prompt_tokens / 1000.0
        )
        prefill_end = prefill_start + int(round(prefill_ms))
        events.append(
            make_event(
                rid,
                "prefill_start",
                prefill_start,
                tokens=prompt_tokens,
                domain="synthetic:0",
            )
        )
        events.append(
            make_event(
                rid, "prefill_end", prefill_end, domain="synthetic:0"
            )
        )
        first_token = prefill_end + 2
        events.append(
            make_event(
                rid, "first_token", first_token, domain="synthetic:0"
            )
        )
        if rng.random() < error_ratio:
            events.append(
                make_event(
                    rid,
                    "error",
                    first_token + 10,
                    error="synthetic-fault",
                    domain="synthetic:0",
                )
            )
            continue

        output_tokens = rng.randint(1, max(1, max_out))
        decode_start = first_token + 1
        decode_end = decode_start + int(
            round(max(0, output_tokens - 1) * decode_ms_per_token)
        )
        finished = decode_end
        events.append(make_event(rid, "decode_start", decode_start, domain="synthetic:0"))
        events.append(make_event(rid, "decode_end", decode_end, domain="synthetic:0"))
        events.append(
            make_event(
                rid,
                "finished",
                finished,
                output_tokens=output_tokens,
                bytes_in=prompt_tokens * 2 * 24 * 64,
                bytes_out=output_tokens * 2 * 24 * 64,
                peak_mem_mb=peak_mem_mb,
                inject_count=0,
                domain="synthetic:0",
            )
        )

    events.sort(
        key=lambda ev: (
            int(ev["ts_ms"]),
            str(ev["request_id"]),
            _EVENT_ORDER.get(ev["event"], 99),
        )
    )
    for ev in events:
        validate_event(ev)
    return events
