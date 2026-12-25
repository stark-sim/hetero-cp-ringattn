"""Runtime event producer: coordinator RequestTrace -> bench-event-v1 (FR-501).

Mapping (see docs/specs/005-e2-dispatch-comparison/spec.md):

* ``arrival`` always at ``enqueued_elapsed_ms``;
* rejected records (``group_state == "rejected"`` or non-empty
  ``reject_reason``; note they also carry ``error``) yield ``rejected`` at
  ``completed_elapsed_ms`` (falling back to enqueued) and never ``error``;
* non-rejected records with a group/prefill boundary yield ``admitted`` at
  ``group_formed_elapsed_ms`` (falling back to ``prefill_accepted_elapsed_ms``);
* non-rejected records with ``prefill_accepted_elapsed_ms > 0`` yield
  ``first_token`` at ``prefill_accepted_elapsed_ms`` -- NOT at
  ``first_token_elapsed_ms``, which is stamped after the first decode step
  returns (i.e. the second token);
* non-rejected records with ``error`` yield ``error`` at completed;
* non-rejected, error-free records with ``finish_reason`` yield ``finished``
  with ``output_tokens = decode_steps + 1``.

Not emitted: ``prefill_start/prefill_end`` and ``decode_start/decode_end`` (the
trace has no independent timestamps for them) and ``bytes_in/bytes_out`` (the
trace only records device KV reservation bytes, not wire bytes).  Uncollected
values stay absent so metrics/reports render ``null``/``n/a``.

All timestamps share the coordinator elapsed clock, shifted so the earliest
matched ``arrival`` lands on the earliest trace ``arrival_ms``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple, Union

from experiments.bench.schema import make_event

IdMap = Union[Dict[Any, Any], List[Dict[str, Any]]]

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


def _to_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _ms(rec: Dict[str, Any], key: str) -> int:
    val = rec.get(key)
    return 0 if val is None else _to_int(val, key)


def _load_jsonl_objects(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{lineno}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{lineno}: record must be a JSON object")
            records.append(rec)
    return records


def load_coord_trace(path: str) -> List[Dict[str, Any]]:
    """Load coordinator ``--trace-jsonl`` records."""
    records = _load_jsonl_objects(path)
    for idx, rec in enumerate(records):
        if "request_id" not in rec:
            raise ValueError(f"{path}: record #{idx + 1} missing 'request_id'")
    return records


def load_request_map(path: str) -> List[Dict[str, Any]]:
    """Load driver ``request_map.jsonl`` rows."""
    return _load_jsonl_objects(path)


def _normalize_id_map(id_map: Optional[IdMap]) -> Optional[Dict[int, str]]:
    if id_map is None:
        return None
    out: Dict[int, str] = {}
    if isinstance(id_map, dict):
        for coord_id, trace_id in id_map.items():
            if coord_id is None or trace_id is None:
                continue
            out[_to_int(coord_id, "coord_request_id")] = str(trace_id)
        return out
    for row in id_map:
        if not isinstance(row, dict):
            raise ValueError("id_map rows must be JSON objects")
        trace_id = row.get("trace_request_id")
        coord_id = row.get("coord_request_id")
        if trace_id is None or coord_id is None:
            continue
        out[_to_int(coord_id, "coord_request_id")] = str(trace_id)
    return out


def _match(
    trace_records: List[Dict[str, Any]],
    coord_records: List[Dict[str, Any]],
    id_map: Optional[IdMap],
) -> Tuple[List[Tuple[str, Dict[str, Any], Dict[str, Any]]], int]:
    trace_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in trace_records:
        trace_by_id[str(rec["request_id"])] = rec
    mapping = _normalize_id_map(id_map)
    matched: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    skipped = 0
    for coord in coord_records:
        if "request_id" not in coord:
            raise ValueError("coordinator record missing 'request_id'")
        coord_id = _to_int(coord["request_id"], "coordinator request_id")
        if mapping is None:
            trace_id = f"r{coord_id - 1:05d}"
        elif coord_id in mapping:
            trace_id = mapping[coord_id]
        else:
            skipped += 1
            continue
        trace_rec = trace_by_id.get(trace_id)
        if trace_rec is None:
            skipped += 1
            continue
        matched.append((trace_id, trace_rec, coord))
    return matched, skipped


def coord_trace_to_events_with_stats(
    trace_records: List[Dict[str, Any]],
    coord_records: List[Dict[str, Any]],
    id_map: Optional[IdMap] = None,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Convert coordinator trace records to validated events plus counts.

    Returns ``(events, matched, skipped)`` where ``matched`` is the number of
    coordinator records mapped onto the trace and ``skipped`` is the number
    of coordinator records that could not be mapped.
    """
    matched, skipped = _match(trace_records, coord_records, id_map)
    if not matched:
        return [], 0, skipped

    first_trace_arrival_ms = min(int(rec["arrival_ms"]) for rec in trace_records)
    min_enqueued = min(
        _ms(coord, "enqueued_elapsed_ms") for _, _, coord in matched
    )
    offset = first_trace_arrival_ms - min_enqueued

    def _ts(raw_ms: int) -> int:
        return raw_ms + offset

    events: List[Dict[str, Any]] = []
    for trace_id, trace_rec, coord in matched:
        enqueued = _ms(coord, "enqueued_elapsed_ms")
        completed = _ms(coord, "completed_elapsed_ms")
        if completed <= 0:
            completed = enqueued
        formed = _ms(coord, "group_formed_elapsed_ms")
        prefill_accepted = _ms(coord, "prefill_accepted_elapsed_ms")
        decode_steps = _ms(coord, "decode_steps")
        reject_reason = coord.get("reject_reason")
        error = coord.get("error")
        finish_reason = coord.get("finish_reason")
        is_rejected = coord.get("group_state") == "rejected" or bool(
            reject_reason
        )

        prompt_tokens = (
            _to_int(trace_rec["prompt_tokens"], "prompt_tokens")
            if "prompt_tokens" in trace_rec
            else None
        )
        events.append(
            make_event(
                trace_id,
                "arrival",
                _ts(enqueued),
                kind=trace_rec.get("kind"),
                prompt_tokens=prompt_tokens,
            )
        )

        if is_rejected:
            events.append(
                make_event(
                    trace_id,
                    "rejected",
                    _ts(completed),
                    reason=str(reject_reason) if reject_reason else "rejected",
                )
            )
            continue

        if formed > 0 or prefill_accepted > 0:
            admitted_raw = formed if formed > 0 else prefill_accepted
            events.append(make_event(trace_id, "admitted", _ts(admitted_raw)))
        if prefill_accepted > 0:
            events.append(
                make_event(trace_id, "first_token", _ts(prefill_accepted))
            )
        if error:
            events.append(
                make_event(trace_id, "error", _ts(completed), error=str(error))
            )
            continue
        if finish_reason:
            events.append(
                make_event(
                    trace_id,
                    "finished",
                    _ts(completed),
                    output_tokens=decode_steps + 1,
                )
            )

    events.sort(
        key=lambda ev: (
            int(ev["ts_ms"]),
            str(ev["request_id"]),
            _EVENT_ORDER.get(ev["event"], 99),
        )
    )
    return events, len(matched), skipped


def coord_trace_to_events(
    trace_records: List[Dict[str, Any]],
    coord_records: List[Dict[str, Any]],
    id_map: Optional[IdMap] = None,
) -> List[Dict[str, Any]]:
    """Convert coordinator RequestTrace records to bench-event-v1 events."""
    events, _, _ = coord_trace_to_events_with_stats(
        trace_records, coord_records, id_map=id_map
    )
    return events
