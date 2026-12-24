"""Uniform ``bench-event-v1`` event schema and JSONL IO (FR-202).

Events are request-scoped, millisecond-timestamped records.  Optional payload
fields may be omitted when the runtime does not collect them; they must not be
fabricated (the aggregator reports ``null`` for uncollected metrics).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from experiments.bench import SCHEMA_VERSION

EVENT_TYPES = (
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

REQUIRED_FIELDS = ("v", "ts_ms", "request_id", "event")

OPTIONAL_FIELDS = (
    "kind",          # "short" | "long"
    "domain",        # worker/domain label, e.g. "mac-mps:0"
    "tokens",        # generic token count for this event (e.g. prompt tokens)
    "prompt_tokens",  # prompt token count (optional on arrival)
    "output_tokens",  # generated token count (on finished)
    "bytes_in",      # KV / wire bytes received for this request
    "bytes_out",     # KV / wire bytes sent for this request
    "peak_mem_mb",   # observed peak device memory (MB)
    "inject_count",  # number of injected peer blocks / probes
    "error",         # error message for event == "error"
    "reason",        # reject/other reason text
)

_ALLOWED_FIELDS = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
_INT_FIELDS = ("ts_ms", "tokens", "prompt_tokens", "output_tokens", "inject_count")
_NUM_FIELDS = ("bytes_in", "bytes_out", "peak_mem_mb")


class EventValidationError(ValueError):
    """Raised when an event violates the bench-event-v1 schema."""


def make_event(
    request_id: str,
    event: str,
    ts_ms: int,
    v: str = SCHEMA_VERSION,
    **payload: Any,
) -> Dict[str, Any]:
    """Build and validate one event; payload keys must be known optional fields."""
    for key in payload:
        if key not in OPTIONAL_FIELDS:
            raise EventValidationError(f"unknown event field: {key!r}")
    ev: Dict[str, Any] = {
        "v": v,
        "ts_ms": ts_ms,
        "request_id": request_id,
        "event": event,
    }
    for key, val in payload.items():
        if val is not None:
            ev[key] = val
    validate_event(ev)
    return ev


def validate_event(ev: Any) -> Dict[str, Any]:
    """Validate one event dict; returns the event on success."""
    if not isinstance(ev, dict):
        raise EventValidationError("event must be a JSON object")
    unknown = set(ev) - _ALLOWED_FIELDS
    if unknown:
        raise EventValidationError(
            "unknown event field(s): " + ", ".join(sorted(unknown))
        )
    for field_name in REQUIRED_FIELDS:
        if field_name not in ev:
            raise EventValidationError(f"missing required field: {field_name!r}")
    if ev["v"] != SCHEMA_VERSION:
        raise EventValidationError(
            f"unsupported schema version {ev['v']!r}; expected {SCHEMA_VERSION!r}"
        )
    if ev["event"] not in EVENT_TYPES:
        raise EventValidationError(f"unknown event type: {ev['event']!r}")
    if not isinstance(ev["request_id"], str) or not ev["request_id"]:
        raise EventValidationError("request_id must be a non-empty string")
    for field_name in _INT_FIELDS:
        if field_name in ev:
            val = ev[field_name]
            if isinstance(val, bool) or not isinstance(val, int):
                raise EventValidationError(f"{field_name} must be an integer")
            if field_name != "ts_ms" and val < 0:
                raise EventValidationError(f"{field_name} must be >= 0")
    if ev["ts_ms"] < 0:
        raise EventValidationError("ts_ms must be >= 0")
    for field_name in _NUM_FIELDS:
        if field_name in ev:
            val = ev[field_name]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise EventValidationError(f"{field_name} must be a number")
            if val < 0:
                raise EventValidationError(f"{field_name} must be >= 0")
    if "kind" in ev and ev["kind"] not in ("short", "long"):
        raise EventValidationError("kind must be 'short' or 'long'")
    for field_name in ("domain", "error", "reason"):
        if field_name in ev and not isinstance(ev[field_name], str):
            raise EventValidationError(f"{field_name} must be a string")
    return ev


def events_to_jsonl(events: Iterable[Dict[str, Any]]) -> str:
    """Serialize events deterministically (sorted keys, compact JSONL)."""
    lines = []
    for ev in events:
        validate_event(ev)
        lines.append(json.dumps(ev, sort_keys=True, separators=(",", ":")))
    return "\n".join(lines) + ("\n" if lines else "")


def write_events(path: str, events: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and write events as JSONL; returns the validated list."""
    validated: List[Dict[str, Any]] = [validate_event(ev) for ev in events]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(events_to_jsonl(validated))
    return validated


def load_events(path: str) -> List[Dict[str, Any]]:
    """Load and validate events from a JSONL file."""
    events: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                ev: Optional[Any] = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EventValidationError(
                    f"{path}:{lineno}: invalid JSON: {exc}"
                ) from exc
            try:
                events.append(validate_event(ev))
            except EventValidationError as exc:
                raise EventValidationError(f"{path}:{lineno}: {exc}") from exc
    return events
