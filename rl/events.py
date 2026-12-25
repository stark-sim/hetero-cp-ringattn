"""FR-702 rl-event-v0: event constructors, validators and JSONL (de)serialisation.

Eight event kinds (all events carry schema/seq/ts_ms/kind):
  lease_grant, lease_release, rollout_start, rollout_finish,
  sample_discard_stale, learner_step_start, learner_step_finish, version_publish

`validate_event` rejects unknown kinds, missing/mistyped fields and seq
mismatches; `validate_stream` additionally enforces seq=0,1,2... and
non-decreasing ts_ms.  Extra fields are permitted (forward compatible).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from rl import EVENT_SCHEMA_VERSION

EVENT_KINDS = (
    "lease_grant",
    "lease_release",
    "rollout_start",
    "rollout_finish",
    "sample_discard_stale",
    "learner_step_start",
    "learner_step_finish",
    "version_publish",
)

EVENT_FIELDS = {
    "lease_grant": ("lease_id", "worker_id", "version", "prompt_ids", "ttl_ms"),
    "lease_release": ("lease_id", "worker_id"),
    "rollout_start": ("sample_id", "lease_id", "worker_id", "prompt_id", "policy_version"),
    "rollout_finish": (
        "sample_id", "lease_id", "worker_id", "prompt_id", "policy_version",
        "completion", "reward", "parse_ok",
    ),
    "sample_discard_stale": ("sample_id", "policy_version", "consume_version", "lag"),
    "learner_step_start": ("step", "consume_version", "sample_ids"),
    "learner_step_finish": ("step", "train_reward_mean", "n_samples", "busy_ms"),
    "version_publish": ("version", "parent_version", "adapter_sha256", "train_steps"),
}

_STR_FIELDS = frozenset(["lease_id", "worker_id", "prompt_id", "sample_id", "completion", "adapter_sha256"])
_INT_FIELDS = frozenset([
    "version", "policy_version", "consume_version", "ttl_ms", "lag",
    "step", "n_samples", "busy_ms", "train_steps",
])
_NUM_FIELDS = frozenset(["reward", "train_reward_mean"])
_BOOL_FIELDS = frozenset(["parse_ok"])
_LIST_FIELDS = frozenset(["prompt_ids", "sample_ids"])


class EventError(ValueError):
    """Raised when an rl-event-v0 event or stream violates the schema."""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_field(kind: str, field: str, value: Any) -> None:
    if field in _STR_FIELDS:
        if not isinstance(value, str):
            raise EventError("%s.%s must be str, got %s" % (kind, field, type(value).__name__))
    elif field in _INT_FIELDS:
        if not _is_int(value) or value < 0:
            raise EventError("%s.%s must be int >= 0, got %r" % (kind, field, value))
    elif field in _NUM_FIELDS:
        if not _is_num(value):
            raise EventError("%s.%s must be number, got %r" % (kind, field, value))
    elif field in _BOOL_FIELDS:
        if not isinstance(value, bool):
            raise EventError("%s.%s must be bool, got %r" % (kind, field, value))
    elif field in _LIST_FIELDS:
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise EventError("%s.%s must be list[str], got %r" % (kind, field, value))
    elif field == "parent_version":
        if value is not None and (not _is_int(value) or value < 0):
            raise EventError("%s.parent_version must be int >= 0 or null, got %r" % (kind, value))
    else:
        raise EventError("%s has no validator for field %s" % (kind, field))


def validate_event(event: Dict[str, object], expected_seq: Optional[int] = None) -> None:
    """Validate a single rl-event-v0 event; raises EventError on violation."""
    if not isinstance(event, dict):
        raise EventError("event must be a dict")
    if event.get("schema") != EVENT_SCHEMA_VERSION:
        raise EventError("bad schema: %r (want %s)" % (event.get("schema"), EVENT_SCHEMA_VERSION))
    kind = event.get("kind")
    if kind not in EVENT_FIELDS:
        raise EventError("unknown event kind: %r" % (kind,))
    seq = event.get("seq")
    if not _is_int(seq) or seq < 0:
        raise EventError("seq must be int >= 0, got %r" % (seq,))
    if expected_seq is not None and seq != expected_seq:
        raise EventError("seq mismatch: got %d expected %d" % (seq, expected_seq))
    ts = event.get("ts_ms")
    if not _is_int(ts) or ts < 0:
        raise EventError("ts_ms must be int >= 0, got %r" % (ts,))
    for field in EVENT_FIELDS[kind]:
        if field not in event:
            raise EventError("%s missing required field %s" % (kind, field))
        _check_field(kind, field, event[field])


def make_event(kind: str, seq: int, ts_ms: int, **fields: object) -> Dict[str, object]:
    """Build and validate one event dict (schema/seq/ts_ms/kind + fields)."""
    event: Dict[str, object] = {
        "schema": EVENT_SCHEMA_VERSION,
        "seq": seq,
        "ts_ms": ts_ms,
        "kind": kind,
    }
    event.update(fields)
    validate_event(event)
    return event


def validate_stream(events: List[Dict[str, object]]) -> None:
    """Validate a whole event stream: seq = 0,1,2,... and non-decreasing ts_ms."""
    prev_seq = -1
    prev_ts = 0
    for ev in events:
        validate_event(ev, expected_seq=prev_seq + 1)
        ts = int(ev["ts_ms"])
        if ts < prev_ts:
            raise EventError("ts_ms regression at seq %s: %d < %d" % (ev.get("seq"), ts, prev_ts))
        prev_ts = ts
        prev_seq = int(ev["seq"])


def dump_events(events: List[Dict[str, object]]) -> str:
    """Serialise a validated event stream to JSONL text."""
    validate_stream(events)
    return "".join(json.dumps(ev, ensure_ascii=False) + "\n" for ev in events)


def load_events(text: str) -> List[Dict[str, object]]:
    """Parse and validate JSONL event text."""
    events: List[Dict[str, object]] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception as exc:
            raise EventError("bad json line: %s" % (type(exc).__name__,))
        if not isinstance(ev, dict):
            raise EventError("event line must be a json object")
        events.append(ev)
    validate_stream(events)
    return events


def write_events(path: str, events: List[Dict[str, object]]) -> None:
    with open(path, "w") as f:
        f.write(dump_events(events))


def read_events(path: str) -> List[Dict[str, object]]:
    with open(path, "r") as f:
        return load_events(f.read())
