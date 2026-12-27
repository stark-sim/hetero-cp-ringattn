"""Unified task / plan-candidate / decision schemas for 015 (FR-1501).

Four record families, all validated fail-closed (unknown or missing fields
raise, nothing is guessed):

* ``hcp-task-v0``: one stream covering inference requests and RL stage tasks
  (``kind`` discriminator) so 016 / 018-020 share the same scheduler input.
* ``hcp-plan-candidate-v0``: one schedulable option for a task --
  standalone / stage_split / intra_task / defer / reject / fallback -- with a
  ``predicted`` timing+memory block and per-parameter provenance tags.
* ``hcp-decision-log-v0``: one scheduler decision point (trigger, snapshot
  revision, candidates with reasons, selection) -- replayable and comparable.
* ``hcp-decision-outcome-v0``: realized timings attached to a decision for the
  misprediction attribution in V2 replay.

All timestamps are integer milliseconds; canonical serialization is
``canonical_json`` (sorted keys) so byte-identical replay is a testable
property.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from sim.joint import (
    DECISION_SCHEMA_VERSION,
    OUTCOME_SCHEMA_VERSION,
    PLAN_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION,
)

ACTIONS = ("standalone", "stage_split", "intra_task", "defer", "reject", "fallback")
TASK_KINDS = ("inference", "rl_stage")
RL_STAGES = ("rollout", "reward", "data", "update")
LOAD_CLASSES = ("interactive", "batch", "burst", "rl_pipeline")
DECISION_TRIGGERS = (
    "arrival",
    "completion",
    "device_change",
    "link_change",
    "periodic",
    "replan",
)
PARAM_SOURCES = ("measured", "calibrated", "projected", "historical", "profile_pending")

_FINITE_PREDICTED_FIELDS = (
    "queue_ms",
    "compute_ms",
    "comm_ms",
    "sync_ms",
    "setup_ms",
    "migrate_ms",
    "finish_ms",
    "mem_peak_mib",
    "occupied_device_seconds",
)


class JointSchemaError(ValueError):
    """Raised when a joint-schema record violates its contract."""


# --------------------------------------------------------------------------
# shared field helpers
# --------------------------------------------------------------------------


def _require_int(name: str, value: Any, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise JointSchemaError("%s must be an integer, got %r" % (name, value))
    if minimum is not None and value < minimum:
        raise JointSchemaError("%s must be >= %d, got %r" % (name, minimum, value))
    return value


def _optional_int(record: Dict[str, Any], name: str, minimum: Optional[int] = None) -> Optional[int]:
    value = record.get(name)
    if value is None:
        return None
    return _require_int(name, value, minimum)


def _require_str(name: str, value: Any, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise JointSchemaError("%s must be a non-empty string, got %r" % (name, value))
    return value


def _enum(name: str, value: Any, allowed: Sequence[str]) -> str:
    if value not in allowed:
        raise JointSchemaError(
            "%s must be one of %s, got %r" % (name, ", ".join(allowed), value)
        )
    return value


def _str_list(name: str, value: Any, allow_empty: bool = True) -> List[str]:
    if value is None:
        value = []
    if not isinstance(value, (list, tuple)):
        raise JointSchemaError("%s must be a list of strings, got %r" % (name, value))
    out = [_require_str("%s[i]" % name, item) for item in value]
    if len(set(out)) != len(out):
        raise JointSchemaError("%s must not contain duplicates" % name)
    if not allow_empty and not out:
        raise JointSchemaError("%s must not be empty" % name)
    return out


def _check_unknown(record: Dict[str, Any], allowed: Sequence[str], label: str) -> None:
    unknown = set(record) - set(allowed)
    if unknown:
        raise JointSchemaError(
            "%s has unknown field(s): %s" % (label, ", ".join(sorted(unknown)))
        )


def canonical_json(obj: Any) -> str:
    """Deterministic serialization used by replay / byte-identity tests."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------
# hcp-task-v0
# --------------------------------------------------------------------------

_BASE_TASK_FIELDS = (
    "schema",
    "task_id",
    "kind",
    "arrival_ms",
    "allowed_actions",
)
_INFERENCE_FIELDS = _BASE_TASK_FIELDS + (
    "model_key",
    "prompt_tokens",
    "max_output_tokens",
    "slo_ttft_ms",
    "slo_tpot_ms",
    "load_class",
)
_RL_STAGE_FIELDS = _BASE_TASK_FIELDS + (
    "stage",
    "depends_on",
    "policy_version",
    "max_staleness",
    "samples",
    "prompt_tokens",
    "max_output_tokens",
    "deadline_ms",
)


def make_inference_task(
    task_id: str,
    arrival_ms: int,
    model_key: str,
    prompt_tokens: int,
    max_output_tokens: int,
    slo_ttft_ms: Optional[int] = None,
    slo_tpot_ms: Optional[int] = None,
    load_class: str = "interactive",
    allowed_actions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build one ``hcp-task-v0`` inference task (validated)."""
    task: Dict[str, Any] = {
        "schema": TASK_SCHEMA_VERSION,
        "task_id": _require_str("task_id", task_id),
        "kind": "inference",
        "arrival_ms": _require_int("arrival_ms", arrival_ms, 0),
        "model_key": _require_str("model_key", model_key),
        "prompt_tokens": _require_int("prompt_tokens", prompt_tokens, 1),
        "max_output_tokens": _require_int("max_output_tokens", max_output_tokens, 0),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_tpot_ms": slo_tpot_ms,
        "load_class": _enum("load_class", load_class, LOAD_CLASSES),
        "allowed_actions": _allowed_actions(allowed_actions),
    }
    return validate_task(task)


def make_rl_stage_task(
    task_id: str,
    stage: str,
    arrival_ms: int = 0,
    depends_on: Optional[Sequence[str]] = None,
    policy_version: int = 0,
    max_staleness: Optional[int] = None,
    samples: int = 0,
    prompt_tokens: int = 0,
    max_output_tokens: int = 0,
    deadline_ms: Optional[int] = None,
    allowed_actions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build one ``hcp-task-v0`` RL stage task (version/dependency aware)."""
    deps = _str_list("depends_on", depends_on)
    if task_id in deps:
        raise JointSchemaError("depends_on must not contain the task itself")
    task: Dict[str, Any] = {
        "schema": TASK_SCHEMA_VERSION,
        "task_id": _require_str("task_id", task_id),
        "kind": "rl_stage",
        "arrival_ms": _require_int("arrival_ms", arrival_ms, 0),
        "stage": _enum("stage", stage, RL_STAGES),
        "depends_on": deps,
        "policy_version": _require_int("policy_version", policy_version, 0),
        "max_staleness": max_staleness,
        "samples": _require_int("samples", samples, 0),
        "prompt_tokens": _require_int("prompt_tokens", prompt_tokens, 0),
        "max_output_tokens": _require_int("max_output_tokens", max_output_tokens, 0),
        "deadline_ms": deadline_ms,
        "allowed_actions": _allowed_actions(allowed_actions),
    }
    return validate_task(task)


def _allowed_actions(allowed: Optional[Sequence[str]]) -> List[str]:
    if allowed is None:
        return list(ACTIONS)
    items = _str_list("allowed_actions", allowed, allow_empty=False)
    for item in items:
        _enum("allowed_actions[i]", item, ACTIONS)
    return items


def validate_task(task: Any) -> Dict[str, Any]:
    """Validate one ``hcp-task-v0`` record; returns it on success."""
    if not isinstance(task, dict):
        raise JointSchemaError("task must be a JSON object")
    if task.get("schema") != TASK_SCHEMA_VERSION:
        raise JointSchemaError(
            "unsupported task schema %r; expected %r"
            % (task.get("schema"), TASK_SCHEMA_VERSION)
        )
    kind = _enum("kind", task.get("kind"), TASK_KINDS)
    _require_str("task_id", task.get("task_id"))
    _require_int("arrival_ms", task.get("arrival_ms"), 0)
    _allowed_actions(task.get("allowed_actions"))
    if kind == "inference":
        _check_unknown(task, _INFERENCE_FIELDS, "inference task")
        _require_str("model_key", task.get("model_key"))
        _require_int("prompt_tokens", task.get("prompt_tokens"), 1)
        _require_int("max_output_tokens", task.get("max_output_tokens"), 0)
        _optional_int(task, "slo_ttft_ms", 1)
        _optional_int(task, "slo_tpot_ms", 1)
        _enum("load_class", task.get("load_class"), LOAD_CLASSES)
    else:
        _check_unknown(task, _RL_STAGE_FIELDS, "rl_stage task")
        _enum("stage", task.get("stage"), RL_STAGES)
        _str_list("depends_on", task.get("depends_on"))
        _require_int("policy_version", task.get("policy_version"), 0)
        _optional_int(task, "max_staleness", 0)
        _require_int("samples", task.get("samples"), 0)
        _require_int("prompt_tokens", task.get("prompt_tokens"), 0)
        _require_int("max_output_tokens", task.get("max_output_tokens"), 0)
        _optional_int(task, "deadline_ms", 0)
    return task


# --------------------------------------------------------------------------
# hcp-plan-candidate-v0
# --------------------------------------------------------------------------


def make_plan_candidate(
    candidate_id: str,
    task_id: str,
    action: str,
    devices: Optional[Sequence[str]] = None,
    predicted: Optional[Dict[str, Any]] = None,
    feasible: bool = True,
    reject_reason: Optional[str] = None,
    chunks: Optional[Sequence[int]] = None,
    placements: Optional[Dict[str, str]] = None,
    slots: int = 1,
    mem_share_mib: Optional[float] = None,
    ready_ms: Optional[int] = None,
    params_source: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build one ``hcp-plan-candidate-v0`` record (validated).

    Action shape rules (hard, fail-closed):

    * ``standalone``: exactly one device, no chunks/placements.
    * ``intra_task``: >= 2 devices and ``chunks`` (one positive int per device).
    * ``stage_split``: >= 1 devices and ``placements`` (stage -> device).
    * ``defer``: no devices; requires ``ready_ms`` (predicted re-decision point).
    * ``reject``: no devices/predicted; requires ``reject_reason``.
    * ``fallback``: >= 1 devices (the degraded plan) or empty for requeue-only.

    ``predicted`` carries the cost-model estimate; ``params_source`` tags every
    estimated quantity with one of ``PARAM_SOURCES`` (provenance, FR-1502).
    """
    action = _enum("action", action, ACTIONS)
    if not isinstance(feasible, bool):
        raise JointSchemaError("feasible must be a boolean")
    device_list = _str_list("devices", devices)
    candidate: Dict[str, Any] = {
        "schema": PLAN_SCHEMA_VERSION,
        "candidate_id": _require_str("candidate_id", candidate_id),
        "task_id": _require_str("task_id", task_id),
        "action": action,
        "devices": device_list,
        "feasible": feasible,
        "slots": _require_int("slots", slots, 1),
    }
    if action == "standalone" and len(device_list) != 1:
        raise JointSchemaError("standalone candidate needs exactly one device")
    if action == "intra_task":
        if len(device_list) < 2:
            raise JointSchemaError("intra_task candidate needs >= 2 devices")
        if chunks is None:
            raise JointSchemaError("intra_task candidate requires chunks")
        chunk_list = [
            _require_int("chunks[i]", value, 1) for value in list(chunks)
        ]
        if len(chunk_list) != len(device_list):
            raise JointSchemaError("chunks length must match devices length")
        candidate["chunks"] = chunk_list
    if chunks is not None and action != "intra_task":
        raise JointSchemaError("chunks are only valid for intra_task candidates")
    if action == "stage_split":
        if placements is None:
            raise JointSchemaError("stage_split candidate requires placements")
        _validate_placements(placements)
        candidate["placements"] = dict(sorted(placements.items()))
    if placements is not None and action != "stage_split":
        raise JointSchemaError("placements are only valid for stage_split candidates")
    if action == "defer":
        if device_list:
            raise JointSchemaError("defer candidate must not pin devices")
        candidate["ready_ms"] = _require_int("ready_ms", ready_ms, 0)
    elif ready_ms is not None:
        raise JointSchemaError("ready_ms is only valid for defer candidates")
    if action == "reject":
        if device_list or predicted is not None:
            raise JointSchemaError("reject candidate must be device/prediction free")
        if not reject_reason:
            raise JointSchemaError("reject candidate requires reject_reason")
    if predicted is not None:
        candidate["predicted"] = _validate_predicted(predicted)
    elif action not in ("defer", "reject"):
        raise JointSchemaError("candidate action %r requires predicted" % action)
    if not candidate["feasible"] and not reject_reason:
        raise JointSchemaError("infeasible candidate requires reject_reason")
    if reject_reason is not None:
        candidate["reject_reason"] = _require_str("reject_reason", reject_reason)
    if mem_share_mib is not None:
        candidate["mem_share_mib"] = _require_num("mem_share_mib", mem_share_mib, 0.0)
    if params_source is not None:
        if not isinstance(params_source, dict):
            raise JointSchemaError("params_source must be an object")
        for key, tag in params_source.items():
            _require_str("params_source key", key)
            _enum("params_source[%r]" % key, tag, PARAM_SOURCES)
        candidate["params_source"] = dict(sorted(params_source.items()))
    return validate_plan_candidate(candidate)


def _validate_predicted(predicted: Any) -> Dict[str, Any]:
    if not isinstance(predicted, dict) or not predicted:
        raise JointSchemaError("predicted must be a non-empty object")
    _check_unknown(predicted, _FINITE_PREDICTED_FIELDS, "predicted")
    for key, value in predicted.items():
        _require_num("predicted.%s" % key, value, 0.0)
    if "finish_ms" in predicted and "queue_ms" in predicted:
        if predicted["finish_ms"] < predicted["queue_ms"]:
            raise JointSchemaError("predicted.finish_ms must be >= predicted.queue_ms")
    return dict(sorted(predicted.items()))


def _require_num(name: str, value: Any, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JointSchemaError("%s must be a number, got %r" % (name, value))
    if minimum is not None and value < minimum:
        raise JointSchemaError("%s must be >= %s, got %r" % (name, minimum, value))
    return float(value) if isinstance(value, float) else int(value)


def _validate_placements(placements: Any) -> None:
    if not isinstance(placements, dict) or not placements:
        raise JointSchemaError("placements must be a non-empty stage->device object")
    for stage, device in placements.items():
        _enum("placements stage", stage, RL_STAGES)
        _require_str("placements device", device)


def validate_plan_candidate(candidate: Any) -> Dict[str, Any]:
    """Validate one ``hcp-plan-candidate-v0`` record; returns it on success."""
    if not isinstance(candidate, dict):
        raise JointSchemaError("plan candidate must be a JSON object")
    if candidate.get("schema") != PLAN_SCHEMA_VERSION:
        raise JointSchemaError(
            "unsupported plan schema %r; expected %r"
            % (candidate.get("schema"), PLAN_SCHEMA_VERSION)
        )
    _require_str("candidate_id", candidate.get("candidate_id"))
    _require_str("task_id", candidate.get("task_id"))
    _enum("action", candidate.get("action"), ACTIONS)
    _str_list("devices", candidate.get("devices"))
    if not isinstance(candidate.get("feasible"), bool):
        raise JointSchemaError("feasible must be a boolean")
    _require_int("slots", candidate.get("slots"), 1)
    if "predicted" in candidate:
        _validate_predicted(candidate["predicted"])
    if "chunks" in candidate:
        if candidate.get("action") != "intra_task":
            raise JointSchemaError("chunks only valid for intra_task")
        if len(candidate["chunks"]) != len(candidate["devices"]):
            raise JointSchemaError("chunks length must match devices length")
    if "placements" in candidate:
        if candidate.get("action") != "stage_split":
            raise JointSchemaError("placements only valid for stage_split")
        _validate_placements(candidate["placements"])
    if "params_source" in candidate:
        for tag in candidate["params_source"].values():
            _enum("params_source tag", tag, PARAM_SOURCES)
    return candidate


# --------------------------------------------------------------------------
# hcp-decision-log-v0 / hcp-decision-outcome-v0
# --------------------------------------------------------------------------

_DECISION_FIELDS = (
    "schema",
    "decision_id",
    "at_ms",
    "trigger",
    "snapshot_revision",
    "candidates",
    "selected_candidate_id",
    "reason_codes",
)


def make_decision_entry(
    decision_id: str,
    at_ms: int,
    trigger: str,
    snapshot_revision: int,
    candidates: Sequence[Dict[str, Any]],
    selected_candidate_id: Optional[str] = None,
    reason_codes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build one ``hcp-decision-log-v0`` record (validated).

    ``selected_candidate_id`` must name a *feasible* candidate, or be ``None``
    only when ``reason_codes`` explains the non-selection (idle, all-infeasible,
    starvation-cap hold).
    """
    entry: Dict[str, Any] = {
        "schema": DECISION_SCHEMA_VERSION,
        "decision_id": _require_str("decision_id", decision_id),
        "at_ms": _require_int("at_ms", at_ms, 0),
        "trigger": _enum("trigger", trigger, DECISION_TRIGGERS),
        "snapshot_revision": _require_int("snapshot_revision", snapshot_revision, 0),
        "candidates": [validate_plan_candidate(c) for c in candidates],
        "reason_codes": _str_list("reason_codes", reason_codes),
    }
    ids = [c["candidate_id"] for c in entry["candidates"]]
    if len(set(ids)) != len(ids):
        raise JointSchemaError("duplicate candidate_id in decision entry")
    task_ids = {c["task_id"] for c in entry["candidates"]}
    if len(task_ids) > 1:
        raise JointSchemaError("one decision entry must cover one task's candidates")
    if selected_candidate_id is None:
        if not entry["reason_codes"]:
            raise JointSchemaError(
                "selection of None requires a non-empty reason_codes"
            )
    else:
        _require_str("selected_candidate_id", selected_candidate_id)
        chosen = next(
            (c for c in entry["candidates"] if c["candidate_id"] == selected_candidate_id),
            None,
        )
        if chosen is None:
            raise JointSchemaError("selected candidate not present in candidates")
        if not chosen["feasible"]:
            raise JointSchemaError("selected candidate must be feasible")
        entry["selected_candidate_id"] = selected_candidate_id
    return entry


_OUTCOME_FIELDS = (
    "schema",
    "decision_id",
    "task_id",
    "realized",
    "mispredict",
)
_REALIZED_FIELDS = ("admitted_ms", "finish_ms", "comm_ms", "mem_peak_mib", "outcome")


def make_decision_outcome(
    decision_id: str,
    task_id: str,
    realized: Dict[str, Any],
    mispredict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach realized timings (V2 replay attribution input)."""
    if not isinstance(realized, dict) or not realized:
        raise JointSchemaError("realized must be a non-empty object")
    _check_unknown(realized, _REALIZED_FIELDS, "realized")
    for key in ("admitted_ms", "finish_ms", "comm_ms", "mem_peak_mib"):
        if key in realized:
            realized[key] = _require_num("realized.%s" % key, realized[key], 0)
    if "outcome" in realized:
        _require_str("realized.outcome", realized["outcome"])
    outcome_record: Dict[str, Any] = {
        "schema": OUTCOME_SCHEMA_VERSION,
        "decision_id": _require_str("decision_id", decision_id),
        "task_id": _require_str("task_id", task_id),
        "realized": dict(sorted(realized.items())),
    }
    if mispredict is not None:
        if not isinstance(mispredict, dict):
            raise JointSchemaError("mispredict must be an object")
        outcome_record["mispredict"] = {
            key: _require_num("mispredict.%s" % key, value)
            for key, value in sorted(mispredict.items())
        }
    return outcome_record


def validate_decision_entry(entry: Any) -> Dict[str, Any]:
    """Validate one ``hcp-decision-log-v0`` record; returns it on success."""
    if not isinstance(entry, dict):
        raise JointSchemaError("decision entry must be a JSON object")
    if entry.get("schema") != DECISION_SCHEMA_VERSION:
        raise JointSchemaError(
            "unsupported decision schema %r; expected %r"
            % (entry.get("schema"), DECISION_SCHEMA_VERSION)
        )
    _check_unknown(entry, _DECISION_FIELDS, "decision entry")
    _require_str("decision_id", entry.get("decision_id"))
    _require_int("at_ms", entry.get("at_ms"), 0)
    _enum("trigger", entry.get("trigger"), DECISION_TRIGGERS)
    _require_int("snapshot_revision", entry.get("snapshot_revision"), 0)
    candidates = entry.get("candidates")
    if not isinstance(candidates, list):
        raise JointSchemaError("candidates must be a list")
    for candidate in candidates:
        validate_plan_candidate(candidate)
    _str_list("reason_codes", entry.get("reason_codes"))
    selected = entry.get("selected_candidate_id")
    if selected is not None:
        chosen = next(
            (c for c in candidates if c["candidate_id"] == selected), None
        )
        if chosen is None or not chosen["feasible"]:
            raise JointSchemaError(
                "selected candidate missing or infeasible: %r" % selected
            )
    elif not entry["reason_codes"]:
        raise JointSchemaError(
            "decision without selection requires non-empty reason_codes"
        )
    return entry
