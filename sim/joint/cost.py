"""Feasibility + cost model for 015 plan candidates (FR-1502, S15-2).

``estimate()`` turns one ``(task, plan)`` pair plus the ``DevicePool`` view into
an ``hcp-plan-estimate-v0`` record:

* hard-constraint feasibility (model support, weights, KV budget minus live
  occupancy, context wall, slots, profile availability) -- reported as
  explicit ``reject_reasons``, never silently "adjusted";
* decomposed timing ``queue + compute + comm + sync + setup + migrate`` with a
  critical-path correction (per-device terms that run in parallel contribute
  ``max``, not ``sum`` -- this is exactly where the E7 engine's arrival-time
  path choice was too coarse);
* per-parameter provenance (``measured`` / ``calibrated`` / ``projected`` /
  ``historical`` / ``profile_pending``); weak links enter as directional
  sample lists and are summarized by median (expected) / min (risk), never a
  single optimistic point;
* an occupancy-externality term: how much this plan's busy time shadows the
  queued demand on each device it touches;
* ``score = finish + lam*externality + mu*risk`` for the FR-1504 argmin.

Ring geometry reuses the E7 ``ring`` calibration block; per-device compute
reuses the E7 ``intercept + ms_per_token`` family, but -- unlike
``sim/engine.py:45`` -- the parameter table here is data-driven and every
value carries its provenance.  Nothing is invented: missing inputs make the
candidate infeasible with a ``*_profile_pending`` reason (fail-closed), unless
the caller explicitly opts into ``allow_projected`` neutral assumptions, in
which case those params are tagged ``projected`` and may not support
conclusions (FR-1502).

Also here: ``calibrate_profiles()`` (E7-compatible linear fits with a held-out
validation split) and ``term_errors()`` (per-term prediction error by
provenance class) for the V2 replay attribution.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

from sim import MIN_PREFILL_MS
from sim.joint import ESTIMATE_SCHEMA_VERSION
from sim.joint.resource import DevicePool
from sim.joint.schema import (
    JointSchemaError,
    RL_STAGES,
    validate_plan_candidate,
    validate_task,
)

_BYTES_PER_MIB = 1048576.0

# which stage transitions move state when the producing/consuming stages land
# on different devices; value -> task field driving the byte count
_MIGRATE_OUTPUT_TRANSITIONS = {("rollout", "reward"): "output_kv"}
_MIGRATE_WEIGHT_TRANSITIONS = {("update", "rollout"): "weights"}

_RING_REQUIRED_KEYS = ("layers", "wire_bytes_per_token_per_layer")


def _param(value: Any, source: str, note: str = "") -> Dict[str, Any]:
    entry = {"value": value, "source": source}
    if note:
        entry["note"] = note
    return entry


def link_rate(
    pool: DevicePool,
    a: str,
    b: str,
    path: Optional[str] = None,
    stat: str = "median",
) -> Optional[Dict[str, Any]]:
    """Directional bandwidth summary from the pool's sample lists."""
    if stat not in ("median", "min", "max"):
        raise JointSchemaError("stat must be median/min/max")
    summary = pool.link_summary(a, b, path=path)
    if summary is None:
        return None
    key = "bytes_per_s_%s" % stat
    if summary.get(key) is None:
        return None
    samples = [
        s
        for s in pool.link_samples(a, b)
        if (path is None or s.get("path") == path) and s.get("bytes_per_s") is not None
    ]
    source = "measured" if any(s.get("source") for s in samples) else "calibrated"
    return {
        "bytes_per_s": float(summary[key]),
        "stat": stat,
        "path": path or "best",
        "n_samples": summary["n_samples"],
        "source": source,
    }


def _ms_from_bytes(nbytes: float, rate_bytes_per_s: float) -> float:
    if rate_bytes_per_s <= 0:
        raise JointSchemaError("link rate must be > 0")
    return nbytes / rate_bytes_per_s * 1000.0


def _token_load(task: Dict[str, Any], model_key: Optional[str]) -> Dict[str, Any]:
    """Effective (prompt, output) token loads shared by all actions."""
    kind = task["kind"]
    if kind == "inference":
        return {
            "model_key": task["model_key"],
            "prompt": int(task["prompt_tokens"]),
            "output": int(task["max_output_tokens"]),
            "steps": max(0, int(task["max_output_tokens"]) - 1),
        }
    stage = task["stage"]
    if stage == "rollout":
        if not model_key:
            raise JointSchemaError(
                "rl rollout estimate requires model_key (task has none)"
            )
        prompts = int(task["samples"]) * int(task["prompt_tokens"])
        outputs = int(task["samples"]) * int(task["max_output_tokens"])
        return {
            "model_key": model_key,
            "prompt": prompts,
            "output": outputs,
            "steps": max(0, outputs - int(task["samples"])),
        }
    return {"model_key": model_key or "", "prompt": 0, "output": 0, "steps": 0}


def _compute_on_device(
    pool: DevicePool,
    device_id: str,
    prompt_tokens: int,
    steps: int,
    params: Dict[str, Any],
) -> Dict[str, float]:
    speed = pool.speed_profile(device_id)
    if speed is None:
        raise _Pending("speed_profile_pending:%s" % device_id)
    params["%s.intercept_ms" % device_id] = _param(
        speed["intercept_ms"], speed["source"]
    )
    params["%s.ms_per_token" % device_id] = _param(
        speed["ms_per_token"], speed["source"]
    )
    params["%s.decode_ms_per_step" % device_id] = _param(
        speed["decode_ms_per_step"], speed["source"]
    )
    prefill = max(
        MIN_PREFILL_MS,
        float(speed["intercept_ms"]) + float(speed["ms_per_token"]) * int(prompt_tokens),
    )
    decode = float(speed["decode_ms_per_step"]) * int(steps)
    return {"prefill_ms": prefill, "decode_ms": decode}


def _memory_check(
    pool: DevicePool,
    device_id: str,
    model_key: str,
    kv_tokens: int,
    allow_projected: bool,
    params: Dict[str, Any],
) -> float:
    """Return per-device peak MiB; raise _Pending with a reason code."""
    if not pool.supports(device_id, model_key):
        raise _Pending("model_unprofiled:%s/%s" % (device_id, model_key))
    geom = pool.model_info(device_id, model_key)
    if geom.get("weights_mib") is None:
        raise _Pending("weights_profile_pending:%s/%s" % (device_id, model_key))
    params["%s.weights_mib" % device_id] = _param(geom["weights_mib"], "measured")
    if geom.get("bytes_per_token_all_layers") is None:
        raise _Pending("bpt_profile_pending:%s/%s" % (device_id, model_key))
    params["%s.bytes_per_token_all_layers" % device_id] = _param(
        geom["bytes_per_token_all_layers"], "measured"
    )
    if geom.get("max_position_embeddings") is None:
        raise _Pending("ctx_profile_pending:%s/%s" % (device_id, model_key))
    if kv_tokens > int(geom["max_position_embeddings"]):
        raise _Pending(
            "context_wall_exceeded:%s(%d>%d)"
            % (device_id, kv_tokens, int(geom["max_position_embeddings"]))
        )
    budget = pool.kv_budget_mib(device_id, model_key)
    if float(geom["weights_mib"]) > float(budget["raw_mib"]):
        raise _Pending(
            "weights_exceed_raw_capacity:%s(%g>%.0f)"
            % (device_id, float(geom["weights_mib"]), float(budget["raw_mib"]))
        )
    params["%s.kv_budget_mib" % device_id] = _param(
        budget["value_mib"],
        "measured" if str(budget["raw_source"]).startswith("measured") else "calibrated",
        budget["raw_source"],
    )
    kv_mib = kv_tokens * float(geom["bytes_per_token_all_layers"]) / _BYTES_PER_MIB
    row = budget.get("ledger_row") or {}
    workspace_mib = row.get("workspace_mib")
    if workspace_mib is None:
        if not allow_projected:
            raise _Pending("workspace_profile_pending:%s/%s" % (device_id, model_key))
        workspace_mib = 0.0
        params["%s.workspace_mib" % device_id] = _param(
            0.0, "projected", "no 013 ledger workspace; assumed 0"
        )
    else:
        params["%s.workspace_mib" % device_id] = _param(
            float(workspace_mib), "measured", "013 ledger"
        )
    available = float(budget["value_mib"]) - pool.used_mib(device_id)
    peak = kv_mib + float(workspace_mib)
    if peak > available:
        raise _Pending(
            "kv_budget_exceeded:%s(need %.1f>avail %.1f MiB)"
            % (device_id, peak, available)
        )
    return peak


def _slots_check(pool: DevicePool, device_id: str, plan: Dict[str, Any],
                 slots_available: Optional[Dict[str, int]]) -> None:
    if slots_available is None:
        return
    limit = slots_available.get(device_id)
    if limit is None:
        return
    if int(plan["slots"]) > int(limit):
        raise _Pending("slots_exceeded:%s" % device_id)


def _ring_link_rate(
    pool: DevicePool, devices: Sequence[str], stat: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Slowest directional link among all participating device pairs."""
    worst: Optional[Dict[str, Any]] = None
    for a in devices:
        for b in devices:
            if a == b:
                continue
            rate = link_rate(pool, a, b, stat=stat)
            if rate is None:
                raise _Pending("link_profile_pending:%s->%s" % (a, b))
            params["link.%s->%s.bytes_per_s.%s" % (a, b, stat)] = _param(
                rate["bytes_per_s"], rate["source"], "n=%d" % rate["n_samples"]
            )
            if worst is None or rate["bytes_per_s"] < worst["bytes_per_s"]:
                worst = rate
    assert worst is not None
    return worst


def _ring_rtt_ms(
    pool: DevicePool, a: str, b: str, params: Dict[str, Any]
) -> float:
    summary = pool.link_summary(a, b)
    rtt = (summary or {}).get("rtt") or {}
    avg = rtt.get("avg_ms")
    if avg is None:
        params["rtt.%s->%s" % (a, b)] = _param(0.0, "projected", "no rtt sample")
        return 0.0
    params["rtt.%s->%s" % (a, b)] = _param(avg, "measured", rtt.get("method", "ping"))
    return float(avg)


class _Pending(Exception):
    """Internal: candidate rejected because a required profile is missing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def estimate(
    task: Dict[str, Any],
    plan: Dict[str, Any],
    pool: DevicePool,
    now_ms: int,
    *,
    ring: Optional[Dict[str, Any]] = None,
    model_key: Optional[str] = None,
    queue_ms: float = 0.0,
    slots_available: Optional[Dict[str, int]] = None,
    pending_tasks: Optional[Dict[str, int]] = None,
    pending_work: Optional[Sequence[Dict[str, Any]]] = None,
    externality_mode: str = "count",
    stage_ms: Optional[Dict[str, float]] = None,
    lam: float = 0.0,
    mu: float = 0.0,
    allow_projected: bool = False,
) -> Dict[str, Any]:
    """Cost/feasibility assessment of one plan candidate (never mutates it)."""
    validate_task(task)
    validate_plan_candidate(plan)
    if plan["task_id"] != task["task_id"]:
        raise JointSchemaError("plan candidate belongs to another task")
    if isinstance(queue_ms, bool) or not isinstance(queue_ms, (int, float)) or queue_ms < 0:
        raise JointSchemaError("queue_ms must be a number >= 0")
    params: Dict[str, Any] = {}
    reasons: List[str] = []
    terms = {
        "queue_ms": float(queue_ms),
        "compute_ms": 0.0,
        "comm_ms": 0.0,
        "sync_ms": 0.0,
        "setup_ms": 0.0,
        "migrate_ms": 0.0,
        "finish_ms": float(queue_ms),
        "mem_peak_mib": 0.0,
        "occupied_device_seconds": 0.0,
    }
    per_device: Dict[str, Any] = {}
    action = plan["action"]

    if action == "reject":
        reasons.append("reject_candidate:%s" % plan.get("reject_reason", "unspecified"))
    elif action == "defer":
        terms["queue_ms"] = float(plan["ready_ms"])
        terms["finish_ms"] = float(plan["ready_ms"])
        params["defer.ready_ms"] = _param(plan["ready_ms"], "projected",
                                          "scheduler-provided retry time")
    else:
        try:
            known = set(pool.device_ids())
            wanted = set(plan["devices"]) | set(
                (plan.get("placements") or {}).values()
            )
            for device_id in sorted(wanted):
                if device_id not in known:
                    raise _Pending("device_unknown:%s" % device_id)
            if action == "standalone":
                _estimate_standalone(task, plan, pool, now_ms, model_key,
                                     terms, per_device, params, slots_available,
                                     allow_projected)
            elif action == "intra_task":
                _estimate_intra_task(task, plan, pool, now_ms, ring, model_key,
                                     terms, per_device, params, slots_available,
                                     allow_projected)
            elif action == "stage_split":
                _estimate_stage_split(task, plan, pool, now_ms, model_key,
                                      terms, per_device, params, stage_ms,
                                      slots_available, allow_projected)
            elif action == "fallback":
                _estimate_standalone(task, plan, pool, now_ms, model_key,
                                     terms, per_device, params, slots_available,
                                     allow_projected)
                params["fallback.setup_ms"] = _param(
                    terms["setup_ms"], "projected", "fallback = standalone + release"
                )
            else:  # pragma: no cover - schema already excludes this
                raise JointSchemaError("unexpected action %r" % action)
        except _Pending as pending:
            reasons.append(pending.reason)

    feasible = not reasons
    if externality_mode not in ("none", "count", "opportunity", "mcoc"):
        raise JointSchemaError("unknown externality_mode %r" % externality_mode)
    if feasible:
        # lam=0 zeroes the externality term, so skip its (potentially O(P^2))
        # computation entirely -- identical score, less work (A1 6.4). This is a
        # pure short-circuit: it never changes semantics, only avoids waste.
        if lam == 0.0 or externality_mode == "none":
            externality_ms = 0.0
        elif externality_mode == "opportunity":
            externality_ms = _opportunity_cost(
                per_device, pending_work, now_ms, params
            )
        elif externality_mode == "mcoc":
            externality_ms = _mcoc(per_device, pending_work, now_ms, params)
        elif externality_mode == "count":
            externality_ms = _externality(
                pool, plan, per_device, pending_tasks, params
            )
        else:
            externality_ms = 0.0
        risk_ms = _risk(task, plan, pool, terms, params, ring, per_device, now_ms)
        score_ms = (
            terms["finish_ms"] + lam * externality_ms + mu * risk_ms
        )
    else:
        externality_ms = 0.0
        risk_ms = 0.0
        score_ms = None

    record: Dict[str, Any] = {
        "schema": ESTIMATE_SCHEMA_VERSION,
        "task_id": task["task_id"],
        "candidate_id": plan["candidate_id"],
        "action": action,
        "at_ms": int(now_ms),
        "feasible": feasible,
        "terms": {k: round(v, 6) for k, v in sorted(terms.items())},
        "per_device": dict(sorted(per_device.items())),
        "externality_ms": round(externality_ms, 6),
        "risk_ms": round(risk_ms, 6),
        "score_ms": round(score_ms, 6) if score_ms is not None else None,
        "params": params,
    }
    if reasons:
        record["reject_reasons"] = sorted(set(reasons))
    return record


# --------------------------------------------------------------------------
# action-specific estimation
# --------------------------------------------------------------------------


def _estimate_standalone(task, plan, pool, now_ms, model_key, terms,
                         per_device, params, slots_available, allow_projected) -> None:
    device_id = plan["devices"][0]
    load = _token_load(task, model_key)
    _slots_check(pool, device_id, plan, slots_available)
    peak = _memory_check(pool, device_id, load["model_key"],
                         load["prompt"] + load["output"], allow_projected, params)
    comp = _compute_on_device(pool, device_id, load["prompt"], load["steps"], params)
    terms["compute_ms"] = comp["prefill_ms"] + comp["decode_ms"]
    terms["mem_peak_mib"] = peak
    terms["finish_ms"] = terms["queue_ms"] + terms["compute_ms"]
    terms["occupied_device_seconds"] = terms["compute_ms"] / 1000.0
    per_device[device_id] = {
        "busy_ms": round(terms["compute_ms"], 6),
        "mem_peak_mib": round(peak, 6),
        "first_token_ms": round(terms["queue_ms"] + comp["prefill_ms"], 6),
    }


def _estimate_intra_task(task, plan, pool, now_ms, ring, model_key, terms,
                         per_device, params, slots_available,
                         allow_projected) -> None:
    devices = plan["devices"]
    chunks = plan["chunks"]
    load = _token_load(task, model_key)
    if sum(chunks) != load["prompt"]:
        raise _Pending("chunks_mismatch:%d!=%d" % (sum(chunks), load["prompt"]))
    if ring is None:
        raise _Pending("ring_profile_pending")
    for key in _RING_REQUIRED_KEYS:
        if not isinstance(ring.get(key), int) or ring[key] <= 0:
            raise _Pending("ring_profile_pending:%s" % key)
    layers = int(ring["layers"])
    wire = int(ring["wire_bytes_per_token_per_layer"])
    params["ring.layers"] = _param(layers, "measured", "e7 ring calibration")
    params["ring.wire_bytes_per_token_per_layer"] = _param(wire, "measured")
    for device_id in devices:
        _slots_check(pool, device_id, plan, slots_available)
    prefill_max = 0.0
    decode_step_max = 0.0
    peak_max = 0.0
    for device_id, chunk in sorted(zip(devices, chunks)):
        geom = pool.model_info(device_id, load["model_key"])
        if geom.get("max_position_embeddings") is not None and (
            load["prompt"] + load["output"] > geom["max_position_embeddings"]
        ):
            raise _Pending("context_wall_exceeded:%s" % device_id)
        kv_tokens = int(chunk) + int(load["output"])
        peak = _memory_check(pool, device_id, load["model_key"], kv_tokens,
                             allow_projected, params)
        comp = _compute_on_device(pool, device_id, int(chunk), 0, params)
        speed = pool.speed_profile(device_id)
        assert speed is not None
        prefill_max = max(prefill_max, comp["prefill_ms"])
        decode_step_max = max(decode_step_max, float(speed["decode_ms_per_step"]))
        peak_max = max(peak_max, peak)
        per_device[device_id] = {"chunk_tokens": int(chunk),
                                  "mem_peak_mib": round(peak, 6)}
    rate = _ring_link_rate(pool, devices, "median", params)
    worst = _ring_link_rate(pool, devices, "min", params)
    recv_bytes = (load["prompt"] - min(chunks)) * wire * layers
    comm_prefill = _ms_from_bytes(recv_bytes, rate["bytes_per_s"])
    comm_decode_step = _ms_from_bytes(
        layers * (len(devices) - 1) / len(devices) * wire, rate["bytes_per_s"]
    )
    steps = int(load["steps"])
    terms["compute_ms"] = prefill_max + decode_step_max * steps
    terms["comm_ms"] = comm_prefill + comm_decode_step * steps
    sync_rounds = len(devices) - 1
    ordered = sorted(devices)
    rtt_ms = _ring_rtt_ms(pool, ordered[0], ordered[1], params)
    terms["sync_ms"] = sync_rounds * rtt_ms
    terms["mem_peak_mib"] = peak_max
    terms["finish_ms"] = (
        terms["queue_ms"] + terms["compute_ms"] + terms["comm_ms"] + terms["sync_ms"]
    )
    busy = terms["compute_ms"] + terms["comm_ms"] + terms["sync_ms"]
    terms["occupied_device_seconds"] = busy * len(devices) / 1000.0
    for device_id in per_device:
        per_device[device_id]["busy_ms"] = round(busy, 6)
        per_device[device_id]["first_token_ms"] = round(
            terms["queue_ms"] + prefill_max + comm_prefill + terms["sync_ms"], 6
        )
    params["ring.comm_worst_ratio"] = _param(
        rate["bytes_per_s"] / worst["bytes_per_s"], "measured",
        "median/min bandwidth over ring links",
    )


def _estimate_stage_split(task, plan, pool, now_ms, model_key, terms,
                          per_device, params, stage_ms, slots_available,
                          allow_projected) -> None:
    placements: Dict[str, str] = plan["placements"]
    ordered_stages = [s for s in RL_STAGES if s in placements]
    stage_ms = stage_ms or {}
    load = None
    running_end = terms["queue_ms"]
    for idx, stage in enumerate(ordered_stages):
        device_id = placements[stage]
        _slots_check(pool, device_id, plan, slots_available)
        if stage == "rollout":
            load = _token_load(task, model_key)
            peak = _memory_check(pool, device_id, load["model_key"],
                                 load["prompt"] + load["output"],
                                 allow_projected, params)
            comp = _compute_on_device(pool, device_id, load["prompt"],
                                      load["steps"], params)
            cost = comp["prefill_ms"] + comp["decode_ms"]
        else:
            if stage in stage_ms:
                cost = float(stage_ms[stage])
                params["%s.stage_ms" % stage] = _param(
                    cost, "calibrated", "caller-provided stage calibration"
                )
            else:
                raise _Pending("stage_ms_profile_pending:%s" % stage)
        running_end += cost
        terms["compute_ms"] += cost
        entry = per_device.setdefault(device_id, {"stages": [], "busy_ms": 0.0})
        entry["stages"].append(stage)
        entry["busy_ms"] = round(entry["busy_ms"] + cost, 6)
        if stage == "rollout":
            entry["mem_peak_mib"] = round(peak, 6)
            entry["first_token_ms"] = round(running_end, 6)
        # state handoff to the next placed stage on a different device
        if idx + 1 < len(ordered_stages):
            nxt_stage = ordered_stages[idx + 1]
            nxt_device = placements[nxt_stage]
            if nxt_device != device_id:
                nbytes = _handoff_bytes(stage, nxt_stage, task, load, pool,
                                        device_id, params)
                if nbytes is not None and nbytes > 0:
                    rate = link_rate(pool, device_id, nxt_device, stat="median")
                    if rate is None:
                        raise _Pending(
                            "link_profile_pending:%s->%s" % (device_id, nxt_device)
                        )
                    params["link.%s->%s.bytes_per_s.median" % (device_id, nxt_device)] = _param(
                        rate["bytes_per_s"], rate["source"],
                        "n=%d" % rate["n_samples"],
                    )
                    migrate = _ms_from_bytes(nbytes, rate["bytes_per_s"])
                    terms["migrate_ms"] += migrate
                    running_end += migrate
    if load is None:
        load = _token_load(task, model_key)
    terms["mem_peak_mib"] = max(
        [float(e.get("mem_peak_mib", 0.0)) for e in per_device.values()] or [0.0]
    )
    terms["finish_ms"] = (
        terms["queue_ms"] + terms["compute_ms"] + terms["comm_ms"]
        + terms["sync_ms"] + terms["setup_ms"] + terms["migrate_ms"]
    )
    terms["occupied_device_seconds"] = sum(
        e["busy_ms"] for e in per_device.values()
    ) / 1000.0
    for entry in per_device.values():
        entry["mem_peak_mib"] = entry.get("mem_peak_mib", 0.0)


def _handoff_bytes(stage_from, stage_to, task, load, pool, device_id, params):
    pair = (stage_from, stage_to)
    if pair in _MIGRATE_OUTPUT_TRANSITIONS and load is not None:
        geom = pool.model_info(device_id, load["model_key"])
        params["%s.bytes_per_token_all_layers" % device_id] = _param(
            geom["bytes_per_token_all_layers"], "measured"
        )
        return load["output"] * float(geom["bytes_per_token_all_layers"])
    if pair in _MIGRATE_WEIGHT_TRANSITIONS:
        model = load["model_key"] if load else task.get("model_key")
        if model and pool.supports(device_id, model):
            geom = pool.model_info(device_id, model)
            if geom.get("weights_mib") is not None:
                params["%s.weights_mib" % device_id] = _param(
                    geom["weights_mib"], "measured"
                )
                return float(geom["weights_mib"]) * _BYTES_PER_MIB
    return None


# --------------------------------------------------------------------------
# externality / risk
# --------------------------------------------------------------------------


def _pending_marginals(per_device, pending_work, now_ms):
    """Per-visible-task marginal harm from occupying the selected devices.

    Returns a list of dicts ``{task_id, arrival_ms, opportunity, added_wait,
    added_lateness}`` -- one per executable pending entry whose best plan is
    degraded by the busy window. ``opportunity`` is ``after - before`` where both
    minimise over the entry's OWN feasible candidates, so a task that can switch
    to an idle substitute contributes ~0 (substitutability is captured). Future
    arrivals are excluded by construction (``pending_work`` is already-arrived).
    """
    if not pending_work or not per_device:
        return []
    busy = {
        device: float(entry.get("busy_ms", 0.0))
        for device, entry in per_device.items()
    }
    marginals = []
    for entry in pending_work:
        executable = [
            c for c in entry.get("candidates") or []
            if c.get("feasible")
            and c["plan"]["action"] in ("standalone", "intra_task", "fallback")
        ]
        if not executable:
            continue
        task = entry["task"]

        def objective(c, delayed):
            terms = c["estimate"]["terms"]
            devices = set(c["plan"]["devices"])
            delay = max((busy[d] for d in devices if d in busy), default=0.0) if delayed else 0.0
            finish = float(terms["finish_ms"]) + delay
            first_tokens = [
                float(e["first_token_ms"]) + delay
                for d, e in c["estimate"].get("per_device", {}).items()
                if "first_token_ms" in e
            ]
            lateness = 0.0
            slo = task.get("slo_ttft_ms")
            if slo is not None and first_tokens:
                ttft = now_ms - int(task["arrival_ms"]) + max(first_tokens)
                lateness += max(0.0, ttft - float(slo))
            deadline = task.get("deadline_ms")
            if deadline is not None:
                lateness += max(
                    0.0, now_ms + finish - int(task["arrival_ms"]) - float(deadline)
                )
            return finish + lateness, finish, lateness

        before = min((objective(c, False) for c in executable), key=lambda v: v[0])
        after = min((objective(c, True) for c in executable), key=lambda v: v[0])
        opportunity = after[0] - before[0]
        if opportunity <= 0:
            continue
        marginals.append({
            "task_id": entry["task_id"],
            "arrival_ms": int(task["arrival_ms"]),
            "opportunity": opportunity,
            "added_wait": after[1] - before[1],
            "added_lateness": after[2] - before[2],
        })
    return marginals


def _opportunity_cost(per_device, pending_work, now_ms, params) -> float:
    """Sum of every visible task's marginal wait + lateness (v0 mechanism).

    Retained for traceability. Known pathology (A1 diagnosis, claim E): K
    non-substitutable tasks sharing ONE busy window each contribute the full
    window and are summed, so the shadow cost grows ~linearly in K even though the
    window is imposed once and drains serially. See ``_mcoc`` for the corrected,
    rank-discounted aggregation.
    """
    total = 0.0
    for m in _pending_marginals(per_device, pending_work, now_ms):
        task_id = m["task_id"]
        params["externality.opportunity.%s.added_wait_ms" % task_id] = _param(
            round(m["added_wait"], 6), "projected", "visible-task marginal wait"
        )
        params["externality.opportunity.%s.added_lateness_ms" % task_id] = _param(
            round(m["added_lateness"], 6), "projected",
            "visible-task marginal SLO/deadline lateness"
        )
        total += m["opportunity"]
    return total


def _mcoc(per_device, pending_work, now_ms, params, rank_discount="harmonic") -> float:
    """Marginal Critical Opportunity Cost (A1 improved externality, v1).

    Same per-task marginal as ``_opportunity_cost`` (substitutability preserved:
    only tasks whose best plan is degraded -- i.e. for which the selected devices
    are *critical* -- contribute). The fix is the AGGREGATION: instead of summing
    the full marginal over all K contending tasks (which over-counts a single
    shared busy window ~linearly), each task is discounted by ``1/rank`` in
    arrival order::

        mcoc = sum_{k=1..K} (1/k) * marginal_k

    Rationale: a busy window is imposed ONCE and drains the queue serially, so
    the head task (rank 1) absorbs the full marginal delay while later tasks wait
    behind predecessors and their decision is already captured in their own
    future scoring. The harmonic weight bounds growth to O(log K) instead of O(K)
    and keeps the term in the SAME units as a single task's lateness, so a fixed
    ``lam`` no longer has to trade off low- vs high-load regimes -- the failure
    mode that drove calibration to ``lam=0`` for count/opportunity.
    """
    marginals = _pending_marginals(per_device, pending_work, now_ms)
    if not marginals:
        return 0.0
    # FIFO rank among contending visible tasks; ties broken by task_id for a
    # deterministic, order-independent result.
    ordered = sorted(marginals, key=lambda m: (m["arrival_ms"], m["task_id"]))
    total = 0.0
    for rank, m in enumerate(ordered, start=1):
        weight = 1.0 / rank if rank_discount == "harmonic" else 1.0
        task_id = m["task_id"]
        params["externality.mcoc.%s.rank" % task_id] = _param(
            rank, "projected", "FIFO contention rank (1 = head)"
        )
        params["externality.mcoc.%s.weight" % task_id] = _param(
            round(weight, 6), "projected", "1/rank harmonic discount"
        )
        params["externality.mcoc.%s.marginal_ms" % task_id] = _param(
            round(m["opportunity"], 6), "projected",
            "substitutability-aware marginal (added wait + lateness)"
        )
        total += weight * m["opportunity"]
    return total


def _externality(pool, plan, per_device, pending_tasks, params) -> float:
    """Shadow cost: one busy window imposed on each queued task per device."""
    if not pending_tasks:
        return 0.0
    total = 0.0
    for device_id, entry in per_device.items():
        waiting = int(pending_tasks.get(device_id, 0))
        if waiting <= 0:
            continue
        busy_ms = float(entry.get("busy_ms", 0.0))
        params["externality.%s.window_ms" % device_id] = _param(
            round(busy_ms, 6), "calibrated",
            "v0 shadow model: waiting_tasks x device busy window",
        )
        total += busy_ms * waiting
    return total


def _risk(task, plan, pool, terms, params, ring, per_device, now_ms) -> float:
    risk = 0.0
    if plan["action"] == "intra_task" and ring is not None:
        devices = plan["devices"]
        try:
            rate_med = _ring_link_rate(pool, devices, "median", {})
            rate_worst = _ring_link_rate(pool, devices, "min", {})
        except _Pending:
            return risk
        if rate_worst["bytes_per_s"] < rate_med["bytes_per_s"]:
            scale = rate_med["bytes_per_s"] / rate_worst["bytes_per_s"]
            comm_extra = terms["comm_ms"] * (scale - 1.0)
            params["risk.comm_extra_ms"] = _param(
                round(comm_extra, 6), "measured", "comm at min-rate link"
            )
            risk += max(0.0, comm_extra)
    first_tokens = [
        e["first_token_ms"] for e in per_device.values() if "first_token_ms" in e
    ]
    slo = task.get("slo_ttft_ms")
    if slo is not None and first_tokens:
        over = now_ms - task["arrival_ms"] + max(first_tokens) - float(slo)
        if over > 0:
            params["risk.slo_ttft_over_ms"] = _param(round(over, 6), "calibrated",
                                                     "predicted TTFT past SLO")
            risk += over
    deadline = task.get("deadline_ms")
    if deadline is not None:
        over = now_ms + terms["finish_ms"] - (int(task["arrival_ms"]) + int(deadline))
        if over > 0:
            params["risk.deadline_over_ms"] = _param(round(over, 6), "calibrated",
                                                     "predicted finish past deadline")
            risk += over
    return risk


# --------------------------------------------------------------------------
# calibration helpers (S15-2: separate fit/validation, per-parameter error)
# --------------------------------------------------------------------------


def _quantile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = pct / 100.0 * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _err_stats(signed: List[float]) -> Dict[str, float]:
    abs_errs = [abs(v) for v in signed]
    return {
        "n": len(signed),
        "mae_ms": round(sum(abs_errs) / len(abs_errs), 3) if abs_errs else 0.0,
        "p50_abs_ms": round(_quantile(abs_errs, 50.0), 3),
        "p99_abs_ms": round(_quantile(abs_errs, 99.0), 3),
        "bias_ms": round(sum(signed) / len(signed), 3) if signed else 0.0,
    }


def calibrate_profiles(
    samples_by_device: Dict[str, List[Dict[str, Any]]],
    holdout_step: int = 2,
    fitter: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fit E7-style speed profiles per device with a disjoint validation split.

    ``samples_by_device`` rows need ``prompt_tokens``/``prefill_ms`` and
    optionally ``decode_ms``/``steps`` (same shape as ``sim.calibrate``).
    Index ``i % holdout_step == 0`` rows are held out of the fit.
    """
    if fitter is None:
        from sim.calibrate import fit_profile as fitter  # noqa: PLR0402
    if isinstance(holdout_step, bool) or not isinstance(holdout_step, int) or holdout_step < 2:
        raise JointSchemaError("holdout_step must be an integer >= 2")
    report: Dict[str, Any] = {"schema": "hcp-cost-calibration-v0", "devices": {}}
    for device_id, rows in sorted(samples_by_device.items()):
        if not isinstance(rows, list) or len(rows) < holdout_step + 1:
            raise JointSchemaError(
                "device %r needs at least %d samples for a fit/validation split"
                % (device_id, holdout_step + 1)
            )
        fit_rows = [r for i, r in enumerate(rows) if i % holdout_step != 0]
        val_rows = [r for i, r in enumerate(rows) if i % holdout_step == 0]
        if not fit_rows:
            raise JointSchemaError("device %r has no fit rows" % device_id)
        fitted = fitter(fit_rows)
        prefill_signed = []
        for row in val_rows:
            predicted = fitted["intercept_ms"] + fitted["ms_per_token"] * int(
                row["prompt_tokens"]
            )
            prefill_signed.append(predicted - float(row["prefill_ms"]))
        decode_signed = []
        for row in val_rows:
            if row.get("decode_ms") is not None and row.get("steps"):
                predicted = fitted["decode_ms_per_step"] * int(row["steps"])
                decode_signed.append(predicted - float(row["decode_ms"]))
        report["devices"][device_id] = {
            "profile": {
                key: fitted[key]
                for key in ("intercept_ms", "ms_per_token", "decode_ms_per_step", "fit", "n")
            },
            "validation": {
                "prefill": _err_stats(prefill_signed),
                "decode": _err_stats(decode_signed) if decode_signed else None,
            },
            "source": "calibrated",
        }
    return report


_TERM_PAIRS = (
    ("queue_ms", "admitted_ms"),
    ("comm_ms", "comm_ms"),
    ("finish_ms", "finish_ms"),
    ("mem_peak_mib", "mem_peak_mib"),
)


def term_errors(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-term prediction error by dominant provenance tag (V2 attribution).

    Each row: ``{"predicted": {...}, "realized": {...},
    "params_source": {term: tag}}``; rows missing either side for a term are
    skipped for that term.
    """
    buckets: Dict[Any, Dict[str, List[float]]] = {}
    for row in rows:
        predicted = row.get("predicted") or {}
        realized = row.get("realized") or {}
        params_source = row.get("params_source") or {}
        for pred_key, real_key in _TERM_PAIRS:
            if pred_key not in predicted or real_key not in realized:
                continue
            tag = params_source.get(pred_key, "unknown")
            buckets.setdefault(tag, {}).setdefault(pred_key, []).append(
                float(predicted[pred_key]) - float(realized[real_key])
            )
    out: Dict[str, Any] = {"schema": "hcp-term-errors-v0", "by_source": {}}
    for tag, terms in sorted(buckets.items()):
        out["by_source"][tag] = {
            term: _err_stats(signed) for term, signed in sorted(terms.items())
        }
    return out
