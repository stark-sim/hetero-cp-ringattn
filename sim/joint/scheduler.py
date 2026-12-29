"""L1 joint scheduler (FR-1504, first round of the algorithm space).

Decision rule, fully explainable (plan.md §4.1):

* **joint scoring greedy** -- among all pending tasks with at least one
  feasible candidate, admit the one whose best candidate minimizes
  ``score = finish + lam*externality + mu*risk`` (``cost.estimate``), i.e.
  *who runs next* and *where / how it runs* are decided by the same argmin
  instead of the E7 two-stage split;
* **no head-of-line blockage** -- an unplaceable task gets an explicit
  ``defer`` candidate (``ready_ms = now + defer_horizon_ms``) and is logged,
  it never silently stalls the queue;
* **starvation cap** -- a task waiting longer than ``starvation_cap_ms``
  jumps the queue and takes its best executable plan;
* **replan triggers** -- ``device_change`` / ``link_change`` (pool revision
  bump), ``periodic`` and ``completion`` wakes re-decision of pending work
  (running tasks are not migrated in this round -- see plan.md §4.2);
* **version / lease checker** -- stateless port of the FR-702 staleness
  rule (``rl/scheduler.py:284``), so RL-stage decisions can validate a
  sample's policy version against the current one without any hidden state.

Every admission/non-admission produces an ``hcp-decision-log-v0`` entry via
``log_decision``; ties break deterministically by ``seq``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sim.joint import candidates as candidate_gen
from sim.joint.resource import DevicePool
from sim.joint.schema import JointSchemaError, make_decision_entry, validate_task

L1_POLICY_NAME = "l1-joint"


def staleness_check(
    current_version: int,
    policy_version: int,
    max_staleness: int,
) -> Dict[str, Any]:
    """Stateless FR-702 staleness rule (port of ``rl/scheduler.py:284``).

    Returns ``{"lag", "fresh"}``; ``fresh`` means the sample may be ingested
    (``lag <= max_staleness``).  Negative lag (future version) is rejected.
    """
    for name, value in (
        ("current_version", current_version),
        ("policy_version", policy_version),
        ("max_staleness", max_staleness),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise JointSchemaError("%s must be an int" % name)
    lag = int(current_version) - int(policy_version)
    if lag < 0:
        raise JointSchemaError(
            "policy_version %r is ahead of current_version %r"
            % (policy_version, current_version)
        )
    return {"lag": lag, "fresh": lag <= int(max_staleness)}


def lease_check(
    now_ms: int,
    granted_ts_ms: int,
    ttl_ms: int,
    *,
    released: bool = False,
) -> Dict[str, Any]:
    """Stateless rollout-lease state: active / expired / released."""
    for name, value in (
        ("now_ms", now_ms),
        ("granted_ts_ms", granted_ts_ms),
        ("ttl_ms", ttl_ms),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise JointSchemaError("%s must be an int >= 0" % name)
    if released:
        state = "released"
    elif now_ms - int(granted_ts_ms) >= int(ttl_ms):
        state = "expired"
    else:
        state = "active"
    return {
        "state": state,
        "remaining_ms": max(0, int(ttl_ms) - (int(now_ms) - int(granted_ts_ms))),
    }


class L1Scheduler:
    def __init__(
        self,
        pool: DevicePool,
        model_key: str,
        *,
        ring: Optional[Dict[str, Any]] = None,
        lam: float = 1.0,
        mu: float = 0.5,
        slots_per_worker: int = 1,
        max_group: int = 3,
        starvation_cap_ms: Optional[int] = 60_000,
        defer_horizon_ms: int = 250,
        periodic_replan_ms: Optional[int] = None,
        allow_projected: bool = True,
        externality_mode: str = "count",
    ) -> None:
        if float(lam) < 0 or float(mu) < 0:
            raise JointSchemaError("lam/mu must be >= 0")
        if externality_mode not in ("none", "count", "opportunity"):
            raise JointSchemaError("unknown externality_mode %r" % externality_mode)
        if int(defer_horizon_ms) <= 0:
            raise JointSchemaError("defer_horizon_ms must be > 0")
        if starvation_cap_ms is not None and int(starvation_cap_ms) <= 0:
            raise JointSchemaError("starvation_cap_ms must be > 0 or None")
        self.pool = pool
        self.model_key = model_key
        self.ring = ring
        self.lam = float(lam)
        self.mu = float(mu)
        self.slots = int(slots_per_worker)
        self.max_group = int(max_group)
        self.starvation_cap_ms = starvation_cap_ms
        self.defer_horizon_ms = int(defer_horizon_ms)
        self.periodic_replan_ms = periodic_replan_ms
        self.allow_projected = bool(allow_projected)
        self.externality_mode = externality_mode
        self.last_revision = pool.revision
        self.last_replan_ms: Optional[int] = None
        self._decision_seq = 0

    # ---- candidate view ---------------------------------------------------

    def slots_available(self, active: Dict[str, int]) -> Dict[str, int]:
        return {d: self.slots - int(active.get(d, 0)) for d in self.pool.device_ids()}

    def refresh(
        self,
        entry: Dict[str, Any],
        now_ms: int,
        *,
        active: Dict[str, int],
        pending: Sequence[Dict[str, Any]],
    ) -> None:
        entry["candidates"] = candidate_gen.generate(
            entry["task"], self.pool, int(now_ms),
            model_key=self.model_key, ring=self.ring,
            allow_intra=True, max_group=self.max_group,
            allow_defer=True,
            defer_ready_ms=int(now_ms) + self.defer_horizon_ms,
            slots_available=self.slots_available(active),
            pending_tasks={
                d: sum(d in other["required_devices"] for other in pending if other is not entry)
                for d in self.pool.device_ids()
            },
            pending_work=[other for other in pending if other is not entry],
            externality_mode=self.externality_mode,
            lam=self.lam, mu=self.mu,
            allow_projected=self.allow_projected,
        )

    def refresh_pending(
        self,
        pending: List[Dict[str, Any]],
        now_ms: int,
        *,
        active: Dict[str, int],
    ) -> None:
        """Refresh all visible entries, then score their marginal interactions.

        The first pass ensures opportunity scoring never depends on pending-list
        order or stale candidates. Only entries already in ``pending`` are used.
        """
        for entry in pending:
            self.refresh(entry, now_ms, active=active, pending=pending)
        # A second pass makes opportunity/mcoc marginals independent of pending
        # order. When lam==0 the externality term is zeroed, so the second pass
        # is pure waste -- skip it (identical decisions, ~2x less candidate work).
        if self.lam != 0.0 and self.externality_mode in ("opportunity", "mcoc"):
            for entry in pending:
                self.refresh(entry, now_ms, active=active, pending=pending)

    # ---- triggers -----------------------------------------------------------

    def replan_trigger(self, now_ms: int) -> Optional[str]:
        """Which non-event reason demands re-decision right now, if any."""
        if self.pool.revision != self.last_revision:
            self.last_revision = self.pool.revision
            return "device_change"  # generic resource-view revision bump
        if (
            self.periodic_replan_ms is not None
            and self.last_replan_ms is not None
            and int(now_ms) - self.last_replan_ms >= int(self.periodic_replan_ms)
        ):
            return "periodic"
        return None

    def note_replan(self, now_ms: int) -> None:
        self.last_replan_ms = int(now_ms)

    # ---- decision ----------------------------------------------------------

    def _executable(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            c for c in entry.get("candidates") or []
            if c["feasible"] and c["plan"]["action"] in ("standalone", "intra_task")
        ]

    def _best(self, cands: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        def key(c: Dict[str, Any]) -> Tuple[float, str]:
            score = c["estimate"].get("score_ms")
            return (
                float("inf") if score is None else float(score),
                c["plan"]["candidate_id"],
            )
        return min(cands, key=key)

    def decide(
        self,
        pending: List[Dict[str, Any]],
        now_ms: int,
    ) -> Optional[Tuple[int, Dict[str, Any], List[str]]]:
        """``(entry_index, candidate, reason_codes)`` or ``None`` (wait)."""
        starved = [
            (i, e) for i, e in enumerate(pending)
            if self.starvation_cap_ms is not None
            and int(now_ms) - int(e["arrival_ms"]) >= int(self.starvation_cap_ms)
            and self._executable(e)
        ]
        if starved:
            index, entry = min(
                starved, key=lambda p: (int(p[1]["arrival_ms"]), int(p[1]["seq"]))
            )
            return index, self._best(self._executable(entry)), ["starvation_cap"]

        ranked: List[Tuple[float, int, int, Dict[str, Any], List[str]]] = []
        for index, entry in enumerate(pending):
            deferred_until = entry.get("defer_until_ms")
            due = deferred_until is None or int(now_ms) >= int(deferred_until)
            exec_cands = self._executable(entry)
            if exec_cands:
                best = self._best(exec_cands)
                ranked.append((
                    float(best["estimate"]["score_ms"]),
                    int(entry["seq"]),
                    index,
                    best,
                    [L1_POLICY_NAME, "admit"],
                ))
                continue
            if not due:
                continue
            defer_c = next(
                (c for c in entry.get("candidates") or []
                 if c["feasible"] and c["plan"]["action"] == "defer"),
                None,
            )
            if defer_c is not None:
                ranked.append((
                    float("inf"),
                    int(entry["seq"]),
                    index,
                    defer_c,
                    [L1_POLICY_NAME, "defer", "no_feasible_execution"],
                ))
        if not ranked:
            return None
        ranked.sort(key=lambda r: (r[0], r[1], r[2]))
        _, _, index, cand, reasons = ranked[0]
        return index, cand, reasons

    # ---- logging ------------------------------------------------------------

    def log_decision(
        self,
        decisions: List[Dict[str, Any]],
        *,
        now_ms: int,
        trigger: str,
        entry: Dict[str, Any],
        cand: Optional[Dict[str, Any]],
        reason_codes: Sequence[str],
    ) -> None:
        validate_task(entry["task"])
        self._decision_seq += 1
        decisions.append(
            make_decision_entry(
                "d-%d" % self._decision_seq,
                int(now_ms),
                trigger,
                self.pool.revision,
                [c["plan"] for c in entry.get("candidates") or []],
                selected_candidate_id=(
                    cand["plan"]["candidate_id"] if cand is not None else None
                ),
                reason_codes=list(reason_codes),
            )
        )
