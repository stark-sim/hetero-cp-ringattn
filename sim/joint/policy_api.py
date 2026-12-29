"""Stable standalone-policy entry point shared by simulation and resident execution.

The caller owns arrivals, pending entries, resource commits and execution.  This
module only scores already-visible entries and returns one serializable decision
record.  It never inspects future tasks.  First-round integration deliberately
uses one device per request (``max_group=1``).
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence

from sim.joint import policies, scheduler
from sim.joint.resource import DevicePool
from sim.joint.schema import JointSchemaError


def decision_detail(
    *,
    policy: str,
    decision_id: str,
    now_ms: int,
    entry: Dict[str, Any],
    candidate: Dict[str, Any],
    reason_codes: Sequence[str],
    visible_task_ids: Sequence[str],
    lam: float,
    mu: float,
    externality_mode: str,
) -> Dict[str, Any]:
    """Decision rationale and absolute predictions without changing log schema."""
    estimate = candidate["estimate"]
    terms = estimate["terms"]
    first = [
        float(item["first_token_ms"])
        for item in estimate.get("per_device", {}).values()
        if "first_token_ms" in item
    ]
    return {
        "policy": policy,
        "decision_id": decision_id,
        "task_id": entry["task_id"],
        "at_ms": int(now_ms),
        "selected_candidate_id": candidate["plan"]["candidate_id"],
        "action": candidate["plan"]["action"],
        "devices": list(candidate["plan"]["devices"]),
        "reason_codes": list(reason_codes),
        "visible_task_ids": sorted(visible_task_ids),
        "decision_basis": {
            "score_ms": estimate.get("score_ms"),
            "own_service_ms": terms["finish_ms"],
            "externality_ms": estimate.get("externality_ms", 0.0),
            "risk_ms": estimate.get("risk_ms", 0.0),
            "lam": float(lam),
            "mu": float(mu),
            "externality_mode": externality_mode,
        },
        "predicted": {
            "start_ms": int(now_ms) + float(terms["queue_ms"]),
            "first_token_ms": int(now_ms) + max(first) if first else None,
            "finish_ms": int(now_ms) + float(terms["finish_ms"]),
            "service_ms": float(terms["finish_ms"]),
            "occupied_device_seconds": float(terms["occupied_device_seconds"]),
            "mem_peak_mib": float(terms["mem_peak_mib"]),
        },
    }


class StandalonePolicy:
    """Uniform ``decide`` API for L0 baselines and the L1 joint rule."""

    def __init__(
        self,
        pool: DevicePool,
        model_key: str,
        *,
        policy: str = scheduler.L1_POLICY_NAME,
        lam: float = 20.0,
        mu: float = 0.5,
        externality_mode: str = "opportunity",
        starvation_cap_ms: Optional[int] = 60_000,
        allow_projected: bool = True,
    ) -> None:
        if policy not in policies.JOINT_POLICY_NAMES + (scheduler.L1_POLICY_NAME,):
            raise JointSchemaError("unknown joint policy %r" % policy)
        self.policy = policy
        is_joint = policy == scheduler.L1_POLICY_NAME
        self.scheduler = scheduler.L1Scheduler(
            pool,
            model_key,
            lam=lam if is_joint else 0.0,
            mu=mu if is_joint else 0.0,
            max_group=1,
            starvation_cap_ms=starvation_cap_ms,
            allow_projected=allow_projected,
            externality_mode=externality_mode if is_joint else "none",
        )
        self._decision_seq = 0

    def prepare(
        self,
        pending: List[Dict[str, Any]],
        now_ms: int,
        *,
        active: Dict[str, int],
    ) -> None:
        self.scheduler.refresh_pending(pending, now_ms, active=active)
        for entry in pending:
            entry["candidates"] = [
                c for c in entry["candidates"]
                if c["plan"]["action"] == "standalone"
            ]

    def decide(
        self,
        pending: List[Dict[str, Any]],
        now_ms: int,
        *,
        active: Dict[str, int],
    ) -> Optional[Dict[str, Any]]:
        """Return one choice; the caller removes ``entry_index`` if accepted."""
        started = perf_counter()
        self.prepare(pending, now_ms, active=active)
        if self.policy == scheduler.L1_POLICY_NAME:
            choice = self.scheduler.decide(pending, now_ms)
            reasons = choice[2] if choice is not None else []
        else:
            choice = policies.decide(self.policy, pending)
            reasons = [self.policy, "admit"] if choice is not None else []
        if choice is None:
            return None
        index, candidate = choice[:2]
        entry = pending[index]
        self._decision_seq += 1
        detail = decision_detail(
            policy=self.policy,
            decision_id="policy-d-%d" % self._decision_seq,
            now_ms=now_ms,
            entry=entry,
            candidate=candidate,
            reason_codes=reasons,
            visible_task_ids=[e["task_id"] for e in pending],
            lam=self.scheduler.lam,
            mu=self.scheduler.mu,
            externality_mode=self.scheduler.externality_mode,
        )
        detail["entry_index"] = index
        detail["candidate"] = candidate
        detail["decision_ms"] = (perf_counter() - started) * 1000.0
        return detail
