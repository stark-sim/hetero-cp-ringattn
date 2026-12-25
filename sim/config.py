"""Simulator configuration: workers, dispatch, policy, quota (FR-1002).

``WorkerSpec`` describes one simulated worker domain (profile name + memory
capacity).  ``SimConfig`` binds a worker pool with a dispatch mode
(``cp1`` | ``ring`` | ``adaptive``), a scheduling policy isomorphic to
``rust/src/distributed/policy.rs`` (``fcfs`` | ``capacity-greedy`` |
``slo-aware``), per-worker slot quota and ring fan-out ``ring_k``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from experiments.bench.capacity import DEFAULT_RESERVE_MB, kv_budgets_bytes

DISPATCH_MODES = ("cp1", "ring", "adaptive")
POLICY_NAMES = ("fcfs", "capacity-greedy", "slo-aware")


@dataclass
class WorkerSpec:
    """One simulated worker domain."""

    profile: str
    capacity_mb: int
    reserve_mb: int = DEFAULT_RESERVE_MB
    speed_scale: float = 1.0
    name: str = ""

    def validate(self) -> None:
        if not isinstance(self.profile, str) or not self.profile:
            raise ValueError("worker profile must be a non-empty string")
        if int(self.capacity_mb) <= 0:
            raise ValueError("worker capacity_mb must be > 0")
        if int(self.reserve_mb) < 0:
            raise ValueError("worker reserve_mb must be >= 0")
        if float(self.speed_scale) <= 0.0:
            raise ValueError("worker speed_scale must be > 0")

    def budget_bytes(self) -> int:
        """KV byte budget after the activation reserve (saturating at 0)."""
        return kv_budgets_bytes(int(self.capacity_mb), int(self.reserve_mb))

    def to_dict(self, index: int) -> Dict[str, Any]:
        return {
            "index": index,
            "name": self.name or "w%d" % index,
            "profile": self.profile,
            "capacity_mb": int(self.capacity_mb),
            "reserve_mb": int(self.reserve_mb),
            "speed_scale": float(self.speed_scale),
        }


@dataclass
class SimConfig:
    """Full simulator configuration (workers + dispatch + policy + quota)."""

    workers: List[WorkerSpec] = field(default_factory=list)
    dispatch_mode: str = "adaptive"
    policy: str = "fcfs"
    slots_per_worker: int = 1
    ring_k: Optional[int] = None
    bandwidth_kbytes_per_s: Optional[float] = None

    def validate(self) -> None:
        if not self.workers:
            raise ValueError("SimConfig requires at least one worker")
        for i, w in enumerate(self.workers):
            w.validate()
            if not w.name:
                w.name = "w%d" % i
        if self.dispatch_mode not in DISPATCH_MODES:
            raise ValueError(
                "unknown dispatch_mode %r (expected one of %s)"
                % (self.dispatch_mode, ", ".join(DISPATCH_MODES))
            )
        if self.policy not in POLICY_NAMES:
            raise ValueError(
                "unknown policy %r (expected one of %s)"
                % (self.policy, ", ".join(POLICY_NAMES))
            )
        if int(self.slots_per_worker) < 1:
            raise ValueError("slots_per_worker must be >= 1")
        if self.ring_k is not None:
            k = int(self.ring_k)
            if k < 1 or k > len(self.workers):
                raise ValueError(
                    "ring_k must be within [1, %d], got %r"
                    % (len(self.workers), self.ring_k)
                )
        if self.bandwidth_kbytes_per_s is not None:
            if float(self.bandwidth_kbytes_per_s) <= 0.0:
                raise ValueError("bandwidth_kbytes_per_s must be > 0")

    def effective_ring_k(self) -> int:
        """Ring fan-out: ``ring_k`` or all workers by default."""
        if self.ring_k is None:
            return len(self.workers)
        return int(self.ring_k)

    def ring_group_indices(self) -> List[int]:
        """Worker indices forming the ring group (first ``ring_k`` workers)."""
        return list(range(self.effective_ring_k()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workers": [w.to_dict(i) for i, w in enumerate(self.workers)],
            "dispatch_mode": self.dispatch_mode,
            "policy": self.policy,
            "slots_per_worker": int(self.slots_per_worker),
            "ring_k": self.ring_k,
            "effective_ring_k": self.effective_ring_k(),
            "bandwidth_kbytes_per_s": self.bandwidth_kbytes_per_s,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimConfig":
        workers = []
        for i, item in enumerate(data.get("workers") or []):
            workers.append(
                WorkerSpec(
                    profile=str(item["profile"]),
                    capacity_mb=int(item["capacity_mb"]),
                    reserve_mb=int(item.get("reserve_mb", DEFAULT_RESERVE_MB)),
                    speed_scale=float(item.get("speed_scale", 1.0)),
                    name=str(item.get("name") or "w%d" % i),
                )
            )
        cfg = cls(
            workers=workers,
            dispatch_mode=str(data.get("dispatch_mode", "adaptive")),
            policy=str(data.get("policy", "fcfs")),
            slots_per_worker=int(data.get("slots_per_worker", 1)),
            ring_k=(
                None if data.get("ring_k") is None else int(data["ring_k"])
            ),
            bandwidth_kbytes_per_s=(
                None
                if data.get("bandwidth_kbytes_per_s") is None
                else float(data["bandwidth_kbytes_per_s"])
            ),
        )
        cfg.validate()
        return cfg


def parse_worker_specs(text: str) -> List[WorkerSpec]:
    """Parse ``--workers``: ``profile:capacity_mb[:reserve_mb[:speed_scale]],...``."""
    specs: List[WorkerSpec] = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2 or len(parts) > 4:
            raise ValueError(
                "worker spec must be profile:capacity_mb[:reserve_mb[:speed_scale]], "
                "got %r" % item
            )
        profile = parts[0].strip()
        capacity_mb = int(parts[1])
        reserve_mb = int(parts[2]) if len(parts) >= 3 and parts[2] != "" else DEFAULT_RESERVE_MB
        speed_scale = float(parts[3]) if len(parts) == 4 and parts[3] != "" else 1.0
        spec = WorkerSpec(
            profile=profile,
            capacity_mb=capacity_mb,
            reserve_mb=reserve_mb,
            speed_scale=speed_scale,
        )
        spec.validate()
        specs.append(spec)
    if not specs:
        raise ValueError("no worker specs parsed from %r" % text)
    return specs
