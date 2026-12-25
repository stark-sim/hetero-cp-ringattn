"""Scheduling policies isomorphic to ``rust/src/distributed/policy.rs`` (FR-1002).

Shared contract (mirrors the Rust trait docs):

* Only entries with ``admissible_now == True`` may be admitted.
* Selection is deterministic; ties break by ``enqueue_seq``, then view index.
* An empty pending view always yields ``None`` (Wait / do not admit).

Policies:

* ``fcfs``: head-of-line baseline -- only the queue head is eligible; an
  inadmissible head blocks the whole queue (``None``).
* ``capacity-greedy``: among admissible entries pick the largest KV demand
  ``prompt_tokens + max_tokens``, skipping around a blocked head.
* ``slo-aware``: entries with ``slo_ttft_ms`` first ordered by absolute TTFT
  deadline ``enqueue_ms + slo_ttft_ms`` (secondary key ``max_tokens *
  slo_tpot_ms`` when given, otherwise +inf); then TPOT-only entries ordered by
  predicted decode time ``max_tokens * slo_tpot_ms``; then no-SLO entries by
  FCFS (``enqueue_seq``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from sim.config import POLICY_NAMES


@dataclass
class PendingView:
    """Read-only snapshot of one pending request handed to a policy."""

    request_id: str
    prompt_tokens: int
    max_tokens: int
    slo_ttft_ms: Optional[int]
    slo_tpot_ms: Optional[int]
    enqueue_seq: int
    enqueue_ms: int
    admissible_now: bool


def _predicted_decode_ms(p: PendingView) -> Optional[int]:
    if p.slo_tpot_ms is None:
        return None
    return int(p.max_tokens) * int(p.slo_tpot_ms)


def _slo_priority(p: PendingView) -> Tuple[int, int, float]:
    """``(rank, primary_ms, secondary_ms)`` sort key for ``slo-aware``."""
    if p.slo_ttft_ms is not None:
        primary = int(p.enqueue_ms) + int(p.slo_ttft_ms)
        predicted = _predicted_decode_ms(p)
        secondary: float = float("inf") if predicted is None else float(predicted)
        return (0, primary, secondary)
    predicted = _predicted_decode_ms(p)
    if predicted is not None:
        return (1, predicted, 0.0)
    return (2, 0, 0.0)


def select(policy: str, pending: List[PendingView]) -> Optional[int]:
    """Return the view index to admit now, or ``None`` (Wait)."""
    if policy not in POLICY_NAMES:
        raise ValueError(
            "unknown policy %r (expected one of %s)"
            % (policy, ", ".join(POLICY_NAMES))
        )
    if not pending:
        return None
    if policy == "fcfs":
        return 0 if pending[0].admissible_now else None
    if policy == "capacity-greedy":
        best: Optional[int] = None
        best_key: Optional[Tuple[int, int, int]] = None
        for index, p in enumerate(pending):
            if not p.admissible_now:
                continue
            key = (
                -(int(p.prompt_tokens) + int(p.max_tokens)),
                int(p.enqueue_seq),
                index,
            )
            if best_key is None or key < best_key:
                best_key = key
                best = index
        return best
    # slo-aware
    best = None
    best_slo_key: Optional[Tuple[int, int, float, int, int]] = None
    for index, p in enumerate(pending):
        if not p.admissible_now:
            continue
        rank, primary, secondary = _slo_priority(p)
        key = (
            rank,
            primary,
            secondary,
            int(p.enqueue_seq),
            index,
        )
        if best_slo_key is None or key < best_slo_key:
            best_slo_key = key
            best = index
    return best
