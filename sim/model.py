"""Service-time and capacity model functions (FR-1002).

All times are milliseconds; bandwidth is expressed in ``kB/s`` = 10^3 B/s
(same unit as 006 ``bandwidth.calibration.kbytes_per_s``), so a byte count
divided by ``kbytes_per_s`` yields milliseconds directly.

* CP=1 prefill: ``max(MIN_PREFILL_MS, intercept + slope * prompt) * speed_scale``
* CP=1 decode step: ``decode_ms_per_step * speed_scale``
* Ring prefill (k domains, capacity-aware chunks):
  ``max_i(prompt - chunk_i) * wire_bptpl * layers / bw + prefill_compute_ms``
* Ring decode step: ``layers * (k - 1) / k * wire_bptpl / bw + decode_compute_ms``
  (decode compute is not exported by 006 -> 0; noted in calibration)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench.capacity import allocate_by_capacity
from sim import MIN_PREFILL_MS
from sim.config import WorkerSpec


def worker_budget_bytes(spec: WorkerSpec) -> int:
    return spec.budget_bytes()


def cp1_prefill_ms(
    profile: Dict[str, Any],
    prompt_tokens: int,
    speed_scale: float = 1.0,
    min_prefill_ms: float = MIN_PREFILL_MS,
) -> float:
    """Empirical CP=1 prefill time, clamped at ``min_prefill_ms`` then scaled."""
    base = float(profile["intercept_ms"]) + float(profile["ms_per_token"]) * int(
        prompt_tokens
    )
    if base < float(min_prefill_ms):
        base = float(min_prefill_ms)
    return base * float(speed_scale)


def cp1_decode_step_ms(
    profile: Dict[str, Any], speed_scale: float = 1.0
) -> float:
    """Empirical CP=1 decode time per generated token step."""
    return float(profile["decode_ms_per_step"]) * float(speed_scale)


def demand_bytes(
    prompt_tokens: int, max_output_tokens: int, bytes_per_token: int
) -> int:
    """Request KV demand: ``(prompt + max_output) * bytes_per_token`` (005 total_kv)."""
    return (int(prompt_tokens) + int(max_output_tokens)) * int(bytes_per_token)


def ring_plan(
    prompt_tokens: int,
    max_output_tokens: int,
    worker_budgets: Sequence[int],
    bytes_per_token: int,
) -> Optional[Dict[str, List[int]]]:
    """Capacity-aware ring split or ``None`` when any domain overflows.

    Chunks follow 008 ``allocate_by_capacity`` (largest-remainder proportional
    to the per-domain byte budgets).  Each domain's demand is modelled as
    ``(chunk_i + max_output_tokens) * bytes_per_token`` (model-level
    approximation of the 008 per-domain ledger).
    """
    k = len(worker_budgets)
    prompt = int(prompt_tokens)
    if k < 1 or prompt < k:
        return None
    chunks = allocate_by_capacity(prompt, [int(b) for b in worker_budgets])
    demands = [
        (int(c) + int(max_output_tokens)) * int(bytes_per_token) for c in chunks
    ]
    for d, b in zip(demands, worker_budgets):
        if d > int(b):
            return None
    return {"chunks": chunks, "demands": demands}


def ring_prefill_ms(
    prompt_tokens: int,
    chunks: Sequence[int],
    ring: Dict[str, Any],
    bandwidth_kbytes_per_s: float,
) -> float:
    """Ring prefill time: bottleneck peer-recv bytes / bw + prefill compute."""
    if float(bandwidth_kbytes_per_s) <= 0.0:
        raise ValueError("bandwidth_kbytes_per_s must be > 0")
    layers = int(ring["layers"])
    wire = int(ring["wire_bytes_per_token_per_layer"])
    worst_recv_tokens = max(int(prompt_tokens) - int(c) for c in chunks)
    recv_bytes = worst_recv_tokens * wire * layers
    comm_ms = float(recv_bytes) / float(bandwidth_kbytes_per_s)
    compute_ms = float(ring.get("prefill_compute_ms") or 0.0)
    return comm_ms + compute_ms


def ring_decode_step_ms(
    k: int,
    ring: Dict[str, Any],
    bandwidth_kbytes_per_s: float,
) -> float:
    """Ring decode per-step time: ``layers * (k-1)/k * wire / bw (+ compute)``."""
    if int(k) < 1:
        raise ValueError("ring fan-out k must be >= 1")
    if float(bandwidth_kbytes_per_s) <= 0.0:
        raise ValueError("bandwidth_kbytes_per_s must be > 0")
    layers = float(int(ring["layers"]))
    wire = float(int(ring["wire_bytes_per_token_per_layer"]))
    recv_bytes = layers * float(int(k) - 1) / float(int(k)) * wire
    comm_ms = recv_bytes / float(bandwidth_kbytes_per_s)
    compute_ms = float(ring.get("decode_compute_ms") or 0.0)
    return comm_ms + compute_ms
