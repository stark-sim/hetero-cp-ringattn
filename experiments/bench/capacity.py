"""E3 capacity boundary model + scan (FR-801).

Pure-stdlib, Rust-isomorphic re-implementation of the KV byte admission chain
in ``rust/src/distributed/admission.rs``, ``rust/src/distributed/coordinator.rs``
(chunk planning + SD decode ledger), ``rust/src/capacity.rs`` (largest-remainder
sharding) and ``rust/src/model/self_driving.rs`` (frozen KV assignee schedule).

Three walls are kept separate in every output:

* admission ledger wall (model-level bytes: raw MiB - workspace reserve),
* model context wall (Qwen2-0.5B ``max_position_embeddings = 131072``),
* physical reachability wall (not modelled here; only reachable probes run).

All capacities are MiB-based (1 MiB = 1048576 bytes), matching
``admission.rs::BYTES_PER_MIB``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.bench.wire import DEFAULT_WIRE_GEOMETRY, geometry_derived

BYTES_PER_MIB = 1024 * 1024

CAPACITY_SCHEMA_VERSION = "e3-capacity-v0"

UNITS_NOTE = (
    "capacity unit = MiB (1024*1024 bytes); "
    "bytes_per_token_per_layer = 2*kv_heads*head_dim*elem_bytes"
)

DEFAULT_CONTEXTS: Tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    30000,
    32768,
    65536,
    131072,
    200000,
    262144,
    524288,
    600000,
    1048576,
)

DEFAULT_RAW_CAPACITIES_MIB: Tuple[int, ...] = (8192, 6505)
DEFAULT_RESERVE_MB = 1536
DEFAULT_MAX_TOKENS = 1
DEFAULT_REQUEST_ID = 1
DEFAULT_CONTEXT_LIMIT = 131072
DEFAULT_CONCURRENCY_CONTEXTS: Tuple[int, ...] = (1024, 30000)

LEDGER_CONCURRENCY_NOTE = (
    "byte-ledger bound only, not an implemented concurrency limit: CP=1 holds "
    "its domain exclusively (1 request per domain); a CP=2 ring group occupies "
    "both domains (1 request group)"
)


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def capacity_geometry(geom: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Validated geometry plus layer totals for the admission model."""
    derived = geometry_derived(geom)
    layers = derived["layers"]
    bptpl = derived["bytes_per_token_per_layer_kv"]
    return {
        "layers": layers,
        "heads": derived["heads"],
        "kv_heads": derived["kv_heads"],
        "head_dim": derived["head_dim"],
        "elem_bytes": derived["elem_bytes"],
        "bytes_per_token_per_layer": bptpl,
        "bytes_per_token_all_layers": layers * bptpl,
    }


def raw_capacity_bytes(raw_mb: int) -> int:
    """Raw per-domain capacity in bytes (MiB = 1024*1024)."""
    return _pos_int(raw_mb, "raw_mb") * BYTES_PER_MIB


def workspace_bytes(reserve_mb: int) -> int:
    """Fixed per-domain activation workspace reserve in bytes."""
    return _nonneg_int(reserve_mb, "reserve_mb") * BYTES_PER_MIB


def kv_budgets_bytes(raw_mb: int, reserve_mb: int) -> int:
    """KV byte budget per domain after the workspace reserve (saturating at 0)."""
    return max(0, raw_capacity_bytes(raw_mb) - workspace_bytes(reserve_mb))


def worker_tickets_mib(raw_mb: int, reserve_mb: int) -> int:
    """Worker handshake tickets (MiB): raw capacity minus reserve, saturated."""
    return max(0, _pos_int(raw_mb, "raw_mb") - _nonneg_int(reserve_mb, "reserve_mb"))


def allocate_by_capacity(prompt_len: int, capacities: Sequence[int]) -> List[int]:
    """Largest-remainder proportional allocation (Rust ``allocate_by_capacity``)."""
    prompt = _pos_int(prompt_len, "prompt_len")
    caps = [_nonneg_int(c, f"capacities[{i}]") for i, c in enumerate(capacities)]
    n = len(caps)
    if n == 0:
        raise ValueError("capacities must not be empty")
    if prompt < n:
        raise ValueError(
            f"prompt_len ({prompt}) must be >= num_domains ({n}) "
            "to give each domain at least 1 token"
        )
    total = sum(caps)
    if total == 0:
        base = prompt // n
        rem = prompt % n
        return [base + (1 if i < rem else 0) for i in range(n)]

    chunks = [(prompt * c) // total for c in caps]
    tokens_consumed = 0
    for i in range(n):
        if chunks[i] == 0:
            chunks[i] = 1
        tokens_consumed += chunks[i]

    if tokens_consumed > prompt:
        excess = tokens_consumed - prompt
        while excess > 0:
            # Rust ``max_by_key`` returns the last index on ties.
            max_idx = max(range(n), key=lambda i: (chunks[i], i))
            if chunks[max_idx] > 1:
                chunks[max_idx] -= 1
                excess -= 1
            else:
                break

    distributed = sum(chunks)
    remainder = max(0, prompt - distributed)
    if remainder > 0:
        fractions: List[Tuple[int, float]] = []
        for i, c in enumerate(caps):
            exact = float(prompt) * float(c) / float(total)
            fractions.append((i, exact - float(chunks[i])))
        # Stable descending sort: ties keep ascending domain order.
        fractions.sort(key=lambda item: -item[1])
        for i, _ in fractions[:remainder]:
            chunks[i] += 1
    return chunks


def plan_chunk_sizes(
    prompt_tokens: int,
    domains: int,
    capacity_aware: bool = False,
    tickets: Optional[Sequence[int]] = None,
) -> List[int]:
    """Chunk planning: capacity-aware largest-remainder or even ceil split.

    Mirrors ``coordinator.rs::plan_chunk_sizes`` (explicit ``--chunk-sizes``
    override is the caller's concern, not this helper).
    """
    prompt = _pos_int(prompt_tokens, "prompt_tokens")
    n = _pos_int(domains, "domains")
    if capacity_aware and prompt >= n:
        if tickets is None or len(tickets) != n:
            raise ValueError(
                "capacity_aware planning requires tickets with one entry per domain"
            )
        return allocate_by_capacity(prompt, tickets)
    chunk_size = max(1, (prompt + n - 1) // n)
    chunks: List[int] = []
    offset = 0
    for i in range(n):
        end = prompt if i == n - 1 else min(offset + chunk_size, prompt)
        chunks.append(end - offset)
        offset = end
    for i, size in enumerate(chunks):
        if size == 0:
            raise ValueError(
                f"prompt too short for {n} domains: domain {i} received 0 tokens "
                f"(total {prompt} tokens, {n} domains). Each domain needs at least 1 token."
            )
    return chunks


def frozen_assignee_sequence(
    tickets: Sequence[int], request_id: int, total_units: int
) -> Dict[str, Any]:
    """Frozen KV assignee schedule (Rust ``FrozenKvAssigneeSchedule``).

    Returns ``{"sequence", "counts", "phase", "total_units"}`` where
    ``sequence[k]`` is the domain owning unit ``k``.
    """
    caps = [_nonneg_int(t, f"tickets[{i}]") for i, t in enumerate(tickets)]
    if not caps:
        raise ValueError("KV assignee schedule requires at least one worker")
    units = _pos_int(total_units, "total_units")
    if isinstance(request_id, bool) or not isinstance(request_id, int) or request_id < 0:
        raise ValueError(f"request_id must be a non-negative int, got {request_id!r}")
    capacity_sum = sum(caps)
    if capacity_sum == 0:
        raise ValueError("KV assignee schedule requires non-zero capacity")

    counts: List[int] = []
    remainders: List[Tuple[int, int]] = []
    for domain, t in enumerate(caps):
        numerator = units * t
        counts.append(numerator // capacity_sum)
        remainders.append((domain, numerator % capacity_sum))
    remainders.sort(key=lambda item: (-item[1], item[0]))
    assigned = sum(counts)
    remaining = units - assigned
    for domain, _ in remainders[:remaining]:
        counts[domain] += 1

    n = len(counts)
    scores = [0] * n
    sequence: List[int] = []
    for _ in range(units):
        for d in range(n):
            scores[d] += counts[d]
        # max score; ties pick the smaller domain index (Rust comparator).
        selected = max(range(n), key=lambda d: (scores[d], -d))
        scores[selected] -= units
        sequence.append(selected)

    return {
        "sequence": sequence,
        "counts": counts,
        "phase": request_id % units,
        "total_units": units,
    }


def assignee_for(
    schedule: Dict[str, Any],
    token_offset: int,
    layer_idx: int,
    layers: int,
) -> Optional[int]:
    """Domain owning (token_offset, layer_idx) under a frozen schedule."""
    if layers <= 0 or layer_idx < 0 or layer_idx >= layers:
        return None
    if token_offset < 0:
        return None
    ordinal = token_offset * layers + layer_idx
    sequence = schedule["sequence"]
    if ordinal >= len(sequence):
        return None
    index = (schedule["phase"] + ordinal) % len(sequence)
    return sequence[index]


def service_layer_capacities_sd(
    tickets: Sequence[int],
    request_id: int,
    chunk_sizes: Sequence[int],
    max_tokens: int,
    layers: int,
    headroom: Optional[Sequence[int]] = None,
) -> List[List[int]]:
    """Per-domain per-layer KV capacities for the frozen SD decode schedule."""
    n_layers = _pos_int(layers, "layers")
    max_tok = _pos_int(max_tokens, "max_tokens")
    domains = len(chunk_sizes)
    if len(tickets) != domains:
        raise ValueError(
            f"SD decode reservation tickets/domains mismatch: {len(tickets)} vs {domains}"
        )
    if headroom is None:
        headroom_list = [0] * domains
    else:
        if len(headroom) != domains:
            raise ValueError(
                f"SD decode reservation headroom/domains mismatch: {len(headroom)} vs {domains}"
            )
        headroom_list = [_nonneg_int(h, f"headroom[{i}]") for i, h in enumerate(headroom)]
    schedule = frozen_assignee_sequence(tickets, request_id, max_tok * n_layers)
    result: List[List[int]] = []
    for domain in range(domains):
        chunk = chunk_sizes[domain]
        row: List[int] = []
        for layer_idx in range(n_layers):
            owned = 0
            for token_offset in range(max_tok):
                if assignee_for(schedule, token_offset, layer_idx, n_layers) == domain:
                    owned += 1
            row.append(chunk + owned + headroom_list[domain])
        result.append(row)
    return result


def standalone_layer_capacities(
    prompt_tokens: int, max_tokens: int, layers: int
) -> List[int]:
    """CP=1 standalone per-layer capacities: prompt + max_tokens on every layer."""
    n_layers = _pos_int(layers, "layers")
    prompt = _nonneg_int(prompt_tokens, "prompt_tokens")
    max_tok = _nonneg_int(max_tokens, "max_tokens")
    return [prompt + max_tok] * n_layers


class CapacityExceeded(Exception):
    """Per-domain admission failure (Rust ``CapacityExceeded``)."""

    def __init__(
        self,
        domain: int,
        active_kv_bytes: int,
        required_kv_bytes: int,
        workspace_bytes: int,
        capacity_bytes: int,
        message: Optional[str] = None,
    ) -> None:
        self.domain = domain
        self.active_kv_bytes = active_kv_bytes
        self.required_kv_bytes = required_kv_bytes
        self.workspace_bytes = workspace_bytes
        self.capacity_bytes = capacity_bytes
        if message is None:
            message = (
                f"KV admission domain {domain}: active={active_kv_bytes} + "
                f"required_kv={required_kv_bytes} + workspace={workspace_bytes} "
                f"> capacity={capacity_bytes} bytes"
            )
        super().__init__(message)


class StandaloneCapacityExceeded(CapacityExceeded):
    """CP=1 wrapper matching the coordinator rejection text."""

    def __init__(self, inner: CapacityExceeded) -> None:
        super().__init__(
            inner.domain,
            inner.active_kv_bytes,
            inner.required_kv_bytes,
            inner.workspace_bytes,
            inner.capacity_bytes,
            message=f"capacity: no single domain fits request: {inner}",
        )
        self.inner = inner


def evaluate_demand(
    raw_capacity_mb: Sequence[int],
    active_kv_bytes: Sequence[int],
    chunk_sizes: Sequence[int],
    layer_kv_capacities: Sequence[Sequence[int]],
    geometry: Optional[Dict[str, int]],
    workspace_reserve_mb: int,
) -> Dict[str, Any]:
    """Rust ``evaluate_demand``: per-domain P/D/workspace check, atomic reject."""
    domains = len(chunk_sizes)
    if domains == 0:
        raise ValueError("KV admission requires at least one domain")
    if len(raw_capacity_mb) != domains:
        raise ValueError(
            f"KV admission domain count mismatch: {domains} domains vs "
            f"{len(raw_capacity_mb)} capacities"
        )
    if len(active_kv_bytes) != domains:
        raise ValueError(
            f"KV admission domain count mismatch: {domains} domains vs "
            f"{len(active_kv_bytes)} capacities"
        )
    if len(layer_kv_capacities) != domains:
        raise ValueError(
            f"KV admission domain count mismatch: {domains} domains vs "
            f"{len(layer_kv_capacities)} capacities"
        )
    layers = len(layer_kv_capacities[0])
    if layers == 0:
        raise ValueError("KV admission requires at least one layer")
    for domain, layer_caps in enumerate(layer_kv_capacities):
        if len(layer_caps) != layers:
            raise ValueError(
                f"KV admission domain {domain} has {len(layer_caps)} layers, "
                f"expected {layers}"
            )

    bptpl = capacity_geometry(geometry)["bytes_per_token_per_layer"]
    workspace = workspace_bytes(workspace_reserve_mb)
    capacities = [raw_capacity_bytes(mb) for mb in raw_capacity_mb]

    p_kv_list: List[int] = []
    d_kv_list: List[int] = []
    total_kv_list: List[int] = []
    for domain in range(domains):
        chunk_tokens = _nonneg_int(chunk_sizes[domain], f"chunk_sizes[{domain}]")
        layer_caps = layer_kv_capacities[domain]
        decode_token_units = 0
        for layer_idx, layer_capacity in enumerate(layer_caps):
            layer_cap = _nonneg_int(layer_capacity, "layer_capacity")
            if layer_cap < chunk_tokens:
                raise ValueError(
                    f"KV admission domain {domain} layer {layer_idx}: chunk "
                    f"{chunk_tokens} tokens exceeds layer capacity {layer_cap}"
                )
            decode_token_units += layer_cap - chunk_tokens
        prompt_token_units = layers * chunk_tokens
        p_kv = prompt_token_units * bptpl
        d_kv = decode_token_units * bptpl
        total_kv = p_kv + d_kv
        active = _nonneg_int(active_kv_bytes[domain], f"active_kv_bytes[{domain}]")
        if active + total_kv + workspace > capacities[domain]:
            raise CapacityExceeded(
                domain,
                active,
                total_kv,
                workspace,
                capacities[domain],
            )
        p_kv_list.append(p_kv)
        d_kv_list.append(d_kv)
        total_kv_list.append(total_kv)

    return {
        "bytes_per_token_per_layer": bptpl,
        "p_kv_bytes_per_domain": p_kv_list,
        "d_kv_bytes_per_domain": d_kv_list,
        "workspace_bytes_per_domain": [workspace] * domains,
        "total_kv_bytes_per_domain": total_kv_list,
    }


def evaluate_standalone_demand(
    raw_capacity_mb: Sequence[int],
    active_kv_bytes: Sequence[int],
    domain: int,
    prompt_tokens: int,
    max_tokens: int,
    layers: int,
    geometry: Optional[Dict[str, int]],
    workspace_reserve_mb: int,
) -> Dict[str, Any]:
    """Rust ``evaluate_standalone_demand`` on single-domain slices."""
    if len(raw_capacity_mb) != len(active_kv_bytes):
        raise ValueError(
            f"KV admission domain count mismatch: {len(raw_capacity_mb)} domains "
            f"vs {len(active_kv_bytes)} capacities"
        )
    if len(raw_capacity_mb) == 0:
        raise ValueError("KV admission requires at least one domain")
    if domain < 0 or domain >= len(raw_capacity_mb):
        raise ValueError(
            f"KV admission domain {domain} out of range for {len(raw_capacity_mb)} domains"
        )
    layer_caps = standalone_layer_capacities(prompt_tokens, max_tokens, layers)
    try:
        return evaluate_demand(
            list(raw_capacity_mb[domain : domain + 1]),
            list(active_kv_bytes[domain : domain + 1]),
            [prompt_tokens],
            [layer_caps],
            geometry,
            workspace_reserve_mb,
        )
    except CapacityExceeded as exc:
        raise StandaloneCapacityExceeded(exc) from exc


def _demand_arrays(
    chunks: Sequence[int],
    layer_caps: Sequence[Sequence[int]],
    layers: int,
    bptpl: int,
) -> Tuple[List[int], List[int], List[int]]:
    p_list: List[int] = []
    d_list: List[int] = []
    t_list: List[int] = []
    for domain, chunk in enumerate(chunks):
        decode_units = sum(lc - chunk for lc in layer_caps[domain])
        p_kv = layers * chunk * bptpl
        d_kv = decode_units * bptpl
        p_list.append(p_kv)
        d_list.append(d_kv)
        t_list.append(p_kv + d_kv)
    return p_list, d_list, t_list


def _ring_row(
    mode: str,
    chunks: List[int],
    layer_caps: List[List[int]],
    raw_capacity_mb: Sequence[int],
    workspace: int,
    layers: int,
    bptpl: int,
    reserve_mb: int,
    geometry: Dict[str, int],
) -> Dict[str, Any]:
    p_list, d_list, t_list = _demand_arrays(chunks, layer_caps, layers, bptpl)
    domains = len(chunks)
    row: Dict[str, Any] = {
        "mode": mode,
        "chunks": list(chunks),
        "p_kv_bytes": p_list,
        "d_kv_bytes": d_list,
        "total_kv_bytes": t_list,
        "workspace_bytes": [workspace] * domains,
        "capacity_bytes": [raw_capacity_bytes(mb) for mb in raw_capacity_mb],
        "verdict": "accepted",
    }
    try:
        evaluate_demand(
            raw_capacity_mb,
            [0] * domains,
            chunks,
            layer_caps,
            geometry,
            reserve_mb,
        )
    except CapacityExceeded as exc:
        row["verdict"] = "rejected"
        row["rejected_domain"] = exc.domain
        row["active_kv_bytes"] = exc.active_kv_bytes
        row["required_kv_bytes"] = exc.required_kv_bytes
        row["rejected_workspace_bytes"] = exc.workspace_bytes
        row["rejected_capacity_bytes"] = exc.capacity_bytes
    return row


def _best_domain(raw_capacity_mb: Sequence[int]) -> int:
    best = 0
    for d in range(1, len(raw_capacity_mb)):
        if raw_capacity_mb[d] > raw_capacity_mb[best]:
            best = d
    return best


def _cp1_row(
    n: int,
    raw_capacity_mb: Sequence[int],
    reserve_mb: int,
    max_tokens: int,
    layers: int,
    bptpl: int,
    geometry: Dict[str, int],
    best_domain: int,
) -> Dict[str, Any]:
    workspace = workspace_bytes(reserve_mb)
    capacity = [raw_capacity_bytes(mb) for mb in raw_capacity_mb]
    p_kv = layers * n * bptpl
    d_kv = layers * max_tokens * bptpl
    total_kv = p_kv + d_kv
    row: Dict[str, Any] = {
        "domain": best_domain,
        "p_kv_bytes": p_kv,
        "d_kv_bytes": d_kv,
        "total_kv_bytes": total_kv,
        "workspace_bytes": workspace,
        "capacity_bytes": capacity[best_domain],
        "verdict": "accepted",
    }
    try:
        evaluate_standalone_demand(
            raw_capacity_mb,
            [0] * len(raw_capacity_mb),
            best_domain,
            n,
            max_tokens,
            layers,
            geometry,
            reserve_mb,
        )
    except CapacityExceeded as exc:
        row["verdict"] = "rejected"
        row["rejected_domain"] = exc.domain
        row["active_kv_bytes"] = exc.active_kv_bytes
        row["required_kv_bytes"] = exc.required_kv_bytes
        row["rejected_workspace_bytes"] = exc.workspace_bytes
        row["rejected_capacity_bytes"] = exc.capacity_bytes
    return row


def _ring_fits(
    prompt_tokens: int,
    raw_capacity_mb: Sequence[int],
    reserve_mb: int,
    geometry: Dict[str, int],
    tickets: Sequence[int],
    max_tokens: int,
    request_id: int,
    capacity_aware: bool,
) -> bool:
    layers = geometry["layers"]
    domains = len(raw_capacity_mb)
    if prompt_tokens < domains:
        return False
    chunks = plan_chunk_sizes(
        prompt_tokens, domains, capacity_aware=capacity_aware, tickets=tickets
    )
    layer_caps = service_layer_capacities_sd(
        tickets, request_id, chunks, max_tokens, layers, None
    )
    try:
        evaluate_demand(
            raw_capacity_mb,
            [0] * domains,
            chunks,
            layer_caps,
            geometry,
            reserve_mb,
        )
    except CapacityExceeded:
        return False
    return True


def _max_ring_prompt(
    raw_capacity_mb: Sequence[int],
    reserve_mb: int,
    geometry: Dict[str, int],
    tickets: Sequence[int],
    max_tokens: int,
    request_id: int,
    capacity_aware: bool,
) -> int:
    """Binary search the largest prompt accepted by evaluate_demand (monotone)."""
    layers = geometry["layers"]
    bptpl = geometry["bytes_per_token_per_layer"]
    layer_rate = layers * bptpl
    domains = len(raw_capacity_mb)
    total_budget = sum(
        kv_budgets_bytes(mb, reserve_mb) for mb in raw_capacity_mb
    )
    if total_budget <= 0:
        return 0
    hi = total_budget // layer_rate + 1
    if hi <= domains:
        return 0

    def fits(n: int) -> bool:
        return _ring_fits(
            n,
            raw_capacity_mb,
            reserve_mb,
            geometry,
            tickets,
            max_tokens,
            request_id,
            capacity_aware,
        )

    if not fits(domains):
        return 0
    lo = domains
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _concurrency_rows(
    contexts: Sequence[int],
    raw_capacity_mb: Sequence[int],
    reserve_mb: int,
    geometry: Dict[str, int],
    tickets: Sequence[int],
    max_tokens: int,
    request_id: int,
) -> List[Dict[str, Any]]:
    layers = geometry["layers"]
    bptpl = geometry["bytes_per_token_per_layer"]
    domains = len(raw_capacity_mb)
    workspace = workspace_bytes(reserve_mb)
    rows: List[Dict[str, Any]] = []
    for n in contexts:
        # CP=1 on the best domain.
        best = _best_domain(raw_capacity_mb)
        cp1_total = layers * (n + max_tokens) * bptpl
        cp1_budget = max(0, raw_capacity_bytes(raw_capacity_mb[best]) - workspace)
        rows.append(
            {
                "context": n,
                "mode": "cp1",
                "domain": best,
                "total_kv_request_bytes": cp1_total,
                "budget_bytes": cp1_budget,
                "raw_capacity_bytes": raw_capacity_bytes(raw_capacity_mb[best]),
                "concurrency_with_budget": (
                    cp1_budget // cp1_total if cp1_total > 0 else None
                ),
                "concurrency_raw_capacity": (
                    raw_capacity_bytes(raw_capacity_mb[best]) // cp1_total
                    if cp1_total > 0
                    else None
                ),
            }
        )
        for mode, aware in (("ring_even", False), ("ring_capacity_aware", True)):
            chunks = plan_chunk_sizes(
                n, domains, capacity_aware=aware, tickets=tickets
            )
            layer_caps = service_layer_capacities_sd(
                tickets, request_id, chunks, max_tokens, layers, None
            )
            _, _, totals = _demand_arrays(chunks, layer_caps, layers, bptpl)
            per_domain = []
            for d in range(domains):
                budget = max(0, raw_capacity_bytes(raw_capacity_mb[d]) - workspace)
                raw_bytes = raw_capacity_bytes(raw_capacity_mb[d])
                total = totals[d]
                per_domain.append(
                    {
                        "domain": d,
                        "total_kv_request_bytes": total,
                        "budget_bytes": budget,
                        "raw_capacity_bytes": raw_bytes,
                        "concurrency_with_budget": (
                            budget // total if total > 0 else None
                        ),
                        "concurrency_raw_capacity": (
                            raw_bytes // total if total > 0 else None
                        ),
                    }
                )
            rows.append(
                {
                    "context": n,
                    "mode": mode,
                    "chunks": list(chunks),
                    "per_domain": per_domain,
                }
            )
    return rows


def capacity_scan(
    raw_capacities_mib: Sequence[int] = DEFAULT_RAW_CAPACITIES_MIB,
    reserve_mb: int = DEFAULT_RESERVE_MB,
    geometry: Optional[Dict[str, int]] = None,
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    request_id: int = DEFAULT_REQUEST_ID,
    source: str = "model",
    context_limit: int = DEFAULT_CONTEXT_LIMIT,
    concurrency_contexts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Scan CP=1 vs CP=2 ring admission across prompt lengths plus ceilings."""
    raw = [_pos_int(mb, f"raw_capacities_mib[{i}]") for i, mb in enumerate(raw_capacities_mib)]
    if not raw:
        raise ValueError("raw_capacities_mib must not be empty")
    reserve = _nonneg_int(reserve_mb, "reserve_mb")
    max_tok = _pos_int(max_tokens, "max_tokens")
    if isinstance(request_id, bool) or not isinstance(request_id, int) or request_id < 0:
        raise ValueError(f"request_id must be a non-negative int, got {request_id!r}")
    ctx_list = [_pos_int(c, f"contexts[{i}]") for i, c in enumerate(contexts)]
    if not ctx_list:
        raise ValueError("contexts must not be empty")
    limit = _pos_int(context_limit, "context_limit")
    geo = capacity_geometry(geometry)
    layers = geo["layers"]
    bptpl = geo["bytes_per_token_per_layer"]
    domains = len(raw)
    if domains < 2:
        raise ValueError("capacity_scan needs at least two domains for ring comparison")
    for c in ctx_list:
        if c < domains:
            raise ValueError(
                f"context {c} is shorter than domain count {domains}; "
                "align must give each domain at least 1 token"
            )
    tickets = [worker_tickets_mib(mb, reserve) for mb in raw]
    best = _best_domain(raw)
    workspace = workspace_bytes(reserve)

    scan_rows: List[Dict[str, Any]] = []
    for n in ctx_list:
        row: Dict[str, Any] = {
            "context": n,
            "beyond_model_context": n > limit,
            "cp1": _cp1_row(n, raw, reserve, max_tok, layers, bptpl, geo, best),
        }
        chunks_even = plan_chunk_sizes(n, domains, capacity_aware=False)
        caps_even = service_layer_capacities_sd(
            tickets, request_id, chunks_even, max_tok, layers, None
        )
        row["ring_even"] = _ring_row(
            "even", chunks_even, caps_even, raw, workspace, layers, bptpl, reserve, geo
        )
        chunks_aware = plan_chunk_sizes(
            n, domains, capacity_aware=True, tickets=tickets
        )
        caps_aware = service_layer_capacities_sd(
            tickets, request_id, chunks_aware, max_tok, layers, None
        )
        row["ring_capacity_aware"] = _ring_row(
            "capacity_aware",
            chunks_aware,
            caps_aware,
            raw,
            workspace,
            layers,
            bptpl,
            reserve,
            geo,
        )
        scan_rows.append(row)

    # Ceilings: analytic CP=1 per domain, binary-search CP=2 ring per mode.
    layer_rate = layers * bptpl
    cp1_by_domain = []
    for d, mb in enumerate(raw):
        budget = kv_budgets_bytes(mb, reserve)
        cp1_by_domain.append(
            {
                "domain": d,
                "raw_capacity_mib": mb,
                "budget_bytes": budget,
                "max_prompt_tokens": max(0, budget // layer_rate - max_tok),
            }
        )
    cp1_max = cp1_by_domain[best]["max_prompt_tokens"]
    ring_even_max = _max_ring_prompt(
        raw, reserve, geo, tickets, max_tok, request_id, capacity_aware=False
    )
    ring_aware_max = _max_ring_prompt(
        raw, reserve, geo, tickets, max_tok, request_id, capacity_aware=True
    )
    total_budget = sum(kv_budgets_bytes(mb, reserve) for mb in raw)
    best_budget = kv_budgets_bytes(raw[best], reserve)
    ceilings: Dict[str, Any] = {
        "cp1_by_domain": cp1_by_domain,
        "cp1_best_domain": best,
        "cp1_max_prompt_tokens": cp1_max,
        "ring_even_max_prompt_tokens": ring_even_max,
        "ring_capacity_aware_max_prompt_tokens": ring_aware_max,
        "aggregate_ratio_ring_even_over_cp1": (
            round(ring_even_max / cp1_max, 4) if cp1_max > 0 else None
        ),
        "aggregate_ratio_ring_capacity_aware_over_cp1": (
            round(ring_aware_max / cp1_max, 4) if cp1_max > 0 else None
        ),
        "aggregate_budget_bytes": total_budget,
        "aggregate_budget_ratio_over_cp1_budget": (
            round(total_budget / best_budget, 4) if best_budget > 0 else None
        ),
        "decode_counts": frozen_assignee_sequence(
            tickets, request_id, max_tok * layers
        )["counts"],
    }

    if concurrency_contexts is None:
        concurrency_ctx = [c for c in DEFAULT_CONCURRENCY_CONTEXTS if c in ctx_list]
        if not concurrency_ctx:
            concurrency_ctx = [ctx_list[0]]
    else:
        concurrency_ctx = [
            _pos_int(c, "concurrency_contexts entry") for c in concurrency_contexts
        ]
    concurrency_rows = _concurrency_rows(
        concurrency_ctx, raw, reserve, geo, tickets, max_tok, request_id
    )

    verdict_summary: Dict[str, Any] = {}
    for key in ("cp1", "ring_even", "ring_capacity_aware"):
        accepted = [row["context"] for row in scan_rows if row[key]["verdict"] == "accepted"]
        rejected = [row["context"] for row in scan_rows if row[key]["verdict"] == "rejected"]
        verdict_summary[key] = {
            "accepted_contexts": accepted,
            "rejected_contexts": rejected,
        }

    return {
        "schema": CAPACITY_SCHEMA_VERSION,
        "meta": {
            "source": source,
            "geometry": geo,
            "bytes_per_token_per_layer": bptpl,
            "bytes_per_token_all_layers": layer_rate,
            "raw_capacities_mib": raw,
            "reserve_mb": reserve,
            "tickets_mib": tickets,
            "max_tokens": max_tok,
            "request_id": request_id,
            "context_limit": limit,
            "contexts": ctx_list,
            "units_note": UNITS_NOTE,
            "model_level_note": (
                "contexts above context_limit are flagged beyond_model_context=true "
                "and are model-level admission results only; no physical run at 30k+"
            ),
        },
        "scan": scan_rows,
        "ceilings": ceilings,
        "ledger_concurrency": {
            "note": LEDGER_CONCURRENCY_NOTE,
            "rows": concurrency_rows,
        },
        "verdict_summary": verdict_summary,
    }


_RX_CAPACITIES = re.compile(
    r"\[coordinator\] worker capacities after (\d+) MiB activation reserve: "
    r"\[([^\]]*)\] MiB"
)
_RX_ADMISSION = re.compile(
    r"\[coordinator\] (standalone|service) request (\d+)(?: domain (\d+))? "
    r"KV byte admission: p_kv=\[([^\]]*)\] d_kv=\[([^\]]*)\] "
    r"workspace=\[([^\]]*)\] active=\[([^\]]*)\] total_kv=\[([^\]]*)\] "
    r"bytes_per_token_per_layer=(\d+) status=(accepted|rejected)"
)
_RX_REJECTION = re.compile(
    r"\[coordinator\] request (\d+) rejected: capacity: no single domain fits "
    r"request: KV admission domain (\d+): active=(\d+) \+ required_kv=(\d+) \+ "
    r"workspace=(\d+) > capacity=(\d+) bytes"
)


def _parse_ints_field(text: str) -> List[int]:
    items = [part.strip() for part in text.split(",") if part.strip()]
    values: List[int] = []
    for item in items:
        values.append(int(item))
    return values


def parse_coordinator_capacity_log(text: str) -> Dict[str, Any]:
    """Parse coordinator KV byte admission lines (FR-802).

    Recognises three line families:

    * ``worker capacities after N MiB activation reserve: [..] MiB``
    * ``(standalone|service) request R ... KV byte admission: p_kv=... status=...``
    * ``request R rejected: capacity: no single domain fits request: ...``

    Lines that look like admission output but do not match are counted in
    ``unparsed_admission_lines`` instead of raising.
    """
    capacities: Optional[Dict[str, Any]] = None
    admissions: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []
    unparsed = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _RX_CAPACITIES.search(line)
        if match:
            try:
                tickets = _parse_ints_field(match.group(2))
            except ValueError:
                unparsed += 1
                continue
            capacities = {
                "reserve_mb": int(match.group(1)),
                "tickets_mib": tickets,
            }
            continue
        match = _RX_ADMISSION.search(line)
        if match:
            try:
                p_kv = _parse_ints_field(match.group(4))
                d_kv = _parse_ints_field(match.group(5))
                workspace = _parse_ints_field(match.group(6))
                active = _parse_ints_field(match.group(7))
                total_kv = _parse_ints_field(match.group(8))
            except ValueError:
                unparsed += 1
                continue
            admissions.append(
                {
                    "kind": match.group(1),
                    "request_id": int(match.group(2)),
                    "domain": int(match.group(3)) if match.group(3) is not None else None,
                    "p_kv": p_kv,
                    "d_kv": d_kv,
                    "workspace": workspace,
                    "active": active,
                    "total_kv": total_kv,
                    "bytes_per_token_per_layer": int(match.group(9)),
                    "status": match.group(10),
                }
            )
            continue
        match = _RX_REJECTION.search(line)
        if match:
            rejections.append(
                {
                    "request_id": int(match.group(1)),
                    "domain": int(match.group(2)),
                    "active": int(match.group(3)),
                    "required_kv": int(match.group(4)),
                    "workspace": int(match.group(5)),
                    "capacity": int(match.group(6)),
                }
            )
            continue
        if "[coordinator]" in line and (
            "KV byte admission" in line or "capacity:" in line
        ):
            unparsed += 1
    return {
        "capacities": capacities,
        "admissions": admissions,
        "rejections": rejections,
        "unparsed_admission_lines": unparsed,
    }


def check_admission_log(
    text: str,
    raw_capacities_mib: Sequence[int],
    reserve_mb: int,
    geometry: Optional[Dict[str, int]] = None,
    max_tokens: Optional[int] = None,
    prompts: Optional[Sequence[int]] = None,
    rejected_prompts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Recompute coordinator admission lines with the Rust-isomorphic model.

    ``prompts`` (if given) is consumed in admission order and compared to the
    prompt inferred from ``p_kv``.  ``rejected_prompts`` (if given) is
    consumed in rejection order and compared to ``required_kv`` assuming the
    rejection used ``layers * prompt * bptpl + layers * 1 * bptpl``.
    """
    parsed = parse_coordinator_capacity_log(text)
    raw = [
        _pos_int(mb, f"raw_capacities_mib[{i}]")
        for i, mb in enumerate(raw_capacities_mib)
    ]
    if not raw:
        raise ValueError("raw_capacities_mib must not be empty")
    reserve = _nonneg_int(reserve_mb, "reserve_mb")
    geo = capacity_geometry(geometry)
    layers = geo["layers"]
    bptpl = geo["bytes_per_token_per_layer"]
    layer_rate = layers * bptpl
    domains = len(raw)
    workspace = workspace_bytes(reserve)
    capacities = [raw_capacity_bytes(mb) for mb in raw]

    details: List[Dict[str, Any]] = []
    skipped_details: List[str] = []
    mismatch_total = 0
    checked = 0

    cap_log = parsed["capacities"]
    if cap_log is not None:
        checked += 1
        mismatches: List[str] = []
        if cap_log["reserve_mb"] != reserve:
            mismatches.append(
                f"capacities reserve_mb log={cap_log['reserve_mb']} expected={reserve}"
            )
        tickets_log = cap_log["tickets_mib"]
        expected_tickets = [worker_tickets_mib(mb, reserve) for mb in raw]
        if len(tickets_log) != domains:
            mismatches.append(
                f"capacities tickets len log={len(tickets_log)} expected={domains}"
            )
        else:
            for d in range(domains):
                if tickets_log[d] != expected_tickets[d]:
                    mismatches.append(
                        f"tickets[{d}] log={tickets_log[d]} expected={expected_tickets[d]}"
                    )
        details.append(
            {
                "kind": "capacities",
                "ok": not mismatches,
                "mismatches": mismatches,
                "computed": {"tickets_mib": expected_tickets},
            }
        )
        mismatch_total += len(mismatches)
    else:
        skipped_details.append(
            "no worker capacities line in log; tickets derived from raw - reserve"
        )

    if cap_log is not None and len(cap_log["tickets_mib"]) == domains:
        sd_tickets = list(cap_log["tickets_mib"])
    else:
        sd_tickets = [worker_tickets_mib(mb, reserve) for mb in raw]

    prompt_list = list(prompts) if prompts is not None else None

    for adm_idx, adm in enumerate(parsed["admissions"]):
        checked += 1
        mismatches = []
        computed: Dict[str, Any] = {}
        kind = adm["kind"]
        rid = adm["request_id"]
        p_kv = adm["p_kv"]
        d_kv = adm["d_kv"]
        ws = adm["workspace"]
        active = adm["active"]
        total = adm["total_kv"]
        if adm["bytes_per_token_per_layer"] != bptpl:
            mismatches.append(
                f"bytes_per_token_per_layer log={adm['bytes_per_token_per_layer']} "
                f"expected={bptpl}"
            )
        if len(p_kv) != len(d_kv) or len(p_kv) != len(ws) or len(p_kv) != len(total):
            mismatches.append(
                "array length mismatch p_kv={} d_kv={} workspace={} total_kv={}".format(
                    len(p_kv), len(d_kv), len(ws), len(total)
                )
            )
            details.append(
                {
                    "kind": "admission",
                    "log_kind": kind,
                    "request_id": rid,
                    "domain": adm["domain"],
                    "status": adm["status"],
                    "ok": False,
                    "mismatches": mismatches,
                    "computed": computed,
                }
            )
            mismatch_total += len(mismatches)
            continue
        if len(active) != domains:
            mismatches.append(
                f"active array len log={len(active)} expected={domains}"
            )
        for d in range(len(p_kv)):
            if ws[d] != workspace:
                mismatches.append(f"workspace[{d}] log={ws[d]} expected={workspace}")
            if total[d] != p_kv[d] + d_kv[d]:
                mismatches.append(
                    f"total_kv[{d}] log={total[d]} expected={p_kv[d] + d_kv[d]}"
                )
        if kind == "standalone":
            if len(p_kv) != 1:
                mismatches.append(f"standalone p_kv len={len(p_kv)} expected=1")
            else:
                dom = adm["domain"]
                if dom is None:
                    mismatches.append("standalone admission missing domain")
                elif dom < 0 or dom >= domains:
                    mismatches.append(f"domain {dom} out of range for {domains} domains")
                if p_kv[0] % layer_rate != 0:
                    mismatches.append(
                        f"p_kv[0]={p_kv[0]} not divisible by layers*bptpl={layer_rate}"
                    )
                else:
                    prompt = p_kv[0] // layer_rate
                    computed["prompt_tokens"] = prompt
                    if prompt_list is not None and adm_idx < len(prompt_list):
                        if prompt != prompt_list[adm_idx]:
                            mismatches.append(
                                f"prompt log={prompt} expected={prompt_list[adm_idx]}"
                            )
                if d_kv[0] % layer_rate != 0:
                    mismatches.append(
                        f"d_kv[0]={d_kv[0]} not divisible by layers*bptpl={layer_rate}"
                    )
                else:
                    max_tokens_log = d_kv[0] // layer_rate
                    computed["max_tokens"] = max_tokens_log
                    if max_tokens is not None and max_tokens_log != max_tokens:
                        mismatches.append(
                            f"max_tokens log={max_tokens_log} expected={max_tokens}"
                        )
                if dom is not None and 0 <= dom < domains and len(active) == domains:
                    used = active[dom] + total[0] + workspace
                    computed["required_with_overhead"] = used
                    computed["capacity_bytes"] = capacities[dom]
                    if adm["status"] == "accepted" and used > capacities[dom]:
                        mismatches.append(
                            f"accepted row exceeds capacity: {used} > {capacities[dom]}"
                        )
        else:
            if adm["domain"] is not None:
                mismatches.append(
                    f"service admission unexpectedly has domain={adm['domain']}"
                )
            chunks: List[int] = []
            div_ok = True
            for d, val in enumerate(p_kv):
                if val % layer_rate != 0:
                    mismatches.append(
                        f"p_kv[{d}]={val} not divisible by layers*bptpl={layer_rate}"
                    )
                    div_ok = False
                else:
                    chunks.append(val // layer_rate)
            if div_ok:
                computed["chunks"] = chunks
                prompt_total = sum(chunks)
                computed["prompt_tokens"] = prompt_total
                try:
                    even = plan_chunk_sizes(prompt_total, len(p_kv), capacity_aware=False)
                except ValueError:
                    even = None
                mode = None
                if even == chunks:
                    mode = "even"
                else:
                    try:
                        aware = plan_chunk_sizes(
                            prompt_total,
                            len(p_kv),
                            capacity_aware=True,
                            tickets=sd_tickets,
                        )
                    except ValueError:
                        aware = None
                    if aware == chunks:
                        mode = "capacity_aware"
                computed["chunk_mode"] = mode
                if mode is None:
                    mismatches.append(
                        f"chunks {chunks} match neither even nor capacity_aware plan "
                        f"(prompt={prompt_total})"
                    )
                if prompt_list is not None and adm_idx < len(prompt_list):
                    if prompt_total != prompt_list[adm_idx]:
                        mismatches.append(
                            f"prompt log={prompt_total} expected={prompt_list[adm_idx]}"
                        )
            if max_tokens is None:
                skipped_details.append(
                    f"service request {rid}: d_kv SD check skipped (max_tokens not provided)"
                )
            else:
                try:
                    counts: Optional[List[int]] = frozen_assignee_sequence(
                        sd_tickets, rid, max_tokens * layers
                    )["counts"]
                except ValueError as exc:
                    counts = None
                    mismatches.append(f"SD schedule error: {exc}")
                if counts is not None:
                    computed["decode_counts"] = counts
                    expected_d = [c * bptpl for c in counts]
                    computed["expected_d_kv"] = expected_d
                    if len(counts) == len(d_kv):
                        for d in range(len(d_kv)):
                            if d_kv[d] != expected_d[d]:
                                mismatches.append(
                                    f"d_kv[{d}] log={d_kv[d]} expected={expected_d[d]}"
                                )
                    else:
                        mismatches.append(
                            f"decode counts len={len(counts)} vs d_kv len={len(d_kv)}"
                        )
            if len(active) == domains:
                for d in range(min(len(p_kv), domains)):
                    used = active[d] + total[d] + workspace
                    if adm["status"] == "accepted" and used > capacities[d]:
                        mismatches.append(
                            f"domain {d} accepted row exceeds capacity: "
                            f"{used} > {capacities[d]}"
                        )
        details.append(
            {
                "kind": "admission",
                "log_kind": kind,
                "request_id": rid,
                "domain": adm["domain"],
                "status": adm["status"],
                "ok": not mismatches,
                "mismatches": mismatches,
                "computed": computed,
            }
        )
        mismatch_total += len(mismatches)

    rejected_prompt_list = (
        list(rejected_prompts) if rejected_prompts is not None else None
    )
    for rej_idx, rej in enumerate(parsed["rejections"]):
        checked += 1
        mismatches = []
        computed = {}
        dom = rej["domain"]
        if dom < 0 or dom >= domains:
            mismatches.append(f"rejection domain {dom} out of range for {domains} domains")
        else:
            computed["capacity_bytes"] = capacities[dom]
            if rej["capacity"] != capacities[dom]:
                mismatches.append(
                    f"capacity log={rej['capacity']} expected={capacities[dom]}"
                )
        if rej["workspace"] != workspace:
            mismatches.append(
                f"workspace log={rej['workspace']} expected={workspace}"
            )
        required = rej["required_kv"]
        if required % layer_rate != 0:
            mismatches.append(
                f"required_kv={required} not divisible by layers*bptpl={layer_rate}"
            )
        else:
            computed["required_token_units"] = required // layer_rate
        if rej["active"] + required + rej["workspace"] <= rej["capacity"]:
            mismatches.append(
                "rejection not justified: active + required_kv + workspace <= capacity"
            )
        if rejected_prompt_list is not None and rej_idx < len(rejected_prompt_list):
            prompt = rejected_prompt_list[rej_idx]
            expected_required = layer_rate * prompt + layer_rate * 1
            computed["expected_required_kv"] = expected_required
            if required != expected_required:
                mismatches.append(
                    f"required_kv log={required} expected={expected_required} "
                    f"(prompt={prompt}, +1 token)"
                )
        else:
            skipped_details.append(
                f"rejection request {rej['request_id']}: required_kv not derived "
                "(prompt not provided); checked domain/workspace/capacity/justification"
            )
        details.append(
            {
                "kind": "rejection",
                "request_id": rej["request_id"],
                "domain": dom,
                "ok": not mismatches,
                "mismatches": mismatches,
                "computed": computed,
            }
        )
        mismatch_total += len(mismatches)

    return {
        "checked": checked,
        "mismatches": mismatch_total,
        "skipped": len(skipped_details),
        "details": details,
        "skipped_details": skipped_details,
        "unparsed_admission_lines": parsed["unparsed_admission_lines"],
    }


def _fmt_bytes(value: Optional[int]) -> str:
    if value is None:
        return "n/a"
    return f"{value:,}"


def render_capacity_markdown(report: Dict[str, Any]) -> str:
    """Render an e3-capacity-v0 scan report as Markdown."""
    meta = report.get("meta", {})
    geo = meta.get("geometry", {})
    ceilings = report.get("ceilings", {})
    lines: List[str] = []
    lines.append("# E3 capacity scan (e3-capacity-v0)")
    lines.append("")
    lines.append(f"- source: {meta.get('source')}")
    lines.append(
        "- geometry: layers={layers}, kv_heads={kv_heads}, head_dim={head_dim}, "
        "elem_bytes={elem_bytes}, bytes_per_token_per_layer={bptpl}, "
        "bytes_per_token_all_layers={rate}".format(
            layers=geo.get("layers"),
            kv_heads=geo.get("kv_heads"),
            head_dim=geo.get("head_dim"),
            elem_bytes=geo.get("elem_bytes"),
            bptpl=meta.get("bytes_per_token_per_layer"),
            rate=meta.get("bytes_per_token_all_layers"),
        )
    )
    lines.append(
        f"- raw capacities (MiB): {meta.get('raw_capacities_mib')}; "
        f"reserve (MiB): {meta.get('reserve_mb')}; tickets (MiB): {meta.get('tickets_mib')}"
    )
    lines.append(
        f"- max_tokens: {meta.get('max_tokens')}; request_id: {meta.get('request_id')}; "
        f"context_limit: {meta.get('context_limit')}"
    )
    lines.append(f"- units: {meta.get('units_note')}")
    lines.append("")
    lines.append("## Capacity scan")
    lines.append("")
    lines.append(
        "| context | beyond_ctx | CP=1 domain | CP=1 verdict | CP=1 total_kv bytes | "
        "ring even verdict | ring even chunks | ring aware verdict | ring aware chunks |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in report.get("scan", []):
        cp1 = row["cp1"]
        even = row["ring_even"]
        aware = row["ring_capacity_aware"]
        lines.append(
            "| {ctx} | {beyond} | {dom} | {cp1v} | {cp1b} | {ev} | {ec} | {av} | {ac} |".format(
                ctx=row["context"],
                beyond="yes" if row.get("beyond_model_context") else "no",
                dom=cp1.get("domain"),
                cp1v=cp1.get("verdict"),
                cp1b=_fmt_bytes(cp1.get("total_kv_bytes")),
                ev=even.get("verdict"),
                ec=even.get("chunks"),
                av=aware.get("verdict"),
                ac=aware.get("chunks"),
            )
        )
    lines.append("")
    lines.append("## Ceilings")
    lines.append("")
    lines.append(f"- CP=1 max prompt tokens (best domain): {ceilings.get('cp1_max_prompt_tokens')}")
    for entry in ceilings.get("cp1_by_domain", []):
        lines.append(
            "  - domain {d}: raw={r} MiB, budget={b} bytes, max_prompt={m}".format(
                d=entry.get("domain"),
                r=entry.get("raw_capacity_mib"),
                b=entry.get("budget_bytes"),
                m=entry.get("max_prompt_tokens"),
            )
        )
    lines.append(
        f"- CP=2 ring (even) max prompt tokens: {ceilings.get('ring_even_max_prompt_tokens')}"
    )
    lines.append(
        "- CP=2 ring (capacity-aware) max prompt tokens: "
        f"{ceilings.get('ring_capacity_aware_max_prompt_tokens')}"
    )
    lines.append(
        "- aggregate ratio (ring capacity-aware / CP=1): "
        f"{ceilings.get('aggregate_ratio_ring_capacity_aware_over_cp1')}"
    )
    lines.append(
        "- aggregate ratio (ring even / CP=1): "
        f"{ceilings.get('aggregate_ratio_ring_even_over_cp1')}"
    )
    lines.append(
        "- aggregate budget ratio over CP=1 budget: "
        f"{ceilings.get('aggregate_budget_ratio_over_cp1_budget')}"
    )
    lines.append(f"- decode counts: {ceilings.get('decode_counts')}")
    lines.append("")
    lines.append("## Ledger concurrency")
    lines.append("")
    conc = report.get("ledger_concurrency", {})
    lines.append(f"- note: {conc.get('note')}")
    lines.append("")
    lines.append("| context | mode | per-domain total_kv request bytes | concurrency (budget) | concurrency (raw) |")
    lines.append("|---|---|---|---|---|")
    for row in conc.get("rows", []):
        if row["mode"] == "cp1":
            lines.append(
                "| {ctx} | cp1 | {t} | {c} | {r} |".format(
                    ctx=row["context"],
                    t=_fmt_bytes(row.get("total_kv_request_bytes")),
                    c=row.get("concurrency_with_budget"),
                    r=row.get("concurrency_raw_capacity"),
                )
            )
        else:
            for entry in row.get("per_domain", []):
                lines.append(
                    "| {ctx} | {mode} d{d} | {t} | {c} | {r} |".format(
                        ctx=row["context"],
                        mode=row["mode"],
                        d=entry.get("domain"),
                        t=_fmt_bytes(entry.get("total_kv_request_bytes")),
                        c=entry.get("concurrency_with_budget"),
                        r=entry.get("concurrency_raw_capacity"),
                    )
                )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(f"- {meta.get('model_level_note')}")
    lines.append("")
    return "\n".join(lines)


def write_capacity_report(
    report: Dict[str, Any],
    out_json: Optional[str] = None,
    out_md: Optional[str] = None,
) -> None:
    """Write JSON and/or Markdown capacity scan report files."""
    if out_json:
        parent = os.path.dirname(os.path.abspath(out_json))
        os.makedirs(parent, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
    if out_md:
        parent = os.path.dirname(os.path.abspath(out_md))
        os.makedirs(parent, exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as handle:
            handle.write(render_capacity_markdown(report))
