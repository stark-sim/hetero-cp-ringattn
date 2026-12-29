"""Named acceptance scenarios for 015 (plan.md §3, FR-1505 V1 gate).

``scn-contention-01`` implements the thesis first-round acceptance scenario:
a batch task occupies the *key* device so interactive requests can only meet
their TTFT SLO on a minority of placements; the ``reverse_arrivals`` variant
flips arrival order and ``batch_count`` scales the mix, so policy ranking
must be shown to be load-shape dependent, not asserted.

The pool is a fixture (three synthetic devices with E7-style profiles), not
a mirror of the real fleet -- real-machine counterparts arrive with V3.
Everything is deterministic: no RNG, fixed numbers, sorted iteration.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from sim.joint.resource import DevicePool
from sim.joint.schema import JointSchemaError, make_inference_task

MODEL_KEY = "m"

_BYTES_PER_TOKEN = 1_032_192  # 63/64 MiB, matches the cost-fixture geometry

_SPEED_PROFILES = {
    "f": {"intercept_ms": 100.0, "ms_per_token": 1.0, "decode_ms_per_step": 10.0},
    "m": {"intercept_ms": 150.0, "ms_per_token": 1.5, "decode_ms_per_step": 15.0},
    "z": {"intercept_ms": 800.0, "ms_per_token": 8.0, "decode_ms_per_step": 80.0},
}

_RING = {
    "layers": 24,
    "wire_bytes_per_token_per_layer": 3584,
    "compute_from_shards": True,
}

_DEVS = (
    # name, profile, raw MiB.  Sorted first-fit order is node-a/b/c, so the
    # *medium* device wins first-fit and contention for the fast node-b is
    # what separates the policy families.
    ("node-a", "m", 4096),
    ("node-b", "f", 8192),
    ("node-c", "z", 2048),
)


def _device_profile() -> Dict[str, Any]:
    geom = {
        "bytes_per_token_all_layers": _BYTES_PER_TOKEN,
        "layers": 24,
        "max_position_embeddings": 200000,
        "weights_mib": 800,
    }
    return {
        "schema": "hcp-device-profile-v0",
        "devices": [
            {
                "host": name,
                "backend": "cuda" if name.startswith("gpu") else "mps",
                "raw_capacity_rule": "cuda_free_vram"
                if name.startswith("gpu") else "ram_available",
                "memory_free_mib": raw,
                "measured_raw_mib": {MODEL_KEY: raw},
                "models": {MODEL_KEY: dict(geom)},
            }
            for name, _prof, raw in _DEVS
        ],
    }


def _ledger() -> Dict[str, Any]:
    return {"ledger": [
        {
            "host": name,
            "model_key": MODEL_KEY,
            "raw_capacity_mib": raw,
            "raw_source": "measured:scenario",
            "workspace_mib": 10,
            "kv_budget_mib": raw - 1536,
        }
        for name, _prof, raw in _DEVS
    ]}


def _link_profile() -> Dict[str, Any]:
    names = sorted(d[0] for d in _DEVS)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            rate = 516_096 if (a, b) == ("node-a", "node-b") else 262_144
            pairs.append({
                "a": a,
                "b": b,
                "bandwidth": {
                    "a_to_b": {"kb_per_s": rate, "method": "ssh-pipe", "ok": True},
                    "b_to_a": {"kb_per_s": rate, "method": "ssh-pipe", "ok": True},
                },
                "rtt": {
                    "from": a,
                    "to": b,
                    "method": "ping",
                    "result": {"avg_ms": 2.0, "min_ms": 1.0, "max_ms": 4.0,
                               "loss_pct": 0.0},
                },
            })
    return {"schema": "hcp-link-profile-v0", "pairs": pairs}


def build_pool() -> DevicePool:
    pool = DevicePool.from_profile(
        _device_profile(),
        link_profile=_link_profile(),
        capacity_ledger=_ledger(),
        reserve_mb=1536,
    )
    pool.attach_speed_profiles(
        {name: prof for name, prof, _raw in _DEVS}, {"profiles": _SPEED_PROFILES}
    )
    return pool


def _batch_tasks(batch_count: int, *, arrival_base: int = 0) -> List[Dict[str, Any]]:
    tasks = []
    for i in range(batch_count):
        # 3020 tokens x 63/64 MiB ~ 2973 MiB: only node-b's budget fits it,
        # and the long decode keeps the key device busy through the
        # interactive arrivals -- that is the contention.
        tasks.append(
            make_inference_task(
                "B%d" % (i + 1), arrival_base + 10 * i, MODEL_KEY, 3000, 200,
                load_class="batch",
            )
        )
    return tasks


# (task_id, arrival_ms, prompt, output, slo_ttft_ms)
_INTERACTIVE = (
    ("I1", 100, 900, 20, 2000),
    # I2 arrives while both usable devices are busy -> queue (L1: defer)
    ("I2", 1500, 1000, 5, 2500),
    # I3/I4 arrive one after the other and contend for the single free
    # slot that node-a offers: fcfs/capacity/srtf take I3, edd/slo-aware
    # take I4 (earlier deadline) -- this is the who-decision split.
    ("I3", 3300, 900, 10, 3000),
    ("I4", 3310, 900, 10, 1500),
    ("I5", 5000, 900, 10, 2000),
)


# reverse-arrival timeline: interactive traffic claims the slots first and
# the batch work arrives only once the pool has turned over
_REVERSE_ARRIVALS = {"I1": 0, "I2": 10, "I3": 200, "I4": 210, "I5": 1900}
_REVERSE_BATCH_BASE = 3400


def _interactive_tasks(*, reverse: bool = False) -> List[Dict[str, Any]]:
    tasks = []
    for task_id, arrival, prompt, output, slo in _INTERACTIVE:
        tasks.append(
            make_inference_task(
                task_id,
                _REVERSE_ARRIVALS[task_id] if reverse else arrival,
                MODEL_KEY, prompt, output,
                slo_ttft_ms=slo, load_class="interactive",
            )
        )
    return tasks


def scenario(
    name: str = "scn-contention-01",
    *,
    reverse_arrivals: bool = False,
    batch_count: int = 1,
) -> Dict[str, Any]:
    """Return ``{name, tasks, pool, ring, model_key, device_indices}``."""
    if name not in ("scn-contention-01", "scn-flexible-02"):
        raise JointSchemaError("unknown scenario %r" % name)
    if int(batch_count) < 0:
        raise JointSchemaError("batch_count must be >= 0")
    batch = _batch_tasks(
        int(batch_count),
        arrival_base=_REVERSE_BATCH_BASE if reverse_arrivals else 0,
    )
    interactive = _interactive_tasks(reverse=reverse_arrivals)
    if name == "scn-flexible-02":
        # Batch can move to A or B. Interactives can only meet their SLO on B
        # when running standalone. No scheduler can observe future arrivals.
        batch = [dict(t, prompt_tokens=1200) for t in batch]
        interactive = [dict(t, slo_ttft_ms=1250) for t in interactive]
    tasks = batch + interactive
    devices = sorted(d[0] for d in _DEVS)
    return {
        "name": name,
        "variant": "reverse" if reverse_arrivals else "forward",
        "batch_count": int(batch_count),
        "tasks": tasks,
        "pool": build_pool(),
        "ring": dict(_RING),
        "model_key": MODEL_KEY,
        "device_indices": {d: i for i, d in enumerate(devices)},
    }


def policy_counterexample(kind: str = "competition") -> Dict[str, Any]:
    """Standalone scarcity traces derived from ``scn-flexible-02``.

    A 100-token batch has three legal placements. A 2000-token interactive
    request can also run on A or B, but only B meets its 2200 ms TTFT bound.
    ``future`` delays that interactive request until after the batch decision;
    it is a visibility control, not an online lookahead treatment.
    """
    base = scenario("scn-flexible-02", batch_count=1)
    batch = dict(
        base["tasks"][0], task_id="B-soft", arrival_ms=0,
        prompt_tokens=100, max_output_tokens=1,
    )
    interactive = dict(
        base["tasks"][1], task_id="I-soft", arrival_ms=0,
        prompt_tokens=2000, max_output_tokens=5, slo_ttft_ms=2200,
    )
    if kind == "low-load":
        interactive["arrival_ms"] = 5000
    elif kind == "future":
        interactive["arrival_ms"] = 1
    elif kind == "reverse":
        interactive["arrival_ms"] = 0
        batch["arrival_ms"] = 4000
    elif kind == "burst":
        batches = [
            dict(batch, task_id="B-soft-%d" % i)
            for i in range(4)
        ]
        interactives = [
            dict(interactive, task_id="I-soft-%d" % i)
            for i in range(4)
        ]
        tasks = batches + interactives
    elif kind not in ("competition", "batch-only"):
        raise JointSchemaError("unknown policy counterexample %r" % kind)
    if kind != "burst":
        tasks = [batch] if kind == "batch-only" else [batch, interactive]
    return {
        **base,
        "name": "scn-flexible-02/%s" % kind,
        "variant": kind,
        "tasks": tasks,
        "visibility": "post_decision_arrival" if kind == "future" else "visible_at_arrival",
    }


def sequence_of(run: Dict[str, Any]) -> List[Sequence[Any]]:
    """The decision fingerprint of a run: per decision ``(task, plan-id)``."""
    out = []
    for d in run["decisions"]:
        chosen = d.get("selected_candidate_id")
        task_id = None
        for c in d["candidates"]:
            if c["candidate_id"] == chosen:
                task_id = c["task_id"]
                break
        out.append((task_id or "none", chosen))
    return out


def service_matrix(
    tasks: Sequence[Dict[str, Any]],
    pool: DevicePool,
    model_key: str,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Per-task standalone service time per device (``None`` = cannot fit).

    Uses the E7 cp1 formulas so ``offline.optimum`` bounds the joint runner
    when every plan is standalone and slots are exclusive.
    """
    from sim.model import cp1_decode_step_ms, cp1_prefill_ms, demand_bytes

    matrix: Dict[str, Dict[str, Optional[float]]] = {}
    for task in tasks:
        prompt = int(task["prompt_tokens"])
        max_out = int(task["max_output_tokens"])
        row: Dict[str, Optional[float]] = {}
        for device in sorted(pool.device_ids()):
            if not pool.supports(device, model_key):
                row[device] = None
                continue
            bpt = int(pool.model_info(device, model_key)[
                "bytes_per_token_all_layers"])
            budget = pool.kv_budget_mib(device, model_key)
            if not budget.get("value_mib"):
                row[device] = None
                continue
            need = demand_bytes(prompt + max_out, 0, bpt)
            if need > float(budget["value_mib"]) * 1048576.0:
                row[device] = None
                continue
            prof = pool.speed_profile(device)
            if prof is None:
                row[device] = None
                continue
            row[device] = (
                cp1_prefill_ms(prof, prompt)
                + max(0, max_out - 1) * cp1_decode_step_ms(prof)
            )
        matrix[task["task_id"]] = row
    return matrix
