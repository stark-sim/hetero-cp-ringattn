"""FR-703 E6 three-arm orchestration (A co-located / B decoupled / C hetero).

Arms:
  A  co-located homo   - white GPU single process (rollout+learner serial),
                         rl/colocated_worker.py, staleness identically 0;
                         events replayed from per-step timings via Scheduler.
  B  decoupled homo    - laptop CUDA rollout || white CUDA learner,
                         max_staleness=2; local orchestrator threads drive
                         stateless remote calls (rl/rollout.py, rl/learner.py).
  C  decoupled hetero  - rollout pool = laptop CUDA + local-mac MPS/MLX
                         (rl/rollout_mlx.py via mlx_lm; adapter converted by
                         rl/adapter_convert.py), learner on white; staleness<=2.

Every arm writes raw/rl_<arm>_events.jsonl (rl-event-v0) and
raw/rl_e6_<arm>.json (rl-run-v0).  Local orchestrator is pure stdlib; the
remote scripts run on the GPU hosts over ssh (BatchMode, ConnectTimeout=6).
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rl import (
    DATA_SOURCE,
    EVAL_EVERY,
    EVAL_N,
    GROUP_SIZE,
    LORA_ALPHA,
    LORA_R,
    LORA_TARGETS,
    LR,
    MAX_NEW_TOKENS,
    MAX_STALENESS,
    MODEL,
    PROMPTS_PER_STEP,
    RUN_SCHEMA_VERSION,
    SEED,
    STEPS,
    TEMPERATURE,
    TOP_P,
    TRAIN_N,
)
from rl.events import EVENT_KINDS, validate_stream, write_events
from rl.remote import run_python_stdin
from rl.scheduler import Scheduler
from rl.task import eval_prompts, train_prompts

RESULT_MARKER = "__RL_RESULT__ "
ARM_KEYS = {
    "a": "A_co_located_homo",
    "b": "B_decoupled_homo",
    "c": "C_decoupled_hetero",
}
LEASE_PROMPTS = 4
SAMPLES_PER_STEP = PROMPTS_PER_STEP * GROUP_SIZE
TOTAL_PROMPT_SLOTS = STEPS * PROMPTS_PER_STEP

ARM_TIMEOUT_S = 2400
REMOTE_ROLLOUT_TIMEOUT = 420
REMOTE_LEARNER_TIMEOUT = 600
LOCAL_ROLLOUT_TIMEOUT = 420
LOCAL_CONVERT_TIMEOUT = 180


class E6Error(RuntimeError):
    """Raised when an E6 arm cannot run or a remote worker fails."""


# -- pure helpers -------------------------------------------------------


def extract_result(stdout: str) -> Dict[str, Any]:
    """Parse the last `__RL_RESULT__ <json>` line from worker stdout."""
    text = stdout or ""
    idx = text.rfind(RESULT_MARKER)
    if idx < 0:
        raise E6Error("result marker not found in worker stdout")
    tail = text[idx + len(RESULT_MARKER):].strip()
    line = tail.splitlines()[0] if tail else ""
    try:
        obj = json.loads(line)
    except Exception as exc:
        raise E6Error("bad result json: %s" % (type(exc).__name__,))
    if not isinstance(obj, dict):
        raise E6Error("result json is not an object")
    return obj


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (returns 0 for empty input)."""
    if not values:
        return 0
    ordered = sorted(values)
    idx = int(math.ceil((float(q) / 100.0) * len(ordered))) - 1
    if idx < 0:
        idx = 0
    if idx >= len(ordered):
        idx = len(ordered) - 1
    return ordered[idx]


def _histogram(values: Sequence[int]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for v in sorted(int(x) for x in values):
        key = str(v)
        hist[key] = hist.get(key, 0) + 1
    return hist


def aggregate_from_events(
    events: Sequence[Dict[str, object]],
    meta: Optional[Dict[str, Any]] = None,
    eval_points: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Derive rl-run-v0 metrics from an rl-event-v0 stream (pure function)."""
    evs: List[Dict[str, object]] = list(events or [])
    validate_stream(evs)
    counts: Dict[str, int] = {k: 0 for k in EVENT_KINDS}
    for ev in evs:
        k = str(ev["kind"])
        counts[k] = counts.get(k, 0) + 1
    window_ms = int(int(evs[-1]["ts_ms"]) - int(evs[0]["ts_ms"])) if len(evs) >= 2 else 0

    accepted = counts["rollout_finish"] - counts["sample_discard_stale"]
    samples_per_s = round(accepted / (window_ms / 1000.0), 4) if window_ms > 0 else 0.0

    open_starts: Dict[int, int] = {}
    step_busy: List[int] = []
    curve: List[Dict[str, Any]] = []
    consumed: List[Tuple[str, int]] = []
    policy_version: Dict[str, int] = {}
    disc_lags: List[int] = []
    for ev in evs:
        k = str(ev["kind"])
        if k == "rollout_start":
            policy_version[str(ev["sample_id"])] = int(ev["policy_version"])
        elif k == "sample_discard_stale":
            disc_lags.append(int(ev["lag"]))
        elif k == "learner_step_start":
            step = int(ev["step"])
            open_starts[step] = int(ev["ts_ms"])
            cv = int(ev["consume_version"])
            for sid in ev["sample_ids"]:  # type: ignore[union-attr]
                consumed.append((str(sid), cv))
        elif k == "learner_step_finish":
            step = int(ev["step"])
            st_ts = open_starts.pop(step, None)
            busy = (int(ev["ts_ms"]) - st_ts) if st_ts is not None else int(ev.get("busy_ms", 0))
            step_busy.append(busy)
            curve.append({
                "step": step,
                "train_reward_mean": float(ev["train_reward_mean"]),
                "n_samples": int(ev["n_samples"]),
                "busy_ms": busy,
            })
    busy_ms = sum(step_busy)
    utilization = round(busy_ms / float(window_ms), 4) if window_ms > 0 else 0.0

    lags: List[int] = []
    for sid, cv in consumed:
        if sid in policy_version:
            lags.append(cv - policy_version[sid])
    lags_sorted = sorted(lags)
    staleness = {
        "n_consumed": len(lags),
        "max": max(lags) if lags else 0,
        "mean": round(sum(lags) / float(len(lags)), 4) if lags else 0.0,
        "p50": percentile(lags_sorted, 50),
        "p90": percentile(lags_sorted, 90),
        "histogram": _histogram(lags),
        "discarded_count": len(disc_lags),
        "discarded_lags": disc_lags,
        "discarded_histogram": _histogram(disc_lags),
    }

    eval_list: List[Dict[str, Any]] = []
    eval_by_step: Dict[int, Dict[str, Any]] = {}
    for ep in (eval_points or []):
        entry = {"step": int(ep["step"]), "eval_reward": ep.get("eval_reward")}
        for key in ("eval_ms", "eval_passed", "eval_n"):
            if key in ep and ep[key] is not None:
                entry[key] = ep[key]
        eval_list.append(entry)
        eval_by_step[entry["step"]] = entry
    for row in curve:
        if row["step"] in eval_by_step:
            row["eval_reward"] = eval_by_step[row["step"]]["eval_reward"]

    doc: Dict[str, Any] = {
        "schema": RUN_SCHEMA_VERSION,
        "data_source": DATA_SOURCE,
        "arm": str((meta or {}).get("arm", "")),
        "window_ms": window_ms,
        "counts": counts,
        "samples": {
            "finished": counts["rollout_finish"],
            "accepted": accepted,
            "discarded_stale": counts["sample_discard_stale"],
            "samples_per_s": samples_per_s,
        },
        "learner": {
            "steps_completed": len(step_busy),
            "busy_ms": busy_ms,
            "utilization": utilization,
            "step_busy_ms": step_busy,
        },
        "staleness": staleness,
        "reward": {"curve": curve, "eval": eval_list},
        "meta": dict(meta or {}),
    }
    return doc


def replay_colocated_steps(steps_detail: Sequence[Dict[str, Any]], arm: str = "a") -> List[Dict[str, object]]:
    """Replay Arm A per-step detail through Scheduler -> staleness-0 events."""
    sched = Scheduler(max_staleness=0)
    ts = 0
    for st in steps_detail:
        step = int(st["step"])
        samples = list(st.get("samples") or [])
        prompt_ids: List[str] = []
        for s in samples:
            pid = str(s["prompt_id"])
            if pid not in prompt_ids:
                prompt_ids.append(pid)
        lease = sched.grant_lease("white-a", prompt_ids, 600000, ts)
        lid = str(lease["lease_id"])
        n = max(1, len(samples))
        rm = int(st.get("rollout_ms", 0))
        for k, s in enumerate(samples):
            sid = "%s-s%02d-%03d" % (arm, step, k)
            s_ts = ts + (rm * k) // n
            f_ts = ts + (rm * (k + 1)) // n
            sched.rollout_start(sid, lid, str(s["prompt_id"]), s_ts)
            sched.rollout_finish(
                sid,
                str(s.get("completion", "")),
                float(s.get("reward", 0.0)),
                bool(s.get("parse_ok", False)),
                f_ts,
            )
            sched.ingest(sid, f_ts)
        begin_ts = ts + rm
        sched.begin_learner_step(step, begin_ts)
        um = int(st.get("update_ms", 0))
        fin_ts = begin_ts + um
        sched.finish_learner_step(step, float(st.get("train_reward_mean", 0.0)), fin_ts)
        sched.publish_version(str(st.get("adapter_sha256", "sha-step-%d" % step)), step, fin_ts)
        sched.release_lease(lid, fin_ts)
        ts = fin_ts + int(st.get("eval_ms", 0))
    sched.validate()
    return sched.events


# -- audit -> arm plan --------------------------------------------------


def arm_plan_from_audit(audit: Dict[str, Any]) -> Dict[str, Any]:
    """Build A/B/C arm configs (ssh/python/model paths) from the audit doc."""
    if not isinstance(audit, dict):
        raise E6Error("audit doc must be a dict")
    hosts: Dict[str, Dict[str, Any]] = {}
    for h in (audit.get("hosts") or []):
        if isinstance(h, dict) and h.get("name"):
            hosts[str(h["name"])] = h
    for req in ("white", "laptop"):
        if req not in hosts:
            raise E6Error("audit missing host %r" % (req,))
    white, laptop = hosts["white"], hosts["laptop"]
    local = hosts.get("local-mac") or {}
    variant = str((audit.get("learnability") or {}).get("chosen_variant") or "")
    if not variant:
        raise E6Error("audit learnability has no chosen_variant")
    arms_cfg = ((audit.get("decisions") or {}).get("arms") or {})

    def _arm_notes(arm: str) -> List[str]:
        key = ARM_KEYS[arm]
        entry = arms_cfg.get(key) or {}
        status = entry.get("status") or "unknown"
        if status != "restored":
            raise E6Error("arm %s blocked in audit: %s" % (arm, status))
        return [str(x) for x in (entry.get("degrade_notes") or [])]

    def _model_path(host: Dict[str, Any]) -> str:
        mp = host.get("model_paths") or {}
        md = mp.get(MODEL) or host.get("model_dir")
        if not md:
            raise E6Error("host %r has no model path for %s" % (host.get("name"), MODEL))
        return str(md)

    white_learner = {
        "host": "white",
        "ssh": str(white.get("host") or ""),
        "py": str(white.get("learner_env") or ""),
        "model_dir": _model_path(white),
        "backend": str(white.get("backend") or "cuda"),
        "gpu": str(white.get("gpu") or ""),
    }
    if not white_learner["ssh"] or not white_learner["py"]:
        raise E6Error("white learner ssh/python missing in audit")
    laptop_rollout = {
        "host": "laptop",
        "ssh": str(laptop.get("host") or ""),
        "py": str(laptop.get("rollout_env") or ""),
        "model_dir": _model_path(laptop),
        "backend": str(laptop.get("backend") or "cuda"),
        "gpu": str(laptop.get("gpu") or ""),
        "runtime": "transformers",
    }
    if not laptop_rollout["ssh"] or not laptop_rollout["py"]:
        raise E6Error("laptop rollout ssh/python missing in audit")
    plan: Dict[str, Any] = {
        "variant": variant,
        "a": {
            "status": "restored",
            "learner": dict(white_learner),
            "rollout": dict(white_learner, mode="co_located_serial", shares_gpu_with_learner=True),
            "max_staleness": 0,
            "degrade_notes": _arm_notes("a"),
        },
        "b": {
            "status": "restored",
            "learner": dict(white_learner),
            "rollout": dict(laptop_rollout),
            "max_staleness": MAX_STALENESS,
            "degrade_notes": _arm_notes("b"),
        },
        "c": {
            "status": "restored",
            "learner": dict(white_learner),
            "rollout_pool": [dict(laptop_rollout)],
            "max_staleness": MAX_STALENESS,
            "degrade_notes": _arm_notes("c"),
        },
    }
    local_ready = bool(local.get("mlx_rollout_ready")) and bool(local.get("rollout_env"))
    if local_ready:
        plan["c"]["rollout_pool"].append({
            "host": "local-mac",
            "ssh": "",
            "py": str(local.get("rollout_env") or ""),
            "model_dir": str(local.get("model_dir") or ""),
            "backend": "mps",
            "gpu": str(local.get("gpu") or "Apple Silicon (MLX)"),
            "runtime": "mlx_lm",
        })
    else:
        pearl = hosts.get("pearl") or {}
        if pearl.get("rollout_ready") and (pearl.get("model_paths") or {}).get(MODEL):
            plan["c"]["rollout_pool"].append({
                "host": "pearl",
                "ssh": str(pearl.get("host") or ""),
                "py": str(pearl.get("rollout_env") or ""),
                "model_dir": _model_path(pearl),
                "backend": "hip",
                "gpu": str(pearl.get("gpu") or ""),
                "runtime": "transformers",
            })
            plan["c"]["degrade_notes"] = list(plan["c"]["degrade_notes"]) + [
                "local-mac MPS blocked: C rollout pool uses pearl HIP instead"
            ]
        else:
            raise E6Error("arm c: neither local-mac MPS nor pearl HIP rollout is restored in audit")
    return plan


# -- local helpers ------------------------------------------------------


def _read_text(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


def _git_head(repo_root: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", "replace").strip()
    except Exception:
        pass
    return "unknown"


def _model_num_layers(repo_root: str) -> int:
    path = os.path.join(repo_root, "models", MODEL, "config.json")
    try:
        with open(path, "r") as f:
            cfg = json.load(f)
        n = int(cfg.get("num_hidden_layers", 0))
        if n > 0:
            return n
    except Exception:
        pass
    return 24


def _call_remote_json(
    host: str,
    py_exe: str,
    script_text: str,
    spec: Dict[str, Any],
    extra_files: Optional[Dict[str, str]],
    timeout: int,
    label: str,
) -> Dict[str, Any]:
    res = run_python_stdin(
        host,
        py_exe,
        script_text,
        json.dumps(spec),
        extra_files=extra_files,
        timeout=timeout,
    )
    if not res.get("ok"):
        raise E6Error(
            "%s remote failed: %s stderr_tail=%s"
            % (label, res.get("error"), str(res.get("stderr") or "")[-600:])
        )
    try:
        return extract_result(str(res.get("stdout") or ""))
    except E6Error as exc:
        raise E6Error("%s: %s stdout_tail=%s" % (label, exc, str(res.get("stdout") or "")[-400:]))


def _run_local_script(py_exe: str, script_path: str, input_path: str, timeout: int, label: str) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            [py_exe, script_path, "--input", input_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise E6Error("%s timeout after %ds" % (label, timeout))
    except Exception as exc:
        raise E6Error("%s spawn failed: %s" % (label, type(exc).__name__))
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise E6Error("%s rc=%d stderr_tail=%s" % (label, proc.returncode, err[-600:]))
    try:
        return extract_result(out)
    except E6Error as exc:
        raise E6Error("%s: %s stdout_tail=%s" % (label, exc, out[-400:]))


def _prompt_payload(prompts: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    return [
        {"prompt_id": p["prompt_id"], "prompt": p["prompt"], "answer": p["answer"]}
        for p in prompts
    ]


def _meta_base(arm: str, repo_root: str, variant: str, max_staleness: int, extra_hparams: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    hparams: Dict[str, Any] = {
        "steps": STEPS,
        "prompts_per_step": PROMPTS_PER_STEP,
        "group_size": GROUP_SIZE,
        "samples_per_step": SAMPLES_PER_STEP,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "eval_every": EVAL_EVERY,
        "max_staleness": max_staleness,
    }
    if extra_hparams:
        hparams.update(extra_hparams)
    return {
        "arm": arm,
        "arm_name": ARM_KEYS.get(arm, arm),
        "commit": _git_head(repo_root),
        "model": MODEL,
        "task_variant": variant,
        "lora": {"format": "rl-lora-v0", "r": LORA_R, "alpha": LORA_ALPHA, "targets": list(LORA_TARGETS)},
        "lr": LR,
        "seed": SEED,
        "hparams": hparams,
    }


# -- Arm A (co-located, white single process) ---------------------------


def run_arm_a(
    repo_root: str,
    plan: Dict[str, Any],
    train: Sequence[Dict[str, object]],
    evals: Sequence[Dict[str, object]],
    timeout: int = ARM_TIMEOUT_S,
) -> Tuple[Dict[str, Any], List[Dict[str, object]]]:
    rl_dir = os.path.dirname(os.path.abspath(__file__))
    cfg = plan["a"]
    learner = cfg["learner"]
    spec = {
        "model_dir": learner["model_dir"],
        "train_prompts": _prompt_payload(train),
        "eval_prompts": _prompt_payload(evals),
        "steps": STEPS,
        "prompts_per_step": PROMPTS_PER_STEP,
        "group_size": GROUP_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "eval_every": EVAL_EVERY,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_targets": list(LORA_TARGETS),
        "lr": LR,
        "seed": SEED,
        "max_len": 128,
    }
    res = _call_remote_json(
        learner["ssh"],
        learner["py"],
        _read_text(os.path.join(rl_dir, "colocated_worker.py")),
        spec,
        extra_files={"lora_torch.py": _read_text(os.path.join(rl_dir, "lora_torch.py"))},
        timeout=timeout,
        label="colocated:white",
    )
    steps_detail = res.get("steps") or []
    if not steps_detail:
        raise E6Error("colocated:white returned no steps")
    events = replay_colocated_steps(steps_detail, arm="a")
    eval_points = [
        {
            "step": int(s["step"]),
            "eval_reward": s.get("eval_reward"),
            "eval_ms": int(s.get("eval_ms", 0)),
        }
        for s in steps_detail
        if s.get("eval_reward") is not None
    ]
    meta = _meta_base("a", repo_root, plan["variant"], 0, {"mode": "co_located_serial", "prompts_per_lease": PROMPTS_PER_STEP})
    meta.update({
        "learner": {
            "host": "white",
            "backend": "cuda",
            "gpu": learner.get("gpu", ""),
            "impl": "single-process serial rollout+update (same GPU/pytorch model)",
        },
        "rollout_workers": [{
            "worker_id": "colocated-white",
            "host": "white",
            "backend": "cuda",
            "runtime": "transformers",
            "gpu": learner.get("gpu", ""),
            "model_dir": learner["model_dir"],
        }],
        "degrade_notes": list(cfg.get("degrade_notes") or []),
        "honesty_notes": [
            "staleness identically 0 (serial loop); events replayed from per-step timings through the S7-2 Scheduler",
            "eval (32 greedy prompts) runs after the update on eval steps and adds to the next step wall gap",
        ],
        "colocated": {
            "wall_ms": res.get("wall_ms"),
            "device_name": res.get("device_name"),
            "torch": res.get("torch"),
        },
    })
    doc = aggregate_from_events(events, meta, eval_points)
    return doc, events


# -- Arms B/C (decoupled, threaded orchestrator) ------------------------


class DecoupledArmRunner:
    """Drives rollout lanes + learner loop for one decoupled arm (B or C)."""

    def __init__(
        self,
        arm: str,
        plan: Dict[str, Any],
        train: Sequence[Dict[str, object]],
        evals: Sequence[Dict[str, object]],
        repo_root: str,
        work_dir: str,
    ) -> None:
        if arm not in ("b", "c"):
            raise E6Error("DecoupledArmRunner supports arm b/c, got %r" % (arm,))
        self.arm = arm
        self.plan = plan
        self.arm_cfg = plan[arm]
        self.variant = str(plan["variant"])
        self.train = list(train)
        self.evals = list(evals)
        self.repo_root = repo_root
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.learner = dict(self.arm_cfg["learner"])
        if arm == "b":
            pool_cfg = [dict(self.arm_cfg["rollout"])]
        else:
            pool_cfg = [dict(w) for w in self.arm_cfg["rollout_pool"]]
        self.lanes: List[Dict[str, Any]] = []
        for w in pool_cfg:
            lane = dict(w)
            host = str(lane.get("host") or "")
            if host == "laptop":
                lane["worker_id"] = "rollout-laptop"
            elif host == "local-mac":
                lane["worker_id"] = "rollout-mac-mlx"
            else:
                lane["worker_id"] = "rollout-" + host
            self.lanes.append(lane)
        self.max_staleness = int(self.arm_cfg.get("max_staleness", MAX_STALENESS))
        self.steps = STEPS
        self.samples_per_step = SAMPLES_PER_STEP
        self.total_slots = TOTAL_PROMPT_SLOTS
        self.sched = Scheduler(
            max_staleness=self.max_staleness,
            quota={"rollout": max(2, len(self.lanes) + 2), "learner": 1},
        )
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.t0 = time.monotonic()
        self._last_ts = 0
        self.cursor = 0
        self.sample_seq = 0
        self.pool: List[Dict[str, Any]] = []
        self.backlog_limit = 2 * SAMPLES_PER_STEP
        self.inflight = 0
        self.version_adapters: Dict[int, str] = {}
        self.eval_points: List[Dict[str, Any]] = []
        self.remote_calls: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.short_steps: List[Dict[str, Any]] = []
        self.lanes_done = 0
        self.stop = threading.Event()
        self._input_seq = 0
        self._mlx_adapter_dirs: Dict[int, str] = {}
        self.num_layers = _model_num_layers(repo_root)
        self._prompt_by_id = {str(p["prompt_id"]): p for p in self.train}
        rl_dir = os.path.dirname(os.path.abspath(__file__))
        self._script_rollout = _read_text(os.path.join(rl_dir, "rollout.py"))
        self._script_learner = _read_text(os.path.join(rl_dir, "learner.py"))
        self._script_lora = _read_text(os.path.join(rl_dir, "lora_torch.py"))
        self._path_mlx_rollout = os.path.join(rl_dir, "rollout_mlx.py")
        self._path_mlx_convert = os.path.join(rl_dir, "adapter_convert.py")

    # -- clock / io helpers (call with lock held unless noted) -----------

    def _now(self) -> int:
        return int((time.monotonic() - self.t0) * 1000)

    def _tick(self) -> int:
        t = self._now()
        if t < self._last_ts:
            t = self._last_ts
        self._last_ts = t
        return t

    def _write_input(self, spec: Dict[str, Any], prefix: str) -> str:
        with self.lock:
            self._input_seq += 1
            seq = self._input_seq
        idir = os.path.join(self.work_dir, "inputs")
        os.makedirs(idir, exist_ok=True)
        path = os.path.join(idir, "%s_%04d.json" % (prefix, seq))
        with open(path, "w") as f:
            json.dump(spec, f, ensure_ascii=False)
        return path

    def _persist_version(self, version: int, adapter_b64: str) -> None:
        vdir = os.path.join(self.work_dir, "versions", "v%d" % int(version))
        os.makedirs(vdir, exist_ok=True)
        with open(os.path.join(vdir, "adapter.safetensors"), "wb") as f:
            f.write(base64.b64decode(adapter_b64))
        cfg = {
            "format": "rl-lora-v0",
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "targets": list(LORA_TARGETS),
            "num_layers": self.num_layers,
        }
        with open(os.path.join(vdir, "adapter_config.json"), "w") as f:
            json.dump(cfg, f, indent=1)

    # -- rollout lanes ----------------------------------------------------

    def _convert_mlx_adapter(self, lane: Dict[str, Any], version: int) -> str:
        src = os.path.join(self.work_dir, "versions", "v%d" % version, "adapter.safetensors")
        dst = os.path.join(self.work_dir, "mlx_adapters", "v%d" % version)
        spec = {
            "src_safetensors": src,
            "dst_dir": dst,
            "num_layers": self.num_layers,
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "targets": list(LORA_TARGETS),
        }
        inp = self._write_input(spec, "mlx_convert")
        _run_local_script(
            os.path.expanduser(str(lane["py"])),
            self._path_mlx_convert,
            inp,
            timeout=LOCAL_CONVERT_TIMEOUT,
            label="adapter_convert:v%d" % version,
        )
        return dst

    def _rollout_once(
        self,
        lane: Dict[str, Any],
        batch: List[Dict[str, Any]],
        adapter_b64: Optional[str],
        version: int,
    ) -> List[Dict[str, Any]]:
        if lane.get("backend") == "mps":
            adapter_dir = ""
            if adapter_b64:
                with self.lock:
                    cached = self._mlx_adapter_dirs.get(version)
                if cached:
                    adapter_dir = cached
                else:
                    adapter_dir = self._convert_mlx_adapter(lane, version)
                    with self.lock:
                        self._mlx_adapter_dirs[version] = adapter_dir
            spec = {
                "model_dir": lane["model_dir"],
                "adapter_dir": adapter_dir or None,
                "prompts": batch,
                "group_size": GROUP_SIZE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": SEED,
            }
            inp = self._write_input(spec, "mlx_rollout")
            res = _run_local_script(
                os.path.expanduser(str(lane["py"])),
                self._path_mlx_rollout,
                inp,
                timeout=LOCAL_ROLLOUT_TIMEOUT,
                label="rollout:mlx v%d" % version,
            )
        else:
            spec = {
                "model_dir": lane["model_dir"],
                "adapter_b64": adapter_b64 or None,
                "lora_r": LORA_R,
                "lora_alpha": LORA_ALPHA,
                "lora_targets": list(LORA_TARGETS),
                "prompts": batch,
                "group_size": GROUP_SIZE,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": SEED,
            }
            res = _call_remote_json(
                str(lane.get("ssh") or ""),
                str(lane["py"]),
                self._script_rollout,
                spec,
                extra_files={"lora_torch.py": self._script_lora},
                timeout=REMOTE_ROLLOUT_TIMEOUT,
                label="rollout:%s v%d" % (lane.get("host"), version),
            )
        samples = res.get("samples") or []
        if len(samples) != len(batch) * GROUP_SIZE:
            raise E6Error(
                "rollout %s returned %d samples, expected %d"
                % (lane["worker_id"], len(samples), len(batch) * GROUP_SIZE)
            )
        with self.lock:
            self.remote_calls.append({
                "role": "rollout",
                "worker_id": lane["worker_id"],
                "version": version,
                "device": res.get("device_name") or res.get("device") or "",
                "backend": res.get("backend", ""),
                "runtime": res.get("runtime", "transformers"),
                "n_samples": len(samples),
                "elapsed_ms": res.get("elapsed_ms"),
                "load_ms": res.get("load_ms"),
                "gen_ms": res.get("gen_ms"),
            })
        return samples

    def _rollout_lane(self, lane: Dict[str, Any]) -> None:
        try:
            while True:
                with self.lock:
                    while (
                        not self.stop.is_set()
                        and self.cursor < self.total_slots
                        and (len(self.pool) + self.inflight) >= self.backlog_limit
                    ):
                        self.cond.wait(0.2)
                    if self.stop.is_set() or self.cursor >= self.total_slots:
                        break
                    start = self.cursor
                    self.cursor += LEASE_PROMPTS
                    self.inflight += LEASE_PROMPTS * GROUP_SIZE
                    batch = []
                    for j in range(LEASE_PROMPTS):
                        tp = self.train[(start + j) % len(self.train)]
                        batch.append({
                            "prompt_id": tp["prompt_id"],
                            "prompt": tp["prompt"],
                            "answer": tp["answer"],
                        })
                    lease = self.sched.grant_lease(
                        lane["worker_id"],
                        [str(p["prompt_id"]) for p in batch],
                        600000,
                        self._tick(),
                    )
                    lid = str(lease["lease_id"])
                    version = int(lease["version"])
                    adapter_b64 = self.version_adapters.get(version)
                samples = self._rollout_once(lane, batch, adapter_b64, version)
                with self.lock:
                    for s in samples:
                        sid = "%s-s%04d" % (self.arm, self.sample_seq)
                        self.sample_seq += 1
                        self.sched.rollout_start(sid, lid, str(s["prompt_id"]), self._tick())
                        self.sched.rollout_finish(
                            sid,
                            str(s.get("completion", "")),
                            float(s.get("reward", 0.0)),
                            bool(s.get("parse_ok", False)),
                            self._tick(),
                        )
                        self.pool.append({
                            "sample_id": sid,
                            "prompt_id": str(s["prompt_id"]),
                            "completion": str(s.get("completion", "")),
                            "reward": float(s.get("reward", 0.0)),
                            "parse_ok": bool(s.get("parse_ok", False)),
                            "policy_version": version,
                        })
                    self.sched.release_lease(lid, self._tick())
                    self.inflight -= LEASE_PROMPTS * GROUP_SIZE
                    self.cond.notify_all()
        except Exception as exc:
            with self.lock:
                self.inflight = 0
                self.errors.append("rollout lane %s: %s" % (lane["worker_id"], exc))
                self.stop.set()
                self.cond.notify_all()
        finally:
            with self.lock:
                self.lanes_done += 1
                self.cond.notify_all()

    # -- learner loop -----------------------------------------------------

    def _learner_loop(self) -> None:
        try:
            for step in range(1, self.steps + 1):
                accepted: List[Dict[str, Any]] = []
                need = self.samples_per_step
                with self.lock:
                    while len(accepted) < need:
                        if self.pool:
                            sample = self.pool.pop(0)
                            if self.sched.ingest(sample["sample_id"], self._tick()):
                                accepted.append(sample)
                            self.cond.notify_all()
                            continue
                        if self.stop.is_set() or self.lanes_done >= len(self.lanes):
                            break
                        self.cond.wait(0.2)
                    if not accepted:
                        break
                    if len(accepted) < need:
                        self.short_steps.append({"step": step, "n_samples": len(accepted)})
                    started = self.sched.begin_learner_step(step, self._tick())
                    adapter_b64 = self.version_adapters.get(int(started["consume_version"]))
                payload = [
                    {
                        "prompt_id": s["prompt_id"],
                        "prompt": self._prompt_by_id[s["prompt_id"]]["prompt"],
                        "completion": s["completion"],
                        "reward": s["reward"],
                    }
                    for s in accepted
                ]
                do_eval = (step % EVAL_EVERY == 0) or (step == self.steps)
                eval_payload = _prompt_payload(self.evals) if do_eval else None
                lspec = {
                    "model_dir": self.learner["model_dir"],
                    "adapter_b64": adapter_b64,
                    "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA,
                    "lora_targets": list(LORA_TARGETS),
                    "lr": LR,
                    "seed": SEED,
                    "samples": payload,
                    "eval_prompts": eval_payload,
                    "eval_max_new_tokens": MAX_NEW_TOKENS,
                    "max_len": 128,
                }
                try:
                    res = _call_remote_json(
                        str(self.learner["ssh"]),
                        str(self.learner["py"]),
                        self._script_learner,
                        lspec,
                        extra_files={"lora_torch.py": self._script_lora},
                        timeout=REMOTE_LEARNER_TIMEOUT,
                        label="learner:white step %d" % step,
                    )
                except Exception as exc:
                    with self.lock:
                        self.errors.append(str(exc))
                        self.stop.set()
                        self.cond.notify_all()
                    return
                with self.lock:
                    self.sched.finish_learner_step(step, float(res["train_reward_mean"]), self._tick())
                    new_version = self.sched.current_version + 1
                    self.version_adapters[new_version] = str(res["adapter_b64"])
                    self.sched.publish_version(str(res["adapter_sha256"]), step, self._tick())
                    self.remote_calls.append({
                        "role": "learner",
                        "step": step,
                        "device": res.get("device_name") or res.get("device") or "",
                        "backend": res.get("backend", ""),
                        "n_samples": res.get("n_samples"),
                        "nonzero_adv": res.get("nonzero_adv"),
                        "train_loss": res.get("train_loss"),
                        "train_ms": res.get("train_ms"),
                        "eval_ms": res.get("eval_ms", 0),
                        "elapsed_ms": res.get("elapsed_ms"),
                        "adapter_sha256": res.get("adapter_sha256"),
                    })
                    if res.get("eval_reward") is not None:
                        self.eval_points.append({
                            "step": step,
                            "eval_reward": float(res["eval_reward"]),
                            "eval_passed": res.get("eval_passed"),
                            "eval_n": res.get("eval_n"),
                            "eval_ms": int(res.get("eval_ms", 0)),
                        })
                try:
                    self._persist_version(new_version, str(res["adapter_b64"]))
                except Exception as exc:
                    with self.lock:
                        self.errors.append("persist v%d: %s" % (new_version, exc))
        except Exception as exc:
            with self.lock:
                self.errors.append("learner loop: %s" % (exc,))
        finally:
            self.stop.set()
            with self.lock:
                self.cond.notify_all()

    # -- meta / run -------------------------------------------------------

    def _calls_summary(self) -> Dict[str, Any]:
        rollouts = [c for c in self.remote_calls if c.get("role") == "rollout"]
        learners = [c for c in self.remote_calls if c.get("role") == "learner"]

        def _mean(vals: Sequence[Optional[float]]) -> float:
            xs = [float(v) for v in vals if v is not None]
            return round(sum(xs) / len(xs), 2) if xs else 0.0

        per_worker: Dict[str, Dict[str, Any]] = {}
        for c in rollouts:
            wid = str(c.get("worker_id"))
            slot = per_worker.setdefault(wid, {"calls": 0, "samples": 0, "elapsed_ms": [], "backend": c.get("backend", ""), "runtime": c.get("runtime", "")})
            slot["calls"] += 1
            slot["samples"] += int(c.get("n_samples") or 0)
            slot["elapsed_ms"].append(c.get("elapsed_ms"))
        for wid, slot in per_worker.items():
            slot["elapsed_ms_mean"] = _mean(slot.pop("elapsed_ms"))
        return {
            "n_rollout_calls": len(rollouts),
            "n_learner_calls": len(learners),
            "rollout_by_worker": per_worker,
            "learner_train_ms_mean": _mean([c.get("train_ms") for c in learners]),
            "learner_elapsed_ms_mean": _mean([c.get("elapsed_ms") for c in learners]),
        }

    def _build_meta(self) -> Dict[str, Any]:
        workers = []
        for lane in self.lanes:
            workers.append({
                "worker_id": lane["worker_id"],
                "host": lane.get("host"),
                "backend": lane.get("backend"),
                "runtime": lane.get("runtime", "transformers"),
                "gpu": lane.get("gpu", ""),
                "model_dir": lane.get("model_dir"),
            })
        meta = _meta_base(
            self.arm,
            self.repo_root,
            self.variant,
            self.max_staleness,
            {"prompts_per_lease": LEASE_PROMPTS, "rollout_lanes": len(self.lanes), "backlog_limit_samples": self.backlog_limit},
        )
        meta.update({
            "learner": {
                "host": self.learner.get("host"),
                "backend": self.learner.get("backend", "cuda"),
                "gpu": self.learner.get("gpu", ""),
                "impl": "stateless per-step remote learner: manual torch LoRA (rl-lora-v0) + GRPO-lite advantage",
            },
            "rollout_workers": workers,
            "degrade_notes": list(self.arm_cfg.get("degrade_notes") or []),
            "honesty_notes": [
                "single seed, 0.5B model, 16 steps, one learner GPU",
                "adapter transfer and ssh round-trips are included in learner step busy_ms (scheduler event timestamps)",
                "staleness measured by Scheduler ingest (lag = consume_version - policy_version, discard if lag > max_staleness)",
                "backpressure caps pending samples (pool + in-flight leases) at 2 * samples_per_step to keep the queue bounded",
                "rollout lanes pull leases dynamically: the faster worker takes more batches (heterogeneous load sharing)",
            ],
            "remote_calls": self._calls_summary(),
            "short_steps": list(self.short_steps),
        })
        return meta

    def run(self) -> Tuple[Dict[str, Any], List[Dict[str, object]]]:
        self.t0 = time.monotonic()
        self._last_ts = 0
        threads = []
        for lane in self.lanes:
            t = threading.Thread(target=self._rollout_lane, args=(lane,), name=lane["worker_id"], daemon=True)
            threads.append(t)
        lt = threading.Thread(target=self._learner_loop, name="learner", daemon=True)
        for t in threads:
            t.start()
        lt.start()
        lt.join(timeout=ARM_TIMEOUT_S)
        if lt.is_alive():
            with self.lock:
                self.errors.append("learner thread timeout after %ds" % ARM_TIMEOUT_S)
                self.stop.set()
                self.cond.notify_all()
        for t in threads:
            t.join(timeout=120)
        if self.errors:
            raise E6Error("arm %s failed: %s" % (self.arm, "; ".join(str(e) for e in self.errors[:4])))
        self.sched.validate()
        events = list(self.sched.events)
        meta = self._build_meta()
        doc = aggregate_from_events(events, meta, self.eval_points)
        return doc, events


# -- top-level runner ---------------------------------------------------


def _summary_from_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    curves = ((doc.get("reward") or {}).get("curve") or [])
    eval_vals = [e.get("eval_reward") for e in ((doc.get("reward") or {}).get("eval") or []) if e.get("eval_reward") is not None]
    st = doc.get("staleness") or {}
    return {
        "status": "ok",
        "steps": int((doc.get("learner") or {}).get("steps_completed", 0)),
        "accepted": int((doc.get("samples") or {}).get("accepted", 0)),
        "discarded": int((doc.get("samples") or {}).get("discarded_stale", 0)),
        "staleness_max": st.get("max", 0),
        "staleness_mean": st.get("mean", 0.0),
        "samples_per_s": (doc.get("samples") or {}).get("samples_per_s", 0.0),
        "learner_util": (doc.get("learner") or {}).get("utilization", 0.0),
        "eval_first": eval_vals[0] if eval_vals else None,
        "eval_last": eval_vals[-1] if eval_vals else None,
        "window_ms": int(doc.get("window_ms", 0)),
        "train_reward_last": curves[-1]["train_reward_mean"] if curves else None,
    }


def run_e6(
    repo_root: str,
    raw_dir: str,
    arms: Sequence[str] = ("a", "b", "c"),
    skip_existing: bool = False,
    audit_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    repo_root = os.path.abspath(repo_root)
    raw_dir = os.path.abspath(raw_dir)
    os.makedirs(raw_dir, exist_ok=True)
    a_path = audit_path or os.path.join(raw_dir, "rl_backend_audit.json")
    if not os.path.isfile(a_path):
        raise E6Error("audit not found: %s (run PHASE=audit first)" % (a_path,))
    try:
        with open(a_path, "r") as f:
            audit = json.load(f)
    except Exception as exc:
        raise E6Error("bad audit json: %s" % (type(exc).__name__,))
    plan = arm_plan_from_audit(audit)
    train = train_prompts(plan["variant"], TRAIN_N, SEED)
    evals = eval_prompts(plan["variant"], EVAL_N, SEED, train=train)
    results: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        arm = str(arm).strip().lower()
        if arm not in ("a", "b", "c"):
            raise E6Error("unknown arm: %r" % (arm,))
        out_json = os.path.join(raw_dir, "rl_e6_%s.json" % arm)
        out_events = os.path.join(raw_dir, "rl_%s_events.jsonl" % arm)
        if skip_existing and os.path.isfile(out_json) and os.path.isfile(out_events):
            with open(out_json, "r") as f:
                doc = json.load(f)
            results[arm] = _summary_from_doc(doc)
            continue
        if arm == "a":
            doc, events = run_arm_a(repo_root, plan, train, evals)
        else:
            work_dir = os.path.join(raw_dir, "e6_work", arm)
            runner = DecoupledArmRunner(arm, plan, train, evals, repo_root, work_dir)
            doc, events = runner.run()
        write_events(out_events, events)
        with open(out_json, "w") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
            f.write("\n")
        results[arm] = _summary_from_doc(doc)
    return results
