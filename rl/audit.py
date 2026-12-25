"""FR-701 environment & backend reachability audit (schema rl-audit-v0).

Probes the learner / rollout candidates:
  white   CUDA (RTX 4090)  - learner + rollout (learner requires torch+transformers+peft+cuda)
  laptop  CUDA (RTX 4060)  - rollout (torch+transformers+cuda)
  local-mac MPS / MLX      - non-CUDA rollout (mlx + mlx_lm import + load/generate smoke)
  pearl   HIP              - non-CUDA rollout candidate (recorded, blocked:no_torch today)

Then runs the base-model learnability probe on white over the fixed eval set
(greedy, max_new_tokens, last-integer reward rule) and derives the A/B/C arm
landing + degradation notes per FR-701.  Every ssh/local failure is recorded as
blocked:<reason>; the audit never crashes on an unreachable host.
"""

from __future__ import annotations

import base64
import datetime
import json
import os
import shutil
import socket
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from rl import (
    AUDIT_SCHEMA_VERSION,
    EVAL_N,
    LAPTOP_SSH,
    LOCAL_MAC_PYTHON_CANDIDATES,
    MAX_NEW_TOKENS,
    MODEL,
    MODEL_1_5B,
    PEARL_SSH,
    PROMPT_TEMPLATE,
    SEED,
    TASK_RANGES,
    TASK_VARIANTS,
    TRAIN_N,
    WHITE_SSH,
)
from rl.remote import run_remote_python_with_input, run_remote_script, run_ssh
from rl.task import eval_prompts, train_prompts

REMOTE_HOSTS = [
    {"name": "white", "backend": "cuda", "user": "stark", "addr": "100.118.253.68", "role": "learner+rollout (RTX 4090 24GB)"},
    {"name": "laptop", "backend": "cuda", "user": "stark", "addr": "100.96.154.1", "role": "rollout (RTX 4060 Laptop 8GB)"},
    {"name": "pearl", "backend": "hip", "user": "stark", "addr": "100.111.242.55", "role": "non-CUDA rollout candidate (HIP)"},
]

_REMOTE_PROBE_SH = """echo "__HOST__ $(hostname 2>/dev/null || echo unknown)"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "__GPU__ $(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null | tr '\\n' ';')"
elif command -v rocm-smi >/dev/null 2>&1; then
  echo "__GPU__ $(rocm-smi --showproductname 2>/dev/null | grep -i 'Card series' | head -2 | tr '\\n' ';')"
else
  echo "__GPU__ none"
fi
for py in "$HOME"/miniconda3/envs/*/bin/python "$HOME"/miniconda3/bin/python "$HOME"/venv*/bin/python; do
  [ -x "$py" ] || continue
  "$py" -c '
import json, sys
r = {"exe": sys.argv[1]}
for n in ("torch", "transformers", "peft", "trl"):
    try:
        m = __import__(n)
        r[n] = getattr(m, "__version__", "ok")
    except Exception as e:
        r[n] = "ERR:" + type(e).__name__
try:
    import torch
    r["cuda"] = bool(torch.cuda.is_available())
    r["cuda_device"] = torch.cuda.get_device_name(0) if r["cuda"] else ""
except Exception:
    r["cuda"] = False
    r["cuda_device"] = ""
print("__PY__ " + json.dumps(r))
' "$py" 2>/dev/null
done
for m in Qwen2-0.5B Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct; do
  if [ -f "$HOME/models/$m/config.json" ]; then
    echo "__MODEL__ $m present $HOME/models/$m"
  elif [ -f "$HOME/hetero-cp-ringattn/models/$m/config.json" ]; then
    echo "__MODEL__ $m present $HOME/hetero-cp-ringattn/models/$m"
  else
    echo "__MODEL__ $m absent"
  fi
done
"""

_SMOKE_PY = """import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

md = os.path.expanduser(sys.argv[1])
tok = AutoTokenizer.from_pretrained(md)
try:
    model = AutoModelForCausalLM.from_pretrained(md, dtype=torch.bfloat16)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(md, torch_dtype=torch.bfloat16)
model = model.to("cuda")
model.eval()
prompt = "Compute 3 + 5. Reply with the integer only."
enc = tok(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
comp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
print("__RL_SMOKE__" + json.dumps({"ok": True, "output": comp, "device": torch.cuda.get_device_name(0)}))
"""

_LOCAL_IMPORT_PY = (
    "import json\n"
    "r = {}\n"
    "for n in ('mlx', 'mlx_lm', 'torch', 'transformers', 'tokenizers'):\n"
    "    try:\n"
    "        m = __import__(n)\n"
    "        r[n] = getattr(m, '__version__', 'ok')\n"
    "    except Exception as e:\n"
    "        r[n] = 'ERR:' + type(e).__name__ + ':' + str(e)[:160]\n"
    "print(json.dumps(r, ensure_ascii=False))\n"
)

_LOCAL_SMOKE_PY = (
    "import sys\n"
    "from mlx_lm import load, generate\n"
    "m, t = load(sys.argv[1])\n"
    "print(generate(m, t, prompt='Compute 3 + 5. Reply with the integer only.', max_tokens=8, verbose=False))\n"
)

_PREFERENCE_MODELS = ("Qwen2-0.5B", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct")


def _is_ok(value: object) -> bool:
    return isinstance(value, str) and len(value) > 0 and not value.startswith("ERR:")


def classify_env(raw_env: Dict[str, object]) -> Dict[str, object]:
    """Derive capability flags from a raw env probe dict (remote or local)."""
    torch_ok = _is_ok(raw_env.get("torch"))
    tf_ok = _is_ok(raw_env.get("transformers"))
    peft_ok = _is_ok(raw_env.get("peft"))
    cuda = bool(raw_env.get("cuda"))
    out: Dict[str, object] = {
        "exe": str(raw_env.get("exe", "")),
        "torch": raw_env.get("torch", ""),
        "transformers": raw_env.get("transformers", ""),
        "peft": raw_env.get("peft", ""),
        "trl": raw_env.get("trl", ""),
        "cuda": cuda,
        "cuda_device": str(raw_env.get("cuda_device", "")),
        "learner_capable": bool(torch_ok and tf_ok and peft_ok and cuda),
        "rollout_capable": bool(torch_ok and tf_ok and cuda),
    }
    if "mlx" in raw_env or "mlx_lm" in raw_env:
        mlx_ok = _is_ok(raw_env.get("mlx"))
        mlx_lm_ok = _is_ok(raw_env.get("mlx_lm"))
        out["mlx"] = raw_env.get("mlx", "")
        out["mlx_lm"] = raw_env.get("mlx_lm", "")
        out["tokenizers"] = raw_env.get("tokenizers", "")
        out["mlx_import_ok"] = bool(mlx_ok and mlx_lm_ok)
        if out["mlx_import_ok"]:
            out["mlx_error"] = ""
        else:
            err = raw_env.get("mlx_lm") if not mlx_lm_ok else raw_env.get("mlx")
            out["mlx_error"] = str(err or "mlx_unavailable")[:240]
    return out


def block_reason(envs: Sequence[Dict[str, object]], model_present: bool, smoke_ok: bool) -> str:
    """Classify why a host is not usable (first failing requirement)."""
    if not envs:
        return "no_python_envs"
    torch_ok = any(_is_ok(e.get("torch")) for e in envs)
    if not torch_ok:
        return "no_torch"
    tf_ok = any(_is_ok(e.get("torch")) and _is_ok(e.get("transformers")) for e in envs)
    if not tf_ok:
        return "no_transformers"
    cuda_ok = any(
        _is_ok(e.get("torch")) and _is_ok(e.get("transformers")) and e.get("cuda")
        for e in envs
    )
    if not cuda_ok:
        return "no_cuda"
    if not model_present:
        return "model_missing"
    if not smoke_ok:
        return "smoke_failed"
    return "not_capable"


def select_variant(probe_variants: Sequence[Dict[str, object]]) -> Tuple[str, bool, str]:
    """Pick the first variant with 0 < pass_rate < 1; else closest to 0.5 (no signal)."""
    for v in probe_variants:
        pr = float(v.get("pass_rate", 0.0))
        if 0.0 < pr < 1.0:
            return str(v["name"]), True, "first variant with 0 < pass_rate < 1"
    if not probe_variants:
        return "", False, "no probe variants"
    best = min(probe_variants, key=lambda v: abs(float(v.get("pass_rate", 0.0)) - 0.5))
    return str(best["name"]), False, "no variant with 0 < pass_rate < 1; closest to 0.5"


def _parse_remote_probe(
    stdout: str,
) -> Tuple[str, str, List[Dict[str, object]], Dict[str, bool], Dict[str, str]]:
    hostname = ""
    gpu = ""
    envs: List[Dict[str, object]] = []
    models: Dict[str, bool] = {}
    model_paths: Dict[str, str] = {}
    for line in (stdout or "").splitlines():
        if line.startswith("__HOST__ "):
            hostname = line[len("__HOST__ "):].strip()
        elif line.startswith("__GPU__ "):
            gpu = line[len("__GPU__ "):].strip()
        elif line.startswith("__PY__ "):
            try:
                envs.append(json.loads(line[len("__PY__ "):]))
            except Exception:
                continue
        elif line.startswith("__MODEL__ "):
            parts = line[len("__MODEL__ "):].split()
            if len(parts) >= 2:
                present = parts[1] == "present"
                models[parts[0]] = present
                if present and len(parts) >= 3:
                    model_paths[parts[0]] = parts[2]
    return hostname, gpu, envs, models, model_paths


def _parse_smoke(res: Dict[str, object]) -> Dict[str, object]:
    if not res.get("ok"):
        err = str(res.get("error") or "smoke_failed")
        stderr = str(res.get("stderr") or "").strip()
        if stderr:
            err = err + ":" + stderr.splitlines()[-1][:200]
        return {"ok": False, "output": "", "error": err}
    for line in str(res.get("stdout") or "").splitlines():
        if line.startswith("__RL_SMOKE__"):
            try:
                d = json.loads(line[len("__RL_SMOKE__"):])
                return {"ok": bool(d.get("ok")), "output": str(d.get("output", "")), "error": ""}
            except Exception:
                continue
    return {"ok": False, "output": "", "error": "smoke_marker_missing"}


def _run_local(exe: str, args: Sequence[str], timeout: int = 90) -> Dict[str, object]:
    try:
        proc = subprocess.run(
            [exe] + list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "local_timeout"}
    except Exception as exc:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "local_error:%s" % (type(exc).__name__,)}
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        return {"ok": False, "rc": proc.returncode, "stdout": out, "stderr": err, "error": "local_rc_%d" % proc.returncode}
    return {"ok": True, "rc": 0, "stdout": out, "stderr": err, "error": ""}


def _probe_remote_host(spec: Dict[str, object], repo_root: str) -> Dict[str, object]:
    name = str(spec["name"])
    target = "%s@%s" % (spec["user"], spec["addr"])
    b64 = base64.b64encode(_REMOTE_PROBE_SH.encode("utf-8")).decode("ascii")
    remote = (
        "f=$(mktemp /tmp/_rl_audit_XXXXXX.sh); "
        "printf %s '" + b64 + "' | base64 -d > \"$f\"; bash \"$f\"; rc=$?; "
        "rm -f \"$f\"; exit $rc"
    )
    entry: Dict[str, object] = {
        "name": name,
        "backend": spec["backend"],
        "kind": "remote",
        "host": target,
        "role": spec.get("role", ""),
        "status": "blocked:ssh_unreachable",
        "blocked_reason": "",
        "hostname": "",
        "gpu": "",
        "models": {},
        "model_paths": {},
        "envs": [],
        "learner_env": "",
        "rollout_env": "",
        "learner_ready": False,
        "rollout_ready": False,
        "smoke": {"ok": False, "output": "", "error": ""},
        "evidence_cmd": "ssh BatchMode+ConnectTimeout=6: hostname/nvidia-smi/env imports (torch/transformers/peft/trl)/models; smoke: greedy 1 prompt",
    }
    res = run_ssh(target, remote, timeout=300)
    if not res.get("ok"):
        entry["blocked_reason"] = str(res.get("error") or "") + (":" + str(res.get("stderr") or "").strip().splitlines()[-1][:160] if str(res.get("stderr") or "").strip() else "")
        return entry
    hostname, gpu, raw_envs, models, model_paths = _parse_remote_probe(str(res.get("stdout") or ""))
    entry["hostname"] = hostname
    entry["gpu"] = gpu
    entry["models"] = models
    entry["model_paths"] = model_paths
    seen = set()
    env_views: List[Dict[str, object]] = []
    for raw in raw_envs:
        exe = raw.get("exe")
        if exe in seen:
            continue
        seen.add(exe)
        env_views.append(classify_env(raw))
    entry["envs"] = env_views
    learner_env = next((e for e in env_views if e.get("learner_capable")), None)
    rollout_env = next((e for e in env_views if e.get("rollout_capable")), None)
    entry["learner_env"] = str(learner_env["exe"]) if learner_env else ""
    entry["rollout_env"] = str(rollout_env["exe"]) if rollout_env else ""
    model_present = bool(models.get(MODEL))
    smoke_env = learner_env or rollout_env
    smoke: Dict[str, object] = {"ok": False, "output": "", "error": ""}
    if smoke_env and model_present:
        smoke_model_dir = model_paths.get(MODEL) or ("~/models/" + MODEL)
        sr = run_remote_script(target, str(smoke_env["exe"]), _SMOKE_PY, args=[smoke_model_dir], timeout=180)
        smoke = _parse_smoke(sr)
    elif not model_present:
        smoke["error"] = "model_missing"
    else:
        smoke["error"] = "no_capable_env"
    entry["smoke"] = smoke
    entry["learner_ready"] = bool(learner_env and model_present and smoke["ok"])
    entry["rollout_ready"] = bool(rollout_env and model_present and smoke["ok"])
    if entry["learner_ready"] or entry["rollout_ready"]:
        entry["status"] = "restored"
    else:
        reason = block_reason(env_views, model_present, bool(smoke["ok"]))
        entry["status"] = "blocked:" + reason
        entry["blocked_reason"] = str(smoke.get("error") or reason)
    return entry


def _probe_local_mac(repo_root: str) -> Dict[str, object]:
    models_dir = os.path.join(repo_root, "models")
    model_dir = os.path.join(models_dir, MODEL)
    models = {
        MODEL: os.path.isfile(os.path.join(model_dir, "config.json")),
        MODEL_1_5B: os.path.isfile(os.path.join(models_dir, MODEL_1_5B, "config.json")),
    }
    raw_envs: List[Dict[str, object]] = []
    seen = set()
    candidates = list(LOCAL_MAC_PYTHON_CANDIDATES) + ["python3"]
    for cand in candidates:
        exe = os.path.expanduser(cand)
        if os.path.sep not in exe:
            exe = shutil.which(exe) or ""
        if not exe or exe in seen or not os.path.exists(exe):
            continue
        seen.add(exe)
        res = _run_local(exe, ["-c", _LOCAL_IMPORT_PY], timeout=90)
        raw: Optional[Dict[str, object]] = None
        if res.get("ok"):
            for line in str(res.get("stdout") or "").strip().splitlines()[::-1]:
                try:
                    d = json.loads(line)
                    if isinstance(d, dict):
                        raw = d
                        break
                except Exception:
                    continue
        if raw is None:
            raw = {
                "mlx": "ERR:probe_failed",
                "mlx_lm": "ERR:probe_failed",
                "torch": "ERR:probe_failed",
                "transformers": "ERR:probe_failed",
                "tokenizers": "ERR:probe_failed",
            }
        raw["exe"] = exe
        raw_envs.append(raw)
    envs = [classify_env(e) for e in raw_envs]
    smoke: Dict[str, object] = {"ok": False, "output": "", "error": ""}
    smoke_env = next((e for e in envs if e.get("mlx_import_ok")), None)
    if smoke_env is None:
        if envs:
            smoke["error"] = str(envs[0].get("mlx_error") or "mlx_unavailable")
        else:
            smoke["error"] = "no_python_envs"
    elif not models.get(MODEL):
        smoke["error"] = "model_missing"
    else:
        res = _run_local(str(smoke_env["exe"]), ["-c", _LOCAL_SMOKE_PY, model_dir], timeout=150)
        if res.get("ok"):
            lines = str(res.get("stdout") or "").strip().splitlines()
            smoke = {"ok": True, "output": lines[-1][:160] if lines else "", "error": ""}
        else:
            err = str(res.get("error") or "smoke_failed")
            stderr = str(res.get("stderr") or "").strip()
            if stderr:
                err = err + ":" + stderr.splitlines()[-1][:200]
            smoke = {"ok": False, "output": "", "error": err}
    ready = bool(smoke.get("ok") and smoke_env and models.get(MODEL))
    if ready:
        status = "restored"
    elif smoke_env is None:
        status = "blocked:mps_mlx_unavailable"
    elif not models.get(MODEL):
        status = "blocked:model_missing"
    else:
        status = "blocked:mps_smoke_failed"
    return {
        "name": "local-mac",
        "backend": "mps",
        "kind": "local",
        "host": "local-mac",
        "role": "non-CUDA rollout (MPS/MLX)",
        "hostname": socket.gethostname(),
        "gpu": "Apple Silicon (mlx/mps)",
        "device": "Apple arm64 (mps/mlx)",
        "status": status,
        "blocked_reason": "" if ready else str(smoke.get("error") or ""),
        "models": models,
        "model_dir": model_dir,
        "envs": envs,
        "learner_env": "",
        "rollout_env": str(smoke_env["exe"]) if ready and smoke_env else "",
        "learner_ready": False,
        "rollout_ready": ready,
        "smoke": smoke,
        "mlx_rollout_ready": ready,
        "mlx_smoke": smoke,
        "evidence_cmd": "local: import mlx/mlx_lm/transformers/tokenizers; mlx_lm load+generate smoke; models/<MODEL>/config.json",
    }


def _probe_script_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_learnability.py")


def _probe_learnability(white: Dict[str, object]) -> Dict[str, object]:
    base: Dict[str, object] = {
        "status": "blocked",
        "model": MODEL,
        "eval_n": EVAL_N,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "parse_rule": "last_integer",
        "prompt_template": PROMPT_TEMPLATE,
        "chosen_variant": "",
        "chosen_pass_rate": None,
        "signal": False,
        "reason": "",
    }
    if not white.get("learner_ready"):
        base["reason"] = "white learner not ready (status=%s)" % (white.get("status"),)
        return base
    variants = []
    for name in TASK_VARIANTS:
        tr = train_prompts(name)
        ev = eval_prompts(name, train=tr)
        variants.append({
            "name": name,
            "prompts": [
                {"prompt_id": p["prompt_id"], "prompt": p["prompt"], "answer": p["answer"]}
                for p in ev
            ],
        })
    smoke_model_dir = (white.get("model_paths") or {}).get(MODEL) or ("~/models/" + MODEL)
    spec = {"model_dir": smoke_model_dir, "max_new_tokens": MAX_NEW_TOKENS, "variants": variants}
    with open(_probe_script_path(), "r") as f:
        script_text = f.read()
    res = run_remote_python_with_input(
        WHITE_SSH, str(white.get("learner_env")), script_text, json.dumps(spec), timeout=300
    )
    if not res.get("ok"):
        base["reason"] = "probe_ssh_failed:" + str(res.get("error") or "")
        base["stderr_tail"] = str(res.get("stderr") or "")[-400:]
        return base
    parsed: Optional[Dict[str, object]] = None
    for line in str(res.get("stdout") or "").splitlines():
        if line.startswith("__RL_PROBE_JSON__"):
            try:
                d = json.loads(line[len("__RL_PROBE_JSON__"):])
                if isinstance(d, dict):
                    parsed = d
            except Exception:
                parsed = None
    if not isinstance(parsed, dict):
        base["reason"] = "probe_marker_missing"
        base["stderr_tail"] = str(res.get("stderr") or "")[-400:]
        return base
    probe_variants = parsed.get("variants", [])
    chosen, signal, reason = select_variant(probe_variants)
    pass_rates = {str(v["name"]): v.get("pass_rate", 0.0) for v in probe_variants}
    return {
        "status": "measured",
        "model": MODEL,
        "eval_n": EVAL_N,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "parse_rule": "last_integer",
        "prompt_template": PROMPT_TEMPLATE,
        "host": "white",
        "device": parsed.get("device", ""),
        "elapsed_s": parsed.get("elapsed_s", 0.0),
        "pass_rates": pass_rates,
        "probe": parsed,
        "chosen_variant": chosen,
        "chosen_pass_rate": pass_rates.get(chosen, 0.0),
        "signal": signal,
        "reason": reason,
    }


def _entry_has_peft(entry: Dict[str, object]) -> bool:
    for e in entry.get("envs", []) or []:
        if _is_ok(e.get("peft")):
            return True
    return False


def _build_arms(by_name: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    white = by_name.get("white", {})
    laptop = by_name.get("laptop", {})
    local = by_name.get("local-mac", {})
    pearl = by_name.get("pearl", {})
    white_learner = bool(white.get("learner_ready"))
    white_rollout = bool(white.get("rollout_ready"))
    laptop_rollout = bool(laptop.get("rollout_ready"))
    local_mps = bool(local.get("rollout_ready"))
    laptop_peft = _entry_has_peft(laptop)
    arms: Dict[str, Dict[str, object]] = {}

    # A: co-located homogeneous (white 4090 single process, serial, max_staleness=0)
    if white_learner and white_rollout:
        arms["A_co_located_homo"] = {
            "status": "restored",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", ""), "gpu": white.get("gpu", "")},
            "rollout": {"host": "white", "backend": "cuda", "python": white.get("learner_env", ""), "mode": "co_located_serial", "shares_gpu_with_learner": True},
            "max_staleness": 0,
            "degrade_notes": [],
        }
    else:
        arms["A_co_located_homo"] = {
            "status": "blocked:white_not_ready",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", "")},
            "rollout": {"host": "white", "backend": "cuda"},
            "max_staleness": 0,
            "degrade_notes": ["white learner/rollout not ready (status=%s)" % (white.get("status"),)],
        }

    # B: decoupled homogeneous (laptop 4060 CUDA rollout || white 4090 CUDA learner)
    b_notes: List[str] = []
    if white_learner and laptop_rollout:
        if not laptop_peft:
            b_notes.append(
                "laptop has no peft: S7-3 rollout adapter loading uses pip install peft or manual LoRA injection (arm semantics unchanged)"
            )
        arms["B_decoupled_homo"] = {
            "status": "restored",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", ""), "gpu": white.get("gpu", "")},
            "rollout": {"host": "laptop", "backend": "cuda", "ssh": LAPTOP_SSH, "python": laptop.get("rollout_env", ""), "gpu": laptop.get("gpu", ""), "peft": laptop_peft},
            "max_staleness": 2,
            "degrade_notes": b_notes,
        }
    else:
        b_notes.append(
            "laptop rollout not ready (status=%s); B rollout falls back to white co-located serial and is marked degraded" % (laptop.get("status"),)
        )
        arms["B_decoupled_homo"] = {
            "status": "degraded:rollout_on_white",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", "")},
            "rollout": {"host": "white", "backend": "cuda", "python": white.get("rollout_env", ""), "mode": "fallback_on_learner_host"},
            "max_staleness": 2,
            "degrade_notes": b_notes,
        }

    # C: decoupled + heterogeneous rollout (laptop CUDA + local-mac MPS/MLX || white learner)
    pearl_hip = bool(pearl.get("rollout_ready")) and pearl.get("backend") == "hip"
    c_notes: List[str] = []
    if white_learner and laptop_rollout and (local_mps or pearl_hip):
        if local_mps:
            hetero_worker: Dict[str, object] = {
                "host": "local-mac",
                "backend": "mps",
                "python": local.get("rollout_env", ""),
                "runtime": "mlx_lm",
                "smoke_output": str((local.get("mlx_smoke") or {}).get("output", "")),
            }
            c_note = "true backend-heterogeneous rollout pool (CUDA + MPS/MLX)"
        else:
            hetero_worker = {
                "host": "pearl",
                "backend": "hip",
                "ssh": PEARL_SSH,
                "python": pearl.get("rollout_env", ""),
                "gpu": pearl.get("gpu", ""),
            }
            c_note = "true backend-heterogeneous rollout pool (CUDA + HIP/ROCm); local-mac MPS blocked"
        if pearl_hip and local_mps:
            c_note += "; pearl HIP also restored (ROCm torch + peft, model via repo models/) recorded as extra candidate"
        arms["C_decoupled_hetero"] = {
            "status": "restored",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", ""), "gpu": white.get("gpu", "")},
            "rollout_pool": [
                {"host": "laptop", "backend": "cuda", "ssh": LAPTOP_SSH, "python": laptop.get("rollout_env", ""), "gpu": laptop.get("gpu", ""), "peft": laptop_peft},
                hetero_worker,
            ],
            "max_staleness": 2,
            "degrade_notes": c_notes,
            "note": c_note,
        }
    else:
        why = "local-mac status=%s; pearl status=%s" % (local.get("status"), pearl.get("status"))
        c_notes.append(
            "no non-CUDA rollout worker restored (%s); FR-701 degrade -> C rollout pool uses CUDA cross-device "
            "(white 4090 + laptop 4060), marked device-heterogeneous NOT backend-heterogeneous" % why
        )
        arms["C_decoupled_hetero"] = {
            "status": "degraded:cuda_cross_device",
            "learner": {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("learner_env", "")},
            "rollout_pool": [
                {"host": "laptop", "backend": "cuda", "ssh": LAPTOP_SSH, "python": laptop.get("rollout_env", "")},
                {"host": "white", "backend": "cuda", "ssh": WHITE_SSH, "python": white.get("rollout_env", "")},
            ],
            "max_staleness": 2,
            "degrade_notes": c_notes,
        }
    return arms


def _summarize(
    hosts: Sequence[Dict[str, object]],
    learnability: Dict[str, object],
    arms: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    restored = [str(h["name"]) for h in hosts if h.get("status") == "restored"]
    blocked = {str(h["name"]): str(h.get("status")) for h in hosts if h.get("status") != "restored"}
    return {
        "hosts_total": len(hosts),
        "hosts_restored": restored,
        "hosts_blocked": blocked,
        "restored_backends": sorted({str(h.get("backend")) for h in hosts if h.get("status") == "restored"}),
        "learnability": {
            "status": learnability.get("status", ""),
            "chosen_variant": learnability.get("chosen_variant", ""),
            "chosen_pass_rate": learnability.get("chosen_pass_rate"),
            "signal": bool(learnability.get("signal", False)),
        },
        "arms": {k: str(v.get("status", "")) for k, v in arms.items()},
    }


def _git_head(repo_root: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", "replace").strip() or "unknown"
    except Exception:
        pass
    return "unknown"


def run_audit(repo_root: str) -> Dict[str, object]:
    """Run the full FR-701 audit and return the rl-audit-v0 document."""
    repo_root = os.path.abspath(repo_root)
    by_name: Dict[str, Dict[str, object]] = {}
    for spec in REMOTE_HOSTS:
        by_name[str(spec["name"])] = _probe_remote_host(spec, repo_root)
    by_name["local-mac"] = _probe_local_mac(repo_root)
    order = ["white", "laptop", "local-mac", "pearl"]
    hosts = [by_name[n] for n in order if n in by_name]
    learnability = _probe_learnability(by_name.get("white", {}))
    arms = _build_arms(by_name)
    white_models = by_name.get("white", {}).get("models") or {}
    model_1_5b = "available" if white_models.get(MODEL_1_5B) else "not_available"
    return {
        "schema": AUDIT_SCHEMA_VERSION,
        "captured_at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_commit": _git_head(repo_root),
        "model": MODEL,
        "model_1_5b": model_1_5b,
        "task": {
            "prompt_template": PROMPT_TEMPLATE,
            "variants": [{"name": n, "range": list(TASK_RANGES[n])} for n in TASK_VARIANTS],
            "parse_rule": "last_integer_in_completion",
            "reward_rule": "1.0 if last integer in completion == a + b else 0.0",
            "train_n": TRAIN_N,
            "eval_n": EVAL_N,
            "seed": SEED,
        },
        "hosts": hosts,
        "learnability": learnability,
        "decisions": {
            "homogeneous_definition": "same backend family (CUDA)",
            "heterogeneous_definition": "cross backend family (CUDA + MPS/MLX or CUDA + HIP)",
            "arms": arms,
        },
        "summary": _summarize(hosts, learnability, arms),
    }
