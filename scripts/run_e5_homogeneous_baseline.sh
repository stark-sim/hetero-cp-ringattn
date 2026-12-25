#!/bin/bash
# 009 FR-901..FR-904: E5 homogeneous baseline + 3/4 backend audit
#
# Phases:
#   PHASE=audit     read-only probe of the 4 backends (MPS local + ssh CUDA/HIP hosts
#                   + NPU archived) -> raw/e5_backend_audit.json (schema e5-audit-v0)
#   PHASE=smoke     minimal inference smoke on restored ssh CUDA/HIP hosts; updates
#                   the audit JSON (smoke_ok / blocked:smoke_failed, no retries)
#   PHASE=single    strongest single-domain baseline (FR-902): white RTX 4090 first
#                   (git pull + cargo build + coordinator + 1 worker CP=1, same 005
#                   trace / driver / aggregate), fallback laptop RTX 4060 via the
#                   005-era /tmp/hcp-m0.3-src snapshot worker + local Mac coordinator
#                   -> raw/e5_single_* or raw/e5_single_blocked.json
#   PHASE=all       audit -> smoke (single/homog/analyze wired in later tasks)
#
# Host matrix mirrors harness/infra.yaml (no secrets; ssh BatchMode).
# Raw outputs go to reports/009-e5-homogeneous-baseline/raw/ (git-ignored); the
# committed artifacts are cmd.txt + summary.md.
#
# Honest scope notes (see docs/specs/009-e5-homogeneous-baseline/spec.md S4):
#   * Zero Rust changes.
#   * ssh unreachable/timeout/auth -> blocked:<reason>, script never crashes.
#   * restored = reachable + device + Qwen2-0.5B model + release binary; a100-4x
#     only carries a 7B model -> blocked:model_mismatch (never used as E5 perf).
#   * NPU has no host -> archived only (archived report paths listed, not E5 data).
#   * single-domain white path syncs source only via the git remote (origin main);
#     the laptop fallback runs the 005-era snapshot binary unmodified.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-009-e5-homogeneous-baseline}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
mkdir -p "${RAW_DIR}"

PHASE="${PHASE:-all}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL_DIR="${MODEL_DIR:-/Users/stark_sim/models/qwen2-0.5b}"
BINARY="${BINARY:-${REPO_ROOT}/rust/target/release/hcp-ringattn-rust}"

# Port block for E5 (disjoint from 005 29710-29712/18190 and 008 29810-29812/18191)
COORD_PORT="${COORD_PORT:-29910}"
W0_PORT="${W0_PORT:-29911}"
W1_PORT="${W1_PORT:-29912}"
HTTP_PORT="${HTTP_PORT:-18192}"

run_audit() {
    echo "=== E5 audit: 4-backend reachability (read-only) ==="
    E5_REPO_ROOT="${REPO_ROOT}" \
    E5_LOCAL_MODEL="${MODEL_DIR}" \
    E5_LOCAL_BINARY="${BINARY}" \
    "${PYTHON_BIN}" - "${RAW_DIR}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import glob
import json
import os
import shlex
import subprocess
import sys
import time

RAW_DIR = sys.argv[1]
OUT = os.path.join(RAW_DIR, "e5_backend_audit.json")
REPO_ROOT = os.environ.get("E5_REPO_ROOT", "")
LOCAL_MODEL = os.environ.get("E5_LOCAL_MODEL", "")
LOCAL_BINARY = os.environ.get("E5_LOCAL_BINARY", "")


def _shq(s):
    return shlex.quote(s)


def _run(cmd, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip(), int((time.time() - t0) * 1000)
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after %ss" % timeout, int((time.time() - t0) * 1000)
    except Exception as exc:  # noqa: BLE001
        return 125, "", str(exc), int((time.time() - t0) * 1000)


def _tail(text, limit=240):
    t = " ".join((text or "").split())
    return t if len(t) <= limit else t[:limit - 3] + "..."


def _git_head(repo):
    if not repo:
        return ""
    rc, out, _, _ = _run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], 5)
    return out.splitlines()[0] if rc == 0 and out else ""


def _is_0_5b(model_dir):
    return "0.5b" in (model_dir or "").lower()


def _probe_local():
    rc, out, err, _ = _run(["uname", "-m"], 5)
    arch = out.splitlines()[0] if rc == 0 and out else ""
    rc2, out2, _, _ = _run(["sw_vers", "-productVersion"], 5)
    osv = out2.splitlines()[0] if rc2 == 0 and out2 else ""
    model_present = os.path.isfile(os.path.join(LOCAL_MODEL, "config.json"))
    binary_present = os.path.isfile(LOCAL_BINARY) and os.access(LOCAL_BINARY, os.X_OK)
    device = ("Apple %s (mps), macOS %s" % (arch, osv)).strip(", ")
    entry = {
        "name": "mps",
        "backend": "mps",
        "kind": "local",
        "host": "local-mac",
        "device": device if arch else "",
        "model_dir": LOCAL_MODEL,
        "model_present": model_present,
        "model_0_5b": _is_0_5b(LOCAL_MODEL),
        "binary": LOCAL_BINARY,
        "binary_present": binary_present,
        "git_head": _git_head(REPO_ROOT),
        "error": "",
        "evidence_cmd": "uname -m; sw_vers -productVersion; test -f <model>/config.json; test -x <binary>",
    }
    if not arch:
        entry["status"] = "blocked:no_device"
        entry["error"] = _tail(err or "uname failed")
    elif not binary_present:
        entry["status"] = "blocked:binary_missing"
    elif not model_present:
        entry["status"] = "blocked:model_missing"
    else:
        entry["status"] = "restored"
    return entry


REMOTE_HOSTS = [
    {"name": "white", "backend": "cuda", "user": "stark", "addr": "100.118.253.68", "port": 22,
     "repo": "/home/stark/hetero-cp-ringattn", "model": "/home/stark/models/Qwen2-0.5B",
     "dev_cmd": "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -8"},
    {"name": "laptop", "backend": "cuda", "user": "stark", "addr": "100.96.154.1", "port": 22,
     "repo": "/home/stark/hetero-cp-ringattn", "model": "/home/stark/models/Qwen2-0.5B",
     "dev_cmd": "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -8"},
    {"name": "sd-1", "backend": "cuda", "user": "user", "addr": "100.64.0.93", "port": 22,
     "repo": "/home/user/hetero-cp-ringattn", "model": "/home/user/models/qwen2-0.5b",
     "dev_cmd": "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -8"},
    {"name": "sd-2", "backend": "cuda", "user": "user", "addr": "100.64.0.94", "port": 22,
     "repo": "/home/user/hetero-cp-ringattn", "model": "/home/user/models/qwen2-0.5b",
     "dev_cmd": "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -8"},
    {"name": "a100-4x", "backend": "cuda", "user": "root", "addr": "223.109.239.30", "port": 25412,
     "repo": "/root/hetero-cp-ringattn", "model": "/root/hetero-cp-ringattn/models/Qwen2.5-7B-Instruct",
     "dev_cmd": "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -8"},
    {"name": "pearl", "backend": "hip", "user": "stark", "addr": "100.111.242.55", "port": 22,
     "repo": "/home/stark/hetero-cp-ringattn", "model": "/home/stark/hetero-cp-ringattn/models/Qwen2-0.5B",
     "dev_cmd": "rocminfo 2>/dev/null | grep -m4 -E 'Marketing Name:.*(Radeon|Instinct|AMD)|gfx[0-9]'"},
]


def _probe_remote(spec):
    repo = spec["repo"]
    model = spec["model"]
    binary = repo + "/rust/target/release/hcp-ringattn-rust"
    remote = (
        "echo __OK__ $(hostname); "
        + spec["dev_cmd"] + " | sed 's/^/__DEV__ /'; "
        + "if test -f " + _shq(model + "/config.json") + "; then echo __MODEL_YES__; else echo __MODEL_NO__; fi; "
        + "if test -x " + _shq(binary) + "; then echo __BIN_YES__; else echo __BIN_NO__; fi; "
        + "echo __GIT__ $(git -C " + _shq(repo) + " rev-parse --short HEAD 2>/dev/null || echo none)"
    )
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-p", str(spec["port"]),
           spec["user"] + "@" + spec["addr"], remote]
    rc, out, err, ms = _run(cmd, 20)
    entry = {
        "name": spec["name"],
        "backend": spec["backend"],
        "kind": "ssh",
        "host": spec["user"] + "@" + spec["addr"] + ("" if spec["port"] == 22 else ":%d" % spec["port"]),
        "device": "",
        "model_dir": model,
        "model_present": False,
        "model_0_5b": _is_0_5b(model),
        "binary": binary,
        "binary_present": False,
        "git_head": "",
        "error": "",
        "evidence_cmd": "ssh BatchMode+ConnectTimeout=6: hostname/device/model config.json/binary/git head",
        "probe_ms": ms,
    }
    if rc != 0:
        low = (err or "").lower()
        if "timed out" in low:
            entry["status"] = "blocked:ssh_timeout"
        elif "permission denied" in low or "publickey" in low:
            entry["status"] = "blocked:ssh_auth"
        else:
            entry["status"] = "blocked:ssh_unreachable"
        entry["error"] = _tail(err or ("ssh exit %d" % rc))
        return entry
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not any(ln.startswith("__OK__") for ln in lines):
        entry["status"] = "blocked:ssh_unreachable"
        entry["error"] = _tail(out or err or "no __OK__ marker")
        return entry
    devs = [ln[len("__DEV__ "):].strip() for ln in lines if ln.startswith("__DEV__ ")]
    entry["device"] = "; ".join(d for d in devs if d)
    entry["model_present"] = "__MODEL_YES__" in lines
    entry["binary_present"] = "__BIN_YES__" in lines
    for ln in lines:
        if ln.startswith("__GIT__"):
            entry["git_head"] = ln[len("__GIT__"):].strip()
    if not entry["device"]:
        entry["status"] = "blocked:no_device"
    elif not entry["model_present"]:
        entry["status"] = "blocked:model_missing"
    elif not entry["binary_present"]:
        entry["status"] = "blocked:binary_missing"
    elif not entry["model_0_5b"]:
        entry["status"] = "blocked:model_mismatch"
    else:
        entry["status"] = "restored"
    return entry


def _archived():
    out = []
    pats = [
        "reports/npu-*",
        "reports/pyring3-npu-*",
        "reports/pyring4-npu-*",
        "reports/hetero3-npu-*",
        "reports/mixed3-*",
        "reports/2domain-cuda-hip-*",
        "reports/2domain-mps-hip-*",
        "docs/A100_VALIDATION_REPORT.md",
    ]
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(REPO_ROOT, pat))):
            rel = os.path.relpath(p, REPO_ROOT)
            if rel not in out:
                out.append(rel)
    return out


captured = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
hosts = [_probe_local()]
for spec in REMOTE_HOSTS:
    hosts.append(_probe_remote(spec))
hosts.append({
    "name": "npu", "backend": "npu", "kind": "archived", "host": "n/a", "status": "archived",
    "device": "", "model_dir": "", "model_present": False, "model_0_5b": False,
    "binary": "", "binary_present": False, "git_head": "",
    "error": "no host in harness/infra.yaml (ascend NPU archived only)", "evidence_cmd": "",
})

by_backend = {}
for h in hosts:
    b = h["backend"]
    by_backend.setdefault(b, {"restored": 0, "blocked": 0, "archived": 0})
    by_backend[b][h["status"].split(":")[0]] += 1
restored_backends = sorted([b for b, c in by_backend.items() if c["restored"] > 0])
core_restored = [b for b in restored_backends if b in ("mps", "cuda", "hip")]
doc = {
    "schema": "e5-audit-v0",
    "captured_at": captured,
    "repo_commit": _git_head(REPO_ROOT),
    "hosts": hosts,
    "archived_evidence": _archived(),
    "summary": {
        "by_backend": by_backend,
        "restored_backends": restored_backends,
        "three_of_four": len(core_restored) >= 3,
        "three_of_four_note": "MPS + CUDA + HIP restored => 3/4 backends; NPU archived only",
    },
}
tmp = OUT + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, OUT)

print("captured_at=%s repo_commit=%s" % (captured, doc["repo_commit"]))
for h in hosts:
    print("  %-8s backend=%-4s status=%-22s device=%s" % (
        h["name"], h["backend"], h["status"], _tail(h.get("device", ""), 80)))
print("summary=%s" % json.dumps(doc["summary"], ensure_ascii=False))
print("wrote %s" % OUT)
PY
}

run_smoke() {
    echo "=== E5 smoke: minimal inference on restored ssh CUDA/HIP hosts ==="
    "${PYTHON_BIN}" - "${RAW_DIR}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import os
import shlex
import subprocess
import sys
import time

RAW_DIR = sys.argv[1]
PATH = os.path.join(RAW_DIR, "e5_backend_audit.json")
with open(PATH, "r", encoding="utf-8") as fh:
    doc = json.load(fh)

SMOKE_TIMEOUT_S = int(os.environ.get("E5_SMOKE_TIMEOUT_S", "180"))
ENV_BY_BACKEND = {
    "cuda": "export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:${LD_LIBRARY_PATH:-}; export LIBTORCH=/home/stark/libtorch;",
    "hip": "export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:${LD_LIBRARY_PATH:-}; export LIBTORCH=/home/stark/libtorch; export LD_PRELOAD=/home/stark/libtorch/lib/libtorch_hip.so;",
}

for h in doc.get("hosts", []):
    if h.get("kind") != "ssh" or h.get("backend") not in ENV_BY_BACKEND:
        continue
    if h.get("status") != "restored":
        continue
    host = h["host"]
    # host field is user@addr[:port]
    target = host
    port = 22
    if host.count(":") == 1:
        target, p = host.split(":")
        port = int(p)
    repo = h["binary"].rsplit("/rust/target/release/", 1)[0]
    remote = (
        "cd " + shlex.quote(repo) + " && " + ENV_BY_BACKEND[h["backend"]]
        + " timeout " + str(SMOKE_TIMEOUT_S) + " ./rust/target/release/hcp-ringattn-rust"
        + " --infer-model-dir " + shlex.quote(h["model_dir"])
        + " --infer-prompt Hello --infer-max-tokens 2"
    )
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-p", str(port), target, remote]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=SMOKE_TIMEOUT_S + 30)
        rc, out, err = p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        rc, out, err = 124, "", "timeout after %ss" % (SMOKE_TIMEOUT_S + 30)
    except Exception as exc:  # noqa: BLE001
        rc, out, err = 125, "", str(exc)
    ms = int((time.time() - t0) * 1000)
    ok = rc == 0
    h["smoke"] = {
        "ok": ok,
        "exit": rc,
        "ms": ms,
        "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cmd": "--infer-model-dir %s --infer-prompt Hello --infer-max-tokens 2 (timeout %ss)" % (h["model_dir"], SMOKE_TIMEOUT_S),
        "output_tail": " ".join((out or err).split())[-240:],
    }
    if not ok:
        h["status"] = "blocked:smoke_failed"
        h["error"] = "smoke exit %d: %s" % (rc, " ".join((err or out).split())[-200:])
    print("  %-8s backend=%-4s smoke_ok=%s exit=%s ms=%s status=%s" % (
        h["name"], h["backend"], ok, rc, ms, h["status"]))

by_backend = {}
for h in doc.get("hosts", []):
    b = h["backend"]
    by_backend.setdefault(b, {"restored": 0, "blocked": 0, "archived": 0})
    by_backend[b][h["status"].split(":")[0]] += 1
doc["summary"]["by_backend"] = by_backend
doc["summary"]["restored_backends"] = sorted([b for b, c in by_backend.items() if c["restored"] > 0])
core = [b for b in doc["summary"]["restored_backends"] if b in ("mps", "cuda", "hip")]
doc["summary"]["three_of_four"] = len(core) >= 3

tmp = PATH + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, PATH)
print("summary=%s" % json.dumps(doc["summary"], ensure_ascii=False))
print("wrote %s" % PATH)
PY
}

# ---------------------------------------------------------------------------
# S9-2 FR-902: strongest single-domain baseline (white RTX 4090 preferred,
# laptop RTX 4060 fallback). Same trace/model/precision as 005 E2 defaults.
# ---------------------------------------------------------------------------

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
GEN_PROMPT="${GEN_PROMPT:-${REPO_ROOT}/rust/target/release/gen_prompt}"

TRACE_SEED="${TRACE_SEED:-7}"
NUM_REQUESTS="${NUM_REQUESTS:-4}"
LONG_RATIO="${LONG_RATIO:-0.34}"
SHORT_PROMPT_MIN="${SHORT_PROMPT_MIN:-32}"
SHORT_PROMPT_MAX="${SHORT_PROMPT_MAX:-48}"
LONG_PROMPT_MIN="${LONG_PROMPT_MIN:-96}"
LONG_PROMPT_MAX="${LONG_PROMPT_MAX:-128}"
SHORT_OUTPUT_MIN="${SHORT_OUTPUT_MIN:-2}"
SHORT_OUTPUT_MAX="${SHORT_OUTPUT_MAX:-2}"
LONG_OUTPUT_MIN="${LONG_OUTPUT_MIN:-2}"
LONG_OUTPUT_MAX="${LONG_OUTPUT_MAX:-2}"
ARRIVAL_RATE_PER_S="${ARRIVAL_RATE_PER_S:-1.0}"
START_MS="${START_MS:-0}"
LONG_SLO_TTFT_MS="${LONG_SLO_TTFT_MS:-5000}"
LONG_SLO_TPOT_MS="${LONG_SLO_TPOT_MS:-1000}"
DRIVE_TIMEOUT_S="${DRIVE_TIMEOUT_S:-900}"
DRIVE_MAX_WALL_S="${DRIVE_MAX_WALL_S:-1800}"
RESERVE="${RESERVE:-${ACTIVATION_RESERVE_MB:-1536}}"
E5_SINGLE_CANDIDATES="${E5_SINGLE_CANDIDATES:-white laptop}"
MAC_ADDR="${MAC_ADDR:-100.121.35.138}"

SINGLE_CLEANUP_SSH=""
SINGLE_CLEANUP_RUN_DIR=""
SINGLE_CLEANUP_LOCAL_PID=""
SINGLE_CLEANUP_LAPTOP_SSH=""
LAPTOP_COORD_PID=""

shell_quote() {
    printf "'"
    printf "%s" "$1" | sed "s/'/'\\\\''/g"
    printf "'"
}

remote_ssh() {
    local target="$1" cmd="$2"
    ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 "${target}" "bash -lc $(shell_quote "${cmd}")"
}

fetch_remote_file() {
    local target="$1" remote_path="$2" local_path="$3"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${target}" "cat $(shell_quote "${remote_path}")" > "${local_path}" 2>/dev/null || : > "${local_path}"
}

cleanup_single() {
    if [ -n "${SINGLE_CLEANUP_LOCAL_PID}" ]; then
        kill "${SINGLE_CLEANUP_LOCAL_PID}" 2>/dev/null || true
        SINGLE_CLEANUP_LOCAL_PID=""
    fi
    if [ -n "${SINGLE_CLEANUP_SSH}" ] && [ -n "${SINGLE_CLEANUP_RUN_DIR}" ]; then
        local kill_cmd="for f in ${SINGLE_CLEANUP_RUN_DIR}/coord.pid ${SINGLE_CLEANUP_RUN_DIR}/worker0.pid; do if [ -f \$f ]; then kill \$(cat \$f) 2>/dev/null || true; fi; done; true"
        remote_ssh "${SINGLE_CLEANUP_SSH}" "${kill_cmd}" >/dev/null 2>&1 || true
        SINGLE_CLEANUP_SSH=""
        SINGLE_CLEANUP_RUN_DIR=""
    fi
    if [ -n "${SINGLE_CLEANUP_LAPTOP_SSH}" ]; then
        remote_ssh "${SINGLE_CLEANUP_LAPTOP_SSH}" "if [ -f /tmp/e5_single_worker0.pid ]; then kill \$(cat /tmp/e5_single_worker0.pid) 2>/dev/null || true; fi; true" >/dev/null 2>&1 || true
        SINGLE_CLEANUP_LAPTOP_SSH=""
    fi
}
trap cleanup_single EXIT INT TERM

ensure_e5_trace() {
    echo "=== Generating deterministic mixed trace (seed=${TRACE_SEED}, n=${NUM_REQUESTS}, long_ratio=${LONG_RATIO}) ==="
    rm -f "${RAW_DIR}/e5_trace.jsonl"
    "${PYTHON_BIN}" -m experiments.bench.cli gen-trace \
        --out "${RAW_DIR}/e5_trace.jsonl" \
        --seed "${TRACE_SEED}" \
        --num-requests "${NUM_REQUESTS}" \
        --long-ratio "${LONG_RATIO}" \
        --short-prompt-min "${SHORT_PROMPT_MIN}" \
        --short-prompt-max "${SHORT_PROMPT_MAX}" \
        --long-prompt-min "${LONG_PROMPT_MIN}" \
        --long-prompt-max "${LONG_PROMPT_MAX}" \
        --short-output-min "${SHORT_OUTPUT_MIN}" \
        --short-output-max "${SHORT_OUTPUT_MAX}" \
        --long-output-min "${LONG_OUTPUT_MIN}" \
        --long-output-max "${LONG_OUTPUT_MAX}" \
        --arrival-rate "${ARRIVAL_RATE_PER_S}" \
        --start-ms "${START_MS}" \
        --long-slo-ttft-ms "${LONG_SLO_TTFT_MS}" \
        --long-slo-tpot-ms "${LONG_SLO_TPOT_MS}"
}

ensure_e5_prompts() {
    local prompt_dir="${RAW_DIR}/prompts"
    local tokenizer="${MODEL_DIR}/tokenizer.json"
    mkdir -p "${prompt_dir}"
    if [ ! -f "${tokenizer}" ]; then
        echo "ERROR: tokenizer not found: ${tokenizer}" >&2
        exit 1
    fi
    local n
    local token_counts
    token_counts="$("${PYTHON_BIN}" - "${RAW_DIR}/e5_trace.jsonl" <<'PY'
import json
import sys

seen = set()
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            seen.add(int(json.loads(line)["prompt_tokens"]))
for n in sorted(seen):
    print(n)
PY
)"
    while IFS= read -r n; do
        if [ -z "${n}" ]; then
            continue
        fi
        local prompt_file="${prompt_dir}/prompt_${n}.txt"
        if [ ! -f "${prompt_file}" ]; then
            "${GEN_PROMPT}" "${tokenizer}" "${n}" "${prompt_file}" 2> "${RAW_DIR}/gen_prompt_${n}.log"
        fi
        if [ ! -s "${prompt_file}" ]; then
            echo "ERROR: failed to generate prompt file: ${prompt_file}" >&2
            exit 1
        fi
    done <<< "${token_counts}"
}

record_single_attempt() {
    local host="$1" status="$2" reason="$3" detail="$4"
    "${PYTHON_BIN}" - "${RAW_DIR}" "${host}" "${status}" "${reason}" "${detail}" <<'PY'
import datetime
import json
import os
import sys

raw, host, status, reason, detail = sys.argv[1:6]
path = os.path.join(raw, "e5_single_attempts.jsonl")
row = {
    "host": host,
    "status": status,
    "reason": reason,
    "detail": detail,
    "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
print("attempt[%s]: %s %s (%s)" % (host, status, reason, detail[:160]))
PY
}

load_audit_host() {
    # Print eval-able H_* assignments for audit host $2 from raw/e5_backend_audit.json $1.
    "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import json
import shlex
import sys

doc = json.load(open(sys.argv[1], encoding="utf-8"))
name = sys.argv[2]
for h in doc.get("hosts", []):
    if h.get("name") != name:
        continue
    host = h.get("host", "")
    addr = host.split("@", 1)[1] if "@" in host else host
    vals = {
        "H_STATUS": h.get("status", ""),
        "H_BACKEND": h.get("backend", ""),
        "H_SSH": host,
        "H_ADDR": addr.split(":")[0],
        "H_DEVICE": h.get("device", ""),
        "H_MODEL": h.get("model_dir", ""),
        "H_BINARY": h.get("binary", ""),
        "H_GIT": h.get("git_head", ""),
        "H_MODEL_0_5B": "true" if h.get("model_0_5b") else "false",
        "H_ERROR": h.get("error", ""),
    }
    for k, v in vals.items():
        print("%s=%s" % (k, shlex.quote(v)))
    sys.exit(0)
sys.exit(3)
PY
}

drive_single_trace() {
    local base_url="$1"
    rm -rf "${RAW_DIR}/e5_single_drive"
    echo "=== Driving trace against ${base_url} (timeout=${DRIVE_TIMEOUT_S}s, max_wall=${DRIVE_MAX_WALL_S}s) ==="
    local pipe_rc=0
    ( "${PYTHON_BIN}" -m experiments.bench.cli drive \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --base-url "${base_url}" \
        --prompt-dir "${RAW_DIR}/prompts" \
        --out-dir "${RAW_DIR}/e5_single_drive" \
        --timeout-s "${DRIVE_TIMEOUT_S}" \
        --max-wall-s "${DRIVE_MAX_WALL_S}" 2>&1 | tee "${RAW_DIR}/e5_single_drive.log" ) || pipe_rc=$?
    curl -s --max-time 10 "${base_url}/metrics" > "${RAW_DIR}/e5_single_metrics.json" || true
    curl -s --max-time 10 "${base_url}/workers" > "${RAW_DIR}/e5_single_workers.json" || true
    return "${pipe_rc}"
}

finalize_single_result() {
    # $1 name $2 host_ssh $3 backend $4 device $5 model_dir $6 git_head $7 service_mode $8 hardware_label
    local name="$1"
    echo "=== [single/${name}] runtime-events + aggregate ==="
    local rc=0
    "${PYTHON_BIN}" -m experiments.bench.cli runtime-events \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --coord-trace "${RAW_DIR}/e5_single_coord_trace.jsonl" \
        --map "${RAW_DIR}/e5_single_drive/request_map.jsonl" \
        --out "${RAW_DIR}/e5_single_events.jsonl" 2>&1 | tee "${RAW_DIR}/e5_single_runtime_events.log" || rc=$?
    if [ "${rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "runtime_events_failed" "runtime-events exit ${rc}"
        return 1
    fi
    rc=0
    ( "${PYTHON_BIN}" -m experiments.bench.cli aggregate \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --events "${RAW_DIR}/e5_single_events.jsonl" \
        --out-json "${RAW_DIR}/e5_single_bench_report.json" \
        --out-md "${RAW_DIR}/e5_single_bench_report.md" \
        --model qwen2-0.5b \
        --hardware "$8" \
        --data-source runtime:coordinator-trace \
        --meta "arm=single" \
        --meta "param.dispatch_mode=cp1" \
        --meta "param.seed=${TRACE_SEED}" \
        --meta "param.num_domains=1" \
        --meta "param.reserve_mb=${RESERVE}" \
        --meta "param.precision=bf16" \
        --meta "host=${name}" \
        --meta "device=$4" > "${RAW_DIR}/e5_single_aggregate.log" 2>&1 ) || rc=$?
    if [ "${rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "aggregate_failed" "aggregate exit ${rc}"
        return 1
    fi
    rc=0
    E5_META_ROOT="${REPO_ROOT}" \
    E5_META_TRACE_SEED="${TRACE_SEED}" \
    E5_META_NUM_REQUESTS="${NUM_REQUESTS}" \
    E5_META_LONG_RATIO="${LONG_RATIO}" \
    E5_META_SHORT_PROMPT_MIN="${SHORT_PROMPT_MIN}" \
    E5_META_SHORT_PROMPT_MAX="${SHORT_PROMPT_MAX}" \
    E5_META_LONG_PROMPT_MIN="${LONG_PROMPT_MIN}" \
    E5_META_LONG_PROMPT_MAX="${LONG_PROMPT_MAX}" \
    E5_META_SHORT_OUTPUT_MIN="${SHORT_OUTPUT_MIN}" \
    E5_META_SHORT_OUTPUT_MAX="${SHORT_OUTPUT_MAX}" \
    E5_META_LONG_OUTPUT_MIN="${LONG_OUTPUT_MIN}" \
    E5_META_LONG_OUTPUT_MAX="${LONG_OUTPUT_MAX}" \
    E5_META_ARRIVAL_RATE="${ARRIVAL_RATE_PER_S}" \
    E5_META_START_MS="${START_MS}" \
    E5_META_LONG_SLO_TTFT_MS="${LONG_SLO_TTFT_MS}" \
    E5_META_LONG_SLO_TPOT_MS="${LONG_SLO_TPOT_MS}" \
    E5_META_RESERVE="${RESERVE}" \
    E5_META_COORD_PORT="${COORD_PORT}" \
    E5_META_W0_PORT="${W0_PORT}" \
    E5_META_HTTP_PORT="${HTTP_PORT}" \
    E5_META_MODEL_DIR="${MODEL_DIR}" \
    "${PYTHON_BIN}" - "${RAW_DIR}" "${name}" "$2" "$3" "$4" "$5" "$6" "$7" "$8" <<'PY' || rc=$?
# -*- coding: utf-8 -*-
import datetime
import hashlib
import json
import os
import sys

raw, name, host_ssh, backend, device, model_dir, git_head, service_mode, hardware_label = sys.argv[1:10]
env = os.environ


def _int(key, default=0):
    try:
        return int(env.get(key, default))
    except ValueError:
        return default


def _float(key, default=0.0):
    try:
        return float(env.get(key, default))
    except ValueError:
        return default


trace_path = os.path.join(raw, "e5_trace.jsonl")
data = open(trace_path, "rb").read()
trace_sha = hashlib.sha256(data).hexdigest()
matches_005 = None
ref005 = os.path.join(env.get("E5_META_ROOT", ""), "reports/005-e2-dispatch-comparison/raw/e2_trace.jsonl")
if os.path.isfile(ref005):
    matches_005 = hashlib.sha256(open(ref005, "rb").read()).hexdigest() == trace_sha

report_path = os.path.join(raw, "e5_single_bench_report.json")
diag = {}
ok = False
if os.path.isfile(report_path):
    rep = json.load(open(report_path, encoding="utf-8"))
    m = rep.get("metrics", {})
    diag = {
        "counts": m.get("counts", {}),
        "throughput": m.get("throughput", {}),
        "latency": m.get("latency", {}),
        "window_ms": m.get("window_ms"),
        "notes": m.get("notes", {}),
    }
    counts = m.get("counts", {})
    ok = counts.get("total") == _int("E5_META_NUM_REQUESTS") and counts.get("finished", 0) >= 1

meta = {
    "schema": "e5-single-meta-v0",
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": name,
    "host_ssh": host_ssh,
    "backend": backend,
    "device": device,
    "hardware_label": hardware_label,
    "model": "qwen2-0.5b",
    "model_dir": model_dir,
    "precision": "bf16 (weights loaded as bf16 via ModelWeights::from_dir keep_original_dtype=true; compute dtype bf16 per config torch_dtype)",
    "git_head": git_head,
    "service_mode": service_mode,
    "num_domains": 1,
    "dispatch_mode": "cp1",
    "scheduling_policy": "fcfs",
    "reserve_mb": _int("E5_META_RESERVE"),
    "ports": {
        "coord": _int("E5_META_COORD_PORT"),
        "w0": _int("E5_META_W0_PORT"),
        "http": _int("E5_META_HTTP_PORT"),
    },
    "trace": {
        "path": "raw/e5_trace.jsonl",
        "sha256": trace_sha,
        "bytes": len(data),
        "seed": _int("E5_META_TRACE_SEED"),
        "num_requests": _int("E5_META_NUM_REQUESTS"),
        "long_ratio": _float("E5_META_LONG_RATIO"),
        "short_prompt_min": _int("E5_META_SHORT_PROMPT_MIN"),
        "short_prompt_max": _int("E5_META_SHORT_PROMPT_MAX"),
        "long_prompt_min": _int("E5_META_LONG_PROMPT_MIN"),
        "long_prompt_max": _int("E5_META_LONG_PROMPT_MAX"),
        "short_output_min": _int("E5_META_SHORT_OUTPUT_MIN"),
        "short_output_max": _int("E5_META_SHORT_OUTPUT_MAX"),
        "long_output_min": _int("E5_META_LONG_OUTPUT_MIN"),
        "long_output_max": _int("E5_META_LONG_OUTPUT_MAX"),
        "arrival_rate_per_s": _float("E5_META_ARRIVAL_RATE"),
        "start_ms": _int("E5_META_START_MS"),
        "long_slo_ttft_ms": _int("E5_META_LONG_SLO_TTFT_MS"),
        "long_slo_tpot_ms": _int("E5_META_LONG_SLO_TPOT_MS"),
        "matches_005_default_trace": matches_005,
    },
    "artifacts": {
        "coord_trace": "raw/e5_single_coord_trace.jsonl",
        "coordinator_log": "raw/e5_single_coordinator.log",
        "worker0_log": "raw/e5_single_worker0.log",
        "drive_dir": "raw/e5_single_drive",
        "metrics": "raw/e5_single_metrics.json",
        "workers": "raw/e5_single_workers.json",
        "events": "raw/e5_single_events.jsonl",
        "bench_report_json": "raw/e5_single_bench_report.json",
        "bench_report_md": "raw/e5_single_bench_report.md",
    },
    "diag": diag,
    "complete": bool(ok),
}
out = os.path.join(raw, "e5_single_meta.json")
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, out)
print("wrote raw/e5_single_meta.json complete=%s goodput_per_s=%s" % (ok, diag.get("throughput", {}).get("goodput_per_s")))
sys.exit(0 if ok else 1)
PY
    if [ "${rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "incomplete_result" "bench report counts.total != ${NUM_REQUESTS} or no finished request"
        return 1
    fi
    return 0
}

stop_remote_single_service() {
    local ssh_target="$1" run_dir="$2"
    local kill_cmd="for f in ${run_dir}/coord.pid ${run_dir}/worker0.pid; do if [ -f \$f ]; then kill \$(cat \$f) 2>/dev/null || true; fi; done; sleep 2; for f in ${run_dir}/coord.pid ${run_dir}/worker0.pid; do if [ -f \$f ]; then kill -9 \$(cat \$f) 2>/dev/null || true; fi; done; true"
    remote_ssh "${ssh_target}" "${kill_cmd}" >/dev/null 2>&1 || true
    SINGLE_CLEANUP_SSH=""
    SINGLE_CLEANUP_RUN_DIR=""
}

try_single_remote_service() {
    local name="$1"
    local H_STATUS="" H_BACKEND="" H_SSH="" H_ADDR="" H_DEVICE="" H_MODEL="" H_BINARY="" H_GIT=""
    local assign=""
    if ! assign="$(load_audit_host "${RAW_DIR}/e5_backend_audit.json" "${name}")"; then
        record_single_attempt "${name}" "blocked" "not_in_audit" "host missing from raw/e5_backend_audit.json"
        return 1
    fi
    eval "${assign}"
    if [ "${H_STATUS}" != "restored" ]; then
        record_single_attempt "${name}" "blocked" "${H_STATUS}" "audit status not restored"
        return 1
    fi
    local repo="${H_BINARY%/rust/target/release/hcp-ringattn-rust}"

    echo "=== [single/${name}] git sync ${H_SSH}:${repo} via origin main ==="
    local sync_cmd="if ! git -C $(shell_quote "${repo}") diff --quiet || ! git -C $(shell_quote "${repo}") diff --cached --quiet; then echo DIRTY_TRACKED; exit 11; fi; git -C $(shell_quote "${repo}") fetch origin && git -C $(shell_quote "${repo}") checkout main && git -C $(shell_quote "${repo}") pull --ff-only origin main && git -C $(shell_quote "${repo}") rev-parse --short HEAD"
    local sync_rc=0 sync_out=""
    sync_out="$(remote_ssh "${H_SSH}" "${sync_cmd}" 2>&1)" || sync_rc=$?
    if [ "${sync_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "git_sync_failed" "exit ${sync_rc}: $(echo "${sync_out}" | tr '\n' ' ' | tail -c 200)"
        return 1
    fi
    local git_after=""
    git_after="$(echo "${sync_out}" | tail -1)"
    echo "  git head after sync: ${git_after}"

    echo "=== [single/${name}] cargo build --release --features tch-backend ==="
    local build_cmd="export LIBTORCH=\${LIBTORCH:-/home/stark/libtorch}; export LD_LIBRARY_PATH=\${LIBTORCH}/lib:\${LD_LIBRARY_PATH:-}; export PATH=\$HOME/.cargo/bin:\$PATH; cd $(shell_quote "${repo}/rust") && timeout 1500 cargo build --release --features tch-backend"
    local build_rc=0
    remote_ssh "${H_SSH}" "${build_cmd}" > "${RAW_DIR}/e5_single_build_${name}.log" 2>&1 || build_rc=$?
    if [ "${build_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "build_failed" "cargo build exit ${build_rc}; see raw/e5_single_build_${name}.log"
        tail -5 "${RAW_DIR}/e5_single_build_${name}.log" >&2 || true
        return 1
    fi
    echo "  build ok (log: raw/e5_single_build_${name}.log)"

    local run_dir="/tmp/e5_single_${name}"
    local remote_trace="${run_dir}/coord_trace.jsonl"
    local coord_log_remote="${run_dir}/coordinator.log"
    local worker_log_remote="${run_dir}/worker0.log"
    echo "=== [single/${name}] launching coordinator + worker (num-domains 1, cp1, fcfs, reserve=${RESERVE}) ==="
    local start_cmd="set -e; rm -rf ${run_dir}; mkdir -p ${run_dir}; cd $(shell_quote "${repo}"); export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-}; nohup ./rust/target/release/hcp-ringattn-rust --distributed-role coordinator --model-dir $(shell_quote "${H_MODEL}") --num-domains 1 --listen-addr 127.0.0.1:${COORD_PORT} --http-addr 0.0.0.0:${HTTP_PORT} --activation-reserve-mb ${RESERVE} --trace-jsonl ${remote_trace} --dispatch-mode cp1 --scheduling-policy fcfs > ${coord_log_remote} 2>&1 < /dev/null & echo \$! > ${run_dir}/coord.pid; sleep 1; nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 0 --model-dir $(shell_quote "${H_MODEL}") --listen-addr 127.0.0.1:${W0_PORT} --next-peer-addr 127.0.0.1:${W0_PORT} --coordinator-addr 127.0.0.1:${COORD_PORT} --num-domains 1 > ${worker_log_remote} 2>&1 < /dev/null & echo \$! > ${run_dir}/worker0.pid; sleep 2; cat ${run_dir}/coord.pid ${run_dir}/worker0.pid"
    local start_rc=0 start_out=""
    start_out="$(remote_ssh "${H_SSH}" "${start_cmd}" 2>&1)" || start_rc=$?
    if [ "${start_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "start_failed" "exit ${start_rc}: $(echo "${start_out}" | tr '\n' ' ' | tail -c 200)"
        return 1
    fi
    SINGLE_CLEANUP_SSH="${H_SSH}"
    SINGLE_CLEANUP_RUN_DIR="${run_dir}"

    local base_url="http://${H_ADDR}:${HTTP_PORT}"
    echo "=== [single/${name}] waiting for HTTP ${base_url}/health ==="
    local ready=0
    for _ in $(seq 1 150); do
        if curl -s --max-time 3 "${base_url}/health" > "${RAW_DIR}/e5_single_health_before.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [ "${ready}" != 1 ]; then
        echo "ERROR: HTTP API not ready on ${name}" >&2
        remote_ssh "${H_SSH}" "tail -20 ${coord_log_remote}; tail -20 ${worker_log_remote}; true" >&2 2>/dev/null || true
        stop_remote_single_service "${H_SSH}" "${run_dir}"
        record_single_attempt "${name}" "blocked" "service_not_ready" "health endpoint not reachable at ${base_url} within 300s"
        return 1
    fi
    echo "  health: $(cat "${RAW_DIR}/e5_single_health_before.json")"
    curl -s --max-time 10 "${base_url}/workers" > "${RAW_DIR}/e5_single_workers_before.json" || true

    local drive_rc=0
    drive_single_trace "${base_url}" || drive_rc=$?
    stop_remote_single_service "${H_SSH}" "${run_dir}"
    fetch_remote_file "${H_SSH}" "${remote_trace}" "${RAW_DIR}/e5_single_coord_trace.jsonl"
    fetch_remote_file "${H_SSH}" "${coord_log_remote}" "${RAW_DIR}/e5_single_coordinator.log"
    fetch_remote_file "${H_SSH}" "${worker_log_remote}" "${RAW_DIR}/e5_single_worker0.log"
    if [ "${drive_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "drive_failed" "drive exit ${drive_rc}; see raw/e5_single_drive.log"
        return 1
    fi
    local hw_label="${name}-cuda:0 (${H_DEVICE})"
    finalize_single_result "${name}" "${H_SSH}" "${H_BACKEND}" "${H_DEVICE}" "${H_MODEL}" "${git_after}" "remote-coordinator+worker" "${hw_label}"
}

stop_laptop_fallback_service() {
    local ssh_target="$1"
    if [ -n "${LAPTOP_COORD_PID}" ]; then
        kill "${LAPTOP_COORD_PID}" 2>/dev/null || true
        wait "${LAPTOP_COORD_PID}" 2>/dev/null || true
        LAPTOP_COORD_PID=""
    fi
    if [ -n "${ssh_target}" ]; then
        remote_ssh "${ssh_target}" "if [ -f /tmp/e5_single_worker0.pid ]; then kill \$(cat /tmp/e5_single_worker0.pid) 2>/dev/null || true; sleep 1; if [ -f /tmp/e5_single_worker0.pid ]; then kill -9 \$(cat /tmp/e5_single_worker0.pid) 2>/dev/null || true; fi; fi; true" >/dev/null 2>&1 || true
    fi
    SINGLE_CLEANUP_LAPTOP_SSH=""
    SINGLE_CLEANUP_LOCAL_PID=""
    sleep 1
}

try_single_laptop() {
    local name="laptop"
    local H_STATUS="" H_BACKEND="" H_SSH="" H_ADDR="" H_DEVICE="" H_MODEL="" H_BINARY="" H_GIT=""
    local assign=""
    if ! assign="$(load_audit_host "${RAW_DIR}/e5_backend_audit.json" "${name}")"; then
        record_single_attempt "${name}" "blocked" "not_in_audit" "host missing from raw/e5_backend_audit.json"
        return 1
    fi
    eval "${assign}"
    if [ "${H_STATUS}" != "restored" ]; then
        record_single_attempt "${name}" "blocked" "${H_STATUS}" "audit status not restored"
        return 1
    fi
    local snap_repo="/tmp/hcp-m0.3-src"
    local snap_bin="${snap_repo}/rust/target/release/hcp-ringattn-rust"
    echo "=== [single/laptop] fallback: checking 005-era snapshot worker binary ${snap_bin} ==="
    local snap_rc=0
    remote_ssh "${H_SSH}" "test -x $(shell_quote "${snap_bin}")" >/dev/null 2>&1 || snap_rc=$?
    if [ "${snap_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "snapshot_binary_missing" "${snap_bin} not executable on laptop"
        return 1
    fi
    echo "=== [single/laptop] launching local Mac coordinator (MPS, num-domains 1) + laptop worker (domain 0) ==="
    rm -f "${RAW_DIR}/e5_single_coord_trace.jsonl" "${RAW_DIR}/e5_single_coordinator.log" "${RAW_DIR}/e5_single_worker0.log"
    DYLD_LIBRARY_PATH="/Users/stark_sim/libtorch/lib:${DYLD_LIBRARY_PATH:-}" \
    HCP_TCH_DEVICE=mps \
    "${BINARY}" --distributed-role coordinator \
        --model-dir "${MODEL_DIR}" \
        --num-domains 1 \
        --listen-addr "0.0.0.0:${COORD_PORT}" \
        --http-addr "0.0.0.0:${HTTP_PORT}" \
        --activation-reserve-mb "${RESERVE}" \
        --trace-jsonl "${RAW_DIR}/e5_single_coord_trace.jsonl" \
        --dispatch-mode cp1 --scheduling-policy fcfs \
        > "${RAW_DIR}/e5_single_coordinator.log" 2>&1 &
    LAPTOP_COORD_PID=$!
    SINGLE_CLEANUP_LOCAL_PID="${LAPTOP_COORD_PID}"
    sleep 2
    # Single-domain worker self-rings (dial + accept on its own listen port,
    # same as the white path's 127.0.0.1 next-peer) and only dials the Mac
    # coordinator at ${MAC_ADDR}:${COORD_PORT}. Statements use ';' so that
    # '&' backgrounds only the nohup worker, never the cd/export chain.
    local worker_cmd="set -e; cd ${snap_repo}; export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-}; rm -f /tmp/e5_single_worker0.pid; nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 0 --model-dir $(shell_quote "${H_MODEL}") --listen-addr 0.0.0.0:${W0_PORT} --next-peer-addr 127.0.0.1:${W0_PORT} --coordinator-addr ${MAC_ADDR}:${COORD_PORT} --num-domains 1 > /tmp/e5_single_worker0.log 2>&1 < /dev/null & echo \$! > /tmp/e5_single_worker0.pid; sleep 1; cat /tmp/e5_single_worker0.pid"
    local worker_rc=0 worker_pid=""
    worker_pid="$(remote_ssh "${H_SSH}" "${worker_cmd}" 2>&1)" || worker_rc=$?
    if [ "${worker_rc}" != 0 ]; then
        stop_laptop_fallback_service ""
        record_single_attempt "${name}" "blocked" "start_failed" "laptop worker exit ${worker_rc}: $(echo "${worker_pid}" | tr '\n' ' ' | tail -c 160)"
        return 1
    fi
    SINGLE_CLEANUP_LAPTOP_SSH="${H_SSH}"
    echo "  laptop worker pid: ${worker_pid}"

    local base_url="http://127.0.0.1:${HTTP_PORT}"
    echo "=== [single/laptop] waiting for HTTP ${base_url}/health ==="
    local ready=0
    for _ in $(seq 1 150); do
        if curl -s --max-time 3 "${base_url}/health" > "${RAW_DIR}/e5_single_health_before.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [ "${ready}" != 1 ]; then
        echo "ERROR: HTTP API not ready on laptop fallback" >&2
        stop_laptop_fallback_service "${H_SSH}"
        record_single_attempt "${name}" "blocked" "service_not_ready" "health endpoint not reachable at ${base_url} within 300s"
        return 1
    fi
    echo "  health: $(cat "${RAW_DIR}/e5_single_health_before.json")"
    curl -s --max-time 10 "${base_url}/workers" > "${RAW_DIR}/e5_single_workers_before.json" || true

    local drive_rc=0
    drive_single_trace "${base_url}" || drive_rc=$?
    stop_laptop_fallback_service "${H_SSH}"
    fetch_remote_file "${H_SSH}" "/tmp/e5_single_worker0.log" "${RAW_DIR}/e5_single_worker0.log"
    if [ "${drive_rc}" != 0 ]; then
        record_single_attempt "${name}" "blocked" "drive_failed" "drive exit ${drive_rc}; see raw/e5_single_drive.log"
        return 1
    fi
    local hw_label="laptop-cuda:0 (${H_DEVICE})"
    finalize_single_result "${name}" "${H_SSH}" "cuda" "${H_DEVICE}" "${H_MODEL}" "snapshot:${snap_repo}" "local-mac-coordinator+laptop-worker" "${hw_label}"
}

run_single() {
    echo "=== E5 single-domain baseline: strongest single GPU (FR-902) ==="
    if [ ! -f "${RAW_DIR}/e5_backend_audit.json" ]; then
        run_audit
    fi
    ensure_e5_trace
    ensure_e5_prompts
    rm -f "${RAW_DIR}/e5_single_attempts.jsonl" "${RAW_DIR}/e5_single_blocked.json"
    local cand
    for cand in ${E5_SINGLE_CANDIDATES}; do
        case "${cand}" in
            white)
                if try_single_remote_service "white"; then
                    echo "=== E5 single baseline OK on white (RTX 4090) ==="
                    return 0
                fi
                ;;
            laptop)
                if try_single_laptop; then
                    echo "=== E5 single baseline OK on laptop (RTX 4060, fallback) ==="
                    return 0
                fi
                ;;
            *)
                record_single_attempt "${cand}" "blocked" "unknown_candidate" "not a supported single-host candidate"
                ;;
        esac
    done
    "${PYTHON_BIN}" - "${RAW_DIR}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import os
import sys

raw = sys.argv[1]
attempts = []
path = os.path.join(raw, "e5_single_attempts.jsonl")
if os.path.isfile(path):
    with open(path, "r", encoding="utf-8") as fh:
        attempts = [json.loads(line) for line in fh if line.strip()]
doc = {
    "schema": "e5-single-blocked-v0",
    "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "attempts": attempts,
    "note": "no candidate produced a complete single-domain baseline; see attempts",
}
out = os.path.join(raw, "e5_single_blocked.json")
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, out)
print("wrote raw/e5_single_blocked.json attempts=%d" % len(attempts))
PY
    echo "=== E5 single baseline BLOCKED (see raw/e5_single_blocked.json) ==="
    return 0
}

# ---------------------------------------------------------------------------
# FR-903: homogeneous multi-GPU TP attempt (sd-1/sd-2/a100-4x) + archive edge
# ---------------------------------------------------------------------------
E5_HOMOG_HOSTS="${E5_HOMOG_HOSTS:-sd-1 sd-2 a100-4x}"
E5_HOMOG_ARCHIVE_DOC="docs/A100_VALIDATION_REPORT.md"

record_homog_attempt() {
    local host="$1" status="$2" reason="$3" detail="$4"
    "${PYTHON_BIN}" - "${RAW_DIR}" "${host}" "${status}" "${reason}" "${detail}" <<'PY'
import datetime
import json
import os
import sys

raw, host, status, reason, detail = sys.argv[1:6]
path = os.path.join(raw, "e5_homog_attempts.jsonl")
row = {
    "host": host,
    "status": status,
    "reason": reason,
    "detail": detail,
    "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
print("attempt[%s]: %s %s (%s)" % (host, status, reason, detail[:160]))
PY
}

drive_homog_trace() {
    local base_url="$1"
    rm -rf "${RAW_DIR}/e5_homog_drive"
    echo "=== Driving trace against ${base_url} (timeout=${DRIVE_TIMEOUT_S}s, max_wall=${DRIVE_MAX_WALL_S}s) ==="
    local pipe_rc=0
    ( "${PYTHON_BIN}" -m experiments.bench.cli drive \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --base-url "${base_url}" \
        --prompt-dir "${RAW_DIR}/prompts" \
        --out-dir "${RAW_DIR}/e5_homog_drive" \
        --timeout-s "${DRIVE_TIMEOUT_S}" \
        --max-wall-s "${DRIVE_MAX_WALL_S}" 2>&1 | tee "${RAW_DIR}/e5_homog_drive.log" ) || pipe_rc=$?
    curl -s --max-time 10 "${base_url}/metrics" > "${RAW_DIR}/e5_homog_metrics.json" || true
    curl -s --max-time 10 "${base_url}/workers" > "${RAW_DIR}/e5_homog_workers.json" || true
    return "${pipe_rc}"
}

stop_remote_homog_service() {
    local ssh_target="$1" run_dir="$2"
    local kill_cmd="for f in ${run_dir}/coord.pid ${run_dir}/worker0.pid ${run_dir}/worker1.pid; do if [ -f \$f ]; then kill \$(cat \$f) 2>/dev/null || true; fi; done; sleep 2; for f in ${run_dir}/coord.pid ${run_dir}/worker0.pid ${run_dir}/worker1.pid; do if [ -f \$f ]; then kill -9 \$(cat \$f) 2>/dev/null || true; fi; done; true"
    remote_ssh "${ssh_target}" "${kill_cmd}" >/dev/null 2>&1 || true
    SINGLE_CLEANUP_SSH=""
    SINGLE_CLEANUP_RUN_DIR=""
}

finalize_homog_result() {
    # $1 name $2 host_ssh $3 backend $4 device $5 model_dir $6 git_head
    local name="$1"
    echo "=== [homog/${name}] runtime-events + aggregate ==="
    local rc=0
    "${PYTHON_BIN}" -m experiments.bench.cli runtime-events \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --coord-trace "${RAW_DIR}/e5_homog_coord_trace.jsonl" \
        --map "${RAW_DIR}/e5_homog_drive/request_map.jsonl" \
        --out "${RAW_DIR}/e5_homog_events.jsonl" 2>&1 | tee "${RAW_DIR}/e5_homog_runtime_events.log" || rc=$?
    if [ "${rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "runtime_events_failed" "runtime-events exit ${rc}"
        return 1
    fi
    local hw_label="${name}-cuda:0+cuda:1 ($4)"
    rc=0
    ( "${PYTHON_BIN}" -m experiments.bench.cli aggregate \
        --trace "${RAW_DIR}/e5_trace.jsonl" \
        --events "${RAW_DIR}/e5_homog_events.jsonl" \
        --out-json "${RAW_DIR}/e5_homog_bench_report.json" \
        --out-md "${RAW_DIR}/e5_homog_bench_report.md" \
        --model qwen2-0.5b \
        --hardware "${hw_label}" \
        --data-source runtime:coordinator-trace \
        --meta "arm=homog" \
        --meta "param.dispatch_mode=ring" \
        --meta "param.seed=${TRACE_SEED}" \
        --meta "param.num_domains=2" \
        --meta "param.reserve_mb=${RESERVE}" \
        --meta "param.precision=bf16" \
        --meta "host=${name}" \
        --meta "device=$4" > "${RAW_DIR}/e5_homog_aggregate.log" 2>&1 ) || rc=$?
    if [ "${rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "aggregate_failed" "aggregate exit ${rc}"
        return 1
    fi
    rc=0
    E5_META_ROOT="${REPO_ROOT}" \
    E5_META_NUM_REQUESTS="${NUM_REQUESTS}" \
    E5_META_TRACE_SEED="${TRACE_SEED}" \
    E5_META_RESERVE="${RESERVE}" \
    "${PYTHON_BIN}" - "${RAW_DIR}" "${name}" "$2" "$3" "$4" "$5" "$6" "${hw_label}" <<'PY' || rc=$?
# -*- coding: utf-8 -*-
import datetime
import hashlib
import json
import os
import sys

raw, name, host_ssh, backend, device, model_dir, git_head, hw_label = sys.argv[1:9]
env = os.environ

try:
    want = int(env.get("E5_META_NUM_REQUESTS", "0") or 0)
except ValueError:
    want = 0

trace_path = os.path.join(raw, "e5_trace.jsonl")
data = open(trace_path, "rb").read()
trace_sha = hashlib.sha256(data).hexdigest()
matches_005 = None
ref005 = os.path.join(env.get("E5_META_ROOT", ""), "reports/005-e2-dispatch-comparison/raw/e2_trace.jsonl")
if os.path.isfile(ref005):
    matches_005 = hashlib.sha256(open(ref005, "rb").read()).hexdigest() == trace_sha

report_path = os.path.join(raw, "e5_homog_bench_report.json")
diag = {}
ok = False
if os.path.isfile(report_path):
    rep = json.load(open(report_path, encoding="utf-8"))
    m = rep.get("metrics", {})
    diag = {
        "counts": m.get("counts", {}),
        "throughput": m.get("throughput", {}),
        "latency": m.get("latency", {}),
        "window_ms": m.get("window_ms"),
        "notes": m.get("notes", {}),
    }
    counts = m.get("counts", {})
    ok = counts.get("total") == want and counts.get("finished", 0) >= 1

meta = {
    "schema": "e5-homog-meta-v0",
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": name,
    "host_ssh": host_ssh,
    "backend": backend,
    "device": device,
    "hardware_label": hw_label,
    "model": "qwen2-0.5b",
    "model_dir": model_dir,
    "precision": "bf16 (weights loaded as bf16 via ModelWeights::from_dir keep_original_dtype=true; compute dtype bf16 per config torch_dtype)",
    "git_head": git_head,
    "service_mode": "remote-coordinator+2workers(ring)",
    "num_domains": 2,
    "dispatch_mode": "ring",
    "scheduling_policy": "fcfs",
    "reserve_mb": int(env.get("E5_META_RESERVE", "0") or 0),
    "trace": {
        "path": "raw/e5_trace.jsonl",
        "sha256": trace_sha,
        "bytes": len(data),
        "seed": int(env.get("E5_META_TRACE_SEED", "0") or 0),
        "matches_005_default_trace": matches_005,
    },
    "artifacts": {
        "coord_trace": "raw/e5_homog_coord_trace.jsonl",
        "coordinator_log": "raw/e5_homog_coordinator.log",
        "worker0_log": "raw/e5_homog_worker0.log",
        "worker1_log": "raw/e5_homog_worker1.log",
        "drive_dir": "raw/e5_homog_drive",
        "metrics": "raw/e5_homog_metrics.json",
        "workers": "raw/e5_homog_workers.json",
        "events": "raw/e5_homog_events.jsonl",
        "bench_report_json": "raw/e5_homog_bench_report.json",
        "bench_report_md": "raw/e5_homog_bench_report.md",
    },
    "diag": diag,
    "complete": bool(ok),
}
out = os.path.join(raw, "e5_homog_meta.json")
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, out)
print("wrote raw/e5_homog_meta.json complete=%s goodput_per_s=%s" % (ok, diag.get("throughput", {}).get("goodput_per_s")))
sys.exit(0 if ok else 1)
PY
    if [ "${rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "incomplete_result" "bench report counts.total != ${NUM_REQUESTS} or no finished request"
        return 1
    fi
    return 0
}

try_homog_remote_host() {
    local name="$1"
    local H_STATUS="" H_BACKEND="" H_SSH="" H_ADDR="" H_DEVICE="" H_MODEL="" H_BINARY="" H_GIT="" H_MODEL_0_5B="" H_ERROR=""
    local assign=""
    if ! assign="$(load_audit_host "${RAW_DIR}/e5_backend_audit.json" "${name}")"; then
        record_homog_attempt "${name}" "blocked" "not_in_audit" "host missing from raw/e5_backend_audit.json"
        return 1
    fi
    eval "${assign}"
    if [ "${H_STATUS}" != "restored" ]; then
        local reason="${H_STATUS#blocked:}"
        if [ "${reason}" = "${H_STATUS}" ]; then
            reason="not_restored"
        fi
        record_homog_attempt "${name}" "blocked" "${reason}" "audit status=${H_STATUS}; error=${H_ERROR}; model_0_5b=${H_MODEL_0_5B}; model_dir=${H_MODEL}"
        return 1
    fi
    if [ "${H_MODEL_0_5B}" != "true" ]; then
        record_homog_attempt "${name}" "blocked" "model_mismatch" "audit model_dir=${H_MODEL} is not Qwen2-0.5B; 7B is archive-only and never an E5 perf result"
        return 1
    fi
    local repo="${H_BINARY%/rust/target/release/hcp-ringattn-rust}"

    echo "=== [homog/${name}] git sync ${H_SSH}:${repo} via origin main ==="
    local sync_cmd="if ! git -C $(shell_quote "${repo}") diff --quiet || ! git -C $(shell_quote "${repo}") diff --cached --quiet; then echo DIRTY_TRACKED; exit 11; fi; git -C $(shell_quote "${repo}") fetch origin && git -C $(shell_quote "${repo}") checkout main && git -C $(shell_quote "${repo}") pull --ff-only origin main && git -C $(shell_quote "${repo}") rev-parse --short HEAD"
    local sync_rc=0 sync_out=""
    sync_out="$(remote_ssh "${H_SSH}" "${sync_cmd}" 2>&1)" || sync_rc=$?
    if [ "${sync_rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "git_sync_failed" "exit ${sync_rc}: $(echo "${sync_out}" | tr '\n' ' ' | tail -c 200)"
        return 1
    fi
    local git_after=""
    git_after="$(echo "${sync_out}" | tail -1)"
    echo "  git head after sync: ${git_after}"

    echo "=== [homog/${name}] cargo build --release --features tch-backend ==="
    local build_cmd="export LIBTORCH=\${LIBTORCH:-/home/stark/libtorch}; export LD_LIBRARY_PATH=\${LIBTORCH}/lib:\${LD_LIBRARY_PATH:-}; export PATH=\$HOME/.cargo/bin:\$PATH; cd $(shell_quote "${repo}/rust") && timeout 1500 cargo build --release --features tch-backend"
    local build_rc=0
    remote_ssh "${H_SSH}" "${build_cmd}" > "${RAW_DIR}/e5_homog_build_${name}.log" 2>&1 || build_rc=$?
    if [ "${build_rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "build_failed" "cargo build exit ${build_rc}; see raw/e5_homog_build_${name}.log"
        return 1
    fi
    echo "  build ok (log: raw/e5_homog_build_${name}.log)"

    local run_dir="/tmp/e5_homog_${name}"
    echo "=== [homog/${name}] launching coordinator + 2 workers (num-domains 2, ring, fcfs, reserve=${RESERVE}) ==="
    local start_cmd="set -e; rm -rf ${run_dir}; mkdir -p ${run_dir}; cd $(shell_quote "${repo}"); export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-}; nohup ./rust/target/release/hcp-ringattn-rust --distributed-role coordinator --model-dir $(shell_quote "${H_MODEL}") --num-domains 2 --listen-addr 127.0.0.1:${COORD_PORT} --http-addr 0.0.0.0:${HTTP_PORT} --activation-reserve-mb ${RESERVE} --trace-jsonl ${run_dir}/coord_trace.jsonl --dispatch-mode ring --scheduling-policy fcfs > ${run_dir}/coordinator.log 2>&1 < /dev/null & echo \$! > ${run_dir}/coord.pid; sleep 1; HCP_TCH_DEVICE=cuda:0 nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 0 --model-dir $(shell_quote "${H_MODEL}") --listen-addr 127.0.0.1:${W0_PORT} --next-peer-addr 127.0.0.1:${W1_PORT} --coordinator-addr 127.0.0.1:${COORD_PORT} --num-domains 2 > ${run_dir}/worker0.log 2>&1 < /dev/null & echo \$! > ${run_dir}/worker0.pid; sleep 1; HCP_TCH_DEVICE=cuda:1 nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 1 --model-dir $(shell_quote "${H_MODEL}") --listen-addr 127.0.0.1:${W1_PORT} --next-peer-addr 127.0.0.1:${W0_PORT} --coordinator-addr 127.0.0.1:${COORD_PORT} --num-domains 2 > ${run_dir}/worker1.log 2>&1 < /dev/null & echo \$! > ${run_dir}/worker1.pid; sleep 2; cat ${run_dir}/coord.pid ${run_dir}/worker0.pid ${run_dir}/worker1.pid"
    local start_rc=0 start_out=""
    start_out="$(remote_ssh "${H_SSH}" "${start_cmd}" 2>&1)" || start_rc=$?
    if [ "${start_rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "start_failed" "exit ${start_rc}: $(echo "${start_out}" | tr '\n' ' ' | tail -c 200)"
        return 1
    fi
    SINGLE_CLEANUP_SSH="${H_SSH}"
    SINGLE_CLEANUP_RUN_DIR="${run_dir}"

    local base_url="http://${H_ADDR}:${HTTP_PORT}"
    echo "=== [homog/${name}] waiting for HTTP ${base_url}/health ==="
    local ready=0
    for _ in $(seq 1 150); do
        if curl -s --max-time 3 "${base_url}/health" > "${RAW_DIR}/e5_homog_health_before.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [ "${ready}" != 1 ]; then
        echo "ERROR: HTTP API not ready on ${name} (homog)" >&2
        remote_ssh "${H_SSH}" "tail -20 ${run_dir}/coordinator.log; tail -20 ${run_dir}/worker0.log; tail -20 ${run_dir}/worker1.log; true" >&2 2>/dev/null || true
        stop_remote_homog_service "${H_SSH}" "${run_dir}"
        record_homog_attempt "${name}" "blocked" "service_not_ready" "health endpoint not reachable at ${base_url} within 300s"
        return 1
    fi
    echo "  health: $(cat "${RAW_DIR}/e5_homog_health_before.json")"
    curl -s --max-time 10 "${base_url}/workers" > "${RAW_DIR}/e5_homog_workers_before.json" || true

    local drive_rc=0
    drive_homog_trace "${base_url}" || drive_rc=$?
    stop_remote_homog_service "${H_SSH}" "${run_dir}"
    fetch_remote_file "${H_SSH}" "${run_dir}/coord_trace.jsonl" "${RAW_DIR}/e5_homog_coord_trace.jsonl"
    fetch_remote_file "${H_SSH}" "${run_dir}/coordinator.log" "${RAW_DIR}/e5_homog_coordinator.log"
    fetch_remote_file "${H_SSH}" "${run_dir}/worker0.log" "${RAW_DIR}/e5_homog_worker0.log"
    fetch_remote_file "${H_SSH}" "${run_dir}/worker1.log" "${RAW_DIR}/e5_homog_worker1.log"
    if [ "${drive_rc}" != 0 ]; then
        record_homog_attempt "${name}" "blocked" "drive_failed" "drive exit ${drive_rc}; see raw/e5_homog_drive.log"
        return 1
    fi
    finalize_homog_result "${name}" "${H_SSH}" "${H_BACKEND}" "${H_DEVICE}" "${H_MODEL}" "${git_after}"
}

run_homog() {
    echo "=== E5 homogeneous multi-GPU TP attempt (FR-903) ==="
    if [ ! -f "${RAW_DIR}/e5_backend_audit.json" ]; then
        run_audit
    fi
    ensure_e5_trace
    ensure_e5_prompts
    rm -f "${RAW_DIR}/e5_homog_attempts.jsonl" "${RAW_DIR}/e5_homog_blocked.json"
    local cand
    for cand in ${E5_HOMOG_HOSTS}; do
        if try_homog_remote_host "${cand}"; then
            echo "=== E5 homog OK on ${cand} (2-domain ring) ==="
            return 0
        fi
    done
    "${PYTHON_BIN}" - "${RAW_DIR}" "${E5_HOMOG_HOSTS}" "${E5_HOMOG_ARCHIVE_DOC}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import os
import sys

raw, hosts, archive_doc = sys.argv[1:4]
attempts = []
path = os.path.join(raw, "e5_homog_attempts.jsonl")
if os.path.isfile(path):
    with open(path, "r", encoding="utf-8") as fh:
        attempts = [json.loads(line) for line in fh if line.strip()]
doc = {
    "schema": "e5-homog-blocked-v0",
    "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "hosts_checked": hosts.split(),
    "attempts": attempts,
    "archived_reference": archive_doc,
    "archived_note": "docs/A100_VALIDATION_REPORT.md records the 2026-06-13 A100 4x 7B single-node and 4-domain ring validation; it is homogeneous multi-GPU feasibility evidence only, NOT an E5 performance result (different model: 7B vs E5 Qwen2-0.5B).",
    "note": "no homogeneous multi-GPU host was restored and eligible; see attempts; not retried",
}
out = os.path.join(raw, "e5_homog_blocked.json")
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
os.replace(tmp, out)
print("wrote raw/e5_homog_blocked.json attempts=%d" % len(attempts))
PY
    echo "=== E5 homog BLOCKED (see raw/e5_homog_blocked.json) ==="
    return 0
}

case "${PHASE}" in
    audit)
        run_audit
        ;;
    smoke)
        run_smoke
        ;;
    single)
        run_single
        ;;
    homog)
        run_homog
        ;;
    all)
        run_audit
        run_smoke
        ;;
    *)
        echo "usage: PHASE=audit|smoke|single|homog|all bash scripts/run_e5_homogeneous_baseline.sh" >&2
        echo "  (analyze phase and full 'all' wiring are added in S9-4)" >&2
        exit 2
        ;;
esac

echo "=== E5 phase ${PHASE} done (raw: ${RAW_DIR}) ==="
