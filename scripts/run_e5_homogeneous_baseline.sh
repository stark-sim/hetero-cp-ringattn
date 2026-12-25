#!/bin/bash
# 009 FR-901..FR-904: E5 homogeneous baseline + 3/4 backend audit
#
# Phases:
#   PHASE=audit     read-only probe of the 4 backends (MPS local + ssh CUDA/HIP hosts
#                   + NPU archived) -> raw/e5_backend_audit.json (schema e5-audit-v0)
#   PHASE=smoke     minimal inference smoke on restored ssh CUDA/HIP hosts; updates
#                   the audit JSON (smoke_ok / blocked:smoke_failed, no retries)
#   PHASE=all       audit -> smoke (S9-1 scope; single/homog/analyze added later)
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

case "${PHASE}" in
    audit)
        run_audit
        ;;
    smoke)
        run_smoke
        ;;
    all)
        run_audit
        run_smoke
        ;;
    *)
        echo "usage: PHASE=audit|smoke|all bash scripts/run_e5_homogeneous_baseline.sh" >&2
        echo "  (single/homog/analyze phases are added in later tasks S9-2..S9-4)" >&2
        exit 2
        ;;
esac

echo "=== E5 phase ${PHASE} done (raw: ${RAW_DIR}) ==="
