#!/usr/bin/env bash
# 013 capacity-calibration: device/link profile, end-to-end timing correction,
# five-element capacity ledger, real-machine probe ladder (E8 first batch) and
# three sample classes.
#
# Phases:
#   PHASE=profile   collect device + link raw from 4 reachable hosts (Mac MPS,
#                   white RTX 4090 CUDA, pearl RX 9060 XT ROCm, laptop RTX 4060)
#                   -> raw/profile/*, raw/device_profile.json, raw/link_profile.json
#   PHASE=timing    re-decompose E2 raw (005 ring/cp1/adaptive) into client-perceived
#                   TTFT / pre-enqueue wait / queue / prefill / decode / service
#                   -> raw/timing/<arm>.{json,md}, raw/e2_timing_correction.{json,md}
#   PHASE=ledger    five-element ledger + single/even/capacity-aware/safe-reject
#                   strategy comparison + admission prediction error from 004/005/008
#                   and probe logs -> raw/capacity_ledger.{json,md}, raw/admission_errors.json
#   PHASE=probe     real-machine ladder (max_tokens=1, fail-stop, no retries):
#                   P1 white single-domain Qwen2-0.5B-1M [512,4096,32768] (+512 repeat)
#                   P2 white single-domain Qwen2.5-3B-Instruct [512,32769 expected fail]
#                   P3 (conditional) white+pearl two-domain 0.5B-1M cp1 vs ring [512,4096]
#                   -> raw/probe/<name>/*, raw/probe/probe_results.json
#   PHASE=analyze   classify samples + generate reports/013-capacity-calibration/
#                   {summary.md,cmd.txt} from raw
#   PHASE=all       profile -> probe (unless SKIP_PROBE=1) -> profile refresh (fold in
#                   probe-measured raw capacities) -> timing -> ledger -> analyze
#
# Env: SKIP_PROBE=1 (reuse existing probe raw), RUN_PROBE=all|white|p1|p2|p3 (default all;
#      white=P1+P2, p1/p2/p3 run one group only), P1_LENGTHS / P2_LENGTHS / P3_LENGTHS, RESERVE (1536),
#      COORD_PORT/W0_PORT/W1_PORT/HTTP_PORT (30010-30012/18193), LINK_PIPE_MB=4.
#
# Honest scope notes (docs/specs/013-capacity-calibration/spec.md S4):
#   * Zero Rust changes; no bench suites/datasets installed (model-level only).
#   * Unreachable host/model/phase -> recorded blocked; script never invents data.
#   * Raw outputs live in reports/013-capacity-calibration/raw/ (git-ignored? kept
#     local per repo convention); committed artifacts are summary.md + cmd.txt.
#   * Mechanism-validation (artificially reduced budget) is not executed here.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-013-capacity-calibration}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
PROFILE_DIR="${RAW_DIR}/profile"
PROBE_DIR="${RAW_DIR}/probe"
TIMING_DIR="${RAW_DIR}/timing"
mkdir -p "${RAW_DIR}" "${PROFILE_DIR}" "${PROBE_DIR}" "${TIMING_DIR}"

PHASE="${PHASE:-all}"
SKIP_PROBE="${SKIP_PROBE:-0}"
RUN_PROBE="${RUN_PROBE:-all}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Port block for 013 (disjoint from 004 29610-29642/18180-18183,
# 005 29710-29712/18190, 008 29810-29812/18191, 009 29910-29912/18192)
COORD_PORT="${COORD_PORT:-30010}"
W0_PORT="${W0_PORT:-30011}"
W1_PORT="${W1_PORT:-30012}"
HTTP_PORT="${HTTP_PORT:-18193}"
RESERVE="${RESERVE:-1536}"

# Hosts (no secrets; ssh aliases/addresses from ~/.agents/inventory.yaml)
WHITE_SSH="${WHITE_SSH:-white}"
WHITE_ADDR="${WHITE_ADDR:-100.118.253.68}"
PEARL_SSH="${PEARL_SSH:-pearl}"
PEARL_ADDR="${PEARL_ADDR:-100.111.242.55}"
LAPTOP_SSH="${LAPTOP_SSH:-stark@100.96.154.1}"
LAPTOP_ADDR="${LAPTOP_ADDR:-100.96.154.1}"
WHITE_REPO="${WHITE_REPO:-/home/stark/hetero-cp-ringattn}"
PEARL_REPO="${PEARL_REPO:-/home/stark/hetero-cp-ringattn}"

MAC_MODEL_DIR="${MAC_MODEL_DIR:-/Users/stark_sim/models/qwen2-0.5b}"
WHITE_050="${WHITE_050:-/home/stark/models/Qwen2-0.5B}"
WHITE_05_1M="${WHITE_05_1M:-/home/stark/models/Qwen2-0.5B-1M}"
WHITE_3B="${WHITE_3B:-/home/stark/models/Qwen2.5-3B-Instruct}"
PEARL_05_1M="${PEARL_05_1M:-/home/stark/models/Qwen2-0.5B-1M}"
LAPTOP_MODELS_DIR="${LAPTOP_MODELS_DIR:-/home/stark/models}"

LINK_PIPE_MB="${LINK_PIPE_MB:-4}"
LINK_PIPE_TIMEOUT_S="${LINK_PIPE_TIMEOUT_S:-90}"

P1_LENGTHS="${P1_LENGTHS:-512 4096 32768}"
P2_LENGTHS="${P2_LENGTHS:-512 32769}"
P3_LENGTHS="${P3_LENGTHS:-512 4096}"
PROBE_TIMEOUT_512="${PROBE_TIMEOUT_512:-300}"
PROBE_TIMEOUT_4096="${PROBE_TIMEOUT_4096:-600}"
PROBE_TIMEOUT_32768="${PROBE_TIMEOUT_32768:-900}"
PROBE_TIMEOUT_32769="${PROBE_TIMEOUT_32769:-180}"

E2_RAW_DIR="${REPO_ROOT}/reports/005-e2-dispatch-comparison/raw"
E3_RAW_DIR="${REPO_ROOT}/reports/008-e3-capacity-scan/raw"
E5_RAW_DIR="${REPO_ROOT}/reports/009-e5-homogeneous-baseline/raw"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
shell_quote() {
    "${PYTHON_BIN}" -c 'import shlex,sys; print(shlex.quote(sys.argv[1]))' "$1"
}

collect_remote_device() {
    # $1 host_name $2 backend $3 ssh_target $4 repo $5 models_spec $6 out_file
    local host_name="$1" backend="$2" ssh_target="$3" repo="$4" models_spec="$5" out_file="$6"
    if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "${ssh_target}" "${PYTHON_BIN} -" \
        "${host_name}" "${backend}" "${repo}" "${models_spec}" > "${out_file}" 2> "${out_file}.err" <<'PY'
import datetime
import glob
import json
import os
import shlex
import subprocess
import sys

host, backend, repo, models_spec = sys.argv[1:5]


def sh(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as exc:  # noqa: BLE001
        return 255, "", str(exc)


def to_int(text):
    try:
        return int(round(float(str(text).strip())))
    except Exception:  # noqa: BLE001
        return None


out = {
    "host": host,
    "backend": backend,
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "device": "",
    "memory_total_mib": None,
    "memory_used_mib": None,
    "memory_free_mib": None,
    "system_ram_mib": None,
    "cpu": "",
    "git_head": "",
    "binary_stat": "",
    "models": [],
    "notes": "",
}

if backend == "cuda":
    rc, o, e = sh("nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits | head -1")
    if rc == 0 and o:
        parts = [p.strip() for p in o.split(",")]
        if len(parts) >= 4:
            out["device"] = parts[0]
            out["memory_total_mib"] = to_int(parts[1])
            out["memory_used_mib"] = to_int(parts[2])
            out["memory_free_mib"] = to_int(parts[3])
    else:
        out["notes"] += "nvidia-smi failed: %s; " % (e or o)[:120]
elif backend == "hip":
    rc, o, e = sh("rocm-smi --showmeminfo vram --csv 2>/dev/null | tail -n +2 | head -1")
    if rc == 0 and o:
        parts = [p.strip() for p in o.split(",")]
        if len(parts) >= 3:
            out["memory_total_mib"] = to_int(float(parts[1]) / 1048576.0)
            out["memory_used_mib"] = to_int(float(parts[2]) / 1048576.0)
            if out["memory_total_mib"] is not None and out["memory_used_mib"] is not None:
                out["memory_free_mib"] = out["memory_total_mib"] - out["memory_used_mib"]
    else:
        out["notes"] += "rocm-smi failed: %s; " % (e or o)[:120]
    rc, o, _ = sh("rocm-smi --showproductname 2>/dev/null | grep -m1 'Card Series' | sed 's/.*Card Series:[[:space:]]*//'")
    out["device"] = o if rc == 0 and o else "AMD GPU (ROCm)"

rc, o, _ = sh("grep MemTotal /proc/meminfo | awk '{print $2}'")
if rc == 0 and o:
    val = to_int(float(o) / 1024.0)
    out["system_ram_mib"] = val

rc, o, _ = sh("lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*:[[:space:]]*//'")
if rc == 0 and o:
    out["cpu"] = o
else:
    rc, o, _ = sh("grep -m1 'model name' /proc/cpuinfo | sed 's/.*:[[:space:]]*//'")
    out["cpu"] = o if rc == 0 else "n/a"

rc, o, _ = sh("git -C %s rev-parse --short HEAD" % shlex.quote(repo))
out["git_head"] = o if rc == 0 else ""
rc, o, _ = sh("stat -c '%%y %%s bytes' %s/rust/target/release/hcp-ringattn-rust" % shlex.quote(repo))
out["binary_stat"] = o if rc == 0 else ""

for spec in [s.strip() for s in models_spec.split(",") if s.strip()]:
    if "=" not in spec:
        continue
    key, mdir = spec.split("=", 1)
    entry = {"model_key": key, "dir": mdir, "present": False, "config": None, "weights_bytes": 0}
    cfg_path = os.path.join(mdir, "config.json")
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
            keys = [
                "architectures", "model_type", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "hidden_size",
                "head_dim", "max_position_embeddings", "torch_dtype",
            ]
            entry["config"] = {k: cfg.get(k) for k in keys}
            entry["present"] = True
        except Exception as exc:  # noqa: BLE001
            entry["config_error"] = str(exc)
    weights = 0
    for pat in ("*.safetensors", "pytorch_model*.bin"):
        for path in glob.glob(os.path.join(mdir, pat)):
            if os.path.isfile(path):
                weights += os.path.getsize(path)
    entry["weights_bytes"] = weights
    out["models"].append(entry)

print(json.dumps(out, indent=2, sort_keys=True))
PY
    then
        echo "WARN: failed to collect device ${host_name} (see ${out_file}.err)" >&2
        rm -f "${out_file}"
        return 1
    fi
    echo "  collected device ${host_name}: $(wc -c < "${out_file}") bytes"
}

run_profile() {
    echo "=== 013 profile: collect device + link raw ==="
    mkdir -p "${PROFILE_DIR}"

    # Local Mac (MPS) device collection
    "${PYTHON_BIN}" - "${PROFILE_DIR}/device_mac.json" "${MAC_MODEL_DIR}" "${REPO_ROOT}" <<'PY'
import datetime
import glob
import json
import os
import subprocess
import sys

out_path, model_dir, repo = sys.argv[1:4]


def sh(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as exc:  # noqa: BLE001
        return 255, "", str(exc)


rc, o, _ = sh("sysctl -n hw.memsize")
ram_mib = int(int(o) // (1024 * 1024)) if rc == 0 and o.isdigit() else None
rc, cpu, _ = sh("sysctl -n machdep.cpu.brand_string")
rc2, osv, _ = sh("sw_vers -productVersion")
device = "%s (MPS, macOS %s)" % (cpu or "Mac", osv or "n/a")
rc, git_head, _ = sh("git -C %s rev-parse --short HEAD" % repo)
rc, bin_stat, _ = sh("stat -f '%%Sm %%z bytes' %s/rust/target/release/hcp-ringattn-rust" % repo)
entry = {"model_key": "qwen2-0.5b", "dir": model_dir, "present": False, "config": None, "weights_bytes": 0}
cfg_path = os.path.join(model_dir, "config.json")
if os.path.isfile(cfg_path):
    cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
    keys = [
        "architectures", "model_type", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "hidden_size", "head_dim", "max_position_embeddings", "torch_dtype",
    ]
    entry["config"] = {k: cfg.get(k) for k in keys}
    entry["present"] = True
weights = 0
for pat in ("*.safetensors", "pytorch_model*.bin"):
    for path in glob.glob(os.path.join(model_dir, pat)):
        if os.path.isfile(path):
            weights += os.path.getsize(path)
entry["weights_bytes"] = weights
doc = {
    "host": "mac",
    "backend": "mps",
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "device": device,
    "memory_total_mib": None,
    "memory_used_mib": None,
    "memory_free_mib": None,
    "system_ram_mib": ram_mib,
    "cpu": cpu or "n/a",
    "git_head": git_head,
    "binary_stat": bin_stat,
    "models": [entry],
    "notes": "MPS raw capacity rule = system RAM / 2 (rust/src/capacity.rs); unified memory not queried as VRAM",
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("  collected device mac: %d bytes" % os.path.getsize(out_path))
PY

    collect_remote_device white cuda "${WHITE_SSH}" "${WHITE_REPO}" \
        "qwen2-0.5b=${WHITE_050},qwen2-0.5b-1m=${WHITE_05_1M},qwen2.5-3b-instruct=${WHITE_3B},qwen2.5-7b-instruct=/home/stark/models/Qwen2.5-7B-Instruct" \
        "${PROFILE_DIR}/device_white.json" || true
    collect_remote_device pearl hip "${PEARL_SSH}" "${PEARL_REPO}" \
        "qwen2-0.5b-1m=${PEARL_05_1M},qwen2.5-3b-instruct=/home/stark/models/Qwen2.5-3B-Instruct,qwen2.5-7b-instruct=/home/stark/models/Qwen2.5-7B-Instruct" \
        "${PROFILE_DIR}/device_pearl.json" || true
    collect_remote_device laptop cuda "${LAPTOP_SSH}" "/tmp/hcp-m0.3-src" \
        "qwen2-0.5b=${LAPTOP_MODELS_DIR}/Qwen2-0.5B,qwen2-0.5b-1m=${LAPTOP_MODELS_DIR}/Qwen2-0.5B-1M" \
        "${PROFILE_DIR}/device_laptop.json" || true

    # Assemble device entries (fold in measured raw capacities from existing raw + probes)
    "${PYTHON_BIN}" - "${PROFILE_DIR}" "${REPO_ROOT}" "${RAW_DIR}" <<'PY'
import datetime
import glob
import json
import os
import sys

profile_dir, repo_root, raw_dir = sys.argv[1:4]
host_order = ["mac", "white", "pearl", "laptop"]
backend_by_host = {"mac": "mps", "white": "cuda", "pearl": "hip", "laptop": "cuda"}
ssh_by_host = {
    "mac": "",
    "white": "white (100.118.253.68)",
    "pearl": "pearl (100.111.242.55)",
    "laptop": "stark@100.96.154.1",
}
measured = {h: {} for h in host_order}
provenance = {h: {} for h in host_order}


def add_measured(host, model_key, raw, source):
    if raw is None or not model_key:
        return
    value = int(raw)
    if value <= 0:
        return
    provenance[host].setdefault(model_key, []).append({"value_mib": value, "source": source})
    prev = measured[host].get(model_key)
    measured[host][model_key] = value if prev is None else min(prev, value)


# Existing E5 white single-domain handshake (Qwen2-0.5B, 22406 MiB)
e5_wb = os.path.join(repo_root, "reports/009-e5-homogeneous-baseline/raw/e5_single_workers_before.json")
if os.path.isfile(e5_wb):
    try:
        items = json.load(open(e5_wb, "r", encoding="utf-8"))
        if isinstance(items, list) and items:
            add_measured("white", "qwen2-0.5b", items[0].get("capacity_mb"), "reports/009-e5-homogeneous-baseline/raw/e5_single_workers_before.json")
    except Exception as exc:  # noqa: BLE001
        print("WARN: cannot parse E5 workers_before: %s" % exc)

# Existing E2 ring arm dynamic handshake (laptop domain1 Qwen2-0.5B: 6505 MiB; arm range 6325-6505)
for arm in ("ring", "cp1", "adaptive"):
    path = os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw/%s_workers_before.json" % arm)
    if not os.path.isfile(path):
        continue
    try:
        items = json.load(open(path, "r", encoding="utf-8"))
        for item in items if isinstance(items, list) else []:
            if int(item.get("domain_id", -1)) == 1:
                add_measured("laptop", "qwen2-0.5b", item.get("capacity_mb"), "reports/005-e2-dispatch-comparison/raw/%s_workers_before.json (domain1)" % arm)
    except Exception as exc:  # noqa: BLE001
        print("WARN: cannot parse E2 %s workers_before: %s" % (arm, exc))

# Probe-measured handshakes (freshest, fold in when raw/probe exists)
for cfg_path in sorted(glob.glob(os.path.join(raw_dir, "probe", "*", "config.json"))):
    wb_path = os.path.join(os.path.dirname(cfg_path), "workers_before.json")
    if not os.path.isfile(wb_path):
        continue
    try:
        cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
        wb = json.load(open(wb_path, "r", encoding="utf-8"))
    except Exception:  # noqa: BLE001
        continue
    hosts = cfg.get("hosts") or []
    model_key = cfg.get("model_key")
    name = cfg.get("name", os.path.basename(os.path.dirname(cfg_path)))
    items = wb if isinstance(wb, list) else (wb.get("workers") or wb.get("domains") or [])
    for idx, host in enumerate(hosts):
        item = None
        for cand in items:
            if isinstance(cand, dict) and int(cand.get("domain_id", -2)) == idx:
                item = cand
                break
        if item is None and idx < len(items) and isinstance(items[idx], dict):
            item = items[idx]
        if item is not None and host in measured:
            add_measured(host, model_key, item.get("capacity_mb"), "probe:%s (domain %d)" % (name, idx))

entries = []
present_hosts = []
missing_hosts = []
for host in host_order:
    path = os.path.join(profile_dir, "device_%s.json" % host)
    if not os.path.isfile(path):
        missing_hosts.append(host)
        continue
    d = json.load(open(path, "r", encoding="utf-8"))
    models = []
    for m in d.get("models") or []:
        if not m.get("present") or not m.get("weights_bytes"):
            continue
        models.append(
            {
                "model_key": m["model_key"],
                "dir": m.get("dir", ""),
                "weights_bytes": int(m["weights_bytes"]),
                "source": "measured:config.json+safetensors-size",
            }
        )
    if not models:
        missing_hosts.append(host)
        continue
    present_hosts.append(host)
    prov = provenance[host]
    needs = []
    for mk, items in prov.items():
        vals = sorted(set(i["value_mib"] for i in items))
        if len(vals) > 1:
            needs.append("%s uses min(%s) across %d sources" % (mk, vals, len(items)))
    entry = {
        "host": host,
        "backend": d.get("backend") or backend_by_host[host],
        "device": d.get("device") or "unknown",
        "memory_total_mib": d.get("memory_total_mib"),
        "memory_used_mib": d.get("memory_used_mib"),
        "memory_free_mib": d.get("memory_free_mib"),
        "system_ram_mib": d.get("system_ram_mib"),
        "cpu": d.get("cpu") or "n/a",
        "ssh": ssh_by_host[host],
        "models": models,
        "measured_raw_mib": measured[host],
        "notes": "git=%s; binary=%s; measured_raw_sources=%s%s" % (
            d.get("git_head", ""),
            d.get("binary_stat", ""),
            json.dumps(prov, sort_keys=True),
            ("; " + "; ".join(needs)) if needs else "",
        ),
    }
    entries.append(entry)

doc = {
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "devices": entries,
    "present_hosts": present_hosts,
    "missing_hosts": missing_hosts,
}
out_path = os.path.join(profile_dir, "device_entries.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("device entries: present=%s missing=%s -> %s" % (present_hosts, missing_hosts, out_path))
PY

    # Link profile: ping RTT + ssh-pipe bandwidth both directions for 6 pairs
    LINK_PIPE_MB="${LINK_PIPE_MB}" LINK_PIPE_TIMEOUT_S="${LINK_PIPE_TIMEOUT_S}" \
    WHITE_SSH="${WHITE_SSH}" WHITE_ADDR="${WHITE_ADDR}" \
    PEARL_SSH="${PEARL_SSH}" PEARL_ADDR="${PEARL_ADDR}" \
    LAPTOP_SSH="${LAPTOP_SSH}" LAPTOP_ADDR="${LAPTOP_ADDR}" \
    "${PYTHON_BIN}" - "${PROFILE_DIR}" "${REPO_ROOT}" <<'PY'
import datetime
import json
import os
import shlex
import subprocess
import sys
import time

profile_dir, repo_root = sys.argv[1:3]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from experiments.bench.calibration import parse_ping, parse_ssh_pipe

N_MIB = int(os.environ.get("LINK_PIPE_MB", "4"))
PIPE_TIMEOUT = float(os.environ.get("LINK_PIPE_TIMEOUT_S", "90"))
hosts = {
    "mac": {"ssh": None, "addr": "local-mac", "target": None},
    "white": {
        "ssh": os.environ["WHITE_SSH"],
        "addr": os.environ["WHITE_ADDR"],
        "target": "stark@" + os.environ["WHITE_ADDR"],
    },
    "pearl": {
        "ssh": os.environ["PEARL_SSH"],
        "addr": os.environ["PEARL_ADDR"],
        "target": "stark@" + os.environ["PEARL_ADDR"],
    },
    "laptop": {
        "ssh": os.environ["LAPTOP_SSH"],
        "addr": os.environ["LAPTOP_ADDR"],
        "target": os.environ["LAPTOP_SSH"],
    },
}


def run_local(cmd, timeout):
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or "", time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after %ss" % timeout, time.monotonic() - t0
    except Exception as exc:  # noqa: BLE001
        return 125, "", str(exc), time.monotonic() - t0


rtt = {}
for a, b in [("mac", "white"), ("mac", "pearl"), ("mac", "laptop"),
             ("white", "pearl"), ("white", "laptop"), ("pearl", "laptop")]:
    addr = hosts[b]["addr"]
    if a == "mac":
        cmd = "ping -c 3 -i 0.2 -W 1000 %s" % addr if os.uname().sysname == "Darwin" else "ping -c 3 -i 0.2 -W 1 %s" % addr
    else:
        remote_ping = "ping -c 3 -i 0.2 -W 1 %s" % addr
        cmd = "ssh -o BatchMode=yes -o ConnectTimeout=8 %s %s" % (shlex.quote(hosts[a]["ssh"]), shlex.quote(remote_ping))
    rc, out, err, dt = run_local(cmd, 30)
    raw_name = "ping_%s_to_%s.txt" % (a, b)
    with open(os.path.join(profile_dir, raw_name), "w", encoding="utf-8") as fh:
        fh.write(out)
        if err:
            fh.write("\n# stderr: %s\n" % err.strip())
    if rc == 0 and out.strip():
        try:
            parsed = parse_ping(out)
            parsed.update({"ok": True})
        except ValueError as exc:
            parsed = {"ok": False, "error": str(exc)}
    else:
        parsed = {"ok": False, "error": (err or out or "rc=%d" % rc).strip()[:200]}
    rtt[(a, b)] = {
        "from": a,
        "to": b,
        "method": "ping",
        "samples": 3,
        "raw_file": "raw/profile/" + raw_name,
        "result": parsed,
    }
    print("ping %s->%s rc=%s %s" % (a, b, rc, parsed.get("avg_ms", parsed.get("error"))))


def pipe_measure(a, b):
    bytes_n = N_MIB * 1024 * 1024
    attempts = []
    if a == "mac":
        # local upload -> b (wc -c runs on b so nested ssh failures cannot be masked)
        attempts.append((
            "ssh-pipe-upload(mac->%s)" % b,
            "dd if=/dev/zero bs=1048576 count=%d 2>/dev/null | ssh -o BatchMode=yes -o ConnectTimeout=8 %s 'wc -c'" % (
                N_MIB, shlex.quote(hosts[b]["ssh"])),
        ))
    elif b == "mac":
        # remote a -> local sink (download)
        attempts.append((
            "ssh-pipe-download(%s->mac)" % a,
            "ssh -o BatchMode=yes -o ConnectTimeout=8 %s \"dd if=/dev/zero bs=1048576 count=%d 2>/dev/null\" | wc -c" % (
                shlex.quote(hosts[a]["ssh"]), N_MIB),
        ))
    else:
        # both remote: try push initiated on a, then fall back to pull initiated on b
        attempts.append((
            "nested-ssh-push(%s->%s)" % (a, b),
            "ssh -o BatchMode=yes -o ConnectTimeout=8 %s %s" % (
                shlex.quote(hosts[a]["ssh"]),
                shlex.quote("dd if=/dev/zero bs=1048576 count=%d 2>/dev/null | ssh -o BatchMode=yes -o ConnectTimeout=6 %s 'wc -c'" % (
                    N_MIB, hosts[b]["target"])),
            ),
        ))
        attempts.append((
            "nested-ssh-pull(%s->%s)" % (a, b),
            "ssh -o BatchMode=yes -o ConnectTimeout=8 %s %s" % (
                shlex.quote(hosts[b]["ssh"]),
                shlex.quote("ssh -o BatchMode=yes -o ConnectTimeout=6 %s 'dd if=/dev/zero bs=1048576 count=%d 2>/dev/null' | wc -c" % (
                    hosts[a]["target"], N_MIB)),
            ),
        ))
    errors = []
    for method, cmd in attempts:
        rc, out, err, dt = run_local(cmd, PIPE_TIMEOUT)
        received = None
        if rc == 0 and out.strip():
            try:
                received = int(out.strip().splitlines()[-1].strip())
            except ValueError:
                received = None
        if rc == 0 and received == bytes_n:
            res = parse_ssh_pipe(bytes_n, dt)
            res["method"] = method
            res["bytes_confirmed"] = received
            res["elapsed_wall_s_including_ssh_setup"] = round(dt, 4)
            res["ok"] = True
            return res
        errors.append("%s: rc=%d received=%s %s" % (method, rc, received, (err or out or "timeout").strip()[:120]))
    return {
        "method": "ssh-pipe",
        "ok": False,
        "bytes": bytes_n,
        "elapsed_s": None,
        "error": " | ".join(errors)[:300],
    }


pairs = []
for a, b in [("mac", "white"), ("mac", "pearl"), ("mac", "laptop"),
             ("white", "pearl"), ("white", "laptop"), ("pearl", "laptop")]:
    ab = pipe_measure(a, b)
    ba = pipe_measure(b, a)
    print("pipe %s<->%s: a_to_b=%s b_to_a=%s" % (
        a, b,
        ab.get("mb_per_s", ab.get("error", "")[:60]),
        ba.get("mb_per_s", ba.get("error", "")[:60]),
    ))
    pairs.append(
        {
            "a": a,
            "b": b,
            "rtt": rtt[(a, b)],
            "bandwidth": {
                "stream_mib": N_MIB,
                "method": "ssh-pipe",
                "a_to_b": ab,
                "b_to_a": ba,
                "note": "direction = data flow; mac pairs use local upload/download, remote pairs try nested-ssh push (a initiates to b) then pull (b pulls from a); wall time includes ssh setup (lower bound); per-direction method recorded",
            },
            "note": "RTT measured from %s side; bandwidth both directions where ssh permits" % a,
        }
    )

doc = {
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "pairs": pairs,
}
out_path = os.path.join(profile_dir, "link_pairs.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("wrote link pairs: %s" % out_path)
PY

    local args=(
        --device-entries "${PROFILE_DIR}/device_entries.json"
        --out-device "${RAW_DIR}/device_profile.json"
    )
    if [ -f "${PROFILE_DIR}/link_pairs.json" ]; then
        args+=(--link-pairs "${PROFILE_DIR}/link_pairs.json" --out-link "${RAW_DIR}/link_profile.json")
    fi
    "${PYTHON_BIN}" -m experiments.bench.cli calibration-profile "${args[@]}"
}

# ---------------------------------------------------------------------------
# FR-1302: timing correction (offline from E2 raw)
# ---------------------------------------------------------------------------
run_timing() {
    echo "=== 013 timing: E2 three-arm client-perceived decomposition ==="
    mkdir -p "${TIMING_DIR}"
    local arm
    for arm in ring cp1 adaptive; do
        "${PYTHON_BIN}" -m experiments.bench.cli timing-correct \
            --trace "${E2_RAW_DIR}/e2_trace.jsonl" \
            --coord-trace "${E2_RAW_DIR}/${arm}_trace.jsonl" \
            --responses "${E2_RAW_DIR}/${arm}_drive/responses.jsonl" \
            --arm "${arm}" \
            --check-bench-report "${E2_RAW_DIR}/${arm}_bench_report.json" \
            --out-json "${TIMING_DIR}/${arm}.json" \
            --out-md "${TIMING_DIR}/${arm}.md"
    done
    "${PYTHON_BIN}" - "${TIMING_DIR}" "${RAW_DIR}" "${REPO_ROOT}" <<'PY'
import datetime
import json
import os
import sys

timing_dir, raw_dir, repo_root = sys.argv[1:4]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from experiments.bench.calibration import TIMING_SCHEMA, render_timing_markdown

arms = []
self_check = {}
for arm in ("ring", "cp1", "adaptive"):
    path = os.path.join(timing_dir, "%s.json" % arm)
    doc = json.load(open(path, "r", encoding="utf-8"))
    arms.append(doc)
    self_check[arm] = doc.get("coordinate_ttft_check") or {"ok": None}
payload = {
    "schema": TIMING_SCHEMA,
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "source": "reports/005-e2-dispatch-comparison/raw",
    "note": "E2 original coordinator TTFT is not overwritten; client-perceived TTFT adds pre-enqueue wait.",
    "self_check": self_check,
    "arms": arms,
}
out_json = os.path.join(raw_dir, "e2_timing_correction.json")
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)
    fh.write("\n")
out_md = os.path.join(raw_dir, "e2_timing_correction.md")
with open(out_md, "w", encoding="utf-8") as fh:
    fh.write(render_timing_markdown(payload))
print("timing merged: %s / %s" % (out_json, out_md))
for arm, chk in self_check.items():
    print("  self-check[%s]: ok=%s mismatches=%s" % (arm, chk.get("ok"), chk.get("mismatches")))
PY
}

# ---------------------------------------------------------------------------
# FR-1303: ledger + admission error summary (offline)
# ---------------------------------------------------------------------------
run_ledger() {
    echo "=== 013 ledger: five-element ledger + strategy comparison ==="
    if [ ! -f "${RAW_DIR}/device_profile.json" ]; then
        echo "ERROR: missing ${RAW_DIR}/device_profile.json; run PHASE=profile first" >&2
        return 1
    fi
    "${PYTHON_BIN}" -m experiments.bench.cli capacity-ledger \
        --device-profile "${RAW_DIR}/device_profile.json" \
        --reserve-mb "${RESERVE}" \
        --max-tokens 1 \
        --out-json "${RAW_DIR}/capacity_ledger.json" \
        --out-md "${RAW_DIR}/capacity_ledger.md"

    echo "=== 013 ledger: admission prediction error vs real coordinator logs ==="
    "${PYTHON_BIN}" - "${RAW_DIR}" "${REPO_ROOT}" "${PROBE_DIR}" <<'PY'
import datetime
import glob
import json
import os
import sys

raw_dir, repo_root, probe_dir = sys.argv[1:4]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from experiments.bench.calibration import MODEL_REGISTRY, summarize_admission_checks
from experiments.bench.capacity import check_admission_log

checks_dir = os.path.join(raw_dir, "checks")
os.makedirs(checks_dir, exist_ok=True)

GEOM_05B = {"layers": 24, "heads": 14, "kv_heads": 2, "head_dim": 64, "elem_bytes": 2}


def geom_for(model_key):
    spec = MODEL_REGISTRY[model_key]
    return {k: spec[k] for k in ("layers", "heads", "kv_heads", "head_dim", "elem_bytes")}


def run_check(name, log_path, raw_caps, reserve_mb, geometry, max_tokens, prompts, rejected=None, note=""):
    if not os.path.isfile(log_path):
        return {"name": name, "status": "skipped_missing_log", "log": log_path, "checked": 0, "mismatches": 0, "skipped": 0, "note": note}
    text = open(log_path, "r", encoding="utf-8", errors="replace").read()
    try:
        res = check_admission_log(
            text,
            raw_capacities_mib=raw_caps,
            reserve_mb=reserve_mb,
            geometry=geometry,
            max_tokens=max_tokens,
            prompts=prompts,
            rejected_prompts=rejected,
        )
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "status": "error", "log": log_path, "error": str(exc), "checked": 0, "mismatches": 0, "skipped": 0, "note": note}
    out = {
        "name": name,
        "status": "mismatch" if res["mismatches"] else "ok",
        "log": log_path,
        "inputs": {
            "raw_capacities_mib": raw_caps,
            "reserve_mb": reserve_mb,
            "max_tokens": max_tokens,
            "prompts": prompts,
            "rejected_prompts": rejected,
            "geometry": geometry,
        },
        "checked": res["checked"],
        "mismatches": res["mismatches"],
        "skipped": res["skipped"],
        "unparsed_admission_lines": res["unparsed_admission_lines"],
        "note": note,
        "details": res["details"],
        "skipped_details": res["skipped_details"],
    }
    with open(os.path.join(checks_dir, "%s.json" % name), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out


def load_workers_caps(path, expected_domains=None):
    if not os.path.isfile(path):
        return None
    data = json.load(open(path, "r", encoding="utf-8"))
    items = data if isinstance(data, list) else (data.get("workers") or data.get("domains") or [])
    caps = []
    for item in items:
        if isinstance(item, dict) and item.get("capacity_mb") is not None:
            caps.append(int(item["capacity_mb"]))
    if expected_domains is not None and len(caps) < expected_domains:
        return None
    return caps


specs = [
    {
        "name": "004-cp1",
        "log": os.path.join(repo_root, "reports/004-cp1-smoke/raw/cp1_coordinator.log"),
        "raw": [8192, 6125], "reserve": 6000, "geometry": GEOM_05B,
        "max_tokens": 3, "prompts": [64, 128], "rejected": [200000],
        "note": "004 CP=1 smoke (reserve 6000); includes one oversized rejection",
    },
    {
        "name": "005-cp1",
        "log": os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log"),
        "raw": [8192, 6485], "reserve": 1536, "geometry": GEOM_05B,
        "max_tokens": 2, "prompts": [105, 102, 38, 39], "rejected": None,
        "note": "E2 cp1 arm dynamic handshake",
    },
    {
        "name": "005-ring",
        "log": os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw/ring_coordinator.log"),
        "raw": [8192, 6505], "reserve": 1536, "geometry": GEOM_05B,
        "max_tokens": 2, "prompts": [105, 102, 38, 39], "rejected": None,
        "note": "E2 ring arm dynamic handshake",
    },
    {
        "name": "005-adaptive",
        "log": os.path.join(repo_root, "reports/005-e2-dispatch-comparison/raw/adaptive_coordinator.log"),
        "raw": [8192, 6325], "reserve": 1536, "geometry": GEOM_05B,
        "max_tokens": 2, "prompts": [105, 102, 38, 39], "rejected": None,
        "note": "E2 adaptive arm dynamic handshake",
    },
]
results = []
for sp in specs:
    results.append(run_check(sp["name"], sp["log"], sp["raw"], sp["reserve"], sp["geometry"], sp["max_tokens"], sp["prompts"], sp["rejected"], sp["note"]))

# 008 probe log: prompts from e3_probe_results.json rows (accepted ladder)
e3_probe_raw = load_workers_caps(os.path.join(repo_root, "reports/008-e3-capacity-scan/raw/e3_probe_workers.json"), 2) or [8192, 6587]
e3_prompts = []
e3_results_path = os.path.join(repo_root, "reports/008-e3-capacity-scan/raw/e3_probe_results.json")
if os.path.isfile(e3_results_path):
    try:
        doc = json.load(open(e3_results_path, "r", encoding="utf-8"))
        for row in doc.get("rows", []):
            if row.get("concurrency") == 1 and row.get("status") == "ok":
                e3_prompts.append(int(row["length"]))
    except Exception:  # noqa: BLE001
        pass
if not e3_prompts:
    e3_prompts = [512, 1024, 2048, 4096, 8192, 16384, 32768]
results.append(run_check(
    "008-probe", os.path.join(repo_root, "reports/008-e3-capacity-scan/raw/probe_coordinator.log"),
    e3_probe_raw, 1536, GEOM_05B, 1, e3_prompts, None, "E3 physical probe (Mac MPS + laptop CUDA, Qwen2-0.5B)",
))

# 013 probe logs (standalone / service admission lines)
for cfg_path in sorted(glob.glob(os.path.join(probe_dir, "*", "config.json"))):
    cdir = os.path.dirname(cfg_path)
    log_path = os.path.join(cdir, "coordinator.log")
    rows_path = os.path.join(cdir, "rows.json")
    wb_path = os.path.join(cdir, "workers_before.json")
    if not os.path.isfile(log_path) or not os.path.isfile(rows_path):
        continue
    cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
    rows = json.load(open(rows_path, "r", encoding="utf-8"))
    hosts = cfg.get("hosts") or []
    caps = load_workers_caps(wb_path, len(hosts)) if os.path.isfile(wb_path) else None
    if not caps:
        continue
    accepted = [r for r in rows if r.get("status") == "ok" and r.get("coord_request_id") is not None and r.get("kind") != "repeat_failed"]
    accepted.sort(key=lambda r: int(r.get("coord_request_id") or 0))
    prompts = []
    for r in accepted:
        usage = r.get("usage") or {}
        pt = usage.get("prompt_tokens")
        if isinstance(pt, int):
            prompts.append(pt)
    try:
        geometry = geom_for(cfg["model_key"])
    except Exception:  # noqa: BLE001
        continue
    results.append(run_check(
        "013-%s" % cfg.get("name", os.path.basename(cdir)), log_path, caps, int(cfg.get("reserve_mb", 1536)),
        geometry, 1, prompts, None, "013 probe: hosts=%s model=%s mode=%s" % (hosts, cfg.get("model_key"), cfg.get("dispatch_mode")),
    ))

summary = summarize_admission_checks(results)
doc = {
    "schema": "hcp-013-admission-errors-v0",
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "summary": summary,
    "checks": results,
}
out_path = os.path.join(raw_dir, "admission_errors.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, sort_keys=True)
    fh.write("\n")
for item in summary["checks"]:
    print("  check %-16s checked=%s mismatches=%s skipped=%s unparsed=%s" % (
        item["name"], item["checked"], item["mismatches"], item["skipped"], item["unparsed_admission_lines"]))
print("admission summary: checked=%s mismatches=%s skipped=%s error_rate=%s -> %s" % (
    summary["total_checked"], summary["total_mismatches"], summary["total_skipped"],
    summary["prediction_error_rate"], out_path))
if summary["total_mismatches"] > 0:
    raise SystemExit(2)
PY
}

# ---------------------------------------------------------------------------
# FR-1304: real-machine probe (white single-domain P1/P2; P3 conditional)
# ---------------------------------------------------------------------------
run_probe() {
    if [ "${SKIP_PROBE}" = "1" ]; then
        echo "=== 013 probe skipped (SKIP_PROBE=1) ==="
        return 0
    fi
    echo "=== 013 probe: real-machine ladder (RUN_PROBE=${RUN_PROBE}, reserve=${RESERVE} MiB, ports ${COORD_PORT}-${W1_PORT}/${HTTP_PORT}) ==="
    mkdir -p "${PROBE_DIR}"
    RAW_DIR="${RAW_DIR}" PROBE_DIR="${PROBE_DIR}" REPO_ROOT="${REPO_ROOT}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    RESERVE="${RESERVE}" COORD_PORT="${COORD_PORT}" W0_PORT="${W0_PORT}" W1_PORT="${W1_PORT}" HTTP_PORT="${HTTP_PORT}" \
    WHITE_SSH="${WHITE_SSH}" WHITE_ADDR="${WHITE_ADDR}" PEARL_SSH="${PEARL_SSH}" PEARL_ADDR="${PEARL_ADDR}" \
    WHITE_REPO="${WHITE_REPO}" PEARL_REPO="${PEARL_REPO}" \
    WHITE_05_1M="${WHITE_05_1M}" WHITE_3B="${WHITE_3B}" PEARL_05_1M="${PEARL_05_1M}" \
    RUN_PROBE="${RUN_PROBE}" P1_LENGTHS="${P1_LENGTHS}" P2_LENGTHS="${P2_LENGTHS}" P3_LENGTHS="${P3_LENGTHS}" \
    PROBE_TIMEOUT_512="${PROBE_TIMEOUT_512}" PROBE_TIMEOUT_4096="${PROBE_TIMEOUT_4096}" \
    PROBE_TIMEOUT_32768="${PROBE_TIMEOUT_32768}" PROBE_TIMEOUT_32769="${PROBE_TIMEOUT_32769}" \
    "${PYTHON_BIN}" -u - <<'PY'
import datetime
import glob
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

RAW_DIR = os.environ["RAW_DIR"]
PROBE_DIR = os.environ["PROBE_DIR"]
RESERVE = int(os.environ["RESERVE"])
COORD_PORT = int(os.environ["COORD_PORT"])
W0_PORT = int(os.environ["W0_PORT"])
W1_PORT = int(os.environ["W1_PORT"])
HTTP_PORT = int(os.environ["HTTP_PORT"])
RUN_PROBE = os.environ.get("RUN_PROBE", "all")
P1_LENGTHS = [int(x) for x in os.environ.get("P1_LENGTHS", "512 4096 32768").split()]
P2_LENGTHS = [int(x) for x in os.environ.get("P2_LENGTHS", "512 32769").split()]
P3_LENGTHS = [int(x) for x in os.environ.get("P3_LENGTHS", "512 4096").split()]
TIMEOUTS = {}
for k in ("512", "4096", "32768", "32769"):
    env_key = "PROBE_TIMEOUT_" + k
    if os.environ.get(env_key):
        TIMEOUTS[int(k)] = float(os.environ[env_key])

SSH = {"white": os.environ["WHITE_SSH"], "pearl": os.environ["PEARL_SSH"]}
ADDR = {"white": os.environ["WHITE_ADDR"], "pearl": os.environ["PEARL_ADDR"]}
REPO = {"white": os.environ["WHITE_REPO"], "pearl": os.environ["PEARL_REPO"]}
WHITE_05_1M = os.environ["WHITE_05_1M"]
WHITE_3B = os.environ["WHITE_3B"]
PEARL_05_1M = os.environ["PEARL_05_1M"]
BASE_URL = "http://%s:%d" % (ADDR["white"], HTTP_PORT)

RX_ADMIT = re.compile(
    r"\[coordinator\] (?:standalone|service) request (\d+)(?: domain (\d+))? KV byte admission: "
    r"p_kv=\[([^\]]*)\] d_kv=\[([^\]]*)\] workspace=\[([^\]]*)\] "
    r"active=\[([^\]]*)\] total_kv=\[([^\]]*)\] "
    r"bytes_per_token_per_layer=(\d+) status=(\w+)"
)
RX_REJECT = re.compile(r"\[coordinator\] request (\d+) rejected: ([^\n]*)")

SAMPLER_WHITE = """#!/bin/bash
while true; do
  ts=$(date +%s%3N)
  val=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  echo "$ts $val"
  sleep 0.3
done
"""
SAMPLER_PEARL = """#!/bin/bash
while true; do
  ts=$(date +%s%3N)
  line=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '$1 == "card0" { print $0; exit }')
  used_b=$(printf '%s' "$line" | cut -d, -f3 | tr -d ' \r')
  if [ -n "$used_b" ]; then echo "$ts $((used_b / 1048576))"; fi
  sleep 0.3
done
"""


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_cmd(cmd, timeout=60, input_text=None):
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True,
                           timeout=timeout, input=input_text)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after %ss" % timeout
    except Exception as exc:  # noqa: BLE001
        return 125, "", str(exc)


def ssh(host, remote_cmd, timeout=60):
    return run_cmd(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                    "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
                    SSH[host], remote_cmd], timeout)


def ssh_check(host, remote_cmd, timeout=20, attempts=4, delay=1.5):
    last = (124, "", "no attempt")
    for _ in range(attempts):
        rc, out, err = ssh(host, remote_cmd, timeout)
        last = (rc, out, err)
        if rc == 0:
            return True, out.strip(), err.strip()
        time.sleep(delay)
    return False, last[1].strip(), last[2].strip()


def ssh_stdin(host, remote_cmd, input_text, timeout=30):
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
                        SSH[host], remote_cmd],
                       input=input_text, text=True, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def scp_fetch(host, remote_path, local_path, timeout=45):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    last = "no attempt"
    for _ in range(3):
        rc, out, err = run_cmd(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
                                "%s:%s" % (SSH[host], remote_path), local_path], timeout)
        if rc == 0:
            return True, ""
        last = (err or out).strip()
        time.sleep(1.5)
    return False, last


def gpu_used_mib(host):
    if host == "white":
        rc, out, _ = ssh(host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1", 20)
        try:
            return int(float(out.strip().splitlines()[0]))
        except Exception:  # noqa: BLE001
            return None
    rc, out, _ = ssh(host, "rocm-smi --showmeminfo vram --csv", 20)
    try:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        parts = [p.strip() for p in lines[-1].split(",")]
        return int(round(float(parts[2]) / 1048576.0))
    except Exception:  # noqa: BLE001
        return None


def http_get_json(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001
        return {"_error": str(exc)}


def health_ok():
    try:
        with urllib.request.urlopen(BASE_URL + "/health", timeout=5) as resp:
            code = getattr(resp, "status", None) or resp.getcode()
            return int(code) == 200
    except Exception:  # noqa: BLE001
        return False


def wait_health(timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if health_ok():
            return True
        time.sleep(2)
    return False


def env_prefix(host):
    if host == "white":
        return "export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:${LD_LIBRARY_PATH:-};"
    return (
        "export HCP_TCH_DEVICE=cuda:0; export LD_LIBRARY_PATH=/home/stark/libtorch/lib:${LD_LIBRARY_PATH:-}; "
        "export LIBTORCH=/home/stark/libtorch; export LD_PRELOAD=/home/stark/libtorch/lib/libtorch_hip.so;"
    )


def prepare_dir(host, run_dir):
    rc, _, err = ssh(host, "rm -rf %s && mkdir -p %s/prompts" % (shlex.quote(run_dir), shlex.quote(run_dir)), 20)
    if rc != 0:
        raise RuntimeError("prepare_dir %s failed: %s" % (host, err.strip()[:200]))


def start_sampler(host, run_dir):
    script = SAMPLER_WHITE if host == "white" else SAMPLER_PEARL
    rc, _, err = ssh_stdin(host, "cat > %s/sampler.sh" % shlex.quote(run_dir), script, 20)
    if rc != 0:
        return
    ssh(host, "nohup bash %s/sampler.sh > %s/mem_samples.txt 2>&1 < /dev/null & echo $! > %s/mem_sampler.pid" % (
        shlex.quote(run_dir), shlex.quote(run_dir), shlex.quote(run_dir)), 20)


def stop_sampler(host, run_dir):
    rd = shlex.quote(run_dir)
    pat = shlex.quote(run_dir + "/[s]ampler.sh")
    cmd = (
        "for i in 1 2 3; do "
        "p=$(cat %s/mem_sampler.pid 2>/dev/null || true); "
        "if [ -n \"$p\" ]; then kill \"$p\" 2>/dev/null || true; kill -9 \"$p\" 2>/dev/null || true; fi; "
        "pkill -9 -f %s 2>/dev/null || true; "
        "sleep 0.3; done; true"
    ) % (rd, pat)
    ok, _, err = ssh_check(host, cmd, 15, 3, 1.0)
    return {"ok": ok, "error": None if ok else err[:160]}


def pids_on(host):
    # [h] bracket prevents pgrep from matching its own shell command line
    ok, out, err = ssh_check(host, "pgrep -f '[h]cp-ringattn-rust --distributed-role' | tr '\\n' ' '", 15, 4, 1.5)
    if not ok:
        return None, err
    return out.strip(), ""


def remote_pids(host):
    pids, err = pids_on(host)
    if pids is None:
        return "ssh_check_failed: %s" % err[:120]
    return pids


def stop_service(host, run_dir, pid_names):
    names = " ".join(pid_names)
    rd = shlex.quote(run_dir)
    kill_cmd = (
        "for n in %s; do f=%s/$n.pid; if [ -f \"$f\" ]; then p=$(cat \"$f\" 2>/dev/null); "
        "[ -n \"$p\" ] && kill \"$p\" 2>/dev/null || true; fi; done; sleep 1; "
        "for n in %s; do f=%s/$n.pid; if [ -f \"$f\" ]; then p=$(cat \"$f\" 2>/dev/null); "
        "[ -n \"$p\" ] && kill -9 \"$p\" 2>/dev/null || true; fi; done; true"
    ) % (names, rd, names, rd)
    fallback = "pkill -9 -f '[h]cp-ringattn-rust --distributed-role' 2>/dev/null || true"
    log = []
    pids = None
    for rnd in range(4):
        rc, _, err = ssh(host, kill_cmd, 20)
        log.append({"round": rnd, "rc": rc, "err": err[:160]})
        pids, perr = pids_on(host)
        if pids == "":
            return {"ok": True, "remaining": "", "rounds": log}
        if pids is None:
            log[-1]["pids_error"] = perr[:160]
            time.sleep(1.5)
            continue
        # pids still alive: escalate to host-wide kill of probe binaries
        rc2, _, err2 = ssh(host, fallback, 20)
        log.append({"round": rnd, "fallback_rc": rc2, "err": err2[:160]})
        time.sleep(1.0)
        pids, perr = pids_on(host)
        if pids == "":
            return {"ok": True, "remaining": "", "rounds": log}
        if pids is None:
            log[-1]["pids_error"] = perr[:160]
        else:
            log[-1]["remaining"] = pids
    return {"ok": False, "remaining": pids if pids is not None else "unknown", "rounds": log}


def check_ports(host, tcp_ports, udp_ports):
    parts = []
    if tcp_ports:
        parts.append("ss -ltnH | awk '{print $4}' | grep -E ':(%s)$' || true" % "|".join(str(p) for p in tcp_ports))
    if udp_ports:
        parts.append("ss -lunH | awk '{print $4}' | grep -E ':(%s)$' || true" % "|".join(str(p) for p in udp_ports))
    ok, out, err = ssh_check(host, "; ".join(parts), 15, 4, 1.5)
    if not ok:
        return None, err
    return [ln.strip() for ln in out.splitlines() if ln.strip()], ""


def preflight_clean(hosts, num_domains):
    problems = []
    for h in hosts:
        pids, perr = pids_on(h)
        if pids is None:
            problems.append("%s pids check failed: %s" % (h, perr[:160]))
            continue
        if pids:
            print("  preflight %s: killing stale hcp pids [%s]" % (h, pids))
            ssh_check(h, "pkill -9 -f '[h]cp-ringattn-rust --distributed-role' || true", 15, 3, 1.0)
            time.sleep(0.5)
            pids, perr = pids_on(h)
            if pids is None:
                problems.append("%s pids recheck failed: %s" % (h, perr[:160]))
            elif pids:
                problems.append("%s stale pids remain: %s" % (h, pids))
        tcp_ports = [HTTP_PORT] if h == "white" else []
        udp_ports = [COORD_PORT, W0_PORT] if h == "white" else [W1_PORT]
        ports, port_err = check_ports(h, tcp_ports, udp_ports)
        if ports is None:
            problems.append("%s port check failed: %s" % (h, port_err[:160]))
        elif ports:
            problems.append("%s ports busy: %s" % (h, " ".join(ports)))
    if health_ok():
        problems.append("stale HTTP health reachable before launch")
    if problems:
        raise RuntimeError("preflight not clean: " + "; ".join(problems))


def wait_service_ready(timeout_s, num_domains, coord_pid_path, coord_log_path):
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        rc, out, _ = ssh("white", "if kill -0 $(cat %s 2>/dev/null) 2>/dev/null; then echo alive; else echo dead; fi" % shlex.quote(coord_pid_path), 10)
        if rc == 0 and out.strip() == "dead":
            rc2, tail, _ = ssh("white", "tail -8 %s 2>/dev/null || true" % shlex.quote(coord_log_path), 15)
            return False, "coordinator exited before ready: %s" % " ".join(tail.split())[:300]
        h = http_get_json(BASE_URL + "/health", timeout=5)
        w = http_get_json(BASE_URL + "/workers", timeout=5)
        if isinstance(h, dict) and h.get("status") == "ok" and h.get("workers_connected") == num_domains:
            items = w if isinstance(w, list) else ((w or {}).get("workers") or (w or {}).get("domains") or [])
            if isinstance(items, list) and len(items) == num_domains:
                return True, None
        last_err = "health=%s workers=%s" % (str(h)[:100], str(w)[:100])
        time.sleep(2)
    return False, "timeout after %ss (%s)" % (timeout_s, last_err)


def generate_prompts(host, model_dir, run_dir, lengths):
    tokenizer = os.path.join(model_dir, "tokenizer.json")
    cmd = (
        "set -e; cd %s; %s for n in %s; do ./rust/target/release/gen_prompt %s $n %s/prompts/prompt_$n.txt; done"
        % (shlex.quote(REPO[host]), env_prefix(host), " ".join(str(n) for n in lengths), shlex.quote(tokenizer), shlex.quote(run_dir))
    )
    rc, out, err = ssh(host, cmd, 300)
    if rc != 0:
        raise RuntimeError("gen_prompt on %s failed rc=%s: %s" % (host, rc, (err or out).strip()[-200:]))


def post_completion(prompt_text, length, timeout_s):
    payload = json.dumps({"prompt": prompt_text, "max_tokens": 1, "temperature": 0.0}).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/v1/completions", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    started = time.monotonic()
    http_code = None
    response_obj = None
    body_text = ""
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_code = int(getattr(resp, "status", None) or resp.getcode())
            body_text = resp.read().decode("utf-8", errors="replace")
        try:
            response_obj = json.loads(body_text)
        except json.JSONDecodeError as exc:
            err = "invalid_json: %s" % exc
    except urllib.error.HTTPError as exc:
        http_code = int(exc.code)
        try:
            body_text = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body_text = ""
        err = "http_error: %s %s" % (exc.code, " ".join(body_text.split())[:240])
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            err = "timeout after %ss" % timeout_s
        else:
            err = "urlerror: %s" % reason
    except (socket.timeout, TimeoutError):
        err = "timeout after %ss" % timeout_s
    except Exception as exc:  # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, exc)
    wall_ms = round((time.monotonic() - started) * 1000.0, 3)

    coord_id = None
    usage = None
    finish_reason = None
    text = None
    if isinstance(response_obj, dict):
        rid = response_obj.get("id")
        if isinstance(rid, str) and rid.startswith("hcp-completion-") and rid[len("hcp-completion-"):].isdigit():
            coord_id = int(rid[len("hcp-completion-"):])
        if isinstance(response_obj.get("usage"), dict):
            usage = response_obj["usage"]
        choices = response_obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
            text = choices[0].get("text")
    if err is None and http_code != 200:
        err = "http_status_%s" % http_code
    if err is None and finish_reason == "error":
        err = "finish_reason=error: %s" % (text or "")[:180]
    if err is None and isinstance(text, str) and text.startswith("[error:"):
        err = "error_text: %s" % text[:180]
    return {
        "http_code": http_code,
        "finish_reason": finish_reason,
        "usage": usage,
        "wall_ms": wall_ms,
        "coord_request_id": coord_id,
        "error": err,
        "text": text if isinstance(text, str) else "",
        "body_text": body_text,
    }


def make_attempt(seq, length, kind, timeout_s, prompt_text, cfg_dir):
    res = post_completion(prompt_text, length, timeout_s)
    alive = health_ok()
    usage = res.get("usage") if isinstance(res.get("usage"), dict) else None
    text = res.get("text") or ""
    err = res.get("error")
    if err is None and res["http_code"] != 200:
        err = "http_status_%s" % res["http_code"]
    if err is None and usage is None:
        err = "missing_usage"
    if err is None and usage.get("prompt_tokens") != length:
        err = "prompt_token_mismatch: requested %s got %s" % (length, usage.get("prompt_tokens"))
    # Rust counts first token + decode steps: max_tokens=1 yields completion_tokens=2
    # (same convention as E3 probe rows). Require a positive int and record the value.
    if err is None and not (isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int)
                             and usage.get("completion_tokens") >= 1):
        err = "completion_tokens_invalid: %s" % (usage or {}).get("completion_tokens")
    if err is None and res.get("finish_reason") not in ("length", "stop"):
        err = "finish_reason_%s" % res.get("finish_reason")
    if err is None and not text:
        err = "empty_text"
    if err is None and not alive:
        err = "service_dead_after_request"
    raw_attempt = {
        "seq": seq,
        "length": length,
        "kind": kind,
        "timeout_s": timeout_s,
        "requested_max_tokens": 1,
        "response_body": res.get("body_text"),
        "text": text,
        "wall_ms": res["wall_ms"],
    }
    with open(os.path.join(cfg_dir, "attempt_%02d.json" % seq), "w", encoding="utf-8") as fh:
        json.dump(raw_attempt, fh, indent=2, sort_keys=True)
        fh.write("\n")
    row = {
        "seq": seq,
        "length": length,
        "kind": kind,
        "timeout_s": timeout_s,
        "status": "failure" if err else "ok",
        "error": err,
        "http_code": res["http_code"],
        "finish_reason": res.get("finish_reason"),
        "usage": usage,
        "wall_ms": res["wall_ms"],
        "coord_request_id": res.get("coord_request_id"),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
        "text_len": len(text),
        "text_preview": text[:120],
        "service_alive_after": alive,
    }
    print("  [%s] seq=%d length=%s kind=%s status=%s http=%s finish=%s wall_ms=%s coord_id=%s err=%s" % (
        os.path.basename(cfg_dir), seq, length, kind, row["status"], row["http_code"],
        row["finish_reason"], row["wall_ms"], row["coord_request_id"], row["error"]))
    return row


def summarize_samples(path):
    vals = []
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
    if not vals:
        return {"samples": 0, "interval_s": 0.3, "baseline_mib": None, "peak_mib": None, "end_mib": None}
    return {
        "samples": len(vals),
        "interval_s": 0.3,
        "baseline_mib": vals[0],
        "peak_mib": max(vals),
        "end_mib": vals[-1],
        "peak_minus_baseline_mib": max(vals) - vals[0],
    }


def read_json_safe(path):
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def parse_log_lines(path):
    admit_by_id = {}
    reject_by_id = {}
    if not os.path.isfile(path):
        return admit_by_id, reject_by_id
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        m = RX_ADMIT.search(line)
        if m:
            admit_by_id[int(m.group(1))] = {
                "admission_status": m.group(9),
                "admission_domain": int(m.group(2)) if m.group(2) is not None else None,
                "admission_line": line.strip(),
            }
            continue
        rm = RX_REJECT.search(line)
        if rm:
            reject_by_id[int(rm.group(1))] = {"rejection_line": line.strip()}
    return admit_by_id, reject_by_id


def parse_trace(path):
    out = {}
    if not os.path.isfile(path):
        return out
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("request_id") is not None:
            out[int(rec["request_id"])] = rec
    return out


def fetch_common(host, run_dir, cfg_dir, label):
    for remote_name, local_name in [
        ("coordinator.log", "coordinator.log"),
        ("worker0.log", "worker0.log"),
        ("worker1.log", "worker1.log"),
        ("coord_trace.jsonl", "coord_trace.jsonl"),
        ("mem_samples.txt", "mem_samples_%s.txt" % label),
    ]:
        scp_fetch(host, "%s/%s" % (run_dir, remote_name), os.path.join(cfg_dir, local_name))


def run_config(spec):
    name = spec["name"]
    cfg_dir = os.path.join(PROBE_DIR, name)
    os.makedirs(cfg_dir, exist_ok=True)
    hosts = spec["hosts"]
    result = {
        "schema": "hcp-013-probe-config-v0",
        "name": name,
        "spec": spec,
        "started_at": now(),
        "finished_at": None,
        "status": "running",
        "blocked_reason": None,
        "rows": [],
        "memory": {},
        "release": {},
    }
    with open(os.path.join(cfg_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, sort_keys=True)
        fh.write("\n")

    run_dirs = {"white": "/tmp/hcp013_probe/%s_white" % name, "pearl": "/tmp/hcp013_probe/%s_pearl" % name}
    mem_before = {}
    samplers_started = []
    try:
        preflight_clean(hosts, spec["num_domains"])
        mem_before = {h: gpu_used_mib(h) for h in hosts}
        if len(hosts) == 2:
            mem_before["pearl"] = gpu_used_mib("pearl")
        print("  [%s] preflight clean, mem_before=%s" % (name, mem_before))
        # prepare dirs + prompts on white (and clean pearl dir)
        prepare_dir("white", run_dirs["white"])
        if "pearl" in hosts:
            prepare_dir("pearl", run_dirs["pearl"])
        generate_prompts("white", spec["model_dirs"]["white"], run_dirs["white"], spec["lengths"] + spec.get("repeat_lengths", []))
        prompt_local = os.path.join(cfg_dir, "prompts")
        os.makedirs(prompt_local, exist_ok=True)
        for n in sorted(set(spec["lengths"] + spec.get("repeat_lengths", []))):
            ok, err = scp_fetch("white", "%s/prompts/prompt_%d.txt" % (run_dirs["white"], n),
                                os.path.join(prompt_local, "prompt_%d.txt" % n))
            if not ok:
                raise RuntimeError("fetch prompt_%d failed: %s" % (n, err))
        for h in hosts:
            start_sampler(h, run_dirs[h])
            samplers_started.append(h)
        time.sleep(0.5)

        # launch service
        if len(hosts) == 1:
            cmd = (
                "set -e; cd {repo}; {env} "
                "nohup ./rust/target/release/hcp-ringattn-rust --distributed-role coordinator --model-dir {md} "
                "--num-domains 1 --listen-addr 127.0.0.1:{cp} --http-addr 0.0.0.0:{hp} "
                "--activation-reserve-mb {res} --trace-jsonl {rd}/coord_trace.jsonl "
                "--dispatch-mode cp1 --scheduling-policy fcfs > {rd}/coordinator.log 2>&1 < /dev/null & echo $! > {rd}/coord.pid; "
                "sleep 1; "
                "nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 0 "
                "--model-dir {md} --listen-addr 127.0.0.1:{w0} --next-peer-addr 127.0.0.1:{w0} "
                "--coordinator-addr 127.0.0.1:{cp} --num-domains 1 > {rd}/worker0.log 2>&1 < /dev/null & echo $! > {rd}/worker0.pid; "
                "sleep 1; cat {rd}/coord.pid {rd}/worker0.pid"
            ).format(repo=shlex.quote(REPO["white"]), env=env_prefix("white"), md=shlex.quote(spec["model_dirs"]["white"]),
                     cp=COORD_PORT, hp=HTTP_PORT, res=RESERVE, rd=run_dirs["white"], w0=W0_PORT)
            rc, out, err = ssh("white", cmd, 40)
            if rc != 0:
                raise RuntimeError("start single-domain service failed rc=%s: %s" % (rc, (err or out).strip()[-240:]))
        else:
            coord_cmd = (
                "set -e; cd {repo}; {env} "
                "nohup ./rust/target/release/hcp-ringattn-rust --distributed-role coordinator --model-dir {md} "
                "--num-domains 2 --listen-addr 0.0.0.0:{cp} --http-addr 0.0.0.0:{hp} "
                "--activation-reserve-mb {res} --trace-jsonl {rd}/coord_trace.jsonl "
                "--dispatch-mode {mode} --scheduling-policy fcfs > {rd}/coordinator.log 2>&1 < /dev/null & echo $! > {rd}/coord.pid; "
                "sleep 1; cat {rd}/coord.pid"
            ).format(repo=shlex.quote(REPO["white"]), env=env_prefix("white"), md=shlex.quote(spec["model_dirs"]["white"]),
                     cp=COORD_PORT, hp=HTTP_PORT, res=RESERVE, rd=run_dirs["white"], mode=spec["dispatch_mode"])
            rc, out, err = ssh("white", coord_cmd, 40)
            if rc != 0:
                raise RuntimeError("start white coordinator failed rc=%s: %s" % (rc, (err or out).strip()[-240:]))
            time.sleep(1)
            pearl_cmd = (
                "set -e; cd {repo}; {env} "
                "nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 1 "
                "--model-dir {md} --listen-addr 0.0.0.0:{w1} --next-peer-addr {white_addr}:{w0} "
                "--coordinator-addr {white_addr}:{cp} --num-domains 2 > {rd}/worker1.log 2>&1 < /dev/null & echo $! > {rd}/worker1.pid; "
                "sleep 1; cat {rd}/worker1.pid"
            ).format(repo=shlex.quote(REPO["pearl"]), env=env_prefix("pearl"), md=shlex.quote(spec["model_dirs"]["pearl"]),
                     w1=W1_PORT, white_addr=ADDR["white"], w0=W0_PORT, cp=COORD_PORT, rd=run_dirs["pearl"])
            rc, out, err = ssh("pearl", pearl_cmd, 40)
            if rc != 0:
                raise RuntimeError("start pearl worker1 failed rc=%s: %s" % (rc, (err or out).strip()[-240:]))
            time.sleep(1)
            w0_cmd = (
                "set -e; cd {repo}; {env} "
                "nohup ./rust/target/release/hcp-ringattn-rust --distributed-role worker --domain-id 0 "
                "--model-dir {md} --listen-addr 0.0.0.0:{w0} --next-peer-addr {pearl_addr}:{w1} "
                "--coordinator-addr 127.0.0.1:{cp} --num-domains 2 > {rd}/worker0.log 2>&1 < /dev/null & echo $! > {rd}/worker0.pid; "
                "sleep 1; cat {rd}/worker0.pid"
            ).format(repo=shlex.quote(REPO["white"]), env=env_prefix("white"), md=shlex.quote(spec["model_dirs"]["white"]),
                     w0=W0_PORT, pearl_addr=ADDR["pearl"], w1=W1_PORT, cp=COORD_PORT, rd=run_dirs["white"])
            rc, out, err = ssh("white", w0_cmd, 40)
            if rc != 0:
                raise RuntimeError("start white worker0 failed rc=%s: %s" % (rc, (err or out).strip()[-240:]))

        health_timeout = 360 if spec.get("probe_class_hint") == "P2" else 300
        ready, why = wait_service_ready(health_timeout, spec["num_domains"],
                                        run_dirs["white"] + "/coord.pid",
                                        run_dirs["white"] + "/coordinator.log")
        if not ready:
            raise RuntimeError("service not ready within %ss at %s: %s" % (health_timeout, BASE_URL, why))
        print("  [%s] service ready (domains=%d)" % (name, spec["num_domains"]))
        health = http_get_json(BASE_URL + "/health")
        workers_before = http_get_json(BASE_URL + "/workers")
        for fname, obj in (("health_before.json", health), ("workers_before.json", workers_before)):
            with open(os.path.join(cfg_dir, fname), "w", encoding="utf-8") as fh:
                json.dump(obj, fh, indent=2, sort_keys=True)
                fh.write("\n")

        rows = []
        seq = 0
        stopped_at = None
        stop_reason = None
        expected_fail = set(spec.get("expected_failure_lengths") or [])
        for length in spec["lengths"]:
            prompt_text = open(os.path.join(prompt_local, "prompt_%d.txt" % length), "r", encoding="utf-8").read()
            seq += 1
            timeout_s = TIMEOUTS.get(length, 300.0)
            kind = "expected_failure" if length in expected_fail else "ladder"
            row = make_attempt(seq, length, kind, timeout_s, prompt_text, cfg_dir)
            rows.append(row)
            if length in expected_fail:
                row["expected_failure"] = True
                row["expected_failure_observed"] = row["status"] == "failure"
                stopped_at = length if row["status"] == "failure" else None
                stop_reason = (row["error"] or "") if row["status"] == "failure" else None
                if row["status"] == "ok":
                    row["status"] = "unexpected_success"
                    stopped_at = length
                    stop_reason = "expected failure did not occur (HTTP 200)"
                break
            if row["status"] != "ok":
                stopped_at = length
                stop_reason = row["error"]
                break
            if length in (spec.get("repeat_lengths") or []) and seq == 1:
                seq += 1
                row2 = make_attempt(seq, length, "repeat", timeout_s, prompt_text, cfg_dir)
                row2["repeat_of_seq"] = row["seq"]
                row2["matches_first"] = (row2["status"] == "ok" and row2["text_sha256"] == row["text_sha256"]
                                         and row2["text_len"] == row["text_len"])
                rows.append(row2)
                if row2["status"] != "ok":
                    stopped_at = length
                    stop_reason = "repeat failed: %s" % row2["error"]
                    break

        metrics_after = http_get_json(BASE_URL + "/metrics")
        workers_after = http_get_json(BASE_URL + "/workers")
        for fname, obj in (("metrics_after.json", metrics_after), ("workers_after.json", workers_after)):
            with open(os.path.join(cfg_dir, fname), "w", encoding="utf-8") as fh:
                json.dump(obj, fh, indent=2, sort_keys=True)
                fh.write("\n")
        result["rows"] = rows
        result["stopped_at_length"] = stopped_at
        result["stop_reason"] = stop_reason
        result["determinism"] = [
            {"seq": r["seq"], "matches_first": r["matches_first"], "repeat_of_seq": r.get("repeat_of_seq")}
            for r in rows if r.get("kind") == "repeat"
        ]
        result["status"] = "completed"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "blocked"
        result["blocked_reason"] = "%s: %s" % (type(exc).__name__, exc)
        print("  [%s] BLOCKED: %s" % (name, result["blocked_reason"]))
    finally:
        # stop services on all involved hosts, stop samplers (verified with retries)
        stop_info = {}
        if "white" in hosts:
            stop_info["white"] = stop_service("white", run_dirs["white"], ["coord", "worker0"])
        if "pearl" in hosts:
            stop_info["pearl"] = stop_service("pearl", run_dirs["pearl"], ["worker1"])
        sampler_stop = {}
        for h in list(samplers_started):
            sampler_stop[h] = stop_sampler(h, run_dirs[h])
        stop_ok = all(v.get("ok") for v in stop_info.values()) and all(v.get("ok") for v in sampler_stop.values())
        if not stop_ok:
            print("  [%s] WARNING cleanup unconfirmed: stop=%s sampler=%s" % (name, stop_info, sampler_stop))
        time.sleep(2)
        try:
            fetch_common("white", run_dirs["white"], cfg_dir, "white")
        except Exception:  # noqa: BLE001
            pass
        if "pearl" in hosts:
            try:
                fetch_common("pearl", run_dirs["pearl"], cfg_dir, "pearl")
            except Exception:  # noqa: BLE001
                pass
        # post-process rows (logs + trace) and release summary
        try:
            admit_by_id, reject_by_id = parse_log_lines(os.path.join(cfg_dir, "coordinator.log"))
            trace_by_id = parse_trace(os.path.join(cfg_dir, "coord_trace.jsonl"))
            for r in result.get("rows", []):
                cid = r.get("coord_request_id")
                if cid is not None:
                    if cid in admit_by_id:
                        r.update(admit_by_id[cid])
                    elif cid in reject_by_id:
                        r.update(reject_by_id[cid])
                        r["admission_status"] = "rejected"
                    rec = trace_by_id.get(cid)
                    if rec is not None:
                        r["trace"] = {k: rec.get(k) for k in (
                            "enqueued_elapsed_ms", "group_formed_elapsed_ms", "prefill_accepted_elapsed_ms",
                            "first_token_elapsed_ms", "completed_elapsed_ms", "prompt_tokens", "reserved_bytes",
                            "cp_degree", "group_state", "finish_reason", "error")}
                        for k in ("prefill_ms", "decode_ms", "coordinator_ttft_ms", "coordinator_service_ms"):
                            r.pop(k, None)
                        if r.get("status") == "ok":
                            enq = rec.get("enqueued_elapsed_ms")
                            formed = rec.get("group_formed_elapsed_ms")
                            acc = rec.get("prefill_accepted_elapsed_ms")
                            comp = rec.get("completed_elapsed_ms")
                            if isinstance(formed, (int, float)) and isinstance(acc, (int, float)):
                                r["prefill_ms"] = round(acc - formed, 3)
                            if isinstance(acc, (int, float)) and isinstance(comp, (int, float)):
                                r["decode_ms"] = round(comp - acc, 3)
                            if isinstance(enq, (int, float)) and isinstance(acc, (int, float)):
                                r["coordinator_ttft_ms"] = round(acc - enq, 3)
                            if isinstance(enq, (int, float)) and isinstance(comp, (int, float)):
                                r["coordinator_service_ms"] = round(comp - enq, 3)
            wl_checks = {}
            for wl_path in sorted(glob.glob(os.path.join(cfg_dir, "worker*.log"))):
                try:
                    wl_text = open(wl_path, "r", encoding="utf-8", errors="replace").read()
                except Exception:  # noqa: BLE001
                    continue
                hits = [ln.strip() for ln in wl_text.splitlines() if "panicked at" in ln or "prompt too long" in ln]
                if hits:
                    wl_checks[os.path.basename(wl_path)] = {
                        "panic_detected": any("panicked at" in h for h in hits),
                        "prompt_too_long": any("prompt too long" in h for h in hits),
                        "excerpt": hits[:3],
                    }
            if wl_checks:
                result["worker_log_checks"] = wl_checks
                if any(v.get("panic_detected") for v in wl_checks.values()):
                    for r in result.get("rows", []):
                        if r.get("status") != "ok":
                            r["worker_panic"] = True
            with open(os.path.join(cfg_dir, "rows.json"), "w", encoding="utf-8") as fh:
                json.dump(result.get("rows", []), fh, indent=2, sort_keys=True)
                fh.write("\n")
        except Exception as exc:  # noqa: BLE001
            result["postprocess_error"] = str(exc)

        # memory + release
        for h in hosts:
            label = "white" if h == "white" else "pearl"
            sample_path = os.path.join(cfg_dir, "mem_samples_%s.txt" % label)
            result["memory"][h] = summarize_samples(sample_path) if os.path.isfile(sample_path) else {"samples": 0}
        mem_after_stop = {h: gpu_used_mib(h) for h in hosts}
        mb = read_json_safe(os.path.join(cfg_dir, "metrics_after.json")) or {}
        wb = read_json_safe(os.path.join(cfg_dir, "workers_before.json"))
        wa = read_json_safe(os.path.join(cfg_dir, "workers_after.json"))

        def caps(obj):
            items = obj if isinstance(obj, list) else ((obj or {}).get("workers") or (obj or {}).get("domains") or [])
            return [int(i.get("capacity_mb")) for i in items if isinstance(i, dict) and i.get("capacity_mb") is not None]

        result["release"] = {
            "metrics_after": mb,
            "idle_after": isinstance(mb, dict) and mb.get("active_requests") == 0 and mb.get("queued_requests") == 0,
            "workers_before_capacities_mib": caps(wb),
            "workers_after_capacities_mib": caps(wa),
            "capacity_restored": caps(wb) == caps(wa) if caps(wb) or caps(wa) else None,
            "gpu_used_mib_before_service": mem_before,
            "gpu_used_mib_after_stop": mem_after_stop,
            "residual_after_stop_mib": {
                h: (None if mem_before.get(h) is None or mem_after_stop.get(h) is None else mem_after_stop[h] - mem_before[h])
                for h in hosts
            },
            "remote_pids_after_stop": {h: remote_pids(h) for h in hosts},
            "stop_service": stop_info,
            "stop_sampler": sampler_stop,
            "cleanup_confirmed": stop_ok,
        }
        if not stop_ok:
            result["stop_warning"] = "cleanup unconfirmed; see release.stop_service/stop_sampler"
            if result["status"] == "completed":
                result["status"] = "blocked"
                result["blocked_reason"] = "cleanup unconfirmed (service or sampler did not stop)"
        result["finished_at"] = now()
        with open(os.path.join(cfg_dir, "probe_result.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("  [%s] %s rows=%d blocked_reason=%s" % (name, result["status"], len(result.get("rows", [])), result.get("blocked_reason")))
    return result


def write_combined():
    configs = []
    for path in sorted(glob.glob(os.path.join(PROBE_DIR, "*", "probe_result.json"))):
        try:
            configs.append(json.load(open(path, "r", encoding="utf-8")))
        except Exception:  # noqa: BLE001
            pass
    doc = {
        "schema": "hcp-013-probe-v0",
        "captured_at": now(),
        "configs": configs,
    }
    out = os.path.join(PROBE_DIR, "probe_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print("wrote combined probe results: %s (%d configs)" % (out, len(configs)))


def main():
    specs = []
    if RUN_PROBE in ("all", "white", "p1"):
        specs.append(
            {
                "name": "p1_white_0.5b1m",
                "probe_class_hint": "P1",
                "hosts": ["white"],
                "num_domains": 1,
                "dispatch_mode": "cp1",
                "model_key": "qwen2-0.5b-1m",
                "model_dirs": {"white": WHITE_05_1M},
                "lengths": P1_LENGTHS,
                "repeat_lengths": [512] if 512 in P1_LENGTHS else [],
                "expected_failure_lengths": [],
                "reserve_mb": RESERVE,
                "max_tokens": 1,
                "http_url": BASE_URL,
                "ports": {"coord": COORD_PORT, "w0": W0_PORT, "w1": W1_PORT, "http": HTTP_PORT},
            }
        )
    if RUN_PROBE in ("all", "white", "p2"):
        specs.append(
            {
                "name": "p2_white_3b",
                "probe_class_hint": "P2",
                "hosts": ["white"],
                "num_domains": 1,
                "dispatch_mode": "cp1",
                "model_key": "qwen2.5-3b-instruct",
                "model_dirs": {"white": WHITE_3B},
                "lengths": P2_LENGTHS,
                "repeat_lengths": [],
                "expected_failure_lengths": [32769] if 32769 in P2_LENGTHS else [],
                "reserve_mb": RESERVE,
                "max_tokens": 1,
                "http_url": BASE_URL,
                "ports": {"coord": COORD_PORT, "w0": W0_PORT, "w1": W1_PORT, "http": HTTP_PORT},
            }
        )
    if RUN_PROBE in ("all", "p3"):
        # pearl readiness: ssh + rebuilt binary present; failures recorded as blocked later
        for mode in ("cp1", "ring"):
            specs.append(
                {
                    "name": "p3_%s_white_pearl_0.5b1m" % mode,
                    "probe_class_hint": "P3",
                    "hosts": ["white", "pearl"],
                    "num_domains": 2,
                    "dispatch_mode": mode,
                    "model_key": "qwen2-0.5b-1m",
                    "model_dirs": {"white": WHITE_05_1M, "pearl": PEARL_05_1M},
                    "lengths": P3_LENGTHS,
                    "repeat_lengths": [],
                    "expected_failure_lengths": [],
                    "reserve_mb": RESERVE,
                    "max_tokens": 1,
                    "http_url": BASE_URL,
                    "ports": {"coord": COORD_PORT, "w0": W0_PORT, "w1": W1_PORT, "http": HTTP_PORT},
                }
            )
    for spec in specs:
        print("=== probe config %s hosts=%s mode=%s model=%s lengths=%s ===" % (
            spec["name"], spec["hosts"], spec["dispatch_mode"], spec["model_key"], spec["lengths"]))
        run_config(spec)
    write_combined()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
}

# ---------------------------------------------------------------------------
# FR-1305: analyze -> summary.md + cmd.txt
# ---------------------------------------------------------------------------
run_analyze() {
    echo "=== 013 analyze: samples + report ==="
    "${PYTHON_BIN}" - "${RAW_DIR}" "${REPORT_DIR}" "${REPO_ROOT}" "${PROBE_DIR}" "${E2_RAW_DIR}" "${E3_RAW_DIR}" "${E5_RAW_DIR}" <<'PY'
import datetime
import json
import os
import sys

raw_dir, report_dir, repo_root, probe_dir, e2_raw, e3_raw, e5_raw = sys.argv[1:8]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

OUT = os.path.join(report_dir, "summary.md")


def load(name, default=None):
    path = os.path.join(raw_dir, name)
    if not os.path.isfile(path):
        return default
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def fi(v):
    if v is None:
        return "n/a"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def esc(v):
    return str(v).replace("|", "\\|").replace("\n", " ")


device_profile = load("device_profile.json", {"devices": []})
link_profile = load("link_profile.json", {"pairs": []})
timing = load("e2_timing_correction.json", {})
ledger = load("capacity_ledger.json", {"ledger": [], "strategy_comparison": []})
admission = load("admission_errors.json", {"summary": {}, "checks": []})
probe = load("probe/probe_results.json", {"configs": []})


def measured_parts():
    parts = []
    for d in device_profile.get("devices", []):
        host = d.get("host")
        measured = d.get("measured_raw_mib") or {}
        if not measured:
            parts.append("%s=n/a" % host)
            continue
        vals = ", ".join("%s %s MiB" % (k, fi(v)) for k, v in sorted(measured.items()))
        parts.append("%s: %s" % (host, vals))
    return "; ".join(parts)


def timing_wait_text():
    ring_arm = next((a for a in (timing.get("arms") or []) if a.get("arm") == "ring"), None)
    if not ring_arm:
        return "n/a"
    s = ring_arm.get("summary") or {}
    wm = (s.get("pre_enqueue_wait_ms") or {}).get("max")
    tm = (s.get("coordinator_ttft_ms") or {}).get("max")
    if not isinstance(wm, (int, float)) or not isinstance(tm, (int, float)):
        return "n/a"
    return "最长入队前等待 %.1f s，coordinator TTFT 最长 %.1f s" % (float(wm) / 1000.0, float(tm) / 1000.0)


def cfg_by_name(name):
    for c in probe.get("configs") or []:
        if c.get("name") == name:
            return c
    return {}


rows_ledger = ledger.get("ledger") or []
strat = ledger.get("strategy_comparison") or []
within_pos = []
below_ctx = []


def ledger_pick(host, model):
    for r in rows_ledger:
        if r.get("host") == host and r.get("model_key") == model:
            return r
    return {}

lines = []
w = lines.append

w("# 013 capacity-calibration — 设备/链路画像、计时修正、五要素账本与三类样例（E8 首批）")
w("")
w("- 生成时间（UTC）：%s" % datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
w("- 规格：`docs/specs/013-capacity-calibration/{spec,plan,tasks}.md`；脚本：`scripts/run_013_capacity_calibration.sh`")
w("- 原始产物（`raw/`，不入库）：`raw/profile/*`、`raw/device_profile.json`、`raw/link_profile.json`、`raw/e2_timing_correction.{json,md}`、`raw/timing/*`、`raw/capacity_ledger.{json,md}`、`raw/admission_errors.json`、`raw/checks/*`、`raw/probe/*`、`raw/samples.json`。本报告由 `PHASE=analyze` 从 raw 生成。")
w("")

# ---------------- 1 ----------------
w("## 1. 输入与拓扑")
w("")
w("| host | backend | device | memory total MiB | memory used MiB | memory free MiB | system RAM MiB | CPU | raw 规则 | 采集模型 |")
w("|---|---|---|---|---|---|---|---|---|---|")
for d in device_profile.get("devices", []):
    models = ", ".join(sorted((d.get("models") or {}).keys()))
    w("| {h} | {b} | {dev} | {mt} | {mu} | {mf} | {ram} | {cpu} | {rule} | {models} |".format(
        h=esc(d.get("host")), b=esc(d.get("backend")), dev=esc(d.get("device")),
        mt=fi(d.get("memory_total_mib")), mu=fi(d.get("memory_used_mib")), mf=fi(d.get("memory_free_mib")),
        ram=fi(d.get("system_ram_mib")), cpu=esc(d.get("cpu")), rule=esc(d.get("raw_capacity_rule")), models=esc(models)))
w("")
w("- 拓扑：本地 Mac（MPS，coordinator 不参与计算时仅客户端）↔ white RTX 4090（CUDA，100.118.253.68）↔ pearl RX 9060 XT（ROCm/HIP，100.111.242.55）↔ laptop RTX 4060（CUDA，100.96.154.1）。端口段 30010–30012 / 18193（与 004/005/008/009 不重叠）。")
w("- 数据来源分级：`measured`（本次真机探针/画像）、`existing_measured`（004/005/008/009 raw 复算）、`model_level`（公式与账本复算）、`mechanism_validation`、`blocked`；表内显式标注。")
w("- 模型几何来自各主机 `config.json` 与权重文件字节和（`raw/profile/device_<host>.json`），与 `experiments/bench/calibration.py` 注册表一致：Qwen2-0.5B / 0.5B-1M 24 层 × 2 kv_heads × 64 = 512 B/token/layer（12,288 B/token），Qwen2.5-3B 36×2×128 = 1024 B/token/layer（36,864 B/token），Qwen2.5-7B 28×4×128 = 2048 B/token/layer（57,344 B/token）。")
w("- 不可达/未纳入：sd-1、sd-2、v100-1/2、npu-910a、a100-4x 维持 blocked（沿用 009 审计，不重试）。")
w("")

# ---------------- 2 ----------------
w("## 2. 设备与链路画像（FR-1301）")
w("")
w("### 2.1 链路（`raw/link_profile.json`）")
w("")
if link_profile.get("pairs"):
    w("| pair | RTT from | RTT avg ms (min/max) | loss % | a→b MB/s | b→a MB/s | 方法/备注 |")
    w("|---|---|---|---|---|---|---|")
    for p in link_profile["pairs"]:
        rtt = (p.get("rtt") or {}).get("result") or {}
        bw = p.get("bandwidth") or {}
        ab = bw.get("a_to_b") or {}
        ba = bw.get("b_to_a") or {}

        def fmt_bw(x):
            if x.get("ok"):
                return "%s (%.2fs, %s B)" % (fi(x.get("mb_per_s")), float(x.get("seconds", 0)), fi(x.get("bytes")))
            return "error: %s" % (x.get("error", "n/a"))[:70]

        w("| {a}↔{b} | {f} | {avg} ({mn}/{mx}) | {loss} | {ab} | {ba} | {method} |".format(
            a=p.get("a"), b=p.get("b"), f=(p.get("rtt") or {}).get("from"),
            avg=fi(rtt.get("avg_ms", rtt.get("error"))), mn=fi(rtt.get("min_ms")), mx=fi(rtt.get("max_ms")),
            loss=fi(rtt.get("loss_pct")), ab=esc(fmt_bw(ab)), ba=esc(fmt_bw(ba)),
            method=esc(bw.get("note", ""))[:120]))
    w("")
    w("- RTT 为 `ping -c 3 -i 0.2`（macOS `-W 1000`，Linux `-W 1`）；带宽为 `ssh-pipe`（`dd bs=1048576 count=%s | ssh peer 'cat > /dev/null'`），墙钟含 ssh 建连开销，故为下界；`a→b` 表示数据从 a 流向 b。" % (link_profile["pairs"][0].get("bandwidth") or {}).get("stream_mib"))
    link_errors = []
    for p in link_profile["pairs"]:
        bw = p.get("bandwidth") or {}
        bad = []
        for direction in ("a_to_b", "b_to_a"):
            x = bw.get(direction) or {}
            if x and not x.get("ok"):
                bad.append("%s=%s" % (direction, (x.get("error") or "error")[:90]))
        if bad:
            link_errors.append("%s↔%s: %s" % (p.get("a"), p.get("b"), "; ".join(bad)))
    w("- 不同方法（iperf3 vs ssh-pipe）不混比；ssh 不通的方向如实记 error（%s），不伪造。" % (esc("；".join(link_errors)) if link_errors else "本次全部方向成功"))
    w("- 链路为 %s 快照：RTT 仅 3 次 ping 且 Tailscale 路径抖动明显（同一对链路在不同次画像中 avg/max 波动大），带宽为含建连开销的 ssh-pipe 下界；只作画像记录，不作为带宽扫描结论。" % (link_profile.get("captured_at") or "n/a"))
else:
    w("- 缺 `raw/link_profile.json`（未跑 `PHASE=profile`）；skipped。")
w("")
w("### 2.2 画像规则")
w("")
w("- CUDA（white/laptop）：raw = 采集时 free VRAM（`nvidia-smi`）；ROCm（pearl）：raw = total − used（`rocm-smi --showmeminfo vram --csv`）；MPS（Mac）：raw = 系统 RAM / 2（`rust/src/capacity.rs`，不扣权重）。")
w("- 实测握手 raw 来源（fold-in 自 E5/E2/013 探针 `GET /workers` 动态握手，多次取 min）：%s；未列入的模型为 `projected`（见 §4.1 `raw_source`），MPS 恒为 RAM/2。每次握手值可在 raw/profile 与 raw/probe/*/workers_before.json 回溯。" % esc(measured_parts()))
w("")

# ---------------- 3 ----------------
w("## 3. 端到端计时修正（FR-1302，E2 三臂复算）")
w("")
arms = timing.get("arms") or []
if arms:
    w("口径：`coordinator_ttft_ms = prefill_accepted − enqueued`（E2 原口径）；`client_perceived_ttft_ms = (enqueued − trace_arrival) + coordinator_ttft_ms`；`pre_enqueue_wait_ms = enqueued − trace_arrival`；`queue_ms = formed − enqueued`；`prefill_ms = prefill_accepted − formed`；`decode_ms = completed − prefill_accepted`；`service_ms = completed − enqueued`；`residual_ms = client_wall_ms − (pre_enqueue_wait + service)`（HTTP/时钟残差，仅信息项）。")
    w("")
    w("| arm | matched | TTFT coord p50 (ms) | TTFT client p50 (ms) | wait p50 | queue p50 | prefill p50 | decode p50 | service p50 | wall p50 | residual p50 | self-check |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        s = arm["summary"]
        chk = (timing.get("self_check") or {}).get(arm.get("arm"), {})
        w("| {name} | {n} | {tc} | {tcl} | {w} | {q} | {p} | {d} | {sv} | {wl} | {rs} | {ck} |".format(
            name=arm.get("arm"), n=arm.get("alignment", {}).get("matched"),
            tc=fi(s["coordinator_ttft_ms"]["p50"]), tcl=fi(s["client_perceived_ttft_ms"]["p50"]),
            w=fi(s["pre_enqueue_wait_ms"]["p50"]), q=fi(s["queue_ms"]["p50"]), p=fi(s["prefill_ms"]["p50"]),
            d=fi(s["decode_ms"]["p50"]), sv=fi(s["coordinator_service_ms"]["p50"]),
            wl=fi(s["client_wall_ms"]["p50"]), rs=fi(s["residual_ms"]["p50"]),
            ck=("ok" if chk.get("ok") else ("FAILED" if chk.get("ok") is False else "n/a"))))
    w("")
    w("- 自检：三臂复算 `coordinator_ttft_ms` 的 count/p50/p99 与原 bench report `latency.ttft_ms` 一致（`--check-bench-report` 通过）；原报告数字未被覆盖。")
    w("- 读法修正：E2 报告的 TTFT（coordinator 口径）不含入队前等待；ring 臂因请求串行占满两域，r00001–r00003 在 coordinator 协作循环外等待（本次复算：%s），客户端感知 TTFT 远大于 coordinator 口径。两口径并列，不相互替代。" % timing_wait_text())
    w("- 逐请求明细见 `raw/timing/<arm>.md` 与 `raw/e2_timing_correction.md`。")
else:
    w("- 缺 `raw/e2_timing_correction.json`（未跑 `PHASE=timing`）；skipped。")
w("")

# ---------------- 4 ----------------
w("## 4. 容量五要素账本、策略对比与准入误差（FR-1303）")
w("")
rows_ledger = ledger.get("ledger") or []
if rows_ledger:
    w("### 4.1 五要素账本（reserve=%s MiB，max_tokens=1；`kind=model_level`）" % fi((ledger.get("meta") or {}).get("reserve_mb")))
    w("")
    w("| host | model | weights MiB | raw MiB | raw_source | workspace MiB | kv_budget MiB | B/token | ledger ceiling | context limit | binding wall | effective max prompt | output growth 1→128 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows_ledger:
        og = r.get("output_growth_prompt_ceiling_tokens") or {}
        og_txt = " / ".join("%s: %s" % (k, fi(og.get(k))) for k in ("1", "2", "16", "128") if k in og)
        w("| {h} | {m} | {wt} | {raw} | {src} | {ws} | {kv} | {bt} | {lc} | {ctx} | {bind} | {eff} | {og} |".format(
            h=esc(r.get("host")), m=esc(r.get("model_key")), wt=fi(r.get("weights_mib")),
            raw=fi(r.get("raw_capacity_mib")), src=esc(r.get("raw_source")), ws=fi(r.get("workspace_mib")),
            kv=fi(r.get("kv_budget_mib")), bt=fi(r.get("bytes_per_token_all_layers")),
            lc=fi(r.get("ledger_prompt_ceiling_tokens")), ctx=fi(r.get("model_context_limit")),
            bind=esc(r.get("binding_wall")), eff=fi(r.get("effective_max_prompt_tokens")), og=esc(og_txt)))
    w("")
    w("- 说明：`workspace_mib` 是配置常量 `--activation-reserve-mb`（不是实测峰值；实测峰值见 §5 探针内存采样）；`output growth` 表示不同 max_tokens 下的账本 prompt 上限（每多 1 token 输出占用 `bytes_per_token_all_layers`）。")
    w("- 绑定墙：`ledger` = 可用 KV 账本先耗尽；`model_context` = 模型 `max_position_embeddings` 先耗尽；`tie` = 相等。四模型几何与权重字节见 §1。")

    w("")
    w("### 4.2 策略对比（单域 CP=1 / 均分 ring / 容量感知 ring / 安全拒绝）")
    w("")
    w("| devices | model | context | beyond_model_context | single CP=1 verdicts | ring_even | ring_capacity_aware | safe_reject |")
    w("|---|---|---|---|---|---|---|---|")
    strat = ledger.get("strategy_comparison") or []
    for s in strat:
        if s.get("status"):
            w("| {d} | {m} | n/a | n/a | {st} | n/a | n/a | n/a |".format(
                d="+".join(s.get("devices") or []), m=s.get("model_key"), st=esc(s.get("status"))))
            continue
        for row in s.get("scan") or []:
            cp1 = row.get("cp1") or {}
            if isinstance(cp1, dict) and cp1 and "verdict" in cp1:
                cp1_txt = "%s: %s" % ("+".join(s.get("devices") or []), cp1.get("verdict"))
            else:
                cp1_txt = "; ".join("%s=%s" % (k, v.get("verdict")) for k, v in cp1.items())
            re_ = row.get("ring_even") or {}
            ra = row.get("ring_capacity_aware") or {}
            w("| {d} | {m} | {ctx} | {bc} | {cp1} | {re} | {ra} | {sr} |".format(
                d="+".join(s.get("devices") or []), m=s.get("model_key"), ctx=fi(row.get("context")),
                bc=fi(row.get("beyond_model_context")), cp1=esc(cp1_txt),
                re=esc(re_.get("verdict", "n/a")), ra=esc(ra.get("verdict", "n/a")),
                sr=fi(row.get("safe_reject"))))
    w("")
    w("- 超过 `context_limit` 的档位标 `beyond_model_context=true`：属于模型级限制，多域不能解决（应由策略安全拒绝；本次 P2 32769 实测仍触发 worker panic，见 §5.2 与 §6）。")
    w("- 单域集合只列 CP=1；两域集合复用 `capacity.py` 同构模型（均分与容量感知切分、冻结解码分配）。")
    for s in strat:
        if s.get("status"):
            continue
        devs = s.get("devices") or []
        for row in s.get("scan") or []:
            if row.get("beyond_model_context"):
                continue
            cp1 = row.get("cp1") or {}
            if isinstance(cp1, dict) and "verdict" in cp1:
                cp1_verdicts = [cp1.get("verdict")]
            else:
                cp1_verdicts = [v.get("verdict") for v in cp1.values() if isinstance(v, dict)]
            re_ = (row.get("ring_even") or {}).get("verdict")
            ra = (row.get("ring_capacity_aware") or {}).get("verdict")
            if cp1_verdicts and all(v == "rejected" for v in cp1_verdicts) and "accepted" in (re_, ra):
                within_pos.append("%s/%s@%s" % ("+".join(devs), s.get("model_key"), row.get("context")))
    for r in rows_ledger:
        lc = r.get("ledger_prompt_ceiling_tokens")
        ctx = r.get("model_context_limit")
        if isinstance(lc, (int, float)) and isinstance(ctx, (int, float)) and lc < ctx:
            below_ctx.append("%s/%s（ledger ceiling %s < ctx %s，binding=%s）" % (
                r.get("host"), r.get("model_key"), fi(lc), fi(ctx), esc(r.get("binding_wall"))))
    w("- 派生观察（上下文内物理容量正窗口）：所有设备组合中，`beyond_model_context=false` 且所有单域 CP=1 拒绝、`ring_even`/`ring_capacity_aware` 至少一者接受的档位计数 = **%d**%s。" % (
        len(within_pos), ("（%s）" % esc("；".join(within_pos[:5]))) if within_pos else ""))
    w("- 账本上限低于模型上下文的单域记录：%s。其中 laptop 0.5B-1M 单域 ledger 先耗尽，但 white/pearl 单域 CP=1 已覆盖完整 1M 上下文；pearl 7B 账本为 0，但 white 单域 CP=1 覆盖 32k 上下文；当前库存（设备×模型×共享模型）在模型上下文内没有 ① 物理容量正窗口，E3/当前账本 Mac+laptop 两域窗口（567,977–976,638 tokens，E3 历史至 991,998）全部超出 Qwen2-0.5B 的 131,072 上下文，属模型级结论。" % (esc("；".join(below_ctx)) if below_ctx else "无"))

    w("")
    w("### 4.3 准入预测误差（真实 coordinator 日志核对）")
    w("")
    summ = admission.get("summary") or {}
    w("- 汇总：checked=%s，mismatches=%s，skipped=%s，unparsed=%s，prediction_error_rate=%s。" % (
        fi(summ.get("total_checked")), fi(summ.get("total_mismatches")), fi(summ.get("total_skipped")),
        fi(sum(c.get("unparsed_admission_lines", 0) for c in summ.get("checks", []))), fi(summ.get("prediction_error_rate"))))
    w("")
    w("| check | log | checked | mismatches | skipped | unparsed | status | note |")
    w("|---|---|---|---|---|---|---|---|")
    for c in admission.get("checks") or []:
        w("| {n} | {l} | {c} | {m} | {s} | {u} | {st} | {note} |".format(
            n=esc(c.get("name")), l=esc(os.path.relpath(c.get("log", ""), repo_root) if c.get("log") else "n/a"),
            c=fi(c.get("checked")), m=fi(c.get("mismatches")), s=fi(c.get("skipped")),
            u=fi(c.get("unparsed_admission_lines")), st=esc(c.get("status")), note=esc(c.get("note", ""))))
    w("")
    w("- 预测误差 = mismatches / checked；缺失日志标 skipped（不伪造）。新探针日志核对结果按实际 `GET /workers` 动态 raw 与模型几何计算。")
else:
    w("- 缺 `raw/capacity_ledger.json`（未跑 `PHASE=ledger`）；skipped。")
w("")

# ---------------- 5 ----------------
w("## 5. 真机探针与三类样例（FR-1304，E8 首批）")
w("")
configs = probe.get("configs") or []
if configs:
    for cfg in configs:
        w("### 5.%s 探针配置 `%s`（%s）" % (configs.index(cfg) + 1, cfg.get("name"), cfg.get("status")))
        w("")
        spec = cfg.get("spec") or {}
        w("- hosts=%s，mode=%s，model=%s，reserve=%s MiB，lengths=%s，repeat=%s，expected_failure=%s，status=%s%s" % (
            spec.get("hosts"), spec.get("dispatch_mode"), spec.get("model_key"), fi(spec.get("reserve_mb")),
            spec.get("lengths"), spec.get("repeat_lengths"), spec.get("expected_failure_lengths"),
            cfg.get("status"), ("，blocked_reason=" + esc(cfg.get("blocked_reason"))) if cfg.get("blocked_reason") else ""))
        rows = cfg.get("rows") or []
        if rows:
            w("")
            w("| seq | length | kind | status | HTTP | finish | usage prompt/comp | wall ms | prefill ms | decode ms | service ms | TTFT coord ms | admission | worker_panic | error |")
            w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                usage = r.get("usage") or {}
                w("| {seq} | {ln} | {k} | {st} | {http} | {fin} | {pt}/{ct} | {wl} | {pf} | {dc} | {sv} | {tt} | {adm} | {wp} | {err} |".format(
                    seq=r.get("seq"), ln=r.get("length"), k=r.get("kind"), st=r.get("status"),
                    http=fi(r.get("http_code")), fin=esc(r.get("finish_reason")), pt=fi(usage.get("prompt_tokens")),
                    ct=fi(usage.get("completion_tokens")), wl=fi(r.get("wall_ms")), pf=fi(r.get("prefill_ms")),
                    dc=fi(r.get("decode_ms")), sv=fi(r.get("coordinator_service_ms")),
                    tt=fi(r.get("coordinator_ttft_ms")), adm=esc(r.get("admission_status", "n/a")),
                    wp=("yes" if r.get("worker_panic") else "no"), err=esc(r.get("error") or "")))
            det = cfg.get("determinism") or []
            if det:
                w("")
                w("- 确定性复跑：%s。" % ", ".join("seq %s repeat_of %s matches_first=%s" % (d.get("seq"), d.get("repeat_of_seq"), d.get("matches_first")) for d in det))
        mem = cfg.get("memory") or {}
        if mem:
            w("")
            for h, m in mem.items():
                w("- 内存采样（%s，间隔约 %ss，样本 %s）：baseline=%s MiB，peak=%s MiB，end=%s MiB，peak−baseline=%s MiB。" % (
                    h, fi(m.get("interval_s")), fi(m.get("samples")), fi(m.get("baseline_mib")),
                    fi(m.get("peak_mib")), fi(m.get("end_mib")), fi(m.get("peak_minus_baseline_mib"))))
        rel = cfg.get("release") or {}
        if rel:
            resid = rel.get("residual_after_stop_mib")
            if isinstance(resid, dict):
                resid_txt = ", ".join("%s=%s MiB" % (k, fi(v)) for k, v in sorted(resid.items()))
            else:
                resid_txt = fi(resid)
            pids = rel.get("remote_pids_after_stop")
            if isinstance(pids, dict):
                pids_txt = ", ".join("%s=%s" % (k, (v if v else "none")) for k, v in sorted(pids.items()))
            else:
                pids_txt = esc(str(pids))
            w("- 释放检查（cleanup_confirmed=%s）：metrics_after active/queued=%s/%s（idle_after=%s）；workers before/after caps=%s/%s（restored=%s）；stop 后显存相对服务前=%s；残留进程=%s。" % (
                fi(rel.get("cleanup_confirmed")),
                fi((rel.get("metrics_after") or {}).get("active_requests")),
                fi((rel.get("metrics_after") or {}).get("queued_requests")),
                fi(rel.get("idle_after")), fi(rel.get("workers_before_capacities_mib")),
                fi(rel.get("workers_after_capacities_mib")), fi(rel.get("capacity_restored")),
                resid_txt, pids_txt))
        wlc = cfg.get("worker_log_checks") or {}
        for lname, wc in wlc.items():
            ex = " / ".join((wc.get("excerpt") or [])[:2])
            w("- worker 日志检查（%s）：panic_detected=%s，prompt_too_long=%s；摘录：%s" % (
                lname, fi(wc.get("panic_detected")), fi(wc.get("prompt_too_long")), esc(ex)))
        panic_rows = [r for r in (cfg.get("rows") or []) if r.get("worker_panic")]
        if panic_rows:
            w("- 注：失败请求（length=%s）触发 worker panic，由 coordinator 返回错误；客户端可见错误且 KV 释放，但并非进程级安全拒绝（见 §5.%s 与诚实边界）。" % (
                ",".join(str(r.get("length")) for r in panic_rows), len(configs) + 1))
        w("")

    # ---- three sample classes ----
    w("### 5.%d 三类可复查样例归类" % (len(configs) + 1))
    w("")
    samples = []

    def add_sample(cls, cause, kind, evidence, conclusion):
        samples.append({
            "class": cls, "cause": cause, "kind": kind, "evidence": evidence, "conclusion": conclusion,
        })

    by_name = {c.get("name"): c for c in configs}
    # P1 rows -> class 2 both-can + class 1 model context boundary info
    p1 = by_name.get("p1_white_0.5b1m")
    if p1 and p1.get("rows"):
        ok_rows = [r for r in p1["rows"] if r.get("status") == "ok" and r.get("kind") == "ladder"]
        if ok_rows:
            ev = "; ".join("len %s prefill=%s ms wall=%s ms" % (r["length"], fi(r.get("prefill_ms")), fi(r.get("wall_ms"))) for r in ok_rows)
            add_sample(2, "单域与两域账本都可容纳（账本上限远大于模型上下文）", "measured", "probe:p1_white_0.5b1m (%s)" % ev,
                       "white 单域 0.5B-1M 在 %s 全部 HTTP 200、usage 匹配、finish_reason 合法；单域已足够，无需合作" % ",".join(str(r["length"]) for r in ok_rows))
    # P2 rows -> success + expected model-context failure
    p2 = by_name.get("p2_white_3b")
    if p2 and p2.get("rows"):
        for r in p2["rows"]:
            if r.get("kind") == "ladder" and r.get("status") == "ok":
                add_sample(2, "单域可容纳（3B 512）", "measured",
                           "probe:p2_white_3b len=%s prefill=%s ms service=%s ms" % (r["length"], fi(r.get("prefill_ms")), fi(r.get("coordinator_service_ms"))),
                           "3B 512 token 单域成功，与账本预测一致")
            if r.get("expected_failure"):
                p2_rel = p2.get("release") or {}
                p2_metrics = p2_rel.get("metrics_after") or {}
                p2_wlc = p2.get("worker_log_checks") or {}
                panic = bool(r.get("worker_panic"))
                if panic:
                    add_sample(1, "模型长度限制（prompt %s > max_position_embeddings 32768；容量准入 accepted，但 worker panic）" % fi(r.get("length")), "measured",
                               "probe:p2_white_3b len=%s http=%s finish=%s error=%s admission=%s worker_panic=%s；worker_log prompt_too_long=%s；release cleanup_confirmed=%s residual=%s；metrics failed_requests=%s" % (
                                   r["length"], fi(r.get("http_code")), esc(r.get("finish_reason")), esc(r.get("error")),
                                   esc(r.get("admission_status", "n/a")), fi(r.get("worker_panic")),
                                   fi(next((v.get("prompt_too_long") for v in p2_wlc.values() if v.get("prompt_too_long") is not None), None)),
                                   fi(p2_rel.get("cleanup_confirmed")), fi(p2_rel.get("residual_after_stop_mib")),
                                   fi(p2_metrics.get("failed_requests"))),
                               "客户端收到错误且请求后 KV 释放/无残留（cleanup_confirmed=%s），但 worker 在 `src/distributed/worker.rs:273` panic（非进程级安全拒绝），metrics failed_requests=%s；多域协作不能解决模型长度限制，进程级安全拒绝需后续 Rust 规格" % (
                                   fi(p2_rel.get("cleanup_confirmed")), fi(p2_metrics.get("failed_requests"))))
                else:
                    add_sample(1, "模型长度限制（prompt 32769 > max_position_embeddings 32768）", "measured",
                               "probe:p2_white_3b len=%s http=%s error=%s" % (r["length"], fi(r.get("http_code")), esc(r.get("error"))),
                               "超模型上下文被拒绝（安全拒绝）；多域协作不能解决模型长度限制")
    # P3 rows -> cp1 vs ring compare
    p3_cp1 = by_name.get("p3_cp1_white_pearl_0.5b1m")
    p3_ring = by_name.get("p3_ring_white_pearl_0.5b1m")
    def rows_by_len(cfg, kind="ladder"):
        if not cfg:
            return {}
        return {r.get("length"): r for r in cfg.get("rows") or [] if r.get("kind") == kind}
    cp1_map, ring_map = rows_by_len(p3_cp1), rows_by_len(p3_ring)
    for ln in sorted(set(cp1_map) | set(ring_map)):
        rc, rr = cp1_map.get(ln), ring_map.get(ln)
        if not rc or not rr:
            continue
        if rc.get("status") == "ok" and rr.get("status") == "ok":
            cp1_ms = rc.get("coordinator_service_ms") or rc.get("wall_ms")
            ring_ms = rr.get("coordinator_service_ms") or rr.get("wall_ms")
            slower = isinstance(cp1_ms, (int, float)) and isinstance(ring_ms, (int, float)) and ring_ms > cp1_ms
            cls = 3 if slower else 2
            cause = "合作无收益/负收益（ring 服务时间 %.1f ms ≥ cp1 %.1f ms）" % (ring_ms, cp1_ms) if slower else "两域协作有收益"
            add_sample(cls, cause, "measured",
                       "probe:p3_cp1 vs p3_ring len=%s (service %s vs %s ms, prefill %s vs %s ms)" % (
                           ln, fi(rc.get("coordinator_service_ms")), fi(rr.get("coordinator_service_ms")),
                           fi(rc.get("prefill_ms")), fi(rr.get("prefill_ms"))),
                       "两臂均成功；%s" % ("单域 cp1 更快，合作不划算（应独立/回退单域）" if slower else "ring 更快，按长度选择协作"))
        elif rc.get("status") == "ok" and rr.get("status") != "ok":
            add_sample(3, "合作失败/超时（ring len=%s: %s）" % (ln, rr.get("error")), "measured",
                       "probe:p3_cp1 ok vs p3_ring failure len=%s" % ln,
                       "单域独立可完成时不应退回合作，应走单域/拒绝合作")
    # Existing E2/E3 evidence (not fresh probes)
    add_sample(3, "合作无收益/负收益（E2：两域 ring vs cp1）", "existing_measured",
               "reports/005-e2-dispatch-comparison/summary.md：goodput ring 0.020 / cp1 0.555 / adaptive 0.875 req/s；TTFT p50 39460/1570/934 ms",
               "全部请求单域可容纳时，静态 ring 将串行且通信主导，劣于 cp1；独立单域/回退是正确决策")
    add_sample(3, "单域已足够（E5：white 4090 单域）", "existing_measured",
               "reports/009-e5-homogeneous-baseline/summary.md：goodput 1.9259/s，TTFT p50 24.50 ms，峰值有效容量 20870 MiB",
               "强单域可满足时无需多域合作；多域只在单域不可行或并行收益超过通信代价时考虑")
    e3_pair = next((s for s in strat if s.get("devices") == ["mac", "laptop"] and s.get("model_key") == "qwen2-0.5b" and not s.get("status")), {})
    e3_ceil = e3_pair.get("ceilings") or {}
    e3_cp1 = e3_ceil.get("cp1_by_domain") or []
    e3_raw = ", ".join(fi(x.get("raw_capacity_mib")) for x in e3_cp1)
    e3_cp1_max = max([x.get("max_prompt_tokens") for x in e3_cp1 if isinstance(x.get("max_prompt_tokens"), (int, float))] or [None]) if e3_cp1 else None
    add_sample(1, "物理容量不足（模型级：单域 CP=1 上限 < 两域容量感知上限）", "model_level",
               "reports/008-e3-capacity-scan/summary.md（E3 历史 raw [8192,6587]，ceiling 567,977/848,041/991,998）与当前 raw/capacity_ledger.json 复算（raw [%s]，CP=1 max=%s / ring_even=%s / ring_capacity_aware=%s tokens）" % (
                   e3_raw, fi(e3_cp1_max), fi(e3_ceil.get("ring_even_max_prompt_tokens")), fi(e3_ceil.get("ring_capacity_aware_max_prompt_tokens"))),
               "单域账本拒绝而两域容量感知接受的长度区间存在（当前复算 568k–%s），但全部超过 Qwen2-0.5B 模型上下文 131,072（beyond_model_context=true）；当前库存上下文内无此类正窗口（见 §4.2 派生观察），属模型级结论，不能作为 ① 物理容量真机正样例" % fi(e3_ceil.get("ring_capacity_aware_max_prompt_tokens")))
    def ledger_pick(host, model):
        for r in rows_ledger:
            if r.get("host") == host and r.get("model_key") == model:
                return r
        return {}
    lap1m = ledger_pick("laptop", "qwen2-0.5b-1m")
    pearl7 = ledger_pick("pearl", "qwen2.5-7b-instruct")
    add_sample(1, "物理容量不足（当前设备×模型库存：上下文内无单域拒绝→多域接受正窗口）", "model_level",
               "raw/capacity_ledger.json strategy_comparison：within_ctx_positive_windows=%d；账本低于 ctx：%s" % (
                   len(within_pos), "; ".join(below_ctx) if below_ctx else "无"),
               "laptop 0.5B-1M 单域 ledger ceiling %s < ctx %s，但 white/pearl 单域 CP=1 覆盖完整 1M 上下文；pearl 7B 单域 ledger ceiling %s（binding=%s），但 white 单域 CP=1 覆盖 32k 上下文；需新增受限显存设备或模型共享组合才能构造 ① 物理容量实测正样例" % (
                   fi(lap1m.get("ledger_prompt_ceiling_tokens")), fi(lap1m.get("model_context_limit")),
                   fi(pearl7.get("ledger_prompt_ceiling_tokens")), esc(pearl7.get("binding_wall"))))
    p2_has_failure = bool(p2 and any(r.get("expected_failure") for r in p2.get("rows") or []))
    if not p2_has_failure:
        add_sample(1, "模型长度限制（多域不能解决）", "model_level",
                   "raw/capacity_ledger.json 绑定墙 model_context（32,768）",
                   "多域协作不改变 max_position_embeddings；必须拒绝并给出原因")
    add_sample(1, "暂时繁忙 / 配置限额", "blocked",
               "013 未构造：E2 实测 busy 表现为排队（%s）而非拒绝；提高 reserve 的人为缩减预算仅属 mechanism_validation，本次未执行" % timing_wait_text(),
               "优先级/等待/回退策略留待 016；不在 013 伪造真机样例")
    samples_doc = {
        "schema": "hcp-013-samples-v0",
        "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "samples": samples,
    }
    with open(os.path.join(raw_dir, "samples.json"), "w", encoding="utf-8") as fh:
        json.dump(samples_doc, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")

    w("| class | cause | kind | evidence | conclusion |")
    w("|---|---|---|---|---|")
    for s in samples:
        w("| %s | %s | %s | %s | %s |" % (s["class"], esc(s["cause"]), s["kind"], esc(s["evidence"]), esc(s["conclusion"])))
    w("")
    w("- 三类定义：① 单域不能→多域能（并区分原因：物理容量不足/配置限额/模型长度限制/暂时繁忙）；② 都能→比较时延/吞吐/占用（允许无收益）；③ 合作得不偿失→独立/等待/回退/拒绝。")
    w("- 本批真机样例仅覆盖 ② 与 ③ 的实测（white 单域、white+pearl 两域），① 中物理容量不足为模型级（当前库存上下文内无正窗口）、模型长度限制为实测（P2 32769：客户端错误+KV 释放但 worker panic，非进程级安全拒绝），配置限额与暂时繁忙未构造真机样例，列入诚实边界。")
else:
    w("- 缺 `raw/probe/probe_results.json`（未跑 `PHASE=probe`）；skipped。")
w("")

# ---------------- 6 ----------------
w("## 6. 结论摘要与诚实边界")
w("")
w("- 画像：4 台可达设备（Mac MPS / white 4090 CUDA / pearl RX 9060 XT ROCm / laptop 4060 CUDA）与 6 对链路（RTT + ssh-pipe 双向，ssh 不通方向记 error）落盘 `raw/device_profile.json`、`raw/link_profile.json`。")
w("- 计时：E2 三臂复算通过原 bench report 自检；`coordinator_ttft_ms` 与 `client_perceived_ttft_ms` 两口径并列，后者把入队前等待计入客户端体验（%s）；原报告数字未被覆盖。" % timing_wait_text())
w("- 账本：%d 条设备×模型五要素齐全（reserve=%s MiB、max_tokens=1）：white 0.5B-1M raw %s MiB（binding=%s，ceiling %s / ctx %s）；white 3B raw %s（ceiling %s / ctx %s，binding=%s）；laptop 0.5B raw %s（ceiling %s / ctx %s）；laptop 0.5B-1M raw %s（ceiling %s / ctx %s，binding=%s，effective %s）；Mac MPS raw %s（RAM/2）。当前库存上下文内单域全拒→多域接受的物理容量正窗口数 = %d；账本低于上下文仅 %s。" % (
    len(rows_ledger), fi((ledger.get("meta") or {}).get("reserve_mb")),
    fi(ledger_pick("white", "qwen2-0.5b-1m").get("raw_capacity_mib")), esc(ledger_pick("white", "qwen2-0.5b-1m").get("binding_wall")),
    fi(ledger_pick("white", "qwen2-0.5b-1m").get("ledger_prompt_ceiling_tokens")), fi(ledger_pick("white", "qwen2-0.5b-1m").get("model_context_limit")),
    fi(ledger_pick("white", "qwen2.5-3b-instruct").get("raw_capacity_mib")), fi(ledger_pick("white", "qwen2.5-3b-instruct").get("ledger_prompt_ceiling_tokens")),
    fi(ledger_pick("white", "qwen2.5-3b-instruct").get("model_context_limit")), esc(ledger_pick("white", "qwen2.5-3b-instruct").get("binding_wall")),
    fi(ledger_pick("laptop", "qwen2-0.5b").get("raw_capacity_mib")), fi(ledger_pick("laptop", "qwen2-0.5b").get("ledger_prompt_ceiling_tokens")),
    fi(ledger_pick("laptop", "qwen2-0.5b").get("model_context_limit")),
    fi(ledger_pick("laptop", "qwen2-0.5b-1m").get("raw_capacity_mib")), fi(ledger_pick("laptop", "qwen2-0.5b-1m").get("ledger_prompt_ceiling_tokens")),
    fi(ledger_pick("laptop", "qwen2-0.5b-1m").get("model_context_limit")), esc(ledger_pick("laptop", "qwen2-0.5b-1m").get("binding_wall")),
    fi(ledger_pick("laptop", "qwen2-0.5b-1m").get("effective_max_prompt_tokens")),
    fi(ledger_pick("mac", "qwen2-0.5b").get("raw_capacity_mib")),
    len(within_pos), esc("；".join(below_ctx)) if below_ctx else "无"))
adm_summ = admission.get("summary") or {}
w("- 准入预测误差：来自 004/005/008 与本次探针真实 coordinator 日志，total checked=%s / mismatches=%s / skipped=%s / error_rate=%s（mismatches 必须为 0，否则脚本非零退出）；P2 32769 在准入处记为 accepted，失败发生在 worker 模型位置检查，预测误差不覆盖模型长度拒绝策略。" % (
    fi(adm_summ.get("total_checked")), fi(adm_summ.get("total_mismatches")), fi(adm_summ.get("total_skipped")), fi(adm_summ.get("prediction_error_rate"))))
p2_cfg = cfg_by_name("p2_white_3b")
p2_panic = any(r.get("worker_panic") for r in p2_cfg.get("rows") or [])
p2_metrics = (p2_cfg.get("release") or {}).get("metrics_after") or {}
w("- 探针：P1 white 单域 0.5B-1M ladder、P2 white 单域 3B 512+32769、P3 white+pearl 两域 0.5B-1M cp1 vs ring 按实际执行结果记录（失败/超时/blocked 如实保留）；每档含 HTTP/finish_reason/usage/trace 阶段/峰值显存/释放检查/确定性复跑。%s" % (
    "P2 32769 实测客户端收到错误、请求后 KV 释放/cleanup_confirmed 且显存恢复，但 worker 在 `worker.rs:273` panic（非进程级安全拒绝，metrics failed_requests=%s）。" % fi(p2_metrics.get("failed_requests")) if p2_panic else "P2 32769 行为见 §5.2。"))
w("")
w("### 诚实边界")
w("")
w("1. **零 Rust 改动**：013 只新增 Python 脚本/模块与规格文档；行为与协议未变。")
w("2. **不上 bench 套件/数据集**：RULER、LongBench v2、InfiniteBench、NIAH、ShareGPT/Azure trace 等仅在规格与后续材料清单中列出需求，本批未安装/运行；结论限定于协议正确性、容量账本与模型级/实测时延，不声称语义质量。")
w("3. **模型级 ≠ 实测**：账本 ceiling、两域容量感知/均分上限是模型级（`kind=model_level`）；探针只验证到 P1/P2/P3 的档位（512/4096/32768/32769），未在 60 万/100 万 token 上做物理实测（环注意力 O(T²) 计算与 2048 chunk 的物理可达墙）。")
w("4. **物理容量不足样例**：本批无单域物理容量拒绝的真机样例；当前设备×模型库存上下文内无单域拒绝→多域接受正窗口（§4.2 派生观察），E3 两域窗口超出 Qwen2-0.5B 上下文，仅作 `model_level` 证据。")
w("5. **配置限额/暂时繁忙**：未构造人为缩减预算（reserve 调大）的机制验证样例；E2 busy 表现为排队等待（%s）而非拒绝。" % timing_wait_text())
w("6. **峰值显存**：来自远端 0.3 s 间隔采样（`mem_samples_*.txt`），短时尖峰可能漏采；报告记录样本数与基线/峰值/结束值，不当作精确峰值。")
w("7. **投影 raw**：未实测握手的模型（如 laptop 0.5B-1M、pearl 3B/7B）标 `projected(...)`，overhead 取同设备已实测模型的差值或采集时 idle used；不伪造实测。")
w("8. **链路方法**：带宽用 ssh-pipe（含建连开销，下界），与 E4 的 ring 有效带宽（145.438 kB/s）不同方法，不混比；RTT 为 3 次 ping。")
w("9. **3B 32769 实测行为（重要）**：模型长度限制下客户端收到错误、请求后 KV 释放且 cleanup_confirmed=true、显存恢复；但 worker 在 `src/distributed/worker.rs:273` panic（主线程 `:279` 再次 panic），并非进程级安全拒绝；`metrics_after.failed_requests=%s`（未计为 failed）。多域不改变 max_position_embeddings；进程级安全拒绝需后续 Rust 规格修复。" % fi(p2_metrics.get("failed_requests")))
w("10. **准入日志边界**：P2 32769 在 coordinator 准入处记为 accepted（容量账本内），失败发生在 worker 模型位置检查；因此预测误差 0 仅说明容量准入公式与真实日志一致，不覆盖模型长度限制的拒绝策略与 failed 指标口径。")
w("")
text = "\n".join(lines) + "\n"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(text)
print("wrote report: %s (%d lines)" % (OUT, len(lines)))
PY

    local commit now_utc
    commit="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    now_utc="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    cat > "${REPORT_DIR}/cmd.txt" <<EOF
# 013 capacity-calibration — 复跑命令与实验环境
# 运行时间（UTC）: ${now_utc}；脚本 PHASE=${PHASE}
# 代码基线: ${commit}（013 只新增 Python/脚本/文档，零 Rust 改动）
# 原始产物写入 reports/013-capacity-calibration/raw/（不入库）；提交物为 summary.md + cmd.txt。

## 0. 输入与拓扑
#   Mac MPS（本机）: ${MAC_MODEL_DIR}
#   white CUDA RTX 4090: ${WHITE_ADDR}（repo ${WHITE_REPO}；模型 Qwen2-0.5B / Qwen2-0.5B-1M / Qwen2.5-3B-Instruct / Qwen2.5-7B-Instruct）
#   pearl ROCm RX 9060 XT: ${PEARL_ADDR}（repo ${PEARL_REPO}；模型 Qwen2-0.5B-1M / Qwen2.5-3B-Instruct / Qwen2.5-7B-Instruct）
#   laptop CUDA RTX 4060: ${LAPTOP_ADDR}（快照 /tmp/hcp-m0.3-src；模型 Qwen2-0.5B / Qwen2-0.5B-1M）
#   端口: coordinator=${COORD_PORT} w0=${W0_PORT} w1=${W1_PORT} http=${HTTP_PORT}；reserve=${RESERVE} MiB
#   模型几何: Qwen2-0.5B(-1M) 24x2x64 -> 12288 B/token; Qwen2.5-3B 36x2x128 -> 36864 B/token; Qwen2.5-7B 28x4x128 -> 57344 B/token

## 1. 静态检查
cd ${REPO_ROOT}
bash -n scripts/run_013_capacity_calibration.sh
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'

## 2. 画像阶段（设备 + 链路，需 4 台可达）
PHASE=profile bash scripts/run_013_capacity_calibration.sh
# -> raw/profile/device_<host>.json, link_pairs.json, device_entries.json, ping_*.txt
# -> raw/device_profile.json, raw/link_profile.json

## 3. 计时修正阶段（离线）
PHASE=timing bash scripts/run_013_capacity_calibration.sh
# -> raw/timing/{ring,cp1,adaptive}.{json,md} + raw/e2_timing_correction.{json,md}

## 4. 账本与准入误差阶段（离线）
PHASE=ledger bash scripts/run_013_capacity_calibration.sh
# -> raw/capacity_ledger.{json,md} + raw/admission_errors.json + raw/checks/*.json

## 5. 真机探针阶段（E8 首批）
PHASE=probe bash scripts/run_013_capacity_calibration.sh
# 本次 env: RUN_PROBE=${RUN_PROBE} P1_LENGTHS="${P1_LENGTHS}" P2_LENGTHS="${P2_LENGTHS}" P3_LENGTHS="${P3_LENGTHS}" RESERVE=${RESERVE}
# -> raw/probe/<name>/{config,rows,workers_before,workers_after,metrics_after,coordinator.log,worker*.log,coord_trace.jsonl,mem_samples_*.txt}
# -> raw/probe/probe_results.json

## 6. 分析阶段（离线）
SKIP_PROBE=1 PHASE=analyze bash scripts/run_013_capacity_calibration.sh
# 或整链：PHASE=all bash scripts/run_013_capacity_calibration.sh（SKIP_PROBE=1 复用已有 probe raw）
# -> reports/013-capacity-calibration/{summary.md,cmd.txt}
EOF
    echo "wrote cmd.txt: ${REPORT_DIR}/cmd.txt"
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
case "${PHASE}" in
    profile)
        run_profile
        ;;
    timing)
        run_timing
        ;;
    ledger)
        run_ledger
        ;;
    probe)
        run_probe
        ;;
    analyze)
        run_analyze
        ;;
    all)
        run_profile
        if [ "${SKIP_PROBE}" != "1" ]; then
            run_probe
            # refresh device profile to fold in probe-measured handshake raw capacities
            run_profile
        fi
        run_timing
        run_ledger
        run_analyze
        ;;
    *)
        echo "usage: PHASE=profile|timing|ledger|probe|analyze|all bash scripts/run_013_capacity_calibration.sh" >&2
        echo "  env: SKIP_PROBE=1 RUN_PROBE=all|white|p1|p2|p3 P1_LENGTHS=... RESERVE=1536" >&2
        exit 2
        ;;
esac

echo "=== 013 phase ${PHASE} done (raw: ${RAW_DIR}) ==="
