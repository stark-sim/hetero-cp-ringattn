#!/usr/bin/env bash
# 008 FR-803 / S8-3: E3 capacity boundary scan (1-domain vs 2-domain CP),
# admission log checks, and reachable-length physical probe on the two-domain
# deployment: Mac MPS (coordinator + worker 0) + laptop RTX 4060 CUDA (worker 1)
# via the non-destructive /tmp/hcp-m0.3-src source snapshot on the laptop.
#
# Usage:
#   bash scripts/run_e3_capacity_scan.sh                 # PHASE=all
#   PHASE=model bash scripts/run_e3_capacity_scan.sh     # offline: scan + log checks
#   PHASE=probe bash scripts/run_e3_capacity_scan.sh     # physical probe (two-domain, ssh)
#   PHASE=analyze bash scripts/run_e3_capacity_scan.sh   # report from existing raw
#   SKIP_PROBE=1 PHASE=analyze bash scripts/run_e3_capacity_scan.sh
#
# Outputs (raw/ is git-ignored via reports/**/raw/):
#   raw/e3_capacity_scan.{json,md}            model scan (FR-801)
#   raw/checks/*.json + manifest.tsv          per-log capacity-check results
#   raw/e3_capacity_checks.json               admission log checks bundle (FR-802)
#   raw/e3_probe_workers.json                 dynamic handshake capacities (GET /workers)
#   raw/e3_probe_results.json                 probe rows (schema e3-probe-v0)
#   raw/e3_capacity_scan_measured.{json,md}   rescan with measured handshake raw
#   reports/008-e3-capacity-scan/summary.md   committed report (5 sections)
#   reports/008-e3-capacity-scan/cmd.txt      committed rerun recipe
#
# Honest scope notes (see docs/specs/008-e3-capacity-scan/spec.md S4):
#   * Zero Rust changes: the Python model recomputes and cross-checks Rust
#     admission logs; mismatches are recorded, never patched in Rust here.
#   * Default probe ladder is 512..4096; an extended ladder may reach the CP=1
#     single-request 32k anchor (S8-3x measured 32,768 in 359s on MPS). Beyond
#     the highest probed rung (and for any batching / CP=2 ring at 30k+) the
#     conclusions stay model-level: the model context wall is 131072 and the
#     Tailscale ring bandwidth is 0.1-0.2 MB/s.
#   * Probe: sequential ladder (optional PROBE_CONCURRENCY=2 pair per length),
#     max_tokens=1, one attempt per rung; any failure/timeout/crash stops the
#     ladder and is recorded honestly (no retry, no hiding).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-008-e3-capacity-scan}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
mkdir -p "${RAW_DIR}"
PHASE="${PHASE:-all}"
SKIP_PROBE="${SKIP_PROBE:-0}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Capacity model parameters (E3 defaults: production reserve 1536 MiB; raw
# capacities match the two-domain dynamic handshake baseline 8192 + 6505 MiB).
RAW_CAPACITIES="${RAW_CAPACITIES:-8192,6505}"
RESERVE="${RESERVE:-${ACTIVATION_RESERVE_MB:-1536}}"

# Two-domain hardware (same topology as 004/005).
GPU_HOST="${GPU_HOST:-100.96.154.1}"
GPU_USER="${GPU_USER:-stark}"
GPU_SSH="${GPU_USER}@${GPU_HOST}"
GPU_REPO_DIR="${GPU_REPO_DIR:-/tmp/hcp-m0.3-src}"
GPU_ADDR="${GPU_ADDR:-${GPU_HOST}}"
MAC_ADDR="${MAC_ADDR:-100.121.35.138}"
MODEL_DIR="${MODEL_DIR:-/Users/stark_sim/models/qwen2-0.5b}"

# Port block for E3 (disjoint from 004's 29610-29642/18180-18183 and 005's
# 29710-29712/18190).
COORD_PORT="${COORD_PORT:-29810}"
W0_PORT="${W0_PORT:-29811}"
W1_PORT="${W1_PORT:-29812}"
HTTP_PORT="${HTTP_PORT:-18191}"

# Physical probe parameters.
PROBE_LENGTHS="${PROBE_LENGTHS:-512 1024 2048 4096}"
PROBE_MAX_LENGTH="${PROBE_MAX_LENGTH:-131072}"
PROBE_MAX_TOKENS="${PROBE_MAX_TOKENS:-1}"
PROBE_TIMEOUT_S="${PROBE_TIMEOUT_S:-300}"
PROBE_CONCURRENCY="${PROBE_CONCURRENCY:-1}"
PROBE_GPU_QUERY="${PROBE_GPU_QUERY:-nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits}"

BINARY="${REPO_ROOT}/rust/target/release/hcp-ringattn-rust"
GEN_PROMPT="${REPO_ROOT}/rust/target/release/gen_prompt"

E2_RAW="${E2_RAW:-${REPO_ROOT}/reports/005-e2-dispatch-comparison/raw}"
SMOKE_RAW="${SMOKE_RAW:-${REPO_ROOT}/reports/004-cp1-smoke/raw}"

COORD_PID=""
W0_PID=""
REMOTE_TOUCHED=0

shell_quote() {
    printf "'"
    printf "%s" "$1" | sed "s/'/'\\\\''/g"
    printf "'"
}

run_remote() {
    local command="$1"
    ssh -o ConnectTimeout=30 -o ServerAliveInterval=60 "${GPU_SSH}" "bash -lc $(shell_quote "${command}")"
}

kill_remote_worker() {
    ssh -o ConnectTimeout=10 "${GPU_SSH}" "pkill -f 'hcp-ringattn-rust.*domain-id 1' || true" 2>/dev/null || true
}

cleanup() {
    local pids
    pids="$(jobs -p 2>/dev/null || true)"
    if [ -n "${pids}" ]; then
        # shellcheck disable=SC2086
        kill ${pids} 2>/dev/null || true
    fi
    if [ "${REMOTE_TOUCHED}" = 1 ]; then
        kill_remote_worker
        REMOTE_TOUCHED=0
    fi
}
trap cleanup EXIT INT TERM

export DYLD_LIBRARY_PATH="/Users/stark_sim/libtorch/lib:${DYLD_LIBRARY_PATH:-}"
export HCP_TCH_DEVICE=mps

launch_remote_worker() {
    local coord_port="$1" w0_port="$2" w1_port="$3" log_file="$4"
    local remote_cmd="cd $(shell_quote "${GPU_REPO_DIR}") && export HCP_TCH_DEVICE=cuda:0 && export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-} && \
  ./rust/target/release/hcp-ringattn-rust \
    --distributed-role worker \
    --domain-id 1 \
    --model-dir ~/models/Qwen2-0.5B \
    --listen-addr 0.0.0.0:${w1_port} \
    --next-peer-addr ${MAC_ADDR}:${w0_port} \
    --coordinator-addr ${MAC_ADDR}:${coord_port} \
    --num-domains 2"
    REMOTE_TOUCHED=1
    run_remote "${remote_cmd}" >"${log_file}" 2>&1 &
}

launch_local_worker0() {
    local coord_port="$1" w0_port="$2" w1_port="$3" log_file="$4"
    "${BINARY}" --distributed-role worker \
        --domain-id 0 \
        --model-dir "${MODEL_DIR}" \
        --listen-addr "0.0.0.0:${w0_port}" \
        --next-peer-addr "${GPU_ADDR}:${w1_port}" \
        --coordinator-addr "127.0.0.1:${coord_port}" \
        --num-domains 2 \
        >"${log_file}" 2>&1 &
    W0_PID=$!
}

# Start coordinator + both workers and wait until both worker handshakes
# complete (/health reachable). Extra args are forwarded to the coordinator.
start_two_domain_service() {
    local tag="$1" coord_port="$2" w0_port="$3" w1_port="$4" http_port="$5"
    shift 5
    echo "=== Launching Coordinator (${tag}, HTTP mode) ==="
    "${BINARY}" --distributed-role coordinator \
        --model-dir "${MODEL_DIR}" \
        --num-domains 2 \
        --listen-addr "0.0.0.0:${coord_port}" \
        --http-addr "0.0.0.0:${http_port}" \
        --activation-reserve-mb "${RESERVE}" \
        --trace-jsonl "${RAW_DIR}/${tag}_trace.jsonl" \
        "$@" \
        >"${RAW_DIR}/${tag}_coordinator.log" 2>&1 &
    COORD_PID=$!
    sleep 2

    echo "=== Launching Worker 1 (laptop RTX 4060, domain 1) ==="
    launch_remote_worker "${coord_port}" "${w0_port}" "${w1_port}" "${RAW_DIR}/${tag}_worker1.log"
    sleep 5

    echo "=== Launching Worker 0 (Mac MPS, domain 0) ==="
    launch_local_worker0 "${coord_port}" "${w0_port}" "${w1_port}" "${RAW_DIR}/${tag}_worker0.log"

    echo "=== Waiting for HTTP API (both worker handshakes complete) ==="
    local ready=0
    for _ in $(seq 1 150); do
        if curl -s --max-time 3 "http://localhost:${http_port}/health" > "${RAW_DIR}/${tag}_health_before.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [ "${ready}" != 1 ]; then
        echo "ERROR: HTTP API not ready (${tag})" >&2
        tail -30 "${RAW_DIR}/${tag}_coordinator.log" >&2 || true
        tail -10 "${RAW_DIR}/${tag}_worker0.log" >&2 || true
        return 1
    fi
    echo "health: $(cat "${RAW_DIR}/${tag}_health_before.json")"
    curl -s --max-time 10 "http://localhost:${http_port}/workers" > "${RAW_DIR}/${tag}_workers_before.json" || true
    return 0
}

stop_two_domain_service() {
    if [ -n "${COORD_PID}" ]; then
        kill "${COORD_PID}" 2>/dev/null || true
    fi
    if [ -n "${W0_PID}" ]; then
        kill "${W0_PID}" 2>/dev/null || true
    fi
    if [ "${REMOTE_TOUCHED}" = 1 ]; then
        kill_remote_worker
        REMOTE_TOUCHED=0
    fi
    if [ -n "${COORD_PID}" ]; then
        wait "${COORD_PID}" 2>/dev/null || true
    fi
    if [ -n "${W0_PID}" ]; then
        wait "${W0_PID}" 2>/dev/null || true
    fi
    COORD_PID=""
    W0_PID=""
    sleep 2
}

# ---------------------------------------------------------------------------
# Log checks (FR-802): capacity-check each coordinator log -> checks/<name>.json
# ---------------------------------------------------------------------------

# check_log_spec <name> <log> <raw_csv> <reserve> <max_tokens|-> <prompts|-> <rejected|-> <note>
check_log_spec() {
    local name="$1" log="$2" raw_csv="$3" reserve="$4" max_tokens="$5" prompts="$6" rejected="$7" note="$8"
    local manifest="${RAW_DIR}/checks/manifest.tsv"
    local out_json="${RAW_DIR}/checks/${name}.json"
    if [ ! -f "${log}" ]; then
        echo "SKIP ${name}: missing log ${log}"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${name}" "skipped_missing_log" "${log}" "${raw_csv}" "${reserve}" "${max_tokens}" "${prompts}" "${rejected}" "${note}" "" >> "${manifest}"
        return 0
    fi
    local args=(capacity-check --coordinator-log "${log}" --raw-capacity-mb "${raw_csv}" --reserve-mb "${reserve}" --out-json "${out_json}")
    if [ "${max_tokens}" != "-" ]; then
        args+=(--max-tokens "${max_tokens}")
    fi
    if [ "${prompts}" != "-" ]; then
        args+=(--prompts "${prompts}")
    fi
    if [ "${rejected}" != "-" ]; then
        args+=(--rejected-prompts "${rejected}")
    fi
    local log_file="${RAW_DIR}/checks/${name}.log"
    local rc=0
    "${PYTHON_BIN}" -m experiments.bench.cli "${args[@]}" > "${log_file}" 2>&1 || rc=$?
    local status
    if [ "${rc}" -eq 0 ]; then
        status="ok"
    elif [ -f "${out_json}" ]; then
        status="mismatch"
    else
        status="error"
    fi
    grep -m1 '^capacity-check:' "${log_file}" || true
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${name}" "${status}" "${log}" "${raw_csv}" "${reserve}" "${max_tokens}" "${prompts}" "${rejected}" "${note}" "${out_json}" >> "${manifest}"
    return 0
}

check_probe_log() {
    local workers_json="${RAW_DIR}/e3_probe_workers.json"
    local results_json="${RAW_DIR}/e3_probe_results.json"
    local log="${RAW_DIR}/probe_coordinator.log"
    local manifest="${RAW_DIR}/checks/manifest.tsv"
    if [ ! -f "${workers_json}" ] || [ ! -f "${log}" ]; then
        echo "SKIP probe: missing probe raw (${workers_json} / ${log})"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "probe" "skipped_missing_log" "${log}" "-" "${RESERVE}" "${PROBE_MAX_TOKENS}" "-" "-" "probe coordinator log (no probe raw yet)" "" >> "${manifest}"
        return 0
    fi
    local raw_csv
    raw_csv="$("${PYTHON_BIN}" - "${workers_json}" <<'PY'
# -*- coding: utf-8 -*-
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
caps = [int(v) for v in data.get("raw_capacities_mib") or []]
print(",".join(str(v) for v in caps))
PY
)"
    if [ -z "${raw_csv}" ]; then
        echo "SKIP probe: ${workers_json} has no raw_capacities_mib"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "probe" "skipped_missing_log" "${log}" "-" "${RESERVE}" "${PROBE_MAX_TOKENS}" "-" "-" "probe workers json has no raw capacities" "" >> "${manifest}"
        return 0
    fi
    # prompts: lengths of admitted rows sorted by coordinator request id
    # (admission order); rejected: lengths of rejected rows in rejection order.
    local probe_lists
    probe_lists="$("${PYTHON_BIN}" - "${results_json}" <<'PY'
# -*- coding: utf-8 -*-
import json
import os
import sys

path = sys.argv[1]
accepted = []
rejected = []
missing_order = False
if os.path.isfile(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for row in data.get("rows", []):
        if row.get("admission_status") == "accepted":
            if row.get("coord_request_id") is None:
                missing_order = True
            accepted.append(row)
        elif row.get("rejection_line"):
            if row.get("coord_request_id") is None:
                missing_order = True
            rejected.append(row)
if missing_order:
    print("")
    print("")
else:
    accepted.sort(key=lambda r: int(r["coord_request_id"]))
    rejected.sort(key=lambda r: int(r["coord_request_id"]))
    print(",".join(str(int(r["length"])) for r in accepted))
    print(",".join(str(int(r["length"])) for r in rejected))
PY
)"
    local prompts_csv rejected_csv
    prompts_csv="$(printf '%s\n' "${probe_lists}" | sed -n '1p')"
    rejected_csv="$(printf '%s\n' "${probe_lists}" | sed -n '2p')"
    if [ "${PROBE_MAX_TOKENS}" != "1" ]; then
        rejected_csv=""
    fi
    check_log_spec "probe" "${log}" "${raw_csv}" "${RESERVE}" "${PROBE_MAX_TOKENS}" "${prompts_csv:--}" "${rejected_csv:--}" \
        "probe coordinator log (raw from dynamic handshake, prompts from accepted probe rows)"
}

write_checks_bundle() {
    "${PYTHON_BIN}" - "${RAW_DIR}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import os
import sys

raw_dir = sys.argv[1]
manifest = os.path.join(raw_dir, "checks", "manifest.tsv")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _int_list(csv_text):
    if csv_text in ("", "-"):
        return None
    vals = [int(x) for x in csv_text.split(",") if x.strip()]
    return vals


entries = []
totals = {
    "logs_checked": 0,
    "logs_skipped_missing": 0,
    "checked": 0,
    "mismatches": 0,
    "skipped": 0,
    "unparsed_admission_lines": 0,
}
with open(manifest, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        cols = (line.split("\t") + [""] * 10)[:10]
        name, status, log, raw_csv, reserve, max_tokens, prompts, rejected, note, result_json = cols
        entry = {
            "name": name,
            "status": status,
            "log": log,
            "inputs": {
                "raw_capacities_mib": _int_list(raw_csv) or [],
                "reserve_mb": int(reserve) if reserve not in ("", "-") else None,
                "max_tokens": int(max_tokens) if max_tokens not in ("", "-") else None,
                "prompts": _int_list(prompts),
                "rejected_prompts": _int_list(rejected),
            },
            "note": note,
            "result": None,
        }
        if status == "skipped_missing_log":
            totals["logs_skipped_missing"] += 1
        else:
            res = None
            if result_json and os.path.isfile(result_json):
                with open(result_json, "r", encoding="utf-8") as rf:
                    res = json.load(rf)
            entry["result"] = res
            if res is None:
                entry["status"] = "error"
            else:
                totals["logs_checked"] += 1
                totals["checked"] += int(res.get("checked", 0))
                totals["mismatches"] += int(res.get("mismatches", 0))
                totals["skipped"] += int(res.get("skipped", 0))
                totals["unparsed_admission_lines"] += int(res.get("unparsed_admission_lines", 0))
                if int(res.get("mismatches", 0)) > 0 and entry["status"] != "mismatch":
                    entry["status"] = "mismatch"
        entries.append(entry)

bundle = {
    "schema": "e3-checks-v0",
    "generated_at": _now(),
    "entries": entries,
    "totals": totals,
}
out_path = os.path.join(raw_dir, "e3_capacity_checks.json")
with open(out_path, "w", encoding="utf-8") as out:
    json.dump(bundle, out, indent=2, sort_keys=True)
    out.write("\n")

for e in entries:
    res = e.get("result") or {}
    print(
        "check {name}: status={status} checked={c} mismatches={m} skipped={s} unparsed={u}".format(
            name=e["name"],
            status=e["status"],
            c=res.get("checked", "-"),
            m=res.get("mismatches", "-"),
            s=res.get("skipped", "-"),
            u=res.get("unparsed_admission_lines", "-"),
        )
    )
print(
    "checks bundle: wrote {p} (logs_checked={lc}, skipped_missing={ls}, checked={c}, mismatches={m})".format(
        p=out_path,
        lc=totals["logs_checked"],
        ls=totals["logs_skipped_missing"],
        c=totals["checked"],
        m=totals["mismatches"],
    )
)
if totals["mismatches"] > 0 or any(e["status"] == "error" for e in entries):
    print("ERROR: capacity-check mismatches/errors detected (fail-closed)")
    raise SystemExit(1)
PY
}

run_log_checks() {
    echo "=== E3 admission log checks (offline) ==="
    mkdir -p "${RAW_DIR}/checks"
    : > "${RAW_DIR}/checks/manifest.tsv"
    check_log_spec "004-cp1" "${SMOKE_RAW}/cp1_coordinator.log" "8192,6125" "6000" "3" "64,128" "200000" \
        "004 smoke cp1 (reserve 6000 boundary-construction; standalone 64/128 + 200k reject)"
    check_log_spec "005-cp1" "${E2_RAW}/cp1_coordinator.log" "8192,6485" "1536" "2" "105,102,38,39" "-" \
        "005 cp1 arm (reserve 1536; standalone 4 requests)"
    check_log_spec "005-ring" "${E2_RAW}/ring_coordinator.log" "8192,6505" "1536" "2" "105,102,38,39" "-" \
        "005 ring arm (reserve 1536; service 4 requests, SD decode ledger)"
    check_log_spec "005-adaptive" "${E2_RAW}/adaptive_coordinator.log" "8192,6325" "1536" "2" "105,102,38,39" "-" \
        "005 adaptive arm (reserve 1536; standalone 4 requests)"
    check_probe_log
    write_checks_bundle
}

run_model_phase() {
    echo "=== E3 model phase: capacity-scan (raw=${RAW_CAPACITIES} MiB, reserve=${RESERVE} MiB) ==="
    "${PYTHON_BIN}" -m experiments.bench.cli capacity-scan \
        --raw-capacity-mb "${RAW_CAPACITIES}" \
        --reserve-mb "${RESERVE}" \
        --source model \
        --out-json "${RAW_DIR}/e3_capacity_scan.json" \
        --out-md "${RAW_DIR}/e3_capacity_scan.md" \
        > "${RAW_DIR}/e3_capacity_scan_cli.log" 2>&1
    tail -n 3 "${RAW_DIR}/e3_capacity_scan_cli.log"
    run_log_checks
}

# ---------------------------------------------------------------------------
# Physical probe (FR-803): two-domain CP=1 ladder on reachable lengths
# ---------------------------------------------------------------------------

# write_probe_blocked <reason> <detail>: honest blocked record (no fake rows)
write_probe_blocked() {
    local reason="$1" detail="$2"
    "${PYTHON_BIN}" - "${RAW_DIR}/e3_probe_results.json" "${reason}" "${detail}" \
        "${PROBE_LENGTHS}" "${PROBE_MAX_TOKENS}" "${PROBE_TIMEOUT_S}" "${PROBE_CONCURRENCY}" \
        "${RESERVE}" "${HTTP_PORT}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import sys

out_path, reason, detail, lengths, max_tokens, timeout_s, concurrency, reserve, http_port = sys.argv[1:10]


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


out = {
    "schema": "e3-probe-v0",
    "generated_at": _now(),
    "http_url": "http://127.0.0.1:{}".format(http_port),
    "config": {
        "lengths": [int(x) for x in lengths.split() if x.strip()],
        "max_tokens": int(max_tokens),
        "timeout_s": int(timeout_s),
        "concurrency": int(concurrency),
        "reserve_mb": int(reserve),
    },
    "workers_file": "raw/e3_probe_workers.json",
    "raw_capacities_mib": None,
    "rows": [],
    "stopped_at_length": None,
    "stop_reason": "blocked",
    "blocked": {"reason": reason, "detail": detail, "checked_at": _now()},
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("probe blocked: {} ({})".format(reason, detail))
PY
}

run_probe_phase() {
    if [ "${SKIP_PROBE}" = "1" ]; then
        echo "SKIP_PROBE=1: reusing existing probe raw in ${RAW_DIR}"
        return 0
    fi
    echo "=== E3 probe preflight (two-domain: Mac MPS + laptop CUDA) ==="

    # 1) local binaries / tokenizer
    if [ ! -x "${BINARY}" ] || [ ! -x "${GEN_PROMPT}" ] || [ ! -f "${MODEL_DIR}/tokenizer.json" ]; then
        write_probe_blocked "local_preflight" "missing binary/gen_prompt/tokenizer (${BINARY}, ${GEN_PROMPT}, ${MODEL_DIR}/tokenizer.json)"
        return 1
    fi

    # 2) probe argument validation (fail-closed)
    local n
    for n in ${PROBE_LENGTHS}; do
        case "${n}" in
            ''|*[!0-9]*)
                write_probe_blocked "invalid_probe_lengths" "PROBE_LENGTHS contains non-integer: ${n}"
                return 1
                ;;
        esac
        if [ "${n}" -lt 1 ] || [ "${n}" -gt "${PROBE_MAX_LENGTH}" ]; then
            write_probe_blocked "invalid_probe_lengths" "length ${n} outside 1..${PROBE_MAX_LENGTH}"
            return 1
        fi
    done
    if [ -z "${PROBE_LENGTHS// /}" ]; then
        write_probe_blocked "invalid_probe_lengths" "PROBE_LENGTHS is empty"
        return 1
    fi
    if [ "${PROBE_CONCURRENCY}" != "1" ] && [ "${PROBE_CONCURRENCY}" != "2" ]; then
        write_probe_blocked "invalid_probe_concurrency" "PROBE_CONCURRENCY=${PROBE_CONCURRENCY} (expected 1 or 2)"
        return 1
    fi

    # 3) local ports free
    local p
    for p in "${COORD_PORT}" "${W0_PORT}" "${W1_PORT}" "${HTTP_PORT}"; do
        if lsof -nP -iTCP:"${p}" -sTCP:LISTEN >/dev/null 2>&1; then
            write_probe_blocked "port_in_use" "local TCP port ${p} is already listening"
            return 1
        fi
    done

    # 4) remote preflight (binary + tokenizer + GPU query; fail fast, BatchMode)
    local remote_cmd remote_out remote_rc=0
    remote_cmd="test -x $(shell_quote "${GPU_REPO_DIR}/rust/target/release/hcp-ringattn-rust") && test -f ~/models/Qwen2-0.5B/tokenizer.json && ${PROBE_GPU_QUERY}"
    remote_out="$(ssh -o BatchMode=yes -o ConnectTimeout=15 "${GPU_SSH}" "bash -lc $(shell_quote "${remote_cmd}")" 2>&1)" || remote_rc=$?
    if [ "${remote_rc}" -ne 0 ]; then
        write_probe_blocked "remote_preflight" "ssh/remote preflight failed (rc=${remote_rc}): $(printf '%s' "${remote_out}" | tail -n 3 | tr '\n' ' ')"
        return 1
    fi
    echo "remote preflight ok: GPU used $(printf '%s' "${remote_out}" | head -n 1) MiB"

    # 5) prompts (exact token counts via gen_prompt; fail-closed)
    local prompt_dir="${RAW_DIR}/prompts"
    mkdir -p "${prompt_dir}"
    local tokenizer="${MODEL_DIR}/tokenizer.json"
    local prompt_file gen_log
    for n in ${PROBE_LENGTHS}; do
        prompt_file="${prompt_dir}/prompt_${n}.txt"
        gen_log="${RAW_DIR}/gen_prompt_probe_${n}.log"
        "${GEN_PROMPT}" "${tokenizer}" "${n}" "${prompt_file}" > "${gen_log}" 2>&1 || true
        if [ ! -s "${prompt_file}" ] || ! grep -q "Generated ${n} tokens" "${gen_log}"; then
            write_probe_blocked "gen_prompt_failed" "gen_prompt ${n} tokens failed; see ${gen_log}"
            return 1
        fi
    done
    echo "prompts generated: ${PROBE_LENGTHS} -> ${prompt_dir}"

    # 6) start two-domain CP=1 service
    if ! start_two_domain_service "probe" "${COORD_PORT}" "${W0_PORT}" "${W1_PORT}" "${HTTP_PORT}" \
        --dispatch-mode cp1 --scheduling-policy fcfs; then
        stop_two_domain_service
        write_probe_blocked "service_not_ready" "two-domain service did not become healthy; see raw/probe_coordinator.log and raw/probe_worker*.log"
        return 1
    fi

    # 7) capture dynamic handshake capacities -> raw/e3_probe_workers.json
    if [ ! -s "${RAW_DIR}/probe_workers_before.json" ]; then
        stop_two_domain_service
        write_probe_blocked "workers_endpoint_failed" "GET /workers returned empty"
        return 1
    fi
    if ! "${PYTHON_BIN}" - "${RAW_DIR}/probe_workers_before.json" "${RAW_DIR}/e3_probe_workers.json" "${RESERVE}" "${HTTP_PORT}" <<'PY'
# -*- coding: utf-8 -*-
import datetime
import json
import sys

src, out_path, reserve, http_port = sys.argv[1:5]
with open(src, "r", encoding="utf-8") as fh:
    workers = json.load(fh)
if not isinstance(workers, list) or not workers:
    raise SystemExit("invalid /workers payload")
workers = sorted(workers, key=lambda w: int(w.get("domain_id", 0)))
reserve_i = int(reserve)
raw_caps = [int(w["capacity_mb"]) for w in workers]
eff = [int(w.get("effective_capacity_mb", 0)) for w in workers]
tickets = [max(0, c - reserve_i) for c in raw_caps]
out = {
    "schema": "e3-probe-workers-v0",
    "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "http_url": "http://127.0.0.1:{}/workers".format(http_port),
    "reserve_mb": reserve_i,
    "workers": workers,
    "raw_capacities_mib": raw_caps,
    "effective_capacity_mib": eff,
    "tickets_mib": tickets,
}
with open(out_path, "w", encoding="utf-8") as out_fh:
    json.dump(out, out_fh, indent=2, sort_keys=True)
    out_fh.write("\n")
print("workers: raw={} effective={} tickets={}".format(raw_caps, eff, tickets))
PY
    then
        stop_two_domain_service
        write_probe_blocked "workers_parse_failed" "could not parse ${RAW_DIR}/probe_workers_before.json"
        return 1
    fi

    # 8) run probe client (sequential ladder; optional concurrency pair)
    echo "=== E3 probe ladder: lengths=[${PROBE_LENGTHS}] max_tokens=${PROBE_MAX_TOKENS} timeout=${PROBE_TIMEOUT_S}s concurrency=${PROBE_CONCURRENCY} ==="
    local probe_rc=0
    E3_HTTP_PORT="${HTTP_PORT}" \
    E3_COORD_LOG="${RAW_DIR}/probe_coordinator.log" \
    E3_TRACE_PATH="${RAW_DIR}/probe_trace.jsonl" \
    E3_PROMPTS_DIR="${prompt_dir}" \
    E3_PROBE_LENGTHS="${PROBE_LENGTHS}" \
    E3_PROBE_MAX_TOKENS="${PROBE_MAX_TOKENS}" \
    E3_PROBE_TIMEOUT_S="${PROBE_TIMEOUT_S}" \
    E3_PROBE_CONCURRENCY="${PROBE_CONCURRENCY}" \
    E3_PROBE_OUT="${RAW_DIR}/e3_probe_results.json" \
    E3_PROBE_WORKERS="${RAW_DIR}/e3_probe_workers.json" \
    E3_RESERVE="${RESERVE}" \
    E3_W0_PID="${W0_PID}" \
    E3_GPU_SSH="${GPU_SSH}" \
    E3_GPU_QUERY="${PROBE_GPU_QUERY}" \
    "${PYTHON_BIN}" - > "${RAW_DIR}/e3_probe_client.log" 2>&1 <<'PY' || probe_rc=$?
# -*- coding: utf-8 -*-
"""E3 physical reachability probe client (FR-803, schema e3-probe-v0).

One POST /v1/completions per rung in PROBE_LENGTHS (max_tokens=1); when
PROBE_CONCURRENCY>=2 also a concurrent pair of same-length CP=1 requests.
Any failure (timeout / connection loss / non-200 / error finish_reason /
service death / prompt token mismatch) is recorded as status=failure and the
ladder stops immediately: no retries, no hiding failures.
"""
import datetime
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

HTTP_PORT = os.environ["E3_HTTP_PORT"]
BASE_URL = "http://127.0.0.1:{}".format(HTTP_PORT)
COORD_LOG = os.environ["E3_COORD_LOG"]
TRACE_PATH = os.environ["E3_TRACE_PATH"]
PROMPTS_DIR = os.environ["E3_PROMPTS_DIR"]
LENGTHS = [int(t) for t in os.environ["E3_PROBE_LENGTHS"].split() if t.strip()]
MAX_TOKENS = int(os.environ["E3_PROBE_MAX_TOKENS"])
TIMEOUT_S = float(os.environ["E3_PROBE_TIMEOUT_S"])
CONCURRENCY = int(os.environ["E3_PROBE_CONCURRENCY"])
OUT_PATH = os.environ["E3_PROBE_OUT"]
WORKERS_PATH = os.environ["E3_PROBE_WORKERS"]
RESERVE = int(os.environ["E3_RESERVE"])
W0_PID = os.environ.get("E3_W0_PID", "").strip()
GPU_SSH = os.environ.get("E3_GPU_SSH", "").strip()
GPU_QUERY = os.environ.get("E3_GPU_QUERY", "").strip()

RX_ADMIT = re.compile(
    r"\[coordinator\] standalone request (\d+) domain (\d+) KV byte admission: "
    r"p_kv=\[([^\]]*)\] d_kv=\[([^\]]*)\] workspace=\[([^\]]*)\] "
    r"active=\[([^\]]*)\] total_kv=\[([^\]]*)\] "
    r"bytes_per_token_per_layer=(\d+) status=(\w+)"
)
RX_REJECT = re.compile(r"\[coordinator\] request (\d+) rejected: ([^\n]*)")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _shlex_quote(text):
    return "'" + text.replace("'", "'\\''") + "'"


def _load_workers_raw():
    try:
        with open(WORKERS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("raw_capacities_mib")
    except Exception:
        return None


def _worker0_rss_kb():
    if not W0_PID:
        return None
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", W0_PID],
            capture_output=True, text=True, timeout=5,
        )
        text = out.stdout.strip()
        return int(text) if text else None
    except Exception:
        return None


def _gpu_used_mib():
    if not GPU_SSH or not GPU_QUERY:
        return None
    try:
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             GPU_SSH, "bash -lc " + _shlex_quote(GPU_QUERY)],
            capture_output=True, text=True, timeout=25,
        )
        if out.returncode != 0:
            return None
        lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        return int(float(lines[0].split(",")[0].strip()))
    except Exception:
        return None


def _service_alive():
    try:
        req = urllib.request.Request(BASE_URL + "/health", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            return int(status) == 200
    except Exception:
        return False


def _read_log_lines():
    try:
        with open(COORD_LOG, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except Exception:
        return []


def _find_admission(lines_before_count, coord_id):
    deadline = time.monotonic() + 5.0
    while True:
        lines = _read_log_lines()
        new_lines = lines[lines_before_count:]
        admit_line = None
        reject_line = None
        for line in new_lines:
            m = RX_ADMIT.search(line)
            if m and (coord_id is None or int(m.group(1)) == coord_id):
                admit_line = line
            rm = RX_REJECT.search(line)
            if rm and (coord_id is None or int(rm.group(1)) == coord_id):
                reject_line = line
        if admit_line is not None or reject_line is not None:
            return admit_line, reject_line
        if time.monotonic() >= deadline:
            return None, None
        time.sleep(0.2)


def _find_trace(coord_id):
    if coord_id is None:
        return None
    deadline = time.monotonic() + 30.0
    while True:
        try:
            with open(TRACE_PATH, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("request_id") == coord_id:
                        return rec
        except FileNotFoundError:
            pass
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.3)


def _post(prompt_text):
    payload = json.dumps(
        {"prompt": prompt_text, "max_tokens": MAX_TOKENS, "temperature": 0.0}
    ).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    http_code = None
    response_obj = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            http_code = int(status) if status is not None else None
            raw = resp.read().decode("utf-8", errors="replace")
        try:
            response_obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            err = "invalid_json: {}".format(exc)
    except urllib.error.HTTPError as exc:
        http_code = int(exc.code)
        err = "http_error: {}".format(exc.code)
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            err = "timeout after {}s".format(TIMEOUT_S)
        else:
            err = "urlerror: {}".format(reason)
    except (socket.timeout, TimeoutError):
        err = "timeout after {}s".format(TIMEOUT_S)
    except Exception as exc:
        err = "{}: {}".format(type(exc).__name__, exc)
    wall_ms = round((time.monotonic() - started) * 1000.0, 3)

    coord_id = None
    usage = None
    finish_reason = None
    text = None
    if isinstance(response_obj, dict):
        rid = response_obj.get("id")
        if (
            isinstance(rid, str)
            and rid.startswith("hcp-completion-")
            and rid[len("hcp-completion-"):].isdigit()
        ):
            coord_id = int(rid[len("hcp-completion-"):])
        if isinstance(response_obj.get("usage"), dict):
            usage = response_obj["usage"]
        choices = response_obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
            text = choices[0].get("text")
    if err is None and http_code is not None and http_code != 200:
        err = "http_status_{}".format(http_code)
    if err is None and finish_reason == "error":
        err = "finish_reason=error: {}".format((text or "")[:180])
    if err is None and isinstance(text, str) and text.startswith("[error:"):
        err = "error_text: {}".format(text[:180])
    return {
        "http_code": http_code,
        "finish_reason": finish_reason,
        "usage": usage,
        "wall_ms": wall_ms,
        "coord_request_id": coord_id,
        "error": err,
    }


def _make_row(length, concurrency, pair_id, pair_index, res, log_lines_before, rss_before, gpu_before, pair_wall_ms=None):
    row = {
        "seq": 0,
        "length": length,
        "concurrency": concurrency,
        "pair_id": pair_id,
        "pair_index": pair_index,
        "status": "ok",
        "error": res["error"],
        "http_code": res["http_code"],
        "finish_reason": res["finish_reason"],
        "usage": res["usage"],
        "wall_ms": res["wall_ms"],
        "pair_wall_ms": pair_wall_ms,
        "coord_request_id": res["coord_request_id"],
        "trace_enqueued_ms": None,
        "trace_group_formed_ms": None,
        "trace_prefill_accepted_ms": None,
        "trace_completed_ms": None,
        "prefill_ms": None,
        "decode_ms": None,
        "reserved_bytes": None,
        "admission_status": None,
        "admission_domain": None,
        "admission_line": None,
        "rejection_line": None,
        "worker0_rss_kb_before": rss_before,
        "worker0_rss_kb_after": None,
        "gpu_used_mib_before": gpu_before,
        "gpu_used_mib_after": None,
        "service_alive_after": None,
    }
    admit_line, reject_line = _find_admission(log_lines_before, res["coord_request_id"])
    row["admission_line"] = admit_line
    row["rejection_line"] = reject_line
    if admit_line is not None:
        m = RX_ADMIT.search(admit_line)
        if m:
            row["admission_status"] = m.group(9)
            row["admission_domain"] = int(m.group(2))
    elif reject_line is not None:
        row["admission_status"] = "rejected"
    trace = _find_trace(res["coord_request_id"])
    if trace is not None:
        row["trace_enqueued_ms"] = trace.get("enqueued_elapsed_ms")
        row["trace_group_formed_ms"] = trace.get("group_formed_elapsed_ms")
        row["trace_prefill_accepted_ms"] = trace.get("prefill_accepted_elapsed_ms")
        row["trace_completed_ms"] = trace.get("completed_elapsed_ms")
        formed = trace.get("group_formed_elapsed_ms")
        accepted = trace.get("prefill_accepted_elapsed_ms")
        completed = trace.get("completed_elapsed_ms")
        if isinstance(formed, (int, float)) and isinstance(accepted, (int, float)):
            row["prefill_ms"] = round(float(accepted) - float(formed), 3)
        if isinstance(accepted, (int, float)) and isinstance(completed, (int, float)):
            row["decode_ms"] = round(float(completed) - float(accepted), 3)
        row["reserved_bytes"] = trace.get("reserved_bytes")
        row["trace_error"] = trace.get("error")
    row["worker0_rss_kb_after"] = _worker0_rss_kb()
    row["gpu_used_mib_after"] = _gpu_used_mib()
    alive = _service_alive()
    row["service_alive_after"] = alive
    if row["status"] == "ok":
        if row["error"] is not None:
            row["status"] = "failure"
        elif row["http_code"] != 200:
            row["status"] = "failure"
            row["error"] = "http_status_{}".format(row["http_code"])
        elif not isinstance(row["usage"], dict) or not isinstance(row["usage"].get("prompt_tokens"), int):
            row["status"] = "failure"
            row["error"] = "missing_usage_prompt_tokens"
        elif row["usage"]["prompt_tokens"] != length:
            row["status"] = "failure"
            row["error"] = "prompt_token_mismatch: requested {} got {}".format(
                length, row["usage"]["prompt_tokens"]
            )
        elif not alive:
            row["status"] = "failure"
            row["error"] = "service_dead_after_request"
    return row


def _write_results(rows, stopped_at, stop_reason, blocked=None):
    out = {
        "schema": "e3-probe-v0",
        "generated_at": _now(),
        "http_url": BASE_URL,
        "config": {
            "lengths": LENGTHS,
            "max_tokens": MAX_TOKENS,
            "timeout_s": TIMEOUT_S,
            "concurrency": CONCURRENCY,
            "reserve_mb": RESERVE,
        },
        "workers_file": "raw/e3_probe_workers.json",
        "raw_capacities_mib": _load_workers_raw(),
        "rows": rows,
        "stopped_at_length": stopped_at,
        "stop_reason": stop_reason,
        "blocked": blocked,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _prompt_for(length):
    with open(os.path.join(PROMPTS_DIR, "prompt_{}.txt".format(length)), "r", encoding="utf-8") as fh:
        return fh.read()


def _run_single(length):
    prompt_text = _prompt_for(length)
    log_before = len(_read_log_lines())
    rss_before = _worker0_rss_kb()
    gpu_before = _gpu_used_mib()
    res = _post(prompt_text)
    return _make_row(length, 1, None, 0, res, log_before, rss_before, gpu_before)


def _run_pair(length):
    prompt_text = _prompt_for(length)
    log_before = len(_read_log_lines())
    rss_before = _worker0_rss_kb()
    gpu_before = _gpu_used_mib()
    barrier = threading.Barrier(2)
    results = [None, None]

    def _worker(idx):
        barrier.wait()
        results[idx] = _post(prompt_text)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    pair_wall = max(r["wall_ms"] for r in results)
    return [
        _make_row(length, 2, "{}#pair".format(length), idx, results[idx], log_before, rss_before, gpu_before, pair_wall)
        for idx in range(2)
    ]


def main():
    rows = []
    stopped_at = None
    stop_reason = None
    _write_results(rows, stopped_at, stop_reason)
    try:
        for length in LENGTHS:
            row = _run_single(length)
            row["seq"] = len(rows) + 1
            rows.append(row)
            _write_results(rows, stopped_at, stop_reason)
            print(
                "probe length={} concurrency=1 status={} http={} finish={} wall_ms={} prefill_ms={} decode_ms={} admission={} err={}".format(
                    length, row["status"], row["http_code"], row["finish_reason"],
                    row["wall_ms"], row["prefill_ms"], row["decode_ms"],
                    row["admission_status"], row["error"],
                )
            )
            if row["status"] != "ok":
                stopped_at = length
                stop_reason = "length {}: {}".format(length, row["error"])
                _write_results(rows, stopped_at, stop_reason)
                break
            if CONCURRENCY >= 2:
                pair_rows = _run_pair(length)
                pair_failed = None
                for pr in pair_rows:
                    pr["seq"] = len(rows) + 1
                    rows.append(pr)
                    print(
                        "probe length={} concurrency=2 pair_index={} status={} http={} finish={} wall_ms={} pair_wall_ms={} prefill_ms={} decode_ms={} admission={} err={}".format(
                            length, pr["pair_index"], pr["status"], pr["http_code"],
                            pr["finish_reason"], pr["wall_ms"], pr["pair_wall_ms"],
                            pr["prefill_ms"], pr["decode_ms"], pr["admission_status"], pr["error"],
                        )
                    )
                    if pr["status"] != "ok" and pair_failed is None:
                        pair_failed = "concurrency=2 pair_index={}: {}".format(pr["pair_index"], pr["error"])
                _write_results(rows, stopped_at, stop_reason)
                if pair_failed is not None:
                    stopped_at = length
                    stop_reason = "length {} {}".format(length, pair_failed)
                    _write_results(rows, stopped_at, stop_reason)
                    break
    except Exception as exc:
        import traceback

        traceback.print_exc()
        _write_results(rows, stopped_at, "client_exception: {}: {}".format(type(exc).__name__, exc))
        return 1
    print("probe done: rows={} stopped_at_length={} stop_reason={}".format(len(rows), stopped_at, stop_reason))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
    cat "${RAW_DIR}/e3_probe_client.log"

    # 9) capture post metrics/workers and stop service
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/metrics" > "${RAW_DIR}/probe_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/workers" > "${RAW_DIR}/probe_workers_after.json" || true
    stop_two_domain_service

    "${PYTHON_BIN}" - "${RAW_DIR}/e3_probe_results.json" <<'PY'
# -*- coding: utf-8 -*-
import json
import sys

try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:
    print("probe results missing/unreadable: {}".format(exc))
    raise SystemExit(0)
rows = data.get("rows", [])
ok = sum(1 for r in rows if r.get("status") == "ok")
print(
    "probe summary: rows={} ok={} failed={} stopped_at_length={} stop_reason={}".format(
        len(rows), ok, len(rows) - ok, data.get("stopped_at_length"), data.get("stop_reason")
    )
)
PY
    return "${probe_rc}"
}

# ---------------------------------------------------------------------------
# Analyze (FR-803): log checks + measured-handshake rescan + summary + cmd.txt
# ---------------------------------------------------------------------------

run_analyze_phase() {
    if [ ! -f "${RAW_DIR}/e3_capacity_scan.json" ]; then
        echo "ERROR: missing ${RAW_DIR}/e3_capacity_scan.json; run PHASE=model first" >&2
        return 1
    fi
    echo "=== E3 analyze: log checks + measured-handshake rescan + summary ==="
    run_log_checks
    if [ -f "${RAW_DIR}/e3_probe_workers.json" ]; then
        local measured_raws
        measured_raws="$("${PYTHON_BIN}" - "${RAW_DIR}/e3_probe_workers.json" <<'PY'
# -*- coding: utf-8 -*-
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
caps = [int(v) for v in data.get("raw_capacities_mib") or []]
if len(caps) < 2 or any(c <= 0 for c in caps):
    raise SystemExit(0)
print(",".join(str(v) for v in caps))
PY
)"
        if [ -n "${measured_raws}" ]; then
            echo "=== E3 measured-handshake rescan: raw=${measured_raws} MiB, reserve=${RESERVE} MiB ==="
            "${PYTHON_BIN}" -m experiments.bench.cli capacity-scan \
                --raw-capacity-mb "${measured_raws}" \
                --reserve-mb "${RESERVE}" \
                --source measured_handshake \
                --out-json "${RAW_DIR}/e3_capacity_scan_measured.json" \
                --out-md "${RAW_DIR}/e3_capacity_scan_measured.md" \
                > "${RAW_DIR}/e3_capacity_scan_measured_cli.log" 2>&1
            tail -n 2 "${RAW_DIR}/e3_capacity_scan_measured_cli.log"
        else
            echo "WARN: raw/e3_probe_workers.json has no usable raw_capacities_mib; skip measured rescan" >&2
        fi
    else
        echo "SKIP: no raw/e3_probe_workers.json; measured-handshake rescan not run"
    fi
    echo "=== E3 summary + cmd generation ==="
    E3_RAW_DIR="${RAW_DIR}" \
    E3_REPORT_DIR="${REPORT_DIR}" \
    E3_REPO_ROOT="${REPO_ROOT}" \
    E3_COMMIT="${E3_COMMIT:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)}" \
    E3_DATE_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    E3_DATE_LOCAL="$(date '+%Y-%m-%d %H:%M:%S %Z')" \
    E3_RAW_CAPACITIES="${RAW_CAPACITIES}" \
    E3_RESERVE="${RESERVE}" \
    E3_PROBE_LENGTHS="${PROBE_LENGTHS}" \
    E3_PROBE_MAX_TOKENS="${PROBE_MAX_TOKENS}" \
    E3_PROBE_TIMEOUT_S="${PROBE_TIMEOUT_S}" \
    E3_PROBE_CONCURRENCY="${PROBE_CONCURRENCY}" \
    E3_COORD_PORT="${COORD_PORT}" \
    E3_W0_PORT="${W0_PORT}" \
    E3_W1_PORT="${W1_PORT}" \
    E3_HTTP_PORT="${HTTP_PORT}" \
    E3_MODEL_DIR="${MODEL_DIR}" \
    E3_GPU_HOST="${GPU_HOST}" \
    E3_MAC_ADDR="${MAC_ADDR}" \
    E3_PHASE="${PHASE}" \
    "${PYTHON_BIN}" - <<'PY'
# -*- coding: utf-8 -*-
import json
import os
import sys

RAW_DIR = os.environ["E3_RAW_DIR"]
REPORT_DIR = os.environ["E3_REPORT_DIR"]
REPO_ROOT = os.environ.get("E3_REPO_ROOT", "")
COMMIT = os.environ["E3_COMMIT"]
DATE_UTC = os.environ["E3_DATE_UTC"]
DATE_LOCAL = os.environ["E3_DATE_LOCAL"]
RAW_CAPACITIES = os.environ["E3_RAW_CAPACITIES"]
RESERVE = os.environ["E3_RESERVE"]
PROBE_LENGTHS = os.environ["E3_PROBE_LENGTHS"]
PROBE_MAX_TOKENS = os.environ["E3_PROBE_MAX_TOKENS"]
PROBE_TIMEOUT_S = os.environ["E3_PROBE_TIMEOUT_S"]
PROBE_CONCURRENCY = os.environ["E3_PROBE_CONCURRENCY"]
COORD_PORT = os.environ["E3_COORD_PORT"]
W0_PORT = os.environ["E3_W0_PORT"]
W1_PORT = os.environ["E3_W1_PORT"]
HTTP_PORT = os.environ["E3_HTTP_PORT"]
MODEL_DIR = os.environ["E3_MODEL_DIR"]
GPU_HOST = os.environ["E3_GPU_HOST"]
MAC_ADDR = os.environ["E3_MAC_ADDR"]
PHASE = os.environ["E3_PHASE"]


def _load(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _fi(v):
    return "{:,}".format(int(v))


def _fm(v):
    if v is None:
        return "n/a"
    return "{:.1f}".format(float(v))


def _cell(text, limit=160):
    s = str(text).replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _rel(path):
    p = str(path)
    if REPO_ROOT and p.startswith(REPO_ROOT + "/"):
        return p[len(REPO_ROOT) + 1:]
    return p


def _list_i(vals):
    return "[" + ", ".join(_fi(v) for v in vals) + "]"


def _verdict_cell(mode):
    if mode.get("verdict") == "accepted":
        return "accepted"
    return "rejected (domain {})".format(mode.get("rejected_domain"))


scan = _load(os.path.join(RAW_DIR, "e3_capacity_scan.json"))
if scan is None:
    print("ERROR: cannot read raw/e3_capacity_scan.json", file=sys.stderr)
    raise SystemExit(1)
measured = _load(os.path.join(RAW_DIR, "e3_capacity_scan_measured.json"))
checks = _load(os.path.join(RAW_DIR, "e3_capacity_checks.json"))
workers = _load(os.path.join(RAW_DIR, "e3_probe_workers.json"))
probe = _load(os.path.join(RAW_DIR, "e3_probe_results.json"))

# Probe display parameters: prefer the probe raw config (so analyze env need not
# repeat the exact probe env); fall back to the current env when no probe raw.
_PCONF = (probe or {}).get("config") or {}
if _PCONF.get("lengths"):
    _P_LENGTHS = " ".join(str(x) for x in _PCONF["lengths"])
else:
    _P_LENGTHS = PROBE_LENGTHS
_P_MAX_TOKENS = str(_PCONF.get("max_tokens", PROBE_MAX_TOKENS))
_P_CONCURRENCY = str(_PCONF.get("concurrency", PROBE_CONCURRENCY))
_tmo = _PCONF.get("timeout_s", PROBE_TIMEOUT_S)
try:
    _tmof = float(_tmo)
    _P_TIMEOUT_S = str(int(_tmof)) if _tmof == int(_tmof) else str(_tmof)
except (TypeError, ValueError):
    _P_TIMEOUT_S = str(_tmo)


def _probe_hi():
    if not probe:
        return None
    ok = [r for r in (probe.get("rows") or [])
          if r.get("status") == "ok" and r.get("concurrency") == 1]
    if not ok:
        return None
    return max(int(r["length"]) for r in ok)


PROBE_HI = _probe_hi()
_HI = _fi(PROBE_HI) if PROBE_HI is not None else None
_HI_GE_30K = bool(PROBE_HI is not None and PROBE_HI >= 30000)

meta = scan["meta"]
geo = meta.get("geometry", {})
ceilings = scan["ceilings"]
context_limit = meta.get("context_limit", 131072)
tickets = meta.get("tickets_mib", [])

L = []


def w(line=""):
    L.append(line)


w("# 008 e3-capacity-scan — E3 容量边界：1 域 vs 2 域 CP 准入扫描、账本核对与可达规模探针")
w("")
w("- 生成时间（UTC）：{}（本地 {}）".format(DATE_UTC, DATE_LOCAL))
w("- 代码基线：`{}`（零 Rust 改动：容量模型为 Python 同构复算并与真实 coordinator 日志核对）".format(COMMIT))
w("- 脚本：`scripts/run_e3_capacity_scan.sh`（本次 PHASE={}）；复跑命令与完整环境见同目录 `cmd.txt`".format(PHASE))
w("- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略）：`e3_capacity_scan.{json,md}`、`e3_capacity_checks.json`、`e3_probe_workers.json`、`e3_probe_results.json`、`e3_capacity_scan_measured.{json,md}`（存在时）")
w("")
w("## 1. 输入与拓扑快照")
w("")
w("- 拓扑：Mac（coordinator + worker0，MPS）↔ laptop RTX 4060 Laptop 8GB（worker1，CUDA），经 Tailscale；模型 Qwen2-0.5B。")
w("- 几何：layers={l} / heads={h} / kv_heads={kv} / head_dim={hd} / elem_bytes={eb} → `bytes_per_token_per_layer = {bptpl}` B，层总量 `{bptall}` B/token。".format(
    l=geo.get("layers"), h=geo.get("heads"), kv=geo.get("kv_heads"), hd=geo.get("head_dim"),
    eb=geo.get("elem_bytes"), bptpl=meta.get("bytes_per_token_per_layer"),
    bptall=meta.get("bytes_per_token_all_layers")))
w("- 模型参数（默认口径）：raw capacities = `[{raws}] MiB`，reserve = `{reserve} MiB` → tickets = `{tickets}` MiB；budget bytes = max(0, raw − reserve)×1MiB。".format(
    raws=RAW_CAPACITIES, reserve=RESERVE, tickets=_list_i(tickets)))
w("- 单位：{}".format(meta.get("units_note", "MiB = 1048576 bytes; bytes_per_token_per_layer = 512")))
w("- 模型上下文墙：`context_limit = {cl}`（Qwen2-0.5B `max_position_embeddings`；超出仅标注 `beyond_model_context=true`，不改变准入 verdict）。".format(cl=context_limit))
if workers:
    w("- 动态握手（probe `GET /workers` → `raw/e3_probe_workers.json`）：raw capacities = `{raw}` MiB，effective = `{eff}` MiB，reserve = `{rs}` MiB → tickets = `{tk}` MiB；worker 后端：{ws}。".format(
        raw=_list_i(workers.get("raw_capacities_mib", [])),
        eff=_list_i(workers.get("effective_capacity_mib", [])),
        rs=workers.get("reserve_mb"),
        tk=_list_i(workers.get("tickets_mib", [])),
        ws=", ".join("domain{} {} MiB {}".format(wk.get("domain_id"), wk.get("capacity_mb"), wk.get("backend")) for wk in workers.get("workers", [])),
    ))
    if measured:
        w("  - 已用该动态握手 raw 重算扫描（`--source measured_handshake`）→ `raw/e3_capacity_scan_measured.{json,md}`；对照见 §2.6。")
else:
    w("- 动态握手：本次无 probe raw（`raw/e3_probe_workers.json` 不存在），未做 measured_handshake 重算；模型扫描使用默认 raw capacities `[{raws}] MiB`。".format(raws=RAW_CAPACITIES))
w("")
w("## 2. 容量扫描表（模型级，Qwen2-0.5B 几何，max_tokens={mt}，request_id={rid}）".format(mt=meta.get("max_tokens"), rid=meta.get("request_id")))
w("")
w("### 2.1 准入判定总表（context × 模式）")
w("")
w("| context | 标注 | CP=1 单域 | CP=2 ring 均分 | CP=2 ring capacity-aware |")
w("|---|---|---|---|---|")
for row in scan["scan"]:
    ctx = row["context"]
    if ctx > context_limit:
        mark = "模型级 + 超模型上下文墙"
    elif ctx >= 30000:
        mark = "模型级"
    else:
        mark = "—"
    w("| {ctx} | {mark} | {cp1} | {even} | {aware} |".format(
        ctx=_fi(ctx), mark=mark,
        cp1=_verdict_cell(row["cp1"]),
        even=_verdict_cell(row["ring_even"]),
        aware=_verdict_cell(row["ring_capacity_aware"])))
w("")
if _HI_GE_30K:
    _model_note = "30,000 及以上除 §4 探针最高档 {hi}（单次 CP=1 实测）外无物理实测，仅为离线准入模型结论".format(hi=_HI)
else:
    _model_note = "30,000 及以上无物理实测，仅为离线准入模型结论"
w("（`模型级`：{mn}；`超模型上下文墙`：context > {cl}，`beyond_model_context=true`，仅为准入账本判定，不代表模型可处理。）".format(mn=_model_note, cl=context_limit))
w("")
w("### 2.2 CP=1（单域，最佳域 domain {d}）逐域字节明细".format(d=ceilings.get("cp1_best_domain", 0)))
w("")
w("| context | domain | p_kv (bytes) | d_kv (bytes) | total_kv (bytes) | verdict |")
w("|---|---|---|---|---|---|")
for row in scan["scan"]:
    c = row["cp1"]
    w("| {ctx} | {dom} | {p} | {d} | {t} | {v} |".format(
        ctx=_fi(row["context"]), dom=c.get("domain"),
        p=_fi(c["p_kv_bytes"]), d=_fi(c["d_kv_bytes"]), t=_fi(c["total_kv_bytes"]),
        v=_verdict_cell(c)))
w("")
w("### 2.3 CP=2 ring 均分（chunks 均分，SD decode 账本）逐域字节明细")
w("")
w("| context | chunks [d0, d1] | p_kv [d0, d1] (bytes) | d_kv [d0, d1] (bytes) | total_kv [d0, d1] (bytes) | verdict |")
w("|---|---|---|---|---|---|")
for row in scan["scan"]:
    m = row["ring_even"]
    w("| {ctx} | {ch} | {p} | {d} | {t} | {v} |".format(
        ctx=_fi(row["context"]), ch=_list_i(m["chunks"]),
        p=_list_i(m["p_kv_bytes"]), d=_list_i(m["d_kv_bytes"]),
        t=_list_i(m["total_kv_bytes"]), v=_verdict_cell(m)))
w("")
w("### 2.4 CP=2 ring capacity-aware（最大余数分片，tickets 驱动）逐域字节明细")
w("")
w("| context | chunks [d0, d1] | p_kv [d0, d1] (bytes) | d_kv [d0, d1] (bytes) | total_kv [d0, d1] (bytes) | verdict |")
w("|---|---|---|---|---|---|")
for row in scan["scan"]:
    m = row["ring_capacity_aware"]
    w("| {ctx} | {ch} | {p} | {d} | {t} | {v} |".format(
        ctx=_fi(row["context"]), ch=_list_i(m["chunks"]),
        p=_list_i(m["p_kv_bytes"]), d=_list_i(m["d_kv_bytes"]),
        t=_list_i(m["total_kv_bytes"]), v=_verdict_cell(m)))
w("")
w("### 2.5 Ceilings 与聚合比（模型级）")
w("")
w("| 口径 | 最大 prompt tokens | 相对 CP=1 比 |")
w("|---|---|---|")
w("| CP=1 单域（domain {d}） | {v} | 1.0000× |".format(
    d=ceilings["cp1_best_domain"], v=_fi(ceilings["cp1_max_prompt_tokens"])))
w("| CP=2 ring 均分 | {v} | {r:.4f}× |".format(
    v=_fi(ceilings["ring_even_max_prompt_tokens"]),
    r=float(ceilings["aggregate_ratio_ring_even_over_cp1"])))
w("| CP=2 ring capacity-aware | {v} | {r:.4f}× |".format(
    v=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]),
    r=float(ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"])))
w("")
w("- 单域 ceilings（解析式 `floor((raw_d×1MiB − reserve×1MiB)/(layers×bptpl)) − max_tokens`）：")
for d in ceilings.get("cp1_by_domain", []):
    w("  - domain {dom}: raw={raw} MiB, budget={budget} bytes, max_prompt={mp} tokens".format(
        dom=d["domain"], raw=d["raw_capacity_mib"], budget=_fi(d["budget_bytes"]),
        mp=_fi(d["max_prompt_tokens"])))
w("- 聚合预算 `aggregate_budget_bytes = {b}`，相对 CP=1 预算比 = `{r:.4f}×`；decode 账本 counts = `{dc}`（max_tokens={mt} → d_kv[d] = counts[d]×512 B）。".format(
    b=_fi(ceilings["aggregate_budget_bytes"]),
    r=float(ceilings["aggregate_budget_ratio_over_cp1_budget"]),
    dc=_list_i(ceilings.get("decode_counts", [])), mt=meta.get("max_tokens")))
_ctx_tail = ("；30,000 及以上除 §4 探针最高档 {hi} 外无物理实测。".format(hi=_HI)
             if _HI_GE_30K else "；30,000 及以上无物理实测。")
w("- **模型上下文墙**：`context_limit = {cl}`；准入 ceilings（{c1} / {re} / {ra}）远高于上下文墙 → 对 Qwen2-0.5B，绑定约束是模型上下文长度而非准入账本{tail}".format(
    cl=context_limit,
    c1=_fi(ceilings["cp1_max_prompt_tokens"]),
    re=_fi(ceilings["ring_even_max_prompt_tokens"]),
    ra=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]),
    tail=_ctx_tail))
w("")
if measured:
    w("### 2.6 动态握手容量重算（measured_handshake）对照")
    w("")
    mmeta = measured["meta"]
    mceil = measured["ceilings"]
    w("| 口径 | raw capacities (MiB) | tickets (MiB) | CP=1 ceiling | ring 均分 ceiling | ring aware ceiling | aware/CP=1 |")
    w("|---|---|---|---|---|---|---|")
    w("| model（默认） | [{r}] | {t} | {c1} | {re} | {ra} | {x:.4f}× |".format(
        r=RAW_CAPACITIES, t=_list_i(tickets),
        c1=_fi(ceilings["cp1_max_prompt_tokens"]),
        re=_fi(ceilings["ring_even_max_prompt_tokens"]),
        ra=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]),
        x=float(ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"])))
    w("| measured_handshake | [{r}] | {t} | {c1} | {re} | {ra} | {x:.4f}× |".format(
        r=", ".join(str(v) for v in mmeta.get("raw_capacities_mib", [])),
        t=_list_i(mmeta.get("tickets_mib", [])),
        c1=_fi(mceil["cp1_max_prompt_tokens"]),
        re=_fi(mceil["ring_even_max_prompt_tokens"]),
        ra=_fi(mceil["ring_capacity_aware_max_prompt_tokens"]),
        x=float(mceil["aggregate_ratio_ring_capacity_aware_over_cp1"])))
    w("")
w("### 2.7 账本并发（byte-ledger bound，非实现并发上限）")
w("")
led = scan.get("ledger_concurrency", {})
w("- note：{}".format(led.get("note", "")))
w("")
w("| context | mode | domain | total_kv_request (bytes) | concurrency (budget) | concurrency (raw) |")
w("|---|---|---|---|---|---|")
for r in led.get("rows", []):
    if r.get("mode") == "cp1":
        w("| {ctx} | cp1 | {dom} | {t} | {cb} | {cr} |".format(
            ctx=_fi(r["context"]), dom=r.get("domain"), t=_fi(r["total_kv_request_bytes"]),
            cb=r.get("concurrency_with_budget"), cr=r.get("concurrency_raw_capacity")))
    else:
        for pd in r.get("per_domain", []):
            w("| {ctx} | {mode} | {dom} | {t} | {cb} | {cr} |".format(
                ctx=_fi(r["context"]), mode=r.get("mode"), dom=pd.get("domain"),
                t=_fi(pd["total_kv_request_bytes"]),
                cb=pd.get("concurrency_with_budget"), cr=pd.get("concurrency_raw_capacity")))
w("")
w("## 3. 账本核对表（Python 容量模型逐行复算 Rust coordinator 准入日志）")
w("")
if not checks:
    w("- 无 `raw/e3_capacity_checks.json`（未运行 model/analyze 日志核对）。")
else:
    w("| 日志 | 文件 | 状态 | checked | mismatches | skipped | unparsed | 说明 |")
    w("|---|---|---|---|---|---|---|---|")
    for e in checks.get("entries", []):
        res = e.get("result") or {}
        w("| {n} | `{log}` | {st} | {c} | {m} | {s} | {u} | {note} |".format(
            n=e["name"], log=_cell(_rel(e.get("log", "")), 110), st=e.get("status"),
            c=res.get("checked", "—"), m=res.get("mismatches", "—"),
            s=res.get("skipped", "—"), u=res.get("unparsed_admission_lines", "—"),
            note=_cell(e.get("note", ""), 110)))
    t = checks.get("totals", {})
    w("| **合计** | | | **{c}** | **{m}** | **{s}** | **{u}** | logs_checked={lc}, skipped_missing={ls} |".format(
        c=t.get("checked", 0), m=t.get("mismatches", 0), s=t.get("skipped", 0),
        u=t.get("unparsed_admission_lines", 0), lc=t.get("logs_checked", 0),
        ls=t.get("logs_skipped_missing", 0)))
    w("")
    for e in checks.get("entries", []):
        res = e.get("result")
        if not res:
            continue
        details = res.get("details", [])
        ok_n = sum(1 for d in details if d.get("ok"))
        bad = [d for d in details if not d.get("ok")]
        line = "- `{n}`：details {ok}/{tot} ok；checked={c} mismatches={m} skipped={s}".format(
            n=e["name"], ok=ok_n, tot=len(details), c=res.get("checked"),
            m=res.get("mismatches"), s=res.get("skipped"))
        sk = res.get("skipped_details") or []
        if sk:
            line += "；skipped 说明：" + "；".join(_cell(x, 110) for x in sk[:3])
        if bad:
            msgs = []
            for d in bad[:5]:
                msgs.append("{}: {}".format(d.get("kind"), "; ".join(d.get("mismatches", [])[:2])))
            line += "；MISMATCH：" + " | ".join(msgs)
        w(line)
    if t.get("mismatches", 0) == 0 and t.get("checked", 0) > 0:
        w("")
        w("- **结论**：全部 {lc} 份日志 {c} 条记录逐字段复算一致（mismatches=0）→ Python 容量模型（bptpl/workspace/tickets/分片/SD decode 账本/拒绝判定）与 Rust coordinator 真实准入日志一致。".format(
            lc=t.get("logs_checked", 0), c=t.get("checked", 0)))
w("")
w("## 4. 物理探针表（两域 CP=1，max_tokens={mt}，单次扫描，失败即停）".format(mt=_P_MAX_TOKENS))
w("")
if not probe:
    w("- 本次未运行物理探针（`raw/e3_probe_results.json` 不存在；PHASE=model 或 SKIP_PROBE=1 复用）。")
elif probe.get("blocked"):
    b = probe.get("blocked") or {}
    w("- **探针阻塞**（不重试刷结果）：`{r}` — {d}（记录时间 {t}）".format(
        r=b.get("reason"), d=_cell(b.get("detail", ""), 240), t=b.get("checked_at")))
elif not probe.get("rows"):
    w("- 探针无 rows（stop_reason={}）。".format(probe.get("stop_reason")))
else:
    w("| # | length | 并发 | HTTP | finish_reason | prefill ms | decode ms | wall ms | worker0 RSS (MiB) | laptop GPU used (MiB) | admission | status |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in probe.get("rows", []):
        rss_b, rss_a = r.get("worker0_rss_kb_before"), r.get("worker0_rss_kb_after")
        if isinstance(rss_b, int) and isinstance(rss_a, int):
            rss_cell = "{:.0f}→{:.0f}".format(rss_b / 1024.0, rss_a / 1024.0)
        else:
            rss_cell = "n/a"
        gpu_b, gpu_a = r.get("gpu_used_mib_before"), r.get("gpu_used_mib_after")
        if isinstance(gpu_b, int) and isinstance(gpu_a, int):
            gpu_cell = "{}→{}".format(gpu_b, gpu_a)
        else:
            gpu_cell = "n/a"
        adm = r.get("admission_status")
        if adm is None:
            adm_cell = "n/a"
        elif r.get("admission_domain") is not None:
            adm_cell = "{} d{}".format(adm, r["admission_domain"])
        else:
            adm_cell = str(adm)
        wall_cell = _fm(r.get("wall_ms"))
        if r.get("concurrency") == 2 and r.get("pair_wall_ms") is not None:
            wall_cell += "（pair {}）".format(_fm(r.get("pair_wall_ms")))
        status_cell = r.get("status")
        if r.get("status") != "ok":
            status_cell = "failure: " + _cell(r.get("error") or "", 120)
        w("| {seq} | {len} | {conc} | {http} | {fin} | {pre} | {dec} | {wall} | {rss} | {gpu} | {adm} | {st} |".format(
            seq=r.get("seq"), len=_fi(r["length"]), conc=r.get("concurrency"),
            http=r.get("http_code"), fin=r.get("finish_reason"),
            pre=_fm(r.get("prefill_ms")), dec=_fm(r.get("decode_ms")),
            wall=wall_cell, rss=rss_cell, gpu=gpu_cell, adm=adm_cell,
            st=_cell(status_cell, 140)))
    w("")
    conf = probe.get("config", {})
    w("- 配置：lengths=`{l}`，PROBE_CONCURRENCY={c}，max_tokens={mt}，timeout={t}s，reserve={rs} MiB，HTTP `{u}`；动态握手 raw={raw} MiB。".format(
        l=", ".join(str(x) for x in conf.get("lengths", [])), c=_P_CONCURRENCY,
        mt=_P_MAX_TOKENS, t=_P_TIMEOUT_S, rs=conf.get("reserve_mb"),
        u=probe.get("http_url"), raw=_list_i(probe.get("raw_capacities_mib", []) or [])))
    if probe.get("stopped_at_length") is not None:
        w("- **提前停止**：stopped_at_length={l}，stop_reason={r}（失败档位之后不再发送；不重试不隐藏）。".format(
            l=probe.get("stopped_at_length"), r=_cell(probe.get("stop_reason", ""), 200)))
    else:
        w("- 全部档位完成（无失败）。")
w("")
w("## 5. 结论摘要")
w("")
w("### 5.1 模型级（离线容量模型 + 账本核对）")
w("")
vs = scan.get("verdict_summary", {})


def _range_line(label, key):
    m = vs.get(key, {})
    acc = m.get("accepted_contexts") or []
    rej = m.get("rejected_contexts") or []
    return "- {label}：accepted contexts = {a}；rejected contexts = {r}。".format(
        label=label,
        a=", ".join(_fi(c) for c in acc) if acc else "无",
        r=", ".join(_fi(c) for c in rej) if rej else "无")


if vs:
    w(_range_line("CP=1 单域", "cp1"))
    w(_range_line("CP=2 ring 均分", "ring_even"))
    w(_range_line("CP=2 ring capacity-aware", "ring_capacity_aware"))
w("- 几何与参数：bptpl={b} B/token/层（{ba} B/token 全层），raw=[{r}] MiB，reserve={rs} MiB → tickets={t} MiB。".format(
    b=meta.get("bytes_per_token_per_layer"), ba=meta.get("bytes_per_token_all_layers"),
    r=RAW_CAPACITIES, rs=RESERVE, t=_list_i(tickets)))
w("- 准入 ceilings：CP=1 单域 {c1} tokens；CP=2 ring 均分 {re}（{x1:.4f}×）；CP=2 ring capacity-aware {ra}（{x2:.4f}×）。".format(
    c1=_fi(ceilings["cp1_max_prompt_tokens"]), re=_fi(ceilings["ring_even_max_prompt_tokens"]),
    ra=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]),
    x1=float(ceilings["aggregate_ratio_ring_even_over_cp1"]),
    x2=float(ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"])))
if checks:
    t = checks.get("totals", {})
    if t.get("mismatches", 0) == 0:
        w("- 账本核对：{lc} 份日志（004/005/probe）共 checked={c} 条，mismatches=0，skipped={s}，unparsed={u} → Python 容量模型与 Rust 准入日志逐字段一致。".format(
            lc=t.get("logs_checked", 0), c=t.get("checked", 0), s=t.get("skipped", 0),
            u=t.get("unparsed_admission_lines", 0)))
    else:
        w("- 账本核对：**mismatches={m}**（logs_checked={lc}, checked={c}）→ 存在模型与日志不一致，详见 §3 与 raw/e3_capacity_checks.json（只记录，不改 Rust）。".format(
            m=t.get("mismatches", 0), lc=t.get("logs_checked", 0), c=t.get("checked", 0)))
if PROBE_HI is not None:
    _wall_mid = "（§4 实测：最高 {hi} tokens 成功，单次 CP=1 / max_tokens=1）".format(hi=_HI)
    _wall_tail = "超过 {hi} 的档位无物理实测，§2 表中结论均为模型级。".format(hi=_HI)
else:
    _wall_mid = "（§4 实测）"
    _wall_tail = "30,000 及以上无物理实测，§2 表中结论均为模型级。"
w("- 三类墙：准入账本墙（CP=1 ~{c1} / ring ~{ra} tokens） ≫ 模型上下文墙（{cl}） ≫ 物理可达墙{mid}；{tail}".format(
    c1=_fi(ceilings["cp1_max_prompt_tokens"]),
    ra=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]), cl=context_limit,
    mid=_wall_mid, tail=_wall_tail))
w("")
w("### 5.2 实测（物理探针，仅两域 CP=1 / Qwen2-0.5B）")
w("")
if not probe:
    w("- 本次未运行物理探针（无 `raw/e3_probe_results.json`）；物理可达性未测。")
elif probe.get("blocked"):
    b = probe.get("blocked") or {}
    w("- 探针阻塞：`{r}` — {d}；物理可达性未测（原因如上，不重试刷结果）。".format(
        r=b.get("reason"), d=_cell(b.get("detail", ""), 240)))
elif not probe.get("rows"):
    w("- 探针无 rows（stop_reason={}）；物理可达性未测。".format(probe.get("stop_reason")))
else:
    rows = probe.get("rows", [])
    single_rows = [r for r in rows if r.get("concurrency") == 1]
    ok_single = [r for r in single_rows if r.get("status") == "ok"]
    fail_rows = [r for r in rows if r.get("status") != "ok"]
    if ok_single:
        w("- 顺序单请求（concurrency=1）成功档位：{l}（首个档位 prefill {p} ms / wall {wa} ms；详见 §4 表）。".format(
            l=", ".join(_fi(r["length"]) for r in ok_single),
            p=_fm(ok_single[0].get("prefill_ms")), wa=_fm(ok_single[0].get("wall_ms"))))
    pair_rows = [r for r in rows if r.get("concurrency") == 2]
    if pair_rows:
        ok_pair = [r for r in pair_rows if r.get("status") == "ok"]
        w("- 并发对（PROBE_CONCURRENCY=2）：{n}/{tot} 成功；pair_wall 见 §4 表。".format(n=len(ok_pair), tot=len(pair_rows)))
    if fail_rows:
        f = fail_rows[0]
        w("- 首个失败：length={l} concurrency={c} — {e}；按协议停止后续档位（stopped_at_length={sl}）。".format(
            l=_fi(f["length"]), c=f.get("concurrency"), e=_cell(f.get("error") or "", 200),
            sl=probe.get("stopped_at_length")))
    else:
        w("- 全部探针档位成功（无失败/超时/崩溃）；服务在每档后均存活（`/health`）。")
    if PROBE_HI is not None:
        _scan_tail = "最高成功档 {hi}；超过 {hi} 未做物理实测，不写成功率。".format(hi=_HI)
    else:
        _scan_tail = "30,000 及以上未做物理实测，不写成功率。"
    w("- 探针仅覆盖 `PROBE_LENGTHS={l}` 的两域 CP=1 单次扫描；{tail}".format(l=_P_LENGTHS, tail=_scan_tail))
w("")
w("### 5.3 诚实边界（spec S4 逐条）")
w("")
w("- **零 Rust 改动**：容量模型仅 Python 复算并与 004/005/probe 真实 coordinator 日志核对；发现不一致只记录、不改 Rust 生产代码。")
if PROBE_HI is not None:
    w("- **探针覆盖边界与模型口径**：物理探针最高档 {hi}（单次 CP=1、max_tokens=1 单请求），超过该档不做物理实跑、其结论为模型口径；单档成功不代表更高档/批量并发/CP=2 ring 可行（CP=2 ring 的 Tailscale 0.1–0.2 MB/s 带宽约束仍适用；历史 phase3 归档（Qwen2.5-3B 远端 GPU、不同栈与后端）仅作边界引用，不当 E3 实测）。".format(hi=_HI))
else:
    w("- **30k 及以上为模型口径**：不做 30k+ 物理 prefill/decode 实跑（Tailscale 带宽 0.1–0.2 MB/s 与 MPS 显存/计算不可达）；历史 phase3 归档（Qwen2.5-3B 远端 GPU、不同栈与后端）仅作边界引用，不当 E3 实测。")
w("- **探针范围**：仅 Qwen2-0.5B 两域 CP=1（`--dispatch-mode cp1`），不跑 Qwen2.5-7B/3B；不做 CP=2 ring 物理扫描（ring 结论为模型级）。")
w("- **无统计显著性**：不做多次重复/显著性检验；不做物理限速注入；不做抢占/驱逐/分页策略。")
w("- **探针协议**：单次顺序扫描（可选 `PROBE_CONCURRENCY=2` 并发对），`max_tokens={mt}`、单档超时 {t}s；任一档超时/崩溃/连接断开/非 200/`finish_reason=error`/prompt token 数不符 → 记 `failure` 并停止后续档位（不重试不隐藏）；失败档位不写成成功。".format(
    mt=_P_MAX_TOKENS, t=_P_TIMEOUT_S))
w("- **动态握手波动**：domain1 raw capacity 随 GPU 空闲显存波动（005 观察 6325–6505 MiB 量级）；`measured_handshake` 重算反映本次握手值，不替代默认口径。")
w("- **账本并发 ≠ 实现并发**：`ledger_concurrency` 为字节账本上界（含 budget 与 raw 两口径），CP=1 每域互斥 1 请求、ring 单组占两域，不是当前实现允许的并发数。")
_scope_txt = ("物理探针结论仅覆盖 §4 所列档位（最高 {hi}）".format(hi=_HI)
              if PROBE_HI is not None else "物理探针结论仅覆盖 §4 所列档位")
w("- **模型级 vs 实测**：模型级结论不含物理可达性；{st}；`beyond_model_context=true` 仅为准入账本结果，不代表模型可处理（> {cl} 超出 Qwen2-0.5B `max_position_embeddings`）。".format(st=_scope_txt, cl=context_limit))

summary_path = os.path.join(REPORT_DIR, "summary.md")
os.makedirs(REPORT_DIR, exist_ok=True)
with open(summary_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L).rstrip() + "\n")

C = []


def cw(line=""):
    C.append(line)


cw("# 008 e3-capacity-scan / S8-3 — E3 容量边界扫描 + 准入日志核对 + 可达规模探针 复跑命令")
cw("# 运行时间: {l}（UTC {u}）；脚本 PHASE={p}".format(l=DATE_LOCAL, u=DATE_UTC, p=PHASE))
cw("# 代码基线: {c}（零 Rust 改动：容量模型为 Python 同构复算，不改 Rust 生产代码）".format(c=COMMIT))
cw("# 原始产物写入 reports/008-e3-capacity-scan/raw/ (已由 .gitignore 的 reports/**/raw/ 忽略)。")
cw("")
cw("## 0. 输入与拓扑")
cw("#   Mac (coordinator + worker0, MPS): {m}, 模型 {d}".format(m=MAC_ADDR, d=MODEL_DIR))
cw("#   laptop (worker1, CUDA RTX 4060 Laptop 8GB): {g} (user stark), 快照 /tmp/hcp-m0.3-src".format(g=GPU_HOST))
cw("#   模型参数：raw capacities=[{r}] MiB，reserve={rs} MiB".format(r=RAW_CAPACITIES, rs=RESERVE))
cw("#   几何：Qwen2-0.5B layers=24 kv_heads=2 head_dim=64 elem_bytes=2 -> bptpl=512 B/token/layer (12288 B/token)")
cw("#   端口：coordinator={c} worker0={w0} worker1={w1} http={h}".format(c=COORD_PORT, w0=W0_PORT, w1=W1_PORT, h=HTTP_PORT))
cw("")
cw("## 1. 静态检查")
cw("cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn")
cw("bash -n scripts/run_e3_capacity_scan.sh")
cw("python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py")
cw("python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'")
cw("# 结果：bash -n OK；py_compile OK；unittest 166 tests OK（006 基线 115 + 008 新增 51）")
cw("")
cw("## 2. 模型阶段（离线，零硬件依赖）")
cw("PHASE=model bash scripts/run_e3_capacity_scan.sh")
cw("# 等价单命令：")
cw("python3 -m experiments.bench.cli capacity-scan --raw-capacity-mb {r} --reserve-mb {rs} --source model \\".format(r=RAW_CAPACITIES, rs=RESERVE))
cw("  --out-json reports/008-e3-capacity-scan/raw/e3_capacity_scan.json \\")
cw("  --out-md reports/008-e3-capacity-scan/raw/e3_capacity_scan.md")
cw("# 日志核对（capacity-check，写 raw/e3_capacity_checks.json；mismatches>0 非零退出）：")
cw("#   004-cp1:      --coordinator-log reports/004-cp1-smoke/raw/cp1_coordinator.log --raw-capacity-mb 8192,6125 --reserve-mb 6000 --max-tokens 3 --prompts 64,128 --rejected-prompts 200000")
cw("#   005-cp1:      --coordinator-log reports/005-e2-dispatch-comparison/raw/cp1_coordinator.log --raw-capacity-mb 8192,6485 --reserve-mb 1536 --max-tokens 2 --prompts 105,102,38,39")
cw("#   005-ring:     --coordinator-log reports/005-e2-dispatch-comparison/raw/ring_coordinator.log --raw-capacity-mb 8192,6505 --reserve-mb 1536 --max-tokens 2 --prompts 105,102,38,39")
cw("#   005-adaptive: --coordinator-log reports/005-e2-dispatch-comparison/raw/adaptive_coordinator.log --raw-capacity-mb 8192,6325 --reserve-mb 1536 --max-tokens 2 --prompts 105,102,38,39")
cw("#   probe:        raw 取 raw/e3_probe_workers.json 动态握手值，prompts 取 raw/e3_probe_results.json 已准入行（按 coord request id 序）")
cw("")
cw("## 3. 物理探针阶段（两域硬件 + ssh；仅 Qwen2-0.5B / CP=1 / max_tokens={mt}）".format(mt=_P_MAX_TOKENS))
cw("PHASE=probe bash scripts/run_e3_capacity_scan.sh")
cw("# 本次 probe 关键 env（probe raw 配置；无 probe raw 时为默认）：PROBE_LENGTHS=\"{l}\" PROBE_CONCURRENCY={c} PROBE_TIMEOUT_S={t} RESERVE={rs}".format(l=_P_LENGTHS, c=_P_CONCURRENCY, t=_P_TIMEOUT_S, rs=RESERVE))
cw("# 流程：本地/远端预检 -> gen_prompt 生成 raw/prompts/prompt_<n>.txt -> 启动两域服务")
cw("#   （coordinator --dispatch-mode cp1 --scheduling-policy fcfs --activation-reserve-mb {rs} --trace-jsonl raw/probe_trace.jsonl）".format(rs=RESERVE))
cw("#   -> GET /workers -> raw/e3_probe_workers.json -> 逐档 POST /v1/completions（失败即停，不重试）")
cw("#   -> raw/e3_probe_results.json -> GET /metrics /workers after -> 停服务")
cw("")
cw("## 4. 分析阶段（离线）")
cw("SKIP_PROBE=1 PHASE=analyze bash scripts/run_e3_capacity_scan.sh")
cw("# 或 PHASE=all（model -> probe -> analyze；probe 阻塞/失败仍继续 analyze，最终按 probe 退出码返回）")
cw("# analyze：重跑日志核对（含 probe 日志）-> 若 raw/e3_probe_workers.json 存在用动态 raw 重跑")
cw("#   capacity-scan --source measured_handshake -> raw/e3_capacity_scan_measured.{json,md}")
cw("#   -> 生成 reports/008-e3-capacity-scan/{summary.md,cmd.txt}")
cw("")
cw("## 5. 本次运行摘要")
cw("#   scan: CP=1 ceiling={c1} / ring even={re} / ring aware={ra}；aware/CP=1={x:.4f}x".format(
    c1=_fi(ceilings["cp1_max_prompt_tokens"]),
    re=_fi(ceilings["ring_even_max_prompt_tokens"]),
    ra=_fi(ceilings["ring_capacity_aware_max_prompt_tokens"]),
    x=float(ceilings["aggregate_ratio_ring_capacity_aware_over_cp1"])))
if checks:
    t = checks.get("totals", {})
    cw("#   checks: logs_checked={lc} skipped_missing={ls} checked={c} mismatches={m} skipped={s} unparsed={u}".format(
        lc=t.get("logs_checked", 0), ls=t.get("logs_skipped_missing", 0), c=t.get("checked", 0),
        m=t.get("mismatches", 0), s=t.get("skipped", 0), u=t.get("unparsed_admission_lines", 0)))
if not probe:
    cw("#   probe: not run (no raw/e3_probe_results.json)")
elif probe.get("blocked"):
    b = probe.get("blocked") or {}
    cw("#   probe: BLOCKED reason={r} detail={d}".format(r=b.get("reason"), d=_cell(b.get("detail", ""), 160)))
else:
    prows = probe.get("rows", [])
    pok = sum(1 for r in prows if r.get("status") == "ok")
    cw("#   probe: rows={n} ok={ok} failed={f} stopped_at_length={sl} stop_reason={sr}".format(
        n=len(prows), ok=pok, f=len(prows) - pok,
        sl=probe.get("stopped_at_length"), sr=_cell(probe.get("stop_reason") or "", 160)))
cw("")
cmd_path = os.path.join(REPORT_DIR, "cmd.txt")
with open(cmd_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(C).rstrip() + "\n")
print("wrote {} and {}".format(summary_path, cmd_path))
PY
    echo "=== wrote ${REPORT_DIR}/summary.md and ${REPORT_DIR}/cmd.txt ==="
}

case "${PHASE}" in
    all)
        run_model_phase
        PROBE_RC=0
        run_probe_phase || PROBE_RC=$?
        run_analyze_phase
        if [ "${PROBE_RC}" -ne 0 ]; then
            echo "WARN: probe phase exited ${PROBE_RC} (see raw/e3_probe_results.json); analyze still completed" >&2
        fi
        exit "${PROBE_RC}"
        ;;
    model)
        run_model_phase
        ;;
    probe)
        run_probe_phase
        ;;
    analyze)
        run_analyze_phase
        ;;
    *)
        echo "ERROR: unknown PHASE=${PHASE} (expected all|model|probe|analyze)" >&2
        exit 2
        ;;
esac

echo "=== e3 capacity scan done (phase=${PHASE}, raw=${RAW_DIR}) ==="
