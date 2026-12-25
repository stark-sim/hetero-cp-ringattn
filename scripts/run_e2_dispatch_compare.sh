#!/bin/bash
# 005 FR-503 / S5-3: E2 mixed-workload dispatch comparison
# (ring / cp1 / adaptive) on the two-domain deployment:
# Mac MPS (coordinator + worker 0) + laptop RTX 4060 CUDA (worker 1)
# via the non-destructive /tmp/hcp-m0.3-src source snapshot on the laptop.
#
# Usage:
#   bash scripts/run_e2_dispatch_compare.sh                 # PHASE=all
#   PHASE=ring bash scripts/run_e2_dispatch_compare.sh
#   PHASE=cp1 bash scripts/run_e2_dispatch_compare.sh
#   PHASE=adaptive bash scripts/run_e2_dispatch_compare.sh
#   PHASE=compare bash scripts/run_e2_dispatch_compare.sh   # local only, no ssh
#
# Per-arm pipeline: gen-trace -> pre-generate prompts -> start two-domain
# service (coordinator --dispatch-mode <arm> --scheduling-policy fcfs
# --trace-jsonl raw/<arm>_trace.jsonl) -> experiments.bench.cli drive ->
# capture /metrics + stop service -> log evidence -> runtime-events ->
# aggregate -> bench report.  PHASE=compare runs compare-arms over the three
# arm reports.
#
# Raw outputs go to reports/005-e2-dispatch-comparison/raw/ (git-ignored); the
# committed artifacts are cmd.txt + summary.md.
#
# Honest scope notes (see docs/specs/005-e2-dispatch-comparison/spec.md):
#   * On N=2 domains, "pool + fixed CP=2" has the same topology as the static
#     ring (both occupy both domains with cp_degree=2); ring represents it.
#   * Every request in the default trace fits a single domain, so adaptive
#     is structurally expected to match cp1 (report any deviation honestly).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-005-e2-dispatch-comparison}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
mkdir -p "${RAW_DIR}"
PHASE="${PHASE:-all}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

GPU_HOST="${GPU_HOST:-100.96.154.1}"
GPU_USER="${GPU_USER:-stark}"
GPU_SSH="${GPU_USER}@${GPU_HOST}"
GPU_REPO_DIR="${GPU_REPO_DIR:-/tmp/hcp-m0.3-src}"
GPU_ADDR="${GPU_ADDR:-${GPU_HOST}}"
MAC_ADDR="${MAC_ADDR:-100.121.35.138}"
MODEL_DIR="${MODEL_DIR:-/Users/stark_sim/models/qwen2-0.5b}"

# Port block for E2 (disjoint from 003's 29510-29522/18080 and 004's
# 29610-29642/18180-18183); arms run sequentially and reuse the same ports.
COORD_PORT="${COORD_PORT:-29710}"
W0_PORT="${W0_PORT:-29711}"
W1_PORT="${W1_PORT:-29712}"
HTTP_PORT="${HTTP_PORT:-18190}"

# Default capacity parameter (production default 1536 MiB, not 004's 6000
# boundary-construction reserve). Override with RESERVE or
# ACTIVATION_RESERVE_MB.
RESERVE="${RESERVE:-${ACTIVATION_RESERVE_MB:-1536}}"

# Deterministic mixed trace parameters (override via env; seed goes to meta).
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

BINARY="${REPO_ROOT}/rust/target/release/hcp-ringattn-rust"
GEN_PROMPT="${REPO_ROOT}/rust/target/release/gen_prompt"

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

ensure_trace() {
    echo "=== Generating deterministic mixed trace (seed=${TRACE_SEED}, n=${NUM_REQUESTS}, long_ratio=${LONG_RATIO}) ==="
    "${PYTHON_BIN}" -m experiments.bench.cli gen-trace \
        --out "${RAW_DIR}/e2_trace.jsonl" \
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

ensure_prompts() {
    local prompt_dir="${RAW_DIR}/prompts"
    local tokenizer="${MODEL_DIR}/tokenizer.json"
    mkdir -p "${prompt_dir}"
    if [ ! -f "${tokenizer}" ]; then
        echo "ERROR: tokenizer not found: ${tokenizer}" >&2
        exit 1
    fi
    local n
    local token_counts
    token_counts="$("${PYTHON_BIN}" - "${RAW_DIR}/e2_trace.jsonl" <<'PY'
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
            tail -20 "${RAW_DIR}/gen_prompt_${n}.log" >&2 || true
            exit 1
        fi
    done <<< "${token_counts}"
}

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

# Start coordinator + both workers for one arm and wait until both worker
# handshakes complete (/health reachable). Extra args are forwarded to the
# coordinator (e.g. --dispatch-mode ring --scheduling-policy fcfs).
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
        echo "ERROR: HTTP API not ready (${tag})"
        tail -30 "${RAW_DIR}/${tag}_coordinator.log" || true
        exit 1
    fi
    echo "health: $(cat "${RAW_DIR}/${tag}_health_before.json")"
    curl -s --max-time 10 "http://localhost:${http_port}/workers" > "${RAW_DIR}/${tag}_workers_before.json" || true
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

count_log_evidence() {
    local tag="$1"
    local coord="${RAW_DIR}/${tag}_coordinator.log"
    local w0="${RAW_DIR}/${tag}_worker0.log"
    local w1="${RAW_DIR}/${tag}_worker1.log"
    {
        printf 'coordinator_ring_attention_lines=%s\n' "$(grep -c '\[ring_attention\]' "${coord}" 2>/dev/null || true)"
        printf 'worker0_ring_attention_lines=%s\n' "$(grep -c '\[ring_attention\]' "${w0}" 2>/dev/null || true)"
        printf 'worker1_ring_attention_lines=%s\n' "$(grep -c '\[ring_attention\]' "${w1}" 2>/dev/null || true)"
        printf 'worker0_standalone_prefill_commands=%s\n' "$(grep -c 'received command: StandalonePrefill' "${w0}" 2>/dev/null || true)"
        printf 'worker1_standalone_prefill_commands=%s\n' "$(grep -c 'received command: StandalonePrefill' "${w1}" 2>/dev/null || true)"
        printf 'worker0_standalone_decode_commands=%s\n' "$(grep -c 'received command: StandaloneDecode' "${w0}" 2>/dev/null || true)"
        printf 'worker1_standalone_decode_commands=%s\n' "$(grep -c 'received command: StandaloneDecode' "${w1}" 2>/dev/null || true)"
        printf 'worker0_ring_prefill_commands=%s\n' "$(grep -c 'received command: Prefill' "${w0}" 2>/dev/null || true)"
        printf 'worker1_ring_prefill_commands=%s\n' "$(grep -c 'received command: Prefill' "${w1}" 2>/dev/null || true)"
    } > "${RAW_DIR}/${tag}_log_evidence.txt"
    cat "${RAW_DIR}/${tag}_log_evidence.txt"
}

run_arm_phase() {
    local arm="$1"
    local tag="${arm}"
    local drive_dir="${RAW_DIR}/${tag}_drive"
    echo "=== E2 arm ${arm}: dispatch-mode=${arm}, scheduling-policy=fcfs, reserve=${RESERVE} MiB, trace=${RAW_DIR}/e2_trace.jsonl ==="
    ensure_trace
    ensure_prompts
    start_two_domain_service "${tag}" "${COORD_PORT}" "${W0_PORT}" "${W1_PORT}" "${HTTP_PORT}" \
        --dispatch-mode "${arm}" --scheduling-policy fcfs
    mkdir -p "${drive_dir}"
    echo "=== Driving trace for arm ${arm} (timeout=${DRIVE_TIMEOUT_S}s, max_wall=${DRIVE_MAX_WALL_S}s) ==="
    "${PYTHON_BIN}" -m experiments.bench.cli drive \
        --trace "${RAW_DIR}/e2_trace.jsonl" \
        --base-url "http://127.0.0.1:${HTTP_PORT}" \
        --prompt-dir "${RAW_DIR}/prompts" \
        --out-dir "${drive_dir}" \
        --timeout-s "${DRIVE_TIMEOUT_S}" \
        --max-wall-s "${DRIVE_MAX_WALL_S}" 2>&1 | tee "${RAW_DIR}/${tag}_drive.log"
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/metrics" > "${RAW_DIR}/${tag}_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/workers" > "${RAW_DIR}/${tag}_workers_after.json" || true
    stop_two_domain_service
    count_log_evidence "${tag}"
    echo "=== Runtime events + aggregate for arm ${arm} ==="
    "${PYTHON_BIN}" -m experiments.bench.cli runtime-events \
        --trace "${RAW_DIR}/e2_trace.jsonl" \
        --coord-trace "${RAW_DIR}/${tag}_trace.jsonl" \
        --map "${drive_dir}/request_map.jsonl" \
        --out "${RAW_DIR}/${tag}_events.jsonl" 2>&1 | tee "${RAW_DIR}/${tag}_runtime_events.log"
    "${PYTHON_BIN}" -m experiments.bench.cli aggregate \
        --trace "${RAW_DIR}/e2_trace.jsonl" \
        --events "${RAW_DIR}/${tag}_events.jsonl" \
        --out-json "${RAW_DIR}/${tag}_bench_report.json" \
        --out-md "${RAW_DIR}/${tag}_bench_report.md" \
        --model qwen2-0.5b \
        --hardware "mac-mps:0+laptop-cuda:0" \
        --data-source runtime:coordinator-trace \
        --meta "arm=${arm}" \
        --meta "param.dispatch_mode=${arm}" \
        --meta "param.seed=${TRACE_SEED}"
}

run_compare_phase() {
    echo "=== Comparing arms from ${RAW_DIR} ==="
    local arms="${ARMS:-ring cp1 adaptive}"
    local specs=()
    local arm
    local missing=0
    for arm in ${arms}; do
        local report="${RAW_DIR}/${arm}_bench_report.json"
        if [ -f "${report}" ]; then
            specs+=("${arm}=${report}")
        else
            echo "WARN: missing bench report for arm ${arm}: ${report}" >&2
            missing=$((missing + 1))
        fi
    done
    if [ "${#specs[@]}" -eq 0 ]; then
        echo "ERROR: no arm bench reports found in ${RAW_DIR}; run PHASE=all|ring|cp1|adaptive first" >&2
        return 1
    fi
    if [ "${missing}" -gt 0 ]; then
        echo "WARN: comparing ${#specs[@]} arm(s); ${missing} arm(s) missing (partial table, not a full E2 comparison)" >&2
    fi
    "${PYTHON_BIN}" -m experiments.bench.cli compare-arms \
        --out-json "${RAW_DIR}/e2_compare.json" \
        --out-md "${RAW_DIR}/e2_compare.md" \
        "${specs[@]}"
    cat "${RAW_DIR}/e2_compare.md"
}

case "${PHASE}" in
    all)
        run_arm_phase ring
        run_arm_phase cp1
        run_arm_phase adaptive
        run_compare_phase
        ;;
    ring|cp1|adaptive)
        run_arm_phase "${PHASE}"
        ;;
    compare)
        run_compare_phase
        ;;
    *)
        echo "ERROR: unknown PHASE=${PHASE} (expected all|ring|cp1|adaptive|compare)" >&2
        exit 2
        ;;
esac

echo "=== e2 dispatch compare done (phase=${PHASE}, raw=${RAW_DIR}) ==="
