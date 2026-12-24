#!/bin/bash
# 003 FR-303 / S1-5: two-domain HTTP mixed-request smoke + G1 CLI logits compare.
#
# Topology: Mac MPS (coordinator + worker 0) + laptop RTX 4060 CUDA (worker 1)
# via the non-destructive /tmp/hcp-m0.3-src source snapshot on the laptop.
#
# Usage:
#   bash scripts/run_scheduler_v1_smoke.sh              # PHASE=all
#   PHASE=http bash scripts/run_scheduler_v1_smoke.sh
#   PHASE=g1 bash scripts/run_scheduler_v1_smoke.sh
#
# Raw outputs go to reports/003-scheduler-v1-smoke/raw/ (git-ignored); the
# committed artifacts are cmd.txt + summary.md written from those logs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-003-scheduler-v1-smoke}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
mkdir -p "${RAW_DIR}"
PHASE="${PHASE:-all}"

GPU_HOST="${GPU_HOST:-100.96.154.1}"
GPU_USER="${GPU_USER:-stark}"
GPU_SSH="${GPU_USER}@${GPU_HOST}"
GPU_REPO_DIR="${GPU_REPO_DIR:-/tmp/hcp-m0.3-src}"
GPU_ADDR="${GPU_ADDR:-${GPU_HOST}}"
MAC_ADDR="${MAC_ADDR:-100.121.35.138}"
MODEL_DIR="${MODEL_DIR:-/Users/stark_sim/models/qwen2-0.5b}"

COORD_PORT="${COORD_PORT:-29510}"
W0_PORT="${W0_PORT:-29511}"
W1_PORT="${W1_PORT:-29512}"
HTTP_PORT="${HTTP_PORT:-18080}"

SCHEDULING_POLICY="${SCHEDULING_POLICY:-capacity-greedy}"
ACTIVATION_RESERVE_MB="${ACTIVATION_RESERVE_MB:-5600}"
SHORT_A_TOKENS="${SHORT_A_TOKENS:-256}"
SHORT_B_TOKENS="${SHORT_B_TOKENS:-64}"
OVERCAP_TOKENS="${OVERCAP_TOKENS:-200000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3}"

G1_COORD_PORT="${G1_COORD_PORT:-29520}"
G1_W0_PORT="${G1_W0_PORT:-29521}"
G1_W1_PORT="${G1_W1_PORT:-29522}"
G1_MAX_TOKENS="${G1_MAX_TOKENS:-3}"

BINARY="${REPO_ROOT}/rust/target/release/hcp-ringattn-rust"
GEN_PROMPT="${REPO_ROOT}/rust/target/release/gen_prompt"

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
    kill_remote_worker
}
trap cleanup EXIT INT TERM

export DYLD_LIBRARY_PATH="/Users/stark_sim/libtorch/lib:${DYLD_LIBRARY_PATH:-}"
export HCP_TCH_DEVICE=mps

make_request() {
    local prompt_file="$1" out_file="$2" max_tokens="$3"
    python3 - "${prompt_file}" "${out_file}" "${max_tokens}" <<'PY'
import json, sys
prompt = open(sys.argv[1]).read()
payload = {"prompt": prompt, "max_tokens": int(sys.argv[3]), "temperature": 0.0}
json.dump(payload, open(sys.argv[2], "w"))
PY
}

launch_remote_worker() {
    local coord_port="$1" w1_port="$2" log_file="$3"
    local remote_cmd="cd $(shell_quote "${GPU_REPO_DIR}") && export HCP_TCH_DEVICE=cuda:0 && export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-} && \
  ./rust/target/release/hcp-ringattn-rust \
    --distributed-role worker \
    --domain-id 1 \
    --model-dir ~/models/Qwen2-0.5B \
    --listen-addr 0.0.0.0:${w1_port} \
    --next-peer-addr ${MAC_ADDR}:${W0_PORT} \
    --coordinator-addr ${MAC_ADDR}:${coord_port} \
    --num-domains 2"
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

run_http_phase() {
    echo "=== HTTP mixed-request smoke (policy=${SCHEDULING_POLICY}, reserve=${ACTIVATION_RESERVE_MB} MiB) ==="
    "${GEN_PROMPT}" "${MODEL_DIR}/tokenizer.json" "${SHORT_A_TOKENS}" "${RAW_DIR}/prompt_short_a.txt" 2> "${RAW_DIR}/gen_prompt_a.log"
    "${GEN_PROMPT}" "${MODEL_DIR}/tokenizer.json" "${SHORT_B_TOKENS}" "${RAW_DIR}/prompt_short_b.txt" 2> "${RAW_DIR}/gen_prompt_b.log"
    "${GEN_PROMPT}" "${MODEL_DIR}/tokenizer.json" "${OVERCAP_TOKENS}" "${RAW_DIR}/prompt_overcap.txt" 2> "${RAW_DIR}/gen_prompt_c.log"
    make_request "${RAW_DIR}/prompt_short_a.txt" "${RAW_DIR}/req_short_a.json" "${MAX_NEW_TOKENS}"
    make_request "${RAW_DIR}/prompt_short_b.txt" "${RAW_DIR}/req_short_b.json" "${MAX_NEW_TOKENS}"
    make_request "${RAW_DIR}/prompt_overcap.txt" "${RAW_DIR}/req_overcap.json" 1
    echo "request body bytes: short_a=$(wc -c < "${RAW_DIR}/req_short_a.json" | tr -d ' ') short_b=$(wc -c < "${RAW_DIR}/req_short_b.json" | tr -d ' ') overcap=$(wc -c < "${RAW_DIR}/req_overcap.json" | tr -d ' ')"

    echo "=== Launching Coordinator (HTTP mode) ==="
    "${BINARY}" --distributed-role coordinator \
        --model-dir "${MODEL_DIR}" \
        --num-domains 2 \
        --listen-addr "0.0.0.0:${COORD_PORT}" \
        --http-addr "0.0.0.0:${HTTP_PORT}" \
        --scheduling-policy "${SCHEDULING_POLICY}" \
        --activation-reserve-mb "${ACTIVATION_RESERVE_MB}" \
        --trace-jsonl "${RAW_DIR}/trace.jsonl" \
        >"${RAW_DIR}/coordinator.log" 2>&1 &
    COORD_PID=$!
    sleep 2

    echo "=== Launching Worker 1 (laptop RTX 4060, domain 1) ==="
    launch_remote_worker "${COORD_PORT}" "${W1_PORT}" "${RAW_DIR}/worker1.log"
    sleep 5

    echo "=== Launching Worker 0 (Mac MPS, domain 0) ==="
    launch_local_worker0 "${COORD_PORT}" "${W0_PORT}" "${W1_PORT}" "${RAW_DIR}/worker0.log"

    echo "=== Waiting for HTTP API (both worker handshakes complete) ==="
    local ready=0
    for _ in $(seq 1 150); do
        if curl -s --max-time 3 "http://localhost:${HTTP_PORT}/health" > "${RAW_DIR}/health_before.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if [ "${ready}" != 1 ]; then
        echo "ERROR: HTTP API not ready"
        tail -30 "${RAW_DIR}/coordinator.log" || true
        exit 1
    fi
    echo "health: $(cat "${RAW_DIR}/health_before.json")"
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/workers" > "${RAW_DIR}/workers_before.json" || true

    echo "=== Firing 3 concurrent /v1/completions requests ==="
    curl -sS --max-time 1500 -o "${RAW_DIR}/resp_short_a.json" -w '%{http_code}' \
        -H 'Content-Type: application/json' --data-binary @"${RAW_DIR}/req_short_a.json" \
        "http://localhost:${HTTP_PORT}/v1/completions" > "${RAW_DIR}/resp_short_a.status" 2> "${RAW_DIR}/curl_short_a.err" &
    local c1=$!
    curl -sS --max-time 1500 -o "${RAW_DIR}/resp_short_b.json" -w '%{http_code}' \
        -H 'Content-Type: application/json' --data-binary @"${RAW_DIR}/req_short_b.json" \
        "http://localhost:${HTTP_PORT}/v1/completions" > "${RAW_DIR}/resp_short_b.status" 2> "${RAW_DIR}/curl_short_b.err" &
    local c2=$!
    curl -sS --max-time 1500 -o "${RAW_DIR}/resp_overcap.json" -w '%{http_code}' \
        -H 'Content-Type: application/json' --data-binary @"${RAW_DIR}/req_overcap.json" \
        "http://localhost:${HTTP_PORT}/v1/completions" > "${RAW_DIR}/resp_overcap.status" 2> "${RAW_DIR}/curl_overcap.err" &
    local c3=$!
    wait "${c1}" || true
    wait "${c2}" || true
    wait "${c3}" || true

    echo "=== Capturing /metrics and /workers ==="
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/metrics" > "${RAW_DIR}/metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${HTTP_PORT}/workers" > "${RAW_DIR}/workers_after.json" || true

    kill "${COORD_PID}" "${W0_PID}" 2>/dev/null || true
    kill_remote_worker
    wait "${COORD_PID}" 2>/dev/null || true
    wait "${W0_PID}" 2>/dev/null || true
    COORD_PID=""
    W0_PID=""
    sleep 2

    echo "=== HTTP smoke result summary ==="
    python3 - "${RAW_DIR}" <<'PY'
import json, os, sys
raw = sys.argv[1]

def load(name):
    path = os.path.join(raw, name)
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return {"_error": f"{e}"}

for name in ("short_a", "short_b", "overcap"):
    status = open(os.path.join(raw, f"resp_{name}.status")).read().strip()
    body = load(f"resp_{name}.json")
    choices = body.get("choices") or []
    text = choices[0].get("text", "") if choices else body.get("_error", body)
    finish = choices[0].get("finish_reason") if choices else None
    usage = body.get("usage", {})
    print(f"response[{name}]: http_status={status} finish_reason={finish} "
          f"text={text[:160]!r}{'...' if len(text) > 160 else ''} usage={json.dumps(usage)}")

print("metrics:", json.dumps(load("metrics_after.json"), sort_keys=True))
print("workers:", json.dumps(load("workers_before.json"), sort_keys=True))

trace_path = os.path.join(raw, "trace.jsonl")
if os.path.exists(trace_path):
    lines = [l for l in open(trace_path).read().splitlines() if l.strip()]
    print(f"trace lines: {len(lines)}")
    for line in lines:
        t = json.loads(line)
        print("trace:", json.dumps({k: t.get(k) for k in (
            "request_id", "prompt_tokens", "max_tokens", "finish_reason", "error",
            "cp_degree", "group_state", "group_formed_elapsed_ms",
            "group_released_elapsed_ms", "reject_reason")}, sort_keys=True))
else:
    print("trace: MISSING", trace_path)
PY
}

run_g1_phase() {
    echo "=== G1: 2-domain CLI logits export vs single-node golden ==="
    printf 'The quick brown fox jumps over the lazy dog.' > "${RAW_DIR}/g1_prompt.txt"
    rm -rf "${RAW_DIR}/g1_golden" "${RAW_DIR}/g1_two_domain"
    mkdir -p "${RAW_DIR}/g1_golden" "${RAW_DIR}/g1_two_domain"

    echo "=== G1 golden: single-node Mac MPS (1 domain) ==="
    "${BINARY}" \
        --infer-model-dir "${MODEL_DIR}" \
        --infer-prompt-file "${RAW_DIR}/g1_prompt.txt" \
        --infer-max-tokens "${G1_MAX_TOKENS}" \
        --infer-temperature 0.0 \
        --infer-top-p 1.0 \
        --infer-num-domains 1 \
        --export-logits "${RAW_DIR}/g1_golden" \
        >"${RAW_DIR}/g1_golden.log" 2>&1 || true
    if [ ! -f "${RAW_DIR}/g1_golden/logits.bin" ]; then
        echo "ERROR: single-node golden logits missing"
        tail -30 "${RAW_DIR}/g1_golden.log" || true
        return 1
    fi
    # compare_logits_dir.py pairs logits_*.bin; the single-node export is logits.bin.
    cp "${RAW_DIR}/g1_golden/logits.bin" "${RAW_DIR}/g1_golden/logits_1.bin"

    echo "=== G1 two-domain: coordinator + Mac MPS worker0 + laptop CUDA worker1 ==="
    "${BINARY}" --distributed-role coordinator \
        --model-dir "${MODEL_DIR}" \
        --prompt-file "${RAW_DIR}/g1_prompt.txt" \
        --max-tokens "${G1_MAX_TOKENS}" \
        --temperature 0.0 \
        --top-p 1.0 \
        --num-domains 2 \
        --listen-addr "0.0.0.0:${G1_COORD_PORT}" \
        --export-logits-dir "${RAW_DIR}/g1_two_domain" \
        >"${RAW_DIR}/g1_coordinator.log" 2>&1 &
    COORD_PID=$!
    sleep 2

    local remote_cmd="cd $(shell_quote "${GPU_REPO_DIR}") && export HCP_TCH_DEVICE=cuda:0 && export LD_LIBRARY_PATH=/home/stark/libtorch/lib:\${LD_LIBRARY_PATH:-} && \
  ./rust/target/release/hcp-ringattn-rust \
    --distributed-role worker \
    --domain-id 1 \
    --model-dir ~/models/Qwen2-0.5B \
    --listen-addr 0.0.0.0:${G1_W1_PORT} \
    --next-peer-addr ${MAC_ADDR}:${G1_W0_PORT} \
    --coordinator-addr ${MAC_ADDR}:${G1_COORD_PORT} \
    --num-domains 2"
    run_remote "${remote_cmd}" >"${RAW_DIR}/g1_worker1.log" 2>&1 &
    sleep 5

    "${BINARY}" --distributed-role worker \
        --domain-id 0 \
        --model-dir "${MODEL_DIR}" \
        --listen-addr "0.0.0.0:${G1_W0_PORT}" \
        --next-peer-addr "${GPU_ADDR}:${G1_W1_PORT}" \
        --coordinator-addr "127.0.0.1:${G1_COORD_PORT}" \
        --num-domains 2 \
        >"${RAW_DIR}/g1_worker0.log" 2>&1 &
    W0_PID=$!

    local status=0
    wait "${COORD_PID}" || status=$?
    echo "G1 coordinator exit status: ${status}"
    kill "${W0_PID}" 2>/dev/null || true
    kill_remote_worker
    wait "${W0_PID}" 2>/dev/null || true
    COORD_PID=""
    W0_PID=""

    echo "--- G1 coordinator tail ---"
    tail -15 "${RAW_DIR}/g1_coordinator.log" || true
    echo "--- G1 single-node golden tail ---"
    tail -6 "${RAW_DIR}/g1_golden.log" || true

    echo "=== G1 logits comparison (2-domain vs single-node golden) ==="
    python3 "${REPO_ROOT}/scripts/compare_logits_dir.py" \
        "${RAW_DIR}/g1_golden" "${RAW_DIR}/g1_two_domain" --json \
        > "${RAW_DIR}/g1_compare.json" || echo "compare_logits_dir.py failed"
    cat "${RAW_DIR}/g1_compare.json" || true
    sleep 2
}

if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "http" ]; then
    run_http_phase
fi
if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "g1" ]; then
    run_g1_phase
fi
echo "=== scheduler v1 smoke done (phase=${PHASE}, raw=${RAW_DIR}) ==="
