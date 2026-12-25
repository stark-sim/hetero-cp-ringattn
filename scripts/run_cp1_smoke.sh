#!/bin/bash
# 004 FR-405 / S4-5: two-domain CP=1 smoke, adaptive/ring comparison, and G3 logits record.
#
# Topology: Mac MPS (coordinator + worker 0) + laptop RTX 4060 CUDA (worker 1)
# via the non-destructive /tmp/hcp-m0.3-src source snapshot on the laptop.
#
# Usage:
#   bash scripts/run_cp1_smoke.sh              # PHASE=all
#   PHASE=cp1 bash scripts/run_cp1_smoke.sh
#   PHASE=ring bash scripts/run_cp1_smoke.sh
#   PHASE=adaptive bash scripts/run_cp1_smoke.sh
#   PHASE=g3 bash scripts/run_cp1_smoke.sh
#
# Raw outputs go to reports/004-cp1-smoke/raw/ (git-ignored); the committed
# artifacts are cmd.txt + summary.md written from those logs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-004-cp1-smoke}"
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

# Phase-specific port blocks (disjoint from 003's 29510-29522 / 18080).
CP1_COORD_PORT="${CP1_COORD_PORT:-29610}"
CP1_W0_PORT="${CP1_W0_PORT:-29611}"
CP1_W1_PORT="${CP1_W1_PORT:-29612}"
CP1_HTTP_PORT="${CP1_HTTP_PORT:-18180}"
RING_COORD_PORT="${RING_COORD_PORT:-29620}"
RING_W0_PORT="${RING_W0_PORT:-29621}"
RING_W1_PORT="${RING_W1_PORT:-29622}"
RING_HTTP_PORT="${RING_HTTP_PORT:-18181}"
ADAPTIVE_COORD_PORT="${ADAPTIVE_COORD_PORT:-29630}"
ADAPTIVE_W0_PORT="${ADAPTIVE_W0_PORT:-29631}"
ADAPTIVE_W1_PORT="${ADAPTIVE_W1_PORT:-29632}"
ADAPTIVE_HTTP_PORT="${ADAPTIVE_HTTP_PORT:-18182}"
G3_COORD_PORT="${G3_COORD_PORT:-29640}"
G3_W0_PORT="${G3_W0_PORT:-29641}"
G3_W1_PORT="${G3_W1_PORT:-29642}"
G3_HTTP_PORT="${G3_HTTP_PORT:-18183}"

ACTIVATION_RESERVE_MB="${ACTIVATION_RESERVE_MB:-6000}"
SHORT_A_TOKENS="${SHORT_A_TOKENS:-64}"
SHORT_B_TOKENS="${SHORT_B_TOKENS:-128}"
OVERCAP_TOKENS="${OVERCAP_TOKENS:-200000}"
ADAPTIVE_OVERCAP_TOKENS="${ADAPTIVE_OVERCAP_TOKENS:-250000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3}"
G3_MAX_TOKENS="${G3_MAX_TOKENS:-1}"

BINARY="${REPO_ROOT}/rust/target/release/hcp-ringattn-rust"
GEN_PROMPT="${REPO_ROOT}/rust/target/release/gen_prompt"

COORD_PID=""
W0_PID=""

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

ensure_prompts() {
    local tokenizer="${MODEL_DIR}/tokenizer.json"
    if [ ! -f "${RAW_DIR}/prompt_short_a.txt" ]; then
        "${GEN_PROMPT}" "${tokenizer}" "${SHORT_A_TOKENS}" "${RAW_DIR}/prompt_short_a.txt" 2> "${RAW_DIR}/gen_prompt_short_a.log"
    fi
    if [ ! -f "${RAW_DIR}/prompt_short_b.txt" ]; then
        "${GEN_PROMPT}" "${tokenizer}" "${SHORT_B_TOKENS}" "${RAW_DIR}/prompt_short_b.txt" 2> "${RAW_DIR}/gen_prompt_short_b.log"
    fi
    if [ ! -f "${RAW_DIR}/prompt_overcap.txt" ]; then
        "${GEN_PROMPT}" "${tokenizer}" "${OVERCAP_TOKENS}" "${RAW_DIR}/prompt_overcap.txt" 2> "${RAW_DIR}/gen_prompt_overcap.log"
    fi
    if [ ! -f "${RAW_DIR}/prompt_adaptive_overcap.txt" ]; then
        "${GEN_PROMPT}" "${tokenizer}" "${ADAPTIVE_OVERCAP_TOKENS}" "${RAW_DIR}/prompt_adaptive_overcap.txt" 2> "${RAW_DIR}/gen_prompt_adaptive_overcap.log"
    fi
}

prepare_requests() {
    ensure_prompts
    make_request "${RAW_DIR}/prompt_short_a.txt" "${RAW_DIR}/req_short_a.json" "${MAX_NEW_TOKENS}"
    make_request "${RAW_DIR}/prompt_short_b.txt" "${RAW_DIR}/req_short_b.json" "${MAX_NEW_TOKENS}"
    make_request "${RAW_DIR}/prompt_overcap.txt" "${RAW_DIR}/req_overcap.json" 1
    make_request "${RAW_DIR}/prompt_adaptive_overcap.txt" "${RAW_DIR}/req_adaptive_overcap.json" 1
    echo "request body bytes: short_a=$(wc -c < "${RAW_DIR}/req_short_a.json" | tr -d ' ') short_b=$(wc -c < "${RAW_DIR}/req_short_b.json" | tr -d ' ') overcap=$(wc -c < "${RAW_DIR}/req_overcap.json" | tr -d ' ') adaptive_overcap=$(wc -c < "${RAW_DIR}/req_adaptive_overcap.json" | tr -d ' ')"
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

# Start coordinator + both workers for one HTTP phase and wait until both
# worker handshakes complete (/health reachable). Extra args are forwarded to
# the coordinator (e.g. --dispatch-mode cp1 --scheduling-policy fcfs).
start_two_domain_service() {
    local tag="$1" coord_port="$2" w0_port="$3" w1_port="$4" http_port="$5"
    shift 5
    echo "=== Launching Coordinator (${tag}, HTTP mode) ==="
    "${BINARY}" --distributed-role coordinator \
        --model-dir "${MODEL_DIR}" \
        --num-domains 2 \
        --listen-addr "0.0.0.0:${coord_port}" \
        --http-addr "0.0.0.0:${http_port}" \
        --activation-reserve-mb "${ACTIVATION_RESERVE_MB}" \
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
    kill_remote_worker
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

fire_concurrent_short() {
    local tag="$1" http_port="$2" max_time="$3"
    local t0 t1
    t0="$(python3 -c 'import time; print(time.time())')"
    curl -sS --max-time "${max_time}" -o "${RAW_DIR}/${tag}_resp_short_a.json" -w '%{http_code} %{time_total}' \
        -H 'Content-Type: application/json' --data-binary @"${RAW_DIR}/req_short_a.json" \
        "http://localhost:${http_port}/v1/completions" > "${RAW_DIR}/${tag}_resp_short_a.meta" 2> "${RAW_DIR}/${tag}_curl_short_a.err" &
    local c1=$!
    curl -sS --max-time "${max_time}" -o "${RAW_DIR}/${tag}_resp_short_b.json" -w '%{http_code} %{time_total}' \
        -H 'Content-Type: application/json' --data-binary @"${RAW_DIR}/req_short_b.json" \
        "http://localhost:${http_port}/v1/completions" > "${RAW_DIR}/${tag}_resp_short_b.meta" 2> "${RAW_DIR}/${tag}_curl_short_b.err" &
    local c2=$!
    wait "${c1}" || true
    wait "${c2}" || true
    t1="$(python3 -c 'import time; print(time.time())')"
    printf '%s %s\n' "${t0}" "${t1}" > "${RAW_DIR}/${tag}_wall.txt"
}

fire_single_request() {
    local tag="$1" http_port="$2" name="$3" req_file="$4" max_time="$5"
    curl -sS --max-time "${max_time}" -o "${RAW_DIR}/${tag}_resp_${name}.json" -w '%{http_code} %{time_total}' \
        -H 'Content-Type: application/json' --data-binary @"${req_file}" \
        "http://localhost:${http_port}/v1/completions" > "${RAW_DIR}/${tag}_resp_${name}.meta" 2> "${RAW_DIR}/${tag}_curl_${name}.err" || true
}

write_concurrency_json() {
    local tag="$1"
    python3 - "${RAW_DIR}" "${tag}" <<'PY'
import json, os, sys
raw, tag = sys.argv[1], sys.argv[2]
t0, t1 = open(os.path.join(raw, f"{tag}_wall.txt")).read().split()
out = {"tag": tag, "wall_ms": round((float(t1) - float(t0)) * 1000.0, 1)}
for name in ("short_a", "short_b"):
    meta = os.path.join(raw, f"{tag}_resp_{name}.meta")
    if os.path.exists(meta):
        parts = open(meta).read().split()
        if len(parts) >= 2:
            out[f"{name}_http_code"] = parts[0]
            out[f"{name}_time_total_s"] = float(parts[1])
times = [out.get("short_a_time_total_s"), out.get("short_b_time_total_s")]
if all(v is not None for v in times):
    out["sum_time_total_s"] = round(sum(times), 3)
    out["max_time_total_s"] = round(max(times), 3)
json.dump(out, open(os.path.join(raw, f"{tag}_concurrency.json"), "w"), indent=2)
print("concurrency:", json.dumps(out, sort_keys=True))
PY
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

# summarize_phase <tag> <request-name>...
summarize_phase() {
    local tag="$1"
    shift
    python3 - "${RAW_DIR}" "${tag}" "$@" <<'PY'
import json, os, sys
raw, tag = sys.argv[1], sys.argv[2]
names = sys.argv[3:]

def load(name):
    path = os.path.join(raw, name)
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return {"_error": f"{e}"}

for name in names:
    meta_path = os.path.join(raw, f"{tag}_resp_{name}.meta")
    if os.path.exists(meta_path):
        meta = open(meta_path).read().split()
        status = meta[0] if meta else "MISSING"
        time_total = meta[1] if len(meta) > 1 else "n/a"
    else:
        status, time_total = "MISSING", "n/a"
    body = load(f"{tag}_resp_{name}.json")
    choices = body.get("choices") or []
    text = choices[0].get("text", "") if choices else body.get("_error", body)
    finish = choices[0].get("finish_reason") if choices else None
    usage = body.get("usage", {})
    shown = repr(text[:160]) + ("..." if isinstance(text, str) and len(text) > 160 else "")
    print(f"response[{name}]: http_status={status} time_total_s={time_total} "
          f"finish_reason={finish} text={shown} usage={json.dumps(usage)}")

print("metrics:", json.dumps(load(f"{tag}_metrics_after.json"), sort_keys=True))
print("workers:", json.dumps(load(f"{tag}_workers_before.json"), sort_keys=True))

conc_path = os.path.join(raw, f"{tag}_concurrency.json")
if os.path.exists(conc_path):
    print("concurrency:", open(conc_path).read().strip())

coord_path = os.path.join(raw, f"{tag}_coordinator.log")
if os.path.exists(coord_path):
    for line in open(coord_path):
        if ("standalone request" in line or "rejected" in line or "dispatch mode" in line
                or "scheduling policy" in line or "service request" in line):
            print("coord:", line.rstrip()[:260])

trace_path = os.path.join(raw, f"{tag}_trace.jsonl")
if os.path.exists(trace_path):
    lines = [l for l in open(trace_path).read().splitlines() if l.strip()]
    print(f"trace lines: {len(lines)}")
    keys = ("request_id", "prompt_tokens", "max_tokens", "finish_reason", "error",
            "cp_degree", "group_state", "reject_reason",
            "enqueued_elapsed_ms", "group_formed_elapsed_ms", "prefill_accepted_elapsed_ms",
            "first_token_elapsed_ms", "completed_elapsed_ms", "decode_steps",
            "prefill_hops", "decode_hops", "reserved_bytes", "released_bytes")
    for line in lines:
        t = json.loads(line)
        print("trace:", json.dumps({k: t.get(k) for k in keys}, sort_keys=True))
else:
    print("trace: MISSING", trace_path)
PY
}

run_cp1_phase() {
    local tag="cp1"
    echo "=== CP=1 phase: two concurrent short requests + 200k oversize reject (dispatch-mode=cp1, reserve=${ACTIVATION_RESERVE_MB} MiB) ==="
    prepare_requests
    start_two_domain_service "${tag}" "${CP1_COORD_PORT}" "${CP1_W0_PORT}" "${CP1_W1_PORT}" "${CP1_HTTP_PORT}" \
        --dispatch-mode cp1 --scheduling-policy fcfs
    fire_concurrent_short "${tag}" "${CP1_HTTP_PORT}" 600
    fire_single_request "${tag}" "${CP1_HTTP_PORT}" overcap "${RAW_DIR}/req_overcap.json" 120
    write_concurrency_json "${tag}"
    curl -s --max-time 10 "http://localhost:${CP1_HTTP_PORT}/metrics" > "${RAW_DIR}/${tag}_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${CP1_HTTP_PORT}/workers" > "${RAW_DIR}/${tag}_workers_after.json" || true
    stop_two_domain_service
    count_log_evidence "${tag}"
    summarize_phase "${tag}" short_a short_b overcap
}

run_ring_phase() {
    local tag="ring"
    echo "=== Ring control phase: same short load on the ring (dispatch-mode=ring, reserve=${ACTIVATION_RESERVE_MB} MiB) ==="
    prepare_requests
    start_two_domain_service "${tag}" "${RING_COORD_PORT}" "${RING_W0_PORT}" "${RING_W1_PORT}" "${RING_HTTP_PORT}" \
        --dispatch-mode ring --scheduling-policy fcfs
    fire_concurrent_short "${tag}" "${RING_HTTP_PORT}" 1500
    fire_single_request "${tag}" "${RING_HTTP_PORT}" overcap "${RAW_DIR}/req_overcap.json" 120
    write_concurrency_json "${tag}"
    curl -s --max-time 10 "http://localhost:${RING_HTTP_PORT}/metrics" > "${RAW_DIR}/${tag}_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${RING_HTTP_PORT}/workers" > "${RAW_DIR}/${tag}_workers_after.json" || true
    stop_two_domain_service
    count_log_evidence "${tag}"
    summarize_phase "${tag}" short_a short_b overcap
}

run_adaptive_phase() {
    local tag="adaptive"
    echo "=== Adaptive phase: short requests take CP=1, 250k exceeds both paths (dispatch-mode=adaptive --capacity-aware) ==="
    prepare_requests
    start_two_domain_service "${tag}" "${ADAPTIVE_COORD_PORT}" "${ADAPTIVE_W0_PORT}" "${ADAPTIVE_W1_PORT}" "${ADAPTIVE_HTTP_PORT}" \
        --dispatch-mode adaptive --scheduling-policy fcfs --capacity-aware
    fire_concurrent_short "${tag}" "${ADAPTIVE_HTTP_PORT}" 600
    fire_single_request "${tag}" "${ADAPTIVE_HTTP_PORT}" overcap "${RAW_DIR}/req_adaptive_overcap.json" 120
    write_concurrency_json "${tag}"
    curl -s --max-time 10 "http://localhost:${ADAPTIVE_HTTP_PORT}/metrics" > "${RAW_DIR}/${tag}_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${ADAPTIVE_HTTP_PORT}/workers" > "${RAW_DIR}/${tag}_workers_after.json" || true
    stop_two_domain_service
    count_log_evidence "${tag}"
    summarize_phase "${tag}" short_a short_b overcap
    echo "note: the 200k ring-band prompt is model-level evidence only (cargo test --lib model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject); see summary.md"
}

run_g3_phase() {
    local tag="g3"
    echo "=== G3: CP=1 prefill logits vs single-node Mac MPS golden ==="
    printf 'The quick brown fox jumps over the lazy dog.' > "${RAW_DIR}/g3_prompt.txt"
    rm -rf "${RAW_DIR}/g3_golden" "${RAW_DIR}/g3_export" "${RAW_DIR}/g3_golden_cmp" "${RAW_DIR}/g3_cp1_cmp"
    mkdir -p "${RAW_DIR}/g3_golden" "${RAW_DIR}/g3_export" "${RAW_DIR}/g3_golden_cmp" "${RAW_DIR}/g3_cp1_cmp"

    echo "=== G3 golden: single-node Mac MPS (1 domain), max_tokens=1 (prefill logits only) ==="
    "${BINARY}" \
        --infer-model-dir "${MODEL_DIR}" \
        --infer-prompt-file "${RAW_DIR}/g3_prompt.txt" \
        --infer-max-tokens "${G3_MAX_TOKENS}" \
        --infer-temperature 0.0 \
        --infer-top-p 1.0 \
        --infer-num-domains 1 \
        --export-logits "${RAW_DIR}/g3_golden" \
        >"${RAW_DIR}/g3_golden.log" 2>&1 || true
    if [ ! -f "${RAW_DIR}/g3_golden/logits.bin" ]; then
        echo "ERROR: single-node golden logits missing"
        tail -30 "${RAW_DIR}/g3_golden.log" || true
        return 1
    fi

    echo "=== G3 CP=1 two-domain service: coordinator + Mac MPS worker0 + laptop CUDA worker1 ==="
    start_two_domain_service "${tag}" "${G3_COORD_PORT}" "${G3_W0_PORT}" "${G3_W1_PORT}" "${G3_HTTP_PORT}" \
        --dispatch-mode cp1 --scheduling-policy fcfs --export-logits-dir "${RAW_DIR}/g3_export"
    make_request "${RAW_DIR}/g3_prompt.txt" "${RAW_DIR}/req_g3.json" "${G3_MAX_TOKENS}"
    fire_single_request "${tag}" "${G3_HTTP_PORT}" cp1_short "${RAW_DIR}/req_g3.json" 300
    curl -s --max-time 10 "http://localhost:${G3_HTTP_PORT}/metrics" > "${RAW_DIR}/${tag}_metrics_after.json" || true
    curl -s --max-time 10 "http://localhost:${G3_HTTP_PORT}/workers" > "${RAW_DIR}/${tag}_workers_after.json" || true
    stop_two_domain_service
    count_log_evidence "${tag}"
    summarize_phase "${tag}" cp1_short

    echo "=== G3 packaging logits for compare_logits_dir.py ==="
    python3 - "${RAW_DIR}" <<'PY'
import json, os, struct, sys
raw = sys.argv[1]

golden_path = os.path.join(raw, "g3_golden", "logits.bin")
data = open(golden_path, "rb").read()
vocab, chunks = struct.unpack("<QQ", data[:16])
assert chunks >= 1, chunks
assert len(data) == 16 + vocab * 4 * chunks, (len(data), vocab, chunks)
golden_body = data[16:16 + vocab * 4]

export_root = os.path.join(raw, "g3_export")
req_dirs = sorted(d for d in os.listdir(export_root) if d.startswith("request_"))
assert len(req_dirs) == 1, req_dirs
req_dir = os.path.join(export_root, req_dirs[0])
cp1_bytes = open(os.path.join(req_dir, "prefill_last_logits.f32le"), "rb").read()
assert len(cp1_bytes) == vocab * 4, (len(cp1_bytes), vocab)
meta = json.load(open(os.path.join(req_dir, "meta.json")))

with open(os.path.join(raw, "g3_golden_cmp", "logits_1.bin"), "wb") as f:
    f.write(struct.pack("<QQ", vocab, 1))
    f.write(golden_body)
with open(os.path.join(raw, "g3_cp1_cmp", "logits_1.bin"), "wb") as f:
    f.write(struct.pack("<QQ", vocab, 1))
    f.write(cp1_bytes)
print(f"packaged golden(logits.bin chunks={chunks}) and cp1({req_dirs[0]}, meta={json.dumps(meta, sort_keys=True)})")
PY

    python3 "${REPO_ROOT}/scripts/compare_logits_dir.py" \
        "${RAW_DIR}/g3_golden_cmp" "${RAW_DIR}/g3_cp1_cmp" --json \
        > "${RAW_DIR}/g3_compare.json" || echo "compare_logits_dir.py failed"
    python3 "${REPO_ROOT}/scripts/compare_logits_dir.py" \
        "${RAW_DIR}/g3_golden_cmp" "${RAW_DIR}/g3_cp1_cmp" \
        > "${RAW_DIR}/g3_compare.txt" 2>&1 || true
    cat "${RAW_DIR}/g3_compare.json" || true
    cat "${RAW_DIR}/g3_compare.txt" || true
}

if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "cp1" ]; then
    run_cp1_phase
fi
if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "ring" ]; then
    run_ring_phase
fi
if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "adaptive" ]; then
    run_adaptive_phase
fi
if [ "${PHASE}" = "all" ] || [ "${PHASE}" = "g3" ]; then
    run_g3_phase
fi
echo "=== cp1 smoke done (phase=${PHASE}, raw=${RAW_DIR}) ==="
