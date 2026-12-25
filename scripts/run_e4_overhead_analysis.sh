#!/bin/bash
# 006 FR-603 / S6-3: E4 overhead decomposition + GQA wire check + bandwidth
# sensitivity report.
#
# Inputs (reused from 005 S5-4 raw, git-ignored):
#   reports/005-e2-dispatch-comparison/raw/ring_trace.jsonl
#   reports/005-e2-dispatch-comparison/raw/ring_worker0.log
#   reports/005-e2-dispatch-comparison/raw/ring_worker1.log
#   reports/005-e2-dispatch-comparison/raw/cp1_trace.jsonl   (optional, crossover)
#
# Usage:
#   bash scripts/run_e4_overhead_analysis.sh                  # PHASE=all
#   PHASE=ring bash scripts/run_e4_overhead_analysis.sh       # delegate to 005 PHASE=ring
#   PHASE=analyze bash scripts/run_e4_overhead_analysis.sh    # analyze existing raw
#   SKIP_RING=1 PHASE=analyze bash scripts/run_e4_overhead_analysis.sh
#   SKIP_RING=1 PHASE=all bash scripts/run_e4_overhead_analysis.sh
#
# Outputs:
#   reports/006-e4-overhead-bandwidth/raw/e4_overhead_report.{json,md,log}  (git-ignored)
#   reports/006-e4-overhead-bandwidth/summary.md                            (generated)
#
# Honest scope (see docs/specs/006-e4-overhead-bandwidth/spec.md):
#   * No Rust changes, no physical rate-limit injection (dnctl/pfctl/tc need
#     root); bandwidth sweep is a calibrated linear model, not a new run.
#   * Single ring run (4 requests x 2 workers x 24 layers), Qwen2-0.5B geometry.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-006-e4-overhead-bandwidth}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
E2_RAW="${E2_RAW:-${REPO_ROOT}/reports/005-e2-dispatch-comparison/raw}"
E2_SCRIPT="${REPO_ROOT}/scripts/run_e2_dispatch_compare.sh"
PHASE="${PHASE:-all}"
SKIP_RING="${SKIP_RING:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${RAW_DIR}"

run_ring_phase() {
    if [ "${SKIP_RING}" = "1" ]; then
        echo "SKIP_RING=1: reusing existing 005 raw ring artifacts in ${E2_RAW}"
        return 0
    fi
    echo "=== Ring arm (delegating to 005 script PHASE=ring) ==="
    PHASE=ring bash "${E2_SCRIPT}"
}

run_analyze_phase() {
    local coord="${E2_RAW}/ring_trace.jsonl"
    local w0="${E2_RAW}/ring_worker0.log"
    local w1="${E2_RAW}/ring_worker1.log"
    local cp1="${E2_RAW}/cp1_trace.jsonl"
    local f
    for f in "${coord}" "${w0}" "${w1}"; do
        if [ ! -f "${f}" ]; then
            echo "ERROR: missing 005 ring raw file: ${f}" >&2
            echo "       run PHASE=ring (without SKIP_RING=1) first" >&2
            return 1
        fi
    done
    echo "=== E4 analyze (phase breakdown + wire check + bandwidth sweep) ==="
    set -- \
        overhead \
        --coord-trace "${coord}" \
        --worker-log "worker0=${w0}" \
        --worker-log "worker1=${w1}" \
        --out-json "${RAW_DIR}/e4_overhead_report.json" \
        --out-md "${RAW_DIR}/e4_overhead_report.md"
    if [ -f "${cp1}" ]; then
        set -- "$@" --cp1-trace "${cp1}"
    else
        echo "WARN: ${cp1} not found; crossover baselines will be n/a" >&2
    fi
    "${PYTHON_BIN}" -m experiments.bench.cli "$@" 2>&1 | tee "${RAW_DIR}/e4_overhead_cli.log"

    local summary="${REPORT_DIR}/summary.md"
    {
        cat <<EOF
# 006 e4-overhead-bandwidth — E4 开销分解、GQA wire 膨胀与带宽敏感

- 生成时间（UTC）：$(date -u +%Y-%m-%dT%H:%M:%SZ)
- 输入：${E2_RAW}/ring_trace.jsonl + ring_worker0.log + ring_worker1.log + cp1_trace.jsonl（005 S5-4 raw）
- 分析产物：raw/e4_overhead_report.json（完整 JSON，含逐层 layer_events）与 raw/e4_overhead_report.md（本文件主体）
- 复跑命令：见同目录 cmd.txt（SKIP_RING=1 PHASE=analyze 复用 005 raw）
EOF
        tail -n +2 "${RAW_DIR}/e4_overhead_report.md"
        "${PYTHON_BIN}" - "${RAW_DIR}/e4_overhead_report.json" <<'PY'
# -*- coding: utf-8 -*-
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    report = json.load(handle)
wc = report["wire_check"]
bw = report["bandwidth"]
cal = bw["calibration"] or {}
rows = bw["per_request"]
expanded = [
    r["crossover_kbytes_per_s_expanded"]
    for r in rows
    if r["crossover_kbytes_per_s_expanded"] is not None
]
compact = [
    r["crossover_kbytes_per_s_compact"]
    for r in rows
    if r["crossover_kbytes_per_s_compact"] is not None
]
print()
print("## 结论摘要（模型口径）")
print()
print(
    "- GQA wire 核对：展开模型逐 block 精确命中={match}，两 worker chunk 和与 "
    "prompt_tokens 一致={chunks}，膨胀因子={exp}（紧凑 512 B/token/层，展开 3584 B）。".format(
        match=wc["expanded_matches"],
        chunks=wc["two_worker_chunk_sum_matches"],
        exp=wc["gqa_expansion"],
    )
)
if cal:
    print(
        "- 有效带宽标定：kbytes_per_s={bw}（n={n}；aggregate={agg}，"
        "median_point={med} kB/s；剔除 0.00ms 舍入层 {excl} 条）。".format(
            bw=cal["kbytes_per_s"],
            n=cal["n"],
            agg=cal["aggregate_kbytes_per_s"],
            med=cal["median_point_kbytes_per_s"],
            excl=cal.get("excluded_non_positive_samples", 0),
        )
    )
if expanded and compact:
    print(
        "- crossover（ring 预测耗时 == CP=1 prefill baseline）：展开 {e0}–{e1} kB/s，"
        "紧凑 {c0}–{c1} kB/s；低于 crossover 时模型预测 ring 慢于 CP=1。".format(
            e0=min(expanded),
            e1=max(expanded),
            c0=min(compact),
            c1=max(compact),
        )
    )
PY
        cat <<'EOF'

## 诚实边界（spec S4）

- 带宽曲线是「实测 (bytes, recv_ms) 点标定 + 线性模型扫描」的解析预测，不是物理限速注入（dnctl/pfctl/tc 需 root，未实施）；模型曲线不写成实测结论。
- 零 Rust 改动：GQA 紧凑 wire（每 token 每层 512 B = 展开 3584 B 的 1/7）仅为影响评估，未在协议中实施；compact 列由 observed/7 推导。
- 样本仅 1 次 ring run（005 S5-4 的 4 请求 × 2 worker × 24 层，Qwen2-0.5B 几何）；无多 run 重复、无统计显著性检验。
- decode 字节为模型推导（每域 12 层 × 3584 B = 43008 B/step 展开，紧凑 6144 B/step）：worker 日志只有 StationaryDecode sends/recvs 计数，没有逐层 recv/bytes。
- 有效带宽为过原点最小二乘拟合的粗粒度值：逐层点散布大（环锁步等待；avg recv=0.00ms 的舍入层已从拟合剔除并单独计数）；crossover 随每请求 cp1 prefill baseline 与 bottleneck 字节数变化，无跨请求单一值。
- 阶段分解中后序请求的 admit_ms 含 ring 串行占满两域时的排队等待（enqueued→formed），不是传输开销；decode_ms 为 prefill_accepted→completed 的 decode 段（本 trace 每请求 1 step）。
EOF
    } > "${summary}"
    echo "=== wrote ${summary} ==="
}

case "${PHASE}" in
    all)
        run_ring_phase
        run_analyze_phase
        ;;
    ring)
        run_ring_phase
        ;;
    analyze)
        run_analyze_phase
        ;;
    *)
        echo "ERROR: unknown PHASE=${PHASE} (expected all|ring|analyze)" >&2
        exit 2
        ;;
esac

echo "=== e4 overhead analysis done (phase=${PHASE}, raw=${RAW_DIR}) ==="
