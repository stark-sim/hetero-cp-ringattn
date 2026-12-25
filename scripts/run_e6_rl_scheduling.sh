#!/bin/bash
# 007 FR-701..FR-704: E6 RL scheduling prototype (decoupled rollout/learner + three-arm)
#
# Phases:
#   PHASE=audit    probe white/laptop/local-mlx/pearl deps + models + base-task
#                  learnability -> raw/rl_backend_audit.json (schema rl-audit-v0)
#   PHASE=e6       three-arm A/B/C run -> raw/rl_e6_{a,b,c}.json (rl-run-v0) +
#                  raw/rl_{a,b,c}_events.jsonl (rl-event-v0)   [added in S7-3]
#   PHASE=analyze  raw -> reports/007-rl-scheduling/{summary.md,cmd.txt} [S7-4]
#   PHASE=all      audit -> e6 -> analyze (SKIP_AUDIT=1 / SKIP_E6=1 / SKIP_ANALYZE=1 reuse raw)
#
# Zero Rust changes; the local orchestrator is pure Python stdlib (rl/ package);
# remote learner/rollout scripts run on GPU hosts over ssh (BatchMode,
# ConnectTimeout=6).  Unreachable hosts / missing deps are recorded as
# blocked:<reason> in the audit -- the script never crashes on them.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-007-rl-scheduling}"
REPORT_DIR="${REPORTS_ROOT:-${REPO_ROOT}/reports}/${RUN_ID}"
RAW_DIR="${REPORT_DIR}/raw"
mkdir -p "${RAW_DIR}"

PHASE="${PHASE:-all}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

snapshot_env() {
    {
        echo "captured_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "phase=${PHASE}"
        echo "repo_root=${REPO_ROOT}"
        echo "git_head=$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "python=$("${PYTHON_BIN}" --version 2>&1)"
        echo "uname=$(uname -srm)"
        echo "command=PHASE=${PHASE} bash scripts/run_e6_rl_scheduling.sh"
    } > "${RAW_DIR}/rl_env_snapshot.txt"
}

run_audit() {
    echo "=== E6 audit: hosts/deps/models + base-task learnability -> raw/rl_backend_audit.json (FR-701) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m rl.cli audit \
        --repo-root "${REPO_ROOT}" \
        --out "${RAW_DIR}/rl_backend_audit.json" )
}

run_e6() {
    echo "=== E6 three-arm run: raw/rl_e6_{a,b,c}.json + raw/rl_{a,b,c}_events.jsonl (FR-703) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m rl.cli e6 \
        --repo-root "${REPO_ROOT}" \
        --raw-dir "${RAW_DIR}" \
        --arms "${E6_ARMS:-a,b,c}" \
        $([ "${SKIP_E6:-0}" = 1 ] && echo --skip-existing || true) )
}

run_analyze() {
    echo "=== E6 report: raw -> reports/007-rl-scheduling/{summary.md,cmd.txt} (FR-704) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m rl.cli report \
        --repo-root "${REPO_ROOT}" \
        --out-dir "${REPORT_DIR}" )
}

snapshot_env

case "${PHASE}" in
    audit)
        run_audit
        ;;
    e6)
        run_e6
        ;;
    analyze)
        run_analyze
        ;;
    all)
        if [ "${SKIP_AUDIT:-0}" != 1 ]; then
            run_audit
        fi
        if [ "${SKIP_E6:-0}" != 1 ]; then
            run_e6
        fi
        if [ "${SKIP_ANALYZE:-0}" != 1 ]; then
            run_analyze
        fi
        ;;
    *)
        echo "usage: PHASE=audit|e6|analyze|all bash scripts/run_e6_rl_scheduling.sh" >&2
        exit 2
        ;;
esac

echo "=== E6 phase ${PHASE} done (raw: ${RAW_DIR}) ==="
