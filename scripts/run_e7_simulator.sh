#!/bin/bash
# 010 FR-1001..FR-1005: E7 discrete-event scheduler simulator (calibrate / validate / sweep / analyze)
#
# Phases:
#   PHASE=calibrate  derive sim params from local measured raw (005/006/008/009)
#                    -> raw/sim_calibration.json (schema e7-calibration-v0)
#                    (missing raw -> recorded under skipped, exit 0)
#   PHASE=validate   simulator vs measured 005 three arms + 009 single
#                    -> raw/sim_validation.json (schema e7-validation-v0)
#                    (missing raw / trace sha mismatch -> skipped, exit 0)
#   PHASE=sweep      5-axis policy-space grid x 3 dispatch + policy table
#                    -> raw/sim_sweep.json (schema e7-sweep-v0)
#                    (missing/invalid calibration -> skipped, exit 0)
#   PHASE=all        calibrate -> validate -> sweep -> analyze (SKIP_*=1 reuse raw)
#                    (SKIP_ANALYZE=1 skips the report step in phase all)
#
# Zero Rust changes; pure Python stdlib; reads only local git-ignored raw/
# (never touches the network).  Simulator outputs are model-level only and are
# always tagged data_source=simulator:e7-discrete-event -- never measurements.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-010-e7-simulator}"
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
        echo "command=PHASE=${PHASE} bash scripts/run_e7_simulator.sh"
    } > "${RAW_DIR}/e7_env_snapshot.txt"
}

run_calibrate() {
    echo "=== E7 calibrate: measured 005/006/008/009 raw -> raw/sim_calibration.json (FR-1001) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m sim.cli calibrate \
        --repo-root "${REPO_ROOT}" \
        --out "${RAW_DIR}/sim_calibration.json" )
}

run_validate() {
    echo "=== E7 validate: sim vs measured 005 three arms + 009 single -> raw/sim_validation.json (FR-1003) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m sim.cli validate \
        --repo-root "${REPO_ROOT}" \
        --out "${RAW_DIR}/sim_validation.json" )
}

run_sweep() {
    echo "=== E7 sweep: 5-axis grid x 3 dispatch + policy table -> raw/sim_sweep.json (FR-1004) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m sim.cli sweep \
        --repo-root "${REPO_ROOT}" \
        --out "${RAW_DIR}/sim_sweep.json" )
}

run_report() {
    echo "=== E7 report: raw calibration/validation/sweep -> summary.md + cmd.txt (FR-1005) ==="
    ( cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m sim.cli report \
        --repo-root "${REPO_ROOT}" \
        --out-dir "${REPORT_DIR}" )
}

snapshot_env

case "${PHASE}" in
    calibrate)
        run_calibrate
        ;;
    validate)
        run_validate
        ;;
    sweep)
        run_sweep
        ;;
    analyze)
        run_report
        ;;
    all)
        if [ "${SKIP_CALIBRATE:-0}" != 1 ]; then
            run_calibrate
        fi
        if [ "${SKIP_VALIDATE:-0}" != 1 ]; then
            run_validate
        fi
        if [ "${SKIP_SWEEP:-0}" != 1 ]; then
            run_sweep
        fi
        if [ "${SKIP_ANALYZE:-0}" != 1 ]; then
            run_report
        fi
        ;;
    *)
        echo "usage: PHASE=calibrate|validate|sweep|analyze|all bash scripts/run_e7_simulator.sh" >&2
        exit 2
        ;;
esac

echo "=== E7 phase ${PHASE} done (raw: ${RAW_DIR}) ==="
