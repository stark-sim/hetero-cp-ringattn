#!/bin/bash
# 011 FR-1106 / 012 FR-1202: one-command thesis reproduction entry.
#
# MODE=verify (default) -- single-machine, offline, no SSH / GPU / network, never
#   modifies tracked files:
#     1) python3 -m thesis.cli manifest --check   (reports SHA-256 manifest)
#     2) python3 -m thesis.cli check              (claim / citation / figure consistency)
#     3) python3 -m thesis.cli figures --check    (figure JSON -> SVG verbatim + bytes)
#     4) python3 -m py_compile                    (thesis, experiments/bench, sim, rl)
#     5) python3 -m unittest discover             (thesis, bench, sim, rl suites)
#     6) bash -n                                  (key experiment scripts)
#   exits 0 when every step passes, 1 otherwise.
#
# MODE=experiments -- run the documented experiment entries:
#     * E7 runs offline (pure-Python simulator) with REPORTS_ROOT redirected to
#       tmp/repro/repro_reports when local raw reports/005-e2-dispatch-comparison/raw
#       exists; otherwise recorded as blocked:no_local_raw.
#     * E2-E6 need real hosts / SSH; they run only with RUN_REMOTE=1, otherwise
#       recorded as blocked:remote_disabled (blocked is never faked as passed).
#     * results -> tmp/repro_run.json (override: REPRO_OUT), schema repro-run-v0.
#     * exits 0 when every experiment is ran/blocked; 1 if any failed.
#
# Examples:
#   bash scripts/reproduce_thesis.sh
#   MODE=experiments bash scripts/reproduce_thesis.sh
#   MODE=experiments RUN_REMOTE=1 bash scripts/reproduce_thesis.sh
#   REPRO_OUT=/tmp/repro_run.json MODE=experiments bash scripts/reproduce_thesis.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE="${MODE:-verify}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_REMOTE="${RUN_REMOTE:-0}"
REPRO_OUT="${REPRO_OUT:-${REPO_ROOT}/tmp/repro_run.json}"
REPRO_TMP="${REPRO_TMP:-${REPO_ROOT}/tmp/repro}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${REPRO_TMP}/pycache}"

GIT_HEAD="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
PY_VERSION="$("${PYTHON_BIN}" --version 2>&1 || echo unavailable)"
UNAME_SRM="$(uname -srm)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
FINISHED_AT="${STARTED_AT}"

echo "=== reproduce_thesis.sh (MODE=${MODE}) ==="
echo "repo_root=${REPO_ROOT}"
echo "git_head=${GIT_HEAD}"
echo "python=${PY_VERSION}"
echo "uname=${UNAME_SRM}"
echo "started_at=${STARTED_AT}"

VERIFY_FAILURES=0
EXP_FAILURES=0

# ---------------------------------------------------------------------------
# MODE=verify steps
# ---------------------------------------------------------------------------

run_verify_step() {
    # $1 = step label; remaining args = command + arguments
    local label="$1"
    shift
    local rc=0
    echo "--- [step] ${label}"
    if "$@"; then
        rc=0
    else
        rc=$?
    fi
    if [ "${rc}" -eq 0 ]; then
        echo "--- [PASS] ${label}"
    else
        echo "--- [FAIL] ${label} (exit ${rc})"
        VERIFY_FAILURES=$((VERIFY_FAILURES + 1))
    fi
}

step_manifest_check() {
    "${PYTHON_BIN}" -m thesis.cli manifest --check
}

step_thesis_check() {
    "${PYTHON_BIN}" -m thesis.cli check
}

step_figures_check() {
    "${PYTHON_BIN}" -m thesis.cli figures --check
}

step_py_compile() {
    mkdir -p "${REPRO_TMP}"
    local list="${REPRO_TMP}/py_compile_files.txt"
    find thesis experiments/bench sim rl -type f -name '*.py' | sort > "${list}"
    local count
    count="$(wc -l < "${list}" | tr -d ' ')"
    if [ "${count}" -eq 0 ]; then
        echo "no python files found under thesis/ experiments/bench/ sim/ rl/" >&2
        return 1
    fi
    echo "py_compile ${count} files (thesis, experiments/bench, sim, rl)"
    xargs "${PYTHON_BIN}" -m py_compile < "${list}"
}

step_unittest() {
    local failed=0
    local suite
    for suite in thesis/tests experiments/bench/tests sim/tests rl/tests; do
        echo "--- unittest discover -s ${suite} -p 'test_*.py'"
        if "${PYTHON_BIN}" -m unittest discover -s "${suite}" -p 'test_*.py' 2>&1; then
            echo "--- [ok] unittest ${suite}"
        else
            echo "--- [FAIL] unittest ${suite}"
            failed=$((failed + 1))
        fi
    done
    if [ "${failed}" -ne 0 ]; then
        return 1
    fi
    return 0
}

step_bash_syntax() {
    local s
    local rc=0
    for s in \
        scripts/run_e2_dispatch_compare.sh \
        scripts/run_e3_capacity_scan.sh \
        scripts/run_e4_overhead_analysis.sh \
        scripts/run_e5_homogeneous_baseline.sh \
        scripts/run_e6_rl_scheduling.sh \
        scripts/run_e7_simulator.sh \
        scripts/run_cp1_smoke.sh \
        scripts/run_scheduler_v1_smoke.sh \
        scripts/reproduce_thesis.sh; do
        if bash -n "${s}"; then
            echo "bash -n OK: ${s}"
        else
            echo "bash -n FAILED: ${s}" >&2
            rc=1
        fi
    done
    return "${rc}"
}

run_verify() {
    run_verify_step "manifest --check" step_manifest_check
    run_verify_step "thesis.cli check" step_thesis_check
    run_verify_step "figures --check" step_figures_check
    run_verify_step "py_compile" step_py_compile
    run_verify_step "unittest (thesis, experiments/bench, sim, rl)" step_unittest
    run_verify_step "bash -n" step_bash_syntax
    echo "=== verify summary: $((6 - VERIFY_FAILURES))/6 steps passed ==="
    if [ "${VERIFY_FAILURES}" -ne 0 ]; then
        echo "RESULT: FAIL (${VERIFY_FAILURES} step(s) failed)"
        return 1
    fi
    echo "RESULT: PASS (6/6 steps)"
    return 0
}

# ---------------------------------------------------------------------------
# MODE=experiments helpers
# ---------------------------------------------------------------------------

now_ms() {
    "${PYTHON_BIN}" -c 'import time; print(int(time.time() * 1000))'
}

record_result() {
    # TSV columns: id, status, reason, command, exit_code, duration_ms, commit
    local results_file="$1"
    local id="$2"
    local status="$3"
    local reason="$4"
    local command="$5"
    local exit_code="$6"
    local duration_ms="$7"
    local commit="$8"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${id}" "${status}" "${reason}" "${command}" "${exit_code}" "${duration_ms}" "${commit}" >> "${results_file}"
}

run_and_record() {
    # $1 results_file  $2 id  $3 commit  $4 documented command  $5 reports_root
    # remaining args: command argv (executed with REPORTS_ROOT redirected)
    local results_file="$1"
    local id="$2"
    local commit="$3"
    local command="$4"
    local reports_root="$5"
    shift 5
    echo "--- [run] ${id}: ${command}"
    local start_ms
    start_ms="$(now_ms)"
    local rc=0
    if REPORTS_ROOT="${reports_root}" "$@"; then
        rc=0
    else
        rc=$?
    fi
    local duration_ms
    duration_ms=$(( $(now_ms) - start_ms ))
    if [ "${rc}" -eq 0 ]; then
        echo "--- [ran] ${id} (exit 0, ${duration_ms} ms)"
        record_result "${results_file}" "${id}" "ran" "" "${command}" "0" "${duration_ms}" "${commit}"
    else
        echo "--- [failed] ${id} (exit ${rc}, ${duration_ms} ms)"
        record_result "${results_file}" "${id}" "failed" "nonzero_exit" "${command}" "${rc}" "${duration_ms}" "${commit}"
        EXP_FAILURES=$((EXP_FAILURES + 1))
    fi
}

emit_repro_json() {
    # $1 results_file  $2 out_path  $3 git_head  $4 python  $5 uname  $6 started  $7 finished
    "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "$5" "$6" "$7" <<'PYEOF'
import json
import sys

results_file, out, git_head, pyver, uname_srm, started, finished = sys.argv[1:8]
results = []
with open(results_file, encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        rid, status, reason, command, exit_code, duration_ms, commit = line.split("\t")
        results.append({
            "id": rid,
            "commit": commit,
            "status": status,
            "reason": reason,
            "command": command,
            "exit_code": int(exit_code) if exit_code != "" else None,
            "duration_ms": int(duration_ms),
        })
payload = {
    "schema": "repro-run-v0",
    "git_head": git_head,
    "python": pyver,
    "uname": uname_srm,
    "started_at": started,
    "finished_at": finished,
    "results": results,
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
PYEOF
}

run_experiments() {
    mkdir -p "${REPRO_TMP}" "$(dirname "${REPRO_OUT}")"
    local results_file="${REPRO_TMP}/repro_results.tsv"
    local reports_root="${REPRO_TMP}/repro_reports"
    : > "${results_file}"
    mkdir -p "${reports_root}"

    # --- E7 first: offline pure-Python simulator; needs local gitignored raw ---
    local e7_cmd="REPORTS_ROOT=${reports_root} PHASE=all bash scripts/run_e7_simulator.sh"
    if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
        echo "--- [blocked:missing_python] E7"
        record_result "${results_file}" "E7" "blocked" "missing_python" "${e7_cmd}" "" "0" "966288e"
    elif [ ! -f "scripts/run_e7_simulator.sh" ]; then
        echo "--- [blocked:missing_script] E7"
        record_result "${results_file}" "E7" "blocked" "missing_script" "${e7_cmd}" "" "0" "966288e"
    elif [ ! -d "reports/005-e2-dispatch-comparison/raw" ]; then
        echo "--- [blocked:no_local_raw] E7 (reports/005-e2-dispatch-comparison/raw missing)"
        record_result "${results_file}" "E7" "blocked" "no_local_raw" "${e7_cmd}" "" "0" "966288e"
    else
        run_and_record "${results_file}" "E7" "966288e" "${e7_cmd}" "${reports_root}" \
            env PHASE=all bash scripts/run_e7_simulator.sh
    fi

    # --- E2-E6: real hosts / SSH required; only RUN_REMOTE=1 attempts them ---
    local spec
    for spec in \
        "E2|9e37128|scripts/run_e2_dispatch_compare.sh" \
        "E3|58896cc|scripts/run_e3_capacity_scan.sh" \
        "E4|7dd8ee0|scripts/run_e4_overhead_analysis.sh" \
        "E5|6ed481b|scripts/run_e5_homogeneous_baseline.sh" \
        "E6|04837ce|scripts/run_e6_rl_scheduling.sh"; do
        local eid="${spec%%|*}"
        local rest="${spec#*|}"
        local ecommit="${rest%%|*}"
        local escript="${rest#*|}"
        local ecmd="PHASE=all bash ${escript}"
        if [ "${RUN_REMOTE}" != "1" ]; then
            echo "--- [blocked:remote_disabled] ${eid} (set RUN_REMOTE=1 to attempt: ${ecmd})"
            record_result "${results_file}" "${eid}" "blocked" "remote_disabled" "${ecmd}" "" "0" "${ecommit}"
        elif [ ! -f "${escript}" ]; then
            echo "--- [blocked:missing_script] ${eid} (${escript})"
            record_result "${results_file}" "${eid}" "blocked" "missing_script" "${ecmd}" "" "0" "${ecommit}"
        elif ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
            echo "--- [blocked:missing_python] ${eid}"
            record_result "${results_file}" "${eid}" "blocked" "missing_python" "${ecmd}" "" "0" "${ecommit}"
        else
            run_and_record "${results_file}" "${eid}" "${ecommit}" "${ecmd}" "${reports_root}" \
                env PHASE=all bash "${escript}"
        fi
    done

    echo "--- results:"
    awk -F '\t' '{ printf "  %-3s %-8s %-18s %s\n", $1, $2, $3, $4 }' "${results_file}"
    FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    emit_repro_json "${results_file}" "${REPRO_OUT}" "${GIT_HEAD}" "${PY_VERSION}" "${UNAME_SRM}" "${STARTED_AT}" "${FINISHED_AT}"
    echo "--- wrote ${REPRO_OUT} (schema repro-run-v0)"
    if [ "${EXP_FAILURES}" -ne 0 ]; then
        echo "RESULT: FAIL (${EXP_FAILURES} experiment(s) failed)"
        return 1
    fi
    echo "RESULT: PASS (all experiments ran or recorded blocked)"
    return 0
}

case "${MODE}" in
    verify)
        run_verify
        ;;
    experiments)
        run_experiments
        ;;
    *)
        echo "usage: MODE=verify|experiments bash scripts/reproduce_thesis.sh" >&2
        exit 2
        ;;
esac
