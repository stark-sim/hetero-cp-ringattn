"""Repro manifest for 011-thesis-repro (FR-1105).

Registers the 10 canonical reports (E0, E1 x2, E2-E7, 015) with report commit,
``summary.md`` / ``cmd.txt`` SHA-256, data_source, raw path note and rerun
entry.  Pure Python 3.9 stdlib; zero Rust changes.

Usage::

    python3 -m thesis.cli manifest --write   # regenerate JSON + Markdown
    python3 -m thesis.cli manifest --check   # recompute SHA-256, fail on drift

The manifest only covers git-tracked files.  ``raw/`` is git-ignored and never
listed or hashed here -- only its local path is recorded (or ``no_raw`` for
m0.3, which produced no raw directory).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from thesis import REPRO_MANIFEST_SCHEMA_VERSION

MANIFEST_JSON_REL = "reports/repro_manifest.json"
MANIFEST_MD_REL = "reports/REPRO_MANIFEST.md"
GENERATED_BY = "python3 -m thesis.cli manifest --write"


class ManifestError(Exception):
    """Raised when a registered report file is missing (fail-closed)."""


def _entry(
    rid: str,
    experiment: str,
    commit: str,
    data_source: str,
    raw_note: str,
    script: str,
    command: str,
) -> Dict[str, str]:
    return {
        "id": rid,
        "experiment": experiment,
        "summary": "reports/{0}/summary.md".format(rid),
        "cmd": "reports/{0}/cmd.txt".format(rid),
        "commit": commit,
        "data_source": data_source,
        "raw_note": raw_note,
        "script": script,
        "command": command,
    }


def _raw_gitignored(rid: str) -> str:
    return "reports/{0}/raw/ (gitignored; not in repo)".format(rid)


# Canonical registry of the 10 reports backing docs/thesis/claims.md (C-01..C-20).
# Order follows docs/thesis/chapters/appendix-a-repro.md A.3 (report directory
# order).  ``commit`` is the commit that brought the report into the repo.
# ``data_source`` uses the four-level taxonomy; "+" marks a report that mixes
# measured and model-level (per-claim provenance stays in claims.md).
REPORTS: Tuple[Dict[str, str], ...] = (
    _entry(
        "m0.3-two-domain-smoke",
        "E0",
        "9721aa9",
        "measured",
        "no_raw",
        "scripts/run_cross_node_2domain_smoke.sh",
        "bash scripts/run_cross_node_2domain_smoke.sh",
    ),
    _entry(
        "003-scheduler-v1-smoke",
        "E1",
        "85873f2",
        "measured+model-level",
        _raw_gitignored("003-scheduler-v1-smoke"),
        "scripts/run_scheduler_v1_smoke.sh",
        "PHASE=all bash scripts/run_scheduler_v1_smoke.sh",
    ),
    _entry(
        "004-cp1-smoke",
        "E1",
        "3f2b5cd",
        "measured+model-level",
        _raw_gitignored("004-cp1-smoke"),
        "scripts/run_cp1_smoke.sh",
        "PHASE=all bash scripts/run_cp1_smoke.sh",
    ),
    _entry(
        "005-e2-dispatch-comparison",
        "E2",
        "9e37128",
        "measured",
        _raw_gitignored("005-e2-dispatch-comparison"),
        "scripts/run_e2_dispatch_compare.sh",
        "PHASE=all bash scripts/run_e2_dispatch_compare.sh",
    ),
    _entry(
        "006-e4-overhead-bandwidth",
        "E4",
        "7dd8ee0",
        "measured+model-level",
        _raw_gitignored("006-e4-overhead-bandwidth"),
        "scripts/run_e4_overhead_analysis.sh",
        "PHASE=all bash scripts/run_e4_overhead_analysis.sh",
    ),
    _entry(
        "007-rl-scheduling",
        "E6",
        "04837ce",
        "measured",
        _raw_gitignored("007-rl-scheduling"),
        "scripts/run_e6_rl_scheduling.sh",
        "PHASE=all bash scripts/run_e6_rl_scheduling.sh",
    ),
    _entry(
        "008-e3-capacity-scan",
        "E3",
        "58896cc",
        "model-level+measured",
        _raw_gitignored("008-e3-capacity-scan"),
        "scripts/run_e3_capacity_scan.sh",
        "PHASE=all bash scripts/run_e3_capacity_scan.sh",
    ),
    _entry(
        "009-e5-homogeneous-baseline",
        "E5",
        "6ed481b",
        "measured",
        _raw_gitignored("009-e5-homogeneous-baseline"),
        "scripts/run_e5_homogeneous_baseline.sh",
        "PHASE=all bash scripts/run_e5_homogeneous_baseline.sh",
    ),
    _entry(
        "010-e7-simulator",
        "E7",
        "966288e",
        "simulator",
        _raw_gitignored("010-e7-simulator"),
        "scripts/run_e7_simulator.sh",
        "PHASE=all bash scripts/run_e7_simulator.sh",
    ),
    _entry(
        "015-scheduling-core",
        "015",
        "cc9ec4a",
        "simulator+measured",
        _raw_gitignored("015-scheduling-core"),
        "sim/cli.py",
        "python3 -m sim.cli joint-sweep && python3 -m sim.cli joint-replay "
        "--policy l1-joint && python3 -m sim.cli joint-replay-e2 && "
        "python3 -m sim.cli joint-report",
    ),
)

# Manifest entry key -> registry key (for metadata drift checks).
_META_FIELDS = (
    ("experiment", "experiment"),
    ("summary", "summary"),
    ("cmd", "cmd"),
    ("commit", "commit"),
    ("data_source", "data_source"),
    ("raw_note", "raw_note"),
    ("rerun_script", "script"),
    ("rerun_command", "command"),
)


def sha256_file(path: Any) -> str:
    """Return the hex SHA-256 of a file (read in binary chunks)."""
    digest = hashlib.sha256()
    with open(str(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, args: List[str]) -> Tuple[Optional[int], str]:
    """Run ``git -C root ...``; return (returncode or None if git unavailable)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root)] + args, capture_output=True, text=True
        )
        return proc.returncode, proc.stderr.strip()
    except OSError as exc:  # git missing -> fail closed in callers
        return None, str(exc)


def build_manifest(
    repo_root: Any, reports: Optional[Sequence[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Build the manifest dict with freshly computed SHA-256 values.

    Raises ManifestError if a registered summary.md / cmd.txt is missing.
    """
    root = Path(repo_root)
    registry = list(REPORTS if reports is None else reports)
    entries: List[Dict[str, Any]] = []
    for spec in registry:
        summary_path = root / spec["summary"]
        cmd_path = root / spec["cmd"]
        if not summary_path.is_file():
            raise ManifestError("missing report summary: {0}".format(spec["summary"]))
        if not cmd_path.is_file():
            raise ManifestError("missing report cmd: {0}".format(spec["cmd"]))
        entries.append(
            {
                "id": spec["id"],
                "experiment": spec["experiment"],
                "summary": spec["summary"],
                "summary_sha256": sha256_file(summary_path),
                "cmd": spec["cmd"],
                "cmd_sha256": sha256_file(cmd_path),
                "commit": spec["commit"],
                "data_source": spec["data_source"],
                "raw_note": spec["raw_note"],
                "rerun_script": spec["script"],
                "rerun_command": spec["command"],
            }
        )
    return {
        "schema": REPRO_MANIFEST_SCHEMA_VERSION,
        "generated_by": GENERATED_BY,
        "reports": entries,
    }


def render_json(manifest: Dict[str, Any]) -> str:
    """Deterministic machine-readable JSON text (no timestamps)."""
    return json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"


def render_markdown(manifest: Dict[str, Any]) -> str:
    """Deterministic human-readable Markdown table derived from the manifest."""
    lines: List[str] = [
        "# 复现清单（011-thesis-repro / FR-1105）",
        "",
        "Schema：`{0}`。本文件与 `{1}` 由同一注册表生成，不要手改；"
        "重新生成用 `python3 -m thesis.cli manifest --write`，"
        "校验用 `python3 -m thesis.cli manifest --check`（重算 SHA-256，漂移 / 缺文件即非 0）。".format(
            manifest["schema"], MANIFEST_JSON_REL
        ),
        "",
        "覆盖范围：9 个规范报告（E0、E1–E7）；只列 git tracked 文件（`summary.md` + `cmd.txt`）；"
        "`raw/` 被 `.gitignore` 的 `reports/**/raw/` 忽略，不入库、不列内容，只记本地路径；"
        "m0.3 无 raw 如实记 `no_raw`。",
        "",
        "data_source 口径：四分级 measured / simulator / model-level / archive；"
        "复合标签（如 `measured+model-level`）表示该报告同时含实测与模型级结果，逐条口径以 `docs/thesis/claims.md` 为准。",
        "",
        "| 实验 | 报告目录 | 入库 commit | data_source | summary.md SHA-256 | cmd.txt SHA-256 | raw | 重跑入口 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in manifest["reports"]:
        report_dir = entry["summary"].rsplit("/summary.md", 1)[0]
        raw_note = entry["raw_note"]
        raw_cell = "`no_raw`" if raw_note == "no_raw" else raw_note
        lines.append(
            "| {exp} | `{dir}` | `{commit}` | {ds} | `{s256}` | `{c256}` | {raw} | `{cmd}` |".format(
                exp=entry["experiment"],
                dir=report_dir,
                commit=entry["commit"],
                ds=entry["data_source"],
                s256=entry["summary_sha256"],
                c256=entry["cmd_sha256"],
                raw=raw_cell,
                cmd=entry["rerun_command"],
            )
        )
    lines.extend(
        [
            "",
            "备注：",
            "- E7（仿真器）可离线复跑：`MODE=experiments bash scripts/reproduce_thesis.sh` 以 "
            "`REPORTS_ROOT` 重定向到 `tmp/`，不污染 tracked 报告；依赖本地 gitignored raw"
            "（005/006/008/009），缺失记 `blocked:no_local_raw`。",
            "- E0–E6 重跑需要真机 / SSH 拓扑（Mac MPS + laptop RTX 4060 CUDA / white RTX 4090 等）；"
            "`reproduce_thesis.sh` 默认记 `blocked:remote_disabled`，仅在 `RUN_REMOTE=1` 时触发。",
            "- 本清单只做报告内容指纹（SHA-256）；论文数字与章节一致性由 `python3 -m thesis.cli check` 核对。",
            "",
        ]
    )
    return "\n".join(lines)


def write_manifest(
    repo_root: Any, reports: Optional[Sequence[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Generate reports/repro_manifest.json + reports/REPRO_MANIFEST.md."""
    root = Path(repo_root)
    manifest = build_manifest(root, reports=reports)
    json_path = root / MANIFEST_JSON_REL
    md_path = root / MANIFEST_MD_REL
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(render_json(manifest), encoding="utf-8")
    md_path.write_text(render_markdown(manifest), encoding="utf-8")
    return manifest


def _load_manifest_json(json_path: Path, errors: List[str]) -> Optional[Dict[str, Any]]:
    if not json_path.is_file():
        errors.append("missing manifest json: {0}".format(MANIFEST_JSON_REL))
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append("cannot parse {0}: {1}".format(MANIFEST_JSON_REL, exc))
        return None
    if not isinstance(data, dict):
        errors.append("manifest root is not a JSON object: {0}".format(MANIFEST_JSON_REL))
        return None
    return data


def check_manifest(
    repo_root: Any, reports: Optional[Sequence[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Recompute SHA-256 and verify the manifest against the registry (fail-closed)."""
    root = Path(repo_root)
    registry = list(REPORTS if reports is None else reports)
    errors: List[str] = []
    json_path = root / MANIFEST_JSON_REL
    md_path = root / MANIFEST_MD_REL

    stored = _load_manifest_json(json_path, errors)

    stored_by_id: Dict[str, Dict[str, Any]] = {}
    if stored is not None:
        if stored.get("schema") != REPRO_MANIFEST_SCHEMA_VERSION:
            errors.append(
                "schema mismatch in {0}: {1!r} != {2!r}".format(
                    MANIFEST_JSON_REL, stored.get("schema"), REPRO_MANIFEST_SCHEMA_VERSION
                )
            )
        raw_reports = stored.get("reports")
        if not isinstance(raw_reports, list):
            errors.append("manifest field 'reports' is not a list: {0}".format(MANIFEST_JSON_REL))
            raw_reports = []
        expected_ids = [spec["id"] for spec in registry]
        for item in raw_reports:
            if not isinstance(item, dict) or "id" not in item:
                errors.append("malformed manifest entry: {0!r}".format(item))
                continue
            if item["id"] not in expected_ids:
                errors.append("unexpected report id in manifest: {0}".format(item["id"]))
                continue
            stored_by_id[item["id"]] = item

    git_failed = False
    for spec in registry:
        rid = spec["id"]
        entry = stored_by_id.get(rid)
        if stored is not None and entry is None:
            errors.append("manifest missing report entry: {0}".format(rid))
        if entry is not None:
            for key, src in _META_FIELDS:
                if entry.get(key) != spec[src]:
                    errors.append(
                        "manifest metadata drift: {0}.{1} (manifest {2!r} != registry {3!r})".format(
                            rid, key, entry.get(key), spec[src]
                        )
                    )
        for rel_key, sha_key in (("summary", "summary_sha256"), ("cmd", "cmd_sha256")):
            rel = spec[rel_key]
            path = root / rel
            if not path.is_file():
                errors.append("missing report file: {0}".format(rel))
                continue
            actual = sha256_file(path)
            if entry is not None and entry.get(sha_key) != actual:
                errors.append(
                    "sha256 drift: {0} (manifest {1} != actual {2})".format(
                        rel, entry.get(sha_key), actual
                    )
                )
            if not git_failed:
                rc, gerr = _git(root, ["ls-files", "--error-unmatch", "--", rel])
                if rc is None:
                    git_failed = True
                    errors.append("git unavailable: {0}".format(gerr))
                elif rc != 0:
                    errors.append("not tracked by git: {0}".format(rel))
        if not git_failed:
            rc, gerr = _git(root, ["cat-file", "-e", spec["commit"] + "^{commit}"])
            if rc is None:
                git_failed = True
                errors.append("git unavailable: {0}".format(gerr))
            elif rc != 0:
                errors.append(
                    "commit not resolvable: {0} ({1})".format(spec["commit"], rid)
                )

    if stored is not None:
        if not md_path.is_file():
            errors.append("missing manifest markdown: {0}".format(MANIFEST_MD_REL))
        else:
            try:
                expected_md = render_markdown(stored)
            except (KeyError, TypeError) as exc:
                errors.append(
                    "malformed manifest entry while rendering markdown: {0}".format(exc)
                )
            else:
                if md_path.read_text(encoding="utf-8") != expected_md:
                    errors.append(
                        "markdown drift: {0} is out of date "
                        "(run python3 -m thesis.cli manifest --write)".format(MANIFEST_MD_REL)
                    )

    return {
        "schema": REPRO_MANIFEST_SCHEMA_VERSION,
        "ok": not errors,
        "repo_root": str(root),
        "reports_checked": len(registry),
        "errors": errors,
        "warnings": [],
    }


def format_manifest_human(result: Dict[str, Any]) -> str:
    """Human-readable rendering of check_manifest() output."""
    lines = [
        "repro manifest check ({0}) — {1}".format(result["schema"], result["repo_root"]),
        "reports checked: {0}".format(result["reports_checked"]),
    ]
    for err in result["errors"]:
        lines.append("  - " + err)
    for warn in result.get("warnings", []):
        lines.append("[WARN] " + warn)
    lines.append(
        "RESULT: {0} ({1} errors, {2} warnings)".format(
            "PASS" if result["ok"] else "FAIL",
            len(result["errors"]),
            len(result.get("warnings", [])),
        )
    )
    return "\n".join(lines)


def format_manifest_write_human(repo_root: Any, manifest: Dict[str, Any]) -> str:
    """Human-readable rendering of write_manifest() output."""
    lines = [
        "repro manifest write ({0}) — {1}".format(
            manifest["schema"], Path(repo_root).resolve()
        ),
        "wrote {0} ({1} reports)".format(MANIFEST_JSON_REL, len(manifest["reports"])),
        "wrote {0}".format(MANIFEST_MD_REL),
        "RESULT: PASS",
    ]
    return "\n".join(lines)
