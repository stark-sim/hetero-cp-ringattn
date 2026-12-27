"""Thesis consistency checker (011-thesis-repro / FR-1104 / 012-thesis-finalize / FR-1203).

``check_thesis(repo_root)`` verifies seven fail-closed rules against the
repository's ``docs/thesis/`` and ``reports/`` trees:

1. every report path cited by ``docs/thesis/claims.md`` exists and is git-tracked;
2. every claim commit short SHA resolves via ``git cat-file -e <sha>^{commit}``;
3. every numeric token in a claim's key-numbers cell appears verbatim in the
   ``summary.md`` of the report it cites;
4. the five acceptance items from 000 spec section 5 all appear in the
   acceptance mapping table, each with at least one existing claim id;
5. the chapter files in ``docs/thesis/chapters/`` match the chapter list in
   ``docs/thesis/outline.md`` (no missing, no extra, all non-empty);
6. every ``reports/<id>/summary.md`` reference under ``docs/thesis/`` resolves
   (literal ``reports/<id>/summary.md`` placeholder mentions are ignored);
7. ``docs/thesis/references.md`` defines a contiguous unique ``[n]`` list,
   every ``[n]`` citation in chapters/outline is defined (and vice versa), no
   「待补引用」 placeholder remains, figure links resolve to non-empty SVGs
   backed by ``docs/thesis/figures/data/*.json`` (no orphans), and
   ``thesis.figures.check_figures`` passes (verbatim + byte-identical re-render).

Pure Python 3.9 stdlib. Git is invoked via ``subprocess``; a missing or broken
git binary is a failure (fail-closed), never a silent pass.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from thesis import THESIS_CHECK_SCHEMA_VERSION

CLAIMS_REL = "docs/thesis/claims.md"
OUTLINE_REL = "docs/thesis/outline.md"
CHAPTERS_REL = "docs/thesis/chapters"

REQUIRED_ACCEPTANCE = ("正确性", "调度", "边界", "RL", "可复现")
DATA_SOURCES = ("measured", "simulator", "model-level", "archive")

CLAIM_ID_RE = re.compile(r"^C-\d{2}$")
NUM_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?[%×]?")
REPORT_REF_RE = re.compile(r"reports/[A-Za-z0-9][A-Za-z0-9._-]*/summary\.md")
REPORT_PATH_RE = re.compile(r"^reports/[A-Za-z0-9][A-Za-z0-9._-]*/summary\.md$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
CHAPTER_REF_RE = re.compile(r"chapters/([a-z0-9][a-z0-9._-]*\.md)")
REFERENCES_REL = "docs/thesis/references.md"
FIGURES_REL = "docs/thesis/figures"
REFERENCES_ENTRY_RE = re.compile(r"^- \[(\d+)\]", re.M)
CITATION_RE = re.compile(r"\[(\d+)\](?!\()")
FIGURE_LINK_RE = re.compile(r"figures/([A-Za-z0-9._-]+\.svg)")
FENCE_RE = re.compile(r"^\s*```")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
PLACEHOLDER = "待补引用"

RULES: Tuple[Tuple[str, str], ...] = (
    ("reports-tracked", "claims 引用的报告存在且 git tracked"),
    ("commits-resolvable", "每个 claim 的 commit 短 SHA 可在 git 历史解析"),
    ("numbers-verbatim", "每条 claim 的关键数字逐字出现在其 summary.md 中"),
    ("acceptance-mapping", "000 spec §5 五条验收项 5/5 且每条至少一个 claim"),
    ("chapters-match-outline", "docs/thesis/chapters/ 与 outline 章节清单一致且非空"),
    ("report-links", "docs/thesis/ 下 reports/<id>/summary.md 引用不断链"),
    ("citations-and-figures", "引用编号与文献表一一对应、章节图链接与 figure 清单一致"),
)


def _new_check(rule_index: int) -> Dict[str, Any]:
    name, title = RULES[rule_index - 1]
    return {
        "rule": rule_index,
        "name": name,
        "title": title,
        "ok": True,
        "errors": [],
        "details": {},
    }


def _fail(check: Dict[str, Any], message: str) -> None:
    check["ok"] = False
    check["errors"].append(message)


def _split_row(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_claims(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """Parse the claims table and the acceptance mapping table of claims.md."""
    claims: List[Dict[str, Any]] = []
    mapping: List[Dict[str, Any]] = []
    errors: List[str] = []
    warnings: List[str] = []
    seen = set()
    in_mapping = False

    lines = path.read_text(encoding="utf-8").splitlines()
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line.startswith("|"):
            if line.startswith("## "):
                in_mapping = "验收映射" in line
            continue
        cells = _split_row(line)
        if cells and cells[0].startswith("C-"):
            if len(cells) != 7:
                errors.append(f"claims.md line {lineno}: expected 7 columns, got {len(cells)}")
                continue
            cid = cells[0]
            if not CLAIM_ID_RE.match(cid):
                errors.append(f"claims.md line {lineno}: bad claim_id {cid!r}")
                continue
            if cid in seen:
                errors.append(f"claims.md line {lineno}: duplicate claim_id {cid}")
                continue
            seen.add(cid)
            claim = {
                "claim_id": cid,
                "statement": cells[1],
                "report": cells[2].strip("`"),
                "commit": cells[3].strip("`"),
                "numbers": cells[4],
                "data_source": cells[5],
                "boundary": cells[6],
                "line": lineno,
            }
            if claim["data_source"] not in DATA_SOURCES:
                warnings.append(f"{cid}: data_source {claim['data_source']!r} not in {DATA_SOURCES}")
            claims.append(claim)
            continue
        if in_mapping:
            if not cells or "验收项" in cells[0]:
                continue
            if set(cells[0]) <= set("-: "):
                continue
            if len(cells) < 3:
                errors.append(f"claims.md line {lineno}: mapping row needs 3 columns, got {len(cells)}")
                continue
            mapping.append(
                {
                    "item": cells[0],
                    "claim_ids": re.findall(r"C-\d{2}", cells[1]),
                    "chapters": cells[2],
                    "line": lineno,
                }
            )
    return claims, mapping, errors, warnings


def _run_git(root: Path, args: List[str]) -> Tuple[Optional[int], str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root)] + args,
            capture_output=True,
            text=True,
        )
    except OSError as exc:  # git missing / not executable -> fail-closed
        return None, str(exc)
    return proc.returncode, (proc.stderr or proc.stdout).strip()


def _check_reports_tracked(root: Path, claims: List[Dict[str, Any]], check: Dict[str, Any]) -> None:
    check["details"]["claims"] = len(claims)
    check["details"]["reports"] = sorted({c["report"] for c in claims})
    for claim in claims:
        cid = claim["claim_id"]
        rel = claim["report"]
        if not REPORT_PATH_RE.match(rel):
            _fail(check, f"{cid}: report path does not match reports/<id>/summary.md: {rel!r}")
            continue
        if not (root / rel).is_file():
            _fail(check, f"{cid}: report file missing: {rel}")
            continue
        rc, out = _run_git(root, ["ls-files", "--error-unmatch", "--", rel])
        if rc is None:
            _fail(check, f"{cid}: git unavailable, cannot verify tracked: {out}")
        elif rc != 0:
            _fail(check, f"{cid}: report not tracked by git: {rel}")


def _check_commits(root: Path, claims: List[Dict[str, Any]], check: Dict[str, Any]) -> None:
    check["details"]["commits"] = sorted({c["commit"] for c in claims})
    for claim in claims:
        cid = claim["claim_id"]
        sha = claim["commit"]
        if not COMMIT_RE.match(sha):
            _fail(check, f"{cid}: invalid commit short SHA {sha!r}")
            continue
        rc, out = _run_git(root, ["cat-file", "-e", sha + "^{commit}"])
        if rc is None:
            _fail(check, f"{cid}: git unavailable, cannot resolve {sha}: {out}")
        elif rc != 0:
            _fail(check, f"{cid}: commit not resolvable: {sha}")


def _check_numbers(root: Path, claims: List[Dict[str, Any]], check: Dict[str, Any]) -> None:
    cache: Dict[str, str] = {}
    checked = 0
    for claim in claims:
        cid = claim["claim_id"]
        rel = claim["report"]
        if not REPORT_PATH_RE.match(rel) or not (root / rel).is_file():
            _fail(check, f"{cid}: cannot check numbers, report missing: {rel}")
            continue
        if rel not in cache:
            cache[rel] = (root / rel).read_text(encoding="utf-8")
        text = cache[rel]
        pieces = [p.strip() for p in claim["numbers"].split(";") if p.strip()]
        if not pieces:
            _fail(check, f"{cid}: empty key-numbers cell")
            continue
        for piece in pieces:
            tokens = [t.rstrip(",") for t in NUM_TOKEN_RE.findall(piece)]
            tokens = [t for t in tokens if t]
            if not tokens:
                _fail(check, f"{cid}: no numeric token in {piece!r}")
                continue
            for tok in tokens:
                checked += 1
                if tok not in text:
                    _fail(check, f"{cid}: number {tok!r} not found verbatim in {rel}")
    check["details"]["numbers_checked"] = checked


def _check_acceptance(claims: List[Dict[str, Any]], mapping: List[Dict[str, Any]], check: Dict[str, Any]) -> None:
    claim_ids = {c["claim_id"] for c in claims}
    by_item: Dict[str, List[Dict[str, Any]]] = {}
    for row in mapping:
        item = row["item"]
        key = "RL" if item.startswith("RL") else item
        by_item.setdefault(key, []).append(row)

    for key in sorted(by_item):
        if key not in REQUIRED_ACCEPTANCE:
            _fail(check, f"unknown acceptance item in mapping: {key}")

    for req in REQUIRED_ACCEPTANCE:
        rows = by_item.get(req)
        if not rows:
            _fail(check, f"acceptance item missing from mapping: {req}")
            continue
        ids = sorted({cid for row in rows for cid in row["claim_ids"]})
        if not ids:
            _fail(check, f"acceptance item has no claim_id: {req}")
        for cid in ids:
            if cid not in claim_ids:
                _fail(check, f"acceptance item {req} references unknown claim {cid}")

    check["details"]["items"] = sorted(by_item)


def _check_chapters(root: Path, check: Dict[str, Any]) -> None:
    outline_path = root / OUTLINE_REL
    chapters_dir = root / CHAPTERS_REL
    listed: List[str] = []
    if not outline_path.is_file():
        _fail(check, f"missing {OUTLINE_REL}")
    else:
        outline_text = outline_path.read_text(encoding="utf-8")
        listed = sorted(set(CHAPTER_REF_RE.findall(outline_text)))
        if not listed:
            _fail(check, "no chapter files listed in outline.md")

    actual: List[str] = []
    if not chapters_dir.is_dir():
        _fail(check, f"missing directory {CHAPTERS_REL}")
    else:
        actual = sorted(
            p.name for p in chapters_dir.iterdir() if p.is_file() and p.suffix == ".md"
        )

    for name in listed:
        if name not in actual:
            _fail(check, f"chapter listed in outline but missing: {CHAPTERS_REL}/{name}")
    for name in actual:
        if name not in listed:
            _fail(check, f"chapter file not listed in outline: {CHAPTERS_REL}/{name}")
        if not (chapters_dir / name).read_text(encoding="utf-8").strip():
            _fail(check, f"chapter file is empty: {CHAPTERS_REL}/{name}")

    check["details"] = {"listed": listed, "actual": actual}


def _check_links(root: Path, check: Dict[str, Any]) -> None:
    thesis_dir = root / "docs" / "thesis"
    refs: Dict[str, set] = {}
    if not thesis_dir.is_dir():
        _fail(check, "missing docs/thesis directory")
    else:
        for md in sorted(thesis_dir.rglob("*.md")):
            text = md.read_text(encoding="utf-8")
            for rel in REPORT_REF_RE.findall(text):
                refs.setdefault(rel, set()).add(str(md.relative_to(root)))
    for rel in sorted(refs):
        if not (root / rel).is_file():
            sources = ", ".join(sorted(refs[rel]))
            _fail(check, f"broken report link {rel} (referenced from {sources})")
    check["details"] = {"distinct_refs": len(refs)}


def _strip_code(text: str) -> str:
    """Drop fenced code blocks and inline code spans before citation scans."""
    kept = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept.append(line)
    return INLINE_CODE_RE.sub("", "\n".join(kept))


def _check_citations_and_figures(root: Path, check: Dict[str, Any]) -> None:
    from thesis.figures import check_figures

    references_path = root / REFERENCES_REL
    numbers = []
    if not references_path.is_file():
        _fail(check, f"missing {REFERENCES_REL}")
    else:
        ref_text = references_path.read_text(encoding="utf-8")
        defined = [int(n) for n in REFERENCES_ENTRY_RE.findall(ref_text)]
        seen = set()
        dupes = set()
        for n in defined:
            if n in seen:
                dupes.add(n)
            seen.add(n)
        if dupes:
            _fail(check, f"duplicate reference numbers in references.md: {sorted(dupes)}")
        numbers = sorted(seen)
        if not numbers:
            _fail(check, "references.md defines no numbered entries")
        elif numbers != list(range(1, len(numbers) + 1)):
            _fail(check, f"references.md numbering is not contiguous from 1: {numbers}")

    doc_paths = []
    outline_path = root / OUTLINE_REL
    if not outline_path.is_file():
        _fail(check, f"missing {OUTLINE_REL}")
    else:
        doc_paths.append(outline_path)
    chapters_dir = root / CHAPTERS_REL
    if not chapters_dir.is_dir():
        _fail(check, f"missing directory {CHAPTERS_REL}")
    else:
        doc_paths.extend(
            sorted(
                p for p in chapters_dir.iterdir() if p.is_file() and p.suffix == ".md"
            )
        )

    cited = set()
    linked = set()
    for path in doc_paths:
        rel = path.relative_to(root).as_posix()
        raw = path.read_text(encoding="utf-8")
        if PLACEHOLDER in raw:
            _fail(check, f"{rel}: leftover placeholder 「{PLACEHOLDER}」")
        text = _strip_code(raw)
        cited.update(int(n) for n in CITATION_RE.findall(text))
        linked.update(FIGURE_LINK_RE.findall(text))

    defined_set = set(numbers)
    for n in sorted(cited - defined_set):
        _fail(check, f"citation [{n}] has no entry in references.md")
    for n in sorted(defined_set - cited):
        _fail(check, f"reference [{n}] is never cited in chapters/outline")

    figures_dir = root / FIGURES_REL
    for name in sorted(linked):
        svg = figures_dir / name
        if not svg.is_file():
            _fail(check, f"figure link target missing: {FIGURES_REL}/{name}")
        elif svg.stat().st_size == 0:
            _fail(check, f"figure link target is empty: {FIGURES_REL}/{name}")

    data_dir = figures_dir / "data"
    data_stems = []
    if not data_dir.is_dir():
        _fail(check, f"missing {FIGURES_REL}/data")
    else:
        for path in sorted(data_dir.glob("*.json")):
            stem = path.stem
            data_stems.append(stem)
            try:
                spec = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                _fail(check, f"figures data JSON unreadable: {path.name}: {exc}")
                continue
            if not isinstance(spec, dict) or spec.get("id") != stem:
                shown = spec.get("id") if isinstance(spec, dict) else None
                _fail(
                    check,
                    f"figures data id does not match file stem: {path.name} (id={shown!r})",
                )
    for svg in sorted(figures_dir.glob("*.svg")):
        if svg.stem not in data_stems:
            _fail(check, f"orphan figure SVG (no data JSON): {FIGURES_REL}/{svg.name}")

    fig_result = check_figures(root)
    if not fig_result.get("ok"):
        for err in fig_result.get("errors", []):
            _fail(check, f"figures: {err}")

    check["details"] = {
        "references": len(numbers),
        "cited": sorted(cited),
        "figures_linked": sorted(linked),
        "figures_data": sorted(data_stems),
    }


def check_thesis(repo_root: Any) -> Dict[str, Any]:
    """Run the seven fail-closed consistency rules and return a JSON-able report."""
    root = Path(repo_root).resolve()
    checks = [_new_check(i) for i in range(1, 8)]
    warnings: List[str] = []

    claims_path = root / CLAIMS_REL
    claims: List[Dict[str, Any]] = []
    mapping: List[Dict[str, Any]] = []
    if not claims_path.is_file():
        _fail(checks[0], f"missing {CLAIMS_REL}")
    else:
        claims, mapping, parse_errors, parse_warnings = _parse_claims(claims_path)
        warnings.extend(parse_warnings)
        for err in parse_errors:
            _fail(checks[0], err)
        if not claims:
            _fail(checks[0], "no claims found in claims.md")

    _check_reports_tracked(root, claims, checks[0])
    _check_commits(root, claims, checks[1])
    _check_numbers(root, claims, checks[2])
    _check_acceptance(claims, mapping, checks[3])
    _check_chapters(root, checks[4])
    _check_links(root, checks[5])
    _check_citations_and_figures(root, checks[6])

    mapped_ids = {cid for row in mapping for cid in row["claim_ids"]}
    for claim in claims:
        if claim["claim_id"] not in mapped_ids:
            warnings.append(f"{claim['claim_id']}: not referenced by any acceptance mapping row")

    errors = [f"[{c['name']}] {e}" for c in checks for e in c["errors"]]
    return {
        "schema": THESIS_CHECK_SCHEMA_VERSION,
        "ok": all(c["ok"] for c in checks),
        "repo_root": str(root),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def format_human(result: Dict[str, Any]) -> str:
    """Render a check_thesis() result as a human-readable report."""
    lines = [f"thesis consistency check ({result['schema']}) — {result['repo_root']}"]
    for chk in result["checks"]:
        status = "PASS" if chk["ok"] else "FAIL"
        lines.append(f"[{status}] {chk['rule']}. {chk['name']}: {chk['title']}")
        for err in chk["errors"]:
            lines.append(f"    - {err}")
    for warn in result["warnings"]:
        lines.append(f"[WARN] {warn}")
    verdict = "PASS" if result["ok"] else "FAIL"
    lines.append(f"RESULT: {verdict} ({len(result['errors'])} errors, {len(result['warnings'])} warnings)")
    return "\n".join(lines)
