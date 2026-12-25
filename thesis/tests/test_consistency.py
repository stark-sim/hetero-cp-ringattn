"""Tests for thesis.consistency and thesis.cli check (011-thesis-repro, FR-1104).

A temporary git repository fixture exercises the positive path and one
negative case per fail-closed rule (missing/untracked report, bad commit,
wrong number, missing acceptance item, missing/empty chapter, broken link).
"""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from thesis import THESIS_CHECK_SCHEMA_VERSION, cli
from thesis.consistency import check_thesis

SUMMARY_TEXT = "E 结果：goodput 1.25 /s；TTFT p50 7.0 ms；TPOT 3.5 ms。\n"
OUTLINE_TEXT = "# 大纲\n- `chapters/00-abstract.md`\n- `chapters/01-intro.md`\n"
ABSTRACT_TEXT = "# 摘要\n占位文本；引用格式示例 `reports/<id>/summary.md`。\n"
INTRO_TEXT = "# 绪论\n正文。\n"

DEFAULT_ACCEPTANCE_ROWS = [
    ("正确性", "C-01", "第 3 章 / 6.1"),
    ("调度", "C-01, C-02", "第 4 章 / 6.2"),
    ("边界", "C-01", "第 6.3 节"),
    ("RL（若做）", "C-02", "第 6.6 节"),
    ("可复现", "C-01", "附录 A"),
]


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, text=True)


def _commit_all(root, message="init"):
    _git(root, "add", "-A")
    proc = _git(
        root,
        "-c", "user.name=test",
        "-c", "user.email=test@example.com",
        "commit", "-qm", message,
    )
    if proc.returncode != 0:
        raise RuntimeError("git commit failed: " + proc.stderr)


def _write_claims(
    root,
    commit,
    report="reports/001-x/summary.md",
    numbers_c1="1.25; 7.0",
    numbers_c2="3.5",
    commit_c1=None,
    commit_c2=None,
    acceptance_rows=None,
):
    rows = DEFAULT_ACCEPTANCE_ROWS if acceptance_rows is None else acceptance_rows
    mapping_lines = "\n".join(f"| {item} | {ids} | {chapter} |" for item, ids, chapter in rows)
    text = (
        "# 主张台账（fixture）\n\n"
        "## 1. 主张\n\n"
        "| claim_id | 主张 | 报告 | commit | 关键数字 | data_source | 诚实边界 |\n"
        "|---|---|---|---|---|---|---|\n"
        f"| C-01 | claim one | {report} | {commit_c1 or commit} | {numbers_c1} | measured | boundary |\n"
        f"| C-02 | claim two | {report} | {commit_c2 or commit} | {numbers_c2} | measured | boundary |\n\n"
        "## 2. 验收映射（000 spec §5）\n\n"
        "| 验收项（000 spec §5） | claim_id | 章节 |\n"
        "|---|---|---|\n"
        f"{mapping_lines}\n"
    )
    (Path(root) / "docs/thesis/claims.md").write_text(text, encoding="utf-8")


def _build_fixture(root):
    root = Path(root)
    (root / "reports/001-x").mkdir(parents=True)
    (root / "reports/001-x/summary.md").write_text(SUMMARY_TEXT, encoding="utf-8")
    (root / "docs/thesis/chapters").mkdir(parents=True)
    (root / "docs/thesis/outline.md").write_text(OUTLINE_TEXT, encoding="utf-8")
    (root / "docs/thesis/chapters/00-abstract.md").write_text(ABSTRACT_TEXT, encoding="utf-8")
    (root / "docs/thesis/chapters/01-intro.md").write_text(INTRO_TEXT, encoding="utf-8")
    _git(root, "init", "-q")
    _commit_all(root, "init")
    sha = _git(root, "rev-parse", "--short", "HEAD").stdout.strip()
    _write_claims(root, sha)
    _commit_all(root, "claims")
    return root, sha


def _check(result, rule):
    for chk in result["checks"]:
        if chk["rule"] == rule:
            return chk
    raise KeyError(rule)


class ConsistencyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root, self.sha = _build_fixture(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # -- positive -----------------------------------------------------------
    def test_fixture_passes_all_six_rules(self):
        res = check_thesis(self.root)
        self.assertTrue(res["ok"], msg=res["errors"])
        self.assertEqual(res["schema"], THESIS_CHECK_SCHEMA_VERSION)
        self.assertEqual(
            [c["name"] for c in res["checks"]],
            [
                "reports-tracked",
                "commits-resolvable",
                "numbers-verbatim",
                "acceptance-mapping",
                "chapters-match-outline",
                "report-links",
            ],
        )
        self.assertEqual(res["errors"], [])
        for chk in res["checks"]:
            self.assertTrue(chk["ok"], msg=chk)

    # -- rule 1: reports exist + tracked ------------------------------------
    def test_rule1_missing_report(self):
        _write_claims(self.root, self.sha, report="reports/999-missing/summary.md")
        res = check_thesis(self.root)
        self.assertFalse(res["ok"])
        chk = _check(res, 1)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("missing" in e for e in chk["errors"]), chk["errors"])

    def test_rule1_untracked_report(self):
        (self.root / "reports/002-untracked").mkdir()
        (self.root / "reports/002-untracked/summary.md").write_text(SUMMARY_TEXT, encoding="utf-8")
        _write_claims(self.root, self.sha, report="reports/002-untracked/summary.md")
        chk = _check(check_thesis(self.root), 1)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("not tracked" in e for e in chk["errors"]), chk["errors"])

    # -- rule 2: commit resolvable ------------------------------------------
    def test_rule2_bad_commit(self):
        _write_claims(self.root, self.sha, commit_c1="deadbee")
        chk = _check(check_thesis(self.root), 2)
        self.assertFalse(chk["ok"])
        self.assertTrue(
            any("not resolvable" in e or "invalid commit" in e for e in chk["errors"]),
            chk["errors"],
        )

    # -- rule 3: numbers verbatim -------------------------------------------
    def test_rule3_wrong_number(self):
        _write_claims(self.root, self.sha, numbers_c1="1.25; 6.66")
        chk = _check(check_thesis(self.root), 3)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("6.66" in e for e in chk["errors"]), chk["errors"])

    # -- rule 4: acceptance mapping -----------------------------------------
    def test_rule4_missing_acceptance_item(self):
        rows = [r for r in DEFAULT_ACCEPTANCE_ROWS if not r[0].startswith("可复现")]
        _write_claims(self.root, self.sha, acceptance_rows=rows)
        chk = _check(check_thesis(self.root), 4)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("可复现" in e for e in chk["errors"]), chk["errors"])

    def test_rule4_item_without_claim(self):
        rows = list(DEFAULT_ACCEPTANCE_ROWS)
        rows[-1] = ("可复现", "", "附录 A")
        _write_claims(self.root, self.sha, acceptance_rows=rows)
        chk = _check(check_thesis(self.root), 4)
        self.assertFalse(chk["ok"])

    # -- rule 5: chapters match outline -------------------------------------
    def test_rule5_missing_chapter(self):
        outline = OUTLINE_TEXT + "- `chapters/02-missing.md`\n"
        (self.root / "docs/thesis/outline.md").write_text(outline, encoding="utf-8")
        chk = _check(check_thesis(self.root), 5)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("02-missing.md" in e for e in chk["errors"]), chk["errors"])

    def test_rule5_empty_chapter(self):
        (self.root / "docs/thesis/chapters/01-intro.md").write_text("   \n", encoding="utf-8")
        chk = _check(check_thesis(self.root), 5)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("empty" in e for e in chk["errors"]), chk["errors"])

    # -- rule 6: report links -----------------------------------------------
    def test_rule6_broken_link(self):
        abstract = self.root / "docs/thesis/chapters/00-abstract.md"
        abstract.write_text(ABSTRACT_TEXT + "\n见 `reports/404-nope/summary.md`。\n", encoding="utf-8")
        chk = _check(check_thesis(self.root), 6)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("404-nope" in e for e in chk["errors"]), chk["errors"])

    # -- CLI ----------------------------------------------------------------
    def test_cli_check_json_ok(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["check", "--json", "--root", str(self.root)])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["schema"], THESIS_CHECK_SCHEMA_VERSION)

    def test_cli_check_json_fails_on_broken_fixture(self):
        _write_claims(self.root, self.sha, numbers_c1="9.99")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["check", "--json", "--root", str(self.root)])
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])

    def test_cli_human_output_pass(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["check", "--root", str(self.root)])
        self.assertEqual(rc, 0)
        self.assertIn("RESULT: PASS", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
