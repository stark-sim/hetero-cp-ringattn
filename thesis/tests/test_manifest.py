"""Tests for thesis.manifest (011-thesis-repro, FR-1105).

A temporary git repository fixture exercises: known SHA-256, manifest structure,
deterministic --write, missing file errors, sha256 drift, markdown drift,
bad commit, untracked report, registry metadata drift and missing manifest.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

from thesis import REPRO_MANIFEST_SCHEMA_VERSION
from thesis.manifest import (
    MANIFEST_JSON_REL,
    MANIFEST_MD_REL,
    ManifestError,
    build_manifest,
    check_manifest,
    render_markdown,
    sha256_file,
    write_manifest,
)

SUMMARY_TEXT = "# summary\nvalue 1.25\n"
CMD_TEXT = "# cmd\nPHASE=all bash scripts/run_x.sh\n"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, text=True)


def _registry(sha, rid="001-x", commit=None):
    return [
        {
            "id": rid,
            "experiment": "E0",
            "summary": "reports/{0}/summary.md".format(rid),
            "cmd": "reports/{0}/cmd.txt".format(rid),
            "commit": commit or sha,
            "data_source": "measured",
            "raw_note": "no_raw",
            "script": "scripts/run_x.sh",
            "command": "bash scripts/run_x.sh",
        }
    ]


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "reports/001-x").mkdir(parents=True)
        (self.root / "reports/001-x/summary.md").write_text(SUMMARY_TEXT, encoding="utf-8")
        (self.root / "reports/001-x/cmd.txt").write_text(CMD_TEXT, encoding="utf-8")
        _git(self.root, "init", "-q")
        _git(self.root, "add", "-A")
        proc = _git(
            self.root,
            "-c", "user.name=test",
            "-c", "user.email=test@example.com",
            "commit", "-qm", "init",
        )
        if proc.returncode != 0:
            raise RuntimeError("git commit failed: " + proc.stderr)
        self.sha = _git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()
        self.registry = _registry(self.sha)

    def tearDown(self):
        self._tmp.cleanup()

    # -- sha256 -------------------------------------------------------------
    def test_sha256_file_known_value(self):
        blob = self.root / "abc.bin"
        blob.write_bytes(b"abc")
        self.assertEqual(sha256_file(blob), ABC_SHA256)

    # -- build_manifest -----------------------------------------------------
    def test_build_manifest_structure(self):
        manifest = build_manifest(self.root, reports=self.registry)
        self.assertEqual(manifest["schema"], REPRO_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(len(manifest["reports"]), 1)
        entry = manifest["reports"][0]
        self.assertEqual(entry["id"], "001-x")
        self.assertEqual(entry["experiment"], "E0")
        self.assertEqual(entry["commit"], self.sha)
        self.assertEqual(
            entry["summary_sha256"],
            sha256_file(self.root / "reports/001-x/summary.md"),
        )
        self.assertEqual(
            entry["cmd_sha256"], sha256_file(self.root / "reports/001-x/cmd.txt")
        )
        self.assertEqual(entry["data_source"], "measured")
        self.assertEqual(entry["raw_note"], "no_raw")
        self.assertEqual(entry["rerun_script"], "scripts/run_x.sh")
        self.assertEqual(entry["rerun_command"], "bash scripts/run_x.sh")

    def test_build_manifest_missing_file_raises(self):
        (self.root / "reports/001-x/cmd.txt").unlink()
        with self.assertRaises(ManifestError):
            build_manifest(self.root, reports=self.registry)

    def test_render_markdown_contains_key_fields(self):
        manifest = build_manifest(self.root, reports=self.registry)
        md = render_markdown(manifest)
        self.assertIn(REPRO_MANIFEST_SCHEMA_VERSION, md)
        self.assertIn("reports/001-x", md)
        self.assertIn(self.sha, md)
        self.assertIn("`no_raw`", md)

    # -- write + check ------------------------------------------------------
    def test_write_then_check_passes(self):
        write_manifest(self.root, reports=self.registry)
        self.assertTrue((self.root / MANIFEST_JSON_REL).is_file())
        self.assertTrue((self.root / MANIFEST_MD_REL).is_file())
        res = check_manifest(self.root, reports=self.registry)
        self.assertTrue(res["ok"], msg=res["errors"])
        self.assertEqual(res["schema"], REPRO_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(res["reports_checked"], 1)
        self.assertEqual(res["errors"], [])

    def test_write_is_deterministic(self):
        write_manifest(self.root, reports=self.registry)
        first_json = (self.root / MANIFEST_JSON_REL).read_bytes()
        first_md = (self.root / MANIFEST_MD_REL).read_bytes()
        write_manifest(self.root, reports=self.registry)
        self.assertEqual(first_json, (self.root / MANIFEST_JSON_REL).read_bytes())
        self.assertEqual(first_md, (self.root / MANIFEST_MD_REL).read_bytes())

    def test_check_missing_manifest_fails_closed(self):
        res = check_manifest(self.root, reports=self.registry)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("missing manifest json" in e for e in res["errors"]), res["errors"]
        )

    def test_check_detects_sha_drift(self):
        write_manifest(self.root, reports=self.registry)
        (self.root / "reports/001-x/summary.md").write_text(
            SUMMARY_TEXT + "tampered\n", encoding="utf-8"
        )
        res = check_manifest(self.root, reports=self.registry)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("sha256 drift" in e and "summary.md" in e for e in res["errors"]),
            res["errors"],
        )

    def test_check_missing_file_after_write(self):
        write_manifest(self.root, reports=self.registry)
        (self.root / "reports/001-x/cmd.txt").unlink()
        res = check_manifest(self.root, reports=self.registry)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("missing report file" in e and "cmd.txt" in e for e in res["errors"]),
            res["errors"],
        )

    def test_check_detects_markdown_drift(self):
        write_manifest(self.root, reports=self.registry)
        md_path = self.root / MANIFEST_MD_REL
        md_path.write_text(md_path.read_text(encoding="utf-8") + "\nhand edit\n", encoding="utf-8")
        res = check_manifest(self.root, reports=self.registry)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("markdown drift" in e for e in res["errors"]), res["errors"]
        )

    def test_check_bad_commit(self):
        bad = _registry(self.sha, commit="deadbee")
        write_manifest(self.root, reports=bad)
        res = check_manifest(self.root, reports=bad)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("not resolvable" in e and "deadbee" in e for e in res["errors"]),
            res["errors"],
        )

    def test_check_untracked_report(self):
        (self.root / "reports/002-y").mkdir()
        (self.root / "reports/002-y/summary.md").write_text(SUMMARY_TEXT, encoding="utf-8")
        (self.root / "reports/002-y/cmd.txt").write_text(CMD_TEXT, encoding="utf-8")
        untracked = _registry(self.sha, rid="002-y")
        write_manifest(self.root, reports=untracked)
        res = check_manifest(self.root, reports=untracked)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("not tracked" in e and "002-y" in e for e in res["errors"]),
            res["errors"],
        )

    def test_check_registry_metadata_drift(self):
        write_manifest(self.root, reports=self.registry)
        changed = _registry(self.sha)
        changed[0] = dict(changed[0], data_source="simulator")
        res = check_manifest(self.root, reports=changed)
        self.assertFalse(res["ok"])
        self.assertTrue(
            any("metadata drift" in e and "data_source" in e for e in res["errors"]),
            res["errors"],
        )


if __name__ == "__main__":
    unittest.main()
