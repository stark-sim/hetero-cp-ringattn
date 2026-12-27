"""Command-line entry point for the 011/012 thesis tooling.

Usage::

    python3 -m thesis.cli check [--json] [--root PATH]
    python3 -m thesis.cli manifest --write|--check [--root PATH]
    python3 -m thesis.cli figures --write|--check [--root PATH]

Exit codes: 0 = all checks pass; 1 = at least one fail-closed rule failed;
2 = usage error (argparse).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from thesis.consistency import check_thesis, format_human
from thesis.figures import check_figures, format_figures_human, write_figures
from thesis.manifest import (
    check_manifest,
    format_manifest_human,
    format_manifest_write_human,
    write_manifest,
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m thesis.cli",
        description="011/012 thesis tooling: consistency checks, repro manifest, SVG figures",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="run fail-closed thesis consistency checks")
    p_check.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_check.add_argument(
        "--root",
        default=None,
        help="repository root (default: parent directory of the thesis package)",
    )
    p_manifest = sub.add_parser(
        "manifest", help="write or verify the repro manifest (FR-1105)"
    )
    mode = p_manifest.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="regenerate reports/repro_manifest.json + REPRO_MANIFEST.md"
    )
    mode.add_argument(
        "--check", action="store_true", help="recompute SHA-256 and fail on drift (default)"
    )
    p_manifest.add_argument(
        "--root",
        default=None,
        help="repository root (default: parent directory of the thesis package)",
    )
    p_figures = sub.add_parser(
        "figures", help="write or verify thesis SVG figures (FR-1202)"
    )
    fig_mode = p_figures.add_mutually_exclusive_group()
    fig_mode.add_argument(
        "--write", action="store_true", help="render SVGs from docs/thesis/figures/data/*.json"
    )
    fig_mode.add_argument(
        "--check",
        action="store_true",
        help="verify verbatim + re-render SVGs byte-for-byte (default)",
    )
    p_figures.add_argument(
        "--root",
        default=None,
        help="repository root (default: parent directory of the thesis package)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        root = Path(args.root).resolve() if args.root else default_repo_root()
        result = check_thesis(root)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(format_human(result))
        return 0 if result["ok"] else 1
    if args.command == "manifest":
        root = Path(args.root).resolve() if args.root else default_repo_root()
        if args.write:
            manifest = write_manifest(root)
            print(format_manifest_write_human(root, manifest))
            return 0
        result = check_manifest(root)
        print(format_manifest_human(result))
        return 0 if result["ok"] else 1
    if args.command == "figures":
        root = Path(args.root).resolve() if args.root else default_repo_root()
        if args.write:
            result = write_figures(root)
        else:
            result = check_figures(root)
        print(format_figures_human(result))
        return 0 if result["ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
