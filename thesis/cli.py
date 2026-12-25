"""Command-line entry point for the 011 thesis consistency tooling.

Usage::

    python3 -m thesis.cli check [--json] [--root PATH]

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


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m thesis.cli",
        description="011-thesis-repro: thesis consistency checks (FR-1104)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="run fail-closed thesis consistency checks")
    p_check.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_check.add_argument(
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
    return 2


if __name__ == "__main__":
    sys.exit(main())
