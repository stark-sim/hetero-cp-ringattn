"""CLI: python3 -m rl.cli {audit,selftest}.

audit    --repo-root DIR --out FILE  (FR-701, S7-1)
selftest [--json]                    (FR-702, S7-2)
e6/report phases are added by S7-3/S7-4.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m rl.cli", description="007 rl-scheduling CLI")
    sub = ap.add_subparsers(dest="cmd")
    p_audit = sub.add_parser("audit", help="FR-701 environment & backend reachability audit")
    p_audit.add_argument("--repo-root", default=os.getcwd())
    p_audit.add_argument("--out", default="")
    p_self = sub.add_parser("selftest", help="FR-702 scheduling primitives + rl-event-v0 selftest")
    p_self.add_argument("--json", action="store_true", help="print the full summary as json")
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        from rl.events import EVENT_KINDS
        from rl.scheduler import run_selftest

        doc = run_selftest()
        if args.json:
            print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
        else:
            print(
                "selftest: ok=%s events=%d accepted=%d discarded_stale=%d versions=%d current_version=%d deterministic=%s"
                % (
                    doc.get("ok"),
                    int(doc.get("events", 0)),
                    int(doc.get("accepted", 0)),
                    int(doc.get("discarded_stale", 0)),
                    int(doc.get("versions", 0)),
                    int(doc.get("current_version", 0)),
                    doc.get("deterministic"),
                )
            )
            counts = doc.get("counts", {})
            print("counts: " + " ".join("%s=%d" % (k, int(counts.get(k, 0))) for k in EVENT_KINDS))
        return 0 if doc.get("ok") else 1
    if args.cmd != "audit":
        ap.print_help(sys.stderr)
        return 2

    from rl.audit import run_audit

    repo_root = os.path.abspath(args.repo_root)
    out = args.out or os.path.join(repo_root, "reports", "007-rl-scheduling", "raw", "rl_backend_audit.json")
    doc = run_audit(repo_root)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")

    s = doc.get("summary", {})
    restored = ",".join(s.get("hosts_restored", [])) or "none"
    blocked_map = s.get("hosts_blocked") or {}
    blocked = ",".join("%s=%s" % (k, v) for k, v in blocked_map.items()) or "none"
    print("audit: hosts=%d restored=%s blocked=%s" % (int(s.get("hosts_total", 0)), restored, blocked))
    lr = s.get("learnability", {})
    print(
        "learnability: status=%s variant=%s pass_rate=%s signal=%s"
        % (lr.get("status"), lr.get("chosen_variant") or "-", lr.get("chosen_pass_rate"), lr.get("signal"))
    )
    arms = s.get("arms") or {}
    print("arms: " + " ".join("%s=%s" % (k, v) for k, v in arms.items()))
    print("wrote " + out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
