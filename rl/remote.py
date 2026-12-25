"""FR-701 remote transport: ssh script runner and JSON-input probe runner.

ssh uses BatchMode + ConnectTimeout=6 (no interactive auth); every failure is
returned as a dict (never raises) so an unreachable host becomes
blocked:<reason> in the audit instead of crashing the run.
"""

from __future__ import annotations

import base64
import shlex
import subprocess
from typing import Dict, Optional, Sequence

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]


def run_ssh(host: str, remote_cmd: str, timeout: int = 30) -> Dict[str, object]:
    """Run a remote command via `bash -lc`; never raises."""
    cmd = ["ssh"] + SSH_OPTS + [host, "bash -lc " + shlex.quote(remote_cmd)]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "ssh_timeout"}
    except Exception as exc:  # ssh binary missing or other OS error
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "ssh_error:%s" % (type(exc).__name__,)}
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        return {"ok": False, "rc": proc.returncode, "stdout": out, "stderr": err, "error": "ssh_rc_%d" % proc.returncode}
    return {"ok": True, "rc": 0, "stdout": out, "stderr": err, "error": ""}


def run_remote_script(
    host: str,
    py_exe: str,
    script_text: str,
    args: Sequence[object] = (),
    timeout: int = 120,
) -> Dict[str, object]:
    """Upload a python script text via base64 to a remote temp file and run it."""
    b64 = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
    arg_str = " ".join(shlex.quote(str(a)) for a in args)
    remote = (
        "f=$(mktemp /tmp/_rl_script_XXXXXX.py); "
        "printf %s '" + b64 + "' | base64 -d > \"$f\"; "
        + py_exe + " \"$f\" " + arg_str + "; rc=$?; rm -f \"$f\"; exit $rc"
    )
    return run_ssh(host, remote, timeout=timeout)


def run_remote_python_with_input(
    host: str,
    py_exe: str,
    script_text: str,
    input_text: str,
    timeout: int = 180,
) -> Dict[str, object]:
    """Upload script + JSON input via base64 and run `<py> <script> --input <json>`."""
    b64_script = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
    b64_input = base64.b64encode(input_text.encode("utf-8")).decode("ascii")
    remote = (
        "sf=$(mktemp /tmp/_rl_script_XXXXXX.py); inf=$(mktemp /tmp/_rl_input_XXXXXX.json); "
        "printf %s '" + b64_script + "' | base64 -d > \"$sf\"; "
        "printf %s '" + b64_input + "' | base64 -d > \"$inf\"; "
        + py_exe + " \"$sf\" --input \"$inf\"; rc=$?; "
        "rm -f \"$sf\" \"$inf\"; exit $rc"
    )
    return run_ssh(host, remote, timeout=timeout)


def run_python_stdin(
    host: str,
    py_exe: str,
    script_text: str,
    input_text: str,
    extra_files: Optional[Dict[str, str]] = None,
    timeout: int = 300,
) -> Dict[str, object]:
    """Upload a script (+ extra .py modules) via base64 and feed input on stdin.

    Remote runs `PYTHONPATH=$d <py_exe> $d/__main__.py --input /dev/stdin`, so
    large inputs (adapter base64, sample batches) travel over the ssh stdin
    channel instead of argv.  Never raises; failure is returned as a dict.
    """
    b64_script = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
    parts = ["d=$(mktemp -d /tmp/_rl_run_XXXXXX)"]
    parts.append("printf %s '" + b64_script + "' | base64 -d > \"$d/__main__.py\"")
    for name, text in (extra_files or {}).items():
        if "/" in name or name.startswith("."):
            raise ValueError("bad extra file name: %r" % (name,))
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        parts.append("printf %s '" + b64 + "' | base64 -d > \"$d/" + name + "\"")
    parts.append("PYTHONPATH=\"$d\" " + py_exe + " \"$d/__main__.py\" --input /dev/stdin")
    parts.append("rc=$?; rm -rf \"$d\"; exit $rc")
    remote = "; ".join(parts)
    cmd = ["ssh"] + SSH_OPTS + [host, "bash -lc " + shlex.quote(remote)]
    try:
        proc = subprocess.run(
            cmd,
            input=input_text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "ssh_timeout"}
    except Exception as exc:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "", "error": "ssh_error:%s" % (type(exc).__name__,)}
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        return {"ok": False, "rc": proc.returncode, "stdout": out, "stderr": err, "error": "ssh_rc_%d" % proc.returncode}
    return {"ok": True, "rc": 0, "stdout": out, "stderr": err, "error": ""}
