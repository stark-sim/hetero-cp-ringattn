"""Reuse the existing Rust HCP/ring service without building or modifying Rust."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

from experiments.bench.elastic import inventory_ssh, monotonic_ms

BINARY = "/home/stark/hetero-cp-ringattn/rust/target/release/hcp-ringattn-rust"
MODEL = "/home/stark/models/Qwen2-0.5B"
LIB = "/home/stark/libtorch/lib"


class RingStack:
    def __init__(self, run_id, domains, out, base_port=32100):
        self.run_id = run_id
        self.domains = domains
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.base_port = base_port
        self.coord_port = base_port
        self.http_port = base_port + 3
        self.trace_remote = "/tmp/hcp-016-%s-trace.jsonl" % run_id
        self.processes = {}
        self.logs = {}
        self.routes = {name: inventory_ssh(name) for name in ("white", "laptop")}
        self.events = []
        self.started = monotonic_ms()
        self.stopped = False

    def now(self):
        return monotonic_ms() - self.started

    def event(self, kind, **fields):
        row = dict(event=kind, controller_monotonic_ms=self.now(), **fields)
        self.events.append(row)
        with (self.out / "events.jsonl").open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def _launch(self, node, role, command):
        pidfile = "/tmp/hcp-016-%s-%s.pid" % (self.run_id, role)
        remote = "echo $$ > %s; exec %s" % (pidfile, command)
        log = (self.out / (role + ".log")).open("w")
        process = subprocess.Popen(
            list(self.routes[node]["ssh_argv"]) + [remote],
            stdout=log, stderr=subprocess.STDOUT, text=True,
        )
        self.processes[role] = (node, process, pidfile)
        self.logs[role] = log
        self.event("process-launch", node=node, role=role, pidfile=pidfile)

    def _worker_command(self, domain, node, next_node, next_port):
        coord = "100.118.253.68:%d" % self.coord_port
        listen = self.base_port + 1 + domain
        next_addr = "100.118.253.68" if next_node == "white" else "100.96.154.1"
        args = [
            BINARY, "--distributed-role", "worker", "--domain-id", str(domain),
            "--model-dir", MODEL, "--listen-addr", "0.0.0.0:%d" % listen,
            "--next-peer-addr", "%s:%d" % (next_addr, next_port),
            "--coordinator-addr", coord, "--num-domains", str(self.domains),
        ]
        return "env LD_LIBRARY_PATH=%s HCP_TCH_DEVICE=cuda:0 %s" % (
            LIB, " ".join(shlex.quote(a) for a in args))

    def start(self):
        args = [
            BINARY, "--distributed-role", "coordinator", "--model-dir", MODEL,
            "--num-domains", str(self.domains),
            "--listen-addr", "0.0.0.0:%d" % self.coord_port,
            "--http-addr", "0.0.0.0:%d" % self.http_port,
            "--trace-jsonl", self.trace_remote,
        ]
        self._launch("white", "coordinator", "env LD_LIBRARY_PATH=%s %s" % (
            LIB, " ".join(shlex.quote(a) for a in args)))
        self._launch("white", "worker0", self._worker_command(
            0, "white", "laptop" if self.domains == 2 else "white",
            self.base_port + 2 if self.domains == 2 else self.base_port + 1))
        if self.domains == 2:
            self._launch("laptop", "worker1", self._worker_command(
                1, "laptop", "white", self.base_port + 1))
        deadline = time.monotonic() + 120
        last = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(
                        "http://100.118.253.68:%d/health" % self.http_port,
                        timeout=3) as response:
                    health = json.load(response)
                last = health
                if health.get("workers_connected") == self.domains:
                    self.event("healthy", workers_connected=self.domains)
                    return health
            except Exception as exc:
                last = repr(exc)
            time.sleep(1)
        raise RuntimeError("ring health timeout: %r" % last)

    def request(self, prompt, max_tokens, request_id="ring-request", timeout=300):
        payload = json.dumps(dict(prompt=prompt, max_tokens=max_tokens,
                                  temperature=0.0)).encode()
        request = urllib.request.Request(
            "http://100.118.253.68:%d/v1/completions" % self.http_port,
            data=payload, headers={"Content-Type": "application/json"})
        self.event("arrival", request_id=request_id)
        started = self.now()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
            result = json.loads(body)
            self.event("finish", request_id=request_id,
                       mac_roundtrip_ms=self.now() - started,
                       response=result)
            return dict(request_id=request_id, mac_roundtrip_ms=self.now() - started,
                        response=result,
                        text=result.get("choices", [{}])[0].get("text"))
        except Exception as exc:
            self.event("failed", request_id=request_id,
                       mac_roundtrip_ms=self.now() - started,
                       error="%s: %s" % (type(exc).__name__, exc))
            raise

    def fetch_trace(self):
        result = subprocess.run(
            list(self.routes["white"]["ssh_argv"]) + ["cat", self.trace_remote],
            text=True, capture_output=True, check=True)
        (self.out / "trace.jsonl").write_text(result.stdout)
        return [json.loads(line) for line in result.stdout.splitlines() if line]

    def kill_role(self, role):
        node, _, pidfile = self.processes[role]
        script = (
            "if test -r {p}; then pid=$(cat {p}); "
            "if test -r /proc/$pid/cmdline && tr '\\0' ' ' < /proc/$pid/cmdline | "
            "grep -q hcp-ringattn-rust; then kill -TERM $pid; fi; fi"
        ).format(p=shlex.quote(pidfile))
        subprocess.run(list(self.routes[node]["ssh_argv"]) + [script], check=True)
        self.event("process-killed", node=node, role=role)

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        try:
            if any(role == "coordinator" for role in self.processes):
                try:
                    self.fetch_trace()
                except Exception as exc:
                    self.event("trace-fetch-failed", error=str(exc))
            for role, (node, process, pidfile) in self.processes.items():
                if process.poll() is None:
                    try:
                        self.kill_role(role)
                    except Exception as exc:
                        self.event("process-kill-failed", role=role, error=str(exc))
            for role, (node, process, pidfile) in self.processes.items():
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                self.logs[role].close()
                subprocess.run(
                    list(self.routes[node]["ssh_argv"]) + ["rm", "-f", pidfile],
                    capture_output=True)
            subprocess.run(list(self.routes["white"]["ssh_argv"]) + [
                "rm", "-f", self.trace_remote], capture_output=True)
            self.event("stopped", processes={r: p.poll() is not None
                                            for r, (_, p, _) in self.processes.items()})
        finally:
            for log in self.logs.values():
                if not log.closed:
                    log.close()


def run_smoke(args):
    out = Path(args.out)
    results = {}
    for domains, port in ((1, 32110), (2, 32120)):
        stack = RingStack("c1-smoke-n%d" % domains, domains,
                          out / ("n%d" % domains), port)
        try:
            stack.start()
            result = stack.request(args.prompt, args.tokens, "n%d-reference" % domains)
            traces = stack.fetch_trace()
            result["traces"] = traces
            results["n%d" % domains] = result
        finally:
            stack.stop()
    text_equal = results["n1"]["text"] == results["n2"]["text"]
    summary = dict(schema="elastic-ring-smoke-v1", data_source="measured",
                   text_equal=text_equal, results=results)
    (out / "run.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(text_equal=text_equal,
                          n1_text=results["n1"]["text"],
                          n2_text=results["n2"]["text"],
                          n1_ms=results["n1"]["mac_roundtrip_ms"],
                          n2_ms=results["n2"]["mac_roundtrip_ms"]), indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--prompt", default=(
        "Elastic heterogeneous inference uses a fixed prompt and greedy decoding. "
        "Reply with a concise scheduling note."))
    args = parser.parse_args(argv)
    run_smoke(args)


if __name__ == "__main__":
    main()
