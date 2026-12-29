"""Cross-host independent inference, contention, dedupe, and failover for 016.

The controller uses one Mac ``perf_counter`` timeline. Remote results contain
only durations from the remote host's own monotonic clock. No cross-host wall
clock subtraction is performed. Real execution uses inventory-provided SSH argv.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REMOTE_SOURCE = (
    Path(__file__).with_name("kv_wire.py").read_text()
    + Path(__file__).with_name("elastic_remote.py").read_text()
)
LOOKUP = os.path.expanduser(
    "~/.agents/skills/infrastructure-inventory/scripts/lookup.py")


def monotonic_ms():
    return time.perf_counter() * 1000


class RemoteFailure(RuntimeError):
    pass


class PermanentRejection(ValueError):
    pass


class SshWorker:
    """One exclusive remote resident process with line-delimited JSON stdio."""

    def __init__(self, name, ssh_argv, python, model_path, device, stderr_path,
                 event, clock=monotonic_ms, timeout_s=180):
        self.name = name
        self.model_path = model_path
        self.device = device
        self.clock = clock
        self.timeout_s = timeout_s
        self._event = event
        self._messages = queue.Queue()
        self._lock = threading.Lock()
        self._stderr = open(stderr_path, "w")
        argv = list(ssh_argv) + [
            python, "-u", "-c", shlex.quote(REMOTE_SOURCE),
            shlex.quote(model_path), shlex.quote(device),
        ]
        self._process = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._stderr, text=True, bufsize=1,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        ready = self._receive()
        if ready.get("event") != "ready":
            raise RemoteFailure("worker did not become ready: %r" % ready)
        self.ready = ready

    def _read(self):
        try:
            for line in self._process.stdout:
                self._messages.put(json.loads(line))
        except BaseException as exc:
            self._messages.put({"event": "transport_error", "message": str(exc)})
        finally:
            self._messages.put({"event": "eof", "returncode": self._process.poll()})

    def _receive(self):
        try:
            message = self._messages.get(timeout=self.timeout_s)
        except queue.Empty:
            raise RemoteFailure("remote response timeout") from None
        if message.get("event") in ("eof", "transport_error", "fatal"):
            raise RemoteFailure(json.dumps(message, sort_keys=True))
        if message.get("event") == "error":
            raise RemoteFailure(message.get("message", "remote error"))
        return message

    def _send(self, message):
        if self._process.poll() is not None:
            raise RemoteFailure("remote process already exited")
        self._process.stdin.write(json.dumps(message, sort_keys=True) + "\n")
        self._process.stdin.flush()

    def send(self, message):
        self._send(message)

    def receive(self):
        return self._receive()

    def tokenize(self, text):
        self._send({"op": "tokenize", "text": text})
        return self._receive()["input_ids"]

    def run(self, request, attempt_id, crash_after_tokens=0):
        """Caller must hold ``self._lock``; emits controller receive events."""
        message = {
            "op": "run", "attempt_id": attempt_id,
            "input_ids": request["input_ids"],
            "max_output_tokens": request["max_output_tokens"],
            "crash_after_tokens": crash_after_tokens,
        }
        self._send(message)
        self._event("send", request["request_id"], self.name, attempt_id)
        while True:
            result = self._receive()
            if result["event"] == "first":
                self._event("first-received", request["request_id"], self.name,
                            attempt_id, remote_ttft_ms=result["remote_ttft_ms"])
            elif result["event"] == "done":
                return result

    def close(self):
        try:
            if self._process.poll() is None:
                try:
                    self._send({"op": "quit"})
                    self._process.wait(timeout=10)
                except (RemoteFailure, subprocess.TimeoutExpired, BrokenPipeError):
                    self._process.kill()
                    self._process.wait(timeout=10)
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                pass
            self._process.stdout.close()
            self._stderr.close()

    @property
    def closed(self):
        return self._process.poll() is not None


def inventory_ssh(node):
    result = subprocess.run(
        ["python3", LOOKUP, node, "--from", "mac-local"],
        check=True, text=True, capture_output=True,
    )
    record = json.loads(result.stdout)
    if record.get("route_status") != "registered" or not record.get("ssh_argv"):
        raise RuntimeError("no registered source-specific SSH route for " + node)
    return record


class Controller:
    """Logical-request state machine; workers are exclusive and releasable."""

    def __init__(self, workers, max_position_embeddings, event_sink=None,
                 clock=monotonic_ms):
        self.workers = workers
        self.max_position_embeddings = max_position_embeddings
        self.clock = clock
        self._started = clock()
        self._event_sink = event_sink
        self._event_lock = threading.Lock()
        self._state = threading.Condition()
        self._active = set()
        self._completed = {}
        self.occupancy = {name: 0 for name in workers}
        self.events = []

    def elapsed_ms(self):
        return self.clock() - self._started

    def _event(self, kind, request_id, device=None, attempt_id=None, **fields):
        row = dict(event=kind, request_id=request_id,
                   controller_monotonic_ms=self.elapsed_ms())
        if device is not None:
            row["device"] = device
        if attempt_id is not None:
            row["attempt_id"] = attempt_id
        row.update(fields)
        with self._event_lock:
            self.events.append(row)
            if self._event_sink:
                self._event_sink(row)

    def _validate(self, request):
        ids = request["input_ids"]
        budget = request["max_output_tokens"]
        if (not ids or budget < 1 or len(ids) + budget > self.max_position_embeddings):
            raise PermanentRejection("permanently_infeasible: context/output budget")

    def execute(self, request, preferences, crash_after_tokens=0):
        request_id = request["request_id"]
        with self._state:
            while request_id in self._active:
                self._state.wait()
            if request_id in self._completed:
                cached = dict(self._completed[request_id])
                cached["deduplicated"] = True
                self._event("deduplicated", request_id,
                            original_attempt_id=cached["attempt_id"])
                return cached
            self._active.add(request_id)
        try:
            self._event("arrival", request_id)
            try:
                self._validate(request)
            except PermanentRejection as exc:
                result = dict(request_id=request_id, status="rejected",
                              reason=str(exc), deduplicated=False)
                self._event("rejected", request_id, reason=result["reason"])
                self._event("release", request_id, occupancy=self.occupancy.copy())
                with self._state:
                    self._completed[request_id] = result
                return result

            errors = []
            for attempt_index, device in enumerate(preferences, 1):
                worker = self.workers[device]
                attempt_id = "%s-a%d" % (request_id, attempt_index)
                with worker._lock:
                    self.occupancy[device] += 1
                    self._event("acquire", request_id, device, attempt_id,
                                occupancy=self.occupancy.copy())
                    try:
                        remote = worker.run(
                            request, attempt_id,
                            crash_after_tokens if attempt_index == 1 else 0,
                        )
                        result = dict(
                            request_id=request_id, attempt_id=attempt_id,
                            status="finished", device=device,
                            output_ids=remote["output_ids"],
                            remote_service_ms=remote["remote_service_ms"],
                            remote_decode_after_first_ms=
                                remote["remote_decode_after_first_ms"],
                            attempts=errors + [dict(attempt_id=attempt_id,
                                                   device=device, status="finished")],
                            deduplicated=False,
                        )
                        self._event("finish", request_id, device, attempt_id,
                                    remote_service_ms=remote["remote_service_ms"])
                        with self._state:
                            self._completed[request_id] = result
                        return result
                    except (RemoteFailure, BrokenPipeError) as exc:
                        failure = dict(attempt_id=attempt_id, device=device,
                                       status="failed", error=str(exc))
                        errors.append(failure)
                        self._event("failed", request_id, device, attempt_id,
                                    error=str(exc), retry_available=
                                    attempt_index < len(preferences))
                    finally:
                        self.occupancy[device] -= 1
                        self._event("release", request_id, device, attempt_id,
                                    occupancy=self.occupancy.copy())
            raise RemoteFailure("all attempts failed: %r" % errors)
        finally:
            with self._state:
                self._active.discard(request_id)
                self._state.notify_all()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run_real(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    event_file = (out / "events.jsonl").open("w")
    event_lock = threading.Lock()

    def sink(row):
        with event_lock:
            event_file.write(json.dumps(row, sort_keys=True) + "\n")
            event_file.flush()

    workers = {}
    inventory = {}
    try:
        for spec in args.node:
            name, python, model_path, device = spec.split("=", 3)
            inventory[name] = inventory_ssh(name)
            workers[name] = SshWorker(
                name, inventory[name]["ssh_argv"], python, model_path, device,
                out / (name + ".stderr.log"), sink)
        reference_worker = workers[args.reference]
        input_ids = reference_worker.tokenize(args.prompt)
        contexts = {w.ready["max_position_embeddings"] for w in workers.values()}
        if len(contexts) != 1:
            raise RuntimeError("model context differs across workers")
        controller = Controller(workers, contexts.pop(), sink)
        for worker in workers.values():
            worker._event = controller._event
        request_base = dict(input_ids=input_ids, max_output_tokens=args.tokens)

        def request(name):
            return dict(request_base, request_id=name)

        write_json(out / "fixed-input.json", dict(
            prompt=args.prompt, input_ids=input_ids, max_output_tokens=args.tokens,
            dtype="float32", decoding="greedy", model="Qwen/Qwen2-0.5B",
        ))
        results = {}
        # One trace: parallel independent execution plus same-device contention.
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                "reference": pool.submit(controller.execute, request("reference"),
                                         [args.reference]),
                "independent": pool.submit(controller.execute, request("independent"),
                                           [args.other]),
                "contended": pool.submit(controller.execute, request("contended"),
                                         [args.reference]),
                "permanent": pool.submit(controller.execute, dict(
                    request_id="permanent", input_ids=input_ids,
                    max_output_tokens=controller.max_position_embeddings + 1,
                ), [args.reference]),
            }
            for name, future in futures.items():
                results[name] = future.result()
        results["reuse"] = controller.execute(request("reuse"), [args.reference])
        results["failover"] = controller.execute(
            request("failover"), [args.reference, args.other],
            crash_after_tokens=1,
        )
        results["duplicate"] = controller.execute(
            request("failover"), [args.reference, args.other])

        reference_ids = results["reference"]["output_ids"]
        comparisons = {
            name: dict(equal=(row["output_ids"] == reference_ids),
                       mismatches=[i for i, (a, b) in enumerate(
                           zip(row["output_ids"], reference_ids)) if a != b])
            for name, row in results.items() if row["status"] == "finished"
        }
        failed = [e for e in controller.events if e["event"] == "failed"]
        finished_attempts = [e for e in controller.events if e["event"] == "finish"]
        summary = dict(
            schema="elastic-independent-v1", data_source="measured",
            fault_source="synthetic-fault-at-real-executor",
            reference_request="reference", reference_output_ids=reference_ids,
            results=results, output_comparisons=comparisons,
            failed_attempts=failed, finished_attempt_count=len(finished_attempts),
            occupancy_after=controller.occupancy.copy(),
            logical_dedupe=(results["duplicate"].get("deduplicated") is True and
                            results["duplicate"]["attempt_id"] ==
                            results["failover"]["attempt_id"]),
            inventory={name: dict(node_id=r["node_id"], source_node=r["source_node"],
                                  route_status=r["route_status"], ssh=r["ssh"])
                       for name, r in inventory.items()},
            worker_ready={name: w.ready for name, w in workers.items()},
            timing_rule="controller receive/send times use Mac perf_counter; remote fields are remote-only durations",
        )
        summary["passed"] = bool(
            all(c["equal"] for c in comparisons.values()) and failed and
            results["failover"]["device"] == args.other and
            summary["logical_dedupe"] and
            all(v == 0 for v in controller.occupancy.values()) and
            results["permanent"]["status"] == "rejected"
        )
        write_json(out / "run.json", summary)
        return summary
    finally:
        closed = {}
        for name, worker in workers.items():
            worker.close()
            closed[name] = worker.closed
        write_json(out / "worker-close.json", closed)
        event_file.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--node", action="append", required=True,
                        help="NAME=PYTHON=MODEL_PATH=DEVICE; repeat for two nodes")
    parser.add_argument("--reference", default="white")
    parser.add_argument("--other", default="laptop")
    parser.add_argument("--prompt", default=(
        "Elastic heterogeneous inference uses a fixed prompt and greedy decoding. "
        "Reply with a concise scheduling note."))
    parser.add_argument("--tokens", type=int, default=12)
    args = parser.parse_args(argv)
    summary = run_real(args)
    print(json.dumps(dict(passed=summary["passed"], out=args.out,
                          output_comparisons=summary["output_comparisons"],
                          occupancy_after=summary["occupancy_after"]), indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
