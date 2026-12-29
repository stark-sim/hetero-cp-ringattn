"""016 B: real prefill/KV export, SSH transfer, import, and continuation."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from experiments.bench.elastic import SshWorker, inventory_ssh, monotonic_ms
from experiments.bench.kv_wire import corrupt_payload


class HandoffBench:
    def __init__(self, workers, sink):
        self.workers = workers
        self.sink = sink
        self.started = monotonic_ms()
        self.events = []
        self.occupancy = {name: 0 for name in workers}
        self._event_lock = threading.Lock()
        for worker in workers.values():
            worker._event = self.event

    def now(self):
        return monotonic_ms() - self.started

    def event(self, kind, request_id, device=None, attempt_id=None, **fields):
        row = dict(event=kind, request_id=request_id, controller_monotonic_ms=self.now())
        if device is not None:
            row["device"] = device
        if attempt_id is not None:
            row["attempt_id"] = attempt_id
        row.update(fields)
        with self._event_lock:
            self.events.append(row)
            self.sink(row)

    def independent(self, request_id, ids, count, device):
        worker = self.workers[device]
        request = dict(request_id=request_id, input_ids=ids, max_output_tokens=count)
        with worker._lock:
            self.occupancy[device] += 1
            self.event("arrival", request_id, device, request_id + "-a1")
            try:
                result = worker.run(request, request_id + "-a1")
                self.event("finish", request_id, device, request_id + "-a1",
                           remote_service_ms=result["remote_service_ms"])
                return result
            finally:
                self.occupancy[device] -= 1
                self.event("release", request_id, device, request_id + "-a1",
                           occupancy=self.occupancy.copy())

    def prefill_export(self, request_id, ids, device="white"):
        worker = self.workers[device]
        with worker._lock:
            self.occupancy[device] += 1
            self.event("prefill-export-send", request_id, device, request_id,
                       prompt_tokens=len(ids))
            send_started = self.now()
            worker.send(dict(op="prefill_export", cache_id=request_id, input_ids=ids))
            try:
                while True:
                    message = worker.receive()
                    kind = message["event"]
                    if kind == "cache_ready":
                        self.event("cache-ready-received", request_id, device, request_id,
                                   prefill_ms=message["prefill_ms"],
                                   export_ms=message["export_ms"],
                                   tensor_bytes=message["tensor_bytes"],
                                   encoded_bytes=message["encoded_bytes"])
                    elif kind == "cache":
                        self.event("cache-received", request_id, device, request_id,
                                   mac_export_receive_ms=self.now() - next(
                                       e["controller_monotonic_ms"] for e in self.events
                                       if e["event"] == "cache-ready-received"
                                       and e["request_id"] == request_id))
                        return dict(message, mac_prefill_export_roundtrip_ms=
                                    self.now() - send_started)
            finally:
                self.occupancy[device] -= 1
                self.event("release", request_id, device, request_id,
                           occupancy=self.occupancy.copy())

    def import_cache(self, request_id, package, device="laptop"):
        worker = self.workers[device]
        with worker._lock:
            self.occupancy[device] += 1
            message = dict(op="import_cache", cache_id=request_id,
                           manifest=package["manifest"], payloads=package["payloads"])
            started = self.now()
            self.event("import-send-begin", request_id, device, request_id,
                       tensor_bytes=package["manifest"]["tensor_bytes"])
            try:
                worker.send(message)
                send_finished = self.now()
                self.event("import-send-finish", request_id, device, request_id,
                           mac_import_send_ms=send_finished - started)
                while True:
                    result = worker.receive()
                    if result["event"] == "import_started":
                        self.event("import-started-received", request_id, device, request_id)
                    elif result["event"] in ("imported", "import_rejected"):
                        result["mac_import_roundtrip_ms"] = self.now() - started
                        self.event(result["event"], request_id, device, request_id,
                                   **{k: v for k, v in result.items()
                                      if k not in ("event", "cache_id")})
                        return result
            finally:
                self.occupancy[device] -= 1
                self.event("release", request_id, device, request_id,
                           occupancy=self.occupancy.copy())

    def decode_imported(self, request_id, next_token, count, device="laptop"):
        worker = self.workers[device]
        with worker._lock:
            self.occupancy[device] += 1
            attempt_id = request_id + "-decode"
            worker.send(dict(op="decode_imported", cache_id=request_id,
                             attempt_id=attempt_id, last_token=next_token,
                             max_output_tokens=count))
            self.event("send", request_id, device, attempt_id,
                       input_tokens=1, prompt_recomputed=False)
            started = self.now()
            try:
                while True:
                    result = worker.receive()
                    if result["event"] == "first":
                        self.event("first-received", request_id, device, attempt_id,
                                   **{k: v for k, v in result.items()
                                      if k not in ("event", "attempt_id")})
                    elif result["event"] == "done":
                        self.event("finish", request_id, device, attempt_id,
                                   **{k: v for k, v in result.items()
                                      if k not in ("event", "attempt_id", "output_ids")})
                        result["mac_decode_roundtrip_ms"] = self.now() - started
                        return result
            finally:
                self.occupancy[device] -= 1
                self.event("release", request_id, device, attempt_id,
                           occupancy=self.occupancy.copy())

    def cache_stats(self, device):
        worker = self.workers[device]
        worker.send(dict(op="cache_stats"))
        return worker.receive()["cache_slots"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    event_file = (out / "events.jsonl").open("w")
    lock = threading.Lock()

    def sink(row):
        with lock:
            event_file.write(json.dumps(row, sort_keys=True) + "\n")
            event_file.flush()

    workers = {}
    try:
        for spec in args.node:
            name, python, model_path, device = spec.split("=", 3)
            route = inventory_ssh(name)
            workers[name] = SshWorker(name, route["ssh_argv"], python, model_path,
                                      device, out / (name + ".stderr.log"), sink)
        bench = HandoffBench(workers, sink)
        ids = workers["white"].tokenize(args.prompt)
        write_json(out / "fixed-input.json", dict(
            model="Qwen/Qwen2-0.5B", dtype="float32", decoding="greedy",
            prompt=args.prompt, input_ids=ids, max_output_tokens=args.tokens))
        white_reference = bench.independent("white-reference", ids, args.tokens, "white")
        laptop_reference = bench.independent("laptop-reference", ids, args.tokens, "laptop")
        handoff_started = bench.now()
        package = bench.prefill_export("handoff", ids)
        write_json(out / "cache-package.json", package)
        write_json(out / "cache-manifest.json", package["manifest"])
        imported = bench.import_cache("handoff", package)
        if imported["event"] != "imported":
            raise RuntimeError("valid cache import rejected")
        continuation = bench.decode_imported(
            "handoff", package["next_token"], args.tokens - 1)
        handoff_ms = bench.now() - handoff_started
        handoff_ids = [package["next_token"]] + continuation["output_ids"]

        corrupt = dict(package)
        corrupt["payloads"] = corrupt_payload(package["payloads"], "layer_000_key")
        rejected = bench.import_cache("corrupt-handoff", corrupt)
        reused_import = bench.import_cache("handoff-reuse", package)
        if reused_import["event"] != "imported":
            raise RuntimeError("post-corruption valid import rejected")
        reused_decode = bench.decode_imported(
            "handoff-reuse", package["next_token"], args.tokens - 1)
        reused_ids = [package["next_token"]] + reused_decode["output_ids"]
        final_slots = {name: bench.cache_stats(name) for name in workers}

        def comparison(output):
            return dict(
                white_reference_equal=output == white_reference["output_ids"],
                laptop_reference_equal=output == laptop_reference["output_ids"],
                white_mismatches=[i for i, (a, b) in enumerate(
                    zip(output, white_reference["output_ids"])) if a != b],
                laptop_mismatches=[i for i, (a, b) in enumerate(
                    zip(output, laptop_reference["output_ids"])) if a != b],
            )

        outputs = dict(
            white_reference=white_reference["output_ids"],
            laptop_reference=laptop_reference["output_ids"],
            handoff=handoff_ids, handoff_reuse=reused_ids,
        )
        protocol_passed = bool(
            rejected["event"] == "import_rejected" and rejected["cache_slots"] == 0
            and imported["cache_seq_len"] == len(ids)
            and continuation["input_tokens"] == 1
            and continuation["prompt_recomputed"] is False
            and continuation["cache_slots_after"] == 0
            and reused_decode["cache_slots_after"] == 0
            and all(v == 0 for v in final_slots.values())
            and all(v == 0 for v in bench.occupancy.values())
        )
        result = dict(
            schema="elastic-kv-handoff-v1", data_source="measured",
            transport="SSH JSON stdio with base64 raw float32 tensors; not ring/HCP",
            passed=protocol_passed, outputs=outputs,
            output_comparisons=dict(
                references=comparison(white_reference["output_ids"]),
                handoff=comparison(handoff_ids), handoff_reuse=comparison(reused_ids)),
            handoff=dict(
                next_token=package["next_token"], prompt_tokens=len(ids),
                tensor_bytes=package["manifest"]["tensor_bytes"],
                encoded_bytes=sum(len(v) for v in package["payloads"].values()),
                white_prefill_ms=package["prefill_ms"],
                white_export_ms=package["export_ms"],
                mac_prefill_export_roundtrip_ms=package["mac_prefill_export_roundtrip_ms"],
                mac_export_receive_ms=next(
                    e["mac_export_receive_ms"] for e in bench.events
                    if e["event"] == "cache-received"),
                laptop_import=imported,
                laptop_decode={k: v for k, v in continuation.items() if k != "output_ids"},
                mac_handoff_total_ms=handoff_ms,
                reuse=dict(imported=reused_import,
                           decode={k: v for k, v in reused_decode.items()
                                   if k != "output_ids"}),
            ),
            independent=dict(
                white={k: v for k, v in white_reference.items() if k != "output_ids"},
                laptop={k: v for k, v in laptop_reference.items() if k != "output_ids"}),
            corruption=rejected, final_cache_slots=final_slots,
            occupancy_after=bench.occupancy.copy(),
            timing_rule="Mac durations use controller perf_counter; prefill/export/import/decode fields use only their remote host's perf_counter",
            bandwidth_rule="tensor and base64 bytes divided by Mac application receive/send windows; includes JSON/SSH processing, not NIC line rate",
        )
        write_json(out / "run.json", result)
        write_json(out / "outputs.json", dict(outputs=outputs,
                                             comparisons=result["output_comparisons"]))
        return result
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
    parser.add_argument("--node", action="append", required=True)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--prompt", default=(
        "Elastic heterogeneous inference uses a fixed prompt and greedy decoding. "
        "Reply with a concise scheduling note."))
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps(dict(passed=result["passed"], out=args.out,
                          comparisons=result["output_comparisons"],
                          handoff={k: v for k, v in result["handoff"].items()
                                   if k not in ("laptop_import", "laptop_decode", "reuse")},
                          final_cache_slots=result["final_cache_slots"]), indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
