"""Interleaved independent/KV/ring comparison and measured-path failover."""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import threading
import time
from pathlib import Path

from experiments.bench.elastic import Controller, SshWorker, inventory_ssh
from experiments.bench.elastic_handoff import HandoffBench, write_json
from experiments.bench.elastic_ring import BINARY, LIB, MODEL, RingStack

PROMPT = ("Elastic heterogeneous inference uses a fixed prompt and greedy decoding. "
          "Reply with a concise scheduling note.")
ORDERS = (
    ("independent:white", "independent:laptop", "kv-handoff", "ring"),
    ("independent:laptop", "kv-handoff", "ring", "independent:white"),
    ("kv-handoff", "ring", "independent:white", "independent:laptop"),
)


def standalone_reference(out, prompt, tokens):
    route = inventory_ssh("white")
    args = [
        BINARY, "--infer-model-dir", MODEL, "--infer-prompt", prompt,
        "--infer-max-tokens", str(tokens), "--infer-temperature", "0.0",
        "--infer-num-domains", "1",
    ]
    command = "env LD_LIBRARY_PATH=%s HCP_TCH_DEVICE=cuda:0 %s" % (
        LIB, " ".join(shlex.quote(a) for a in args))
    result = subprocess.run(list(route["ssh_argv"]) + [command],
                            text=True, capture_output=True, check=True)
    log = result.stdout + result.stderr
    (out / "standalone-white.log").write_text(log)
    lines = [line for line in log.splitlines() if line.strip()]
    return lines[-1]


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "preregistration.json", dict(
        schema="elastic-dynamic-prereg-v1", prompt=PROMPT, output_tokens=args.tokens,
        repetitions=3, orders=ORDERS, metric="median Mac controller roundtrip ms",
        selection="minimum median; ties use preregistered arm order",
        arm_order=["independent:white", "independent:laptop", "kv-handoff", "ring"],
        fallback="failed selected independent arm retries the other independent device; fixed ring failure falls back to laptop independent",
        setup="model/process startup excluded from request roundtrips; no concurrent model execution",
    ))
    standalone_text = standalone_reference(out, PROMPT, args.tokens)
    workers = {}
    ring = None
    event_file = (out / "hf-events.jsonl").open("w")
    event_lock = threading.Lock()

    def sink(row):
        with event_lock:
            event_file.write(json.dumps(row, sort_keys=True) + "\n")
            event_file.flush()

    try:
        for spec in args.node:
            name, python, model_path, device = spec.split("=", 3)
            route = inventory_ssh(name)
            workers[name] = SshWorker(name, route["ssh_argv"], python, model_path,
                                      device, out / (name + ".stderr.log"), sink)
        bench = HandoffBench(workers, sink)
        ids = workers["white"].tokenize(PROMPT)
        ring = RingStack("c2-dynamic", 2, out / "ring", 32140)
        ring.start()
        measurements = {name: [] for name in
                        ("independent:white", "independent:laptop", "kv-handoff", "ring")}
        outputs = {name: [] for name in measurements}
        handoff_details = []
        for repetition, order in enumerate(ORDERS):
            for arm in order:
                if arm.startswith("independent:"):
                    device = arm.split(":", 1)[1]
                    started = bench.now()
                    result = bench.independent(
                        "rep%d-%s" % (repetition, device), ids, args.tokens, device)
                    elapsed = bench.now() - started
                    output = result["output_ids"]
                elif arm == "kv-handoff":
                    request_id = "rep%d-handoff" % repetition
                    started = bench.now()
                    package = bench.prefill_export(request_id, ids)
                    write_json(out / (request_id + "-manifest.json"), package["manifest"])
                    imported = bench.import_cache(request_id, package)
                    if imported["event"] != "imported":
                        raise RuntimeError("valid handoff import failed")
                    continuation = bench.decode_imported(
                        request_id, package["next_token"], args.tokens - 1)
                    elapsed = bench.now() - started
                    output = [package["next_token"]] + continuation["output_ids"]
                    handoff_details.append(dict(repetition=repetition,
                                                prefill_ms=package["prefill_ms"],
                                                export_ms=package["export_ms"],
                                                import_ms=imported["import_ms"],
                                                decode_ms=continuation["remote_service_ms"]))
                else:
                    result = ring.request(PROMPT, args.tokens,
                                          "rep%d-ring" % repetition)
                    elapsed = result["mac_roundtrip_ms"]
                    output = result["text"]
                measurements[arm].append(elapsed)
                outputs[arm].append(output)
        traces = ring.fetch_trace()
        medians = {arm: statistics.median(values) for arm, values in measurements.items()}
        selected = min(medians, key=lambda arm: (medians[arm],
                       ["independent:white", "independent:laptop", "kv-handoff", "ring"].index(arm)))
        choice = dict(selected=selected, metric="minimum preregistered median",
                      medians_ms=medians)

        # Exercise the selected arm at its real failure boundary and use the
        # preregistered independent fallback. All fault triggers are synthetic.
        if selected.startswith("independent:"):
            first = selected.split(":", 1)[1]
            second = "laptop" if first == "white" else "white"
            dynamic_events = (out / "dynamic-events.jsonl").open("w")
            controller = Controller(workers, 131072,
                                    lambda row: dynamic_events.write(
                                        json.dumps(row, sort_keys=True) + "\n"))
            fallback = controller.execute(dict(
                request_id="dynamic-selected", input_ids=ids,
                max_output_tokens=args.tokens), [first, second], crash_after_tokens=1)
            dynamic_events.close()
            for worker in workers.values():
                worker._event = bench.event
            fallback_output = fallback["output_ids"]
        elif selected == "kv-handoff":
            package = bench.prefill_export("dynamic-selected-handoff", ids)
            corrupt = dict(package)
            from experiments.bench.kv_wire import corrupt_payload
            corrupt["payloads"] = corrupt_payload(package["payloads"], "layer_000_key")
            rejected = bench.import_cache("dynamic-selected-handoff", corrupt)
            fallback_output = bench.independent(
                "dynamic-selected-fallback", ids, args.tokens, "laptop")["output_ids"]
            fallback = dict(status="finished", device="laptop",
                            rejected=rejected, output_ids=fallback_output)
        else:
            fallback = dict(status="deferred-to-fixed-ring-failure")
            fallback_output = None

        ring_failure = {}
        failure_result = {}

        def ring_call():
            try:
                failure_result.update(ring.request(PROMPT, args.tokens, "ring-injected-failure"))
            except Exception as exc:
                failure_result["error"] = "%s: %s" % (type(exc).__name__, exc)

        thread = threading.Thread(target=ring_call)
        thread.start()
        time.sleep(0.2)
        ring.kill_role("worker1")
        thread.join(timeout=300)
        if thread.is_alive():
            raise RuntimeError("ring failure request did not terminate")
        ring_failure["observed"] = failure_result
        live_device = next(name for name, worker in workers.items() if not worker.closed)
        ring_failure["fallback"] = bench.independent(
            "ring-failure-fallback", ids, args.tokens, live_device)
        if selected == "ring":
            fallback = ring_failure["fallback"]
            fallback_output = fallback["output_ids"]
        final_slots = {name: (0 if worker.closed else bench.cache_stats(name))
                       for name, worker in workers.items()}
        white_reference = outputs["independent:white"][0]
        laptop_reference = outputs["independent:laptop"][0]
        ring_text_equal = all(text == standalone_text for text in outputs["ring"])
        hf_equal = all(output == white_reference for output in
                       outputs["independent:white"] + outputs["independent:laptop"]
                       + outputs["kv-handoff"] + [fallback_output,
                                                  ring_failure["fallback"]["output_ids"]])
        passed = bool(ring_text_equal and hf_equal and
                      all(trace["reserved_bytes"] == trace["released_bytes"]
                          for trace in traces if trace["request_id"] <= 3)
                      and all(v == 0 for v in final_slots.values())
                      and all(v == 0 for v in bench.occupancy.values()))
        summary = dict(
            schema="elastic-dynamic-v1", data_source="measured",
            fault_source="synthetic-process-exit-at-real-executor",
            passed=passed, preregistration="preregistration.json",
            standalone_reference_text=standalone_text,
            ring_text_equal=ring_text_equal, hf_token_equal=hf_equal,
            measurements_ms=measurements, medians_ms=medians, outputs=outputs,
            dynamic_choice=choice, selected_fallback=fallback,
            ring_failure=ring_failure, handoff_details=handoff_details,
            ring_traces=traces, final_cache_slots=final_slots,
            occupancy_after=bench.occupancy.copy(),
            comparison_scope="same model/prompt/output budget; HF paths float32/eager, existing Rust paths use their own model backend; compare ring text to Rust standalone and HF token IDs to HF references",
        )
        write_json(out / "run.json", summary)
        return summary
    finally:
        if ring is not None:
            ring.stop()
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
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps(dict(passed=result["passed"], choice=result["dynamic_choice"],
                          ring_text_equal=result["ring_text_equal"],
                          hf_token_equal=result["hf_token_equal"],
                          medians_ms=result["medians_ms"]), indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
