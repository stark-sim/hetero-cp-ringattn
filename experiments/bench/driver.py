"""Trace-driven HTTP mixed-workload driver (FR-502).

Reads a ``trace_gen`` trace and drives ``POST {base_url}/v1/completions``
requests concurrently, following each request's ``arrival_ms`` offset from the
first arrival.  Pure Python 3.9 stdlib only.

Artifacts written to ``out_dir``:

* ``responses.jsonl`` -- one record per planned request in schedule order:
  ``trace_request_id``, ``arrival_ms``, ``send_at_ms``, ``coord_request_id``,
  ``http_code``, ``wall_ms``, ``usage``, ``finish_reason``, ``driver_error``.
  Requests never dispatched before ``--max-wall-s`` carry
  ``driver_error="not_sent"``.
* ``request_map.jsonl`` -- ``{"trace_request_id", "coord_request_id"}`` rows
  for every response whose ``id`` parsed as ``hcp-completion-<N>``; consumed by
  ``experiments.bench.runtime`` via ``--map``.
* ``drive_summary.json`` -- planned/dispatched/not_sent/error counts.

``--dry-run`` only writes ``plan.json`` and prints the schedule; it neither
reads prompt files nor touches the network.

A rejected completion (HTTP 200 with ``finish_reason == "error"`` or
``choices[0].text`` starting with ``[error:``) is recorded as a driver
failure in ``driver_error`` but its coordinator id is still mapped; the
authoritative request outcome remains the coordinator trace.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

_COORD_ID_PREFIX = "hcp-completion-"


def _require_int(rec: Dict[str, Any], key: str) -> int:
    val = rec.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer, got {val!r}")
    return val


def plan_schedule(trace_records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Stable-sort trace records by arrival_ms and add relative ``send_at_ms``.

    ``send_at_ms`` is measured from the earliest arrival (which becomes 0).
    Negative or non-integer arrivals raise ``ValueError``.
    """
    items: List[Dict[str, Any]] = []
    for rec in trace_records:
        if not isinstance(rec, dict):
            raise ValueError("trace record must be a JSON object")
        rid = rec.get("request_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(
                f"trace request_id must be a non-empty string, got {rid!r}"
            )
        arrival_ms = _require_int(rec, "arrival_ms")
        if arrival_ms < 0:
            raise ValueError(
                f"arrival_ms must be >= 0, got {arrival_ms} for {rid}"
            )
        prompt_tokens = _require_int(rec, "prompt_tokens")
        max_output_tokens = _require_int(rec, "max_output_tokens")
        if prompt_tokens < 1:
            raise ValueError(
                f"prompt_tokens must be >= 1, got {prompt_tokens} for {rid}"
            )
        if max_output_tokens < 1:
            raise ValueError(
                f"max_output_tokens must be >= 1, got {max_output_tokens} for {rid}"
            )
        items.append(
            {
                "trace_request_id": rid,
                "arrival_ms": arrival_ms,
                "prompt_tokens": prompt_tokens,
                "max_output_tokens": max_output_tokens,
                "kind": rec.get("kind"),
            }
        )
    items.sort(key=lambda item: item["arrival_ms"])
    if items:
        first_arrival = items[0]["arrival_ms"]
        for item in items:
            item["send_at_ms"] = item["arrival_ms"] - first_arrival
    return items


def load_prompts(
    trace_records: Sequence[Dict[str, Any]],
    prompt_dir: str,
    prefix: str = "prompt_",
) -> Dict[int, str]:
    """Read ``<prefix><prompt_tokens>.txt`` for every token count in the trace.

    Fails closed: any missing prompt file raises ``ValueError`` listing all
    missing paths before any request is sent.
    """
    token_counts = sorted(
        {_require_int(rec, "prompt_tokens") for rec in trace_records}
    )
    prompts: Dict[int, str] = {}
    missing: List[str] = []
    for n in token_counts:
        path = os.path.join(prompt_dir, f"{prefix}{n}.txt")
        if not os.path.isfile(path):
            missing.append(path)
            continue
        with open(path, "r", encoding="utf-8") as fh:
            prompts[n] = fh.read()
    if missing:
        raise ValueError("missing prompt file(s): " + ", ".join(missing))
    return prompts


def parse_coord_request_id(response_obj: Any) -> Optional[int]:
    """Parse ``id == "hcp-completion-<N>"`` into positive int N, else None."""
    if not isinstance(response_obj, dict):
        return None
    rid = response_obj.get("id")
    if not isinstance(rid, str) or not rid.startswith(_COORD_ID_PREFIX):
        return None
    suffix = rid[len(_COORD_ID_PREFIX):]
    if not suffix.isascii() or not suffix.isdigit():
        return None
    value = int(suffix)
    if value <= 0:
        return None
    return value


def _make_response(
    item: Dict[str, Any],
    coord_request_id: Optional[int],
    http_code: Optional[int],
    wall_ms: Optional[float],
    usage: Optional[Dict[str, Any]],
    finish_reason: Optional[str],
    driver_error: Optional[str],
) -> Dict[str, Any]:
    return {
        "trace_request_id": item["trace_request_id"],
        "arrival_ms": item["arrival_ms"],
        "send_at_ms": item["send_at_ms"],
        "coord_request_id": coord_request_id,
        "http_code": http_code,
        "wall_ms": wall_ms,
        "usage": usage,
        "finish_reason": finish_reason,
        "driver_error": driver_error,
    }


def _perform_request(
    item: Dict[str, Any],
    url: str,
    prompt_text: str,
    timeout_s: float,
    sent_at: float,
) -> Dict[str, Any]:
    payload = json.dumps(
        {
            "prompt": prompt_text,
            "max_tokens": item["max_output_tokens"],
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    http_code: Optional[int] = None
    response_obj: Optional[Any] = None
    driver_error: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            http_code = int(status) if status is not None else None
            raw = resp.read().decode("utf-8", errors="replace")
        try:
            response_obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            driver_error = f"invalid_json: {exc}"
    except urllib.error.HTTPError as exc:
        http_code = int(exc.code)
        driver_error = f"http_error: {exc.code}"
    except Exception as exc:
        driver_error = f"{type(exc).__name__}: {exc}"

    wall_ms = round((time.monotonic() - sent_at) * 1000.0, 3)

    coord_id: Optional[int] = None
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    text: Optional[str] = None
    if isinstance(response_obj, dict):
        coord_id = parse_coord_request_id(response_obj)
        usage_val = response_obj.get("usage")
        if isinstance(usage_val, dict):
            usage = usage_val
        choices = response_obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
            text = choices[0].get("text")

    if driver_error is None and http_code is not None and http_code != 200:
        driver_error = f"http_status_{http_code}"
    if driver_error is None and finish_reason == "error":
        if isinstance(text, str) and text:
            driver_error = f"finish_reason=error: {text[:200]}"
        else:
            driver_error = "finish_reason=error"
    if (
        driver_error is None
        and isinstance(text, str)
        and text.startswith("[error:")
    ):
        driver_error = f"error_text: {text[:200]}"

    return _make_response(
        item, coord_id, http_code, wall_ms, usage, finish_reason, driver_error
    )


def _write_jsonl(path: str, records: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")


def run_drive(
    trace_records: Sequence[Dict[str, Any]],
    base_url: str,
    prompt_dir: str,
    out_dir: str,
    *,
    timeout_s: float = 600.0,
    max_wall_s: float = 900.0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Drive ``trace_records`` against ``base_url``; returns a summary dict."""
    plan = plan_schedule(trace_records)

    if dry_run:
        os.makedirs(out_dir, exist_ok=True)
        plan_path = os.path.join(out_dir, "plan.json")
        with open(plan_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(plan, fh, sort_keys=True, indent=2)
            fh.write("\n")
        for item in plan:
            print(
                "DRY-RUN {trace_request_id} arrival_ms={arrival_ms} "
                "send_at_ms={send_at_ms} prompt_tokens={prompt_tokens} "
                "max_output_tokens={max_output_tokens}".format(**item)
            )
        print(
            f"dry-run: {len(plan)} planned request(s); wrote plan: {plan_path}"
        )
        return {
            "planned": len(plan),
            "dispatched": 0,
            "not_sent": 0,
            "coord_ids_parsed": 0,
            "driver_errors": 0,
            "dry_run": True,
        }

    prompts = load_prompts(trace_records, prompt_dir)
    os.makedirs(out_dir, exist_ok=True)
    url = base_url.rstrip("/") + "/v1/completions"
    results: List[Optional[Dict[str, Any]]] = [None] * len(plan)
    threads: List[threading.Thread] = []
    start = time.monotonic()

    def _worker(idx: int, item: Dict[str, Any], sent_at: float) -> None:
        try:
            results[idx] = _perform_request(
                item,
                url,
                prompts[item["prompt_tokens"]],
                timeout_s,
                sent_at,
            )
        except Exception as exc:  # defensive: one request never kills the run
            now = time.monotonic()
            results[idx] = _make_response(
                item,
                None,
                None,
                round((now - sent_at) * 1000.0, 3),
                None,
                None,
                f"driver_exception: {type(exc).__name__}: {exc}",
            )

    wall_limit_ms = max_wall_s * 1000.0
    for idx, item in enumerate(plan):
        if item["send_at_ms"] > wall_limit_ms:
            results[idx] = _make_response(
                item, None, None, None, None, None, "not_sent"
            )
            continue
        wait_s = item["send_at_ms"] / 1000.0 - (time.monotonic() - start)
        if wait_s > 0:
            time.sleep(wait_s)
        now = time.monotonic()
        if now - start > max_wall_s:
            results[idx] = _make_response(
                item, None, None, None, None, None, "not_sent"
            )
            continue
        thread = threading.Thread(
            target=_worker,
            args=(idx, item, now),
            name=f"drive-{item['trace_request_id']}",
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    responses: List[Dict[str, Any]] = []
    for rec in results:
        if rec is not None:
            responses.append(rec)

    dispatched = 0
    not_sent = 0
    mapped = 0
    driver_errors = 0
    for rec in responses:
        if rec["driver_error"] == "not_sent":
            not_sent += 1
            continue
        dispatched += 1
        if rec["coord_request_id"] is not None:
            mapped += 1
        if rec["driver_error"]:
            driver_errors += 1

    responses_path = os.path.join(out_dir, "responses.jsonl")
    _write_jsonl(responses_path, responses)
    map_path = os.path.join(out_dir, "request_map.jsonl")
    _write_jsonl(
        map_path,
        [
            {
                "trace_request_id": rec["trace_request_id"],
                "coord_request_id": rec["coord_request_id"],
            }
            for rec in responses
            if rec["coord_request_id"] is not None
        ],
    )
    summary = {
        "planned": len(plan),
        "dispatched": dispatched,
        "not_sent": not_sent,
        "coord_ids_parsed": mapped,
        "driver_errors": driver_errors,
        "dry_run": False,
    }
    summary_path = os.path.join(out_dir, "drive_summary.json")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, sort_keys=True, indent=2)
        fh.write("\n")
    print(
        f"drive: planned {len(plan)} dispatched {dispatched} "
        f"not_sent {not_sent} driver_errors {driver_errors} coord_ids {mapped}"
    )
    print(f"wrote responses: {responses_path}")
    print(f"wrote request map: {map_path}")
    return summary
