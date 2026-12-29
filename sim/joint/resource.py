"""``hcp-resource-view-v0`` dynamic resource view for 015 (FR-1501).

Builds the scheduler's view of the heterogeneous pool from artifacts that
already exist -- nothing is invented:

* 013 ``hcp-device-profile-v0`` (``reports/013-capacity-calibration/raw/
  device_profile.json``): backend, memory, per-model geometry and measured raw
  capacity;
* 013 ``hcp-link-profile-v0``: directional RTT/bandwidth (ssh-pipe, lower
  bound where wall time includes ssh setup);
* optionally 013 ``capacity_ledger.json`` rows (raw/budget/workspace provenance)
  and the 2026-12-28 ``hcp-network-recheck-v0`` raw (iperf3 directional
  samples for direct / tailscale paths);
* optionally the E7 ``e7-calibration-v0`` dict for per-device speed profiles.

Weak links are kept as *sample lists* (median/min/max derived on demand), never
collapsed to a single optimistic point.  External/rented nodes (Thor 128GB,
RTX 4080S...) can only be registered as ``profile_pending`` entries with no
capacity or speed claims.

Occupancy accounting (commit / release / snapshot) is pure bookkeeping:
feasibility judgement belongs to ``candidates``/``cost`` (FR-1502+).
"""

from __future__ import annotations

from copy import copy
import json
import os
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from experiments.bench.capacity import DEFAULT_RESERVE_MB
from sim.joint import RESOURCE_VIEW_SCHEMA_VERSION
from sim.joint.schema import JointSchemaError, canonical_json

BACKENDS = ("cuda", "hip", "mps", "cpu")

_KB_PER_S_TO_BYTES_PER_S = 1000.0
_MBIT_S_TO_BYTES_PER_S = 125_000.0  # 1 Mbit/s = 10^6 bit/s = 125_000 B/s

_MODEL_GEOM_KEYS = (
    "bytes_per_token_all_layers",
    "bytes_per_token_per_layer",
    "layers",
    "kv_heads",
    "head_dim",
    "max_position_embeddings",
    "weights_mib",
    "weights_fit",
)


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class DevicePool:
    """Scheduler-facing view of devices, links and occupancy (stdlib only)."""

    def __init__(self, reserve_mb: int = DEFAULT_RESERVE_MB) -> None:
        if isinstance(reserve_mb, bool) or not isinstance(reserve_mb, int) or reserve_mb < 0:
            raise JointSchemaError("reserve_mb must be an integer >= 0")
        self.reserve_mb = int(reserve_mb)
        self._devices: Dict[str, Dict[str, Any]] = {}
        self._ledger: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._links: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._pending: Dict[str, str] = {}
        self._speed: Dict[str, Dict[str, Any]] = {}
        self._occupancy: Dict[str, Dict[str, float]] = {}
        self._revision = 0

    # ------------------------------------------------------------------
    # construction from 013 artifacts
    # ------------------------------------------------------------------

    @classmethod
    def from_profile(
        cls,
        device_profile: Dict[str, Any],
        link_profile: Optional[Dict[str, Any]] = None,
        capacity_ledger: Optional[Dict[str, Any]] = None,
        recheck: Optional[Dict[str, Any]] = None,
        reserve_mb: int = DEFAULT_RESERVE_MB,
    ) -> "DevicePool":
        pool = cls(reserve_mb=reserve_mb)
        pool.ingest_device_profile(device_profile)
        if link_profile is not None:
            pool.ingest_link_profile(link_profile)
        if capacity_ledger is not None:
            pool.ingest_capacity_ledger(capacity_ledger)
        if recheck is not None:
            pool.ingest_recheck(recheck)
        return pool

    def ingest_device_profile(self, device_profile: Dict[str, Any]) -> None:
        if not isinstance(device_profile, dict):
            raise JointSchemaError("device profile must be a JSON object")
        schema = device_profile.get("schema")
        if schema != "hcp-device-profile-v0":
            raise JointSchemaError(
                "unsupported device profile schema %r" % (schema,)
            )
        for entry in device_profile.get("devices") or []:
            if not isinstance(entry, dict):
                raise JointSchemaError("device entry must be an object")
            host = entry.get("host")
            if not isinstance(host, str) or not host:
                raise JointSchemaError("device entry requires a non-empty host")
            backend = entry.get("backend")
            if backend not in BACKENDS:
                raise JointSchemaError(
                    "device %r has unknown backend %r" % (host, backend)
                )
            if host in self._devices:
                raise JointSchemaError("duplicate device %r in profile" % host)
            models: Dict[str, Dict[str, Any]] = {}
            for model_key, geom in (entry.get("models") or {}).items():
                if not isinstance(geom, dict):
                    raise JointSchemaError(
                        "device %r model %r geometry must be an object"
                        % (host, model_key)
                    )
                info: Dict[str, Any] = {}
                for key in _MODEL_GEOM_KEYS:
                    info[key] = geom.get(key)
                if not isinstance(info["bytes_per_token_all_layers"], int) or info[
                    "bytes_per_token_all_layers"
                ] <= 0:
                    raise JointSchemaError(
                        "device %r model %r missing bytes_per_token_all_layers"
                        % (host, model_key)
                    )
                models[model_key] = info
            self._devices[host] = {
                "device_id": host,
                "backend": backend,
                "raw_capacity_rule": entry.get("raw_capacity_rule") or "",
                "memory_total_mib": entry.get("memory_total_mib"),
                "memory_used_mib": entry.get("memory_used_mib"),
                "memory_free_mib": entry.get("memory_free_mib"),
                "system_ram_mib": entry.get("system_ram_mib"),
                "measured_raw_mib": dict(entry.get("measured_raw_mib") or {}),
                "models": models,
                "notes": entry.get("notes") or "",
            }
        self._revision += 1

    def ingest_capacity_ledger(self, capacity_ledger: Dict[str, Any]) -> None:
        if not isinstance(capacity_ledger, dict):
            raise JointSchemaError("capacity ledger must be a JSON object")
        rows = capacity_ledger.get("ledger")
        if not isinstance(rows, list):
            raise JointSchemaError("capacity ledger requires a 'ledger' list")
        for row in rows:
            if not isinstance(row, dict):
                raise JointSchemaError("ledger row must be an object")
            host = row.get("host")
            model_key = row.get("model_key")
            if not isinstance(host, str) or not isinstance(model_key, str):
                raise JointSchemaError("ledger row requires host and model_key")
            self._ledger[(host, model_key)] = {
                "raw_capacity_mib": row.get("raw_capacity_mib"),
                "raw_source": row.get("raw_source"),
                "workspace_mib": row.get("workspace_mib"),
                "kv_budget_mib": row.get("kv_budget_mib"),
                "binding_wall": row.get("binding_wall"),
                "ledger_prompt_ceiling_tokens": row.get(
                    "ledger_prompt_ceiling_tokens"
                ),
                "model_context_limit": row.get("model_context_limit"),
                "kind": row.get("kind"),
            }
        self._revision += 1

    def ingest_link_profile(self, link_profile: Dict[str, Any]) -> None:
        if not isinstance(link_profile, dict):
            raise JointSchemaError("link profile must be a JSON object")
        schema = link_profile.get("schema")
        if schema != "hcp-link-profile-v0":
            raise JointSchemaError("unsupported link profile schema %r" % (schema,))
        for pair in link_profile.get("pairs") or []:
            a, b = pair.get("a"), pair.get("b")
            if not isinstance(a, str) or not isinstance(b, str) or a == b:
                raise JointSchemaError("link pair needs two distinct endpoints")
            bw = pair.get("bandwidth") or {}
            rtt = pair.get("rtt") or {}
            for direction, key in (("a_to_b", (a, b)), ("b_to_a", (b, a))):
                sample = bw.get(direction)
                if isinstance(sample, dict) and sample.get("kb_per_s") is not None:
                    self._add_link_sample(
                        key[0],
                        key[1],
                        {
                            "bytes_per_s": float(sample["kb_per_s"])
                            * _KB_PER_S_TO_BYTES_PER_S,
                            "path": "013_profile",
                            "method": str(sample.get("method") or bw.get("method") or "ssh-pipe"),
                            "ok": bool(sample.get("ok", True)),
                        },
                    )
            result = rtt.get("result") or {}
            src, dst = rtt.get("from"), rtt.get("to")
            if isinstance(src, str) and isinstance(dst, str) and result.get("avg_ms") is not None:
                self._set_rtt(
                    src,
                    dst,
                    {
                        "avg_ms": result["avg_ms"],
                        "min_ms": result.get("min_ms"),
                        "max_ms": result.get("max_ms"),
                        "loss_pct": result.get("loss_pct"),
                        "method": str(rtt.get("method") or "ping"),
                        "source": "013_profile",
                    },
                )
        self._revision += 1

    def ingest_recheck(self, recheck: Dict[str, Any]) -> None:
        """Merge the 2026-12-28 network recheck raw (hcp-network-recheck-v0).

        Only known key shapes are parsed; anything unrecognized is skipped and
        counted in ``recheck_skipped_keys`` -- no guessing.
        """
        if not isinstance(recheck, dict):
            raise JointSchemaError("recheck must be a JSON object")
        if recheck.get("schema") != "hcp-network-recheck-v0":
            raise JointSchemaError(
                "unsupported recheck schema %r" % (recheck.get("schema"),)
            )
        skipped: List[str] = []
        for name, value in (recheck.get("ping_ms") or {}).items():
            endpoints = self._split_pair_key(name)
            if endpoints is None or not isinstance(value, dict):
                skipped.append("ping_ms.%s" % name)
                continue
            src, dst, path = endpoints
            if value.get("avg") is None:
                skipped.append("ping_ms.%s" % name)
                continue
            self._set_rtt(
                src,
                dst,
                {
                    "avg_ms": value["avg"],
                    "min_ms": value.get("min"),
                    "max_ms": value.get("max"),
                    "loss_pct": value.get("loss_pct"),
                    "method": "ping",
                    "source": "recheck_20261228",
                    "path": path or "tailscale",
                },
            )
        for name, samples in (recheck.get("iperf3_tailscale_5s_1stream") or {}).items():
            stem = name[: -len("_mbps")] if name.endswith("_mbps") else name
            stream = "4stream" if "_4stream" in stem else "1stream"
            base = stem.replace("_4stream", "")
            endpoints = self._split_pair_key(base)
            if endpoints is None:
                skipped.append("iperf3_ts.%s" % name)
                continue
            src, dst, _ = endpoints
            items = samples if isinstance(samples, list) else [samples]
            for item in items:
                if not isinstance(item, dict):
                    continue
                rate = item.get("recv", item.get("wire"))
                if rate is None:
                    continue
                self._add_link_sample(
                    src,
                    dst,
                    {
                        "bytes_per_s": float(rate) * _MBIT_S_TO_BYTES_PER_S,
                        "path": "tailscale",
                        "method": "iperf3_%s" % stream,
                        "retransmits": item.get("retransmits"),
                        "source": "recheck_20261228",
                    },
                )
        direct_key = next(
            (k for k in recheck if k.startswith("iperf3_direct_")), None
        )
        if direct_key is not None:
            stem = direct_key[len("iperf3_direct_"):].rsplit("_192_", 1)[0]
            endpoints = self._split_pair_key(stem)
            items = recheck.get(direct_key) or []
            if endpoints is None or not isinstance(items, list):
                skipped.append(direct_key)
            else:
                src, dst, _ = endpoints
                for item in items:
                    rate = item.get("recv", item.get("wire"))
                    if rate is None:
                        continue
                    self._add_link_sample(
                        src,
                        dst,
                        {
                            "bytes_per_s": float(rate) * _MBIT_S_TO_BYTES_PER_S,
                            "path": "direct",
                            "method": "iperf3",
                            "retransmits": item.get("retransmits"),
                            "source": "recheck_20261228",
                        },
                    )
        for name, value in (recheck.get("iperf3_mac_to_gpu_tailscale_2s") or {}).items():
            endpoints = self._split_pair_key(name)
            if endpoints is None or not isinstance(value, dict):
                skipped.append("iperf3_mac.%s" % name)
                continue
            src, dst, _ = endpoints
            rate = value.get("recv_mbps", value.get("wire_mbps"))
            if rate is None:
                skipped.append("iperf3_mac.%s" % name)
                continue
            self._add_link_sample(
                src,
                dst,
                {
                    "bytes_per_s": float(rate) * _MBIT_S_TO_BYTES_PER_S,
                    "path": "tailscale",
                    "method": "iperf3_2s",
                    "source": "recheck_20261228",
                },
            )
        self._recheck_skipped = skipped
        self._revision += 1

    @staticmethod
    def _split_pair_key(name: str) -> Optional[Tuple[str, str, Optional[str]]]:
        if "_to_" not in name:
            return None
        stem = name[: -len("_mbps")] if name.endswith("_mbps") else name
        path: Optional[str] = None
        for suffix in ("_tailscale", "_direct", "_wifi"):
            if stem.endswith(suffix):
                path = suffix[1:]
                stem = stem[: -len(suffix)]
                break
        left, _, right = stem.partition("_to_")
        if not left or not right:
            return None
        return left, right, path

    # ------------------------------------------------------------------
    # devices / capacity queries (fail-closed, provenance-tagged)
    # ------------------------------------------------------------------

    def device_ids(self) -> List[str]:
        return sorted(self._devices)

    def supports(self, device_id: str, model_key: str) -> bool:
        device = self._devices.get(device_id)
        return bool(device and model_key in device["models"])

    def model_info(self, device_id: str, model_key: str) -> Dict[str, Any]:
        device = self._require_device(device_id)
        if model_key not in device["models"]:
            raise JointSchemaError(
                "device %r has no profile for model %r" % (device_id, model_key)
            )
        return dict(device["models"][model_key])

    def raw_mib(self, device_id: str, model_key: str) -> Dict[str, Any]:
        """Resolve raw capacity MiB: measured probe > measured ledger > rule."""
        device = self._require_device(device_id)
        if model_key not in device["models"]:
            raise JointSchemaError(
                "device %r has no profile for model %r" % (device_id, model_key)
            )
        measured = device["measured_raw_mib"].get(model_key)
        if measured is not None:
            return {"value_mib": float(measured), "source": "measured:013_probe"}
        row = self._ledger.get((device_id, model_key))
        if row is not None and str(row.get("raw_source") or "").startswith("measured"):
            if row.get("raw_capacity_mib") is not None:
                return {
                    "value_mib": float(row["raw_capacity_mib"]),
                    "source": "measured:013_ledger",
                }
        rule = device["raw_capacity_rule"]
        if rule == "configured_limit" and device["memory_free_mib"] is not None:
            return {"value_mib": float(device["memory_free_mib"]), "source": "projected:configured_limit"}
        if rule == "mps_total_ram_over_2" and device["system_ram_mib"] is not None:
            return {
                "value_mib": float(device["system_ram_mib"]) / 2.0,
                "source": "rule:mps_total_ram_over_2",
            }
        if rule in ("cuda_free_vram", "rocm_free_vram") and device[
            "memory_free_mib"
        ] is not None:
            return {
                "value_mib": float(device["memory_free_mib"]),
                "source": "rule:%s_at_capture" % rule,
            }
        raise JointSchemaError(
            "cannot resolve raw capacity for %s/%s (no measured probe, no "
            "measured ledger row, rule %r unavailable); register a profile "
            "instead of guessing" % (device_id, model_key, rule or "<none>")
        )

    def kv_budget_mib(self, device_id: str, model_key: str) -> Dict[str, Any]:
        raw = self.raw_mib(device_id, model_key)
        budget = max(0.0, raw["value_mib"] - float(self.reserve_mb))
        ledger_row = self._ledger.get((device_id, model_key))
        ledger_agrees = (
            ledger_row is not None
            and ledger_row.get("kv_budget_mib") is not None
            and abs(float(ledger_row["kv_budget_mib"]) - budget) < 0.5
        )
        return {
            "value_mib": budget,
            "raw_mib": raw["value_mib"],
            "raw_source": raw["source"],
            "reserve_mb": self.reserve_mb,
            "ledger_row": ledger_row,
            "ledger_agrees": ledger_agrees,
        }

    def _require_device(self, device_id: str) -> Dict[str, Any]:
        device = self._devices.get(device_id)
        if device is None:
            raise JointSchemaError(
                "unknown device %r (known: %s)"
                % (device_id, ", ".join(self.device_ids()) or "none")
            )
        return device

    # ------------------------------------------------------------------
    # links
    # ------------------------------------------------------------------

    def add_pending_node(self, node_id: str, note: str) -> None:
        """Register an external/rented node without any capacity claims."""
        node_id = node_id.strip()
        if not node_id:
            raise JointSchemaError("pending node id must be non-empty")
        if node_id in self._devices or node_id in self._pending:
            raise JointSchemaError("node %r already registered" % node_id)
        if not note.strip():
            raise JointSchemaError("pending node requires a note")
        self._pending[node_id] = note.strip()
        self._revision += 1

    def pending_node_ids(self) -> List[str]:
        return sorted(self._pending)

    def _link_entry(self, a: str, b: str) -> Dict[str, Any]:
        return self._links.setdefault((a, b), {"samples": [], "rtt": None})

    def _add_link_sample(self, a: str, b: str, sample: Dict[str, Any]) -> None:
        if a == b:
            raise JointSchemaError("self link %r" % a)
        entry = self._link_entry(a, b)
        for existing in entry["samples"]:
            if (
                existing.get("path") == sample.get("path")
                and existing.get("method") == sample.get("method")
                and existing.get("bytes_per_s") == sample.get("bytes_per_s")
            ):
                return
        entry["samples"].append(dict(sample))

    def _set_rtt(self, a: str, b: str, rtt: Dict[str, Any]) -> None:
        entry = self._link_entry(a, b)
        entry["rtt"] = dict(rtt)

    def link_samples(self, a: str, b: str) -> List[Dict[str, Any]]:
        entry = self._links.get((a, b))
        return [dict(s) for s in (entry["samples"] if entry else [])]

    def link_summary(
        self, a: str, b: str, path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Directional bandwidth summary (median over samples, never invented)."""
        entry = self._links.get((a, b))
        if entry is None:
            return None
        samples = entry["samples"]
        if path is not None:
            samples = [s for s in samples if s.get("path") == path]
        if not samples:
            return {"a": a, "b": b, "path": path, "n_samples": 0, "rtt": entry["rtt"],
                    "bytes_per_s_median": None}
        rates = [s["bytes_per_s"] for s in samples if s.get("bytes_per_s") is not None]
        return {
            "a": a,
            "b": b,
            "path": path,
            "n_samples": len(samples),
            "bytes_per_s_median": float(median(rates)) if rates else None,
            "bytes_per_s_min": float(min(rates)) if rates else None,
            "bytes_per_s_max": float(max(rates)) if rates else None,
            "paths": sorted({str(s.get("path")) for s in samples}),
            "rtt": dict(entry["rtt"]) if entry["rtt"] else None,
        }

    def link_pairs(self) -> List[Tuple[str, str]]:
        return sorted(self._links)

    # ------------------------------------------------------------------
    # speed profiles (from E7 calibration dict)
    # ------------------------------------------------------------------

    def attach_speed_profiles(
        self,
        mapping: Dict[str, str],
        calibration: Dict[str, Any],
    ) -> None:
        """Bind device ids to named profiles inside ``e7-calibration-v0``."""
        profiles = calibration.get("profiles") or {}
        for device_id, profile_name in sorted(mapping.items()):
            self._require_device(device_id)
            if profile_name not in profiles:
                raise JointSchemaError(
                    "calibration has no profile %r for device %r"
                    % (profile_name, device_id)
                )
            profile = profiles[profile_name]
            for key in ("intercept_ms", "ms_per_token", "decode_ms_per_step"):
                if profile.get(key) is None:
                    raise JointSchemaError(
                        "profile %r missing %r" % (profile_name, key)
                    )
            self._speed[device_id] = {
                "profile": profile_name,
                "intercept_ms": profile["intercept_ms"],
                "ms_per_token": profile["ms_per_token"],
                "decode_ms_per_step": profile["decode_ms_per_step"],
                "source": profile.get("source", "e7-calibration"),
            }
        self._revision += 1

    def speed_profile(self, device_id: str) -> Optional[Dict[str, Any]]:
        entry = self._speed.get(device_id)
        return dict(entry) if entry else None

    # ------------------------------------------------------------------
    # occupancy accounting
    # ------------------------------------------------------------------

    def idle_view(self) -> "DevicePool":
        """Read-only profile view for planning after all current jobs release."""
        idle = copy(self)
        idle._occupancy = {}
        return idle

    def commit(self, task_id: str, alloc_mib: Dict[str, float]) -> None:
        task_id = task_id.strip()
        if not task_id:
            raise JointSchemaError("commit requires a task_id")
        if task_id in self._occupancy:
            raise JointSchemaError("task %r already has an allocation" % task_id)
        if not alloc_mib:
            raise JointSchemaError("commit requires a non-empty allocation")
        normalized: Dict[str, float] = {}
        for device_id, mib in sorted(alloc_mib.items()):
            self._require_device(device_id)
            if isinstance(mib, bool) or not isinstance(mib, (int, float)) or mib < 0:
                raise JointSchemaError(
                    "alloc for %r must be a number >= 0, got %r" % (device_id, mib)
                )
            normalized[device_id] = float(mib)
        self._occupancy[task_id] = normalized
        self._revision += 1

    def release(self, task_id: str) -> None:
        if task_id not in self._occupancy:
            raise JointSchemaError("no allocation to release for task %r" % task_id)
        del self._occupancy[task_id]
        self._revision += 1

    def used_mib(self, device_id: str) -> float:
        self._require_device(device_id)
        return sum(alloc.get(device_id, 0.0) for alloc in self._occupancy.values())

    def active_count(self, device_id: str) -> int:
        self._require_device(device_id)
        return sum(1 for alloc in self._occupancy.values() if device_id in alloc)

    # ------------------------------------------------------------------
    # snapshots (deterministic)
    # ------------------------------------------------------------------

    def snapshot(self, now_ms: int) -> Dict[str, Any]:
        snap: Dict[str, Any] = {
            "schema": RESOURCE_VIEW_SCHEMA_VERSION,
            "revision": self._revision,
            "now_ms": _require_snap_ms(now_ms),
            "reserve_mb": self.reserve_mb,
            "devices": [self._device_view(device_id) for device_id in self.device_ids()],
            "pending_nodes": [
                {"device_id": node_id, "status": "profile_pending", "note": self._pending[node_id]}
                for node_id in self.pending_node_ids()
            ],
            "links": [
                self._link_view(a, b) for (a, b) in self.link_pairs()
            ],
            "occupancy": {
                task_id: dict(sorted(alloc.items()))
                for task_id, alloc in sorted(self._occupancy.items())
            },
        }
        return snap

    def _device_view(self, device_id: str) -> Dict[str, Any]:
        device = self._devices[device_id]
        models: Dict[str, Any] = {}
        for model_key in sorted(device["models"]):
            try:
                raw = self.raw_mib(device_id, model_key)
            except JointSchemaError as exc:
                models[model_key] = {"raw_capacity_mib": None, "error": str(exc)}
                continue
            budget = max(0.0, raw["value_mib"] - float(self.reserve_mb))
            models[model_key] = {
                "raw_capacity_mib": raw["value_mib"],
                "raw_source": raw["source"],
                "kv_budget_mib": budget,
                **{
                    key: device["models"][model_key][key]
                    for key in ("bytes_per_token_all_layers", "max_position_embeddings")
                },
            }
        return {
            "device_id": device_id,
            "backend": device["backend"],
            "status": "active",
            "active_requests": self.active_count(device_id),
            "used_mib": self.used_mib(device_id),
            "speed_profile": self.speed_profile(device_id),
            "models": models,
        }

    def _link_view(self, a: str, b: str) -> Dict[str, Any]:
        entry = self._links[(a, b)]
        return {
            "a": a,
            "b": b,
            "rtt": dict(entry["rtt"]) if entry["rtt"] else None,
            "samples": [dict(s) for s in entry["samples"]],
        }

    def canonical_bytes(self, now_ms: int) -> bytes:
        return canonical_json(self.snapshot(now_ms)).encode("utf-8")

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def recheck_skipped_keys(self) -> List[str]:
        return list(getattr(self, "_recheck_skipped", []))


def _require_snap_ms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise JointSchemaError("snapshot now_ms must be an integer >= 0")
    return value


def load_pool_from_repo(raw_dir: str = "reports/013-capacity-calibration/raw", **kwargs: Any) -> DevicePool:
    """Convenience loader over 013 raw artifacts (files optional per presence)."""
    device_profile = _load_json("%s/device_profile.json" % raw_dir)
    link_profile_path = "%s/link_profile.json" % raw_dir
    ledger_path = "%s/capacity_ledger.json" % raw_dir
    link_profile = _load_json(link_profile_path) if os.path.exists(link_profile_path) else None
    ledger = _load_json(ledger_path) if os.path.exists(ledger_path) else None
    recheck_path = "%s/network_recheck_20261228.json" % raw_dir
    recheck = _load_json(recheck_path) if os.path.exists(recheck_path) else None
    return DevicePool.from_profile(
        device_profile,
        link_profile=link_profile,
        capacity_ledger=ledger,
        recheck=recheck,
        **kwargs,
    )
