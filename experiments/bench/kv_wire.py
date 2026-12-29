"""Versioned raw-tensor KV wire validation; stdlib-only and torch-independent."""
import base64
import hashlib
import hmac

FORMAT = "hcp-kv-raw-v1"


def tensor_manifest(name, raw, shape, dtype):
    return dict(name=name, shape=list(shape), dtype=dtype, bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def validate_kv_package(manifest, payloads):
    """Decode and authenticate every tensor before any model-cache mutation."""
    if manifest.get("format") != FORMAT:
        raise ValueError("unsupported KV format")
    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("missing KV layers")
    expected_names = set()
    records = {}
    total = 0
    for index, layer in enumerate(layers):
        if layer.get("index") != index:
            raise ValueError("non-contiguous KV layer indices")
        for kind in ("key", "value"):
            record = layer.get(kind)
            if not isinstance(record, dict):
                raise ValueError("missing tensor manifest")
            name = record.get("name")
            if name in expected_names:
                raise ValueError("duplicate tensor name")
            expected_names.add(name)
            records[name] = record
            shape = record.get("shape")
            if (not isinstance(shape, list) or len(shape) != 4
                    or any(not isinstance(v, int) or v < 1 for v in shape)):
                raise ValueError("invalid tensor shape")
            if record.get("dtype") != "float32":
                raise ValueError("only float32 KV handoff is supported")
            total += record["bytes"]
    if set(payloads) != expected_names or total != manifest.get("tensor_bytes"):
        raise ValueError("KV payload/manifest coverage mismatch")
    decoded = {}
    for name in sorted(expected_names):
        try:
            raw = base64.b64decode(payloads[name], validate=True)
        except Exception as exc:
            raise ValueError("invalid base64 tensor") from exc
        record = records[name]
        if len(raw) != record["bytes"]:
            raise ValueError("KV tensor byte count mismatch: " + name)
        if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), record["sha256"]):
            raise ValueError("KV tensor SHA256 mismatch: " + name)
        decoded[name] = raw
    return decoded


def corrupt_payload(payloads, name):
    """Return a shallow-copied payload map with one encoded character flipped."""
    changed = dict(payloads)
    encoded = changed[name]
    replacement = "A" if encoded[0] != "A" else "B"
    changed[name] = replacement + encoded[1:]
    return changed
