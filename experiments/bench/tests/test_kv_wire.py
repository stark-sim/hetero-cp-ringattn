import base64
import unittest

from experiments.bench.kv_wire import (
    FORMAT, corrupt_payload, tensor_manifest, validate_kv_package,
)


class KvWireTests(unittest.TestCase):
    def setUp(self):
        self.key = b"\x00\x00\x80?"
        self.value = b"\x00\x00\x00@"
        self.manifest = dict(
            format=FORMAT,
            layers=[dict(
                index=0,
                key=tensor_manifest("layer_000_key", self.key, [1, 1, 1, 1], "float32"),
                value=tensor_manifest("layer_000_value", self.value, [1, 1, 1, 1], "float32"),
            )],
            tensor_bytes=len(self.key) + len(self.value),
        )
        self.payloads = {
            "layer_000_key": base64.b64encode(self.key).decode("ascii"),
            "layer_000_value": base64.b64encode(self.value).decode("ascii"),
        }

    def test_valid_package_returns_authenticated_raw_bytes(self):
        decoded = validate_kv_package(self.manifest, self.payloads)
        self.assertEqual(self.key, decoded["layer_000_key"])
        self.assertEqual(self.value, decoded["layer_000_value"])

    def test_single_character_corruption_is_rejected_without_mutating_original(self):
        changed = corrupt_payload(self.payloads, "layer_000_key")
        self.assertNotEqual(changed["layer_000_key"], self.payloads["layer_000_key"])
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            validate_kv_package(self.manifest, changed)
        self.assertEqual(self.key, validate_kv_package(
            self.manifest, self.payloads)["layer_000_key"])

    def test_missing_or_additional_payload_is_rejected(self):
        missing = dict(self.payloads)
        del missing["layer_000_value"]
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            validate_kv_package(self.manifest, missing)
        extra = dict(self.payloads, unexpected=self.payloads["layer_000_key"])
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            validate_kv_package(self.manifest, extra)

    def test_truncated_tensor_is_rejected(self):
        truncated = dict(self.payloads)
        truncated["layer_000_key"] = base64.b64encode(self.key[:2]).decode("ascii")
        with self.assertRaisesRegex(ValueError, "byte count mismatch"):
            validate_kv_package(self.manifest, truncated)

    def test_manifest_cannot_downgrade_dtype_or_shape(self):
        bad_dtype = dict(self.manifest)
        bad_dtype["layers"] = [dict(self.manifest["layers"][0])]
        bad_dtype["layers"][0]["key"] = dict(
            self.manifest["layers"][0]["key"], dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "only float32"):
            validate_kv_package(bad_dtype, self.payloads)
        bad_shape = dict(self.manifest)
        bad_shape["layers"] = [dict(self.manifest["layers"][0])]
        bad_shape["layers"][0]["key"] = dict(
            self.manifest["layers"][0]["key"], shape=[1, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "invalid tensor shape"):
            validate_kv_package(bad_shape, self.payloads)


if __name__ == "__main__":
    unittest.main()
