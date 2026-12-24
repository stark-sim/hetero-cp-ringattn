#!/usr/bin/env python3
"""G0-C 单测：FR-105 model_id 派生（生产端 hcp_model_identity / hcp_pd_export）。

Run:
    python3 python/test_model_identity.py

与消费端 hcp-vllm-plugin/hcp_vllm_plugin/model_identity.py 使用同一规则
（示例 Qwen2-0.5B -> "qwen2:24:896:14:2:1000000"）；两侧单测使用相同断言。
"""

import os
import sys
import types
import unittest

PY_DIR = os.path.dirname(os.path.abspath(__file__))
if PY_DIR not in sys.path:
    sys.path.insert(0, PY_DIR)

import hcp_model_identity  # noqa: E402


def _qwen2_cfg(**overrides):
    cfg = dict(
        model_type="qwen2",
        num_hidden_layers=24,
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        rope_theta=1000000.0,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


class ModelIdentityRuleTest(unittest.TestCase):
    def test_qwen2_0_5b_example(self):
        self.assertEqual(
            hcp_model_identity.model_identity_from_hf_config(_qwen2_cfg()),
            "qwen2:24:896:14:2:1000000",
        )

    def test_accepts_dict_and_kv_head_fallback(self):
        cfg = {
            "model_type": "qwen2",
            "num_hidden_layers": 24,
            "hidden_size": 896,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "rope_theta": 1000000,
        }
        self.assertEqual(
            hcp_model_identity.model_identity_from_hf_config(cfg),
            "qwen2:24:896:14:2:1000000",
        )
        cfg.pop("num_key_value_heads")
        self.assertEqual(
            hcp_model_identity.model_identity_from_hf_config(cfg),
            "qwen2:24:896:14:14:1000000",
        )

    def test_missing_field_raises(self):
        with self.assertRaises(ValueError):
            hcp_model_identity.model_identity_from_hf_config({})
        cfg = _qwen2_cfg()
        delattr(cfg, "rope_theta")
        with self.assertRaises(ValueError):
            hcp_model_identity.model_identity_from_hf_config(cfg)

    def test_non_integer_rope_theta(self):
        self.assertEqual(
            hcp_model_identity.model_identity_from_hf_config(
                _qwen2_cfg(rope_theta=1000000.5)
            ),
            "qwen2:24:896:14:2:1000000.5",
        )


class PdExportMetaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 复用 G0-B 测试的 torch/aioquic 最小 stub，使 hcp_pd_export 可 import
        import test_sdk_fail_closed  # noqa: F401  (import 时安装 stub)

    def test_build_meta_includes_model_id(self):
        import hcp_pd_export

        meta = hcp_pd_export.build_meta(
            model_dir="/models/Qwen2-0.5B",
            cfg=_qwen2_cfg(),
            prompt_token_ids=[1, 2, 3],
            seq_len=3,
            num_layers=24,
            num_kv_heads=2,
            head_dim=64,
            dtype="bfloat16",
            golden_token_ids=[4],
            golden_text="x",
        )
        self.assertEqual(meta["format"], "hcp-kv-v1")
        self.assertEqual(meta["model_id"], "qwen2:24:896:14:2:1000000")
        self.assertEqual(meta["prompt_token_ids"], [1, 2, 3])
        self.assertEqual(meta["golden_token_ids"], [4])

    def test_build_meta_missing_cfg_field_raises(self):
        import hcp_pd_export

        with self.assertRaises(ValueError):
            hcp_pd_export.build_meta(
                model_dir="/models/Qwen2-0.5B",
                cfg=types.SimpleNamespace(model_type="qwen2"),
                prompt_token_ids=[1],
                seq_len=1,
                num_layers=24,
                num_kv_heads=2,
                head_dim=64,
                dtype="bfloat16",
                golden_token_ids=[],
                golden_text="",
            )


if __name__ == "__main__":
    unittest.main()
