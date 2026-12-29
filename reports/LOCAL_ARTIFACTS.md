# 本机构建工件清单（I0 补充）

Schema：`local-artifacts-v1`。原始数据按约定不入 Git（`reports/**/raw/`、`models/` 均被忽略）；本清单登记其**路径、大小、mtime、SHA-256、生成版本与恢复入口**，用于换机/丢失后判定可复现性。由 `python3 scripts/local_artifact_manifest.py` 生成，勿手改；校验：`shasum -a 256 -c reports/LOCAL_ARTIFACTS.sha256`（逐文件）或 `python3 scripts/local_artifact_manifest.py --check`。

- 生成时间：2026-12-29T18:29:14Z；记录 HEAD：`fe63009`；分支：main
- 运行环境（实验基线 venv）：/Users/stark_sim/.venv-vllm-metal/bin/python: Python 3.12.7, torch 2.11.0
- 被忽略工件总数：188；总大小：51.1 MB

## 按任务线清单

| 目录 | 文件数 | 大小 | 入库 commit | 恢复/校验入口 |
|---|---:|---:|---|---|
| `reports/015-scheduling-core` | 8 | 0.28 MB | `cc9ec4a` | 第 1 轮 joint-*；重放 `bash scripts/reproduce_thesis.sh` |
| `reports/015-round2` | 5 | 0.35 MB | `68091d9` | 第 2 轮准入反例/留出；见该目录 cmd.txt |
| `reports/015-online` | 3 | 3.60 MB | `68091d9` | 第 2/3 轮真机 online；`--check` 见 015-online cmd.txt 与 A 审计 |
| `reports/015-policy` | 6 | 2.59 MB | `68091d9` | 第 3/4 轮 freeze + online-audit；重跑 joint-policy-online-audit（参数见 015-online/policy_summary.md），输出写新 vN 路径，勿覆盖既有归档 |
| `reports/016-elastic-inference` | 112 | 1.20 MB | `df15ecf` | 第 2/3 轮 elastic/kv_wire/resident 计时；各子目录 cmd.txt |
| `reports/018-quality` | 5 | 6.49 MB | `fe884cc` | 质量线预注册 + raw run.json（.json 被忽略规则挡在库外）；summary 在库内 |
| `reports/018-resident-rl` | 2 | 0.13 MB | `fe884cc` | `$py -B -m rl.resident --check <raw>` 逐记录复算 |
| `reports/019-dynamic-rl` | 12 | 14.27 MB | `fe884cc` | `$py -B -m rl.dynamic --check <raw>` / `rl.recovery --check <raw>` |
| `reports/020-shared-pool` | 35 | 22.19 MB | `2a88142` | `$py -B -m experiments.bench.shared_pool --check <raw>` 四臂 + recovery |

## Checkpoint（.pt）

| 路径 | 大小 | mtime | SHA-256 | 说明 |
|---|---:|---|---|---|
| `reports/019-dynamic-rl/s19-2/raw/checkpoint.pt` | 13.24 MB | 2026-12-29 14:40 | `37978f0f563de0f2c24e9122a67aff8d9f048f2df0aaff33d06a5938b4f699e1` | 注意：复核指出 rl/recovery.py:399–400 在恢复运行后覆盖写同一 checkpoint，本文件为恢复后状态，不能还原恢复前快照（C1 修复项）。 |
| `reports/020-shared-pool/s20-2/invalid/controller-model-retention/raw/recovery-checkpoint.pt` | 4.43 MB | 2026-12-29 21:59 | `b8e39bf190cc92bce872e9f92ac985ac756188888fb768700522ac69aeac61d4` | 无效目录（controller 模型驻留导致内存超标，已判 invalid），保留供归因，不作为结论依据。 |
| `reports/020-shared-pool/s20-2/raw/recovery-checkpoint.pt` | 4.43 MB | 2026-12-29 22:04 | `7056f53c76d720fc51487e5f66bc83b2b2caa8b850d1cfbdc35ddd7492f55552` | s20-2 有效运行的中断-恢复快照；配合 `experiments/bench/shared_pool.py --check` 复算 reclaim 序列（重复计数问题 B0/I1 修复前数据）。 |

## 模型（`models/`，gitignored）

| 路径 | 大小 | SHA-256 | 说明 |
|---|---:|---|---|
| `models/Qwen2-0.5B/.gitattributes` | 0.00 MB | `11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361` |  |
| `models/Qwen2-0.5B/LICENSE` | 0.01 MB | `c156170b718ec29139d3653d40ed1986fd92fb7e0959b5c71f3c48f62e6636f4` |  |
| `models/Qwen2-0.5B/README.md` | 0.00 MB | `ba71ba6eb57c559e4b1238fdf53aac5a9487b3805e16d9d33ecfb84504657583` |  |
| `models/Qwen2-0.5B/config.json` | 0.00 MB | `b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef` |  |
| `models/Qwen2-0.5B/generation_config.json` | 0.00 MB | `8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8` |  |
| `models/Qwen2-0.5B/merges.txt` | 1.67 MB | `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3` |  |
| `models/Qwen2-0.5B/model.safetensors` | 988.10 MB | `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad` |  |
| `models/Qwen2-0.5B/tokenizer.json` | 7.03 MB | `f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8` |  |
| `models/Qwen2-0.5B/tokenizer_config.json` | 0.00 MB | `80d64fccf954f022eb43b7425eb45a133cbb92c76a5f24d4cea6dbe3d45548d9` |  |
| `models/Qwen2-0.5B/vocab.json` | 2.78 MB | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |  |
| `models/Qwen2-0.5B/.cache/huggingface/.gitignore` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/.gitattributes.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/.gitattributes.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/LICENSE.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/LICENSE.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/README.md.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/README.md.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/generation_config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/generation_config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/merges.txt.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/merges.txt.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/model.safetensors.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/model.safetensors.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/tokenizer.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/tokenizer.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/tokenizer_config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/tokenizer_config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/vocab.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2-0.5B/.cache/huggingface/download/vocab.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.gitattributes` | 0.00 MB | `11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361` |  |
| `models/Qwen2.5-7B/LICENSE` | 0.01 MB | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |  |
| `models/Qwen2.5-7B/README.md` | 0.00 MB | `8a23291de92bddc940674a5b7088b8443bde94a1df7f1911703d2cd6554c7328` |  |
| `models/Qwen2.5-7B/config.json` | 0.00 MB | `267ce68584c5f24c3b267d934db2de68dd21d1ca677fb78ed809eb60067f7642` |  |
| `models/Qwen2.5-7B/generation_config.json` | 0.00 MB | `8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8` |  |
| `models/Qwen2.5-7B/merges.txt` | 1.67 MB | `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3` |  |
| `models/Qwen2.5-7B/model.safetensors.index.json` | 0.03 MB | `624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028` |  |
| `models/Qwen2.5-7B/tokenizer.json` | 7.03 MB | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |  |
| `models/Qwen2.5-7B/tokenizer_config.json` | 0.01 MB | `c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9` |  |
| `models/Qwen2.5-7B/vocab.json` | 2.78 MB | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |  |
| `models/Qwen2.5-7B/.cache/huggingface/.gitignore` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/-dFtyT7kcgbTHt1cy9JKqruJCR4=.b5a2298dddcf228129975a9a271912a9f8dc817957deecde523e3154481ec3fb.incomplete` | 744.49 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/.gitattributes.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/.gitattributes.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/DaGOU-KRMVrY0aYktrsE34tL0Bs=.32652eb23537597cca8c7a56ec85b5d5f1c7245b16269a904d57e85aa1aff30e.incomplete` | 849.35 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/IO4xwqmZYzFmxznkwkiNSBwO1H0=.b6d4b6e881d17e9235934419b1c17a8bb0f1108579404e0a468a6afdeae6e868.incomplete` | 325.06 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/LICENSE.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/LICENSE.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/README.md.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/README.md.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/generation_config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/generation_config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/merges.txt.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/merges.txt.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model-00001-of-00004.safetensors.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model-00002-of-00004.safetensors.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model-00003-of-00004.safetensors.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model-00004-of-00004.safetensors.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model.safetensors.index.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/model.safetensors.index.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/t9msAuTjAZjuQnmzGOwTjiptvIU=.687e8d08dc82b5f7d69322f1d8691d49b59db9039b07e7ea71010fb6434d5274.incomplete` | 2128.61 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/tokenizer.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/tokenizer.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/tokenizer_config.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/tokenizer_config.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/vocab.json.lock` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |
| `models/Qwen2.5-7B/.cache/huggingface/download/vocab.json.metadata` | 0.00 MB | - | 下载残片，非可用权重，不摘要 |

备注：`models/Qwen2.5-7B` 权重不完整——目录内无 `model-*-of-*.safetensors`，仅 `.cache` 下载残片；使用该模型的实验需先 `huggingface-cli download Qwen/Qwen2.5-7B` 重取并重建本清单。018/019/020 的 RL checkpoint 为小策略网络权重（非 LLM），与上表独立。

## 已确认的完整性告警

- `reports/019-dynamic-rl/s19-2/raw/checkpoint.pt` 为恢复后覆盖态，恢复前快照已丢失（reviewer P0，C1 处理）。
- `reports/020-shared-pool/s20-2/raw/*.json` 的 reclaim 计数含重复计入（`shared_pool.py:216`），归档保留原样，重算口径见其 summary。
- 旧 raw 的 `prediction_error_ms` 方向为 `actual − predicted`，与 METRICS §15.8 相反；换算与两预测时点见 `reports/015-online/policy_summary.md`（A0）。
