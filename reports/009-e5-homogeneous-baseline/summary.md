# 009 e5-homogeneous-baseline — E5 同构基线：后端可达性审计 + 最强单域同负载基线 + 同构多卡边界

- 生成时间（UTC）：2026-12-25T10:35:47Z
- 代码基线：`797a108`（零 Rust 改动：仅 scripts/、reports/、docs/；`rust/` 未修改）
- 脚本：`scripts/run_e5_homogeneous_baseline.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`
- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略）：`e5_backend_audit.json`、`e5_single_*`、`e5_homog_blocked.json`（存在时）；本报告由 `PHASE=analyze` 从 raw 生成。

## 1. 输入与拓扑

- 三约束：**同负载**（005 E2 默认 trace 原样复用：`TRACE_SEED=7, NUM_REQUESTS=4, LONG_RATIO=0.34, SHORT_PROMPT 32-48 / LONG_PROMPT 96-128, SHORT/LONG_OUTPUT 2, ARRIVAL_RATE_PER_S=1.0, START_MS=0, fcfs, reserve 1536 MiB`）、**同模型**（`Qwen2-0.5B`，24 layers / 14 heads / 2 kv_heads / head_dim 64）、**同精度**（bf16：`ModelWeights::from_dir` keep_original_dtype=true；compute dtype bf16 per config torch_dtype）。
- trace 文件 `raw/e5_trace.jsonl`：sha256 `61c6a6cc20f1358dbf103ce3582d2d68b4607f707a7b3561f0346dd77ce58b60`，465 B，seed=7，n=4，long_ratio=0.34，matches_005_default_trace=True。
- 端口段：29910/29911/29912/18192（与 005 的 29710–29712/18190、008 的 29810–29812/18191 不冲突）。单位：MiB = 1024×1024 B；延迟/窗口 ms；goodput_per_s/TTFT/TPOT/completed 字段口径与 005 E2 相同。

| host | backend | ssh / 位置 | 角色 |
|---|---|---|---|
| mps | mps | local-mac | 本机 MPS（可达性 + 本地 tokenizer/gen_prompt） |
| white | cuda | stark@100.118.253.68 | E5 单域首选（RTX 4090 CUDA） |
| laptop | cuda | stark@100.96.154.1 | E5 单域回退（RTX 4060 CUDA） |
| sd-1 | cuda | user@100.64.0.93 | FR-903 同构多卡候选（4×4080 SUPER） |
| sd-2 | cuda | user@100.64.0.94 | FR-903 同构多卡候选（4×4080 SUPER） |
| a100-4x | cuda | root@223.109.239.30:25412 | FR-903 候选（4×A100-SXM4-40GB，仅 7B 模型） |
| pearl | hip | stark@100.111.242.55 | HIP 后端（RX 9060 XT gfx1200） |
| npu | npu | n/a | 无主机（archived） |

## 2. 后端可达性审计表（FR-901，`raw/e5_backend_audit.json`，schema `e5-audit-v0`）

- captured_at：2026-12-25T10:05:17Z；repo_commit：cd1decb；判定口径：`restored` ⇔ ssh 可达 且 设备存在 且 `config.json` 存在 且 release 二进制存在；无主机 → `archived`。

| host | backend | status | device | model 0.5B | binary | git_head | smoke | error |
|---|---|---|---|---|---|---|---|---|
| mps | mps | restored | Apple arm64 (mps), macOS 27.4 | yes (0.5B=True) | True | cd1decb | — | — |
| white | cuda | restored | 0, NVIDIA GeForce RTX 4090, 24564 MiB | yes (0.5B=True) | True | 0918477 | ok 4439 ms | — |
| laptop | cuda | restored | 0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB | yes (0.5B=True) | True | 717a8e0 | ok 3908 ms | — |
| sd-1 | cuda | blocked:ssh_timeout | — | no (0.5B=True) | False | — | — | ssh: connect to host 100.64.0.93 port 22: Operation timed out |
| sd-2 | cuda | blocked:ssh_timeout | — | no (0.5B=True) | False | — | — | ssh: connect to host 100.64.0.94 port 22: Operation timed out |
| a100-4x | cuda | blocked:ssh_auth | — | no (0.5B=False) | False | — | — | root@223.109.239.30: Permission denied (publickey,password). |
| pearl | hip | restored | Name:                    gfx1200; Marketing Name:          AMD Radeon… | yes (0.5B=True) | True | 0918477 | ok 6963 ms | — |
| npu | npu | archived | — | no (0.5B=False) | False | — | — | no host in harness/infra.yaml (ascend NPU archived only) |

- 汇总：restored_backends=['cuda', 'hip', 'mps']，three_of_four=True（MPS + CUDA + HIP restored => 3/4 backends; NPU archived only）。
  - cuda：restored 2 / blocked 3 / archived 0
  - hip：restored 1 / blocked 0 / archived 0
  - mps：restored 1 / blocked 0 / archived 0
  - npu：restored 0 / blocked 0 / archived 1
- archived_evidence（36 条，归档仅作边界引用不当 E5 实测）：reports/npu-2domain-atomgit-20261005-215939, reports/npu-2domain-atomgit-20261005-220300, reports/npu-2domain-atomgit-20261005-224524 … reports/2domain-mps-hip-20260602-181535, docs/A100_VALIDATION_REPORT.md
- smoke：对 restored CUDA/HIP 主机做最小推理 `--infer-model-dir <model> --infer-prompt Hello --infer-max-tokens 2`（timeout 180s），结果记录在各主机 `smoke` 字段。
- 备注：audit 捕获时 white/laptop/pearl 的 git_head 为旧提交（0918477 / 717a8e0）；FR-902 运行前 white 经 git remote origin 同步到 `c144473` 并重建 release 二进制（旧二进制早于 005/008 Rust 改动）。

## 3. 最强单域基线（FR-902，CP=1 单域同负载）

| arm | host | hardware | model | precision | dispatch | domains | completed | goodput/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | slo_met |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | white | white-cuda:0 (0, NVIDIA GeForce RTX 4090, 24564 MiB) | qwen2-0.5b | bf16 | cp1 | 1 | 4/4 | 1.9259 | 24.50 | 186.14 | 13.00 | 20.76 | 4/4 |

- 细分：window_ms 2077；counts total=4 finished=4 error=0 rejected=0 long_accepted=2/2 long_finished=2；TTFT mean 64.75 / p90 142.40；TPOT mean 15.00 / p90 18.60；notes unmatched_events=0 ttft_excluded=0 tpot_excluded=0。
- 容量（GET /workers）：domain 0 capacity 22406 MiB / effective 20870 MiB（cuda）。
- health: {"status": "ok", "workers_connected": 1, "num_domains": 1}。
- GET /metrics：total=4 completed=4 failed=0 rejected=0 groups_formed=4 groups_released=4 groups_rejected=0。
- meta：host=white，git_head=c144473，service_mode=remote-coordinator+worker，reserve_mb=1536，complete=True，trace matches_005_default_trace=True。
- 回退路径：脚本按 laptop RTX 4060（snapshot `/tmp/hcp-m0.3-src`，本地 Mac MPS coordinator + laptop 单域 worker）实现并已在开发期实测验证可用；本次主路径 white 成功，raw 仅保留 white 结果。

## 4. 同构多卡 TP（FR-903）与归档边界

- 状态：BLOCKED（`raw/e5_homog_blocked.json`，schema e5-homog-blocked-v0，checked_at 2026-12-25T10:31:10Z；hosts_checked=sd-1, sd-2, a100-4x；不重试）。

| host | status | reason | detail |
|---|---|---|---|
| sd-1 | blocked | ssh_timeout | audit status=blocked:ssh_timeout; error=ssh: connect to host 100.64.0.93 port 22: Operation timed out; model_0_5b=true; model_dir=/home/user/models/qwen2-0.5b |
| sd-2 | blocked | ssh_timeout | audit status=blocked:ssh_timeout; error=ssh: connect to host 100.64.0.94 port 22: Operation timed out; model_0_5b=true; model_dir=/home/user/models/qwen2-0.5b |
| a100-4x | blocked | ssh_auth | audit status=blocked:ssh_auth; error=root@223.109.239.30: Permission denied (publickey,password).; model_0_5b=false; model_dir=/root/hetero-cp-ringattn/models/Qwen2.5-7B-Instruct |

- 归档边界引用：`docs/A100_VALIDATION_REPORT.md`（2026-06-13 4×A100 7B 单节点与 4-domain ring 正确性/长上下文验证）。
- 边界声明：docs/A100_VALIDATION_REPORT.md records the 2026-06-13 A100 4x 7B single-node and 4-domain ring validation; it is homogeneous multi-GPU feasibility evidence only, NOT an E5 performance result (different model: 7B vs E5 Qwen2-0.5B).
- 说明：同构多卡候选 sd-1/sd-2（4×4080 SUPER，`model_0_5b=true`）本次 ssh 超时；a100-4x ssh 认证失败且仅有 Qwen2.5-7B-Instruct（`model_0_5b=false`），按规格不上 7B 当 E5 性能；不重试刷结果。

## 5. 与 005 异构两域臂的同负载对照（descriptive）与诚实边界

### 5.1 同负载并列（descriptive only）

| label | deployment | hardware | domains | dispatch | goodput/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | completed | slo_met |
|---|---|---|---|---|---|---|---|---|---|---|
| E5 single（009） | 同构单域 | white-cuda:0 (0, NVIDIA GeForce RTX 4090, 24564 MiB) | 1 | cp1 | 1.9259 | 24.50 | 186.14 | 13.00 | 4/4 | 4 |
| E2 cp1（005） | 异构两域 | mac-mps:0+laptop-cuda:0 | 2 | cp1 | 0.5549 | 1570.00 | 3176.49 | 679.50 | 4/4 | 3 |
| E2 ring（005） | 异构两域 | mac-mps:0+laptop-cuda:0 | 2 | ring | 0.0199 | 39460.00 | 60576.34 | 2879.00 | 4/4 | 2 |
| E2 adaptive（005） | 异构两域 | mac-mps:0+laptop-cuda:0 | 2 | adaptive | 0.8755 | 934.00 | 1522.30 | 531.00 | 4/4 | 4 |

（E2 列数值读自 `reports/005-e2-dispatch-comparison/raw/<arm>_bench_report.json`；E5 single 读自 `raw/e5_single_bench_report.json`；同 trace sha256 `61c6a6cc20f1358dbf103ce3582d2d68b4607f707a7b3561f0346dd77ce58b60`。）

### 5.2 诚实边界

- **同负载/同模型/同精度**：trace 相同（`raw/e5_trace.jsonl` sha256 与 005 `raw/e2_trace.jsonl` 一致，`matches_005_default_trace=true`）、模型同为 `Qwen2-0.5B`、精度 bf16；字段口径与 005 E2 相同（`runtime-events` + `aggregate`）。
- **硬件差异声明（非因果）**：E5 single 为单卡 RTX 4090（white，24564 MiB，同机 coordinator+worker）；E2 各臂为 Mac MPS + laptop RTX 4060 Laptop 8 GB 两域经 Tailscale。硬件、拓扑、显存、网络均不同——上表仅为同负载**描述性并列**，不构成因果结论（不能据此推出「同构 vs 异构」的因果倍率）。
- **n=1 无显著性**：每臂单次 4 请求运行；无重复/无置信区间；正文只可引用单次观测值。
- **同构多卡 TP**：sd-1/sd-2/a100-4x 本次不可达/模型不匹配 → blocked（不重试）；`docs/A100_VALIDATION_REPORT.md` 的 4×A100 7B 归档仅证明同构多卡可行，不当 E5 性能实测。
- **模型边界**：物理基线仅 Qwen2-0.5B；不跑 7B/3B 物理；NPU 无主机仅归档；不改 `harness/infra.yaml`；零 Rust 改动。
- **可达性范围**：3/4 后端 restored（MPS + CUDA white/laptop + HIP pearl，最小推理 smoke 三主机 ok）；NPU archived；sd-1/sd-2 ssh_timeout、a100-4x ssh_auth。
