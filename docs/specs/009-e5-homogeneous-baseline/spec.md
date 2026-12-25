# 009 e5-homogeneous-baseline — E5 同构基线：后端可达性审计（3/4 后端）+ 最强单域/同构多卡同负载对照 + 归档证据边界

状态：closed（2026-12-25 开启并完成）
来源：`docs/specs/000-thesis-program/tasks.md` M2.4（同构基线与外部效度 E5：尽力恢复 3/4 后端；否则标注归档证据边界）+ 000 plan 实验矩阵 E5 行（最强单域、同构多卡 TP 如可得，同负载对照）+ `docs/METRICS.md` §7 E5 行（与 E2 相同字段；`meta.hardware/model/params` 标注臂别；不可得时以归档证据边界说明）+ 005 E2 默认 trace / 口径（`reports/005-e2-dispatch-comparison/`）+ `harness/infra.yaml`（主机与路径清单）+ `docs/A100_VALIDATION_REPORT.md`（4×A100 同构 7B 归档）。

## 1. 问题

- E2（005）只在两域**异构**部署（Mac MPS + laptop RTX 4060）上对照了调度策略（ring / cp1 / adaptive）；**没有同构基线**：同一负载、同一模型、同一精度下，最强单域 GPU（如 RTX 4090）或同构多卡（4×4080 / 4×A100）跑同样 trace 的 goodput/TTFT 是多少？没有它，论文无法回答「异构相对同构差多少、何时值得 CP」。
- HCP 的四后端（NPU / CUDA / HIP / MPS）早先有正确性 / 长上下文证据归档（`reports/npu-2domain-atomgit-*`、`reports/pyring3-npu-cuda-hip-*`、`reports/pyring4-npu-cuda-hip-mps-*`、`reports/2domain-{cuda-hip,mps-hip}-*`、`docs/A100_VALIDATION_REPORT.md`），但**当前可复跑范围从未盘点**：本机 MPS、laptop 4060 / white 4090 CUDA、pearl RX 9060 XT HIP 是否可达可用？NPU / sd-1 / sd-2 / a100-4x 是否不可达（仅归档）？外部效度需要一张诚实、带证据的可达性表。
- 001–008 均未产出任何同构基线实测；E5 在 000 tasks M2.4 一直未开规格。

## 2. 用户与场景

- 论文作者：E5 一节需要（a）四后端可达性审计表（哪些 restored / blocked / archived + 依据），（b）同负载（005 E2 默认 trace：seed=7, n=4, long_ratio=0.34；Qwen2-0.5B；reserve 1536 MiB；fcfs）下最强单域基线的 goodput / TTFT p50/p99 / TPOT / completed，（c）同构多卡 TP（如可得）或 blocked 记录与归档边界。
- 复现者：`PHASE=audit` 只读（本机 + ssh 探测）即可复跑后端可达性审计；`PHASE=single` 在可达 CUDA 主机上复跑最强单域基线。
- 审稿/答辩：所有「同构 vs 异构」语句必须有同负载、同模型、同精度约束与硬件差异显式声明，不把不同硬件的对照写成因果结论。

## 3. 功能需求（FR）

- **FR-901 后端可达性审计（3/4 后端恢复）**
  - 脚本 `scripts/run_e5_homogeneous_baseline.sh` 的 `PHASE=audit`：只读探测后端矩阵并写 `raw/e5_backend_audit.json`（schema `e5-audit-v0`）：
    - MPS：本机 Mac（`uname`、release 二进制、`Qwen2-0.5B` 模型目录、`torch` MPS 可用性/apple 设备）；
    - CUDA：`laptop`（100.96.154.1，RTX 4060）、`white`（100.118.253.68，RTX 4090）、`sd-1`（100.64.0.93）、`sd-2`（100.64.0.94，各 4×4080 SUPER）、`a100-4x`（223.109.239.30:25412，4×A100）——ssh 可达（`BatchMode=yes ConnectTimeout`）、`nvidia-smi` 设备、模型目录、release 二进制、git HEAD；
    - HIP：`pearl`（100.111.242.55，RX 9060 XT gfx1200）——`rocminfo` / 设备、模型目录、release 二进制；
    - NPU：不在 `harness/infra.yaml`（无主机）→ 归档引用。
  - 每后端/主机 `status ∈ {restored, blocked:<reason>, archived}` 与证据字段（host、device、model_present、binary_present、error）；`restored` 口径 = ssh 可达且设备/模型/二进制齐备（最小推理 smoke 通过更佳，失败记 blocked 不伪造）。
  - 3/4 后端口径：MPS、CUDA、HIP 三类中至少恢复并给出证据即满足「3/4 后端」；NPU 与不可达主机仅作归档边界引用（列出归档报告路径，不当作 E5 实测）。
  - 最小后端起跑证据（可选但尽力）：对 CUDA white / HIP pearl 尝试最小推理 smoke（如 `--infer-prompt` 短 prompt 2 tokens 或最小服务握手），记录 exit/耗时/失败原因（失败即 blocked）。
- **FR-902 最强单域基线（E5a）**
  - 同负载（005 E2 默认 trace 定义原样复用：`TRACE_SEED=7, NUM_REQUESTS=4, LONG_RATIO=0.34, SHORT_PROMPT 32-48, LONG_PROMPT 96-128, SHORT/LONG_OUTPUT 2, ARRIVAL_RATE_PER_S=1.0, fcfs`）、同模型（Qwen2-0.5B）、同精度（沿用 worker 现有默认精度，报告如实记录）下，在**最强可达单域**跑 coordinator + 单 worker CP=1 服务：
    - 首选 `white`（RTX 4090 24GB，CUDA）：git remote 同步源码 → 本地构建 release 二进制（`tch-backend` CUDA，按 infra.yaml 环境）→ 启动 coordinator + 1 worker → `experiments.bench.cli drive` 同 trace → `/metrics` + runtime-events + aggregate + bench report；
    - 回退 `laptop`（RTX 4060，CUDA）：沿用 004/005 本地 coordinator + 远端 worker1 单域模式（只起 1 个 worker）；构建/ssh/超时失败如实记录 `blocked`，退而记录下一可达单域，不伪造。
  - 产物：`raw/e5_single_*.json`（drive/responses/metrics/runtime-events/aggregate/bench）+ 报告 §3 表：goodput、TTFT p50/p99、TPOT、completed、arm 硬件标注。
- **FR-903 同构多卡 TP（E5b，如可得）**
  - 尝试同节点多卡同构（`sd-1`/`sd-2` 4×4080 SUPER 或 `a100-4x` 4×A100）：同 trace、同模型（a100 仅 7B 时注明模型差异，或不上 7B）跑 2/4-domain 同构 CP ring；
  - 节点不可达 / 构建失败 / 超时 → 写 `blocked` 记录（`.json`：host、reason、checked_at），**不重试刷结果**；归档引用 `docs/A100_VALIDATION_REPORT.md`（4-domain 7B 正确性与长上下文，仅证明同构多卡可行，不当 E5 性能实测）。
- **FR-904 报告与文档**
  - `reports/009-e5-homogeneous-baseline/{cmd.txt,summary.md}`（5 节：输入与拓扑、后端可达性审计表、最强单域基线、同构多卡/blocked、与 005 异构两域臂同负载对照表 + 诚实边界）；
  - `docs/METRICS.md` §11（E5 口径：同负载/同模型/同精度约束、E2 同字段对照、臂别 `meta.hardware/model/params` 标注、最强单域 vs 同构多卡 TP、不可得归档边界）；
  - 000 `tasks.md` M2.4 注记 009（收尾勾选）。

## 4. 非目标（明确不做）

- 不改 Rust 生产代码 / 协议 / worker（零 Rust 改动）；不重写 E2 驱动 / bench harness。
- 不把不同硬件（4090 vs MPS+4060）的对照写成因果结论：只作同负载描述性并列，显式声明硬件差异与非等价性。
- 不跑 7B / 3B 物理模型（物理基线沿用 Qwen2-0.5B；a100 7B 归档只引用）；不做统计显著性 / 多次重复。
- 不尝试 NPU 硬件恢复（无主机，仅归档）；不部署新集群、不改 `harness/infra.yaml`。
- 不做 E7 仿真器 / RL 调度（另开规格）。

## 5. 验收总则

- Python：`python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py` OK；`python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v` 全绿（不低于 008 基线 166 tests；若新增可测模块须补单测）。
- 脚本：`bash -n scripts/run_e5_homogeneous_baseline.sh` OK；`PHASE=audit` exit 0（离线只读，ssh 不可达记 blocked 不崩）；`PHASE=single` exit 0 或如实记录 blocked；`PHASE=analyze` exit 0。
- 报告含 commit、命令、数值表、硬件标注、同负载/同模型/同精度约束与诚实边界；`raw/` 不入库；零 Rust 改动。
- 每个任务一个 commit + tasks 勾选 + graph-memory 记 evidence（source 含 commit 与命令）。
