# 000 thesis-program — 技术方案

## 1. 系统分层

```
                    ┌──────────────────────────────────────────┐
                    │  调度器 Scheduler（新，Rust，coordinator 内/旁）  │
                    │  资源注册 · 队列 · 准入 · CP degree 决策       │
                    │  弹性组生命周期 · SLO 策略 · RL 配额           │
                    └───────────────┬──────────────────────────┘
                                    │ WorkerCommand / 控制面（QUIC）
      ┌─────────────────────────────┼─────────────────────────────┐
      ▼                             ▼                             ▼
 抽象 worker A（域内同构）     抽象 worker B（单卡）        抽象 worker C（同构 TP）
  └─ 精确 CP ring（现有 HCP 协议/传输，跨域异构） ─┘
                                    │
                    RL：rollout 池（异构，生成）⇄ learner 组（同构，更新）
                        样本队列 + LoRA adapter 版本/租约
```

- **资源池/抽象 worker**：沿用 HCP 现有 domain 概念；增加能力描述（capacity、backend、link profile）与租约字段。
- **请求入口**：沿用 coordinator 的 HTTP/CLI 与 `InferenceJob`；新增调度元数据（SLO、最大长度、估计 KV）。
- **准入与容量模型**：`capacity.rs` 已有 `allocate_by_capacity`；新增 workspace + KV（P/D 两侧）估算，并以实测（30k mc16/mc32、Qwen2 0.5B/7B）校准。
- **弹性 CP 组**：组 = (request_id, worker 子集, chunk 划分, 生命周期状态)；完成后发送 ReleaseRequest、释放 ledger 与组。P1 的 preemption metadata 修复与 QUIC fail-closed 是其前提（001）。
- **调度策略接口**：`trait SchedulingPolicy { fn decide(&self, state) -> Decision }`，实现 FCFS / 容量贪心 / SLO-aware；配置可切换，便于对照实验。
- **RL 扩展（后期）**：不修改 HCP 核心协议；rollout 用现有推理路径（可经 HTTP/worker 调度器），learner 用独立训练进程（PyTorch + LoRA），中间用样本队列 + 版本化 adapter 文件；调度器只管角色配额与版本租约、staleness 上限。

## 2. 代码落点（主仓 hetero-cp-ringattn）

| 模块 | 作用 | 状态 |
|---|---|---|
| `rust/src/distributed/coordinator.rs` | 请求处理、reservation ledger、批调度入口 | 已有；G0 修复 + 调度器接入点 |
| `rust/src/distributed/scheduler.rs` | 当前批调度（FIFO active 集） | 已有；策略化扩展 |
| `rust/src/distributed/placement.rs` | 未挂载草稿 | 不参与 G0；后续决定重写/删除 |
| `rust/src/distributed/protocol.rs` | Worker 命令/响应 | 已有；必要时扩展 |
| `python/hcp_worker_sdk/` | Python worker（QUIC/环） | 已有；G0 修复（None 语义、ReleaseRequest） |
| `hcp-vllm-plugin/`（独立仓库） | vLLM 块环形/文件连接器 | 已有；G0 修复（握手身份、preempt 元数据） |
| `experiments/`（规划） | 论文实验脚本与原始产物入口 | 新建（M1 起） |
| `sim/` | 离散事件调度仿真器（E7） | 已建（010，2026-12-25；纯 Python stdlib） |

## 3. 里程碑与实验矩阵

- **M0 可信基座**：`001-g0-fail-closed` 完成；bench harness（工作负载生成器、统一 metrics、日志格式）落地。
- **M1 调度器 v1**：资源注册、准入、请求池 CP=1、弹性 CP 组生命周期；两域（Mac MPS + laptop 4060）跑通；G1/G2 实验。（003 承接控制面；每请求 CP=1 单域数据面拆到 004，见 `003-scheduler-v1/plan.md` §4。）（2026-12-25 完成：M1.1–M1.4 由 003 交付控制面与两域记录 `reports/003-scheduler-v1-smoke/`；G2 为模型级证据；004 交付每请求 CP=1 单域数据面、域互斥与多域并发，两域冒烟 + G3 logits 记录 `reports/004-cp1-smoke/`（adaptive 长请求 ring 回退为模型级证据）。）
- **M2 对照与边界**：策略对比、开销分解、带宽敏感、容量边界、同构基线、仿真器 sweep；尽量恢复更多后端做外部效度。（2026-12-25 005 完成 E2 调度策略对照：runtime bench 事件生产者 + trace 驱动 HTTP 驱动器 + 两域 ring/cp1/adaptive 三臂同 trace 实测，报告 `reports/005-e2-dispatch-comparison/summary.md`；2 域下固定 CP=2 ≡ ring，adaptive 在小负载 ≡ cp1，单次小样本无显著性；2026-12-25 006 完成 E4 开销分解与带宽敏感：对 005 S5-4 ring raw 做阶段分解与逐层 recv vs compute 分解、GQA wire 7× 膨胀核对（expanded_matches=True）、实测标定带宽模型扫描与 crossover（模型口径，非物理限速注入），报告 `reports/006-e4-overhead-bandwidth/summary.md`，零 Rust 改动；2026-12-25 008 完成 E3 容量边界扫描：离线准入容量扫描（Qwen2-0.5B 几何 raw=[8192,6505]/reserve 1536：CP=1 ceiling 567,977 / ring 均分 848,041（1.4931×）/ ring capacity-aware 991,998（1.7465×）tokens；动态握手重算 567,977/862,037/998,996（1.7589×））+ 5 份真实准入日志 27 条逐字段复算 mismatches=0 + 两域 CP=1 物理探针扩展 ladder 512..32,768 7/7 成功（prefill 5.2s→358.9s 近似逐档翻倍），报告 `reports/008-e3-capacity-scan/summary.md`，零 Rust 改动；三类墙分开（准入账本墙 ≫ 模型上下文墙 131072 ≫ 物理可达墙），>32,768/批量并发/CP=2 ring 为模型口径；2026-12-25 009 完成 E5 同构基线：3/4 后端可达性审计（mps local-mac + cuda white 4090 / laptop 4060 + hip pearl gfx1200 restored 且最小推理 smoke 通过 4439/3908/6963 ms；npu archived；sd-1/sd-2 ssh_timeout、a100-4x ssh_auth 仅 7B）+ white RTX 4090 最强单域同负载基线（同 005 trace sha 61c6a6cc：goodput 1.9259/s、TTFT p50 24.50 / p99 186.14 ms、TPOT p50 13.00 ms、4/4 slo_met 4）+ 同构多卡 blocked 不重试（归档 docs/A100_VALIDATION_REPORT.md 仅作同构多卡可行边界），报告 `reports/009-e5-homogeneous-baseline/summary.md`，零 Rust 改动；E5 vs E2 仅同负载描述性并列（硬件/拓扑不同非因果，n=1）；2026-12-25 010 完成 E7 离散事件调度仿真器：校准 3 profiles + ring/capacity（FR-1001）、离散事件引擎（FR-1002）、2 节点验证误差 4 臂（FR-1003）、五维 sweep 66 点 + policy 表 6 行（FR-1004）、报告 `reports/010-e7-simulator/summary.md`（6 节）+ `docs/METRICS.md` §12（FR-1005），零 Rust 改动；模型级（单 seed、无显著性），adaptive ≡ cp1 因容量墙不生效，ring 在扫描带宽内 TTFT 始终劣于 cp1（@50000 kB/s 仍 372.8×），hetero 衰减 2.65×，policy 表 6 行相同因基准负载轻。）
- **M3 RL 扩展**：解耦 rollout/learner 调度 + adapter 版本/租约 + staleness；0.5B/1.5B LoRA 小规模 RL 三组对照。（2026-12-25 007 完成 E6 RL 调度：零 Rust 改动（纯 Python 3.9 stdlib `rl/` + ssh 远端脚本）；FR-701 4 主机审计 4/4 restored（white cuda / laptop cuda / local-mac mps·mlx / pearl hip），base task `small_add` pass_rate 0.21875（signal=true）；FR-702 `rl-event-v0` 8 类事件 + lease/版本/`lag=consume_version−policy_version ≤ max_staleness` 过滤（否则 `sample_discard_stale`）+ 配额与重放；FR-703 三臂实测（Qwen2-0.5B、16 步、samples_per_step 64、单 seed，手写 torch LoRA + GRPO-lite）：A co-located 同构 samples_per_s 13.7894 / util 0.0136 / staleness 恒 0；B 解耦同构（laptop cuda rollout ∥ white learner）0.7603 / 0.4338 / hist {0:544,1:480}；C 解耦+异构（CUDA+MPS/MLX 池 2 lanes 动态 pull，backpressure 128）1.773 / 0.979 / hist {0:64,1:192,2:720} + 48 discard lag3 + short step 16；三臂 eval 0.21875→0.8125，报告 `reports/007-rl-scheduling/summary.md`（6 节）+ `docs/METRICS.md` §13；诚实边界：单 seed n=1 无显著性、三臂多因素并列非因果、1.5B 未就位 not_available、rollout 走 ssh base64 非 HCP 数据面、A busy_ms 仅计 learner update。）
- **M4 论文与复现包**：写作、图表、脚本、SHA-256 清单。（2026-12-26 011-thesis-repro 完成，011 closed：M4.1 交付 `docs/thesis/outline.md`（11 章 + 验收映射 5/5）+ `docs/thesis/claims.md`（C-01..C-20）+ `docs/thesis/chapters/` 11 个章节文件（初稿，E1–E7 数值与报告一致，文献占位）+ `thesis/` 校验工具（`thesis-consistency-v0` 六规则，`python3 -m thesis.cli check` exit 0：20 claims / 127 numbers_checked / 验收 5/5 / 11 章一致 / 9 引用不断链）；M4.2 交付 `reports/REPRO_MANIFEST.md` + `reports/repro_manifest.json`（`repro-manifest-v0`，9 报告 SHA-256 + commit）与 `scripts/reproduce_thesis.sh`（`MODE=verify` 5/5 PASS：manifest check + thesis check + py_compile 62 文件 + unittest thesis 26 / bench 166 / sim 168 / rl 99 + bash -n 9 脚本；`MODE=experiments`：本机 E7 复跑 ran 630 ms、E2–E6 blocked:remote_disabled，写 `repro_run.json`，tracked 零改动）；零 Rust 改动；S11 链 `85ddd2f`/`9a321ef`/`3751c80`/`311027f`/`b532d1b`/`b987b9f` + S11-Z 本 commit；诚实边界：章节为初稿非终稿、文献全占位、raw 不入库、单 seed 无显著性）

实验矩阵（论文评测对应）：

| 组 | 对照臂 | 主要观测 |
|---|---|---|
| E1 正确性 gate | 单域 golden vs 2/3/4 域精确 CP | logits/argmax 差、注入计数、负对照 |
| E2 调度策略 | 静态大 ring / 仅 CP=1 池 / 池+固定 CP=2 / 池+自适应 CP | 混合负载 goodput、TTFT P50/P99、长请求成功率 |
| E3 容量边界 | 1 域 vs 2 域 CP；30k 及更长扫描 | 成功率、峰值显存 vs 模型 |
| E4 开销分解 | GQA wire 膨胀修正前后、LAN vs 限速链路 | 传输字节、阶段耗时、CP 阈值曲线 |
| E5 同构基线 | 最强单域、同构多卡 TP（如可得） | 同负载对照 |
| E6 RL 调度 | co-located 同构 / 解耦同构 / 解耦+异构 rollout | samples/s、learner 利用率、staleness 分布、reward–steps |
| E7 仿真 sweep | 离散事件仿真器（实测校准） | 策略空间全景 + 2 节点真实验证误差 |

## 4. 验证策略

- 每个代码任务：`cargo test`（本地需 `touch rust/build.rs` 若 build-script 路径陈旧 + `HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib`）；Python 侧 `python -m py_compile` + 单测（若有）。
- 实验任务：脚本 + 原始输出落 `reports/`，结论摘要写入图记忆并引用 commit。
- 所有对照必须写完「同负载、同模型、同精度」约束。

## 5. 风险与回退

- 远程异构硬件不可达：以本机 + laptop 两域为主；仿真器补对照数量；历史四后端证据按归档+scope 限定使用。
- 调度器工程膨胀：策略接口最小化；先做请求池 CP=1 + 单弹性组，后做抢占/优先级。
- RL 变量过多：先打通「解耦 + 版本租约」的吞吐实验，再做小规模收敛对照；时间不足可降级为原型章。
- 回退：每个特性独立 spec 目录；未通过验收的改动不合入、不写入论文结论。
