# 第 5 章 实现与实验方法

本章说明实现栈与代码结构（5.1）、事件与指标口径（5.2）、实验矩阵与可复现协议（5.3）、硬件与拓扑（5.4）以及诚实边界约定（5.5）。贯穿本章的原则是「口径先于实验」：第 6 章的每一个数值都从 `docs/METRICS.md` 定义的字段、既有 `reports/<id>/summary.md` 与 `docs/thesis/claims.md` 读取，不新造字段、不补算缺失值。

## 5.1 实现栈与代码结构

| 组件 | 位置 | 语言 / 依赖 | 职责 |
|---|---|---|---|
| 控制面 | `rust/src/distributed/`（`coordinator.rs`、`scheduler.rs`、`policy.rs`、`admission.rs`、`capacity.rs`、`dispatch.rs`、`groups.rs`、`placement.rs`、`registry.rs`、`worker.rs`、`protocol.rs`） | Rust / Tokio / QUIC（`quinn`） | 请求入口（HTTP `/v1/completions` 与 CLI `InferenceJob`）、worker 注册与握手 v2、请求池队列、双重准入账本、CP degree 决策、弹性 CP 组生命周期、策略选择、trace / metrics |
| 数据面 | `rust/` 的 QUIC worker + `python/hcp_worker_sdk/`（`backend.py`、`bincode.py`、`quic_server.py`、`quic_control.py`、`quic_transport.py`、`handshake.py`、`types.py` 等） | Rust `tch-backend` / Python 3.9 | `Prefill` / `Decode` / `ReleaseRequest`（ring）与 004 的 `StandalonePrefill` / `StandaloneDecode`（CP=1）；worker 能力上报（容量、后端、链路提示） |
| 指标与驱动工具 | `experiments/bench/`（`trace_gen.py`、`schema.py`、`metrics.py`、`report.py`、`runtime.py`、`driver.py`、`capacity.py`、`overhead.py`、`wire.py`、`compare.py`、`synth.py`、`cli.py`） | 纯 Python 3.9 stdlib | trace 生成、事件校验、指标聚合、报告渲染、HTTP 驱动、E2/E3/E4 口径计算 |
| 离散事件仿真器 | `sim/`（`calibrate.py`、`engine.py`、`model.py`、`policy.py`、`sweep.py`、`validate.py`、`report.py`、`config.py`、`cli.py`） | 纯 Python 3.9 stdlib（`heapq`） | E7 校准、2 节点验证、五维 sweep、报告生成 |
| RL 调度原型 | `rl/`（`audit.py`、`rollout.py`、`rollout_mlx.py`、`learner.py`、`lora_torch.py`、`scheduler.py`、`events.py`、`remote.py`、`colocated_worker.py`、`e6.py`、`report.py`、`cli.py`） | 纯 Python 3.9 stdlib + 手写 torch LoRA（远端）+ ssh | E6 的版本 / 租约 / staleness 过滤、事件流 `rl-event-v0`、三臂编排与报告 |
| 论文一致性与复现包 | `thesis/`（`consistency.py`、`manifest.py`、`figures.py`、`cli.py`；FR-1104 / FR-1105 / FR-1202 / FR-1203） | 纯 Python 3.9 stdlib | `python3 -m thesis.cli check` 七条 fail-closed 规则；`reports/repro_manifest.json` + `reports/REPRO_MANIFEST.md` 的 9 报告 SHA-256 清单 |
| 实验脚本 | `scripts/run_cross_node_2domain_smoke.sh`、`scripts/run_scheduler_v1_smoke.sh`、`scripts/run_cp1_smoke.sh`、`scripts/run_e2_dispatch_compare.sh`、`scripts/run_e3_capacity_scan.sh`、`scripts/run_e4_overhead_analysis.sh`、`scripts/run_e5_homogeneous_baseline.sh`、`scripts/run_e6_rl_scheduling.sh`、`scripts/run_e7_simulator.sh`、`scripts/reproduce_thesis.sh` | bash 3.2 兼容（`set -euo pipefail`） | 每个实验一条命令；`PHASE=...` 分子阶段，`SKIP_*=1` 复用既有 raw |

**实验阶段的零 Rust 改动。** 005–010 各报告均记录「零 Rust 改动」：例如 005 用 `git diff 3f2b5cd..a456d6b -- rust/` 为空佐证 release 二进制沿用 004 构建（004 新增的 `model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject` 位于 `cfg(test)`，不进 release 二进制，`cargo test --lib` 261 passed 基线不变）。006（commit `16505edb`）、007（commit `9bc0387`）、008（基线 `fd9cd8c`）、009（基线 `797a108`）、010（基线 `0ed7fd8c`）的报告同样标注 `rust/` 未修改——实验阶段只新增 Python 口径工具、脚本、文档与报告，不改变已交付的 HCP 数据面与控制面行为。这是「同一个被测对象贯穿 E1–E7」的前提；论文的复现包（011）延续这一约束。

## 5.2 事件与指标口径

### 5.2.1 `bench-event-v1` 与 `bench-metrics-v0`

`docs/METRICS.md`（v0，2026-12-24，`002-bench-harness-v0` 交付物）是 E1–E7 的字段级契约，共 13 节：§1 诚实边界（未采集字段一律 `null`，报告渲染为 `n/a`，不估算、不插值、不伪造；夹具必须显式标记 `data_source=synthetic-fixture`）；§2 Trace JSONL（`request_id` / `arrival_ms` / `kind` / `prompt_tokens` / `max_output_tokens` / 可选 `slo_ttft_ms`、`slo_tpot_ms`）；§3 事件 JSONL；§4 指标精确定义；§5 E1–E7 → 指标字段映射；§6 报告模板；§7 合成夹具；§8 v0 非目标；§9–§13 依次为 E4 / E3 / E5 / E7 / E6 口径。

**事件 schema `bench-event-v1`**：必填 `v`（固定字符串）、`ts_ms`（int ≥ 0）、`request_id`（非空）、`event`（10 种枚举：`arrival`、`admitted`、`rejected`、`prefill_start`、`prefill_end`、`first_token`、`decode_start`、`decode_end`、`finished`、`error`）；可选 payload 为 `kind`、`domain`、`tokens`、`prompt_tokens`、`output_tokens`、`bytes_in`、`bytes_out`、`peak_mem_mb`、`inject_count`、`error`、`reason`。校验 fail-closed：未知字段、未知 event、版本不符、类型错误（bool 不算 int）、负值、空 `request_id` 一律抛 `EventValidationError`，错误信息带 `path:行号`。

**指标 schema `bench-metrics-v0`**：输入 trace + events，按 `request_id` 关联，trace 每条记录是分母基准。核心定义：

\[
\text{window\_ms}=\max(1,\ \max(ts\_pool)-\min(ts\_pool)),\qquad ts\_pool=\{\text{trace arrival\_ms}\}\cup\{\text{全部事件 } ts\_ms\};
\]

\[
\text{ttft\_ms}=\text{first\_token}.ts\_ms-\text{arrival\_ts},\qquad
\text{tpot\_ms}=\frac{\text{finished}.ts\_ms-\text{first\_token}.ts\_ms}{\text{output\_tokens}-1};
\]

\[
\text{goodput\_per\_s}=\frac{\text{slo\_met}}{\text{window\_ms}/1000}.
\]

分位采用线性插值（`rank = (n−1)·p/100`）。SLO 判定：trace 提供 `slo_ttft_ms` 则要求 TTFT 可计算且不超阈值，提供 `slo_tpot_ms` 同理；未提供的维度不约束；两个都未提供视为满足；**fail-closed**：提供了阈值但对应指标为 `null`（无法评估）或超阈值 → 记 `slo_violated`。缺 `first_token` 的请求不进 TTFT 样本（`notes.ttft_excluded` 加 1），缺 `finished` 或 `output_tokens ≤ 1` 的不进 TPOT 样本。由于 short 请求通常不带 SLO，按此语义 finished 即计 `slo_met`，因此 E2 的 goodput 分子包含 2 条 short 请求（第 6.2 节如实标明）。

### 5.2.2 实测事件的映射与「不伪造」规则

E2 的 `bench-event-v1` 由 coordinator trace 推导（`experiments/bench/runtime.py`），映射为：`arrival` ← `enqueued_elapsed_ms`；`admitted` ← `group_formed_elapsed_ms`（0 回退 `prefill_accepted_elapsed_ms`）；`first_token` ← `prefill_accepted_elapsed_ms`（**不用** `first_token_elapsed_ms`——后者在首个 decode step 返回后打点，对应第 2 个 token）；`finished` ← `completed_elapsed_ms`，`output_tokens = decode_steps + 1 = 2`。时钟对齐 `offset = min(trace arrival_ms) − min(matched enqueued_elapsed_ms)`，三臂分别为 −1529 / −1788 / −1398 ms。trace 无独立 prefill/decode 阶段坐标与线上字节，因此**不发** `prefill_start`/`prefill_end`/`decode_start`/`decode_end`，不写 `bytes_in`/`bytes_out`，`resources.peak_mem_mb / bytes_in / bytes_out / inject_count` 一律 `n/a`。005 三臂各产出 16 条事件（matched 4 / skipped 0），全部通过 `validate_event`。

### 5.2.3 专用口径与 `rl-event-v0`

- **E4**（`e4-overhead-v0`）：传输字节只来自 ring worker 日志的 `[ring_attention] round R layer L: received micro_block i/k, B bytes` 与 `Phase 2 summary` 两行配对；带宽标定用实测 `(bytes×micro_blocks, recv_ms×micro_blocks)` 点做**过原点最小二乘**，单位 `kbytes_per_s = 10^3 B/s`（注意非 KiB/s），`avg recv=0.00ms` 的舍入层剔除并计数。
- **E3**（`e3-capacity-v0` / `e3-checks-v0`）：单位 MiB = 1,048,576 B；`worker_tickets_mib(raw, reserve) = max(0, raw − reserve)`；分片与冻结 decode 账本与 `rust/src/capacity.rs::allocate_by_capacity`、`admission.rs` 同构；`capacity-check` 解析 coordinator 三类日志行逐字段复算，`mismatches>0` 非零退出。
- **E5**（`e5-audit-v0` 等）：`status ∈ {restored, blocked:<reason>, archived}`；`three_of_four = |restored_backends ∩ {mps, cuda, hip}| ≥ 3`；single / homog 复用 005 的 `runtime-events` + `aggregate`。
- **E7**（`e7-calibration-v0` / `e7-validation-v0` / `e7-sweep-v0`）：`data_source=simulator:e7-discrete-event`；误差字段 9 项（`window_ms`、`throughput.goodput_per_s`、`throughput.slo_met`、`latency.ttft_ms.p50`、`latency.ttft_ms.p99`、`latency.tpot_ms.p50`、`counts.finished`、`counts.rejected`、`counts.long_accepted`）；缺 raw 的节写 `skipped`。
- **E6**（`rl-audit-v0` / `rl-run-v0` / `rl-event-v0`）：8 类事件 `lease_grant` / `lease_release` / `rollout_start` / `rollout_finish` / `sample_discard_stale` / `learner_step_start` / `learner_step_finish` / `version_publish`；`seq` 从 0 严格递增、`ts_ms` 非降（`rl.events.validate_stream`）；`lag = current_version − policy_version ≤ max_staleness` 接受并计入 `staleness.histogram`，否则丢弃并记 `sample_discard_stale`；`samples_per_s = accepted / (window_ms/1000)`；`learner.utilization = busy_ms / window_ms`；reward 规则为「最后一个整数 == a + b」。007 三臂事件流行数分别为 2128 / 2224 / 2272，重放逐 kind 计数与 run json 一致。

## 5.3 实验矩阵与可复现协议

### 5.3.1 实验矩阵（E0–E7）

| 实验 | 报告 | 脚本 | 主要对照臂 / 观测量 | data_source | 主张 |
|---|---|---|---|---|---|
| E0 最小复现 | `reports/m0.3-two-domain-smoke/summary.md` | `scripts/run_cross_node_2domain_smoke.sh` | 两域 ring 最小可运行（1 请求、256 prompt tokens、3 decode、24 层） | measured | C-01 |
| E1 正确性 + fail-closed | `reports/003-scheduler-v1-smoke/summary.md`、`reports/004-cp1-smoke/summary.md` | `scripts/run_scheduler_v1_smoke.sh`、`scripts/run_cp1_smoke.sh` | G1 两域 ring vs 单机 golden；G3 CP=1 vs golden；超容量拒绝 | measured | C-02、C-03、C-04、C-20 |
| E2 调度对照 | `reports/005-e2-dispatch-comparison/summary.md` | `scripts/run_e2_dispatch_compare.sh` | 同一 trace 三臂 ring / cp1 / adaptive：goodput、TTFT、TPOT、window | measured | C-05、C-06、C-18 |
| E3 容量边界 | `reports/008-e3-capacity-scan/summary.md` | `scripts/run_e3_capacity_scan.sh` | 准入 ceilings 模型级；5 份日志 27 条账本核对；7 档物理探针 | model-level + measured | C-07、C-08 |
| E4 开销与带宽 | `reports/006-e4-overhead-bandwidth/summary.md` | `scripts/run_e4_overhead_analysis.sh` | 005 ring raw 复用：phase breakdown、recv/compute、GQA wire、带宽标定与 crossover | measured + model-level | C-09、C-10 |
| E5 同构基线 | `reports/009-e5-homogeneous-baseline/summary.md` | `scripts/run_e5_homogeneous_baseline.sh` | 后端可达性审计；white RTX 4090 单域同负载基线；同构多卡 blocked | measured | C-11、C-12 |
| E6 RL 调度 | `reports/007-rl-scheduling/summary.md` | `scripts/run_e6_rl_scheduling.sh` | 三臂 A/B/C：samples/s、利用率、staleness 直方图、eval 曲线 | measured | C-13、C-14、C-15 |
| E7 仿真 | `reports/010-e7-simulator/summary.md` | `scripts/run_e7_simulator.sh` | 校准、2 节点验证误差、五维 sweep（66 点）、策略对照（6 行） | simulator | C-16、C-17、C-19 |

### 5.3.2 报告、commit 与 SHA-256

每个实验目录入库的是 `summary.md` 与 `cmd.txt`（以及 006 的 `raw/e4_overhead_report.md` 副本等文本产物）；`raw/` 一律被 `.gitignore` 的 `reports/**/raw/` 忽略、不入库。每份报告记录入库 commit，`claims.md` 的每条主张都绑定「报告路径 + 短 commit + 关键数字 + data_source + 诚实边界」，S11-4 的 `python3 -m thesis.cli check` 会逐条断言关键数字逐字出现在对应 summary 中。E7 报告记录三个 raw（calibration / validation / sweep）的 SHA-256，并在 `e7-calibration-v0` 的来源表中锁定 6 个上游 raw 来源（005/009/006）的相对路径与 SHA-256。

### 5.3.3 一键复跑入口

每个实验脚本支持分阶段与整链：E2 `PHASE=all bash scripts/run_e2_dispatch_compare.sh`；E3 `PHASE=model|probe|analyze|all`；E4 `SKIP_RING=1 PHASE=analyze`（复用 005 raw）；E5 `PHASE=audit|smoke|single|homog|analyze|all`；E6 `PHASE=audit|e6|analyze|all`；E7 `PHASE=calibrate|validate|sweep|analyze|all`（只读本地 raw，不触网）。全论文级复现入口为 `bash scripts/reproduce_thesis.sh`（FR-1106）：

- `MODE=verify`（默认，离线、不改 tracked）：`thesis.cli manifest --check` → `thesis.cli check` → `thesis.cli figures --check` → `py_compile` thesis/bench/sim/rl → `unittest`（bench、sim、rl、thesis）→ 关键脚本 `bash -n`；
- `MODE=experiments`：E7 通过 `REPORTS_ROOT=<tmp>/repro_reports PHASE=all bash scripts/run_e7_simulator.sh` 离线重跑（前置：本地 gitignored `reports/005-e2-dispatch-comparison/raw` 存在，否则记 `blocked:no_local_raw`）；E2–E6 只有 `RUN_REMOTE=1` 才触发真机，否则记 `blocked:<reason>`；结果写 `repro_run.json`（schema 含 `git_head`、`python`、`uname`、`started_at`、`finished_at`、`results[{id,status,reason,command,exit_code,duration_ms}]`）；`blocked` 不伪装成通过，全部跑完 exit 0。细节见第 6.8 节与附录 A。

## 5.4 硬件与拓扑

| 主机 | 后端 | 设备 | 在论文中的角色 |
|---|---|---|---|
| local-mac | mps | Apple Silicon（MPS；MLX 0.32.2 用于 E6 rollout） | 异构两域 worker0（coordinator 所在机，8192 MiB）；E6 的异构 rollout lane |
| laptop | cuda | RTX 4060 Laptop 8 GB（8188 MiB 标称；握手动态 6107–6605 MiB） | 异构两域 worker1（经 Tailscale）；E6 的 CUDA rollout lane（无 peft，手写 LoRA 注入） |
| white | cuda | RTX 4090（24564 MiB；capacity 22406 / effective 20870 MiB） | E6 learner；E5 最强单域基线 |
| pearl | hip | AMD Radeon RX 9060 XT（gfx1200，ROCm） | 后端可达性审计（restored）；E6 的 HIP 候选未参跑 |
| sd-1 / sd-2 | cuda | 4×4080 SUPER | E5 同构多卡候选：`blocked:ssh_timeout` |
| a100-4x | cuda | 4×A100-SXM4-40GB（仅 7B 模型） | E5 同构多卡候选：`blocked:ssh_auth`，仅作归档边界引用 |
| npu | npu | 无主机 | `archived`；归档证据只作边界引用 |

- **可达性审计**（009，C-11）：`restored_backends=['cuda','hip','mps']`、`three_of_four=True`；smoke 最小推理 white 4439 ms / laptop 3908 ms / pearl 6963 ms。
- **动态握手与 reserve**：容量一律以握手值为准（`GET /workers`），远端 GPU 空闲显存波动导致 domain1 在 6325–6505 MiB 间变化；有效容量 = 握手容量 − `reserve_mb`，生产默认 1536 MiB（激活 workspace 预留）。003/004 的冒烟为了在 axum 2 MiB JSON body 上限内触发容量边界，临时把 reserve 调到 5600 / 6000 MiB（200k body 0.90 MB、250k body 1.13 MB），生产默认未改。
- **网络**：两域与 004/005/008/009 的主机经 Tailscale 互连，实测中继带宽仅 0.1–0.2 MB/s——它是 ring 路径时延的主导因素，也是「不做 200k 物理 ring run」的直接原因。008 探针使用端口 18191，009 使用 29910–29912 / 18192（与 005 的 29710–29712 / 18190、008 的 29810–29812 不冲突）。
- **归档证据**：`docs/A100_VALIDATION_REPORT.md`（2026-06-13，4×A100 7B 单节点与 4-domain ring）与 `docs/HETERO_FEASIBILITY_EVIDENCE.md` 中的 R1–R8 只作 archive 级边界引用，不进入任何实测表格；E5 的可达性审计另记录 36 条 archived_evidence。

## 5.5 诚实边界约定

1. **四级来源标注**：`measured`（真实运行实测）/ `simulator`（离散事件仿真，`data_source=simulator:e7-discrete-event`）/ `model-level`（容量模型、带宽线性模型或单测级的模型推导）/ `archive`（历史归档，仅作边界引用）。第 3、4、6 章的每个数字与表格都标明来源级别；模型级结论不写成实测，仿真结论不写成实测。
2. **不估算、不插值、不伪造**：缺字段为 `null` / `n/a`；缺 raw 的报告节写 `skipped`；探针失败即停、不重试不隐藏；`beyond_model_context=true` 只表示账本结果，不代表模型可处理（超 Qwen2-0.5B `max_position_embeddings = 131072`）。
3. **单 seed n=1 的表述规范**：所有实测对照均为单次运行、无重复、无置信区间、无统计显著性；正文只引用单次观测值，并明确写「描述性并列、不作因果结论」。
4. **「不能宣称」清单**：不宣称替代同构集群；不宣称 200k/1M 超长上下文已物理交付；不宣称 adaptive 在 E2 中更快（单次差异来自运行顺序 / 并发配对 / 容量抖动）；不宣称 RL 算法创新（手写 LoRA + GRPO-lite，仅验证调度原语）；不把 `single_4090` 的 `self_consistency=true` 当作样本外精度；不把「容量墙不生效（adaptive ≡ cp1）」写成「CP 必须」。
5. **引用纪律**：正文数字只引用既有 `reports/<id>/summary.md` 与 `docs/METRICS.md`，并与 `docs/thesis/claims.md` 一致；外部文献以 `[n]` 编号引用（对应 `docs/thesis/references.md`，元数据经公开检索核对，不写卷期页码）；不改 `docs/paper/` 历史草稿。
