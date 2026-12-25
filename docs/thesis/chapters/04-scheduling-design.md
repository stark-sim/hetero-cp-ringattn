# 第 4 章 异构生态调度系统设计

本章给出异构生态调度系统的设计：设计目标与架构总览（4.1）、资源抽象与双重准入（4.2）、请求池 CP=1 与弹性 CP 组（4.3）、策略接口（4.4）、fail-closed 与资源释放（4.5）、RL 角色调度扩展（4.6）与离散事件仿真器（4.7）。设计按 `docs/specs/000-thesis-program/spec.md` 的 FR-1…FR-9 组织，各节给出对应规格与证据报告（相对路径 + 短 commit），数值与 `docs/thesis/claims.md` 一致，来源级别按实测 / 模型级 / 仿真 / 归档标注。

## 4.1 设计目标与架构总览

### 4.1.1 设计目标

面向显存不等、后端不同的加速器资源池，调度系统目标与 000 spec 的 FR 对应如下：

| 目标 | 内容 | FR | 主要证据（第 6 章） |
|---|---|---|---|
| 资源抽象 | worker 注册能力（容量、后端、链路提示）；域内同构 TP 可组成一个抽象 worker | FR-1 | 009 可达性审计（C-11） |
| 请求级并行 | 普通请求 CP=1，跨 worker 并行，互不共享 ring；混合负载不得互相阻塞 | FR-2 | 004 / 005（C-03、C-04、C-05） |
| 弹性 CP 组 | 每请求决定 CP degree ∈ {1..N}；组临时建立、完成释放；释放可从日志/计数观测 | FR-3 | 003 / 004（C-04、C-20） |
| 双重准入 | 同时核算 P 侧 KV/workspace 与 D 侧完整 KV；容量模型以实测校准 | FR-4 | 003 / 008（C-07、C-08） |
| fail-closed 与释放 | 错误、断连、块缺失、抢占/恢复不得静默接受部分结果；错误路径释放上下文与 KV | FR-5 | 001 / 004（C-20） |
| 开销可观测 | 逐请求记录传输字节、阶段耗时、注入计数；支持开销分解 | FR-6 | 006（C-09、C-10） |
| 策略可替换 | 队列/准入/CP degree/组生命周期以策略接口实现，至少三种可切换策略 | FR-7 | 003 / 005 / 010（C-05、C-06、C-17） |
| RL 角色调度 | rollout 与 learner 分离；权重/适配器版本切换、staleness 上限、角色配额 | FR-8 | 007（C-13、C-14、C-15） |
| 可复现实验 | 每实验一条脚本 + 原始产物 + 摘要 + commit / SHA-256 | FR-9 | 005 / 010（C-18、C-19） |

### 4.1.2 控制面与数据面

系统分为控制面与数据面（分层见 `docs/specs/000-thesis-program/plan.md` §1）：

```text
                 ┌───────────────────────────────────────────────┐
   HTTP / CLI →  │  Coordinator（Rust）                           │
                 │  WorkerRegistry · 请求队列 · 准入账本 · 策略     │
                 │  弹性 CP 组生命周期 · trace / metrics           │
                 └───────────────┬───────────────────────────────┘
                                 │ WorkerCommand / 控制面（QUIC）
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
  抽象 worker A           抽象 worker B            抽象 worker C
  （域内同构 TP）          （单卡）                  （同构 TP）
        └──────── 精确 CP ring（HCP 协议/传输，跨域异构）────────┘

  RL：rollout 池（异构，生成）⇄ learner 组（同构，更新）
      样本队列 + LoRA adapter 版本/租约（rl/，纯 Python stdlib）
```

- **控制面**（`rust/src/distributed/{coordinator,scheduler,policy}.rs`）：请求入口（HTTP `/v1/completions` 与 CLI `InferenceJob`）、资源注册、请求池队列、准入账本、CP degree 决策、弹性组生命周期、策略选择、trace / metrics 输出。请求元数据包含 `prompt_tokens`、`max_tokens` 与可选 SLO（`slo_ttft_ms` / `slo_tpot_ms`）。
- **数据面**（`python/hcp_worker_sdk/` + QUIC）：worker 以命令流接收请求，支持 ring 路径（`Prefill` / `Decode` / `ReleaseRequest`）与 004 新增的 CP=1 standalone 路径（`StandalonePrefill` / `StandaloneDecode`）；工作后端 `TchWorkerBackend` 与 `HcpRingAttentionBackend` 实现对应语义。Python worker SDK 对未实现的 standalone 命令标签（10/11）明确抛出 `NotImplementedError`（fail-closed）。
- **抽象 worker**：worker 能力描述包括 `domain_id`、`capacity_mb`、`backend`（cuda / rocm / mps / cpu / unknown）、`link_hint`（loopback / lan / tailscale / unknown）；握手 v2 使用 magic `HCPCAPS2` + payload_len + JSON，兼容 v1。域内同构张量并行可聚合为单个抽象 worker（000 plan 的 worker A/C；归档证据 R6/R7 记录了 NPU HCCL TP=2 与 NCCL 跨机抽象 worker 的可行性，作为 archive 级边界）。三类后端的可达性由 009 审计抽样：MPS + CUDA（white 4439 ms / laptop 3908 ms）+ HIP（pearl 6963 ms）共 3/4 后端 restored（C-11；`reports/009-e5-homogeneous-baseline/summary.md`，commit `6ed481b`）。
- **三类负载**：

| 负载 | 入口 | 资源形态 | 调度路径 |
|---|---|---|---|
| 短请求 | HTTP / CLI | 单域 CP=1 | 请求池直接派发到空闲域（第 4.3 节） |
| 长请求 | HTTP / CLI | 单域 CP=1（能容纳时）或弹性 CP 组（ring，跨全部域） | adaptive 探测：单域不可容且整环可容 → ring 组；双路径不可容 → 拒绝 |
| RL | `rl/` 编排器（独立于 HCP 数据面） | 异构 rollout 池 + 同构 learner | 角色配额 + adapter 版本/租约 + staleness 过滤（第 4.6 节） |

### 4.1.3 事件与可观测性

调度器以统一口径输出：`/metrics`（`total_requests`、`completed_requests`、`failed_requests`、`queued_requests`、`active_requests`、`rejected_requests`、`groups_formed`、`groups_released`、`groups_rejected`）、trace JSONL（每请求 `enqueued_elapsed_ms` / `group_formed_elapsed_ms` / `prefill_accepted_elapsed_ms` / `first_token_elapsed_ms` / `completed_elapsed_ms`、`cp_degree`、`prefill_hops`、`decode_hops`、`group_state`、`reject_reason` 等）与 `bench-event-v1` 事件（第 5.2 节）。006 的开销分解表明：实测两域 ring 的 worker 侧通信以 recv 为主，recv/compute 比 150.705–788.438、compute_share 0.001267–0.006592，GQA 展开 wire 膨胀 7×（512 → 3584 B/token/层），有效带宽标定 145.438 kB/s（n=186）；这些量是「开销可观测」与「何时 CP 更慢」判断的输入（第 3.6、6.4 节；`reports/006-e4-overhead-bandwidth/summary.md`，commit `7dd8ee0`）。

## 4.2 资源抽象与双重准入

### 4.2.1 Worker 能力注册与动态握手

按 003 FR-301，worker 注册 `WorkerCapabilities{domain_id, capacity_mb, backend, link_hint}`；握手 v2 在 v1 兼容基础上携带 magic `HCPCAPS2` 与 JSON 能力载荷。Coordinator 维护 `WorkerRegistry`，并在请求准入时使用「有效容量」：

\[
\text{effective\_capacity\_mb} = \text{capacity\_mb} - \text{reserve\_mb},
\]

默认 `reserve_mb = 1536`（激活 workspace 预留）；容量减预留使用饱和/哨兵语义（`u64::MAX` 哨兵保持不溢出）。实测中远端 GPU 的空闲显存会动态波动（例如 005 三臂握手 domain1 在 6325–6505 MiB 之间），因此容量一律以握手值为准，并在报告中如实记录。

### 4.2.2 容量几何

按 003 FR-302，每 token 每层 KV 字节数为

\[
\text{bptpl} = 2 \times n_{kv\_heads} \times d_{head} \times \text{elem\_bytes}.
\]

Qwen2-0.5B（24 层、14 heads、2 kv heads、head_dim 64、bf16）下 bptpl = 512 B/token/层，全层 12288 B/token；Qwen2.5-7B（28 层、4 kv heads、head_dim 128、bf16）下 bptpl = 2048 B/token/层（003 G2 单测的输入之一）。几何参数以 `KvGeometry` 表示，并由 `docs/CAPACITY_MODEL.md` 记录。

### 4.2.3 P 侧 / D 侧双重准入

对每个请求，调度器计算 `DemandEstimate`：各域 `p_kv_bytes_per_domain`（prefill 阶段 KV）、`d_kv_bytes_per_domain`（decode 阶段完整 KV）、`workspace_bytes_per_domain`（workspace，默认 1536 MiB）、`total_kv_bytes_per_domain` 与 `bytes_per_token_per_layer`。准入判定为纯函数：

\[
\text{active\_kv}[d] + \text{p\_kv}[d] + \text{d\_kv}[d] + \text{workspace}[d] \le \text{capacity\_bytes}[d]
\quad \forall d,
\]

**任一域越界即整体拒绝**（不部分接纳）。通过后以 `ActiveKvReservation` 原子预留账本，请求完成或失败时恰好一次释放。这一「P 侧 workspace + KV 与 D 侧完整 KV 同时核算」的合同正是 000 spec 的 FR-4 双重准入。

### 4.2.4 Capacity-aware 分片与容量边界

ring 组的 prompt 按 `allocate_by_capacity` 在各域间切分：以各域 tickets（有效容量）为权重，按最大余数法做确定性整数分配（平手按确定顺序）；均分只是 tickets 相等时的特例。ring 均分与 capacity-aware 两种口径在 E3 中对照：

- **模型级准入 ceilings（C-07）**：默认口径 raw capacities `[8192, 6505] MiB`、reserve 1536 MiB → tickets `[6,656, 4,969] MiB`。CP=1 单域 ceiling 567,977 tokens；ring 均分 848,041（1.4931×）；ring capacity-aware 991,998（1.7465×）。
- **动态握手重算（C-07）**：以实测握手 `[8192, 6587] MiB`（tickets `[6,656, 5,051] MiB`）重算，ring 均分 862,037、capacity-aware 998,996（1.7589×）。
- **账本核对（C-08）**：5 份真实 coordinator 日志（004 cp1、005 ring/cp1/adaptive、008 probe）共 27 条准入记录，由 Python 容量模型逐字段复算，mismatches=0，说明 bptpl / workspace / tickets / 分片 / D 侧 decode 账本 / 拒绝判定与 Rust 实现一致。
- **物理探针（C-08）**：两域 CP=1、`max_tokens=1` 单次顺序扫描 7 档 512..32,768 全部成功（prefill 5183.0 → 358898.0 ms，wall 5393.4 → 359831.3 ms）；超过 32,768 的档位无物理实测，仅为模型口径。
- **三类墙**：准入账本墙（CP=1 约 567,977 / ring 约 991,998 tokens，模型级）≫ 模型上下文墙（Qwen2-0.5B `context_limit = 131072`）≫ 物理可达墙（实测最高 32,768，单次 CP=1）。因此对 Qwen2-0.5B 而言，真实绑定约束是模型上下文 131072 而不是准入账本；超模型上下文的 `beyond_model_context=true` 仅为准入账本结果，不代表模型可处理。

来源：`reports/008-e3-capacity-scan/summary.md`（commit `58896cc`）；准入 ceilings 与带宽扫描为模型级，账本核对与探针为实测级（见第 6.3 节）。

## 4.3 请求池 CP=1 与弹性 CP 组

### 4.3.1 CP=1 单域数据面

按 004 FR-401，worker 协议在保持既有 `WorkerCommand` 变体序号 0..9 不变的前提下追加：

- `StandalonePrefill{request_id, chunk, seq_offset, position_ids, layer_kv_capacities}`：整条 prompt 单 chunk、`seq_offset=0`，各层置 standalone 后走本地 attention；可选 `layer_kv_capacities` 预留；
- `StandaloneDecode{request_id, token}`：恢复上下文中各层保持 standalone，执行一步 decode；
- 清理复用 `ReleaseRequest`，响应复用 `PrefillDone` / `DecodeDone` / `Error`。

trait 层新增默认方法 `standalone_prefill_request` / `standalone_decode_request`，默认实现返回 `Err`（不支持 standalone 的后端不得静默走 ring 交换，fail-closed）。`TchWorkerBackend` 的 `RequestContext` 增加 `standalone: bool`；`HcpRingAttentionBackend` 增加 `standalone` 字段与 `set_standalone`，`forward` 中 `use_decode_ring` 追加 `&& !self.standalone`，`ring_attention` 中 `effective_num_domains = if standalone {1} else {num_domains}` 且关闭 transport 分支，因果掩码仍按全局位置计算（与单域等价）。Python worker SDK 的解码器对 tag 10/11 明确抛 `NotImplementedError`。

### 4.3.2 域选择、域互斥与三种 dispatch 模式

按 004 FR-402/FR-403：

- **CP=1 单域准入**：`evaluate_standalone_demand` 以单元素切片复用 `evaluate_demand`（保持一字节越界、未知容量、溢出、零几何 fail-closed）。`select_cp1_domain` 在所有可行域中选择剩余 headroom 最大者（`headroom = capacity_bytes − workspace − active − total_kv`，平手取更小 domain id），返回 `Cp1DomainDecision::{Admissible{domain, estimate}, WaitForCapacity, NotAdmissible{reason}}`：当前活跃账本下都不可行但空账本可行 → `WaitForCapacity`；空账本也不可行 → `NotAdmissible`。
- **域占用互斥**：CP=1 请求占用其域直到完成释放，同一域同一时刻至多一个 CP=1 active 请求；ring 组占全部域。存在 ring active 请求时不得接纳 CP=1 请求，存在 CP=1 active 请求时不得接纳 ring 请求（候选保持 pending，等 active 清空）；`cp1` 模式下无空闲域时保持 pending，不拒绝。
- **dispatch 模式（CLI `--dispatch-mode ring|cp1|adaptive`，默认 `ring`）**：

| 模式 | 行为 | 拒绝条件 |
|---|---|---|
| `ring` | 不做 standalone 探测，全部请求走 ring 组（与 003 一致） | 整环不可容纳即拒绝 |
| `cp1` | 所有新请求只按 CP=1 单域派发 | 空账本下单域不可容纳即拒绝（`reason=capacity`，不回落 ring） |
| `adaptive` | 优先 CP=1（空账本单域可容纳入单域即可）；单域不可容纳且整环可容纳 → ring 组 | 双路径都不可容纳 → 拒绝 |

- **会话限制**：`keep_kv` / `append` 仅 ring 路径支持；`dispatch-mode != ring` 时带这些字段的请求立即拒绝（`reason=keep_kv_requires_ring`），不静默改语义。
- **账本与 trace**：CP=1 预留账本仅目标域非 0；完成后只向所属域发 `ReleaseRequest`；trace 记 `cp_degree=1`、`prefill_hops=decode_hops=0`（`decode_hops = layers × (cp_degree − 1)`）。

CP=1 路径的实测与模型级证据（004）：

- **无 ring 传输与并发**（C-04）：两短请求并发，CP=1 墙钟 wall=2993.2 ms ≈ max 2.951 s 而非 sum 5.901 s；两 worker 各 `StandalonePrefill`=1、`StandaloneDecode`=2、`ring Prefill`=0、`[ring_attention]` 行 0；同负载 ring 对照 wall=74092.6 ms（约 24.8×）。
- **超容量拒绝**（C-20）：CP=1 下 200000-token 请求入队探测即拒（无 worker 命令、`groups_rejected=1`）；adaptive 下 250000-token 请求双路径不可容亦拒（HTTP 200 + error 文案）。
- **adaptive 长请求回退的模型级证据**：单测输入 tickets `[2192, 505]` MiB：64-token prompt → `Cp1 { domain: 0 }`；200000-token prompt 单域需求 2457612288 B ≈ 2.29 GiB > 2192 MiB 任一单域不可容，capacity-aware ring 拆分 `chunks=[162551, 37449]`、`p_kv=[1997426688, 460173312]`、`d_kv=[19968, 4608]`、`total_kv=[1997446656, 460177920]` 两域均 ≤ tickets → `Ring`；250000-token prompt 双路径不可容 → `Reject`。**标签：模型级证据，不是 200k 物理 ring run**（Tailscale 实测带宽 0.1–0.2 MB/s，200k 的 ring KV 总量约 2.29 GiB，物理跑不可行）。

来源：`reports/004-cp1-smoke/summary.md`（commit `3f2b5cd`）。

### 4.3.3 弹性 CP 组生命周期与多域并发

按 003 FR-303，`GroupRegistry` 的组状态机为：

```text
Pending → Forming → Active → Releasing → Released
              └──→ Failed ←──┘
Pending → Rejected{reason}
```

- 不可容纳请求在入队前探测即拒（不占队列）；`/metrics` 增 `rejected_requests`、`groups_formed`、`groups_released`、`groups_rejected`；trace 增 `cp_degree`、`group_state`、`group_formed_elapsed_ms`、`group_released_elapsed_ms`、`reject_reason`；`cp_degree` v1 = 部署域数（004 为 CP=1 引入 `cp_degree=1`）。
- 弹性组「临时建立、完成释放」：请求完成后向全部域广播 `ReleaseRequest`（CP=1 只向所属域）、释放账本、组状态迁移到 `Released`，资源回到池中；`GET /metrics` 可观测 `groups_formed` / `groups_released` 计数。
- 多域 CP=1 并发（004 FR-404）：同一调度轮内可为多个空闲域选出多个 CP=1 候选（按策略依次选择、按已选集合预扣账本、每域至多一个）；先向全部目标域发送 `StandalonePrefill`，再按域序收集 `PrefillDone`；`decode_iteration` 同理先发后收，使不同 worker 进程真正并行计算。任一失败只影响该请求（fail-closed + 单域释放），其余继续。

### 4.3.4 E2 两域三臂同 trace 对照（实测）

005 在 Mac MPS（domain0）+ laptop RTX 4060 CUDA（domain1）两域、固定混合 trace（seed=7，4 请求：2 long / 2 short）上对 ring / cp1 / adaptive 三臂各跑一次（reserve 1536 MiB，fcfs，无 Rust 改动）：

| 指标 | ring | cp1 | adaptive | 数据级别 |
|---|---|---|---|---|
| goodput_per_s | 0.020 | 0.555 | 0.875 | 实测 |
| slo_met | 2 | 3 | 4 | 实测 |
| TTFT p50 (ms) | 39460.000 | 1570.000 | 934.000 | 实测 |
| TTFT p99 (ms) | 60576.340 | 3176.490 | 1522.300 | 实测 |
| TPOT p50 (ms) | 2879.000 | 679.500 | 531.000 | 实测 |
| window_ms | 100379 | 5406 | 4569 | 实测 |
| cp_degree / hops | 2 / 24·24 | 1 / 0 | 1 / 0 | 实测 |

- **结构性结论（C-06）**：adaptive 与 cp1 的派发决策一致——4/4 请求 `cp_degree=1`、`prefill_hops=decode_hops=0`、`[ring_attention]` 行 0、无 ring `Prefill`；本 trace 未触发 ring 回退（所有请求单域可容纳）。
- **单次 wall-clock 差异不归因调度**：单次运行中 adaptive goodput 0.875 vs cp1 0.555 的差异来自运行顺序/预热、并发配对（cp1 把 102-token long 与 38-token short 同批并发导致 long 的 TPOT=1465 ms 超过 1000 ms SLO）与动态容量抖动（6485 vs 6325 MiB）；**不能据此宣称 adaptive 更快**。每臂仅 1 次运行、n=1，统计推断留给 E7 仿真与后续重复实验。
- **边界**：2 域下「池+固定 CP=2」与「静态大 ring」同拓扑（`cp_degree=2`），以 ring 臂代表；short 无 SLO 按 metrics 语义计 `slo_met`；ring 受 Tailscale 0.1–0.2 MB/s 拖累（goodput 0.020 的分子是 2 条无 SLO 的 short 请求）。

来源：`reports/005-e2-dispatch-comparison/summary.md`（commit `9e37128`）；详见第 6.2 节。

## 4.4 调度策略接口

按 003 FR-304：

```rust
trait SchedulingPolicy {
    fn name(&self) -> &str;
    fn select(&self, view: &SchedulingView) -> PolicyDecision;
}
enum PolicyDecision { Admit { index: usize }, Wait }
```

三种内置策略语义：

| 策略 | 选择规则 | 适用动机 |
|---|---|---|
| `fcfs` | 只看队头；队头不可容纳则 `Wait`（队头阻塞是显式语义） | 公平、可预测的基线 |
| `capacity-greedy` | 在 `admissible_now` 的候选中选 `prompt_tokens + max_tokens` 最大者；平手取最早入队 | 小负载下尽快处理重请求 |
| `slo-aware` | 有 SLO 的请求优先：主键 `deadline = enqueue_ms + slo_ttft_ms` 升序；仅带 `slo_tpot_ms` 时按 `max_tokens × slo_tpot_ms` 作次级键；无 SLO 请求排在后面按 FCFS | 混合负载下保护有延迟目标的请求 |

- 配置入口：CLI `--scheduling-policy fcfs|capacity-greedy|slo-aware`（默认 `fcfs`）；HTTP `CompletionRequest` 可选 `slo_ttft_ms` / `slo_tpot_ms`。
- 策略只做「选择哪个 pending 请求」，不改变准入账本、组生命周期与 fail-closed 语义；策略的 `admissible_now` 由调度探测（CP=1 与/或 ring 探测）给出。
- 策略语义在实测（003/005）与仿真器（010，第 4.7 节）中保持同构：010 的 `sim` 引擎按 `rust/src/distributed/policy.rs` 同样的排序键实现 fcfs / capacity-greedy / slo-aware。
- 证据：003 HTTP 冒烟（capacity-greedy，reserve 5600 MiB）中，两个短请求均 admissible 时先选 256-token 的 id 1、再选 64-token 的 id 2（`groups_formed=2`、`groups_released=2`），200000-token 的 id 3 在入队前即拒（`rejected_requests=1`、`groups_rejected=1`）；G2 的「贪心越过等待中的大请求 / FCFS 队头阻塞」由决策单测覆盖。010 的策略表在基准轻载下 6/6 行指标相同（goodput 0.3657 / slo_met 50 / window 136729），策略排序差异由 `sim/tests/test_engine.py` 单测覆盖，不代表压力负载下不可区分。

来源：`reports/003-scheduler-v1-smoke/summary.md`（commit `85873f2`）、`reports/005-e2-dispatch-comparison/summary.md`（commit `9e37128`）、`reports/010-e7-simulator/summary.md`（commit `966288e`）。

## 4.5 fail-closed 与资源释放

### 4.5.1 G0 门控（001）

001 G0 规格把 2026-12-24 审查发现的五项 P1 风险收敛为七条功能需求（FR-101…FR-107），是调度器与数据面上线的前置门控：

| FR | 修复要点 |
|---|---|
| FR-101 | coordinator 错误路径必须发送 `ReleaseRequest`，释放 worker 请求上下文与 KV |
| FR-102 | Python worker 处理 `ReleaseRequest` 并释放对应请求状态 |
| FR-103 | QUIC 接收 fail-closed：`IncompleteReadError` / `ConnectionResetError` 必须抛出；空块不越界 |
| FR-104 | 连接器 preempt/resume 元数据修复 |
| FR-105 | 握手 `model_id` 身份校验（由模型配置派生，如 `qwen2:24:896:14:2:1000000`） |
| FR-106 | 双节点 P2P fail-fast，避免单边挂起 |
| FR-107 | `placement.rs` 保持 out-of-tree，不参与运行路径 |

### 4.5.2 错误路径与资源释放

- **恰好一次释放**：请求出错（worker `Error`、QUIC 失败、prefill/decode 失败）时，CP=1 只向所属域发 `ReleaseRequest`，ring 组向全部域发送；账本 `ActiveKvReservation` 与组记录各恰好一次释放；trace 记失败状态，不静默把部分结果当作完成（003/004 的组状态机 `Failed` / `Rejected` 与测试覆盖）。
- **默认拒绝不支持的能力**：trait 默认方法返回 `Err`（不支持 standalone 的后端不得静默走 ring）；Python SDK 对 tag 10/11 抛 `NotImplementedError`；`keep_kv`/`append` 在非 ring 模式直接拒绝（`keep_kv_requires_ring`）。
- **拒绝协议**：被拒绝请求返回 HTTP 200，`choices[0].text="[error: <reason>]"`、`finish_reason="error"`、`usage` 为 0，并计入 `rejected_requests` 与 `groups_rejected`；`completed_requests` 含被拒请求（既有接口语义，报告中如实说明，不掩盖）。
- 实测证据：003 的 200000-token 拒绝（`rejected_requests=1`、`groups_rejected=1`、`failed_requests=0`，trace 带 `group_state=rejected` 与 `reject_reason`）；004 CP=1 的 200000-token 拒绝与 adaptive 的 250000-token 拒绝（无 worker 命令、组未形成）；005 三臂全部请求成功时 `failed_requests=0`、`groups_formed=4`、`groups_released=4`、`groups_rejected=0`，证明正常路径释放恰好一次、无泄漏计数。

来源：`docs/specs/001-g0-fail-closed/spec.md`、`reports/003-scheduler-v1-smoke/summary.md`（commit `85873f2`）、`reports/004-cp1-smoke/summary.md`（commit `3f2b5cd`）、`reports/005-e2-dispatch-comparison/summary.md`（commit `9e37128`）。

## 4.6 RL 角色调度扩展

按 007 规格（`docs/specs/007-rl-scheduling/spec.md`），RL 部分是调度系统的第三类负载验证：**调度器只管角色配额与版本租约，不改 HCP 核心协议**（零 Rust 改动）；实现为纯 Python 3.9 stdlib 的 `rl/` 包 + ssh 远程脚本；rollout 不走 HCP 数据面 / ring，adapter 以 base64 经 ssh 传输。不宣称 RL 算法创新。

### 4.6.1 环境与后端审计（FR-701）

- 审计 schema `rl-audit-v0`；固定口径：**同构** = 同一后端族（CUDA）；**异构** = 跨后端族（CUDA + MPS 或 CUDA + HIP）。
- 结果（C-13）：4/4 主机 restored（white CUDA RTX 4090、laptop CUDA RTX 4060、local-mac MPS/MLX、pearl HIP）；任务 `small_add`（两位数以内加法，答案为最后一个整数）的 base 可学习性探针 pass_rate 0.21875（7/32，eval_n=32，seed=7），`signal=true`；`Qwen2.5-1.5B-Instruct` 在全部主机 `not_available`（`model_1_5b: not_available`，不阻塞验收）。
- 三臂落点：A 全在 white；B learner 在 white、rollout 在 laptop；C learner 在 white、rollout 池为 laptop（CUDA）+ local-mac（MPS/MLX）；pearl（HIP）为已恢复候选但未用于本轮三臂。

### 4.6.2 调度原语（FR-702）

- **adapter 版本**：单调递增 `v{n}`；产物 `versions/v{n}/adapter_model.safetensors` + `manifest.json`（`sha256`、`parent_version`、`train_steps`、`published_at`）；learner 每完成一步发布新版本并递增 `current_version`。
- **租约（lease）**：调度器 → rollout worker 的 `(lease_id, version, prompt_batch, ttl)`；版本切换只在新 lease 生效，不打断已发 lease；grant / release 事件入事件流。
- **样本队列**：`samples.jsonl`，字段 `prompt_id`、`prompt`、`completion`、`reward`、`policy_version`、`lease_id`、`worker_id`、`ts_ms`。
- **staleness 上限**：learner 取样本时计算 `lag = current_version − policy_version`；仅接受 `lag ≤ max_staleness` 的样本；超限记 `sample_discard_stale` 事件（lag 入事件），计统计不入更新。
- **角色配额**：`role ∈ {colocated, rollout, learner}` + 并发配额配置；三组对照由此切换（A 串行单进程；B/C 解耦 + 并发配额 / 背压）。
- **事件流 `rl-event-v0`**：八类事件 `lease_grant`、`lease_release`、`rollout_start`、`rollout_finish`、`sample_discard_stale`、`learner_step_start`、`learner_step_finish`、`version_publish`；`seq` 从 0 起严格递增、`ts_ms` 非降，由 `rl.events.validate_stream` 校验；重放事件流逐 kind 计数须与 run json `counts` 一致。

### 4.6.3 E6 三组对照（FR-703）与实测结果

任务与超参：Qwen2-0.5B、`small_add`、seed=7、steps=16、prompts/step=16、group G=4（samples_per_step=64）、max_new_tokens=8、eval_every=4、eval_n=32；learner 为手写 torch LoRA（r=8 / alpha=16，q/k/v/o proj，lr=0.0001）+ GRPO-lite（组内归一化优势 `(r − mean)/(std + eps)`）。三臂差异：

| 臂 | 设定 | max_staleness | rollout 落点 |
|---|---|---|---|
| A co-located 同构 | white 4090 单进程串行「rollout 批 → learner 步」 | 0 | white（共享 GPU，串行） |
| B 解耦同构 | rollout 与 learner 独立并发、异步样本队列 | 2 | laptop 4060（CUDA） |
| C 解耦+异构 rollout | rollout 池 = CUDA + 非 CUDA 后端族 | 2 | laptop（CUDA）+ local-mac（MPS/MLX），2 lanes 动态 pull，backpressure 128 |

实测指标（C-14，`data_source=measured:e6-rl`，单 seed n=1）：

| 指标 | A | B | C |
|---|---|---|---|
| samples_per_s | 13.7894 | 0.7603 | 1.773 |
| learner_utilization | 0.0136 | 0.4338 | 0.979 |
| window_ms | 74260 | 1346904 | 550465 |
| staleness 直方图（lag→样本数） | {0: 1024} | {0: 544, 1: 480} | {0: 64, 1: 192, 2: 720} |
| discarded（lag） | 0 | 0 | 48（lag 3） |
| eval reward | 0.21875→0.8125 | 0.21875→0.8125 | 0.21875→0.8125 |

- **可学习性与一致性（C-15）**：三臂 eval 均从 0.21875 提升到 0.8125（Δ +0.59375，26/32）；样本守恒成立（C：accepted 976 + discarded 48 == finished 1024）；事件流行数 A 2128 / B 2224 / C 2272，重放 counts 与 run json 逐 kind 一致；C 在 step 16 出现 short step（n_samples 16，backlog 128）。
- **边界**：单 seed n=1 无统计显著性；三臂同时变动多个因素（同卡串行 vs 跨机同后端 vs 跨机+跨后端），samples_per_s / 利用率 / staleness 只作描述性并列、不作因果结论；busy_ms 口径 A 仅计 learner update、B/C 含 ssh 往返与 adapter base64 传输（B learner_elapsed_ms_mean=1592.06 vs train_ms_mean=523.19；C 1601.62 vs 522.06）；1.5B 未覆盖；C 的 48 条丢弃来自较慢 rollout lane 旧版本租约样本在 FIFO 队列中超过 `max_staleness=2`，未放宽阈值；背压 `backlog_limit_samples=128` 为 C 引入（首跑无背压时丢弃约半数样本，raw 未保留）。

来源：`reports/007-rl-scheduling/summary.md`（commit `04837ce`）；详见第 6.6 节。

## 4.7 离散事件仿真器

E2（4 请求 n=1）与 E5（单域 4 请求）的实测点不足以支撑 000 plan 要求的「策略空间全景」（worker 数 / 异构度 / 带宽 / 混合比 / 配额五维扫描）。010 在零 Rust 改动前提下新建 `sim/`（纯 Python stdlib），用既有实测参数校准离散事件引擎，输出一律标 `data_source=simulator:e7-discrete-event`（模型级）。

### 4.7.1 校准（FR-1001，`e7-calibration-v0`）

- **CP=1 worker profiles**：从 005 cp1 与 009 single 的 bench events 提取 per-request prefill / decode 样本，拟合 `prefill_ms = intercept_ms + ms_per_token × prompt_tokens`（最小二乘；样本 <2 时按单点过原点并标 `fit=origin_single_point`，intercept 允许为负、引擎 clamp 到 `MIN_PREFILL_MS`）；`decode_ms_per_step = median(decode_ms / max(1, output_tokens − 1))`。三个 profile：

| profile | fit | n | intercept_ms | ms_per_token | decode_ms_per_step | capacity / effective (MiB) |
|---|---|---|---|---|---|---|
| laptop-4060 | origin_single_point | 1 | 0.0000 | 37.763158 | 972.0 | 6485 / 4949 |
| mac-mps | least_squares | 3 | 475.1447 | 8.274658 | 387.0 | 8192 / 6656 |
| white-4090 | least_squares | 4 | −38.8612 | 1.455792 | 13.0 | 22406 / 20870 |

- **ring 参数**：`layers=24`、`wire_bytes_per_token_per_layer=3584`（GQA 展开）、`effective_bandwidth_kbytes_per_s=145.438`（006 标定）、`prefill_compute_ms=57.515`、`bandwidth_sample_n=186`；`decode_compute_ms=null`（006 未导出，引擎按 0）。
- **容量几何**：`bytes_per_token=12288`、`reserve_mb=1536`、请求 demand = `(prompt_tokens + max_output_tokens) × 12288`（与 005 `total_kv` 一致）。
- 每个参数记录来源（raw 相对路径 + sha256）；缺失 raw 写入 `skipped` 列表并 exit 0（不崩、不伪造）。

### 4.7.2 离散事件引擎（FR-1002）

- 事件驱动（heapq）：`arrival → pending → admitted（prefill 开始）→ first_token（prefill 结束）→ decode steps → finished（释放）`。
- 容量账本：请求 demand bytes = `(prompt_tokens + max_output_tokens) × 12288`；worker budget = `(capacity_mb − reserve_mb) × 1 MiB`；CP=1 需单域 budget 足够；ring 按 `allocate_by_capacity` 分 chunk 判每域可容纳；永久放不下 → `rejected`（`reason=capacity_exceeded`）。
- 服务时间：
  - CP=1：`max(min_prefill_ms, intercept + ms_per_token × prompt)`，decode 每 step = `decode_ms_per_step`，均乘 worker `speed_scale`；
  - ring 组（k 域）：每 worker prefill recv bytes = `(prompt − own_chunk) × 3584 × layers`，时间 = `max_worker(recv) / bw + prefill_compute_ms`；decode per step recv = `layers × (k−1)/k × 3584` B，时间 = `recv / bw`（decode compute 按 0，注明）；组占用 k 个 worker 的 slot。
- 策略语义与 `rust/src/distributed/policy.rs` 同构（4.4 节）；dispatch 支持 `cp1` / `ring` / `adaptive`；输出 `bench-event-v1` 事件 + `aggregate`（复用 `experiments.bench.metrics.aggregate`），`meta.data_source="simulator:e7-discrete-event"`；同 trace / 同 config 输出逐字节确定。

### 4.7.3 验证误差（FR-1003）

- 配置：2 worker = mac-mps（8192 MiB）+ laptop-4060（6485 MiB；005 三臂实测记录为 6485 / 6505 / 6325 MiB 波动，统一取 cp1 基线），reserve 1536，bw 145.438，fcfs，slots 1，trace 为 005 默认 trace（sha256 `61c6a6cc…`）；三臂 ring / cp1 / adaptive 与 005 实测对比；另加 009 single（white-4090 22406 MiB，cp1）对比，标 `self_consistency=true`（profile 与验证同源，只验引擎/模型自洽，非样本外精度）。
- 结果（C-16）：最坏相对误差 adaptive 149.16% / cp1 43.05% / ring 92.56% / single_4090 161.22%；误差如实报告、未调参硬拟合；模型简化包括无 coordinator 协作循环串行、无冷启动、无动态容量抖动，ring decode compute 未导出按 0。

### 4.7.4 五维 sweep 与策略对照（FR-1004）

- 基准场景：4 × white-4090（22406 MiB，reserve 1536）、bw 1500、long_ratio 0.25、slots 1、policy fcfs、dispatch adaptive；合成 trace（`gen-trace`，seed=101，num_requests=64，short prompt 32–64 / output 2–4，long prompt 2048–8192 / output 4–8，arrival 0.5/s，long SLO ttft 5000 ms / tpot 200 ms）。
- 五个单变量扫描维度：`workers` ∈ {1, 2, 4, 8}；`hetero`（slow worker speed_scale）∈ {1, 2, 4, 8}；`bandwidth` ∈ {50, 145.438, 500, 1500, 5000, 50000} kB/s；`long_ratio` ∈ {0.0, 0.25, 0.5, 0.75, 1.0}；`quota`（slots_per_worker）∈ {1, 2, 4}。共 22 对 (axis, value) 参数点，每点跑 dispatch ∈ {cp1, adaptive, ring}；另加基准场景 × policy ∈ {fcfs, capacity-greedy, slo-aware} × dispatch ∈ {cp1, adaptive} 的 6 行策略表。
- 关键模型级观察（C-17）：adaptive ≡ cp1 在 22/22 对参数点上 metrics 9 字段逐项相等（容量墙不生效：单域预算 20870 MiB 远大于最长 long 请求 demand ≈96 MiB）；workers 4→8 饱和（cp1 TTFT p50 38.0 ms）；hetero 衰减最高档/基准 2.65×；带宽扫描范围内 ring TTFT 始终劣于 cp1，最小比值 372.8× @50000 kB/s（外推 parity ≈18642105 kB/s，模型级外推，仅示阈值量级）；cp1 goodput 随 long_ratio 0.0→0.4918、1.0→0.0318（比 0.0647）；策略表 6/6 相同（goodput 0.3657 / slo_met 50 / window 136729），因基准负载轻，策略排序由单测覆盖。

### 4.7.5 边界与报告

- 全部数值为模型级输出（`simulator:e7-discrete-event`），不得写成实测；单确定性种子（seed=101，64 请求），无置信区间；未建模 coordinator 串行、冷启动、动态容量抖动、网络抖动；`slots_per_worker > 1` 为纯并发配额不含争用减速；ring 模型不乘 worker `speed_scale`；容量墙不生效不表示「CP 必须」，对 Qwen2-0.5B 真实绑定约束是模型上下文 131072。
- E7 复跑依赖本地 gitignored raw（005/006/009）；缺失时对应节写 skipped（fail-closed，不伪造数值）。
- 来源：`reports/010-e7-simulator/summary.md`（commit `966288e`），`docs/METRICS.md` §12；详见第 6.7 节。
