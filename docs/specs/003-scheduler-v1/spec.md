# 003 scheduler-v1 — 调度器 v1：资源注册、准入模型、组生命周期与策略接口

状态：closed（2026-12-25 完成；S1-Z 汇总见 tasks.md，图记忆 evidence-scheduler-v1-s1-5-20261225 / evidence-scheduler-v1-s1-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` 的 M1.1–M1.4（FR-1/2/3/4/7）。
目的：把 coordinator HTTP 服务路径从「固定 FIFO + 内联容量检查」升级为可解释、可对照、可观测的调度器 v1 控制面：
资源注册表、P/workspace/D 显式准入模型、请求池与组生命周期状态机、可替换策略接口（FCFS / 容量贪心 / SLO-aware）。

## 1. 问题

- 调度写死在 `coordinator.rs` 主循环：`pending` FIFO + `max_batch_size`；准入只在真正发动 prefill 时才计算，失败即报错返回；没有「先估算再决策、不可容纳尽早拒绝、可容纳短请求不被队头阻塞」的显式调度点。
- 握手只有 16 字节 `domain_id + capacity_mb`（`WorkerHandshake`），没有后端类型与链路提示，无法作为异构资源模型（论文 E2/E3 的资源侧描述）。
- 激活工作区预留只是 `--activation-reserve-mb` 在握手后统一从容量扣除，准入模型里没有显式区分 **P 侧**（prompt KV + 瞬时 workspace）与 **D 侧**（decode 完整 KV horizon），也不可从日志/测试分别核对。
- 没有组（group）生命周期概念：`cp_degree`、组建立/释放时刻、拒绝原因不可观测；错误/拒绝路径的账本与 worker 释放虽已 fail-closed（001），但没有统一状态机与「恰好一次释放」的结构性校验。
- 策略不可替换：无 `SchedulingPolicy` 接口，也无法切换 FCFS / 容量贪心 / SLO-aware 做同负载对照。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 混合请求池 | 短请求 + 长上下文请求同时到达 | 不可容纳的长请求明确拒绝（带 reason）；当前容量不足但可容纳的短请求不被队头阻塞（贪心策略）；FCFS 保留队头等待作为基线 |
| S2 异构资源注册 | Mac MPS + laptop CUDA 握手 | coordinator 列出每 worker 的容量/后端/链路提示；未知容量继续 fail-closed |
| S3 策略对照 | 同负载切换 `--scheduling-policy` | 三策略可解释、确定性、可单测；默认 fcfs 保持既有行为 |
| S4 可观测与复现 | 运行后查 `/metrics`、trace JSONL、`/workers` | 组建立/释放/拒绝计数与时间可查；每个请求 trace 带 `cp_degree` 与组终态 |

## 3. 功能需求（FR）

- **FR-301 资源注册与能力模型（M1.1）**
  - 能力结构：`WorkerCapabilities { domain_id: u64, capacity_mb: u64, backend: WorkerBackendKind, link_hint: LinkHint }`；
    `WorkerBackendKind ∈ {cuda, rocm, mps, cpu, unknown}`，`LinkHint ∈ {loopback, lan, tailscale, unknown}`（未知字符串归一为 `unknown`，不报错）。
  - 握手 v2（向后兼容 v1）：16 字节前缀 `magic("HCPCAPS2") + payload_len(u32 LE) + 4 字节保留(0)`，其后为 UTF-8 JSON（serde）能力报告，总长上限 4096 字节。
    coordinator 先读 16 字节：magic 命中则继续读 `payload_len` 字节并解析 v2；否则按 v1 解释为 `domain_id + capacity_mb`（`backend=unknown, link_hint=unknown`）。
    非法 JSON / 长度越界 / 重复 `domain_id` / 空注册表全部 fail-closed（报错，不静默降级）。
  - `WorkerRegistry` 为 coordinator 唯一容量来源：按 `domain_id` 升序；`effective_capacities_mb(reserve) = capacity_mb.saturating_sub(reserve)`，但 `u64::MAX` 未知哨兵保持 `u64::MAX`（由准入继续 fail-closed）。
  - Rust worker（`worker_sdk/runtime.rs`）默认发送 v2：backend 由 `backend.device()` 推导（Cuda→cuda，Mps→mps，Cpu→cpu，其他→unknown；`HCP_BACKEND_HINT=rocm` 可覆盖为 rocm）；link 取 `HCP_LINK_HINT`（默认 unknown）。
  - Python worker SDK 提供 v2 编解码函数与单测；默认仍发 v1（旧行为），`HCP_HANDSHAKE_V2=1` 时发 v2。coordinator 必须同时接受 v1/v2。
  - HTTP `GET /workers` 返回注册表快照 JSON 数组（domain_id / capacity_mb / effective_capacity_mb / backend / link_hint）。
  - 验收：Rust 单测覆盖 v1/v2 握手解析、magic 冲突（domain_id 撞 magic 视为非法）、截断/超长/非法 JSON 拒绝、重复/空注册表拒绝、哨兵容量、有效容量；Python `py_compile` + 单测；`GET /workers` 路由单测。

- **FR-302 准入模型（M1.2）**
  - 新模块 `admission`（纯函数，无网络/worker 依赖）：输入模型 KV 几何 `KvGeometry { num_kv_heads, head_dim, element_size_bytes }`、各域原始容量 `capacity_mb`、请求的 per-domain per-layer 预留计划（沿用 `service_layer_capacities_sd` 的 P 前缀 + D 冻结 decode schedule + keep_kv headroom 语义）与 `chunk_sizes`、当前活跃 KV 账本 `active_kv_bytes`、workspace 预留 `workspace_reserve_mb`，输出：
    - `DemandEstimate { p_kv_bytes_per_domain, d_kv_bytes_per_domain, workspace_bytes_per_domain, total_kv_bytes_per_domain, bytes_per_token_per_layer }`
    - 判定：每域 `active_kv + p_kv + d_kv + workspace <= capacity_bytes`；任一域越界整体拒绝（原子、不部分接纳）；未知容量、单位溢出、几何为 0、层计划与 `chunk_sizes` 不一致（`layer_capacity < chunk`）全部 fail-closed 返回明确错误枚举。
  - workspace 模型：每域固定 `workspace_reserve_mb`（默认 1536 MiB；`--activation-reserve-mb` 仍保留为同义开关），其默认值来自 `docs/PHASE3_KV_WALL_SCAN.md` 的实测教训（30k 下仅 1.5GB 余量仍 OOM、8k 下账本健康），不是名义显存。
  - 校准记录：新增 `docs/CAPACITY_MODEL.md` 写明公式、参数来源（phase3 30k/8k 扫描、M0.3 握手实测容量 Mac 8192 MiB / laptop 6633 MiB）、适用边界与重新校准步骤；不伪造 30k 物理实测通过。
  - coordinator prefill 准入路径切到该模型（替换内联的 budget/ledger 写法），日志输出 `p_kv/workspace/d_kv/total_kv` 分解；`ActiveKvReservation` 迁入 admission 模块并保留既有「原子预留 / 恰好一次释放 / 重复释放安全」语义。
  - 验收：单测覆盖 admit、越界一字节、多域共享预算、P/D/workspace 数值分解、未知容量、溢出、非法几何/层计划；既有准入相关测试不回归。

- **FR-303 请求池 + 组生命周期可观测（M1.3）**
  - `GroupRegistry`：每个请求的组记录 `GroupRecord { group_id, request_id, cp_degree, domains, state, reject_reason, created_ms, formed_ms, released_ms }`；
    状态机 `Pending → Forming → Active → Releasing → Released`，异常分支 `Forming/Active → Failed`，未接纳分支记录终态 `Rejected{reason}`；
    释放（Released/Failed）必须**恰好一次**：重复释放为 no-op，未知请求不 panic；组记录与 `kv_ledger.release`、worker `ReleaseRequest` 在同一错误/完成路径触发（001 G0 语义不变）。
  - 请求池语义：
    - **不可容纳即拒绝**：调度探测（空活跃账本下也放不下，或 prompt 长度不足每域 1 token，或 tokenize 失败）在入队排队前处理 → 立即返回错误结果、记录 `reason`，不占队列、不阻塞后续请求。
    - 可容纳但当前容量不足的请求留在 pending；策略决定下一批发射顺序。
  - 可观测：
    - `GET /metrics` 在既有字段上新增 `rejected_requests`、`groups_formed`、`groups_released`、`groups_rejected`。
    - `--trace-jsonl` 的每请求记录新增 `cp_degree`、`group_state`、`group_formed_elapsed_ms`、`group_released_elapsed_ms`、`reject_reason`。
  - `cp_degree` v1 = `num_domains`（多域 ring）或 1（单域部署），组 `domains = 0..num_domains`；多域 ring 上真正的每请求 CP=1 单域执行数据面见 §4 非目标。
  - 验收：`GroupRegistry` 状态机单测（正常/失败/拒绝/重复释放/未知 id）；请求池单测（不可容纳立即拒绝、贪心策略下短请求越过等待中的大请求、FCFS 保持队头等待）；`/metrics` 与 trace 字段单测；两域 HTTP 混合请求冒烟记录（Mac MPS + laptop 4060，`SEQ_LEN=256`）落 `reports/003-scheduler-v1-smoke/`，诚实记录 30k 物理 run 为何尚未在两域远端链路执行（带宽实测）以及 G2 的模型级/单测级准入证据。

- **FR-304 策略接口与策略实现（M1.4）**
  - `trait SchedulingPolicy { fn name(&self) -> &'static str; fn select(&self, view: &SchedulingView) -> PolicyDecision; }`
  - `SchedulingView`：pending 条目（`request_id`、`prompt_tokens`、`max_tokens`、`slo_ttft_ms`、`slo_tpot_ms`、`enqueue_seq`、`waited_ms`、`admissible_now: bool`）与聚合需求（`total_prompt_tokens` 等）；`PolicyDecision::{ Admit { index }, Wait }`。
  - 实现（仅在 `admissible_now` 的条目中选择，确定性、平手按 `enqueue_seq`）：
    - `FcfsPolicy`：只看队头；队头不可容纳则 `Wait`（保留队头阻塞语义作为基线）。
    - `CapacityGreedyPolicy`：在可容纳条目中选 KV 需求最大者（`prompt_tokens + max_tokens` 最大），平手最早到达；无可容纳则 `Wait`。
    - `SloAwarePolicy`：有 SLO 的条目优先，按 `deadline = enqueue_ms + slo_ttft_ms` 升序（仅给 `slo_tpot_ms` 的用 `max_tokens * slo_tpot_ms` 作为次级键），无 SLO 者排在后面按 FCFS。
  - CLI `--scheduling-policy fcfs|capacity-greedy|slo-aware`（默认 `fcfs`）；HTTP `CompletionRequest` 新增可选 `slo_ttft_ms`、`slo_tpot_ms`（透传到 `InferenceJob` 与调度 view；不改变响应 JSON 结构）。
  - 验收：三策略纯单测（可容纳/不可容纳选择、队头阻塞差异、SLO 排序、空队列、平手）；HTTP 请求字段解析/透传单测；默认 fcfs 行为与原实现一致。

## 4. 非目标（明确不做）

- **不改 worker 数据面**：多域 ring 上「每请求 CP=1 单域独立执行」与「多组并发 ring」需要 worker 侧本地 attention 执行模式与传输拓扑改造，不在 003 实现；003 组 `cp_degree` 在 v1 等于部署域数（单域部署即 CP=1）。该数据面拆到后续规格（暂记 004），并在 000 WBS 标注。
- 不做抢占/恢复（preempt-resume）、KV 分页/驱逐、排队超时自动拒绝（v1 只做容量不可容纳拒绝）。
- 不做 RL 调度（005）、不做离散事件仿真器（M2.5）、不改 vLLM 插件仓。
- 不做运行时 `bench-event-v1` 打点与 bench harness 聚合对接（留待 004 / 实验规格）。

## 5. 验收总则

- Rust：`cargo test` 全绿（环境命令见 plan §2；通过数不低于基线 162 passed / 0 failed / 5 ignored）。
- Python SDK 改动：`python3 -m py_compile` + 对应单测通过。
- 每个任务一个 commit；`tasks.md` 勾选；graph-memory 写 evidence（source 含 commit 与命令）。
- 两域冒烟记录必须包含 commit、实际命令、输出摘要与诚实边界。
