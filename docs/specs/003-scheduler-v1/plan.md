# 003 scheduler-v1 — 技术方案

## 1. 改动点与做法

### 1.1 资源注册与握手 v2（FR-301）

新增 `rust/src/distributed/registry.rs`：
- `WorkerBackendKind` / `LinkHint` 枚举（`from_str_lossy` 归一未知值，`as_str` 输出小写）。
- `WorkerCapabilities { domain_id, capacity_mb, backend, link_hint }`，serde 可序列化（`GET /workers` 与 v2 握手共用）。
- `WorkerRegistry::from_capabilities(Vec<WorkerCapabilities>) -> Result<Self, RegistryError>`：
  - 拒绝空注册表、重复 `domain_id`；按 `domain_id` 排序。
  - `capacities_mb()`（原始）、`effective_capacities_mb(reserve_mb)`（`saturating_sub`，但 `u64::MAX` 哨兵保持原值）、`workers()`、`len()`、`summary_line()`。
- 单测：排序、重复拒绝、空拒绝、哨兵容量、有效容量扣减、未知枚举归一。

修改 `rust/src/distributed/protocol.rs`：
- 常量 `HANDSHAKE_V2_MAGIC: [u8; 8] = *b"HCPCAPS2"`、`MAX_HANDSHAKE_V2_PAYLOAD: usize = 4096`。
- `pub enum HandshakePayload { Legacy { domain_id: u64, capacity_mb: u64 }, Capabilities(WorkerCapabilities) }`。
- 纯函数 `parse_handshake_prefix(prefix: [u8; 16], read_payload: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<HandshakePayload, String>`：
  - 前缀等于 magic 时解析 `len = u32 LE(bytes[8..12])`，校验 `len <= 4096` 且保留字节为 0，读 payload 后 `serde_json::from_slice::<WorkerCapabilities>`；任何非法 fail-closed。
  - 否则按 v1 解析；若 `domain_id == u64::from_le_bytes(MAGIC)` 视为非法（magic 冲突），不会误判。
- `encode_handshake_v2(&WorkerCapabilities) -> Vec<u8>`（16 字节前缀 + JSON）。
- QUIC 读接口 `read_handshake_quic_payload(recv, rt) -> Result<HandshakePayload, String>`（先读 16 字节再按需读 payload）；保留既有 `read_handshake_quic`/`write_handshake_quic` 不变（旧测试/旧 worker 兼容）。
- 写接口 `write_handshake_quic_v2(send, &WorkerCapabilities, rt)`。
- 单测：v1 往返、v2 往返、截断/超长/非法 JSON/非零保留字节/domain_id 撞 magic 拒绝。

修改 `rust/src/worker_sdk/runtime.rs`：
- backend 类型由 `backend.device()` 推导（`tch::Device::Cuda`→cuda，`Mps`→mps，`Cpu`→cpu，其余 unknown）；`HCP_BACKEND_HINT=rocm` 覆盖；link 取 `HCP_LINK_HINT`（默认 unknown）。
- 默认改发 v2（`WorkerCapabilities`），日志打印 backend/link。

修改 `python/hcp_worker_sdk/`：
- `bincode.py` 附近或新 `handshake.py`：`encode_handshake_v2(domain_id, capacity_mb, backend="unknown", link_hint="unknown")` / `decode_handshake_any(data)`（识别 magic → 返回 dict/元组；否则 v1）；`quic_control.send_handshake(..., caps=None)` 可选发 v2。
- `quic_server.py` / `server.py`：`HCP_HANDSHAKE_V2=1` 时发 v2（backend 取环境 `HCP_BACKEND_HINT` 或 `"unknown"`，link 取 `HCP_LINK_HINT`），默认保持 v1。
- 新 `python/test_sdk_handshake.py` 单测（v1/v2 编码与 Rust 侧格式逐字节对照：magic + len + 保留 + JSON）。

修改 `rust/src/distributed/coordinator.rs`：
- 握手循环改用 `read_handshake_quic_payload`，收集 `Vec<WorkerCapabilities>` → `WorkerRegistry`。
- `worker_capacities = registry.effective_capacities_mb(args.activation_reserve_mb)`（替换手工 `saturating_sub`）。
- 启动日志打印注册表摘要。
- `ApiState` 增加 `workers: Arc<Vec<WorkerCapabilities>>`；`api/server.rs` 新增 `GET /workers`，`api/types.rs` 增 `WorkerInfo` 响应结构；server 单测补 `/workers` 测试（空/非空）。

### 1.2 准入模型（FR-302）

新增 `rust/src/distributed/admission.rs`：
- `KvGeometry { num_kv_heads, head_dim, element_size_bytes }`。
- `workspace_bytes(reserve_mb) -> Result<u64, AdmissionError>`（checked mul 1MiB）。
- `AdmissionError`（thiserror + PartialEq）：`NoDomains`、`CountMismatch{...}`、`NoLayers`、`LayerCountMismatch{...}`、`InvalidLayerPlan{domain, layer, chunk_tokens, layer_capacity}`、`ZeroKvGeometry`、`ArithmeticOverflow`、`UnknownCapacity{domain}`、`CapacityExceeded{domain, active_kv_bytes, required_kv_bytes, workspace_bytes, capacity_bytes}`。
- `DemandEstimate { bytes_per_token_per_layer, p_kv_bytes_per_domain, d_kv_bytes_per_domain, workspace_bytes_per_domain, total_kv_bytes_per_domain }`。
- `evaluate_demand(raw_capacity_mb, active_kv_bytes, chunk_sizes, layer_kv_capacities, geom, workspace_reserve_mb) -> Result<DemandEstimate, AdmissionError>`：
  - 校验：domains 非空、长度一致、每域层数一致且非 0、几何非 0、每层 `layer_kv_capacities[d][l] >= chunk_sizes[d]`；`p = layers * chunk_tokens * bytes_per_token_per_layer`，`d = Σ_l (layer_cap - chunk_tokens) * bytes_per_token_per_layer`，`total_kv = p + d`，`workspace = workspace_reserve_mb * 1MiB`；容量转字节（`u64::MAX` 哨兵 → `UnknownCapacity`；乘法溢出 → `ArithmeticOverflow`）；每域检查 `active_kv + total_kv + workspace <= capacity_bytes`，越界返回 `CapacityExceeded`（按最先越界 domain）。
- `kv_budgets_bytes(raw_capacity_mb, workspace_reserve_mb) -> Result<Vec<u64>, AdmissionError>`（容量字节减 workspace，供账本预算）。
- `ActiveKvReservation` 与 `ReservationGuard` 从 `coordinator.rs` 迁入本模块（API 不变：`new/try_reserve/release/reserved_bytes/used_bytes` + 新增 `free_bytes()`）；原 coordinator 单测迁移。
- 单测：手工数值 P/D/workspace 分解（含 24 层 3 域）、一字节越界、active+new 联合超预算、未知容量、溢出、零几何、层数不一致、`layer_cap < chunk` 拒绝、ledger 语义。

修改 `rust/src/distributed/coordinator.rs`：
- prefill 准入处：`admission::evaluate_demand(...)` 计算分解与判定；账本预算由 `kv_budgets_bytes(raw_capacity_mb, activation_reserve_mb)` 建立（`raw_capacity_mb` 从注册表拿原始容量；`worker_capacities` 仍是扣减后的 tickets 供 sharding/schedule 使用）。
- 日志：`service request {id} KV byte admission: p_kv={..} d_kv={..} workspace={..} active={..} total_kv={..} bytes_per_token_per_layer={..} status=accepted`（保留 `KV byte admission` 与 `status=accepted` 关键字以兼容 `scripts/phase3_10_kv_wall_*.sh` 的日志抓取）。
- 错误文本保持语义（内部错误转 `job.tx` 与 `Err`，fail-closed）。

新增 `docs/CAPACITY_MODEL.md`：公式、参数表、实测来源与边界（`docs/PHASE3_KV_WALL_SCAN.md`、`reports/m0.3-two-domain-smoke/summary.md` 握手容量 8192/6633 MiB）、校准步骤（如何用新扫描更新 `workspace_reserve_mb` 与默认值）、未实证项声明。

### 1.3 策略接口与策略（FR-304）

新增 `rust/src/distributed/policy.rs`（纯逻辑）：
- `PendingView { request_id, prompt_tokens, max_tokens, slo_ttft_ms: Option<u64>, slo_tpot_ms: Option<u64>, enqueue_seq: u64, enqueue_ms: u64, waited_ms: u64, admissible_now: bool }`。
- `SchedulingView { now_ms: u64, pending: Vec<PendingView> }`。
- `PolicyDecision { Admit { index: usize }, Wait }`。
- `trait SchedulingPolicy: Send { fn name(&self) -> &'static str; fn select(&self, view: &SchedulingView) -> PolicyDecision; }`。
- `FcfsPolicy` / `CapacityGreedyPolicy` / `SloAwarePolicy`；`policy_from_name(&str) -> Result<Box<dyn SchedulingPolicy>, String>`（`fcfs`、`capacity-greedy`、`slo-aware`）。
- 单测：三种策略在不同 admissible 集合下的选择、队头阻塞差异、SLO deadline 排序（仅 ttft / 仅 tpot / 混合）、空队列 Wait、平手按 enqueue_seq、非法名称报错。

修改 `rust/src/api/types.rs`：
- `CompletionRequest` 增 `#[serde(default)] pub slo_ttft_ms: Option<u64>`、`#[serde(default)] pub slo_tpot_ms: Option<u64>`；
  `InferenceJob` 增同名字段（非 `serde`）；`validate_session_fields` 不变。
- 单测：缺省 None、显式值解析、透传到 InferenceJob（server 单测）。

修改 `rust/src/api/server.rs`：构造 `InferenceJob` 带上两个 SLO 字段；既有测试 `make_job`/`test_state` 同步。

修改 `rust/src/distributed/coordinator.rs`：
- `--scheduling-policy <name>` 解析（默认 `fcfs`），启动日志打印策略名。
- HTTP 模式持有 `Box<dyn SchedulingPolicy>`。

### 1.4 请求池与组生命周期（FR-303）

新增 `rust/src/distributed/groups.rs`：
- `GroupState { Pending, Forming, Active, Releasing, Released, Failed, Rejected }`（`as_str` 小写）。
- `GroupRecord { group_id, request_id, cp_degree, domains, state, reject_reason, created_ms, formed_ms, released_ms }`（serde 可序列化）。
- `GroupRegistry`：`new(now_ms)`、`create(request_id, cp_degree, domains, now_ms)`、`begin_forming(request_id, now_ms) -> Result`、`activate(request_id, now_ms) -> Result`、`release(request_id, now_ms) -> Result<bool, GroupError>`（只有 Active/Releasing → Released 才返回 true，重复释放返回 false/no-op）、`fail(request_id, reason, now_ms) -> Result<bool, GroupError>`、`reject(request_id, reason, now_ms)`（不建活跃组，记终态记录）、`record(request_id)`、`counts() -> GroupCounts { created/formed/released/failed/rejected }`。
- 单测：正常 `Pending→Forming→Active→Released`、失败 `Forming→Failed`/`Active→Failed`、拒绝、重复释放幂等、未知 id 报错不 panic、计数正确。

修改 `rust/src/distributed/scheduler.rs`：
- `PendingJob { job: InferenceJob, profile: RequestProfile }`；`RequestProfile { request_id, prompt_tokens, max_tokens, slo_ttft_ms, slo_tpot_ms, enqueue_seq, enqueued_ms }`。
- `BatchScheduler::enqueue_with_profile(job, profile, now_ms)`（保留 `enqueue(job)` 兼容内部测试或改为带 profile 版本 + 测试更新）；`pending_entries() -> &VecDeque<PendingJob>`、`remove_pending(index) -> PendingJob`、`pending_profile_view(now_ms) -> Vec<PendingView>`、`next_enqueue_seq()`。
- 保留原有 `try_dequeue_pending`（FCFS 兼容）与全部既有测试。

修改 `rust/src/distributed/coordinator.rs` 主循环：
- 入队阶段（Phase 1/4）：`queued_counter.fetch_sub` 后计算 `prompt_tokens`（tokenizer encode 成功长度；失败记 `None` 并立即 `reject` 原因 `tokenize`），记录 `enqueue_seq/now_ms`，`scheduler.enqueue_with_profile`。
- 调度阶段（Phase 2a）：
  1. 处理 append：若 pending 中有 append 且服务非空闲 → 逐个拒绝（沿用现错误文案）；若服务空闲且队头为 append → 直接选中（不进策略 view）。
  2. 对其余 pending 逐条做准入探测：
     - 计算 `prompt_tokens`（`None` → 拒绝 `tokenize`）；prompt 长度不足每域 1 token → 拒绝 `prompt_too_short`；
     - `chunk_sizes` 计划（复用抽出的纯函数 `plan_chunk_sizes(prompt_tokens, chunk_sizes_override, capacity_aware, worker_capacities)`，`prefill_single_request_inner` 同样改用该函数，保证调度探测与 prefill 一致）；
     - `layer_capacities = service_layer_capacities_sd(...)`（keep_kv 加 continuation headroom）；
     - `evaluate_demand(raw_capacity_mb, ledger.used_bytes(), chunk_sizes, layer_capacities, geom, activation_reserve_mb)` → `Ok` 即可容纳候选；`Err(CapacityExceeded)` 在 `active=0` 时也发生 → **不可容纳即拒绝**（reason `capacity`，附 domain/required/available），立即 `send_job_error` + trace fail + group reject + counters；`Err(其他)` → 拒绝（reason 取错误类别，如 `admission_invalid`），不静默接纳；
     - 否则 `admissible_now` 由 `active=ledger.used_bytes()` 估算决定（用 `evaluate_demand` 结果 Ok/Err(CapacityExceeded)）。
  3. 构造 `SchedulingView`，调用 `policy.select`：`Admit{index}` → 从 pending 取出对应条目执行（append/keep_kv 重复 session 校验与现有 prefill 分支保持）；`Wait` → 本轮不 prefill。
  4. 组生命周期：选中执行前 `groups.create(...)` + `begin_forming`；prefill `Ok` → `activate` + `groups_formed` 计数 + trace 记录 `group_formed_elapsed_ms`；`Err` → `groups.fail` + trace `group_state=failed`；完成路径 `groups.release` → `groups_released` 计数 + trace `group_state=released`；拒绝路径 `groups.reject` → `groups_rejected`/`rejected_requests` 计数 + trace `reject_reason` + `group_state=rejected`。
- 状态计数：`ApiState` 增 `rejected_counter`、`groups_formed_counter`、`groups_released_counter`、`groups_rejected_counter`（`Arc<AtomicU64>`）；`MetricsResponse` 增对应字段；server 测试与 coordinator 构造同步。
- `TraceSink` / `RequestTrace`：新增字段 `cp_degree`、`group_state`、`group_formed_elapsed_ms`、`group_released_elapsed_ms`、`reject_reason`；`complete/fail` 签名扩展（或提供 `set_group_*`），既有测试更新。
- 主循环调度探测需要 `raw_capacity_mb: Vec<u64>`（来自 `worker_capabilities` 注册表）与 `ledger`；`geom` 来自 `config`（`num_kv_heads()`, `head_dim()`, `kv_element_size_bytes()`）。
- 单测（尽量抽纯函数/状态方法以便不连 QUIC）：
  - 调度决策辅助函数 `plan_pending_decisions(...)`（输入 pending profiles + 探测结果 + policy → 抽取拒绝列表/选中索引）纯逻辑单测覆盖：
    - 不可容纳请求立即拒绝并释放（不留在 pending）；
    - 容量贪心下队头大请求等待时，后续可容纳短请求被选中；
    - FCFS 下队头等待阻塞后续（基线行为）；
    - SLO-aware 排序；
  - group 状态机与计数器/trace 字段单测；
  - `/metrics` 新字段、`/workers` 路由 server 单测。

### 1.5 两域冒烟与 G1/G2 记录（FR-303 / 000 M1.3）

- 远端 laptop 沿用 M0.3 非破坏方式（rsync 源到 `/tmp/hcp-m0.3-src`、共享 `rust/target`、`/tmp/hcp-m0.3-origin.git` 让脚本 `git pull --ff-only` 为 no-op；重建后跑）。
- 跑 HTTP 模式两域混合请求：coordinator Mac + worker0 Mac MPS + worker1 laptop RTX 4060；发送 3 个短请求（其中 1 个超容量/超长 prompt 触发立即拒绝）并发，验证策略与拒绝/组计数；日志与摘要落 `reports/003-scheduler-v1-smoke/`（`cmd.txt`、`summary.md`；原始 `.log` 不入库）。
- G1：若时间允许用 CLI 模式 `--export-logits` 2 域 vs 本机单域 golden 对比 argmax（记录差异；至少记录现有单域/两域 smoke 行为）。G2：以实测握手容量（Mac 8192 MiB、laptop 6633 MiB）与 Qwen2-0.5B/7B 几何在 admission 单测/小工具中展示 30k prompt 的判决与分解（标注为模型级证据，不冒充物理 run）；物理 30k run 的阻塞原因写实测带宽（M0.3 `aborted-seq4096` 观测 0.1–0.2 MB/s）。

## 2. 验证命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
# Rust 单测（本机）
touch rust/build.rs   # 若构建脚本路径陈旧
(cd rust && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true cargo test --lib)
# Python SDK（如改）
python3 -m py_compile python/hcp_worker_sdk/*.py python/test_sdk_handshake.py
python3 -m unittest python.test_sdk_handshake -v   # 或直接 python3 python/test_sdk_handshake.py
```

## 3. 风险与回退

- `coordinator.rs` 改动面大：把可测逻辑抽成纯函数/模块（admission/policy/groups/chunk 计划），主循环只做接线；默认 `fcfs` + 既有准入算术保持行为等价，失败时可按模块单独回退。
- 握手 v2 兼容：coordinator 先读前缀再决定；Rust worker 默认 v2、Python 默认 v1；若某侧握手解析异常，先回退 Rust worker 发 v1（`HCP_HANDSHAKE_LEGACY=1`）。
- 全量 `cargo test` 编译/运行较慢（libtorch）：先跑目标单测 `cargo test --lib distributed::`，最后跑全量并记录通过数。
- 远端两域链路慢：冒烟只跑短 prompt（`SEQ_LEN=256` 级别）；30k 只做模型级证据并诚实标注阻塞。

## 4. 与 000 的关系

000 M1.3 写的是「请求池 CP=1 + 弹性 CP 组生命周期」。多域 ring 上真正的 CP=1 单域数据面需要 worker 侧改动，本规格不包含（见 spec §4 非目标），003 交付控制面 + 现有 ring 上的请求池/组生命周期；000 `tasks.md`/`plan.md` 同步加注，待后续 004 规格承接 CP=1 数据面。
