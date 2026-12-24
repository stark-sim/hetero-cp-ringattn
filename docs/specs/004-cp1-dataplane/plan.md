# 004 cp1-dataplane — 技术方案

## 0. 总体思路

数据面与调度面分两刀：
1. **worker 侧**（FR-401）在 worker 内部加一个 **per-request standalone 模式**：不新建模型/不改 `num_domains`，只在每个请求的命令执行期间把各层 `HcpRingAttentionBackend` 切到 standalone（有效域数=1、忽略 transport 做本地 KV attention、禁用 decode Q-ring 分片），完成后按需切回。worker 命令循环本来就是逐条串行处理，模式是命令执行期状态，不存在并发命令竞争。
2. **coordinator 侧**（FR-402/403/404）在既有控制面上加「CP=1 单域派发」这一支：纯函数做单域准入与域选择，主循环按 `--dispatch-mode` 选择 CP=1 或 ring，域占用互斥按「CP=1 占一域、ring 占全部域」判定；同轮多域并发用「先全部发送、再按序回收」的批量 I/O。

现有 `ring` 路径完全不动（新增字段默认值/新方法默认返回 Err/默认模式 `ring`），因此 003 的全部语义与测试保持。

---

## 1. FR-401 worker standalone 数据面

### 1.1 protocol.rs

`WorkerCommand` 在 `Shutdown` 之后追加两个 variant（bincode enum tag 按声明顺序，既有 0..9 不变）：

```rust
/// 004: CP=1 standalone prefill on a single domain (no KV ring exchange).
StandalonePrefill {
    request_id: u64,
    chunk: Vec<i64>,
    seq_offset: i64,
    position_ids: Option<Vec<i64>>,
    layer_kv_capacities: Option<Vec<usize>>,
},
/// 004: CP=1 standalone single-token decode on the request's owning domain.
StandaloneDecode { request_id: u64, token: i64 },
```

- 响应：复用 `WorkerResponse::PrefillDone { request_id, last_logits_bytes, global_seq_len }` 与 `DecodeDone { request_id, logits_bytes }`（语义与 ring 一致：logits f32 LE bytes，global_seq_len = prompt 结束位置）。
- 清理：复用 `WorkerCommand::ReleaseRequest`。
- 单测：bincode 往返（serialize/deserialize）`StandalonePrefill` / `StandaloneDecode`；断言旧 variant 的 tag 序号未变（可用既有 Python 测试/常量 `CMD_*` 对照）；`validate_*` 不涉及。

### 1.2 backend.rs（WorkerBackend trait）

新增默认方法（与 `prefill_request_with_reservation` / `decode_request` 同形）：

```rust
fn standalone_prefill_request(
    &mut self,
    request_id: u64,
    chunk: &[i64],
    seq_offset: usize,
    position_ids: Option<&[i64]>,
    _layer_kv_capacities: Option<&[usize]>,
) -> Result<(Vec<f32>, usize), String> {
    let _ = (request_id, chunk, seq_offset, position_ids);
    Err("standalone CP=1 prefill is not supported by this backend".to_string())
}

fn standalone_decode_request(&mut self, request_id: u64, token: i64) -> Result<Vec<f32>, String> {
    let _ = (request_id, token);
    Err("standalone CP=1 decode is not supported by this backend".to_string())
}
```

- 默认返回 Err：`VllmWorkerBackend` 等未实现后端收到 standalone 命令时 fail-closed，不静默做 ring 交换。
- 单测：默认实现返回 Err（用一个最小 mock 后端或直接对 VllmWorkerBackend 不调用；优先纯逻辑：`struct StubBackend` 实现 WorkerBackend 最小方法后断言 Err）。

### 1.3 ring.rs（HcpRingAttentionBackend）

- 新增字段 `standalone: bool`（`Default` / `from_weights` 初始化为 false；所有 struct literal 测试初始化补 `standalone: false`）。
- 新增 `pub fn set_standalone(&mut self, standalone: bool)`。
- `AttentionBackend` trait 增默认方法：

```rust
fn set_standalone(&mut self, _standalone: bool) {}
```

`HcpRingAttentionBackend` 覆盖为 `self.standalone = standalone;`。
- `forward`（约 1921 行）：

```rust
let use_decode_ring = seq_len == 1
    && attention_mask.is_none()
    && self.decode_ring
    && self.num_domains > 1
    && !self.standalone
    && self.is_prefill_done
    && self.kv_transport.as_ref().map(|t| t.supports_ring_packets()).unwrap_or(false);
```

  这样 standalone 的 decode 走 `cache.update(&k, &v)`（全量持久化）与普通 causal-free `ring_attention`（本地 KV 全量、无因果），与单域模型 decode 相同。
- `ring_attention`（约 925 / 981 行）：

```rust
let effective_domains = if self.standalone { 1 } else { self.num_domains };
let q_chunk_size = (seq_len as usize).div_ceil(effective_domains).clamp(1, 2048);
...
let has_transport = self.kv_transport.is_some() && !self.standalone;
```

  - `has_transport=false` 时：不构造 `local_micro_blocks`、不进 `if has_transport { num_rounds = ... }` 交换块，走既有 `else` 分支「无 transport：只做本地 KV compute」；`apply_causal = attention_mask.is_some()`，因果仍由 `process_kv_block` 用全局位置比较实现；`global_seq_start = self.seq_offset`（standalone prefill 由 coordinator 传 `seq_offset=0`、`position_ids=Some(0..prompt_len)` 且 `set_distributed(domain_id, 0, None)` 把 `seq_offset` 重置为 0）。
  - 注意 `set_distributed` 目前 `kv_base_global_start = seq_offset`；standalone prefill 也调它把 `seq_offset` 置 0（`do_prefill` 传入的 seq_offset）。
  - 注意 `is_prefill_done/prefill_kv_len` 是每层 attention 的请求期状态，`do_prefill` 已通过 `set_distributed(..., None)` 重置；standalone decode 不改这两个字段的语义（在 standalone 下也不参与 `use_decode_ring` 判断）。
- 单测（attention 层，mock transport）：
  1. 构造 `num_domains=2` 的两个同权重 backend（domain0/domain1）+ `LinkedMockKvTransport` 对；`set_distributed(0, 0, Some(t0))` 后 `set_standalone(true)`；对照 `num_domains=1`、无 transport 的 reference backend：同一随机输入 prompt（预填 + 2 步 decode）的 `forward` 输出 `max|Δ|` 在阈值内（Float CPU 可断言 < 1e-3 或严格一致：算子同序则 bitwise 相等，留小容差），且 mock transport 的 `wire_bytes_sent/recv`（或等价计数）为 0；另一 domain1 的 transport 也未收到任何块。
  2. `set_standalone(false)` 后原有 ring 行为恢复（复用既有 ring 单测直接覆盖）。

### 1.4 tch_backend.rs

- `RequestContext` 增 `pub standalone: bool`（Ring 路径插入时 false）。
- `do_prefill` 增参数 `standalone: bool`（由 `do_request_prefill` / `prefill_request_with_reservation` 传入；单请求 `prefill()` 传 false）。内部：
  - 进入前在循环里 `layer.attention.set_standalone(standalone)`（与既有 `set_distributed` 一并）；
  - 现有 reserved / non-reserved KV cache 构造不变；
  - `seq_offset` 按传入值（standalone 传 0）。
- `do_request_prefill` 增参数 `standalone: bool`：新请求路径传下去，`RequestContext { kv_caches, global_seq_len, is_prefill_done, standalone }`；已存在 request 的 positioned continuation 路径必须 `standalone=false`（keep_kv 仅 ring，coordinator 也会拒绝；后端侧若遇到 `standalone=true` 且已有 ctx，返回 Err fail-closed）。
- `prefill_request`/`prefill_request_with_reservation` 传 `standalone=false`（行为不变）。
- `standalone_prefill_request(...)`：`self.do_request_prefill(..., standalone=true)`。
- `decode_request`：取 ctx 后 `for layer in self.model.layers.iter_mut() { layer.attention.set_standalone(ctx.standalone); }` 并同时确保 `seq_offset`/distributed 状态不需要（decode 的 attention `seq_offset` 保持 prefill 时的 0；ring ctx 不受影响，ring decode 实际走 StationaryDecode 不经过 `decode_request`，legacy DecodeBatch 时 `standalone=false` 由 ring prefill 时设好）。
- `standalone_decode_request(request_id, token)`：与 `decode_request` 同逻辑，但强制 `set_standalone(true)`（对 ctx.standalone 校验：若 ctx 非 standalone 则返回 Err，防止命令串用）。
- `run_stationary_continuation` / `decode_stationary_step` 不走 attention forward，不受 standalone 标志影响；但为稳妥在 `release_request` 后无需重置（下一条 ring prefill 会重置）。
- 单测（tch_backend 层）：
  - 合成小模型权重（沿用 `create_synthetic_weights` + `TchWorkerBackend::from_model` 或 `LlamaModel::from_weights(config, weights, device, 1/2)`）：`num_domains=2` backend + mock transports → `standalone_prefill_request` + 2 步 `standalone_decode_request`；`num_domains=1` backend 单域 reference 同 prompt/steps；断言每步 logits argmax 一致且 max|Δ|/mean|Δ| 在阈值内；断言 mock transport 字节计数 0；断言 `request_contexts[rid].standalone == true`、KV 分片 `positions() == 0..len` 连续；
  - ring 路径回归：`prefill_request_with_reservation` + `decode_request` 后 `standalone == false`（既有测试已覆盖行为）；
  - `standalone_decode_request` 对不存在/非 standalone 的 request 返回 Err；
  - 可选 `#[ignore]` 真实 Qwen2-0.5B：两域 worker 构造（num_domains=2）standalone vs num_domains=1 golden，阈值同既有 real_qwen 测试。

### 1.5 runtime.rs

`run()` match 增加：

```rust
WorkerCommand::StandalonePrefill { request_id, chunk, seq_offset, position_ids, layer_kv_capacities } => {
    // 同 Prefill 分支，调用 backend.standalone_prefill_request(...)
    // 回 PrefillDone { request_id, last_logits_bytes, global_seq_len }
}
WorkerCommand::StandaloneDecode { request_id, token } => {
    // 调用 backend.standalone_decode_request(request_id, token)
    // 回 DecodeDone { request_id, logits_bytes }
}
```

错误映射同 Prefill/Decode（`?` 上抛或 `Error` 响应；注意现有分支用 `.map_err(...)?` 直接让 `run()` 返回 Err —— 保持同款；coordinator 侧通过 QUIC 断连/超时感知 fail-closed。为不改既有错误语义，先与 Prefill/Decode 相同处理）。

### 1.6 python/hcp_worker_sdk/bincode.py

- 常量 `CMD_STANDALONE_PREFILL = 10`、`CMD_STANDALONE_DECODE = 11`（注释注明仅 Rust worker 支持）。
- `decode_command` 对 tag 10/11 抛 `NotImplementedError("standalone CP=1 commands (tag ...) are not supported by the Python worker")`。
- 不提供 `encode_command`（coordinator 不会对 Python worker 发这两个命令；如需要可按 Prefill/Decode 同构补 encode 供测试往返）。
- 单测：Python 既有测试（若有 `test_*bincode*`）补 tag 10/11 报错断言；`py_compile` 通过。

---

## 2. FR-402 单域准入与域选择（admission.rs）

新增公开函数（全部纯函数，无网络依赖）：

```rust
pub fn standalone_layer_capacities(
    prompt_tokens: usize,
    max_tokens: usize,
    layers: usize,
) -> Result<Vec<usize>, AdmissionError> {
    if layers == 0 { return Err(AdmissionError::NoLayers); }
    let cap = prompt_tokens
        .checked_add(max_tokens)
        .ok_or(AdmissionError::ArithmeticOverflow)?;
    Ok(vec![cap; layers])
}

pub fn evaluate_standalone_demand(
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    domain: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    layers: usize,
    geom: &KvGeometry,
    workspace_reserve_mb: u64,
) -> Result<DemandEstimate, AdmissionError>
```

- 校验 `domain < raw_capacity_mb.len()` 且与 `active_kv_bytes.len()` 一致（否则 `CountMismatch`）；`layer_caps = standalone_layer_capacities(...)?`；调用 `evaluate_demand(&raw_capacity_mb[domain..domain+1], &active_kv_bytes[domain..domain+1], &[prompt_tokens], &[layer_caps], geom, workspace_reserve_mb)`。
- 单域 `active` 检查与其他域无关（向量只含该域）。

```rust
pub enum Cp1DomainDecision {
    Admissible { domain: usize, estimate: DemandEstimate },
    WaitForCapacity,
    NotAdmissible { reason: String },
}

pub fn select_cp1_domain(
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    prompt_tokens: usize,
    max_tokens: usize,
    layers: usize,
    geom: &KvGeometry,
    workspace_reserve_mb: u64,
) -> Cp1DomainDecision
```

- 对 `domain in 0..domains` 调 `evaluate_standalone_demand`（当前 active）：`Ok(est)` 计算 headroom：
  `capacity_bytes(raw) - workspace_bytes - active[domain] - est.total_kv_bytes_per_domain[0]`（用 saturating_sub/u128 防溢出；`raw==u64::MAX` 或非法走 Err）。
  在所有 Ok 中取 headroom 最大者（平手取更小 domain）。
- 若当前无 Ok：把 `active` 换成全 0 再逐域评估；若有 Ok → `WaitForCapacity`；否则取首个域的错误作为 `NotAdmissible { reason: format!("capacity: no single domain fits request: {err}") }`（`err` 文本含 domain/required/capacity 信息）。
- 注意 `active_kv_bytes` 来自全局 `kv_ledger.used_bytes()`，其中 ring 请求占全部域、CP=1 请求只占其域（S4-3 账本向量保证）。
- 单测（纯逻辑，无 QUIC）：
  - `standalone_layer_capacities`：`prompt+max_tokens` 每层；溢出报错；layers=0 报错；
  - `evaluate_standalone_demand`：手工数值（24 层 Qwen2-0.5B 几何 bptpl=512：`[256, 3]` → p_kv = 24*256*512=3,145,728；d_kv = 24*3*512=36,864；total=3,182,592；workspace=1536 MiB）；
  - 一字节越界（把 raw capacity 调到刚好差 1 字节）；
  - `select_cp1_domain`：仅 domain1 可行 → 选 1；两域均可 → 选 headroom 大者；domain0 active 占满后选 domain1；当前都不可行但空账本可行 → WaitForCapacity；空账本都不可行 → NotAdmissible；平手按小 domain；未知容量（u64::MAX）→ NotAdmissible/Err 文本。

---

## 3. FR-403 coordinator CP=1 派发、decode 与域互斥

### 3.1 CLI 与模式

`CoordinatorArgs` 增 `dispatch_mode: DispatchMode`；`--dispatch-mode ring|cp1|adaptive`（默认 `ring`），解析失败 panic 带说明；启动日志打印 `[coordinator] dispatch mode: <name>`。

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchMode { Ring, Cp1, Adaptive }
impl DispatchMode {
    fn from_str(s: &str) -> Result<Self, String> { ... }
    fn as_str(&self) -> &'static str { ... }
}
```

### 3.2 域占用与模式选择（纯函数，放在 coordinator.rs 或新 `distributed/dispatch.rs`，推荐新模块便于单测）

新增 `rust/src/distributed/dispatch.rs`（纯逻辑）：

```rust
#[derive(Clone, Debug, PartialEq)]
pub enum DispatchDecision {
    Cp1 { domain: usize },
    Ring,
}

/// 域占用表：哪些域被 active CP=1 请求占用 / 是否有 active ring 请求。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DomainOccupancy {
    pub cp1_owner: Vec<Option<u64>>, // per domain -> request_id
    pub ring_active: usize,          // number of active ring requests
}
impl DomainOccupancy {
    pub fn cp1_domains(&self) -> Vec<usize>;
    pub fn free_for_cp1(&self, domain: usize) -> bool; // cp1_owner[d].is_none() && ring_active == 0
    pub fn ring_allowed(&self) -> bool;                // no cp1 owners active
}

/// pending 条目的调度探测结果（按模式）。
pub enum JobProbe {
    Cp1 { admissible_now: bool, reject: Option<String> },
    Ring { admissible_now: bool, reject: Option<String> },
}

/// 需求：未入队（待选）请求的属性。
pub struct DispatchCandidate {
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub keep_kv: bool,
    pub append: bool,
}
```

决策函数：

```rust
pub fn probe_job_dispatch(
    mode: DispatchMode,
    cand: &DispatchCandidate,
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    occupancy: &DomainOccupancy,
    layers: usize,
    geom: &KvGeometry,
    workspace_reserve_mb: u64,
    ring_probe: impl FnOnce() -> Result<(), (bool, String)>, // (admissible_now, reject_reason)
) -> Result<DispatchProbe, String> // 或返回枚举
```

纯逻辑部分尽量独立可测（把 ring probe 作为入参或先算好传入）：
- 若 `cand.append || cand.keep_kv` 且 `mode != Ring` → `reject = Some("keep_kv_requires_ring")`（探测拒绝）。
- CP=1 候选评估：先把 `occupancy.cp1_owner` 各域视为额外 active？实际用 `active_kv_bytes` 已含 CP=1 active 的账本，域被占信息由 `occupancy` 给出。`select_cp1_domain(raw, active, ...)`：
  - `Admissible { domain, .. }` 且 `free_for_cp1(domain)` → CP=1 admissible_now=true；若选中的域被同域 CP=1 占用（说明账本里该域也只有该请求，但域占用需等待）→ 尝试跳过被占域，在剩余空闲域上重算；都不可行则：
  - `WaitForCapacity` → CP=1 admissible_now=false（等待）
  - `NotAdmissible { reason }` → CP=1 reject=Some(reason)
- `mode == Cp1`：只用 CP=1 探测；reject → 请求拒绝；否则等待/准入。
- `mode == Adaptive`：若 CP=1 探测 `Admissible` 且有空闲域 → 选 CP=1（admissible_now=true）；否则若 `ring_probe` Ok 且 ring 占用允许（无 CP=1 active，`occupancy.ring_allowed()`）→ Ring 候选（admissible_now = ring admissible_now）；若 CP=1 与 ring 都 reject（空账本放不下）→ 拒绝（取 ring 或 cp1 的 reason；优先 ring 的语义文本）；
- `mode == Ring`：直接走原逻辑（`ring_probe`）。

`dispatch_decision_after_select`：策略选中后确定实际执行路径（避免探测与派发漂移）：
```rust
pub enum SelectedDispatch { Cp1 { domain: usize }, Ring }
pub fn resolve_selected_dispatch(
    mode: DispatchMode,
    decision_hint: Option<DispatchDecision>, // 探测时记录的候选类型
    ...
) -> Result<SelectedDispatch, String>
```
简化：在调度循环中，探测阶段为每个 pending 条目返回 `PendingDispatch { kind: Cp1{domain} | Ring, admissible_now: bool, reject: Option<String> }`；策略 view 的 `admissible_now` = 探测无 reject && admissible_now；被选中后按该 kind 执行。不要选中后再重算（防止 state 变了导致漂移）；但要注意策略可能选中同一轮里另一个请求后占用情况变化——我们每次只选一个（S4-3），选中前只对当前 pending 做一次探测；派发前在 `prefill_standalone` 里重新做 ledger `try_reserve` 与 `evaluate_standalone_demand` 校验（原子，失败则拒绝/等待——若此时失败，直接返回 Err 走后缀 fail 路径还是放回 pending？简单：`prefill_standalone` 像 `prefill_single_request` 一样失败即 fail-closed 返回错误并拒绝该请求；因探测与派发在同一轮同一个 guard 下，账本/占用不会变，理论上不会漂移）。

### 3.3 groups / trace

- `GroupRegistry` 不改接口：CP=1 传 `cp_degree=1, domains=vec![d as u64]`。
- `TraceSink`：`RequestTrace` 增加按请求 `cp_degree`（已有字段，但 `enqueue` 默认填 domains；新增 `fn set_request_cp_degree(&mut self, request_id, cp_degree: usize)`；`prefill_accepted`/`decode_step`/`complete` 里 hops 用 `trace.cp_degree` 而不是 `self.domains`）。`enqueue` 默认仍 domains（ring 路径兼容）；CP=1 派发前/`prefill_accepted` 前调用 `set_request_cp_degree(rid, 1)` 并 `trace_skip_hops`（cp_degree=1 时 `layers * (cp_degree - 1) = 0` 自然为 0）。
- `prefill_hops`/`decode_hops` 的计算：`prefill_hops = self.layers * trace.cp_degree.saturating_sub(1)`；`decode_hops = trace.decode_steps * self.layers * trace.cp_degree.saturating_sub(1)`。

### 3.4 ActiveRequest / scheduler.rs

- `ActiveRequest` 增 `pub execution: ExecutionMode`；定义在 scheduler.rs 或 dispatch.rs：

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode { Ring, Cp1 { domain: u64 } }
impl Default for ExecutionMode { fn default() -> Self { ExecutionMode::Ring } }
```

- `prefill_single_request_inner` 填充 `execution: ExecutionMode::Ring`；`prefill_standalone_request`（coordinator.rs 新增）填充 `ExecutionMode::Cp1 { domain }`。
- 测试中构造 `ActiveRequest` 的字面量需要补字段（或 `..Default::default()` 不适用因结构体没有 Default；编译错误逐个补 `execution: ExecutionMode::Ring`）。注意 grep 所有 `ActiveRequest {` 构造点。

### 3.5 coordinator.rs：standalone prefill 函数

新增 `prefill_standalone_request(...)`（与 `prefill_single_request` 平行，签名多 `domain: usize`）：

- 输入：job、tokenizer、config、worker_streams（只使用 `worker_streams[domain]`）、domain、raw_worker_capacities、workspace_reserve_mb、kv_ledger、rt、export_logits_dir。
- 流程：
  1. tokenize prompt → `prompt_ids`、`prompt_tokens`；
  2. `standalone_layer_capacities(prompt_tokens, job.max_tokens, config.num_layers)` → `caps`；
  3. `evaluate_standalone_demand(raw_worker_capacities, kv_ledger.used_bytes(), domain, prompt_tokens, job.max_tokens, config.num_layers, &geom, workspace_reserve_mb)` → `estimate`；失败 → `job.tx.send([error: ...])` + `Err`（fail-closed）；
  4. 账本向量：`let mut reserve_vec = vec![0u64; raw_worker_capacities.len()]; reserve_vec[domain] = estimate.total_kv_bytes_per_domain[0];` `kv_ledger.try_reserve(job.request_id, &reserve_vec)` → `ReservationGuard`；
  5. 日志（复用关键词便于抓取）：`[coordinator] standalone request {id} domain {d} KV byte admission: p_kv=[...] d_kv=[...] workspace=[...] active=[...] total_kv=[...] status=accepted`（或与 ring 相同行格式加 `domain=`）；
  6. 向 `worker_streams[domain].0` 发送 `WorkerCommand::StandalonePrefill { request_id, chunk: prompt_ids.clone(), seq_offset: 0, position_ids: Some((0..prompt_tokens as i64).collect()), layer_kv_capacities: Some(caps) }`；
  7. 从 `worker_streams[domain].1` 收 `PrefillDone`（或 Error → 错误返回）；取 `last_logits_bytes`、`max_global_seq_len`；
  8. **不需要** SyncGlobalSeqLen（单域 global_seq_len 已正确；若发也仅发该域，跳过以减少出入）；
  9. 校验 logits 长度 = vocab_size、采样首 token（同 ring 路径）；可选 `--export-logits-dir` 导出 `request_{id}/prefill_last_logits_*.bin`（meta 加 `"mode": "cp1", "domain": domain`）；
  10. `reservation_guard.committed = true`；返回 `ActiveRequest { ..., chunk_boundaries: vec![0, prompt_tokens], next_position: prompt_tokens as i64, next_starter: 0, execution: ExecutionMode::Cp1 { domain: domain as u64 } }`。
- `release_on_error` 包装（与 ring 相同模式）：失败时向该域发送 `ReleaseRequest { request_id }`（只发该域）。

或若采用 S4-4 的批量并发：先抽出「准备/发送」和「接收/完成」两段，S4-3 单请求先直连复用；S4-4 再把批量发送与收集并起来。为减少重复，建议 S4-3 实现时就把 `standalone_prefill_request` 拆为 `prepare_standalone_prefill(...) -> PreparedCp1 { plan }`（含 tokenize、admission、账本预留、发送命令）与 `finish_standalone_prefill(prepared, recv...)`；S4-3 单请求调用两者，S4-4 多域批量调用 `prepare`×k → 发送×k → `finish`×k。需要小心 `ReservationGuard` 与错误回滚在 prepare 阶段处理（失败即释放并返回错误）。

### 3.6 coordinator.rs：主循环接入

- 每轮 Phase 2a 开始前构建 `DomainOccupancy`：从 `scheduler.active_requests()` 收集（`ExecutionMode::Cp1 { domain }` → `cp1_owner[domain]=Some(rid)`；`ExecutionMode::Ring` → `ring_active += 1`）。
- 待探测函数：在现有 pending probe 循环里，根据 `args.dispatch_mode`：
  - `Ring`：保持原 `probe_pending_admission` 完全不变；
  - `Cp1` / `Adaptive`：按 `dispatch::probe_*` 逻辑：
    - cp1 探测用 `kv_ledger.used_bytes()` 与 `occupancy.cp1_owner`（被同域占用的域从候选剔除：可以对每个空闲域单独调用 `evaluate_standalone_demand`，或先算 `select_cp1_domain` 再检查占用；注意「被占用的域其实其账本已含该请求，可能在 headroom 排序里仍然排第一」——所以必须先过滤掉 occupied 域，再在剩余空闲域里选 headroom 最大。因此 `select_cp1_domain` 需支持 `excluded_domains: &[usize]` 或传入 mask；spec 里描述为 `select_cp1_domain(..., allowed_domains: &[usize])`。实现时给 §2 的函数加 `excluded: &[bool]` 参数或单独 `select_cp1_domain_among(candidates)`）。
    - ring 探测用现有 `probe_pending_admission`（仅当 `occupancy.ring_allowed()` 且无 cp1 active 时视为可等待/可准入？ring 探测的 admissible_now 应叠加 `ring_allowed()`：若存在 cp1 active 则 ring admissible_now=false（等待）；空账本仍不可容纳 → reject）。
  - 探测结果转为 `PendingProbe::{Admissible, WaitForCapacity, Reject(reason)}` 给 `plan_pending_decisions`（策略接口不变）。因为不同候选可能是 CP1 或 Ring，`plan_pending_decisions` 选出一个 index 后，再从该条目的探测记录取执行路径（需要保留每个 pending 条目的 chosen kind；可以在探测循环里收集 `Vec<Option<DispatchKind>>` 与 pending 索引对齐，`apply_pending_plan` 之后用 index 取回）。
- 选中后执行：
  - `job.append`：非 Ring 模式已在探测时拒绝（append 是 keep_kv 家族）；`Ring` 模式保持既有代码。
  - 非 append 选中：
    - `DispatchKind::Cp1 { domain }`：`keep_kv` 已被拒绝；`groups.create(job_request_id, 1, vec![domain as u64], now_ms)` + `begin_forming`；调用 `prefill_standalone_request(...)`；成功：`active_counter++`、`groups.activate`、`groups_formed++`、`trace_sink.set_request_cp_degree(rid, 1)`、`trace_sink.group_active`、`prefill_accepted`、`scheduler.add_active`；失败：`groups.fail`、`trace_sink.group_failed`、`trace_sink.fail`（ReleaseRequest 由 `prefill_standalone_request` 的 error cleanup 发）。
    - `DispatchKind::Ring`：既有分支（`groups.create(cp_degree, group_domains)` ... `prefill_single_request`）。
- 拒绝 reason：`cp1` 模式下 `NotAdmissible` 的 reason 以 `capacity:` 开头（与既有 `capacity: domain ...` 文本风格一致），确保既有「拒绝 reason 含 capacity」的冒烟/脚本抓取兼容。

### 3.7 coordinator.rs：decode 与完成路径

- `decode_iteration`（当前签名 `(&mut scheduler, worker_streams, capacity_tickets, layers, eos_token, vocab_size, rt)`）改造：
  - 收集 active ids 排序；对每个 active：若 `ExecutionMode::Cp1 { domain }`：
    - S4-3 单请求版本：向 `worker_streams[domain].0` 发 `StandaloneDecode { request_id, token: req.next_token }`，从 `worker_streams[domain].1` 收 `DecodeDone { request_id, logits_bytes }` → `logits_vec`；与 ring 相同的 logits 长度校验/采样/`generated_ids.push`/`next_token`/`next_position = position + 1`/finish_reason 判定（`eos` / `max_tokens`）；`next_starter` 无关（保持 0）。
    - S4-4 批量版本：先对所有 CP=1 active 发送 `StandaloneDecode`，再按排序顺序逐个收 `DecodeDone`。
  - 若 `decode_result` 为 `Err`：现有错误处理把所有 active 请求 fail 并释放账本。CP=1 语义上单域 decode 失败只应影响该请求（S5）；可把 CP=1 的 per-request 错误在 `decode_iteration` 内处理为单请求 fail（返回 `(completed, failed)` 或类似），ring 错误仍沿用全体 fail。S4-3 先保证「standalone decode 命令错误 → 该请求 fail（返回 Err 会被 outer 处理）」，S4-4 把 per-domain 错误隔离为单请求 fail；在 S4-3 的实现里可直接 per-request 处理：`StandaloneDecode` 发送失败/收到 Error → 记入 `failed_cp1` 列表，outer 循环对这些请求 `groups.fail` + ledger release + worker release（只该域）+ `trace_sink.fail` + `result_tx` 错误结果。这样 satisfy S5。
- 完成路径（Phase 2b `Ok(completed)`）：
  - `ReleaseRequest` 发送：对每个 completed 请求，若为 CP=1 → 只向 `worker_streams[domain]` 发送；若 Ring → 保持广播全部域。
  - `groups.release` / `kv_ledger.release` / `trace_sink.complete` / 结果发送逻辑不变。
- `--dispatch-mode` 与 keep_kv/append：探测阶段对 `mode != Ring && (job.keep_kv || job.append)` 直接 `Reject("keep_kv_requires_ring")`（通过 `PendingAdmission::Reject` 路径）。

### 3.8 测试（S4-3）

纯逻辑（新 `dispatch.rs` 单测 + coordinator 既有单测风格）：
- `DispatchMode::from_str` 解析（ring/cp1/adaptive/未知报错）；`as_str` 往返；
- `DomainOccupancy`：空/单 CP=1/ring active 的 `free_for_cp1`/`ring_allowed`/`cp1_domains`；
- `probe` 决策：`cp1` 不可容纳 → reject（冒烟文本含 `capacity`）；`cp1` 单域可行但域被同域占用 → Wait；`cp1` 无空闲域但等待可解 → Wait（不是 reject）；`adaptive` 单域不可行但 ring 可行 → Ring 候选；`adaptive` 两者都不可行 → reject；`ring` 模式保持原 probe；
- CP=1 账本向量：`try_reserve` 后仅目标域 `used_bytes` 增加，其他域不变；`release` 后归零（恰好一次）；
- CP=1 `release_on_error` 只发目标域（可用已有 release 语义测试或纯逻辑检查选中域）；
- trace：`set_request_cp_degree(1)` 后 `prefill_hops=0`、`decode_hops=0`；ring 请求仍 `layers*(domains-1)`（更新既有 trace 单测如有需要）。

---

## 4. FR-404 多域 CP=1 并发（dispatch-all-then-collect）

- **Pre-fill 批量**：Phase 2a 在 `cp1`/`adaptive` 下，当存在多个候选且存在多个空闲域时：
  1. 记录本轮已选集合与临时账本副本（或在 `kv_ledger` 上逐次 `try_reserve`，失败即回滚已选集合）；
  2. 循环调用策略选择（每选一个后从 pending 移除、把该请求的 `reserve_vec` 预扣进账本并更新占用视图；最多选到无空闲域或策略 Wait 或选中 Ring 候选为止——若选中 Ring 候选且已有 CP=1 已选，由于互斥规则不应同轮混合，遇到 Ring 候选即停止本轮 CP=1 批量）；
  3. 对每个已选 CP=1 请求 `groups.create(1, [d])` + `begin_forming` + `prepare_standalone_prefill`（发送 `StandalonePrefill` 到各自域）；
  4. 按选定顺序 `finish_standalone_prefill` 收集 `PrefillDone`（顺序回收不影响并行计算，因发送已完成）；成功者 `activate`/`add_active`/trace；失败者单请求 fail + 只释放该域 `ReleaseRequest` + 账本释放 + `groups.fail`；
  5. 任一 prefill 失败不回滚其他已选请求（请求级隔离）。
- **Decode 批量**：`decode_iteration` 对 CP=1 active 请求：先向各域发送 `StandaloneDecode`（逐个 `send_command_quic` 立即返回），再逐个 `recv_response_quic`；按序采样更新状态；单个失败只 fail 该请求。Ring active 仍走 `stationary_decode`（互斥保证不与 CP=1 同轮共存；若同时存在则按 ring 先/后分别处理，稳妥起见 ring 路径保持原样）。
- 测试：纯逻辑测试批量选择/预扣/回滚（不连 QUIC，抽出 `plan_cp1_batch(...)` 纯函数：输入 pending 条目列表 + 探测/账本/占用 → 选出 `Vec<(index, domain)>`，并给出每个选中请求的账本预留向量；失败回滚语义以纯函数表达）。实际并发墙钟证据由 S4-5 冒烟给出。

---

## 5. FR-405 两域冒烟与 G3

- 脚本 `scripts/run_cp1_smoke.sh`（参考 `scripts/run_scheduler_v1_smoke.sh` 的结构、日志目录、PHASE 约定）：
  - PHASE=cp1：两域（Mac MPS worker0 + laptop 4060 worker1）启动 coordinator `--dispatch-mode cp1 --scheduling-policy fcfs --trace-jsonl ... --export-logits-dir ...`；并发发两个短请求（如 64/128 token）→ 预期分别落在 domain0/domain1（trace `cp_degree=1`，组 `domains` 各一），两请求 prefill/decode 时间窗重叠、总时长明显短于串行 ring 全量（记录实测）；再发一个超大 prompt 触发 `--activation-reserve-mb` 内单域不可容纳拒绝（reason=capacity）；`/metrics` 检查 groups_formed/released/rejected。
  - PHASE=ring 对照：同负载 `--dispatch-mode ring` 记录（复用 003 的路径）。
  - PHASE=adaptive：一个单域可容纳短请求 + 一个单域不可容纳但整环可容纳长请求（用模型级/较小长度按实际容量设计，若物理长请求受带宽限制则诚实记录仅在单域拒绝/ring 接受层面验证），观察短请求 cp_degree=1、长请求 cp_degree=2。
  - PHASE=g3：同机/两域部署下 `--dispatch-mode cp1` 单域 CP=1 请求导出 logits，与单机 golden（num_domains=1）比较（`scripts/compare_logits_dir.py`），记录 step0..k 的 argmax/max diff/margin。
  - worker 日志检查：CP=1 请求执行期间无 `ring_attention` 微块传输日志（或 `wire_sent_bytes` 为 0），确认 standalone 未走 ring 交换。
- 产出：`reports/004-cp1-smoke/cmd.txt` + `summary.md`（含 commit、运行时间、每阶段命令/结果/诚实边界）；raw 目录按 `.gitignore` 不入库。
- 如实记录项：两域硬件动态容量（6505/6605 vs 6633 等）；cp1 并发度量（墙钟 vs 串行和）；G3 非 bitwise；adaptive 长请求物理 run 可能受 Tailscale 0.1–0.2 MB/s 限制（若无法物理验证则写明用模型级或中等长度替代）。

---

## 6. 改动文件清单（预计）

| 文件 | 任务 | 改动 |
|---|---|---|
| `rust/src/distributed/protocol.rs` | S4-1 | `StandalonePrefill` / `StandaloneDecode` variant + 单测 |
| `rust/src/worker_sdk/backend.rs` | S4-1 | trait 默认方法（Err）+ 单测 |
| `rust/src/worker_sdk/runtime.rs` | S4-1 | 命令 match 两个新分支 |
| `rust/src/model/attention/backend.rs` | S4-1 | `set_standalone` 默认 no-op |
| `rust/src/model/attention/ring.rs` | S4-1 | `standalone` 字段/`set_standalone`/gate/effective_domains/has_transport + 单测 |
| `rust/src/worker_sdk/tch_backend.rs` | S4-1 | `RequestContext.standalone`、`standalone_prefill_request`/`standalone_decode_request`、ring 路径置 false + 单测 |
| `python/hcp_worker_sdk/bincode.py` | S4-1 | tag 10/11 明确 `NotImplementedError` + 测试 |
| `rust/src/distributed/admission.rs` | S4-2 | `standalone_layer_capacities` / `evaluate_standalone_demand` / `select_cp1_domain` + 单测 |
| `rust/src/distributed/dispatch.rs`（新） | S4-3 | `DispatchMode` / `DomainOccupancy` / `DispatchDecision` / probe 纯函数 + 单测；S4-4 加批量 `plan_cp1_batch` |
| `rust/src/distributed/mod.rs` | S4-3 | `pub mod dispatch;` |
| `rust/src/distributed/scheduler.rs` | S4-3 | `ExecutionMode` + `ActiveRequest.execution` |
| `rust/src/distributed/coordinator.rs` | S4-3/S4-4 | CLI、探测、`prefill_standalone_request`（prepare/finish）、主循环接入、`decode_iteration`、完成释放域、TraceSink `cp_degree`/hops、keep_kv 拒绝 + 单测 |
| `scripts/run_cp1_smoke.sh` + `reports/004-cp1-smoke/{cmd.txt,summary.md}` | S4-5 | 两域冒烟与 G3 记录 |
| `docs/specs/004-cp1-dataplane/*`、`docs/specs/README.md`、`docs/specs/000-thesis-program/{plan,tasks}.md` | 本 spec / S4-Z | 规格、清单、收尾 |

---

## 7. 验证命令与风险

### 7.1 命令

```bash
cd rust && touch build.rs && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true cargo test --lib
# 定向：cargo test --lib standalone / dispatch / admission:: / smoke
cargo check --lib --message-format short
cargo build --features tch-backend --release
python3 -m py_compile python/hcp_worker_sdk/bincode.py
# 既有 Python 测试（如 python/test_*.py）
```

### 7.2 风险与回退

- **standalone 数值不一致**：standalone 走 `ring_attention` 的本地 KV compute 分支（online softmax 分块），与单域 `num_domains=1` 同构；若分块/掩码细节有差异，单测会捕获；必要时对照 `infer.rs` 的 golden 路径（`LlamaModel::from_weights(..., 1)`）调阈值并记录（非 bitwise）。
- **KV cache 预留语义**：standalone 使用 `ReservedPositioned` 时 `update` 需 `prepare_positions`（model.forward 已调用）； capacities 用 `prompt_tokens + max_tokens` 覆盖 `max_tokens - 1` 次 decode forward 的位置；若 `max_tokens=0` 等边界在 admission/采样前已校验，不回归既有测试。
- **bincode 兼容**：只追加 variant，不改既有 variant 字段顺序/类型；Python tag 常量只在末尾追加。
- **ring 回归**：`set_standalone(false)` 恢复默认路径；所有 ring 测试须全绿；默认 `--dispatch-mode ring` 不改主循环行为。
- **并发复杂度**：S4-3 先做单请求 CP=1 端到端（保证正确与可观测），S4-4 再做批量并发；若批量遇到复杂度/时序问题，回退到「每轮一个 CP=1」的 S4-3 状态（仍然满足单请求 CP=1 与多域交错，只是无同轮并发），并在 summary 中诚实标注。
- **两域冒烟**：laptop SSH 需 `required_permissions='all'`；两端 build 需 `rsync rust/` 到 `/tmp/hcp-...-src`；若远端不可达或带宽不足，记录并降级为单机多 worker 本地进程（loopback QUIC），诚实标注。
