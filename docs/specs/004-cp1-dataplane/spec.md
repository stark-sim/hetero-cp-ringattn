# 004 cp1-dataplane — 多域 ring 上的每请求 CP=1 单域数据面

状态：closed（2026-12-25 完成；S4-Z 汇总见 tasks.md，图记忆 evidence-cp1-dataplane-s4-5-20261225 / evidence-cp1-dataplane-s4-z-20261225）
来源：`docs/specs/000-thesis-program/tasks.md` M1.3 注记 + 003 spec §4 非目标（「多域 ring 上每请求 CP=1 单域独立执行」拆到 004）；000 FR-2（请求级并行）、FR-3（弹性 CP 组）、E2/E3 对照臂依赖。
目的：让多域部署的 worker 能以「单域整序列本地 attention」方式执行一个完整请求（prefill + decode），不经过 KV ring 传输；coordinator 把普通请求按 CP=1 派发到单个域，并支持同轮多域并发与 adaptive 回退 ring；既有 ring 路径语义不变。

## 1. 问题

- 003 的控制面里组 `cp_degree` v1 固定等于部署域数。worker 端每层 `HcpRingAttentionBackend` 在构造期固定 `num_domains`，`forward` 只要 `kv_transport.is_some()` 就在 `ring_attention` 中做 KV 环交换，decode 也会走 `use_decode_ring` 分片持久化；因此在多域部署上任何请求都必然跨所有域。
- 后果：短/普通请求被拉进 ring（KV 交换、N-1 跳、受慢域与链路拖累）；一个长请求占据整张 ring，其他请求只能等它完成；不满足 000 FR-2「普通请求 CP=1、跨 worker 并行、互不共享 ring、不得互相阻塞等待」。
- 需要三件事：
  1. **worker 数据面**：per-request 的 standalone CP=1 执行模式——单域完成整条 prompt 的 prefill 与后续 decode，零 KV ring 传输，且不破坏现有 ring 语义。
  2. **coordinator 控制面**：CP=1 单域准入（复用 P/workspace/D 字节模型）、域选择、派发/解码/释放、域占用互斥（CP=1 占一域；ring 组占全部域）、组记录 `cp_degree=1, domains=[d]`。
  3. **对照开关与观测**：`--dispatch-mode ring|cp1|adaptive` 可切换；trace 的 `cp_degree`/hop 为真实值；两域冒烟给出 CP=1 落单域与并发证据、G3 正确性对比。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 普通短请求池 | 两域部署（Mac MPS + laptop CUDA）同时到达多个短请求，`--dispatch-mode cp1` 或 `adaptive` | 每个请求由一个域独立完成（`cp_degree=1`, `domains=[d]`），无 KV ring 传输；不同域的 CP=1 请求同轮并发执行，互不共享 ring |
| S2 混合/长请求 | 超过单域容量的长请求与短请求混合，`--dispatch-mode adaptive` | 单域可容纳 → CP=1；单域放不下但整环放得下 → 沿用既有 ring 组（`cp_degree=N`）；都放不下 → 不可容纳即拒绝（带 reason） |
| S3 单域容量边界 | `--dispatch-mode cp1` 下请求超过任一单域容量 | 明确拒绝（`reason=capacity`），不偷偷落到 ring；用于 E3「1 域 vs 2 域 CP」边界对照 |
| S4 正确性 | 两域部署下 CP=1 单域请求 + logits 导出 | 由 `num_domains=2` 构造的 worker 以 standalone 执行的 logits 与单机 golden（`num_domains=1`）在噪声地板内一致（argmax 一致；非 bitwise gate） |
| S5 失败隔离与资源释放 | 某域 standalone prefill/decode 失败 | 该请求 fail-closed：返回错误、只向该域发 `ReleaseRequest`、账本与组记录恰好一次释放；另一域的 CP=1 请求不受影响 |
| S6 既有行为不回归 | 默认 `--dispatch-mode ring` | 与 003 完全一致：全 ring 组、既有一切测试/冒烟行为不变 |

## 3. 功能需求（FR）

- **FR-401 worker standalone CP=1 数据面**
  - **protocol**（`rust/src/distributed/protocol.rs`）：`WorkerCommand` 末尾追加（保持既有 variant 序号 0..9 不变，避免破坏 Python SDK 与旧测试）：
    - `StandalonePrefill { request_id: u64, chunk: Vec<i64>, seq_offset: i64, position_ids: Option<Vec<i64>>, layer_kv_capacities: Option<Vec<usize>> }`
    - `StandaloneDecode { request_id: u64, token: i64 }`
    响应复用 `PrefillDone` / `DecodeDone` / `Error`；清理复用 `ReleaseRequest`。
  - **trait**（`rust/src/worker_sdk/backend.rs`）：新增默认方法 `standalone_prefill_request(...)`、`standalone_decode_request(...)`；默认实现返回 `Err`（fail-closed：不支持 standalone 的后端不得静默走 ring 交换）。`TchWorkerBackend` 覆盖实现。
  - **TchWorkerBackend**（`rust/src/worker_sdk/tch_backend.rs`）：
    - `RequestContext` 增 `standalone: bool`；
    - standalone prefill：整条 prompt 单 chunk、`seq_offset=0`，各层 attention 置 standalone 后复用既有 `do_prefill` 逻辑（保留可选 `layer_kv_capacities` 预留；无预留则 `create_kv_caches()`），结果存入 `request_contexts[request_id]`（`standalone=true`）；
    - standalone decode：恢复 ctx 前各层置 standalone，forward 后保存状态；
    - ring 命令路径（`prefill_request` / `prefill_request_with_reservation` / `decode_request`）进入前把各层置回非 standalone，既有 ring 语义不变；
    - worker 命令循环（`worker_sdk/runtime.rs`）处理 `StandalonePrefill` / `StandaloneDecode`：调用 trait 方法、返回 `PrefillDone { request_id, last_logits_bytes, global_seq_len }` / `DecodeDone { request_id, logits_bytes }`。
  - **HcpRingAttentionBackend**（`rust/src/model/attention/ring.rs`）：
    - 新增字段 `standalone: bool`（默认 false）与 `set_standalone(&mut self, bool)`（`AttentionBackend` trait 增默认 no-op 方法，`HcpRingAttentionBackend` 覆盖）；
    - `forward` 中 `use_decode_ring` 增加 `&& !self.standalone`；
    - `ring_attention` 中 `effective_num_domains = if self.standalone { 1 } else { self.num_domains }` 用于 `q_chunk_size`；`has_transport = self.kv_transport.is_some() && !self.standalone`——standalone 走既有「无 transport：只做本地 KV compute」分支，因果性仍按全局位置比较（与单域模型等价）。
  - **Python SDK**（`python/hcp_worker_sdk/bincode.py`）：`decode_command` 对 tag 10/11（standalone）明确抛 `NotImplementedError`（与 stationary/NIXL 命令同款，不崩溃、不误解已有命令）。
  - **验收**：
    1. attention 层单测：`num_domains=2` + mock transport 的 standalone prefill/decode 与 `num_domains=1` 本地 reference 输出一致，且 mock transport 的 KV 传输字节计数为 0；
    2. tch_backend 层单测：`num_domains=2` backend 的 standalone prefill + 多步 standalone decode 与 `num_domains=1` 单域 reference 的 logits argmax 一致、max/mean 差在阈值内（CPU 小模型）；`#[ignore]` 的真实 Qwen2-0.5B standalone 对比可选跑；
    3. ring 路径回归：既有 ring / stationary / 两 worker 测试全绿；
    4. Python：`decode_command` 对 tag 10/11 明确报错；`python3 -m py_compile` 与既有 Python 单测通过。

- **FR-402 CP=1 单域准入与域选择（纯函数，`rust/src/distributed/admission.rs`）**
  - `standalone_layer_capacities(prompt_tokens, max_tokens, layers) -> Result<Vec<usize>, AdmissionError>`：单域独占全部 decode 位置，每层容量 `prompt_tokens + max_tokens`（checked_add + `NoLayers` 校验）。
  - `evaluate_standalone_demand(raw_capacity_mb: &[u64], active_kv_bytes: &[u64], domain: usize, prompt_tokens, max_tokens, layers, geom, workspace_reserve_mb) -> Result<DemandEstimate, AdmissionError>`：以单元素切片 `[raw[d]] / [active[d]] / chunk=[prompt_tokens] / layer_caps=[standalone_layer_capacities]` 复用 `evaluate_demand`；保持一字节越界、未知容量、溢出、零几何 fail-closed。
  - `Cp1DomainDecision::{ Admissible { domain: usize, estimate: DemandEstimate }, WaitForCapacity, NotAdmissible { reason: String } }`
    `select_cp1_domain(raw_capacity_mb, active_kv_bytes, prompt_tokens, max_tokens, layers, geom, workspace_reserve_mb) -> Cp1DomainDecision`：
    - 对每个域用当前 `active_kv_bytes` 评估；可行域中取「剩余 headroom = capacity_bytes − workspace − active − total_kv」最大者，平手取更小 domain id；
    - 当前活跃账本下都不可行，但空账本（active=0）下存在可行域 → `WaitForCapacity`；
    - 空账本下也无域可行 → `NotAdmissible { reason }`（含 capacity/domain 说明，供拒绝 reason）。
  - **验收**：纯单测覆盖：仅 domain1 可行、两域均可取 headroom 大者、domain0 被活跃占用后选 domain1、一字节越界、空账本不可容纳 → `NotAdmissible`、可等待 → `WaitForCapacity`、平手确定性、未知容量/零层 fail-closed。

- **FR-403 coordinator CP=1 派发、decode 与域互斥（`rust/src/distributed/coordinator.rs` + `scheduler.rs`）**
  - **CLI**：`--dispatch-mode ring|cp1|adaptive`（默认 `ring`，保持既有行为）。
    - `ring`：不做 standalone 探测，走原路径；
    - `cp1`：所有新请求只按 CP=1 单域派发；空账本下单域不可容纳即拒绝（`reason=capacity`），不回落 ring；
    - `adaptive`：优先 CP=1（空账本可容纳入单域即可）；单域不可容纳且整环可容纳 → 既有 ring 组；都不可容纳 → 拒绝。
  - **域占用互斥**（确定性规则）：CP=1 请求占用其域直到完成释放；同一域同一时刻至多一个 CP=1 active 请求；ring 组占全部域——存在 ring active 请求时不得接纳 CP=1 请求，存在 CP=1 active 请求时不得接纳 ring 请求（候选保持 pending，等 active 清空）；`cp1` 模式下请求在无空闲域时保持 pending（`WaitForCapacity`），不拒绝。
  - **调度探测**：pending probe 按模式给出：CP=1 探测（`select_cp1_domain`，扣除已被 active CP=1 占用的域）和/或 ring 探测（现有 `probe_pending_admission`）；`cp1` 下 `NotAdmissible` 即拒绝；可容纳但域被占/账本不足 → 可等待（策略按其 `admissible_now` 选择）；`adaptive` 下单域不可行但 ring 可行 → 标为 ring 候选。
  - **派发路径**：选中请求按 `DispatchDecision::{Cp1{domain}, Ring}` 执行：
    - CP=1：`groups.create(request_id, cp_degree=1, domains=[d], now_ms)` + `begin_forming`；只向 domain d 的流发送 `StandalonePrefill`（`chunk = 整条 prompt`，`seq_offset=0`，`position_ids=Some(0..prompt_tokens)`，`layer_kv_capacities=Some(standalone_layer_capacities)`）；账本 `try_reserve` 仅目标域记 `total_kv_bytes_per_domain[0]`、其余域 0；收 `PrefillDone` 采样首 token；`activate` + `groups_formed` 计数 + trace（`cp_degree=1`，`prefill_hops=0`）；失败路径：只向 d 发 `ReleaseRequest`、账本释放、`groups.fail`、trace fail（fail-closed）；
    - Ring：既有路径不变（`groups.create(cp_degree=N, domains=all)` + `prefill_single_request`）。
  - **decode**：`ActiveRequest` 增 `execution: ExecutionMode`（`Ring` / `Cp1 { domain: u64 }`，默认 `Ring` 保持兼容）；`decode_iteration` 中 CP=1 active 请求向所属域发送 `StandaloneDecode { request_id, token }` 并收 `DecodeDone`；完成路径 `ReleaseRequest` 对 CP=1 仅发所属域（ring 仍广播全部域）；`decode_hops` 对 CP=1 为 0（`layers * (cp_degree - 1)`）。
  - **会话限制**：`keep_kv`/`append` 仅 ring 路径支持；`dispatch-mode != ring` 时带这些字段的请求立即拒绝（`reason=keep_kv_requires_ring`），不静默改语义。
  - **验收**：纯逻辑单测覆盖：`--dispatch-mode` 解析；模式决策（cp1 拒绝 / adaptive 回退 ring / ring 不变）；域占用互斥判定（ring active 时 CP=1 等待、CP=1 active 时 ring 等待、同域第二 CP=1 等待）；CP=1 账本向量仅目标域非 0 且释放恰好一次；CP=1 完成释放域选择；trace `cp_degree=1` 与 hop=0 单测；既有 ring 路径测试全部不回归。

- **FR-404 多域 CP=1 并发（dispatch-all-then-collect）**
  - 同一调度轮内可为多个空闲域选出多个 CP=1 候选：按策略依次选择（每次选中前按已选集合预扣账本；每域至多一个）；先向全部目标域发送 `StandalonePrefill`，再按域序收集 `PrefillDone`；任一失败只影响该请求（fail-closed + 单域释放），其余继续。
  - `decode_iteration` 对多个 CP=1 active 请求先向各自域发送 `StandaloneDecode`，再按确定顺序收集 `DecodeDone`，使不同 worker 进程真正并行计算（命令发送不阻塞、响应按序回收）。
  - 纯逻辑单测覆盖：多域同轮选择/预扣/失败回滚；既有单请求路径不回归；两域实际并发墙钟证据在 S4-5 冒烟给出。

- **FR-405 两域冒烟、G3 与文档**
  - 脚本 `scripts/run_cp1_smoke.sh`（两域 Mac MPS + laptop 4060；`--dispatch-mode cp1` + `adaptive` + `ring` 对照）：收集 `/workers`、`/metrics`、trace、worker 日志（确认 CP=1 请求无 `ring_attention` 传输/微块日志）、HTTP 结果；落 `reports/004-cp1-smoke/{cmd.txt,summary.md}`。
  - G3：两域部署下 CP=1 请求 logits（`--export-logits-dir`）vs 同机单域 golden logits 对比（复用 `scripts/compare_logits_dir.py`），诚实记录 argmax/max diff/margin 与边界。
  - **验收**：`summary.md` 含 commit、命令、结果与诚实边界（并发度量方式；ring 与 CP=1 不共存限制；G3 非 bitwise gate 等）。

## 4. 非目标（明确不做）

- 多组并发 ring（多个 ring 组同时执行）、抢占/恢复、KV 分页/驱逐。
- CP=1 路径的 `keep_kv`/`append` 会话续写、stationary continuation 适配（仍仅 ring）。
- vLLM worker 后端的 standalone CP=1（trait 默认返回不支持，fail-closed）；不改 `hcp-vllm-plugin` 仓。
- Python worker 执行 standalone 命令（只要求解码器明确报错；两域冒烟用 Rust worker）。
- RL 调度（005）、离散事件仿真器（M2.5）；不调默认容量参数与 1536 MiB workspace。
- 不做 CP=2 固定小环（E2 的「池+固定 CP=2」臂留待后续规格/实验）。

## 5. 验收总则

- Rust：`cargo test --lib` 全绿（不低于基线 233 passed / 0 failed / 5 ignored）；`cargo check --lib --message-format short` 仅既有 3 个 warning。
- Python SDK 改动：`python3 -m py_compile` + 既有 Python 测试通过。
- 每个任务一个 commit、`tasks.md` 勾选、graph-memory 写 evidence（source 含 commit 与命令）。
- 两域冒烟 `reports/004-cp1-smoke/` 必须含 commit、实际命令、输出摘要与诚实边界；未实证不写成结论。
