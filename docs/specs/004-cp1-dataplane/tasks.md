# 004 cp1-dataplane — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S4-1 worker standalone CP=1 数据面（FR-401）**：`protocol.rs` 追加 `StandalonePrefill`/`StandaloneDecode` variant；`WorkerBackend` trait 默认方法（Err）；`HcpRingAttentionBackend` `standalone` 模式（`set_standalone`、`use_decode_ring` 排除、`effective_domains`/`has_transport`）；`TchWorkerBackend` standalone prefill/decode + `RequestContext.standalone`；`runtime.rs` 命令分支；`python/hcp_worker_sdk/bincode.py` tag 10/11 明确报错。
  - DoD：attention 层 standalone vs 单域 reference 输出一致且 mock transport 字节 0；tch_backend 层 `num_domains=2` standalone prefill+多步 decode vs `num_domains=1` reference argmax 一致、max/mean 差在阈值内；默认方法 Err 单测；ring 既有测试全绿；`cargo test --lib` 全绿；`py_compile` + Python 既有测试通过。
- [x] **S4-2 CP=1 单域准入与域选择（FR-402）**：`admission.rs` 新增 `standalone_layer_capacities` / `evaluate_standalone_demand` / `Cp1DomainDecision` / `select_cp1_domain`（可排除被占域）。
  - DoD：纯单测覆盖 headroom 选择/平手/被占跳过/一字节越界/空账本 Wait vs NotAdmissible/未知容量/溢出/零层；`admission::` 既有测试不回归。
- [x] **S4-3 coordinator CP=1 派发、decode 与域互斥（FR-403）**：新增 `dispatch.rs`（`DispatchMode`、`DomainOccupancy`、探测/决策纯函数）；`--dispatch-mode ring|cp1|adaptive`；`ExecutionMode` + `ActiveRequest.execution`；`prefill_standalone_request`（单域账本向量、单域 Release、组 `cp_degree=1`）；`decode_iteration` CP=1 分支与单请求失败隔离；完成释放域选择；`TraceSink` cp_degree/hops；`keep_kv`/`append` 在非 ring 模式拒绝。
  - DoD：模式解析/域占用互斥/cp1 拒绝/adaptive 回退 ring/账本向量/完成释放域/trace hop 单测全绿；`cargo check --lib` 仅既有 3 warning；`cargo test --lib` 全绿（ring 路径不回归）。
- [x] **S4-4 多域 CP=1 并发（FR-404）**：同轮多域选择/预扣/回滚（`plan_cp1_batch` 纯函数）+ `prepare/finish` 批量 `StandalonePrefill`（send-all-then-collect）+ `decode_iteration` CP=1 批量 `StandaloneDecode`（send-all-then-collect），单请求失败隔离。
  - DoD：批量选择/预扣/回滚/互斥纯单测全绿；`cargo test --lib` 全绿；既有 ring 测试不回归。
- [x] **S4-5 两域冒烟与 G3 记录（FR-405）**：`scripts/run_cp1_smoke.sh`（cp1 / adaptive / ring 对照 / g3 + logits 对比）；产出 `reports/004-cp1-smoke/{cmd.txt,summary.md}`。
  - DoD：`summary.md` 含 commit/命令/实测结果/诚实边界；确认 CP=1 请求无 ring KV 传输日志/字节；并发墙钟证据或诚实说明；G3 argmax/max diff/margin 记录（非 bitwise gate）。
- [x] **S4-Z 收尾**：更新 `docs/specs/000-thesis-program/{plan,tasks}.md` M1.3 注记/相关里程碑、`docs/specs/README.md`（004 状态 closed）；spec 004 标 closed；子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

S4-Z 汇总（2026-12-25）

| FR | 任务 | 提交 | 验证结果 |
|---|---|---|---|
| FR-401 | S4-1 | `ed26a04`（graph `bcc5b40`） | `protocol.rs` 追加 `StandalonePrefill`/`StandaloneDecode`（tag 10/11，旧 0..9 不变）；`WorkerBackend` 默认 standalone 返回 Err（fail-closed）；`HcpRingAttentionBackend` standalone 模式（`effective_domains=1`、`has_transport=false`、`use_decode_ring` 排除）；`TchWorkerBackend` standalone prefill/decode；`runtime.rs` 分支复用 `PrefillDone`/`DecodeDone`；`python/hcp_worker_sdk/bincode.py` tag 10/11 明确报错；`cargo test --lib` 237 passed / 0 failed / 5 ignored（+4 新测试：protocol 往返、默认 fail-closed、attention standalone vs 单域零传输、tch backend 多步 decode 与单域 reference 一致）；`cargo check --lib` 仅 3 个既有 warning；`py_compile` OK；`python3 python/test_bincode.py` 7 tests OK |
| FR-402 | S4-2 | `8bd97fa`（graph `4b82aa4`） | `admission.rs` `standalone_layer_capacities`（prompt+max_tokens 每层，checked_add/NoLayers）、`evaluate_standalone_demand`（单域切片复用 `evaluate_demand`，`DomainOutOfRange`，一字节越界/未知容量/溢出/零几何 fail-closed）、`Cp1DomainDecision`、`select_cp1_domain`/`select_cp1_domain_excluding`（headroom 最大、平手取小 id、空账本重试区分 WaitForCapacity 与 NotAdmissible）；`cargo test --lib` 245 passed / 0 failed / 5 ignored（+8 admission 单测，admission 共 22 全绿） |
| FR-403 | S4-3 | `f89785a`（graph `3b2aa07`） | `dispatch.rs`（`DispatchMode`/`DispatchDecision`/`DomainOccupancy`/`probe_job_dispatch`/`probe_cp1`）+ `--dispatch-mode ring/cp1/adaptive` + `ExecutionMode` + `prefill_standalone_request`（单域账本向量、单域 Release、组 `cp_degree=1`）+ CP=1 单请求失败隔离 + 完成释放域 + `TraceSink` cp_degree/hops + `keep_kv`/`append` 非 ring 拒绝；`cargo test --lib` 256 passed / 0 failed / 5 ignored（+5 单测） |
| FR-404 | S4-4 | `d2b63fc`（graph `58e2b32`） | `dispatch.rs` `plan_cp1_batch`（逐轮探测模拟账本+占用、选中即预扣、`max_selections` 限定 active 容量、Ring/Wait/Reject 不混入批量、越界回滚 `rolled_back`）+ `rollback_cp1_slot`；`prepare_standalone_prefill`/`finish_standalone_prefill` send-all-then-collect；`decode_iteration` `DecodeSnapshot` + `cp1_sent` send-all-then-collect，单请求失败独立释放 ledger 与目标域 Release、`groups.fail`/trace fail；`cargo test --lib` 260 passed / 0 failed / 5 ignored（+4 dispatch 单测） |
| FR-405 | S4-5 | `3f2b5cd`（graph `79ba62c`） | `scripts/run_cp1_smoke.sh`（cp1/ring/adaptive/g3 四 phase）+ `reports/004-cp1-smoke/{cmd.txt,summary.md}`（`PHASE=all` exit 0）：cp1 两短请求并发 wall 2993.2ms ≈ max 2.951s vs sum 5.901s（同轮同批 formed 598，落 domain 0/1 各一 prefill，worker `ring_attention`=0，trace `cp_degree=1` hops=0），overcap 200k 静态拒绝；ring 对照 wall 74092.6ms（~24.8×，worker `[ring_attention]` 96 行，`cp_degree=2` hops 24/48）；adaptive 短请求 CP=1、overcap 250k 双路径拒绝；G3 CP=1 prefill logits vs 单机 MPS golden max\|Δ\|=0.0、argmax 576 一致、margin 1.625（非全局 bitwise gate）；模型级 adaptive 单测（raw=[8192,6505]、tickets=[2192,505]：64→Cp1 domain0、200k→Ring、250k→Reject）；`cargo test --lib` 261 passed / 0 failed / 5 ignored |
| 收尾 | S4-Z | 本提交 | 000 `tasks.md` M1.3 注记 004 完成 / `plan.md` M1 注记；`docs/specs/README.md` 004 closed；spec 004 标 closed；子图 + 根图 graph-memory evidence |

验证命令（2026-12-25）：

- `cargo test --lib` → `261 passed; 0 failed; 5 ignored`
- `cargo check --lib --message-format short` → 仅 3 个既有 warning（`infer.rs` unused import / `norm.rs` unused `Kind` / `attention.rs` unused `Kind`）
- `bash -n scripts/run_cp1_smoke.sh` → OK
- `PHASE=all bash scripts/run_cp1_smoke.sh` → exit 0（两域 Mac MPS + laptop GPU；结果与诚实边界见 `reports/004-cp1-smoke/summary.md`）
- `cargo test --lib model_level_adaptive_dispatch_short_cp1_long_ring_oversize_reject -- --nocapture` → 模型级 adaptive 证据

## 验证命令（每任务）

```bash
cd rust && touch build.rs && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true cargo test --lib
cd rust && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true \
  cargo check --lib --message-format short
python3 -m py_compile python/hcp_worker_sdk/bincode.py
```
