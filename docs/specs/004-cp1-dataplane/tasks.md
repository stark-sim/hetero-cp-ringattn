# 004 cp1-dataplane — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S4-1 worker standalone CP=1 数据面（FR-401）**：`protocol.rs` 追加 `StandalonePrefill`/`StandaloneDecode` variant；`WorkerBackend` trait 默认方法（Err）；`HcpRingAttentionBackend` `standalone` 模式（`set_standalone`、`use_decode_ring` 排除、`effective_domains`/`has_transport`）；`TchWorkerBackend` standalone prefill/decode + `RequestContext.standalone`；`runtime.rs` 命令分支；`python/hcp_worker_sdk/bincode.py` tag 10/11 明确报错。
  - DoD：attention 层 standalone vs 单域 reference 输出一致且 mock transport 字节 0；tch_backend 层 `num_domains=2` standalone prefill+多步 decode vs `num_domains=1` reference argmax 一致、max/mean 差在阈值内；默认方法 Err 单测；ring 既有测试全绿；`cargo test --lib` 全绿；`py_compile` + Python 既有测试通过。
- [x] **S4-2 CP=1 单域准入与域选择（FR-402）**：`admission.rs` 新增 `standalone_layer_capacities` / `evaluate_standalone_demand` / `Cp1DomainDecision` / `select_cp1_domain`（可排除被占域）。
  - DoD：纯单测覆盖 headroom 选择/平手/被占跳过/一字节越界/空账本 Wait vs NotAdmissible/未知容量/溢出/零层；`admission::` 既有测试不回归。
- [x] **S4-3 coordinator CP=1 派发、decode 与域互斥（FR-403）**：新增 `dispatch.rs`（`DispatchMode`、`DomainOccupancy`、探测/决策纯函数）；`--dispatch-mode ring|cp1|adaptive`；`ExecutionMode` + `ActiveRequest.execution`；`prefill_standalone_request`（单域账本向量、单域 Release、组 `cp_degree=1`）；`decode_iteration` CP=1 分支与单请求失败隔离；完成释放域选择；`TraceSink` cp_degree/hops；`keep_kv`/`append` 在非 ring 模式拒绝。
  - DoD：模式解析/域占用互斥/cp1 拒绝/adaptive 回退 ring/账本向量/完成释放域/trace hop 单测全绿；`cargo check --lib` 仅既有 3 warning；`cargo test --lib` 全绿（ring 路径不回归）。
- [ ] **S4-4 多域 CP=1 并发（FR-404）**：同轮多域选择/预扣/回滚（`plan_cp1_batch` 纯函数）+ `prepare/finish` 批量 `StandalonePrefill`（send-all-then-collect）+ `decode_iteration` CP=1 批量 `StandaloneDecode`（send-all-then-collect），单请求失败隔离。
  - DoD：批量选择/预扣/回滚/互斥纯单测全绿；`cargo test --lib` 全绿；既有 ring 测试不回归。
- [ ] **S4-5 两域冒烟与 G3 记录（FR-405）**：`scripts/run_cp1_smoke.sh`（cp1 / adaptive / ring 对照 / g3 + logits 对比）；产出 `reports/004-cp1-smoke/{cmd.txt,summary.md}`。
  - DoD：`summary.md` 含 commit/命令/实测结果/诚实边界；确认 CP=1 请求无 ring KV 传输日志/字节；并发墙钟证据或诚实说明；G3 argmax/max diff/margin 记录（非 bitwise gate）。
- [ ] **S4-Z 收尾**：更新 `docs/specs/000-thesis-program/{plan,tasks}.md` M1.3 注记/相关里程碑、`docs/specs/README.md`（004 状态 closed）；spec 004 标 closed；子图 + 根图 graph-memory evidence。

## 汇总（完成后填）

（S4-Z 填写：FR / 任务 / 提交 / 验证结果表与验证命令列表。）

## 验证命令（每任务）

```bash
cd rust && touch build.rs && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true cargo test --lib
cd rust && HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true \
  cargo check --lib --message-format short
python3 -m py_compile python/hcp_worker_sdk/bincode.py
```
