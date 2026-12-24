# 001 g0-fail-closed — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence。

## G0-A Rust coordinator 错误路径释放（FR-101）

- [x] **G0-A1** `release_request_on_workers` helper + `process_single_request` wrapper。
  - DoD：编译通过；新增单测验证 Err 路径调用 release；既有测试不退化。
- [x] **G0-A2** `prefill_single_request` wrapper + 保留 `ReservationGuard` 语义。
  - DoD：编译通过；测试通过；走查确认成功路径 release 语义不变。
- [x] **G0-A3** 检查 `append_continuation_request` / session 路径失败时是否释放 worker 请求状态（session 保留 KV 属预期，非失败路径）。
  - DoD：结论写入 evidence（若需修复则并入上一项）。

## G0-B Python worker（FR-102/103）

- [ ] **G0-B1** `_recv_kv_block` 流错误改为抛错；核对所有调用点。
  - DoD：单测（fake stream 抛错）通过；`py_compile` 通过。
- [ ] **G0-B2** `cp_server.py` / `quic_server.py` / `server.py` 的 `None`/空块/`blocks[0]` 路径 fail-closed。
  - DoD：无静默 `break` 接受缺块；异常转为 `Error` 响应（尽力）；走查记录。
- [ ] **G0-B3** `quic_server.py` 处理 `ReleaseRequest`（未知 id no-op，清理 per-request 状态）。
  - DoD：单测覆盖分派与状态清理。

## G0-C vLLM 连接器（FR-104/105，插件仓 `hcp-vllm-plugin/`）

- [ ] **G0-C1** `file_connector.py`：`build_connector_meta` 覆盖 resumed/cached 请求、只清除已发出的加载项。
  - DoD：fake SchedulerOutput 单测三例（new / resumed / 保留未发出）。
- [ ] **G0-C2** `ring_connector.py` 同步同类元数据逻辑。
  - DoD：对应单测或走查记录。
- [ ] **G0-C3** `model_id` 身份字段：`hcp_pd_export.py` 生产 + `file_connector.py` 校验（缺失即错）。
  - DoD：一致/篡改/缺失三例单测通过；派生规则写入文档（file_connector 顶部 docstring）。

## G0-D 其他（FR-106/107）

- [ ] **G0-D1** 双节点 ring 默认无 P2P transport 的入口定位 + fail-fast 或文档修正。
  - DoD：给出定位文件/行与修正或「非代码缺陷」证据说明。
- [ ] **G0-D2** `placement.rs` 口径记录（不挂载、out-of-tree draft、启用条件）。
  - DoD：spec/plan/图记忆一致；默认构建不含 placement。

## 收尾

- [ ] **G0-Z** 汇总 evidence：每项 FR 的修复 commit、测试命令与输出摘要；关闭 11-07 五项 P1。
