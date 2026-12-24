# 001 g0-fail-closed — G0 门控：fail-closed 与资源释放

状态：closed（2026-12-24 完成；G0-Z 汇总见 `tasks.md`，图记忆 `evidence-g0-z-close-audit-20261224`）
来源：`evidence-hcp-current-code-review-20261107` 五项 P1 在 HEAD 5f49bb0 仍全部存在
（2026-12-24 复核：根图 `evidence-multiline-hcp-g0-audit-20261224`、子图 `evidence-g0-static-audit-20261224`）。
目的：在产出任何「当前 commit 正确性 gate / 性能对照」数据之前，先把错误路径与资源生命周期收口到可自证可信。

## 1. 问题

当前实现在以下情形会静默接受不完整结果或泄漏资源，导致后续实验的结论可被质疑：

1. Coordinator 单请求/预填充在发送 Prefill 之后任意错误（收发失败、worker Error、logits 尺寸、采样失败）直接返回，不向 worker 发送 `ReleaseRequest` → worker `request_contexts`/KV 残留。
2. Python worker 的 QUIC recv 把 `IncompleteReadError`/`ConnectionResetError` 映射成 `None`；调用方（`cp_server.py`、`server.py`）对 `None`/空块 `break` 或静默继续，环上缺块被当作正常结束；同时 `blocks[0]` 对空列表有越界风险。
3. Python QUIC worker 命令循环未处理 `ReleaseRequest`（命令被忽略），Python worker 的请求状态不随释放回收。
4. vLLM 连接器 `build_connector_meta` 只遍历 `scheduled_new_reqs`，且每步无条件 `clear()` 加载表；被抢占后恢复（preempted→resumed）的请求不会收到加载元数据；未发出的加载需求被无声丢弃。
5. `HcpFileConnector` 握手仅校验 `num_layers/num_kv_heads/head_dim/dtype`，不校验模型身份（权重/RoPE 配置必须同源），异构拼接可能静默错算。
6. 双节点 ring 的文档/默认路径可能在没有 P2P transport 时进入 decode；需要 fail-fast 而不是静默产生错误输出。
7. 未跟踪的 `rust/src/distributed/placement.rs` 未被 `mod.rs` 声明且引用了不存在的 `capacity::allocate_largest_remainder`：当前不影响构建，但一旦挂载即编译失败，需明确处置口径。

## 2. 功能需求（FR）

- **FR-101 coordinator 错误路径释放**：任一请求在向 worker 发送过 `Prefill` 之后返回 `Err`（CLI 与 HTTP prefill 两条路径），必须向所有参与 worker 发送 `ReleaseRequest{request_id}`；成功路径的释放保持既有语义（session-bound 例外不变）。
  - 验收：新增/修改单元测试证明错误路径触发释放调用；`cargo test` 全绿；代码走查记录写入 evidence。
- **FR-102 Python worker 的 ReleaseRequest**：Python QUIC worker 必须处理 `ReleaseRequest`：释放对应请求的 per-request 状态（缓存/上下文），未知 id 为 no-op，不得崩溃或断开连接。
  - 验收：SDK 单测（mock backend/控制流）通过；`python -m py_compile` 通过。
- **FR-103 QUIC 接收 fail-closed**：`_recv_kv_block` 遇 `IncompleteReadError`/`ConnectionResetError` 必须抛出（或返回显式错误），不得返回 `None` 被上层当成正常结束；`cp_server.py`、`server.py`、`cp_server` ring 路径对缺失块立即报错（尽力向 coordinator 返回 `Error` 响应）；空块列表不得访问 `blocks[0]`。
  - 验收：SDK 单测覆盖「流关闭 → 抛错 → 请求失败而非部分成功」；负对照记录。
- **FR-104 连接器 preempt/resume 元数据**：`file_connector.py`（及同仓 `ring_connector.py` 同名逻辑）`build_connector_meta` 必须为所有仍待加载且本步被调度的请求（含 `scheduled_cached_reqs` 中恢复的请求）发出加载元数据；只清除真正已发出的记录，不得无条件清空整表。
  - 验收：用轻量 fake `SchedulerOutput` 单测覆盖：new_req 正常、resumed（cached）请求被包含、非新请求保留待下次。
- **FR-105 握手模型身份**：`hcp_pd_export.py` 产出的 `meta.json` 增加模型身份字段（`model_id`，由模型配置 `model_type/architectures/num_hidden_layers/hidden_size/num_attention_heads/num_key_value_heads/rope_theta` 等结构字段派生，示例：`qwen2:24:896:14:2:1000000`）；`HcpFileConnector` 握手校验 `model_id` 必须与 vLLM 当前 HF config 派生值一致，缺失或不一致即硬报错。
  - 验收：单测覆盖一致通过 / 篡改 `model_id` 报错 / 缺失字段报错；生产端与消费端派生函数同一规则（文档写清）。
- **FR-106 双节点 P2P fail-fast**：对「未配置 P2P transport 却进入需要跨域 KV 的 decode」的默认/文档路径，启动或首个请求前显式报错（或文档与默认值修正为需要 P2P）；不得静默输出不可信结果。
  - 验收：定位到具体入口后补最小校验/文档修正 + 说明。
- **FR-107 placement.rs 处置口径**：G0 不挂载、不编译；在 plan 中记录为「out-of-tree draft」，任何启用尝试必须先补缺失的 allocator 并带测试；不删除该未跟踪文件（保留原始工作）。
  - 验收：仓库默认 `cargo test` 不带 placement；文档/图记忆记录口径。

## 3. 非目标

- 不做 vLLM 运行时端到端测试（本机无可用 vLLM 环境；以逻辑单测 + 走查为主，端到端留待 M1 实验）。
- 不改调度语义、不做性能优化、不扩展协议字段（除 FR-105 的 `model_id`）。
- 不删除/重写历史证据与未跟踪草稿。

## 4. 验收总则

- 默认 feature `cargo test` 通过（基线 162 passed / 0 failed / 5 ignored），新增测试计入。
- Python 改动 `python -m py_compile` + 相关单测通过。
- 每个任务一个 commit（异仓分开），tasks.md 勾选；图记忆写 evidence（source 含 commit 与命令）。
