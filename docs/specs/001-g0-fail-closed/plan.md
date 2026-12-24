# 001 g0-fail-closed — 技术方案

## 1. 改动点与做法

### 1.1 Rust coordinator 错误路径释放（FR-101）

文件：`rust/src/distributed/coordinator.rs`

- 新增 helper：
  `fn release_request_on_workers(worker_streams: &mut [(quinn::SendStream, quinn::RecvStream)], request_id: u64, rt: &tokio::runtime::Runtime)`：
  遍历所有 worker 发送 `WorkerCommand::ReleaseRequest{request_id}`，忽略单条发送错误（best-effort）。
- `process_single_request`：拆为 thin wrapper + `process_single_request_inner`（原实现主体）。
  wrapper 调 inner，若 `Err` 则调用 helper。tokenize/分片校验阶段的错误也会发 release，但 worker 对未知 id 的 `ReleaseRequest` 是 no-op（Rust `TchWorkerBackend::release_request` 已如此），安全。
- `prefill_single_request`：同法 wrapper + `prefill_single_request_inner`；做同样清理，同时保留 `ReservationGuard` 的 ledger 释放（两者职责不同：ledger 记账 vs worker KV/context）。
- 成功路径仍保留原有释放逻辑（decode 完成后批量 `ReleaseRequest` + session 绑定例外），不改语义。

测试：
- Rust 侧新增单测：把「错误路径是否调用 release」抽象成可测形式（例如 helper 接受回调/trait `ReleaseSink`；或者提取 `fn finish_with_release<T>(outcome: Result<T,String>, ...)` 的逻辑测试）。若 QUIC 流难以在单测构造，则用最小 trait 抽象 + 单测验证 Err 分支只调用一次。
- 运行：`cargo test`（环境变量见 plan §2）。

### 1.2 Python worker ReleaseRequest 与 fail-closed（FR-102/103）

文件：`python/hcp_worker_sdk/quic_transport.py`、`cp_server.py`、`quic_server.py`、`server.py`

- `_recv_kv_block`：把 `asyncio.IncompleteReadError` / `asyncio.ConnectionError`（含 `ConnectionResetError`）改为抛出（或返回专用错误），不再 `return None`。
- 上层：
  - `cp_server._recv_all_context_kv`：缺块直接 raise；返回前断言 block 数等于预期；`blocks` 为空/长度不足不得取 `blocks[0]`。
  - `cp_server._recv_and_apply_peer_kv`：同上，不静默跳过。
  - `quic_server` 中 `peer_block is None` 分支：改为 raise/返回 `Error` 响应。
  - `server.py` peer loop 的 `break`：改为报错。
- `quic_server.py` 命令循环：新增 `elif kind == "ReleaseRequest":` 调用 backend 释放（未知 id no-op；如果 Python backend 无 `release_request` 方法则加最小实现）。
- 测试：`python/hcp_worker_sdk/tests/` 或同目录 `test_*.py` 单测：
  - fake stream 抛 `IncompleteReadError` → `_recv_kv_block` 抛出；
  - `ReleaseRequest` 命令分派调用 backend 并清理 `request` 状态。

### 1.3 vLLM 连接器（FR-104/105，仓库 `hcp-vllm-plugin/`）

文件：`hcp_vllm_plugin/file_connector.py`、`hcp_vllm_plugin/ring_connector.py`、`hcp_vllm_plugin/model_identity.py`（新，或放 `__init__.py`）

- FR-104：
  - `build_connector_meta` 遍历 `scheduled_new_reqs` 之外，补充处理 `scheduled_cached_reqs`（vLLM v1 恢复/被抢占的请求）。可用 `getattr(scheduler_output, "scheduled_cached_reqs", None)` 兼容不同版本；对仍命中 `_requests_need_load` 且本步有调度 token 的请求生成同样 `ReqMeta`。
  - 只 `pop` 已发出元数据的 request_id；不再无条件 `self._requests_need_load.clear()`。
  - `ring_connector.py` 同逻辑同步处理（producer/consumer 两段）。
- FR-105：
  - 新 helper `model_identity_from_hf_config(hf_config) -> str`：`"{model_type}:{num_hidden_layers}:{hidden_size}:{num_attention_heads}:{num_key_value_heads}:{rope_theta}"`。
    消费端放 `hcp_vllm_plugin/model_identity.py`，生产端放主仓 `python/hcp_model_identity.py`（两仓独立，同规则各一份，docstring 互相指向）。
  - `hcp_pd_export.py`（主仓，`build_meta` helper）写 `meta.json` 增加 `"model_id"`；
  - `HcpFileConnector.__init__` 校验 `meta.get("model_id")` 与 vLLM `hf_config` 派生值一致，否则 `ValueError`。
  - 兼容策略：缺失 `model_id` 视为不匹配（fail-closed）。
- 测试：纯 Python，可用 `unittest` + 轻量 stub（无需 vllm 安装）：构造 fake `hf_config`/`scheduler_output` 验证。

### 1.4 双节点 P2P fail-fast（FR-106）

- 定位：按 11-07 审查描述检查「双节点 ring 默认路径」入口（Rust coordinator / Python worker 启动参数与文档）。确认后加最小启动校验或修正默认值/文档；若确认并非代码缺陷则记录为文档修正并在 evidence 说明。

### 1.5 placement.rs 口径（FR-107）

- `rust/src/distributed/mod.rs` 不声明 `placement`；不修改该未跟踪文件；在 `docs/specs/001-g0-fail-closed/plan.md` 与图记忆写明「out-of-tree draft, 不参与 G0 构建；启用前需补 `capacity::allocate_largest_remainder` + 测试」。

## 2. 验证命令

```bash
# Rust（主仓）
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
# 若 build-script 仍烧旧路径先 touch rust/build.rs
HCP_ENABLE_TORCH=1 LIBTORCH=/Users/stark_sim/libtorch \
  DYLD_LIBRARY_PATH=/Users/stark_sim/libtorch/lib CARGO_NET_OFFLINE=true \
  cargo test 2>&1 | tail -20
cargo fmt --check   # 若基线为 canonical
# Python SDK
python3 -m py_compile python/hcp_worker_sdk/*.py python/hcp_pd_export.py
python3 -m unittest discover -s python/hcp_worker_sdk -p 'test_*.py' -v
# Plugin（hcp-vllm-plugin 仓库）
cd /Users/stark_sim/workspace/hetero_projects/hcp-vllm-plugin
python3 -m py_compile hcp_vllm_plugin/*.py
python3 -m unittest discover -s tests -p 'test_*.py' -v
# 注：-s tests 避开 discover 预先 import hcp_vllm_plugin 包（无 vllm 环境下需测试先装 stub）
```

## 3. 风险与回退

- closure/拆函数可能引入借用问题：用 thin wrapper + inner fn，改动局部；保持既有成功路径行为。
- vLLM `scheduled_cached_reqs` 字段形态随版本不同：用 `getattr` 兼容 + 单测 stub；无法在真 vLLM 跑的局限写进 evidence。
- Python `quic_transport` 变更可能影响现有脚本：全部改动后 `py_compile` + 启发式 grep 调用点确认无其它地方依赖 `None` 返回。
- 不删除 `placement.rs`；不合入无关未跟踪文件。
