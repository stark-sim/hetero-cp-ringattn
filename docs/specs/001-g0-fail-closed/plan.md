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

定位（插件仓 `hcp-vllm-plugin/`，非 Rust 路径）：

- `hcp_vllm_plugin/ring_connector.py::_start_ring_transport`（L510 起）：`HCP_RING_DECODE_RING` 默认 `"1"`，WORKER 角色构造即调用；原实现 `ring_decode_order` 与 `ring_order` 均空时仅 `logger.warning(...)` 后 `return`，`_ring_transport = None`。
- `hcp_vllm_plugin/ring_backend.py::register_decode_ring`（L175）接受 `transport=None`；`ring_backend.forward` L688-690 才在首个 decode step、且已释放 staging / 算完 local partial 后抛 `RuntimeError("HCP decode-ring requires the P2P ring transport; ...")`（`_decode_ring_enabled` L159 默认开启）。
- 历史原因：commit `6eacec3` 将 `HCP_RING_DECODE_RING` 默认改为 1，`fb4a2b0` 删除 star HTTP decode 后只更新了 `validate_ring_decode_p2p.py` / `validate_ring_decode_split.py`；`README.md` 的「两进程 loopback」快速开始（producer/consumer 无 `ring_decode_order`/`ring_order`）与 4 个旧验证脚本（`validate_ring_connector.py`、`validate_ring_concurrent.py`、`validate_ring_relay.py`、`validate_ring_closure.py`，断言 bulk staging 计数）未同步 → 文档/默认路径会在无 P2P transport 时进入 decode。

修正（插件仓）：

- `ring_connector.py`：
  - `_start_ring_transport`：`ring_decode_order` 与 `ring_order` 均空时，`self._consumer_side`（consumer/relay/ring）在构造期 `raise ValueError`（消息指明配置 `ring_decode_order`/`ring_order` 或 `HCP_RING_DECODE_RING=0`）；producer-only 仅 warning 后返回（不消费 prefix，无需 transport）。`ring_transport`/`ring_decode` 的 import 移到 guard 之后。
  - `start_load_kv`：`streaming = _decode_ring_on()` 提前到 `need` 检查后；若 `streaming and self._ring_transport is None`（环境变量在 init 之后翻转等防御场景）在任何副作用（`_live`/`_chunk_refs`/`register_decode_ring`/线程启动）之前 `raise RuntimeError`。
  - 模块 docstring 补齐 `ring_decode_order`/`ring_decode_port`/`ring_decode_index` 配置项与 decode-ring 实测口径。
- `README.md`：两进程 loopback 章节加 fail-fast 提示（默认 1 需配 order，否则 init `ValueError`；下列 loopback 只走 HTTP staging 需 `HCP_RING_DECODE_RING=0`）；env 表新增 `HCP_RING_DECODE_RING`（默认 1；0 = legacy HTTP-staging 对照路径，非 memory-split）；验证脚本列表标注 legacy 与 `validate_ring_decode_p2p.py`。
- 4 个 legacy 验证脚本：`os.environ.setdefault("HCP_RING_DECODE_RING", "0")`，明确 pin 到 HTTP-staging 路径（无 P2P transport）。
- `tests/test_g0_connector.py` 新增 `RingP2pFailFastTest`（5 例）：consumer/relay/ring 缺 order 构造期 `ValueError`；`HCP_RING_DECODE_RING=0` 时 consumer 可构造且无 transport；producer-only 不报错；配置 `ring_decode_order`+`ring_decode_index` 时以 stub `ring_transport`/`ring_decode` 验证 `init_ring_transport(addrs, idx)` 被调用并绑定 `_ring_transport`/`_ring_node`；`start_load_kv` 在 env 翻转后、副作用前抛 `RuntimeError`。

验证：`python3 -m py_compile hcp_vllm_plugin/*.py tests/test_g0_connector.py validate_ring_*.py` 通过；`python3 -m unittest discover -s tests -p 'test_*.py' -v` → `Ran 31 tests ... OK`（原 26 + 新 5）。

### 1.5 placement.rs 口径（FR-107）

- 核实（主仓 `hetero-cp-ringattn/`）：`rust/src/distributed/mod.rs` 仅声明 `protocol/coordinator/scheduler/transport`（L15-18）与 `#[cfg(feature = "tch-backend")] pub mod worker;`（L21），无 `placement`；`rust/src/lib.rs:18` 为 `mod capacity;`；`rust/src/capacity.rs:67` 只有 `pub fn allocate_by_capacity`，无 `allocate_largest_remainder`；`rust/src/distributed/placement.rs:781` 调 `crate::capacity::allocate_largest_remainder(total, weights)`；`git status --short rust/src/distributed/placement.rs` → `??`（未跟踪）。结论：挂载即编译失败，与 11-07 审查一致。
- 处置口径：G0 不挂载、不编译、不删除（保留原始工作）；`placement.rs` 为 out-of-tree draft；任何启用尝试必须先补 `capacity::allocate_largest_remainder`（或改用现有 `allocate_by_capacity`）并带测试；默认 `cargo test` 不含 `placement`。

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
