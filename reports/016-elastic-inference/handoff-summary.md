# 016 单元 B：真实 KV 交接、成本与损坏清理

结论：**B1/B2 协议与正确性验收通过**。有效目录为 `raw/kv-handoff-v2/`，v4 独立执行记录保持不变。本次是 white prefill → 完整 KV 导出 → Mac 经 SSH/stdio 转发 → laptop 导入并续写，**不是 HCP/ring 协作**。

## 真实交接与逐 token 正确性

固定输入、权重、float32、greedy 和 12 token 预算与 A 相同。white 对 19 个输入 token 做一次真实 prefill，导出 DynamicCache 的全部 24 层；每层 K/V 均为 `[1,2,19,64]`、float32、9728 bytes。共 48 个 tensor、466944 bytes，base64 payload 为 622656 bytes。逐 tensor shape/dtype/bytes/SHA256 在 `cache-manifest.json`，实际 payload 在 `cache-package.json`；独立复算 48 个 SHA256 全部一致（`raw/kv-raw-audit.json`）。

white prefill 产生首输出 token 576。laptop 先验证所有 tensor，再构造 DynamicCache，`cache_seq_len=19`。续写命令只传入最后 token 576 和导入 cache，first/done 均记录 `input_tokens=1`、`execution_mode=kv_handoff`、`prompt_recomputed=false`，没有重算完整 prompt。laptop 生成其余 11 token，与首 token 拼成完整输出：

`[576,4226,1265,387,264,3175,11652,13,576,4226,1265,387]`

white 不间断参考、laptop 不间断参考、首次交接和损坏后的有效复用四者逐 token 完全相同，两个参考的 mismatches 均为空。原始输出见 `outputs.json`，不是只比较文本。

## 计时与成本

所有 Mac 时间来自控制器同一 `perf_counter`；white prefill/export 与 laptop import/decode 只使用各自主机的单调时钟，不跨机相减。

| 项目 | 实测时间 |
|---|---:|
| white 不间断参考远端服务 | 503.984 ms |
| laptop 不间断参考远端服务 | 644.542 ms |
| white prefill | 8.739 ms |
| white KV CPU 提取、SHA256、base64 | 1.324 ms |
| Mac 接收完整 cache（cache-ready 到完整消息） | 3198.231 ms |
| laptop 导入、验证和上传 GPU | 4.425 ms |
| laptop 11-token 接续 decode | 124.203 ms |
| 交接本地计算合计（prefill+export+import+decode） | 138.691 ms |
| Mac 交接端到端窗口 | 5807.275 ms |

Mac 接收窗口内按原始 tensor 字节计应用有效吞吐为 146000.72 B/s（1.168 Mbit/s），按 base64 字节计为 194687.64 B/s（1.558 Mbit/s）。该窗口包含远端 JSON 序列化、SSH/stdio 和控制器接收，不是 NIC 线速；import send/roundtrip 的原始事件另存，未把本地 pipe flush 当成网络带宽。

本单次短输入样本中，交接 Mac 总时延约为 laptop 独立远端服务时间的 9.01 倍；即使不计传输，本地计算合计也不能与完整独立服务直接视为同口径。结论是当前 base64/JSON 交接在此轨迹明显受传输与序列化支配，**不外推设备排名，也不声称 PD 普适收益**。

## 损坏拒绝、清理与复用

控制器只翻转 `layer_000_key` 的一个 base64 字符。laptop 在构造模型 cache 前拒绝，实际错误为 `ValueError: KV tensor SHA256 mismatch: layer_000_key`，`cache_slots=0`、`prompt_recomputed=false`，随后释放占用。重新发送未损坏包后成功 import/decode，输出仍逐 token 匹配两个参考。最终两端 `cache_slots=0`、控制器占用均为零，`worker-close.json` 均为 true。

## 检查和失败保留

- `test_elastic + test_kv_wire` 共 11 项通过；新增覆盖完整 payload、单字符损坏、缺失/额外 tensor、截断、dtype/shape 降级拒绝，见 `raw/offline-tests-b.log`。
- `raw/kv-raw-audit.json` 独立重算 48 个 hash、只续写一个输入 token、双参考一致、损坏清理、释放和应用有效吞吐，状态 PASS。
- `kv-handoff-v1` 使用旧 legacy-cache 假设，导出时报 `too many values to unpack`，未形成交接结果，raw 保留。另一次结构探测确认当前 Transformers 使用 `cache.layers[].keys/values`。v2 改用版本稳定的 DynamicLayer 导出和 `DynamicCache.update` 导入后通过。
- 性能窗口授予和释放原文见 `performance-lock-b.txt`，无时间戳；运行结束已释放锁。

C1–C3 的真实 HCP/ring、动态选择和重复对照尚未执行，不能由本 KV 交接结果代替。
