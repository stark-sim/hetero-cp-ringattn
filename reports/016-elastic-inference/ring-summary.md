# 016 单元 C：真实 HCP/ring、动态选择与失败回退

结论：**C1–C3 在限定双机短请求轨迹内完成**。真实 N=2 Rust HCP/ring 可用，输出与 standalone Rust 参考一致；预注册三次交错测量选择 independent:white，ring 和 KV 交接均更慢。设备故障后的独立重派和 ring 故障后的独立回退均成功。016 可标记完成，但结果不外推为 ring 普适负收益或大规模结论。

## C1：真实双节点共同执行

复用 white/laptop 已存在的 `hcp-ringattn-rust`，没有构建、修改 Rust 或安装依赖。white 运行 coordinator+worker0，laptop 运行 worker1，二者通过现有 QUIC ring 共同完成同一请求。binary 审计见 `raw/ring-audit-{white,laptop}.txt`；laptop 的 `ldd` 未设置运行环境时显示 libtorch not found，实际使用既有 `/home/stark/libtorch/lib` 后正常运行。

`raw/ring-smoke-v1/` 的 N=2、4-token 冒烟输出为 ` The answer should be`，与同一 Rust binary 的 standalone 单域输出完全一致。N=1 HTTP coordinator 路径自身报 `stationary decode layer 0 starter finished a 1-domain route`，因此没有把它冒充单域参考；standalone CLI 参考和失败 raw 均保留。

12-token 正式轨迹中，三个 N=2 请求都输出：

` The answer should be a single sentence. The answer should be`

与 standalone Rust 参考完全相同。每次均为 `cp_degree=2`、prompt 19、max 12、prefill_hops 24、decode_hops 264，`reserved_bytes=released_bytes=[249856,131072]`、`group_state=released`。

两 worker 合计每次 prefill 接收 1634304 bytes；48 个 Phase-2 layer 记录齐全。每次 stationary decode 两端合计 sends=264、recvs=264，并有两次 SyncGlobalSeqLen（每 worker 各一次）。逐请求通信、同步和占用复算见 `raw/ring-communication.json`，原始 worker/coordinator 日志保留。上述字节是日志中 prefill received micro_block 的合计，不冒充全网总字节。

## C2/C3：预注册交错对照与选择

`dynamic-v3/preregistration.json` 在运行前固定三个轮转顺序、同输入/预算、Mac roundtrip 中位数最小选择和回退规则。启动成本不计入请求 roundtrip，不同时执行模型路径。有效 raw 为 `raw/dynamic-v3/`，v1/v2 控制器的回退清理错误保留但不纳入结果。

| 路径 | 三次 Mac roundtrip (ms) | 中位数 (ms) |
|---|---|---:|
| independent:white | 630.205 / 217.355 / 265.193 | **265.193** |
| independent:laptop | 838.688 / 270.821 / 299.097 | 299.097 |
| KV handoff | 7149.369 / 5459.124 / 4935.100 | 5459.124 |
| N=2 ring | 3208.779 / 2284.675 / 2708.069 | 2708.069 |

按同一预注册规则独立复算仍选择 **independent:white**。本轨迹 ring 中位数约为 white 独立的 10.21 倍，KV 交接约为 20.59 倍；首轮冷运行和单一小轨迹只描述当前设备、网络、实现与负载，不构成普遍排名。

HF 独立/KV 使用 float32/eager，Rust 使用既有后端，因此正确性按各自同实现参考判定：HF 所有输出逐 token 等于 12-token 参考，ring 文本逐字符等于 standalone Rust。没有把不同后端的文本和 token IDs 混作同一种等价证明。

## 真实失败与回退

- **选中路径失败**：动态选择 independent:white 后，在真实解码边界注入 white 进程退出；控制器观察 EOF、释放 white，再以同一逻辑请求在 laptop 成功执行。输出逐 token 对齐参考，见 `dynamic-events.jsonl`。
- **固定协作路径失败**：另一请求进行中终止 laptop ring worker1，coordinator 返回真实错误 `stationary decode layer 17 predecessor closed`；随后仍存活的独立执行端完成回退，输出对齐参考。故障触发是合成的，QUIC/predecessor 失败和回退执行是真实的。
- **释放边界**：三个正常 ring 请求全部 reserved=released。注入失败 request 4 的现有 Rust trace 为 `group_state=failed`、`released_bytes=[]`，所以不能宣称该失败请求在 coordinator 内正常释放；raw 保留这一负结果。最终 ring coordinator/worker 精确 PID 均停止，HF worker 均关闭，控制器占用和 KV slots 为零。

## 独立复算与开发失败

`raw/dynamic-raw-audit.json` 状态 PASS：重算中位数和选择、所有输出、三次 ring hop/释放公式、两类失败回退及终态一致。`raw/ring-communication.json` 从 worker 原始日志重新统计通信和同步。

- C1 N=1 HTTP 失败是现有路径限制，standalone CLI 提供有效单域参考；N=2 未受阻塞。
- dynamic-v1 在选中的 laptop 被注入退出后，又错误尝试同一死 worker 作为 ring 回退；dynamic-v2 改为选择活 worker 后，又对已退出 worker 查询 cache_stats。两者均保留 raw，不计有效重复。v3 对退出进程按进程清理说明 cache=0、只对活 worker 查询后通过。
- 性能锁 C1/C2/C3 授予和释放原文见 `performance-lock-c.txt`，未虚构时间戳。

适用范围：white RTX 4090 + laptop RTX 4060、当前 Tailscale/QUIC 路径、Qwen2-0.5B、19 输入 token、12 输出 token、三次交错。未测链路降级矩阵、大规模并发或其他模型，不据此宣称普适协作收益或普适负收益。
