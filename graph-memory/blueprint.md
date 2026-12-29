# HCP Ring Attention 项目蓝图

## 一句话描述

HCP（Heterogeneous Context Parallelism）让多个异构计算 domain 以**不均分**方式共同完成同一个 attention layer，从而把超长 context（200k → 1M → 10M）从“单卡显存墙”变成“可调度问题”。

## 2026-12-28 方向调整（用户裁决）

- **Rust 侧暂搁置，Python 生态优先**：后续画像、可行性/代价模型、调度策略、调度器实验、仿真与评估优先在 `experiments/bench/`、`sim/`、`rl/`、`thesis/` 等 Python 工具中开展；既有 Rust coordinator/worker 与 004–013 证据保留为历史基线与对照，不再以扩展 Rust 功能为主要工作。
- **主题收紧到异构调度 / 协同粒度选择**：围绕独立执行、阶段合作、任务内合作、等待/拒绝/回退以及设备组合与弱网/成本约束展开。长上下文（200k/1M）与家用低显存 GPU 支持降为可替换实现细节，与调度主题冲突时让步；可纳入跨 Tailscale 网络/租用节点（如 thor 128GB、RTX 4080S 等）与弱网/波动链路作为调度输入和实验条件。
- **网络基线**：white↔pearl 2.5GbE 直连已修复并持久化，Tailscale 经 `192.168.100.x` 直连；2026-12-28 复测直连 iperf3 2.35 Gbit/s 稳定（0 错包），Tailscale pearl→white 2.19 Gbit/s、white→pearl 0.27–1.71 Gbit/s，Mac↔white/pearl 约 4 Mbit/s。013 故障前 white↔pearl 链路画像仅作历史。
- 相关根图决策：`decision-thesis-python-scheduling-pivot-20261228`、`decision-thesis-direction-adjust-20261228`；后续规格优先 015 方向的 Python 调度判定/代价模型与策略实验，014/016/017/020 条件化。

### 2026-12-28 范围恢复修订（用户二次裁决，根图 `revision-thesis-015-focus-20261228` / `decision-thesis-scheduling-scope-20261228`）

- 上一条中的「收紧/条件化」是对总体目标的误读，现恢复完整研究体系：**异构调度理论与方法（核心）+ 异构推理调度（016，主线一）+ 异构 RL 后训练调度（018–019，主线二）+ 统一资源池（020，综合成果）**；HCP 保留为独特技术资产，网络/显存/硬件/成本是调度变量而非目的。
- 015 交付目标为**可运行的 Python 调度器原型及对照验证**（联合任务顺序×设备放置×协同粒度×资源份额 + 代价模型 + 基线 + 离线最优 + 三层验证），已于 2026-12-28 开启规格 `docs/specs/015-scheduling-core/`，同日完成第一轮实现与三层验证（S15-open～S15-5 closed；第二轮 λ 修正与 V3 真机闭环与 021 合并）。
- 014（紧凑 GQA）与 017（服务衔接）仍为条件项（仅当改变方案排序时立项）；021 已于 2026-12-30 开设计文档 `docs/specs/021-sim-calibration/`（三级数据划分、区分闸、四轴度量、外推边界与冻结门；正式盲测待 P0 修复与冻结），022 随证据推进。

## 核心产品定位（2026-11-07 用户裁决）

**平时快速应对正常请求，少量大请求也能接。**

HCP 是“请求级并行为常态、弹性 CP 为大请求兜底”的调度系统，不是让所有请求固定经过所有 workers 的静态大 ring，也不替代请求级并行。

- **普通请求：** 默认 `CP degree = 1`，由一个抽象 worker 独立处理；多个普通请求在 workers 间请求级并行，避免无关 CP 通信，保留低开销、故障隔离和吞吐。
- **少量大请求：** 按单请求容量或 TTFT 需求，从资源池临时选择部分抽象 workers 组成弹性 CP 组；抽象 worker 可由同构多卡 TP 组成，worker 间做异构 CP prefill。
- **每请求调度：** CP degree 必须是每请求决策（`1/2/N`），不是全集群静态拓扑。大请求结束后释放 CP 组和 KV，资源回到普通请求池。
- **混合负载约束：** 大请求不得造成全局 ring 阻塞；普通请求不应为大请求承担无关通信或长期排队。
- **PD 容量边界：** 当前 CP→PD 只解决 P 侧容量/TTFT，D 侧仍须容纳完整 KV。完整 KV 超过任何 D 侧容量时，需要另行的分布式 decode/KV 路线，不得宣称当前 PD 已解决。
- **验证基线：** 必须包含请求级并行、最强可用同构 TP、单域 HCP→PD；异构 CP 只有在容量、TTFT、成本或资源可获得性至少一项有实测价值时才继续工程扩张。

后续调度器、准入、CP 组生命周期和实验设计均以本节为核心约束。详细裁决见 `decision-hcp-elastic-request-scheduling-20261107`。

## 核心信念

1. **异构是常态**：真实部署中 GPU 代际、显存、互联带宽 rarely 一致。
2. **非均等 CP 是可行性前提**：均匀分片在异构显存下会让小显存设备先 OOM；分片应匹配设备能力边界。
3. **数学必须的是 blockwise online softmax；P2P ring 是异构/低带宽下的工程占优调度**：Ring Attention 原文实现即 collective（`jax.lax.ppermute`）；Ulysses all2all / all-gather KV 与 ring 数学等价。ring 的真正优势域是异构后端无共同 collective 栈、低带宽 WAN、不均分 chunk。（2026-10-06 修正，原 framing"P2P 是数学必须"被一手证据证伪，见 issue #17 / revision-belief-p2p-framing-20261006）
4. **Correctness 优先于性能**：在数值正确性未跨平台稳定通过前，不引入量化、近似 attention、非 deterministic kernel 等优化。

## 架构边界

```
Coordinator (Rust) ──QUIC──► Worker / Domain ──► 域内后端（tch-rs / vLLM / TensorRT-LLM / MLX）
                              ├─ 控制面：WorkerCommand / WorkerResponse (bincode)
                              ├─ 数据面：P2P KV ring + online softmax
                              └─ 模型面：可插拔 WorkerBackend
```

- **跨域协议**：P2P `send_kv_block` / `recv_kv_block`，支持任意 `seq_chunk_len` 和 `block_size`。
- **域内黑盒**：HCP 只关心跨域数据流，不规定 CUDA / MPS / NPU 内部实现。
- **调度面**：coordinator 根据设备 capacity 动态分配 chunk sizes，worker 上报可用显存/内存。

## 当前状态（2026-08-16 历史记录；2026-12-28 方向调整见上）

- 🎯 **主赛道（用户裁决 decision-prefill-cp-pivot-20260816）**：进入 PD 分离生态的 P 侧——**异构请求级 CP prefill**。第一证明目标：混合卡舰队（4090 CUDA + 9060XT ROCm + 4060 CUDA + Mac MPS）以 capacity-aware 不均分 CP 完成长 context prefill，TTFT/聚合能力优于任一单节点，且同构生态（vLLM CP / dynamo / llm-d）无法复制。形态参照 Moreh SLOPE（PD 模式下的 dedicated prefill worker）。
- ✅ 生态空档已外部验证：PD 分离主流化（DistServe/SGLang/llm-d/vLLM）；prefill CP 近线性扩展且中低带宽可行（MLSys 2025）；业界异构仅做到池级调度，请求级跨厂商 CP 无人做（evidence-ecosystem-pd-cp-survey-20260816）。
- ✅ decode 自驱动环已合并为主线默认（474e9cb），N=3 WiFi 复测双优（延迟 -6~-11%、带宽 -33.4%）。
- ⏸️ **decode 工作 depress（非删除）**：代码与证据保留，不再投入新工作；K2（decode 适用性）/K3（PD 退路）已由用户裁决收口——PD 不是退路而是主赛道。
- ⏸️ NIXL block-direct 传输线挂起（三机环 transfer bug 延后，非关键路径）。
- ⏸️ 已挂起：Striped Attention 适配（非均等切分兼容性问题未解）。

### Prefill 线当前 debt（推进顺序）
1. workspace-aware admission：30k mc=32 OOM 闸门（准入按并发计入 attention 瞬态工作区）
2. fused attention kernel（SDPA/flash 桥接）：消除 per-block scores ~134MB 中间体
3. 长 context 异构 prefill 对外证明实验

## 关键约束

- **1 GPU = 1 worker**：禁止单卡多 worker 加载多份完整权重。
- **BF16 数值验证以 argmax/文本指标为准**：跨平台 logits 数值差异主要由 BF16 online softmax 处理顺序导致，不是实现 bug。
- **不引入有损优化**：量化、稀疏 attention、投机解码等在当前 correctness 阶段被禁止。

## 重要文档

- `docs/DESIGN.md`：设计总览
- `docs/HLPP_VS_HCP.md`：与 HLPP 的边界
- `docs/SCALING_ARGUMENT.md`：context 长度与显存/网络/域数的 scaling 分析
- `docs/PLUGIN_ARCHITECTURE.md`：可插拔域内后端架构
