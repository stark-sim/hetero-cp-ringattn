# 000 thesis-program — 异构生态调度系统（硕士毕设）

状态：closed（2026-12-24 立项；2026-12-26 M4 论文与复现包完成，011-thesis-repro closed）
关联：根图 `task-thesis-hetero-ecosystem-scheduling-20261224`、`decision-thesis-hetero-scheduling-direction-20261224`。

## 1. 目标与背景

把已有 HCP 工作（跨 NPU/CUDA/ROCm/MPS 四后端的精确上下文并行推理）提升为硕士毕设级别的工作：
面向**异构生态的调度系统**，统一承载三类负载，工作量与内容意义优先，允许多组对照实验。

三类负载共用同一抽象（抽象 worker 资源池 + 请求/任务级调度）：

1. **普通/短请求**：CP degree = 1，由一个抽象 worker 独立处理，请求级并行入池；不承担无关 CP 通信。
2. **长上下文请求**：按需临时组成弹性 CP 组（CP-of-TP：域内同构 TP，域间异构精确 CP），用完释放 KV 与资源，资源回到请求池。
3. **RL 负载（可选扩展）**：rollout（生成/采样，吞吐型、可变长、可落异构设备）与 learner（更新，紧耦合同构组）角色分离调度；含权重/适配器版本与 staleness 控制。

## 2. 用户与场景

| 场景 | 触发 | 期望 |
|---|---|---|
| S1 混合请求池 | 大量短请求 + 少量长上下文请求同时到达 | 短请求低延迟处理；长请求可被接纳或明确拒绝；不存在全局 ring 阻塞 |
| S2 容量超单域 | 请求 KV/workspace 超过任一单域容量但可由多域聚合容纳 | 临时弹性 CP 组接纳并完成；结束后资源回收可观测 |
| S3 异构资源波动 | 部分 worker 慢/断/异构度变化 | fail-closed，不静默错算；错误可观测、资源不泄漏 |
| S4 RL 采样-训练协同 | rollout 需要大量生成、learner 需要紧耦合更新 | 异构 rollout 池 + 同构 learner 组协同，版本/陈旧度受控 |
| S5 离线研究复现 | 论文实验复跑 | 固定 commit、脚本、原始 logits/日志可追溯 |

## 3. 功能需求（FR）

- **FR-1 资源抽象**：worker 注册能力（显存、算力档位、后端、链路），调度器以抽象 worker 为调度单元；域内同构 TP 可组成一个抽象 worker。
- **FR-2 请求级并行**：普通请求 CP=1，跨 worker 并行，互不共享 ring；混合负载下不得互相阻塞等待。
- **FR-3 弹性 CP 组**：对每个请求决定 CP degree ∈ {1..N}；组临时建立、完成后释放；释放可从 coordinator 日志/计数观测。
- **FR-4 双重准入**：接纳长请求时同时核算 P 侧 KV/workspace 与 D 侧完整 KV；容量模型须以实测校准，不得只用名义显存。
- **FR-5 fail-closed 与资源释放**：任何 worker 错误、QUIC 断连、块缺失、preempt/resume 均不得静默接受部分结果；错误路径必须释放 worker 请求上下文与 KV（G0 门控，见 001）。
- **FR-6 开销可观测**：逐请求记录 prompt/decode 传输字节、各阶段耗时、实际注入计数，支持开销分解。
- **FR-7 调度策略可替换**：队列/准入/CP degree 决策/组生命周期以策略接口实现，至少可切换 FCFS、容量贪心、SLO-aware 三种。
- **FR-8 RL 角色调度（扩展）**：rollout 与 learner 分离；支持适配器/权重版本切换与 staleness 上限；可按阶段调整 rollout:learner 资源配比。
- **FR-9 可复现实验**：每个论文实验对应一条脚本 + 原始产物 + 摘要（图记忆/报告），附 commit 与 SHA-256。

## 4. 非目标（明确不做）

- 不主张替代同构集群或弱网优势；不默认所有请求固定走大 ring。
- 不宣称 200k/1M/10M 已交付；外推只作模型化估计并标注未实证。
- RL 部分定位为「调度系统的第三类负载验证」，使用既有 RL/LoRA 算法，不宣称 RL 算法创新。
- 不在 G0 修复前用当前代码产出「正确性 gate」类性能数据。

## 5. 验收（论文级）

- **正确性**：当前 commit 下，单域 golden vs 2/3/4 域精确 CP 的 logits/argmax 落在跨后端噪声地板；有负对照与注入计数；错误注入时 fail-closed。
- **调度**：混合负载下（短+长）goodput、TTFT P50/P99、长请求接纳率、资源利用率优于至少一个静态基线；策略间可对照。
- **边界**：给出容量模型（实测校准）、开销分解、带宽敏感性曲线，回答「何时 CP 必须 / 何时更慢」。
- **RL（若做）**：解耦 rollout/learner 调度在 samples/s、learner 利用率或 staleness-收敛上有可测差异。
- **可复现**：关键实验一条命令可复跑；reports 与文档记录 commit、命令、SHA-256。

## 6. 已有资产（2026-12-24 盘点）

- 四后端精确 CP 正确性证据（NPU/CUDA/HIP/MPS）、抽象 worker N1/N2、7B 双逻辑 worker、Rust coordinator + Python worker SDK + QUIC、vLLM 块环形插件；本地 `cargo test` 162 passed / 0 failed / 5 ignored。
- 可达硬件：本机 Apple M1 Pro 16GB（MLX 0.26.3，Qwen2-0.5B p512 prefill ≈4.2k tok/s，decode ≈85 tok/s，峰值 1.25GB）、laptop RTX 4060 8GB（SSH 可达，空闲）。
- 未解：11-07 独立审查五项 P1 仍开放（G0）；G1–G3 未开工；placement.rs 未挂载；调度器无队列/SLO/准入/弹性组生命周期；无混合负载 benchmark；RL 侧未开始。
