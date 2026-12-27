# 第 1 章 绪论

## 1.1 研究背景

大语言模型的推理已经从单机显存内的「一个模型服务若干请求」，演变为跨设备协作的分布式系统问题：一方面，自回归 Transformer 即使模型参数保持不变，其持久 KV 状态仍随上下文长度线性增长；另一方面，现实中的加速器资源池往往由不同厂商、不同显存容量、不同执行栈的设备拼接而成（Ascend NPU、NVIDIA CUDA、AMD ROCm-HIP、Apple Silicon MPS 等）。同构集群上的上下文并行与序列并行方案（如 Ring Attention 类工作 [1][2]、DeepSpeed Ulysses 序列并行 [4]）默认参与者显存对称、算力相当，并常依赖集合通信库或全局一致的通信域假设；这组假设在异构生态中通常不成立。

仓库内 2026-08–10 的先期探索（方法草稿 `docs/paper/HCP_METHOD_DRAFT_ZH.md` 与可行性证据 `docs/HETERO_FEASIBILITY_EVIDENCE.md`）把研究问题收窄为一个可判别的问题：

> 显存容量不同、甚至采用不同执行后端的设备，能否仅依靠邻居间的点对点通信，共同持有并计算同一个请求的 attention context？

HCP（Heterogeneous Context Parallelism，异构上下文并行）回答这一问题的方式，是把「逻辑 attention context」而不是某一种 tensor collective 或某一个推理阶段作为被并行化的对象：每个 worker 只与逻辑环中的 predecessor 和 successor 通信，只要求 P2P send/recv 语义；逻辑 KV 按全局位置索引，所有权按各 worker 的可用 KV 预算加权分配，prefill、decode 与 continuation prefill 共享同一份逻辑 context，不重建稠密 KV。这一层是「能力边界」：它回答异构设备能否协作完成精确 CP；但要把能力变成可用系统，还需要回答调度层的问题——什么样的请求该走 CP、谁来承载、何时接纳、何时拒绝、错误如何释放、开销如何观测，以及 rollout/learner 这类新负载如何与推理请求共享同一套资源抽象。

## 1.2 问题与挑战

本文工作面向异构生态调度系统，核心挑战可以归为四组。

**（1）显存容量不齐与准入边界。** 异构 worker 的可用显存不同，且每个 worker 需要扣除模型权重、运行时状态与有界通信/计算 workspace 后才是持久 KV 预算 \(B_i\)。所有权必须按容量加权而不是均分（均分只是所有 \(B_i\) 相等时的特例）；一个请求在已准入 horizon 内的所有权被冻结，扩展上下文必须先完成新的 capacity check。因此调度器必须能回答「单域最多容纳多少 token」「多域聚合能多容纳多少」「哪些请求不可容纳必须提前拒绝」——并且容量模型要以实测校准，而不是只用名义显存。

**（2）后端执行栈不同，缺少统一 collective。** 跨后端设备（如 MPS 与 CUDA、CUDA 与 HIP）的浮点计算顺序、dtype 与 kernel 实现不同，误差量级也不同；系统不能假设所有参与者同步到达、同步聚合。HCP 以 P2P 环和 online-softmax 合并替代 collective，但这带来新的正确性义务：所有权完备性、分块 attention 等价性、decode exact-once 与跨阶段 continuation 必须逐条论证；任何错误路径（worker 报错、QUIC 断连、块缺失、容量越界）都不得静默接受部分结果，必须 fail-closed 并释放 worker 上下文与 KV。

**（3）混合负载与请求级调度。** 混合负载中大量短请求希望低延迟完成，少量长请求希望被接纳或被明确拒绝，二者不应互相阻塞。若所有请求都被拉进静态大 ring，短请求会被慢域与链路拖累，一个长请求占满全部域后其他请求只能等待；若只做单域 CP=1，又无法聚合容量接纳超过单域预算的长请求。因此系统需要同时具备：请求池 CP=1（单域、无 ring 传输、多域同轮并发）、弹性 CP 组（临时建立、完成释放、资源回到池中）、以及可替换的调度策略接口（至少 FCFS、容量贪心、SLO-aware 三种），并且 CP degree 决策要与准入、组生命周期解耦成可对照的策略。

**（4）第三类负载：RL 的 rollout/learner 角色分离。** 当调度系统承载强化学习负载时，rollout（生成/采样，吞吐型、可变长、可落异构设备）与 learner（更新，紧耦合同构组）天然是两类角色。引入角色分离会带来版本与陈旧度问题：策略权重/适配器版本会随 learner 更新而递增，rollout 产出样本所依据的策略版本可能落后于当前版本；系统需要版本化 adapter、租约（lease）、样本队列、`lag = consume_version − policy_version ≤ max_staleness` 过滤、角色配额与可重放的事件流。该部分定位为「调度系统的第三类负载验证」，不宣称 RL 算法创新。

## 1.3 本文工作与贡献

本文把上述问题统一到「同一资源抽象 + 同一可复现实验口径」下，贡献分为四项，并与 `docs/specs/000-thesis-program/spec.md` 的 FR-1…FR-9 对应。

### （a）HCP 统一生命周期与正确性论证

- 给出 HCP 的系统模型：单向逻辑环、按位置索引的逻辑 KV context、capacity-weighted 所有权与确定性余数分配；统一 prefill / decode / continuation prefill 的请求生命周期，阶段切换不重建稠密 KV。
- 给出自驱动 decode 环的 layer packet 与 exact-once 状态机，以及所有权完备性、分块 attention 等价性、decode exact-once、Transformer continuation 四条引理（第 3 章）。
- 以 001 G0 规格收敛 fail-closed 门控（错误路径释放、QUIC 显式失败、握手身份校验、双节点 fail-fast），并用 m0.3 最小复现、003 G1、004 G3 与超容量拒绝记录建立 E1 正确性证据（第 3.7 节、第 6.1 节；实测级）。四后端跨厂商可行性（NPU / CUDA / HIP / MPS）作为归档级边界引用保留。

### （b）异构生态调度系统

- **资源抽象与双重准入**：worker 注册能力（容量、后端、链路提示），握手 v2 上报动态容量，扣除默认 1536 MiB 激活预留；P 侧 workspace + KV 与 D 侧完整 KV 双账本，一字节越界即整体拒绝（FR-4）。
- **请求池 CP=1 与弹性 CP 组**：CP=1 单域数据面（standalone prefill/decode、域占用互斥、多域同轮并发、无 ring 传输）（FR-2）；ring 组按请求临时建立、完成后释放，组状态机与计数/trace 可观测（FR-3）。
- **可替换策略接口**：`SchedulingPolicy` 与 FCFS / capacity-greedy / slo-aware 三种语义（FR-7），与离散事件仿真器中的策略语义同构。
- **fail-closed 与资源释放**：错误路径只释放受影响请求的资源、账本与组恰好一次释放；拒绝协议 HTTP 200 + error 文本 + `rejected_requests` / `groups_rejected` 计数（FR-5）。
- **开销可观测**：逐请求界面分解、GQA wire 膨胀核对、实测标定带宽模型与 crossover（FR-6，第 3.6 节、第 6.4 节）。

### （c）RL 第三类负载的角色调度原型

- 定义 `rl-event-v0` 八类事件、adapter 版本 `v{n}` + manifest（sha256、parent_version、train_steps、published_at）、租约（grant/release，版本切换只在新 lease 生效）、样本队列 `samples.jsonl`、`lag ≤ max_staleness` 过滤与 `sample_discard_stale`、角色（colocated / rollout / learner）配额（FR-8，第 4.6 节）。
- 以 Qwen2-0.5B、LoRA + GRPO-lite 小规模三臂对照（A co-located 同构 / B 解耦同构 / C 解耦+异构 rollout）验证调度原语可运行、可观测、可重放；明确「调度器只管角色配额与版本租约，不改 HCP 核心协议」。

### （d）E1–E7 证据与一条命令复现包

- 建立统一事件与指标口径（`bench-event-v1`、`bench-metrics-v0`、`docs/METRICS.md` §1–§13），每份报告 `summary.md` + `cmd.txt` 入库、`raw/` 不入库；四级来源标注（measured / simulator / model-level / archive）（FR-9）。
- 完成 E0–E7 实验矩阵：E1 正确性与 fail-closed；E2 两域三臂调度对照；E3 容量边界（离线准入 ceilings + 账本核对 + 物理探针）；E4 开销分解与带宽敏感；E5 同构基线；E6 RL 三组对照；E7 实测校准的离散事件仿真五维 sweep 与 2 节点验证误差。
- 提供一条命令复现入口与 reports SHA-256 清单（第 5 章与附录 A）。

FR 对应关系如下（详细章节映射见 `docs/thesis/outline.md` §3 与 `docs/thesis/claims.md` §2）：

| 000 spec FR | 主题 | 主要章节 | 主要证据（claim） |
|---|---|---|---|
| FR-1 资源抽象 | 能力注册、握手、抽象 worker | 4.1–4.2 | 003 / 009 审计（C-11） |
| FR-2 请求级并行 | CP=1 单域、无 ring、多域并发 | 4.3 | 004 / 005（C-03、C-04、C-05） |
| FR-3 弹性 CP 组 | 组生命周期与释放观测 | 4.1、4.3 | 003 / 004（C-04、C-20） |
| FR-4 双重准入 | P/D 账本与 capacity-aware 分片 | 4.2 | 003 / 008（C-07、C-08） |
| FR-5 fail-closed | 错误路径释放与拒绝协议 | 4.5 | 001 / 004（C-20） |
| FR-6 开销可观测 | 开销分解、wire、带宽 | 3.6、4.7 | 006（C-09、C-10） |
| FR-7 策略可替换 | fcfs / capacity-greedy / slo-aware | 4.4 | 003 / 005 / 010（C-05、C-06、C-17） |
| FR-8 RL 角色调度 | 版本、租约、staleness、配额 | 4.6 | 007（C-13、C-14、C-15） |
| FR-9 可复现实验 | 脚本 + 原始产物 + 摘要 + 清单 | 5.3、附录 A | 005 / 010（C-18、C-19） |

## 1.4 论文组织

- **第 2 章 相关工作**：梳理上下文并行与序列并行、异构分布式推理与 P/D 分离、LLM 推理系统与请求级调度、解耦 RL 训练与 staleness 控制四条线，以「问题—方法—边界」对比表给出本文定位差异。
- **第 3 章 异构上下文并行（HCP）模型与正确性**：系统模型、统一生命周期、capacity-weighted ring prefill、自驱动 decode 环、四条引理、复杂度与 E1 正确性记录。
- **第 4 章 异构生态调度系统设计**：架构总览、资源抽象与双重准入、CP=1 与弹性 CP 组、策略接口、fail-closed、RL 角色调度扩展与离散事件仿真器。
- **第 5 章 实现与实验方法**：实现栈与代码结构、事件/指标口径、实验矩阵与可复现协议、硬件与拓扑、诚实边界约定。
- **第 6 章 实验评测（E1–E7）**：逐实验「设置 → 结果表 → 边界」，并汇总 000 spec §5 五条验收项对照。
- **第 7 章 讨论与有效性威胁**：主要发现、内部/外部/构念/可复现威胁、诚实边界汇总与设计启示。
- **第 8 章 结论与展望**。
- **附录 A 复现包**与**附录 B 术语表**。

全文约定：数值只引用既有报告（`reports/<id>/summary.md`）与 `docs/METRICS.md`，并与 `docs/thesis/claims.md` 一致；实测、仿真、模型级、归档四级来源在表注中标明；不把模型级或仿真结论写成实测；不宣称超长上下文（200k/1M）已物理交付；外部文献统一以 `[n]` 编号引用，对应 `docs/thesis/references.md`。
