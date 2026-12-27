# 第 2 章 相关工作

本章按四条相关研究线梳理定位：上下文并行与序列并行、异构分布式推理与 P/D 分离、LLM 推理系统与请求级调度、解耦 RL 训练与 staleness 控制。外部文献统一以 `[n]` 编号引用（对应 `docs/thesis/references.md`，元数据经公开检索核对，不写卷期页码）；已核验的本地资产（方法草稿、规格、报告）按相对路径引用。

## 2.1 上下文并行与序列并行

围绕长上下文 Transformer 推理与训练，已有工作从不同维度切分序列或 KV 状态：Ring Attention 一类的块环传方法沿序列维切分 query/key，并以 online softmax 在环上聚合 attention 输出（[1][2][5]）；序列并行与张量并行/流水线并行的组合方案则在层内或层间分配计算与激活（[3][4][6]）；分页 KV 与块级 KV 管理把 KV 作为可分配、可驱逐的资源（[14]）。这些工作通常假设参与者硬件同构、显存对称，且通信依赖集合通信库（all-gather / all-reduce / all-to-all）或同步的环语义。

与上述工作的联系与差异：

- **并行对象**：HCP 把「按位置索引的逻辑 attention context」作为并行对象，覆盖初始 prefill、自回归 decode 与 continuation prefill 三个阶段，而不是只并行某一阶段的 query 序列；
- **通信形态**：HCP 只要求邻居 P2P send/recv，不要求 collective library、全局共享设备内存或全互联 peer 图；这对异构后端（NPU / CUDA / HIP / MPS 混布）更接近现实约束（`docs/HLPP_VS_HCP.md`）；
- **边界层级**：与 layer-wise / high-boundary 的层间分工（HLPP 一类方案）不同，HCP 是 intra-layer / low-boundary——多个域共同完成同一个 attention 层，通信内容是 K/V block 与 online-softmax 状态（`docs/HLPP_VS_HCP.md`）。两者可以共存，但不是粗细变体；
- **正确性条件**：HCP 明确把所有权互斥完备、causal mask 按全局位置计算、decode exact-once 作为证明义务，并在跨后端浮点顺序差异下只要求噪声地板内的数值一致（第 3 章）。

## 2.2 异构分布式推理与 P/D 分离、offload

面向异构硬件，已有系统多把异构性放在粗粒度边界：按请求路由到不同后端、按模型/层放置到不同设备、prefill 与 decode 服务解耦（P/D 分离）、将 KV 或权重 offload 到 CPU/远端存储（[7][8][9][10][11][12]）。这些边界有实际价值：它们降低了跨后端协同的复杂度，也便于独立扩缩容。

然而，粗粒度边界无法把不同加速器的不等显存聚合成一个请求的 context capacity：一个请求的 KV 仍落在单域或同构域组内。HCP 与这类工作的差异在于：

- **容量聚合粒度**：HCP 在 attention 层与 KV position 粒度上聚合异构设备的可用 budget \(B_i\)，capacity-weighted 所有权使各 worker 份额按其预算而非均分；当所有 \(B_i\) 相等时，均分只是特例；
- **跨后端执行**：HCP 允许 worker 采用不同执行后端，但要求相同的 Transformer 语义；后端兼容性只落在数值噪声地板与 wire 格式层（`docs/HETERO_FEASIBILITY_EVIDENCE.md`；归档级证据）；
- **原型边界**：HCP 不主张替代同构集群，也不声称在弱网下优于 P/D 分离或请求级放置；其收益区间由带宽、时延、设备均衡度与负载并发度共同决定（第 6.4、6.7 节）。

## 2.3 LLM 推理系统与请求级调度

现代 LLM 推理系统以请求为调度单元：连续批处理（continuous batching）动态合并活跃请求、分页 KV 减少碎片、调度策略在延迟与吞吐之间权衡（如 FCFS、最短作业优先、SLO-aware 等 [13][14][15][16]）。评价指标通常包括 TTFT（time to first token）、TPOT（time per output token）、goodput（满足 SLO 的吞吐）与排队/利用率。

本文调度系统与这一线的联系与差异：

- **统一资源抽象**：把异构 worker 抽象为带能力描述（容量、后端、链路提示）的资源池，并在同一 coordinator 内完成队列、准入、组生命周期与策略决策；
- **CP degree 作为调度维度**：已有推理系统大多假设每个请求固定使用某种并行度；本文把 CP degree ∈ {1, …, N} 与弹性 CP 组的建立/释放纳入调度，请求可按容量与模式选择 CP=1 单域或 ring 组（第 4.3 节）；
- **双重准入**：除传统显存/批大小约束外，长请求需要同时通过 P 侧（prefill KV + workspace）与 D 侧（decode 完整 KV）双账本判定，一字节越界即整体拒绝（第 4.2 节）；
- **可对照的策略接口**：`SchedulingPolicy` 把 FCFS、capacity-greedy、slo-aware 抽象为同一 trait 的可替换实现，并在实测与仿真中保持语义同构（第 4.4、4.7 节）；
- **事件与指标口径先于实验**：统一 `bench-event-v1` / `bench-metrics-v0` 契约，缺字段以 null / n/a 表示而不伪造（第 5.2 节）。

## 2.4 解耦 RL 训练系统、异步 off-policy 与 staleness 控制

强化学习用于语言模型（如 RLHF [22][23] / 可验证奖励 RL）时，训练系统逐渐从「单进程串行」走向「rollout 生成」与「learner 更新」解耦的异步架构。异步 off-policy 带来策略滞后（staleness）问题：生成样本所用的策略版本落后于当前学习器版本，滞后过大的样本会损害更新质量（[18][19][20]）。相关系统通常采用参数服务器、经验回放、版本化权重、陈旧度阈值或重要性采样等手段（[17][19][20][21]）；算法侧常见 PPO [24] 等策略优化、LoRA [25] 等参数高效微调与 GRPO [26] 等组相对策略优化。

本文不把 RL 算法作为创新点，而是将 RL 作为调度系统的「第三类负载」来验证角色调度原语（第 4.6 节）：

- **调度原语**：adapter 版本 `v{n}` + manifest（sha256、parent_version、train_steps、published_at）、租约 `(lease_id, version, prompt_batch, ttl)`、样本队列 `samples.jsonl`、`lag = consume_version − policy_version ≤ max_staleness` 过滤与 `sample_discard_stale`、角色（colocated / rollout / learner）配额、八类事件的 `rl-event-v0` 事件流；
- **算法边界**：learner 使用手写 torch LoRA（r=8 / alpha=16，q/k/v/o proj）与 GRPO-lite（组大小 G=4，组内归一化优势），不依赖外部 RL 框架；不宣称算法创新、不声称收敛理论或 SOTA 调参；
- **系统边界**：rollout 经 ssh 编排，不走 HCP 数据面 / ring，零 Rust 改动；三臂对照（co-located 同构 / 解耦同构 / 解耦+异构 rollout）为多因素并列，不作因果结论（第 6.6 节）。

## 2.5 定位差异

综合四条研究线，本文定位为：**在同一资源抽象与同一可复现实验口径下，把「跨后端精确上下文并行（HCP）」与「请求级 / RL 角色调度」统一起来**。对比表如下（三列：问题、方法、边界）：

| 方向 | 关注问题 | 典型方法（编号引用） | 本文差异与边界 |
|---|---|---|---|
| 同构上下文 / 序列并行 | 长上下文下的 KV 与 query 切分 | Ring Attention 类块环传、序列并行、online softmax（[1][2][3][4][5][6]） | 面向容量不等、后端不同的 worker；只依赖邻居 P2P；覆盖 prefill / decode / continuation 全生命周期；不要求 collective / 同构显存 |
| 异构分布式推理 / P-D 分离 / offload | 异构资源上的请求路由、模型放置、阶段解耦 | 请求级路由、层放置、prefill/decode 解耦、KV offload（[7][8][9][10][11][12]） | 把异构聚合粒度下沉到 attention 层与 KV position（capacity-weighted 所有权）；不主张替代同构或粗粒度放置 |
| LLM 推理系统与请求调度 | 混合负载下的延迟、吞吐、SLO 与公平性 | 连续批处理、分页 KV、FCFS / SLF / SLO 策略（[13][14][15][16]） | 把 CP degree、弹性 CP 组、P/D 双重准入纳入调度；策略接口可替换并与仿真器语义同构；记录完整 trace/metrics |
| 解耦 RL 训练 / 异步 off-policy | rollout 与 learner 解耦后的版本一致性、吞吐与陈旧度 | 参数服务器、回放队列、staleness 阈值、重要性采样（[17][18][19][20][21]） | RL 仅作第三类负载验证：版本/租约/staleness/配额原语 + 可重放事件流；不宣称算法创新；rollout 经 ssh 非 HCP 数据面 |
| 本文（HCP + 异构生态调度） | 异构生态下精确 CP 的能力边界与调度边界 | HCP 统一生命周期 + 资源抽象 / 双重准入 / 请求池 CP=1 / 弹性 CP 组 / 策略接口 / fail-closed / RL 角色调度 / 离散事件仿真 | 单 seed n=1 无统计显著性；模型级与仿真结论单列；不宣称 200k/1M 已物理交付；不宣称替代同构集群 |

定位差异可以概括为四点：

1. **从「能不能」到「何时值得」**：HCP 及其正确性论证回答异构设备能否通过 P2P 精确 CP；调度系统与 E2–E7 证据回答「何时 CP 值得、何时更慢、容量墙在哪」；
2. **同一资源抽象承载三类负载**：短请求（CP=1）、长请求（弹性 CP 组或明确拒绝）、RL（rollout/learner 角色分离）共用 worker 能力描述、账本与观测口径；
3. **口径先于结论**：统一事件/指标 schema、四级来源标注（measured / simulator / model-level / archive）与诚实边界条目，使每一条主张可追溯到 `reports/<id>/summary.md`、commit 与关键数字（`docs/thesis/claims.md`）；
4. **可复现优先**：每份报告 `summary.md` + `cmd.txt` 入库、`raw/` 不入库；reports 以 SHA-256 清单锁定，一条命令完成离线校验与实验复跑入口（第 5.3 节、附录 A）。
