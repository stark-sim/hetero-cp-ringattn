# 第 3 章 异构上下文并行（HCP）模型与正确性

本章给出 HCP 的形式模型、统一生命周期、两类环上求值策略（capacity-weighted ring prefill 与自驱动 decode 环）、四条正确性引理、显存/通信/计算复杂度，以及 E1 正确性 gate 记录。方法素材来自 `docs/paper/HCP_METHOD_DRAFT_ZH.md`（2026-08-02 方法草稿，只作素材、原样保留）；证据只用已入库报告与归档证据，并逐项标注来源级别。

## 3.1 系统模型

### 3.1.1 Worker 与环拓扑

定义 worker 集合

\[
\mathcal{W}=\{0,1,\ldots,N-1\},
\]

组成单向逻辑环：

\[
\operatorname{succ}(i)=(i+1)\bmod N,
\qquad
\operatorname{pred}(i)=(i-1)\bmod N.
\]

每个 worker 持有完整的模型参数副本。Worker 可以具有不同的 KV 容量、attention 吞吐、加速器类型与本地 kernel 实现，但必须执行相同的 Transformer 语义。因此 HCP 聚合的是 **context capacity**；它不能切分一个参数量大到无法装入单 worker 的模型（参数复制边界，见 3.6 节）。

对 worker \(i\)，令 \(B_i\) 表示扣除模型权重、runtime 状态以及有界通信与计算 workspace 之后，允许用于持久 KV 的字节数。Placement 的硬上界是 \(B_i\)，而不是设备的标称显存。和 4.2 节的调度实现对照：工程上 \(B_i\) 由握手动态上报容量减去激活预留得到（默认 1536 MiB reserve），并非仅按名义显存估算。

### 3.1.2 按位置索引的逻辑 KV context

对 layer \(\ell\) 与全局 token position \(p\)，定义

\[
\mathcal{C}_{\ell}[p]=(K_{\ell,p},V_{\ell,p}).
\]

所有权函数 \(a_{\ell}(p)\in\mathcal{W}\) 产生本地 shard：

\[
S_{i,\ell}=\{p\mid a_{\ell}(p)=i\}.
\]

每个 layer 必须满足互斥与完备：

\[
S_{i,\ell}\cap S_{j,\ell}=\varnothing \quad (i\ne j),
\qquad
\bigcup_{i=0}^{N-1}S_{i,\ell}=\mathcal{P},
\]

其中 \(\mathcal{P}\) 是该请求已经提交的全局 position 集合。每个本地条目同时保存 global position、K 和 V；物理存储顺序不等于逻辑序列顺序。

**已证明不变量。** 只要各 shard 互斥且完备，并且 causal mask 根据 global position 计算，attention 正确性就不要求先拼接或排序物理 shard。

### 3.1.3 Capacity-weighted 所有权

定义归一化容量目标

\[
\alpha_i=\frac{B_i}{\sum_j B_j}.
\]

对于一个有限的、已准入的等尺寸 KV event 集合 \(E\)，HCP 选择整数计数

\[
n_i\in\{\lfloor \alpha_i|E|\rfloor,\ \lceil \alpha_i|E|\rceil\},
\qquad
\sum_i n_i=|E|,
\]

并使用确定性的余数分配（最大余数法，平手按确定顺序）。如果不同 layer 的 KV event 字节数不同，则同一合同按字节而不是原始 event 数量执行：

\[
M_i=\sum_{(\ell,p):a_\ell(p)=i} b_\ell \le B_i,
\]

其中 \(b_\ell\) 是 layer \(\ell\) 上一个 position 的 K+V 存储成本（例如 Qwen2-0.5B bf16 下 512 B/token/层，全层 12288 B/token）。

分配顺序经过前缀平滑，使每个前缀都尽量贴近其加权目标，而不是先把某个 worker 的全部 event 连续放置。由 request 派生的 phase 会循环旋转这一确定性序列，从而把不同并发请求的初始角色分散到不同 worker，同时不改变任何单请求的总 reservation。

**方法主张。** Capacity weighting 是 HCP 的默认显存策略；只有当所有 worker 的可用 KV budget 相等时，均等 \(1/N\) placement 才是它的特例。

**方法主张。** 一个请求在已准入 horizon 内的所有权被冻结；不能仅因后续推理阶段采用不同数据流就迁移已有 KV。扩展 horizon 时必须先完成新的 capacity check，才能准入新 position（4.2 节的双重准入与 008 的 ceilings 扫描对应这一合同）。

## 3.2 统一生命周期

HCP 根据可用的 query parallelism 改变环上传输的对象，但逻辑 KV 所有权合同保持不变（`docs/paper/HCP_METHOD_DRAFT_ZH.md` §3）：

```text
初始 prefill
  本地 Q/activation chunk 留在各自 worker
  有界 KV micro-block 沿环传递
            |
            v
自回归 decode
  历史 KV 留在各自 worker
  单个 activation + Q + softmax accumulator packet 沿环传递
            |
            v
continuation prefill
  新的 Q/activation chunk 再次分布到各 worker
  新旧 positioned KV shard 共同参与同一个 Ring Attention
```

任何阶段转换都不会重建一个稠密、全局有序的 KV tensor。各阶段共同使用的接口是 \(\mathcal{C}_{\ell}[p]\) 与 global position。

### 3.2.1 Continuation prefill 与 mixed-history KV

设 continuation 之前已经提交的历史为 \(\mathcal{P}_{old}\)，新 block position 为 \(\mathcal{P}_{new}\)。对每个 layer：

\[
\mathcal{P}_{old}\cap\mathcal{P}_{new}=\varnothing.
\]

新 position 接受 capacity-weighted prefill partition：其 activation 与 Q row 在各 layer 间保持本地，其 K/V pair 被追加到对应的 positioned shard。最终一个 shard 可能同时包含三类 position：

- 由 block position partition 分配的初始 prefill position；
- 每个 layer 独立分配的 decode position；
- 由后续 block partition 分配的 continuation-prefill position。

Continuation 的 Ring Attention 使用 \(\mathcal{P}_{new}\) 对应的本地 Q row，并通过 positioned KV micro-block 访问并集

\[
\mathcal{P}_{old}\cup\mathcal{P}_{new}.
\]

Global position 保证位于 \(q\) 的新 query 只能关注满足 \(p\le q\) 的 key。

**已证明不变量。** 如果每个 layer 的 K、V 和 position array 始终对齐，且 global-position union 完备、无重复，那么各阶段历史可以直接组合；prefill 与 decode 不需要相同的物理 shard shape 或逐 layer ownership function。

**原型证据（方法草稿记录，非本文新增实测）。** 一个 24-layer Rust 正确性实验执行

```text
prefill -> decode -> continuation prefill -> decode
```

并使用不等 capacity ticket，在每个 phase 后验证与稠密 reference 对齐的 hidden state 与 logits，仅对新 continuation position 执行 exact-once projection，验证完整 position coverage、冻结的加权 decode assignment，以及精确预分配 slab 中不变的 storage address。**证据边界**：该 slab 是有限 horizon 的实验性 cache，证明 mixed-history 语义可避免反复拼接完整 shard，但不证明生产 allocator 或加速器物理 peak memory 结果。

## 3.3 Capacity-weighted ring prefill

### 3.3.1 本地序列计算

对于 position 集合为 \(P\) 的 prefill block，HCP 将 query position 切分成互斥的 capacity-weighted 集合 \(P_i\)。Worker \(i\) 持有 \(P_i\) 对应的 activation 与 query row，为这些 position 计算 K/V，并把它们永久提交到本地 shard。该 prefill block 在各 layer 间保持相同的 position partition，使 layer normalization、residual 与 MLP 都能在对应 token activation 所在的 worker 上本地执行。

因此，prefill 同时分布 attention query 与非 attention token 计算，而不是让每个 activation 遍历所有 worker。

### 3.3.2 KV 环传与 online softmax

在 layer \(\ell\)，每个目标 worker 保持自己的本地 Q block，而 KV block 按照环顺序访问全部 worker。大的源 shard 被流式切成有界 micro-block，因此接收方不需要物化另一个 worker 的完整持久 shard。

对一行 query 和一个 KV 子集 \(A\)，定义 accumulator

\[
\mathcal{A}_A=(m_A,z_A,u_A),
\]

其中

\[
m_A=\max_{p\in A}s_p,\qquad
z_A=\sum_{p\in A}\exp(s_p-m_A),\qquad
u_A=\sum_{p\in A}\exp(s_p-m_A)V_p.
\]

对互斥子集 \(A\) 和 \(B\)，稳定合并为

\[
m=\max(m_A,m_B),
\]

\[
z=\exp(m_A-m)z_A+\exp(m_B-m)z_B,
\]

\[
u=\exp(m_A-m)u_A+\exp(m_B-m)u_B.
\]

精确 attention 输出是 \(u/z\)。等价的 wire 表示使用归一化输出 \(O_A=u_A/z_A\) 与 \(\operatorname{LSE}_A=m_A+\log z_A\)：

\[
\operatorname{LSE}=\operatorname{logaddexp}(\operatorname{LSE}_A,\operatorname{LSE}_B),
\]

\[
O=\exp(\operatorname{LSE}_A-\operatorname{LSE})O_A+
  \exp(\operatorname{LSE}_B-\operatorname{LSE})O_B.
\]

Causal mask 由全局 query position 与 key position 决定。这一点是必要的：capacity-weighted shard（特别是经历 decode growth 后的 shard）不一定包含连续 position 区间。

**已证明不变量。** 对互斥且完备的 KV 子集重复执行合并，在浮点计算顺序差异范围内，会得到与对应稠密 causal attention row 相同的结果。

**方法主张。** 只有瞬时、有界的 KV micro-block 可以访问非所有者；持久 KV cache 在整个 prefill 过程中始终保持 capacity-weighted。

## 3.4 自驱动 decode 环

Decode 对每个请求只有一个 query token，因此不能再沿 query sequence 维度切分。HCP 改为保持历史 KV 原地不动，并传递完成一个逻辑 Transformer layer 所需的状态。

### 3.4.1 Layer packet

在 layer \(\ell\)，临时 starter \(s_\ell\) 收到 hidden state \(h_\ell\)，计算

\[
x_\ell=\operatorname{Norm}_{in}(h_\ell),
\qquad
Q_\ell=W_Qx_\ell,
\]

并创建包含以下字段的 layer packet：

```text
request 与路由状态：
  request_id, global_position, layer_idx, current_worker,
  visited_workers, kv_assignee

tensor 状态：
  residual h_l, normalized x_l, Q_l,
  attention output accumulator O, LSE
```

Packet 携带 normalized hidden state，是因为唯一 KV assignee 不一定是 starter。Packet 大小取决于模型宽度与 query head 数量，而与历史 context 长度无关。

### 3.4.2 Exact-once layer 状态机

对于 decode position \(p\)，冻结的 capacity-weighted schedule 为每个 layer 选择唯一 assignee \(a_\ell(p)\)。Packet 到达时，每个 worker 执行以下操作：

1. 如果自己是 assignee，则从 \(x_\ell\) 唯一一次计算 \((K_{\ell,p},V_{\ell,p})\)，并把它提交到本地 positioned shard；
2. 用 query 计算本 worker 完整本地 shard 的 attention partial；若本 worker 是 assignee，则该 shard 已包含刚提交的当前 K/V；
3. 把本地 partial 合并进 \((O,\operatorname{LSE})\)；
4. 除非全部 \(N\) 个 shard 都已贡献，否则将 packet 转发给 successor。

最后一个被访问的 worker 是 finisher。它唯一一次计算非 attention 的 layer tail：

\[
a_\ell=W_OO_\ell,
\]

\[
r_\ell=h_\ell+a_\ell,
\]

\[
h_{\ell+1}=r_\ell+\operatorname{MLP}_\ell(\operatorname{Norm}_{post}(r_\ell)).
\]

Finisher 立即成为下一 layer 的 starter，不把结果返回给上一 starter。

**已证明不变量。** 一个 layer 恰好执行一次 Q projection、一次 current-token K/V projection 与持久 append、\(N\) 个互斥本地 attention partial、一次 output projection，以及一次 residual / norm / MLP continuation。

**已证明不变量。** Starter 在发送前先完成自己的本地贡献，finisher 直接消费完整结果，因此一个精确 layer 经过 \(N-1\) 条物理 ring edge。在每个 worker 都持有必须参与计算的 shard 这一假设下，\(N-1\) 也是单向环的下界。

### 3.4.3 Layer 与 token 角色递推

按照 successor 方向，finisher 是 starter 的 predecessor：

\[
s_{\ell+1}=s_\ell-1\pmod N.
\]

如果末层 finisher 不经过额外 handoff，直接执行 final normalization、language-model head、sampling 与下一 token 的 embedding，则

\[
s_{t+1,0}=s_{t,0}-L\pmod N.
\]

当 \(L\bmod N=0\) 时，同一个 worker 会持续充当该请求的最终 sampler。这不会形成 KV hotspot：layer-position assignee schedule 与 sampler 相互独立，模型参数与 language-model-head 参数已在所有 worker 复制，集中在 sampler 的只有与 context 长度无关的 activation / logit workspace 与计算。因此 HCP 核心规则保留零 handoff 的跨 token continuation，并用 request 派生的初始 phase 把不同请求的固定 sampler 分散到不同 worker；可选的 token-boundary handoff 属于调度扩展，不是正确性要求。

**原型证据（方法草稿记录）。** Rust tensor model 覆盖任意 \(N\)、任意 \(L\)、非零 starter、wrap-around edge、assignee/finisher 的全部重叠情况、finisher-to-starter continuation、final logits 与 localhost TCP packet transport；这些测试建立的是模块数据流证据，不是跨后端硬件性能证据。

## 3.5 正确性论证

HCP 的正确性由四个引理推出（`docs/paper/HCP_METHOD_DRAFT_ZH.md` §7）。

### 引理 1：所有权完备性

对每一个已提交的 \((\ell,p)\)，admission 选择且只选择一个 owner。因此，分布式 cache 表示的逻辑 K/V pair 集合与稠密 cache 相同，且不存在持久副本。

### 引理 2：分块 attention 等价性

Online-softmax merge 是对互斥 key set 上 softmax 分子和分母的精确重新分组；causal mask 根据 global position 计算。因此，在实数运算下，合并后的 attention output 等于稠密 causal attention。

### 引理 3：Decode exact-once 语义

Packet 恰好访问每个 worker 一次。Assignee predicate 仅在一个 worker 上成立，所以 current K/V 只被 projection 和 commit 一次。由引理 1，本地 partial 恰好覆盖此前历史和当前 position；由引理 2，它们的合并结果就是稠密 decode attention output。

### 引理 4：Transformer continuation

Finisher 执行与稠密 Transformer layer 相同的 output projection、residual addition、normalization 与 MLP；因此 \(h_\ell\) 相等蕴含 \(h_{\ell+1}\) 相等。先对 layer 归纳，再对 prefill / decode / continuation phase 归纳，可以得到相同的逻辑 hidden state 与 logits；不同 backend 的浮点计算顺序可能造成数值差异。

**已证明不变量。** 两种物理数据流（prefill 的 KV 环传与 decode 的 layer packet 环传）不是两种 cache format，而是同一个 position-indexed 逻辑 context 上的两种求值策略。

### 3.5.1 G0 fail-closed 门控（001）

上述引理给出「数据流正确」的条件，但错误路径同样会破坏正确性：worker 报错、QUIC 断连、块缺失或容量越界时，若系统静默接受部分结果，分布式 cache 就会与逻辑 context 不一致。001 G0 规格把这些风险收敛为 fail-closed 门控（FR-101…FR-107，详见第 4.5 节）：

- coordinator 错误路径必须发送 `ReleaseRequest`（FR-101）；Python worker 处理 `ReleaseRequest` 并释放请求上下文（FR-102）；
- QUIC 接收端 fail-closed：`IncompleteReadError` / `ConnectionResetError` 必须抛出，空块不得越界读取（FR-103）；
- 连接器 preempt/resume 元数据修复与握手 `model_id` 身份校验（由模型配置派生，如 `qwen2:24:896:14:2:1000000`）（FR-104、FR-105）；
- 双节点 P2P fail-fast，避免单边挂起（FR-106）；`placement.rs` 未挂载草稿保持 out-of-tree（FR-107）。

这些修复是后续调度器、CP=1 数据面与全部实验的前提：任何失败必须显式暴露并释放资源，不得静默改语义。

## 3.6 显存、通信与计算复杂度

令 \(T\) 为已提交 context length，\(b_\ell\) 为 layer \(\ell\) 上每个 position 的 KV 字节数，\(D\) 为与模型宽度同阶的 packet dimension，\(L\) 为 layer 数量。

### 3.6.1 持久显存

逻辑 KV 总显存为

\[
M_{KV}(T)=T\sum_{\ell=0}^{L-1}b_\ell.
\]

Worker \(i\) 只保存分配给自己的 pair：

\[
M_i=\sum_{\ell}\sum_{p\in S_{i,\ell}}b_\ell\le B_i.
\]

忽略整数舍入，\(M_i\) 逼近 \(\alpha_i M_{KV}\)；持久 KV 不会集中到 starter、finisher 或 sampler。Prefill 需要一个有界 KV micro-block buffer；decode 需要 \(O(D)\) packet/activation workspace；模型权重仍在每个 worker 完整复制。

### 3.6.2 Prefill 通信

如果一个 layer 的全部 KV 都被环传一次并访问每个非 owner target，则该 layer 的总 ring traffic 近似为

\[
(N-1)T b_\ell.
\]

对 continuation block，\(T\) 表示其新 query 可见的历史（含刚提交的新 position）。Context size 固定时，总 traffic 与 hop work 随 \(N\) 线性增长；每个 worker 仍只有两个逻辑 peer。

### 3.6.3 Decode 通信与计算

一个 layer 把一个 packet 发送经过 \(N-1\) 条 edge：

\[
C_{decode/token}=L(N-1)\,|P_{layer}|,
\qquad |P_{layer}|=O(D).
\]

Wire payload 与 \(T\) 无关；但 attention 计算并不与 \(T\) 无关：每个 layer 上所有 worker 合计扫描 \(T+1\) 个 KV position，worker \(i\) 的份额由其 shard 决定。

### 3.6.4 时延结果与局限

单个 decode packet 必须串行依赖全部参与 worker 与 edge。HCP 消除了冗余的完整模型 forward 与 context-sized decode 传输，但没有从单请求时延中消除最慢 worker 或最慢 link；未来 scheduler 可以重叠不同请求的独立 packet，该并发机制不属于当前核心。方法草稿列出的主要假设与局限包括：

1. **参数复制**：每个 worker 必须容纳完整模型权重并实现兼容的 layer 语义；
2. **有限 admission horizon**：当前 KV 硬上界假设已经声明并预留 horizon；开放式增长需要尚未定义的 allocator 与重新准入策略；
3. **Fail-stop 环**：没有 KV replication 时，丢失一个 worker 就会丢失唯一 shard 并中止受影响请求；
4. **串行 decode path**：慢 worker 或其链路可能主导时延；
5. **Prefill traffic**：KV 环传量随可见 context 与 ring size 增长，有界 streaming 控制瞬时显存但不减少总字节数；
6. **Backend 兼容性**：设备本地 kernel 的浮点顺序差异需要端到端数值容差验证。

### 3.6.5 与 E3 / E4 的衔接

复杂度模型的三项量在后续实验中被逐项校准（详见第 6.3、6.4 节）：

- **显存几何与准入边界（E3，模型级 + 实测账本）**：Qwen2-0.5B 几何 \(b_\ell=512\) B/token/层、全层 12288 B/token；raw capacities `[8192, 6505] MiB`、reserve 1536 MiB → tickets `[6,656, 4,969] MiB`。CP=1 单域 ceiling 567,977 tokens；ring 均分 848,041（1.4931×）；ring capacity-aware 991,998（1.7465×）。动态握手重算 862,037 / 998,996（1.7589×）。5 份日志 27 条准入记录逐字段复算 mismatches=0；两域 CP=1 物理探针 7 档 512..32,768 全成功（prefill 5183.0 → 358898.0 ms）。来源：`reports/008-e3-capacity-scan/summary.md`（commit `58896cc`）。
- **Wire 膨胀与带宽敏感（E4，实测核对 + 模型级扫描）**：GQA 展开使 wire 由 512 B/token/层 膨胀为 3584 B/token/层（7×，8/8 worker-request 逐 block 命中 `expanded_matches=True`）；有效带宽标定 145.438 kB/s（n=186，aggregate 147.661、median 148.6）；crossover 展开 1187.574–4875.811 kB/s、紧凑 169.653–696.544 kB/s；recv/compute 比 150.705–788.438（compute_share 0.001267–0.006592）。来源：`reports/006-e4-overhead-bandwidth/summary.md`（commit `7dd8ee0`）。

## 3.7 正确性 gate 与 E1 记录

### 3.7.1 四后端可行性归档证据（archive 级）

`docs/HETERO_FEASIBILITY_EVIDENCE.md`（2026-10-05/06，Qwen2-0.5B fp32，交叉比对对象为各后端单域 golden）记录：

- **单域跨厂商数值地板**：NPU / CUDA / HIP 三家硬件栈同一模型前向的差异处于 float32 噪声地板（最大绝对差约 5e-5）；3-domain 精确 CP ring 的 decode logits 与各单域 golden 的差异 ≤ 6.3e-5，全部 decode 步 argmax 一致。
- **四后端 4-domain ring**（NPU + CUDA + HIP + MPS）：对全部四个单域 golden 的最大绝对差 ≤ 4.2e-5，低于 golden 两两互差（≤ 4.9e-5）。
- **负对照与机制确认**：RoPE 全局位置 bug 使 ring vs golden 偏差达 13.61（周期 prompt 会掩盖该 bug）；KV-swap 近似系统误差约 4.06（精确 CP 为 4.05e-05）；精确 CP 在同机制下回到噪声地板。
- **7B 与混合后端**：Qwen2.5-7B bf16 双逻辑 worker ring（512 tokens / 16 decode）max 差 0.3125 / 0.34375、argmax 全同；Rust↔Python 混合 ring（mixed3）argmax 16/16、max 差 0.68（bf16 域量级）。

**来源级别：archive（归档可行性证据）**。其已知限制包括：Python worker 精确 CP 用「全量 KV + 精确掩码」，显存分片主张由 Rust Q-ring 线承载；跨 DERP 链路约 4.5 Mbps；更大规模的性能画像不在该证据范围内。该归档只作可行性边界引用，不作为 E1 实测主张，也不证明生产 runtime 或物理显存占用。

### 3.7.2 E1 实测记录

E1 在 2026-12-24/25 的现役两域拓扑（Mac MPS + laptop RTX 4060 Laptop 8GB CUDA，经 Tailscale；Qwen2-0.5B bf16；coordinator 默认 reserve 等参数按各报告）上给出四条实测记录：

| 记录 | 拓扑 / 负载 | 结果（关键数字） | 来源（commit） | 数据级别 |
|---|---|---|---|---|
| m0.3 两域最小复现（C-01） | 2 域 ring；1 请求，256 prompt tokens / 3 decode / 24 层 | exit 0；24 层 ring attention 全部跑完；3 次 Decode；`ReleaseRequest` 正常 | `reports/m0.3-two-domain-smoke/summary.md`（`9721aa9`） | 实测 |
| 003 G1 两域 ring vs 单机 golden（C-02） | 2 域 ring vs Mac MPS 1-domain；10 tokens，greedy 3 步 | step 0 最大绝对差 0.25 < margin 1.625，argmax 一致（576）；step 1 margin 0.125 小于跨后端差 0.46875 出现近并列翻转，`all_argmax_equal=false` | `reports/003-scheduler-v1-smoke/summary.md`（`85873f2`） | 实测 |
| 004 G3 CP=1 单域 prefill（C-03） | 2 域部署下 CP=1 落 domain 0（Mac MPS）vs 单机 golden；10 tokens | 最大绝对差 0.0、argmax=576、margin 1.625、noise/margin=0 | `reports/004-cp1-smoke/summary.md`（`3f2b5cd`） | 实测 |
| 004 超容量拒绝（C-20） | CP=1：200000-token 请求；adaptive：250000-token 请求 | CP=1 入队探测即拒（无 worker 命令、`groups_rejected=1`）；adaptive 双路径不可容亦拒（HTTP 200 + error 文案） | `reports/004-cp1-smoke/summary.md`（`3f2b5cd`） | 实测 |

逐条说明与边界：

1. **m0.3（C-01）**：Mac MPS（8192 MB 上报）与 laptop RTX 4060 CUDA（6633 MB 上报）经 coordinator 跑通两域 ring 推理；扣除 1536 MiB reserve 后 tickets 为 `[6656, 5097]` MiB。边界：仅最小可运行性（1 请求 / 256 prompt tokens / 3 decode），不是性能或指标结果；未产出 `bench-event-v1`；无 raw。首次 4096-token 尝试因 Tailscale 中继路径约 0.1–0.2 MB/s 过慢而中止并归档，非正确性失败。
2. **003 G1（C-02）**：两域 ring 与单机 Mac MPS golden（同 prompt、greedy）逐步比较 logits。step 0（prefill 末 token）最大绝对差 0.25 小于 golden top1-top2 margin 1.625，argmax 均为 576；step 1 golden margin 仅 0.125，小于跨后端数值差 0.46875，属近并列翻转（golden 选 15678，两域选 5562）；step 2 的差异来自自回归输入已不同。边界：单 prompt、greedy、3 步；非 bitwise gate；跨后端（MPS vs CUDA bf16）数值噪声预期。
3. **004 G3（C-03）**：CP=1 单域（Mac MPS，device / 几何 / 前向路径与 golden 相同）执行 prefill，与单机 golden 逐元素一致：最大绝对差 0.0、argmax=576、margin 1.625、noise/margin=0，相比 003 G1 两域 ring step 0 的 0.25 数值一致性更高。边界：单 prompt（10 tokens）、greedy、仅 prefill step 0、同 Mac MPS 后端；非全局 bitwise gate（跨后端 CPU/CUDA 及 decode step 未比较）。
4. **004 超容量拒绝（C-20）**：CP=1 模式下 200000-token 请求的 KV 需求 2457612288 B 加 workspace 6291456000 B 超过单域容量 8589934592 B，入队探测即拒（无 worker 命令、`groups_rejected=1`）；adaptive 模式下 250000-token 请求在 CP=1 与 ring 双路径均不可容（domain 0 required_kv_bytes=2407523840、workspace_bytes=6291456000、capacity_bytes=8589934592），返回 HTTP 200 + error 文案并计数。边界：reserve=6000 仅为在 axum 2 MiB body 上限内触发边界（200k body 0.90 MB、250k body 1.13 MB），生产默认 1536 MiB 未改；adaptive 的 200k ring 回退仅有模型级单测证据（本物理冒烟未触发）。

### 3.7.3 小结

E1 的实测证据链呈现清晰梯度：m0.3 证明两域 ring 的最小可运行性；G1 表明跨后端两域 ring 在 prefill 末 token 上落入噪声预期范围但 greedy decode 在近并列处可翻转，因此不被当作 bitwise gate；G3 表明 CP=1 单域 prefill 与同后端 golden 逐元素一致；超容量拒绝则验证了 fail-closed 边界。跨厂商四后端的归档证据提供了「精确 CP 可跨异构栈承载」的可行性背景，但本文不把它当作当前 commit 的实测性能或显存占用结论。
