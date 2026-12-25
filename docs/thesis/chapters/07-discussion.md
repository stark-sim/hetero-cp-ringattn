# 第 7 章 讨论与有效性威胁

## 7.1 主要发现

### 7.1.1 何时 CP 值得：带宽是第一个门槛

E4（`reports/006-e4-overhead-bandwidth/summary.md`，commit `7dd8ee0`，measured + model-level）把 ring 的开销拆到「链路 vs 算力」：在 005 ring 臂全部 worker-request 中，`avg recv` 主导，compute 仅占 0.13%–0.66%（share 0.001267–0.006592，recv−compute 150.705–788.438 ms），而 GQA 展开把 512 B/token/层 的 KV 放大 7× 到 3584 B/token/层（8/8 `expanded_matches=True`）。以实测 (bytes, recv_ms) 点做过原点最小二乘标定得到有效带宽 145.438 kB/s（n=186；aggregate 147.661、median 148.6）。

据此得到的判据是：**只有当链路有效带宽高于 crossover 时，两域 ring prefill 才可能快于单域 CP=1**。实测 crossover 为展开 1187.574–4875.811 kB/s、紧凑 wire 169.653–696.544 kB/s，而当前跨机 Tailscale 中继仅 0.1–0.2 MB/s（145.438 kB/s），低于全部下界——这解释了 E2 中 ring 的 window 是 cp1 的 18.6×、adaptive 的 22.0×（`reports/005-e2-dispatch-comparison/summary.md`，commit `9e37128`）。E7 仿真（`reports/010-e7-simulator/summary.md`，commit `966288e`，simulator）把这一判据扫成曲线：bandwidth 从 50 到 50000 kB/s，ring/cp1 的 TTFT p50 比值从 1876123.3× 降到 372.8×，外推 parity 约需 18642105 kB/s（模型级外推，非实测）。同一维度上 cp1 与 adaptive 不随带宽变化——CP=1 没有跨域 KV 传输，这正是「何时更慢」的机制解释。

### 7.1.2 容量墙与真实绑定约束

E3（`reports/008-e3-capacity-scan/summary.md`，commit `58896cc`，model-level + measured）给出「准入账本能算出多大上下文」：CP=1 ceiling 567,977 tokens、ring 均分 848,041（1.4931×）、ring capacity-aware 991,998（1.7465×）、动态握手重算 1.7589×；账本核对 27/27 与实现一致；物理探针 7 档（512–32,768）全部通过（prefill 5183.0 → 358898.0 ms）。但三类墙的排序是：**准入账本墙（~567,977 / ~991,998）≫ 模型上下文墙（131072）≫ 物理可达墙（32,768）**。对 Qwen2-0.5B 而言，真实绑定约束是模型的 `max_position_embeddings = 131072`，而不是准入账本——`beyond_model_context=true` 只是账本结论。E7 的 `fits=true`（单域预算 20870 MiB 可容 ~1,780,906 tokens，余量 217.2×）与 adaptive ≡ cp1（22/22）是同一事实的另一面：**在小模型、大显存配置下容量墙不生效，不能把「账本不拒绝」误读为「CP 必须」**。这也意味着 E3 的 ceilings 在更大模型（更大 bptpl）下才会成为第一约束。

### 7.1.3 异构协作的收益区间与条件

E5（`reports/009-e5-homogeneous-baseline/summary.md`，commit `6ed481b`，measured）的审计证明四类后端中有 3/4 可 restored（MPS + CUDA（white 4439 ms / laptop 3908 ms）+ HIP（pearl 6963 ms）），且最强单域同构基线（white RTX 4090）在同 trace 上给出 goodput 1.9259/s、TTFT p50 24.50 ms、TPOT p50 13.00 ms、window 2077 ms、容量 22406/20870 MiB。对照 E2 三臂（同负载、同模型、同精度但拓扑不同）可以描述性并列：单张 4090（1.9259/s）> 跨机 adaptive 0.8755 > 跨机 cp1 0.5549 > 跨机 ring 0.0199。**异构协作的收益条件是「链路带宽足够 + 单域容量不足」**：当单域显存放不下长上下文、且跨机链路不成为主导时，ring 才把「不可行」变成「可行」（E3/E4 的 crossover 论证）；反之，若单域可容，就应优先 CP=1（同域无 ring 传输），这正是 adaptive 的「短请求 CP=1、长请求超单域时 ring 回退」的设计依据（004 G3 与 004 adaptive 模型级单测）。本章不把这些并列解释为「同构优于异构」的因果结论——硬件与拓扑同时不同。

### 7.1.4 解耦 + 异构 rollout 池的吞吐 / 利用率 / 陈旧度权衡

E6（`reports/007-rl-scheduling/summary.md`，commit `04837ce`，measured；单 seed n=1）给出三角权衡的直接观测：同机同卡串行 A 的 samples/s 最高（13.7894）但 learner 利用率最低（0.0136，等价于 learner 绝大部分时间空等 rollout）；单 lane 解耦 B 把利用率提到 0.4338，但 ssh 往返让 samples/s 掉到 0.7603、window 涨到 1346904 ms；两 lane 异构 C 同时用 laptop CUDA + local-mac MPS（MLX），利用率 0.979、samples/s 1.773、window 550465 ms，代价是引入了 staleness（mean 1.6721、max 2）与 48 条 lag 3 丢弃（样本守恒 976 + 48 == 1024）。三臂 eval 均从 0.21875 走到 0.8125（26/32，Δ +0.59375），说明在此任务规模下调度选择没有破坏学习结果，但三臂多因素并列（共置与否、设备、lane 数、lease 粒度同时变化），只能作描述性对照，且手写 LoRA + GRPO-lite 不构成算法创新主张。

## 7.2 有效性威胁

**内部有效性（internal validity）**

- **单 seed、n=1**：E1–E6 所有实测均为单次运行，无重复、无置信区间、无统计显著性；E2 中 adaptive 与 cp1 的 goodput 差（0.875 vs 0.555）不能排除运行顺序 / 预热效应，报告明确拒绝因果归因。
- **跨设备多因素**：E5 与 E2 的并列同时改变硬件、拓扑与并发结构；E6 三臂多因素；任何「A 比 B 好」的陈述都只是描述性。
- **动态容量抖动**：laptop 握手容量随空闲显存漂移（6325–6505 MiB，004/005/008/009 各有不同值），影响可容性与并发配对；E3 用动态握手重算列覆盖（1.7589×），但未重跑物理探针。
- **运行顺序与预热**：005 三臂依次运行（15:54:59–15:57:49），第一臂可能承担更多冷启动；E7 验证误差中 adaptive 的 TTFT p99 149.16% 的偏差即部分源于未建模的串行与冷启动。

**外部有效性（external validity）**

- **单一模型**：全部物理实验只用 Qwen2-0.5B（24 层、2 kv_heads、head_dim 64）；Qwen2.5-1.5B 在 E6 审计中全主机 `not_available`；30k / 200k 结论为模型级，7B 仅出现在 003 G2 单测与归档边界。
- **硬件覆盖有限**：3/4 后端 restored；sd-1 / sd-2（ssh_timeout）与 a100-4x（ssh_auth）阻塞，同构多卡 TP 未做；NPU 无主机仅归档；pearl HIP 仅 smoke 审计未参跑 E2/E6。
- **链路特异性**：跨机链路是 Tailscale 中继（0.1–0.2 MB/s），远低于数据中心 RDMA/NVLink 量级；E4 crossover 与 E7 带宽 sweep 已把结论参数化到「带宽阈值」而非绑定到当前链路。

**构念有效性（construct validity）**

- **TTFT 口径**：`bench-event-v1` 实测映射中 `arrival` 取 coordinator 入队时刻（`enqueued_elapsed_ms`），故 TTFT 是「入队 → 首 token」，入队前 HTTP/驱动等待不计；`first_token` 取 `prefill_accepted_elapsed_ms` 而非 `first_token_elapsed_ms`（后者在首个 decode step 返回后打点）。这两点都在 005 与 `docs/METRICS.md` 中显式声明（C-18 边界）。
- **short 请求无 SLO 计 met**：`bench-metrics-v0` 的 fail-closed 语义下，未提供阈值的维度不约束，short 请求 finished 即计入 `slo_met`，因此 E2 的 goodput 分子含 2 条 short；这不是「性能达标」的强含义，只是口径约定。
- **仿真与实测的构念差异**：E7 的 `simulator` 输出与 measured 分开标注；`self_consistency=true` 指同源自洽，不是样本外预测精度；`beyond_model_context=true` 指账本可容，不是模型可处理。
- **容量模型的构念**：E3 的 ceilings 是「按冻结 decode 账本的最大可容 tokens」的模型推导（`bptpl 512` → `12288 B/token`、`reserve 1536`），不是实测最大长度；账本并发非实现并发。

**可复现性（reproducibility）**

- **raw 不入库**：`reports/**/raw/` 被 gitignore，入库的是 `summary.md` 与 `cmd.txt`；E7 离线复跑依赖本地 raw（005/006/009），缺失时对应节写 `skipped`（fail-closed），这限制了他人在无 raw 机器上的重算范围。
- **E6 的 ssh + base64**：rollout 走 ssh 而非 HCP 数据面（零 Rust 改动），adapter 通过 base64 传输；这使 E6 的 `busy_ms` 口径与 HCP 数据面不同（B/C 含 ssh 往返），也是与推理主线的边界。
- **trace 时间语义**：`group_formed_elapsed_ms` 在阻塞 prefill 前捕获、`prefill_accepted_elapsed_ms` 在 prefill 后，故前者小于后者；003 与 005 都已声明，复算时不能颠倒。
- **脚本依赖环境**：E5/E6 的真机 phase 需要 RUN_REMOTE=1 与对应主机可达；`scripts/reproduce_thesis.sh`（附录 A）把「可离线验证」与「需要真机的实验」分离开，blocked 状态不伪装为通过。

## 7.3 诚实边界汇总表

| 实验（报告） | 一句边界 |
|---|---|
| E0 / `reports/m0.3-two-domain-smoke/summary.md` | 仅最小可运行性（1 请求 / 256 prompt tokens / 3 decode），非性能；未产出 bench-event-v1；无 raw |
| E1 / `reports/003-scheduler-v1-smoke/summary.md` | 单 prompt、greedy、3 步；G1 非 bitwise gate（step1 近并列翻转）；laptop 容量动态；reserve 5600 仅为触发拒绝 |
| E1 / `reports/004-cp1-smoke/summary.md` | 单次 n=1；reserve 6000 仅为在 2 MiB body 上限内触发 200k 拒绝；跨 Tailscale 慢链路；自适应 ring 回退仅模型级单测 |
| E2 / `reports/005-e2-dispatch-comparison/summary.md` | 单 trace 4 请求单次 n=1 无显著性；两域 ring ≡ 固定 CP=2；adaptive ≡ cp1 结构一致，不能宣称 adaptive 更快；short 无 SLO 计 met |
| E3 / `reports/008-e3-capacity-scan/summary.md` | ceilings 为模型级（非物理 30k+）；0.5B 绑定约束是上下文 131072 而非准入；探针最高 32,768、两域 CP=1 单次顺序；账本并发非实现并发 |
| E4 / `reports/006-e4-overhead-bandwidth/summary.md` | crossover 与带宽扫描是标定后的线性模型扫描，非物理限速注入；紧凑 wire 未实施；仅 1 次 ring run；decode 字节为模型推导 |
| E5 / `reports/009-e5-homogeneous-baseline/summary.md` | 与 E2 仅同负载描述性并列（硬件 / 拓扑不同，非因果）；n=1；同构多卡 blocked；3/4 后端 restored；NPU 归档 |
| E6 / `reports/007-rl-scheduling/summary.md` | 单 seed n=1、单 0.5B、16 步、一个 learner，无显著性；三臂多因素并列非因果；不宣称 RL 算法创新；1.5B not_available；rollout 走 ssh 非 HCP 数据面 |
| E7 / `reports/010-e7-simulator/summary.md` | simulator 非实测；未调参硬拟合、single_4090 同源自洽非样本外；未建模 coordinator 串行 / 容量抖动；单确定性 trace；容量墙不生效（adaptive ≡ cp1 ≠ CP 必须） |
| 审计（009 / 007） | 3/4 后端 restored（NPU archived、sd-1/sd-2 ssh_timeout、a100-4x ssh_auth 不重试）；E6 4/4 主机 restored 但 pearl 未参跑 |

## 7.4 设计启示与「不能宣称」清单

**设计启示**

1. **把限制写进协议与账本，而不是靠约定**：容量不足在入队前探测即拒（fail-closed），超容量请求不占队列、不产生 worker 命令，拒绝原因带具体字节数（`required_kv_bytes` / `workspace_bytes` / `capacity_bytes`）；`beyond_model_context`、`no_local_raw`、`blocked:<reason>` 都是显式字段或显式状态，而不是「悄悄返回 0」。
2. **可观测性先于优化**：`bench-event-v1` / `bench-metrics-v0` 先定字段口径，再跑 E1–E7；实测事件映射只用 trace 已有字段，缺字段一律 `n/a` / `null` 不伪造；E4 的 `[ring_attention]` 逐层日志与 27 条账本核对证明「观测 → 复算」的闭环。
3. **实测与仿真分离、标定与验证分离**：E7 的 simulator 独立标注 `data_source=simulator:e7-discrete-event`，校准与验证误差（43.05%–161.22%）如实报告不调参硬拟合；`single_4090` 标 `self_consistency=true`。实测、模型级、仿真、归档四级不混写。
4. **CP=1 是调度优化的默认落点**：在两域下 adaptive 与 cp1 结构一致（4/4 CP=1、0 行 `[ring_attention]`），收益来自「同域并发」而非「跨域传输」；ring 的价值条件（带宽高于 crossover、单域容量不足）由 E4/E3 定量给出。调度器的设计重点因此是把正确的请求放到正确的域（capacity-weighted placement），而不是默认做更多 ring。
5. **单 seed 的「可观测差异」也要有口径**：E6 的 staleness 直方图与样本守恒（976 + 48 == 1024）说明「丢弃」与「迟到」可被计数并解释（FIFO 旧版本租约 lag 3），这比只报一个吞吐数字更能支撑结论的边界。

**「不能宣称」清单**（与第 5.5 节一致，逐条对应实验报告）

- 不宣称本系统替代同构集群：E5 显示单张 RTX 4090 同负载 goodput 1.9259/s，远超当前慢链路下的跨机两域。
- 不宣称 200k / 1M 超长上下文已物理交付：200k 仅到模型级单测（004 adaptive `(Admissible, Ring)`），物理探针最高 32,768；`beyond_model_context=true` 只表示账本可容。
- 不宣称 adaptive 在 E2 中更快：0.875 vs 0.555 来自运行顺序 / 并发配对 / 容量抖动，结构决策与 cp1 完全一致。
- 不宣称 RL 算法创新：手写 torch LoRA + GRPO-lite，仅验证版本—租约—staleness—配额原语；单 seed n=1，三臂多因素。
- 不把 `single_4090` 的 `self_consistency=true` 当作样本外精度；不把仿真（simulator）写成实测。
- 不把「容量墙不生效（adaptive ≡ cp1，`fits=true`）」写成「CP 必须」或「ring 永远不必要」。
- 不把 005 的「adaptive goodput 0.875」与 009 的「single 1.9259」等并列写成因果；跨臂差异只作描述性并列。
- 不宣称 G1 逐 token argmax 一致（`all_argmax_equal=false`，step1 近并列翻转），也不把 G3 的单几步一致外推为全局 bitwise 等价。
