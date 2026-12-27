# 论文大纲（011-thesis-repro / FR-1101）

状态：终稿化稿（2026-12-26，012-thesis-finalize）；配套 `docs/thesis/claims.md`（主张台账）、`docs/thesis/references.md`（`[n]` 文献表）、`docs/thesis/figures/`（图 6-1..6-10 数据 JSON 与 SVG）、`docs/thesis/chapters/`（章节）、`docs/specs/011-thesis-repro/` 与 `docs/specs/012-thesis-finalize/`（规格）。

## 0. 题名与定位

- 题目（暂定）：**《异构加速器生态的上下文并行推理与调度系统》**
- 英文（暂定）：*Heterogeneous Context-Parallel Inference and Scheduling for Heterogeneous Accelerator Ecosystems*
- 一句话：面向显存不齐、后端不同的加速器资源池，把「跨后端精确上下文并行（HCP）推理」与「请求级 / RL 任务级调度」统一在同一资源抽象与同一可复现实验口径下。
- 关键词：异构计算；上下文并行；KV Cache；调度系统；强化学习；可复现实验
- 边界声明：本文不主张替代同构集群；不宣称 200k/1M 超长上下文已物理交付；RL 部分定位为「调度系统的第三类负载验证」，不是 RL 算法创新。

## 1. 摘要 / Abstract 要点

中文摘要（约 400 字）四段式：
1. 问题：异构加速器（NPU / CUDA / ROCm-HIP / MPS）显存容量不等、后端执行栈不同，现有推理系统把异构性限制在请求路由 / 模型放置等粗粒度边界，无法让不同设备共同持有同一请求的 KV context；同时混合负载（短请求 + 长请求）与 RL rollout/learner 分工对调度提出新要求。
2. 方法：提出 HCP（异构上下文并行）统一生命周期（prefill / decode / continuation），以「位置索引逻辑 KV + capacity-weighted 所有权 + 自驱动 decode 环」仅依赖邻居 P2P 通信完成精确 CP；在此基础上构建异构生态调度系统——抽象 worker 资源池、双重准入（P + D 账本）、请求池 CP=1、弹性 CP 组、可替换策略接口、fail-closed 与 RL 角色调度（adapter 版本 / 租约 / staleness 上限）；并配离散事件仿真器与统一事件/指标口径（bench-event-v1 / METRICS §1–§13）。
3. 结果：E1 正确性 gate 与 fail-closed、E2 两域三臂调度对照、E3 容量边界（CP=1 567,977 vs ring capacity-aware 991,998 tokens，账本 27/27 一致，物理探针 7/7 档至 32,768）、E4 开销分解与带宽标定（145.438 kB/s、GQA wire 7×）、E5 最强单域同构基线（RTX 4090 goodput 1.9259/s）、E6 RL 三组对照（三臂 eval 0.21875→0.8125）、E7 五维仿真 sweep（66 点）。
4. 边界：单 seed n=1 无统计显著性；三臂多因素并列非因果；1.5B 未覆盖；rollout 走 ssh 非 HCP 数据面；仿真为模型级。

Abstract（英文）：按同结构翻译，写作章节定稿时补齐。

## 2. 章节结构与字数预算

| 章 | 文件 | 标题 | 预算（字） |
|---|---|---|---|
| 摘要 | `chapters/00-abstract.md` | 摘要 / Abstract | ~800 |
| 1 | `chapters/01-introduction.md` | 绪论 | ~2500 |
| 2 | `chapters/02-related-work.md` | 相关工作 | ~2500 |
| 3 | `chapters/03-hcp-model.md` | 异构上下文并行（HCP）模型与正确性 | ~3500 |
| 4 | `chapters/04-scheduling-design.md` | 异构生态调度系统设计 | ~4000 |
| 5 | `chapters/05-implementation-method.md` | 实现与实验方法 | ~3000 |
| 6 | `chapters/06-evaluation.md` | 实验评测（E1–E7） | ~4500 |
| 7 | `chapters/07-discussion.md` | 讨论与有效性威胁 | ~2000 |
| 8 | `chapters/08-conclusion.md` | 结论与展望 | ~1200 |
| 附录 A | `chapters/appendix-a-repro.md` | 复现包 | ~800 |
| 附录 B | `chapters/appendix-b-glossary.md` | 术语表 | ~600 |

写作约定：数字只引用既有报告（`reports/<id>/summary.md`）与 `docs/METRICS.md`，并与 `docs/thesis/claims.md` 一致；实测 / 仿真 / 模型级 / 归档四级来源在表注中标明；外部文献用 `[n]` 编号引用，对应 `docs/thesis/references.md`；不改 `docs/paper/` 历史草稿。

### 第 1 章 绪论（`chapters/01-introduction.md`）

1.1 研究背景：异构加速器生态（NPU / CUDA / ROCm-HIP / MPS）；自回归 Transformer 的持久 KV 状态随上下文增长；同构并行与同构集合通信假设的局限。
1.2 问题与挑战：显存容量不齐；后端执行栈不同（无统一 collective）；混合负载（短请求低延迟 + 长请求可接纳/拒绝）；RL 负载的 rollout / learner 角色分离与陈旧度控制。
1.3 本文工作与贡献：（a）HCP 统一生命周期与正确性论证（引理 1–4 + G0 fail-closed）；（b）异构生态调度系统（抽象 worker 资源池、双重准入、请求池 CP=1、弹性 CP 组、可替换策略、fail-closed）；（c）RL 第三类负载的角色调度原型（版本 / 租约 / staleness / 配额）；（d）E1–E7 实测 / 仿真证据与一条命令复现包。
1.4 论文组织。

要点：贡献与 000 spec FR-1..FR-9 对应；不把「模型级」当「实测」；不宣称超长上下文已交付。
引用资产：`docs/specs/000-thesis-program/spec.md`、`docs/HETERO_FEASIBILITY_EVIDENCE.md`、`docs/specs/000-thesis-program/plan.md`。

### 第 2 章 相关工作（`chapters/02-related-work.md`）

2.1 上下文并行与序列并行（Ring Attention 等；编号引用）。
2.2 异构分布式推理与 P/D 分离、offload（编号引用）。
2.3 LLM 推理系统与请求级调度（连续批处理 / 分页 KV / 调度策略；编号引用）。
2.4 解耦 RL 训练系统、异步 off-policy 与 staleness 控制（含 LoRA / GRPO 等算法背景；编号引用）。
2.5 定位差异：已有工作多在同构集群或粗粒度异构边界内；本文将「跨后端精确 CP」与「请求级 / RL 角色调度」放在同一资源抽象与统一评测口径下，并给出 fail-closed 与可复现协议。

要点：文献用 `[n]` 编号引用（`docs/thesis/references.md`），不编造卷期页码；以「问题—方法—边界」三列对比表收束。
引用资产：`docs/paper/HCP_METHOD_DRAFT_ZH.md` §1（问题定位）、`docs/HLPP_VS_HCP.md`（如引用需核）。

### 第 3 章 异构上下文并行（HCP）模型与正确性（`chapters/03-hcp-model.md`）

3.1 系统模型：worker 集合与环拓扑；按位置索引的逻辑 KV context；capacity-weighted 所有权。
3.2 统一生命周期：初始 prefill → 自回归 decode → continuation prefill（mixed-history KV）。
3.3 capacity-weighted ring prefill：本地序列计算 + KV 环传 + online softmax。
3.4 自驱动 decode 环：layer packet 与 exact-once 状态机、layer/token 角色递推。
3.5 正确性论证：引理 1 所有权完备性、引理 2 分块 attention 等价性、引理 3 decode exact-once、引理 4 Transformer continuation；G0 fail-closed（001）。
3.6 显存、通信与计算复杂度：持久显存 / prefill 通信 / decode 通信 / 时延模型（引向 E3 / E4）。
3.7 正确性 gate 与 E1 记录：m0.3 两域最小复现（256 tokens / 3 decode）、003 G1 两域 ring（prefill max|Δ|=0.25）、004 G3 CP=1（max|Δ|=0.0）、超容量拒绝（200k）。

要点：所有数值与 claims C-01 / C-02 / C-03 / C-20 一致；明确「单 prompt、greedy、prefill step 0」边界。
引用资产：`docs/paper/HCP_METHOD_DRAFT_ZH.md` §2–§9、`reports/m0.3-two-domain-smoke/summary.md`、`reports/003-scheduler-v1-smoke/summary.md`、`reports/004-cp1-smoke/summary.md`。

### 第 4 章 异构生态调度系统设计（`chapters/04-scheduling-design.md`）

4.1 设计目标与架构总览：控制面（Rust coordinator：队列 / 准入 / 组生命周期 / 策略 / trace）与数据面（Python worker SDK / QUIC；CP=1 单域与 ring 组）；抽象 worker 资源池；三类负载（短请求、长请求、RL）。
4.2 资源抽象与双重准入：capacity 几何（bptpl 512 B/token/层 → 12288 B/token、reserve 1536 MiB）；P 侧 workspace + KV 与 D 侧 KV 双账本；capacity-aware 分片（最大余数）；实测校准与 ceilings（引向 E3）。
4.3 请求池 CP=1 与弹性 CP 组：CP=1 单域数据面（域互斥、多域并发、无 ring 传输）；弹性组临时建立 / 完成释放；adaptive 的「短请求 CP=1、长请求超单域时 ring 回退、双路径不可容则拒绝」。
4.4 调度策略接口：`SchedulingPolicy` 与 fcfs / capacity-greedy / slo-aware 语义；策略可切换、可对照（引向 E2 / E7）。
4.5 fail-closed 与资源释放：G0 五项 P1 修复；错误路径释放 worker 上下文与 KV；拒绝协议（HTTP 200 + error 文本 + rejected 计数）。
4.6 RL 角色调度扩展：adapter 版本 `v{n}` + manifest sha256；lease（grant/release，版本切换只在新 lease 生效）；样本队列 samples.jsonl；`lag = consume_version − policy_version ≤ max_staleness` 过滤与 `sample_discard_stale`；角色配额；`rl-event-v0` 8 类事件与重放校验。
4.7 离散事件仿真器：从实测 raw 校准（profiles / ring / capacity）；事件引擎（heapq）与策略语义同构；`data_source=simulator:e7-discrete-event` 分级。

要点：与 000 spec FR-1..FR-9 逐条对应；「调度器只管角色配额与版本租约，不改 HCP 核心协议」。
引用资产：`reports/003-scheduler-v1-smoke/summary.md`、`reports/004-cp1-smoke/summary.md`、`reports/005-e2-dispatch-comparison/summary.md`、`reports/007-rl-scheduling/summary.md`、`reports/008-e3-capacity-scan/summary.md`、`reports/010-e7-simulator/summary.md`、`docs/specs/003-scheduler-v1/spec.md`、`docs/specs/007-rl-scheduling/spec.md`、`docs/specs/010-e7-simulator/spec.md`。

### 第 5 章 实现与实验方法（`chapters/05-implementation-method.md`）

5.1 实现栈与代码结构：`rust/src/distributed/{coordinator,scheduler,policy}.rs`、`python/hcp_worker_sdk/`、`experiments/bench/`、`sim/`、`rl/`、`thesis/`；各规格零 Rust 改动实验阶段（005–010）。
5.2 事件与指标口径：`bench-event-v1` / `bench-metrics-v0`；`docs/METRICS.md` §1–§13 字段契约（gc、staleness、reward、SLO 计法）；缺字段 null / n/a。
5.3 实验矩阵与可复现协议：E1–E7 对照臂与观测量（000 plan 实验矩阵）；每报告 summary.md + cmd.txt 入库、raw 不入库；`data_source` 四级（measured / simulator / model-level / archive）；一键脚本 `PHASE=all`；复现入口 `scripts/reproduce_thesis.sh`（MODE=verify|experiments）。
5.4 硬件与拓扑：四后端（NPU 归档、CUDA white 4090 / laptop 4060、HIP pearl gfx1200、MPS local-mac）；可达性审计（3/4 restored，smoke 4439/3908/6963 ms）；动态握手容量与 reserve。
5.5 诚实边界约定：不估算、不插值、不伪造；单 seed n=1 的表述规范；仿真与实测分离命名。

要点：口径先于实验；所有观测可回放（事件流 / trace / sha256）。
引用资产：`docs/METRICS.md`、`reports/009-e5-homogeneous-baseline/summary.md`、`reports/010-e7-simulator/summary.md`、`docs/specs/002-bench-harness-v0/spec.md`、`docs/specs/001-g0-fail-closed/spec.md`。

### 第 6 章 实验评测（E1–E7）（`chapters/06-evaluation.md`）

6.1 E1 正确性与 fail-closed：m0.3 两域最小复现；003 G1；004 G3（max|Δ|=0.0）；超容量 200k 拒绝。
6.2 E2 调度策略对照：005 三臂同 trace（goodput / TTFT / window；adaptive≡cp1 结构一致）。
6.3 E3 容量边界：008 准入 ceilings（567,977 / 848,041 / 991,998）、动态握手（1.7589×）、账本 27/27、探针 512..32,768。
6.4 E4 开销分解与带宽敏感：006 GQA wire 7×（3584 B）、有效带宽 145.438 kB/s、crossover、recv/compute 分布。
6.5 E5 同构基线：009 审计 + white 4090（goodput 1.9259/s、TTFT p50 24.50 ms）+ 描述性并列。
6.6 E6 RL 调度：007 三臂 A/B/C（samples/s、util、staleness hist、eval 0.21875→0.8125）。
6.7 E7 离散事件仿真：010 校准 / 2 节点验证误差 / 五维 sweep（66 点）+ policy 表。
6.8 结果综合与验收对照：000 spec §5 五条验收 → 证据；三条主结论与各自边界。

要点：每节「设置 → 结果表 → 边界」；数值必须与 claims 台账一致；模型级与实测分开成像/成表；图 6-1..6-10（`docs/thesis/figures/`，数据源逐字取自 summary、`python3 -m thesis.cli figures --check` 防漂移）。
引用资产：`reports/003-scheduler-v1-smoke/summary.md`、`reports/004-cp1-smoke/summary.md`、`reports/005-e2-dispatch-comparison/summary.md`、`reports/006-e4-overhead-bandwidth/summary.md`、`reports/007-rl-scheduling/summary.md`、`reports/008-e3-capacity-scan/summary.md`、`reports/009-e5-homogeneous-baseline/summary.md`、`reports/010-e7-simulator/summary.md`、`reports/m0.3-two-domain-smoke/summary.md`。

### 第 7 章 讨论与有效性威胁（`chapters/07-discussion.md`）

7.1 主要发现：何时 CP 值得（带宽阈值 / crossover）；容量墙与「绑定约束是上下文 131072」；异构协作的收益区间与条件；解耦 + 异构 rollout 池的吞吐/利用率/陈旧度权衡。
7.2 有效性威胁：内部（单 seed n=1、跨设备多因素非因果、动态容量抖动、运行顺序与预热）；外部（0.5B 单一模型、硬件覆盖有限、NPU 归档）；构念（TTFT 取 coordinator 入队→首 token、short 无 SLO 计 met）；可复现（raw 不入库、ssh base64 非 HCP 数据面）。
7.3 诚实边界汇总表：各实验一句边界。
7.4 设计启示：把限制写进协议 / 账本；可观测性先于优化；实测-仿真分离与 fail-closed 默认；「不能宣称」清单。

要点：引用各报告 §诚实边界；不把描述性并列写成因果。
引用资产：`reports/006-e4-overhead-bandwidth/summary.md`、`reports/008-e3-capacity-scan/summary.md`、`reports/010-e7-simulator/summary.md`、`reports/007-rl-scheduling/summary.md`、`reports/005-e2-dispatch-comparison/summary.md`。

### 第 8 章 结论与展望（`chapters/08-conclusion.md`）

8.1 结论：HCP + 异构生态调度的设计与证据；三类负载统一调度的可行性边界。
8.2 局限与展望：Qwen2.5-1.5B / 更大模型；多种子与置信区间；抢占 / 优先级 / 分页；compact GQA wire 实施；物理限速注入；多集群与跨域。

要点：结论只复述已验证内容；展望不复述为已做。
引用资产：全文。

### 附录 A 复现包（`chapters/appendix-a-repro.md`）

- 一条命令：`bash scripts/reproduce_thesis.sh`（`MODE=verify` 离线：manifest 校验 + thesis 一致性（7 条规则）+ figures 校验 + 单测 + 语法；`MODE=experiments`：`RUN_REMOTE=1` 才触真机，E7 离线可跑）；
- 清单：`reports/REPRO_MANIFEST.md` + `reports/repro_manifest.json`（9 规范报告：实验号 / commit / SHA-256 / data_source / 重跑命令）；
- 测试基线：bench 166 / sim 168 / rl 99 / thesis 57（consistency 7 条规则正反 / manifest / figures）；零 Rust 改动。
引用资产：`reports/REPRO_MANIFEST.md`、`scripts/reproduce_thesis.sh`、`thesis/cli.py`。

### 附录 B 术语表（`chapters/appendix-b-glossary.md`）

HCP、CP（CP=1 / CP=2 / ring）、弹性 CP 组、capacity-weighted、P/D、TTFT / TPOT / SLO、goodput、staleness / lag、lease、adapter 版本、LoRA、GRPO-lite、`bench-event-v1`、`rl-event-v0`、`data_source` 分级、reserve / tickets、ceilings 等。

## 3. 验收项 → 章节映射（000 spec §5）

| 验收项（000 spec §5） | 对应内容 | 章节 |
|---|---|---|
| 正确性 | HCP 语义一致 + fail-closed | 第 3 章、第 6.1 节 |
| 调度 | 混合负载策略对照 | 第 4.3–4.4 节、第 6.2 节 |
| 边界 | 容量 / 开销 / 带宽 / 同构基线 / 仿真 | 第 3.6 节、第 4.2 节、第 6.3–6.5、6.7 节 |
| RL（若做） | 解耦 rollout/learner 调度 | 第 4.6 节、第 6.6 节 |
| 可复现 | 一条命令 + 清单 | 第 5.3 节、附录 A |

（claim 级映射见 `docs/thesis/claims.md` §2。）
