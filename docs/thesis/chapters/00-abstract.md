# 摘要 / Abstract

**题目（暂定）**：异构加速器生态的上下文并行推理与调度系统

**英文题目（暂定）**：*Heterogeneous Context-Parallel Inference and Scheduling for Heterogeneous Accelerator Ecosystems*

**关键词**：异构计算；上下文并行；KV Cache；调度系统；强化学习；可复现实验

## 中文摘要

异构加速器生态（NPU、CUDA、ROCm-HIP、MPS 等）同时存在显存容量不等与执行栈不同两个约束。现有分布式推理系统通常把异构性限制在请求路由、模型放置或 prefill/decode 分离等粗粒度边界，无法让不同设备仅靠邻居通信共同持有同一请求的 KV 上下文；同时，混合负载（短请求与长请求并存）与强化学习 rollout/learner 分工对调度提出新的要求。

本文提出 HCP（异构上下文并行）统一生命周期模型——初始 prefill、自回归 decode 与 continuation prefill 共享同一按位置索引的逻辑 KV context，以 capacity-weighted 所有权、online-softmax 环传与自驱动 decode 环仅依赖邻居 P2P send/recv 完成精确上下文并行，并给出所有权完备性、分块 attention 等价性、decode exact-once 与 Transformer continuation 四条引理。在此基础上构建异构生态调度系统：抽象 worker 资源池、P 侧与 D 侧双重准入账本、请求池 CP=1、弹性 CP 组、可替换策略接口（fcfs / capacity-greedy / slo-aware）、fail-closed 资源释放，以及面向第三类负载的 RL 角色调度（adapter 版本、租约、staleness 上限与角色配额）；并配以统一事件/指标口径（`bench-event-v1`）与经实测参数校准的离散事件仿真器。

本文在 Qwen2-0.5B 与四类后端资源池上给出 E0–E7 证据链（实测、模型级与仿真分级标注）。正确性与拒绝路径：两域 ring prefill 最大绝对差 0.25（margin 1.625）、CP=1 单域 prefill 最大绝对差 0.0、200000-token 超容量请求 fail-closed 拒绝。调度：两域三臂同 trace 的 goodput 为 0.020 / 0.555 / 0.875，窗口 100379 / 5406 / 4569 ms（ring 约为 cp1 的 18.6×、adaptive 的 22.0×）。边界：准入 ceilings 567,977 / 848,041 / 991,998 tokens（模型级），账本复算 27/27 一致，物理探针最高 32,768 tokens；GQA 展开 wire 膨胀 7×（512 → 3584 B/token/层），有效带宽标定 145.438 kB/s（模型级带宽扫描）；最强单域 RTX 4090 goodput 1.9259/s；RL 三臂 eval 0.21875→0.8125，samples/s 13.7894 / 0.7603 / 1.773；仿真五维 sweep 中 adaptive ≡ cp1（22/22）、带宽最小比值 372.8×（模型级）。

边界声明：全部对照为单 seed、单次（n=1），无统计显著性；RL 三臂为多因素并列对照而非因果结论；1.5B 未覆盖；rollout 经 ssh 而非 HCP 数据面；仿真输出为模型级；四后端跨厂商证据为归档级可行性引用。本文不主张替代同构集群，也不宣称 200k/1M 超长上下文已物理交付。

## Abstract

Heterogeneous accelerator ecosystems (NPU, CUDA, ROCm-HIP, MPS) differ both in memory capacity and in execution stack. Existing distributed inference systems confine heterogeneity to coarse-grained boundaries such as request routing, model placement, or prefill/decode disaggregation, and therefore cannot let different devices co-own the KV context of a single request. Mixed workloads (short and long requests) and the rollout/learner split of reinforcement learning (RL) further stress scheduling.

This thesis proposes a unified HCP (Heterogeneous Context Parallelism) lifecycle in which initial prefill, autoregressive decode, and continuation prefill share one position-indexed logical KV context; capacity-weighted ownership, online-softmax ring transfer, and a self-driven decode ring achieve exact context parallelism using only neighbor P2P send/recv, backed by four lemmas (ownership completeness, chunked-attention equivalence, decode exact-once, and Transformer continuation). On top of HCP we build a heterogeneous-ecosystem scheduler: an abstract worker pool, dual (P-side/D-side) admission ledgers, a CP=1 request pool, elastic CP groups, a replaceable policy interface (fcfs / capacity-greedy / slo-aware), fail-closed resource release, and RL role scheduling (adapter versions, leases, a staleness bound, and role quotas). All experiments share one event/metric contract (`bench-event-v1`) and a discrete-event simulator calibrated from measured parameters.

On Qwen2-0.5B across four backend families we report an E0–E7 evidence chain with explicit measured / model-level / simulator labels. Correctness and rejection: two-domain ring prefill shows a maximum absolute logit difference of 0.25 (margin 1.625); CP=1 single-domain prefill agrees exactly (maximum absolute difference 0.0); a 200000-token over-capacity request is rejected fail-closed. Scheduling: on one shared trace the three two-domain arms reach goodput 0.020 / 0.555 / 0.875 with windows of 100379 / 5406 / 4569 ms (ring about 18.6× and 22.0× the others). Boundaries: admission ceilings are 567,977 / 848,041 / 991,998 tokens (model-level); a Python capacity model reproduces 27/27 coordinator ledger records; the physical probe reaches 32,768 tokens; GQA-expanded wire traffic inflates KV by 7× (512 → 3584 bytes/token/layer) with a calibrated effective bandwidth of 145.438 kB/s (model-level bandwidth scan); the strongest single-domain RTX 4090 reaches goodput 1.9259/s; the three RL arms improve eval reward from 0.21875 to 0.8125 with samples/s 13.7894 / 0.7603 / 1.773; the five-axis simulator sweep yields adaptive ≡ cp1 (22/22) and a minimum bandwidth ratio of 372.8× (model-level).

Limitations: every comparison is a single seed and single run (n=1) without statistical significance; the three RL arms vary multiple factors simultaneously and are not causal; 1.5B models are not covered; rollout uses ssh rather than the HCP data plane; simulator outputs are model-level; the four-backend cross-vendor evidence is an archived feasibility reference. This work does not claim to replace homogeneous clusters, nor that 200k/1M contexts are physically delivered.
