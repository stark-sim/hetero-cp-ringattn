# 020 在线推理与 RL 真实四臂共享池

状态：completed（单 Mac 正常独立 online+本机 RL 限定范围；S20-1 四臂与 S20-2 本机恢复已复核）。015/016/018/019 与 S20-1 原始记录保持不变，不修改 Rust，不使用 ring 执行在线请求；跨机、ring 恢复、硬件故障和非空 AdamW moment 恢复不在完成范围内。

## 动机与边界

1. **问题**：018/019 已分别验证持续 AdamW、动态 rollout 和样本守恒，015 已验证独立在线执行，但尚无同一真实资源池内在线请求与 RL rollout/learner 的可审计竞争、借用和回收证据。
2. **现状不足**：仅对 RL 阶段做动态放置不能证明在线 SLO 受到保护；仅比较 wall time 不能解释设备争用、切换和有效样本；对象名称也不能证明权重、KV、adapter 或 optimizer 隔离。
3. **完成态**：真实 Qwen2-0.5B 在线实例与 RL LoRA/AdamW 实例在同一 Mac CPU/MPS 池中执行预注册的相同轨迹、seed 和训练预算；四臂逐事件 raw、隔离摘要、设备秒、SLO/合格吞吐、有效样本、更新与留出质量可由离线检查复算。
4. **现成机制**：vLLM/SGLang 的服务优先级与 RL 框架的 rollout/learner 放置提供请求边界抢占和资源租约范式，但现有项目没有可直接复用的同机 Transformers 在线 + LoRA/AdamW 四臂对照入口。
5. **本项目方案**：复用 015 的逐 token 独立 decode 与 018 的 GRPO-lite/LoRA/AdamW，在协调器中增加单写者可见状态、MPS 在线优先租约和四臂策略；不改造数值内核。
6. **必要性**：共享池研究的对照变量必须是调度，而非把同一策略改名。真实设备、事件和账本用于揭示共享变慢、SLO 违例或质量不变等负结果，不预设共享收益。

## 正常路径（本单元）

### 实例与隔离

每次运行加载独立 online、rollout actor、learner 模型实例。online 为无 adapter 的冻结 Qwen2-0.5B；actor 与 learner 各自持有独立冻结基础权重和独立 LoRA，只有 learner LoRA 参数属于唯一持续 AdamW。记录全部基础参数的对象/存储身份、`requires_grad`、流式 SHA256、参数量和运行前后一致性；允许同值，但不允许在线与 RL 共享可写基础存储。

KV cache 在每次请求或 rollout 内局部创建，登记实际 tensor id、data_ptr、device、shape、dtype、bytes 和 layer 数；活动 cache 之间 tensor identity 不得相交，结束时注销。每个在线请求保留 output ids/text，每个 RL 样本保留 completion、reward、advantage、版本和设备。adapter SHA256、optimizer 参数 identity/state/step、进程 RSS、MPS allocated/driver bytes 和终态占用均进入 raw。资源释放以活动 KV、online 队列、MPS owner/waiter、未完成样本和终态模型清理后的内存快照共同观察；RSS 不假装等于瞬时设备空闲容量。

### 四臂语义

四臂在线均为单 online 实例在 MPS 上正常独立 decode，无 CP/ring，单请求不可被 RL 中途改写。MPS 租约以一次在线请求或一个 RL 阶段/批次为边界；在线 waiter 优先于新 RL grant，已经执行的 RL 边界不被强行中止。

- `fixed`：rollout actor CPU、learner CPU，整个运行不迁移、不借用 MPS。online MPS 与 CPU RL 可并行。
- `online-priority`：rollout actor CPU、learner MPS。CPU rollout 可与在线并行；learner 更新通过在线优先 MPS 租约，在请求边界保护在线。
- `idle-borrow`：只有 online pending=0 且 active=0 时才借 MPS，用 learner 完成整个 rollout+update 批；有任何可见在线工作即暂停 RL。在线到达后，当前 MPS 批在边界归还。
- `elastic-shared`：每次只读取当时可见 pending/active、arrival/SLO、当前时刻和剩余 RL 批数。在线压力 `max((now-arrival)/slo)>=0.5` 时暂停；有在线工作但压力较低时选 CPU rollout；无在线工作且剩余批数>=2 时选 MPS；最后一个空闲尾批选 CPU 以避免额外借用。learner 位于 MPS；CPU rollout 后的更新在高压力 `>=0.75` 时等待，否则按在线优先租约执行。MPS rollout 与紧随其后的更新占用同一批边界租约。

固定臂不得动态改变放置；idle-borrow 不得在有在线工作时借用；elastic 的每个实际决策必须保存输入快照和理由。四臂使用相同初始 LoRA、训练题序、采样 seed、GROUP_SIZE、最大 token、学习率与更新预算；设备数值差异如实保留，不归因成质量收益。

### 负载、事件与指标

预注册轨迹含初始突发、15 秒低谷后请求、30 秒附近突发以及 45 秒长请求。late trace 只控制真实到达，策略不可读取未来请求。至少让一次在线到达与 MPS RL 工作重叠；借用/回收未实际发生则保留负结果，不补造事件。

逐请求记录 configured/actual arrival、decision/admission、MPS wait/reclaim、start、TTFT、finish、SLO、输出和释放。逐批记录 rollout/learner 决策输入、设备、样本 id/version/lag、有效优势、loss、实际 AdamW step、adapter sync、更新版本、逐题留出质量、切换/回收耗时与设备秒。汇总在线 SLO met/violated、固定窗口合格吞吐、TTFT 分布、离线 generated/accepted/consumed/effective samples、版本、质量、CPU/MPS device seconds、队列峰值和终态占用。

样本状态为 generated→accepted→consumed；本单元无 stale 丢弃和流水线，lag=0。每批及终态要求 `generated=accepted+pending`、唯一消费、pending=0、online/MPS/KV/模型运行资源清空。设备秒按真实执行区间逐设备求和，不用 wall time 替代。切换等待与执行设备秒分列；同一 MPS 执行区间不得重叠。

### 验收与停止

运行前冻结 `reports/020-shared-pool/preregistration.json`：模型、seed、在线轨迹/SLO、训练预算、留出集、四臂、轮转/重复、指标和停止规则。执行 2 轮预注册轮转，每轮每臂一次；开发或失败目录保留但不计入有效重复。禁止运行后修改轨迹或通过重排输出制造收益。

正常完成要求所有请求和四批 RL 到达终态、检查通过且 raw/summary 一致。SLO 违例、共享更慢、借用未触发或质量不变化均可作为有效负结果；数值错误、样本遗失/重复、隔离破坏、资源未释放或超过单 run 安全上限则该 run 无效并保留异常。无质量提前停止，不宣称普适吞吐或质量优势。

## S20-2 故障恢复（当前单元）

冻结 `reports/020-shared-pool/s20-2/preregistration.json`。采用 fixed 共享池：控制进程持久持有 MPS online，RL actor/learner 均为 CPU；控制和不中断对照与恢复臂使用相同 5 批 × 1 题 × 4 样本、seed 和 9 条在线轨迹。每批稳定 sample id 使用相同采样 seed，attempt id 只标识执行/发布尝试，避免重派改变样本轨迹。

RL 批 0 attempt 0 以真实单调时钟判定 1ms TTL 到期；批 1 在 lease 后、执行前抛出真实 RuntimeError；批 2 在真实生成后、发布前抛出真实 RuntimeError；批 3 在 accepted 发布后、ack 前抛出真实异常。故障本身标为合成触发，不冒充硬件故障。TTL/失败重派保持 sample id，发布前失败不得进入 ledger；ack 重放只重放已持久化结果，不重新生成或消费。

两批消费完成且批 2 accepted ready 后，原子 checkpoint 保存 LoRA、AdamW、版本、attempt/sample ledger、完整 ready 样本、next_batch=2、事件和质量。`--worker recover` 进程退出，控制进程保持同一 online PID/实例并启动独立 `--worker resume`。恢复后直接消费 ready batch 2，记录未重新生成证据、optimizer step/version/adapter、恢复 wall-clock 窗口与 online 连续性。

在线 `burst-1` attempt 0 在真实 decode 和 KV 释放后、客户端发布前触发 EOFError；释放 MPS owner 后以相同 request id、相同持久 online 实例和下一 attempt 重试。失败输出只作为未发布输出保留，与参考及重试输出比较；500ms SLO 对 control/recovered 一致，故障造成的违例有效保留。

终态复核唯一发布与执行两套守恒、无重复接受/消费、ready/pending/lease/online queue/MPS owner/KV 为零，记录 optimizer/逐批质量、同槽复用、后续请求和 post-cleanup memory。跨进程只用 wall clock 求恢复窗口，online TTFT 只用控制进程单调时钟。成功恢复不构成性能优势；不做硬件故障、跨机或 ring 恢复。

## 非目标

不修改 015/016/018/019 与 S20-1 raw，不做跨机性能排序，不改变基础模型或引入量化/近似，不用仿真或合成负载冒充真实模型测量。S20-2 仅执行本机预注册合成故障触发与独立进程恢复，不冒充硬件故障。

## 集成直接复核（2026-12-29）

直接读取 `reports/020-shared-pool/raw/run.json` 与 `s20-2/raw/run.json`。S20-1 八个 run 均为 8/0 SLO met/violated、0.125→0.125 留出质量；online-priority 两轮均 0 reclaim，保留未触发结果。idle-borrow 每轮借用 4 批、elastic-shared 借用 2 批并实际发生回收等待/释放。CPU learner 的 fixed 为一组 adapter SHA256，其他 MPS learner 为另一组，不能把设备数值差异写成调度质量提升。设备秒按实际执行区间复算，post-cleanup RSS/MPS driver 非零保留。

S20-2 recovered 为 28 executed=20 accepted+4 expired+4 unpublished，唯一发布 24=20 accepted+4 expired，20 个唯一身份消费、duplicate_publications=4、duplicate_consumption=0。checkpoint PID 31433、独立 resume PID 31485，ready batch 2 未重新生成；持久 online PID/实例不变，burst-1 的失败未发布输出与重试输出均对齐参考。checkpoint 前两批 `optimizer.state_entries=0、steps=[]`，只证明空 state 和队列恢复，不能宣称非空 moment 恢复。post-cleanup RSS 与 MPS driver 非零保留。

最终组合 **183 项通过**，四个 shared_pool 模块 py_compile exit 0；旧 018 三份、019 dynamic/recovery、020 shared_pool/shared_pool_recovery 共七档 `--check` 全部通过。共享池隔离、设备秒和恢复口径见 `docs/METRICS.md` §20。本完成态不启动 021/022，不覆盖跨机共享池、ring、非空 moment 或普适 SLO/性能/质量结论。
