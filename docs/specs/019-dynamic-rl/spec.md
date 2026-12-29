# 019 动态 RL 调度与恢复

状态：completed（本机限定预算与独立 PID 恢复；跨机恢复、质量和性能优势未验证）。018 保留为静态/流水质量基线，019 研究由实时队列、设备占用与服务状态驱动的 rollout/learner 阶段放置，以及有界队列和版本样本守恒。不得把固定设备配置改名 dynamic；每次放置必须保留决策输入、理由和实际执行设备。

## 本单元：动态调度与守恒

复用 `018-quality-v1` 的固定 32 题留出集、逐题最后整数奖励、完整生成/判分记录和适配器 SHA256。静态对照与动态组使用相同训练 seed、题序、基础模型、LoRA 初值、GRPO-lite、学习率和持续存在的 AdamW；采样后端不同造成的数值差异不得被解释为调度质量收益。

动态策略至少使用 ready queue 深度、learner busy 和 rollout/learner quota 占用选择 rollout 的 CPU/MPS 放置。静态对照固定 CPU rollout + MPS learner；两组 learner 均为 MPS。记录 `placement_decision`、`lease_grant/release`、quota acquire/release、queue enqueue/dequeue/backpressure、version publish、sample accept/discard/consume 和实际更新。

ready queue 容量有界，本单元容量单位为一批（预注册每批 2 题 × 4 样本 = 8 样本），满载时拒绝新 grant 并记录 backpressure，而不是无界缓存。每个生成批绑定 lease 和 sample policy version；`lag=current_version-sample_version`，仅接受 `lag<=max_staleness`。样本状态只能沿 generated→accepted/discarded→consumed 前进，sample id 唯一。逐批和终态核对：

- `generated = accepted + discarded + pending`，accepted 含已消费和仍在 ready queue 的样本；
- consumed sample id 无重复，更新只使用本批 dequeue 的样本；
- 终态 `pending=0`、ready queue 为空、active leases 为零、rollout/learner 占用为零；
- 非零优势才执行 AdamW step 并发布新版本，零优势批仍保留记录且 optimizer 连续。

通过真实 learner busy/ready queue 负载至少触发一次动态 CPU 放置和一次 backpressure；若未发生，保留负结果，不补造事件。质量仅作同预算诊断，不以偶然波动或单窗口吞吐宣称优势。

## S19-2：故障重派与进程恢复

故障注入点与预算在执行前预注册。lease TTL 使用真实单调时钟判定；结果发布前失败和发布后 ack 丢失通过真实 Python 异常穿过执行/确认边界，但故障本身标为合成注入，不冒充硬件故障。重派保持 sample id 不变并增加 attempt id；已发布 attempt 的重放必须幂等，重复发布计数与重复消费分开记录。

样本守恒按唯一已发布 attempt 计：`generated=accepted+discarded+pending`；发布前失败的实际执行另计 `unpublished`，重放不增加 generated。消费按稳定 sample id 去重，终态核对 lost=0、duplicate_consumption=0。TTL 丢弃可以重派，不能与永久 stale discard 混淆。

checkpoint 保存 LoRA 模型状态、AdamW state、版本、attempt/sample 状态、非空 ready queue、下一批、事件和质量。完成两批后、下一批已入队时结束 Python 进程；独立 `--resume` 进程恢复并继续，记录前后 PID、checkpoint/resume 时间、恢复加载耗时和 ready batch。恢复后复核 adapter fingerprint、optimizer step、版本与样本守恒。

保留同 seed、同初值、不间断对照及恢复后固定留出质量。恢复窗口只描述可用性，不以恢复成功或单次耗时宣称性能优势。

## 非目标

不修改 Rust，不做跨机性能排序，不改变 015/018 原始记录，不宣称普适质量或吞吐优势。真实模型运行与 Elastic016 错峰；离线确定性测试可并行。

## 集成直接复核（2026-12-29）

直接读取 `reports/019-dynamic-rl/raw/run.json` 和 `s19-2/raw/{run,recovery,recovery-partial}.json`，不是只采信摘要。S19-1 两臂均为 32 generated/accepted/consumed、pending/ready/lease/占用终态为零，动态组实际发生 3 次 learner-busy CPU 放置，质量均 0.09375→0.09375。

S19-2 recovered 的 terminal 直接满足：`executed=48=32 accepted+8 expired+8 unpublished`；唯一发布 `generated=40=32 accepted+8 discarded+0 pending`；32 个唯一身份被消费，duplicate_publications=8、duplicate_consumption=0。`checkpoint_pid=75990`、`resume_pid=76042` 为不同进程，恢复 ready batch 2；恢复窗口 7680 ms 含外部命令间隔，加载 1962.2 ms，均不作性能优势。control/recovered 质量均 0.09375→0.09375，恢复成功不构成质量或吞吐优势。

最终组合 **165 项通过**。三份 018 `--check`、`rl.dynamic --check --out reports/019-dynamic-rl`、`rl.recovery --check --out reports/019-dynamic-rl/s19-2` 全部通过。样本和恢复口径见 `docs/METRICS.md` §19。未做跨机 RL 恢复、硬件故障覆盖或共享池实测。
