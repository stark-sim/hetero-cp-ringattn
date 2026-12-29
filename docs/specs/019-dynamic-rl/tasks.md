# 019 验收任务

## S19-1 动态调度与样本守恒（本单元）

- [x] 预注册 4 批 × 2 题 × 4 样本/臂、seed 7、固定 32 留出题、static→dynamic 顺序和触发条件。
- [x] 动态放置由 queue/learner busy/quota 状态触发，静态 CPU 对照保留；raw 含决策输入和实际设备。
- [x] queue capacity=1、rollout quota=1、learner quota=1、max_staleness=1；lease grant/release 完整。
- [x] 真实负载实际触发至少一次动态 CPU 放置与 backpressure；未触发则记负结果。
- [x] 逐批记录生成、接受、丢弃、pending、消费、版本、实际 AdamW 更新与贪心质量。
- [x] 核对样本守恒、无重复消费、同 seed 同初值、连续 AdamW 和终态资源清空。
- [x] 交付定向测试、实际命令、原始记录和限制说明；不作质量/吞吐优势主张。

## S19-2 故障重派与恢复

- [x] lease 到期和失败事件，重派不重复消费。
- [x] checkpoint 保存/恢复模型、optimizer、版本、样本和队列。
- [x] 合成故障与真实执行边界异常、独立进程恢复分别标注，验证恢复后的样本/版本/质量守恒。
- [x] 批 0 首次 lease 真实 TTL 到期并重派；批 1 发布前真实异常重派；批 2 发布后 ack 异常幂等重放。
- [x] 独立 PID 75990→76042 `--resume`，恢复非空 ready batch 2、LoRA/AdamW/版本/ledger，未重新生成该批。
- [x] 不间断同 seed 对照、恢复窗口、固定留出质量、样本重复/遗失和终态资源清理完成 raw 复核。
