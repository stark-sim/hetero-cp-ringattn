# 019 动态放置与样本守恒

本目录为本机 Qwen2-0.5B 真实模型运行，不是仿真。固定 seed 7、32 题留出集；每臂 4 批 × 2 题 × 4 样本。静态臂固定 CPU rollout，动态臂根据 ready queue、learner busy 和 quota 选择 CPU/MPS；两臂 learner 均为 MPS，AdamW 持续存在。

| 组 | 生成 | 接受 | 丢弃 | 消费 | 实际 AdamW | 最大 lag | backpressure | 忙时动态 CPU 放置 | 留出质量前 → 后 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static | 32 | 32 | 0 | 32 | 1 | 1 | 3 | 0 | 0.09375 → 0.09375 |
| dynamic | 32 | 32 | 0 | 32 | 1 | 1 | 3 | 3 | 0.09375 → 0.09375 |

## 逐批实际决策

| 组 | 批 | 决策设备 | 决策理由 | 采样版本 | 接收时 lag | 非零优势样本 | 更新后版本 |
|---|---:|---|---|---:|---:|---:|---:|
| static | 0 | cpu | static_control | 0 | 0 | 0 | 0 |
| static | 1 | cpu | static_control | 0 | 0 | 4 | 1 |
| static | 2 | cpu | static_control | 0 | 1 | 0 | 1 |
| static | 3 | cpu | static_control | 1 | 0 | 0 | 1 |
| dynamic | 0 | mps | idle_fast_path | 0 | 0 | 0 | 0 |
| dynamic | 1 | cpu | learner_busy | 0 | 0 | 4 | 1 |
| dynamic | 2 | cpu | learner_busy | 0 | 1 | 0 | 1 |
| dynamic | 3 | cpu | learner_busy | 1 | 0 | 0 | 1 |

所有运行终态均为 pending=0、ready=0、active leases=0、rollout/learner 占用=0；完整样本、事件、版本、质量逐题 raw 和适配器摘要见 `raw/run.json`。本单元只验收动态调度与守恒；未实现租约过期、失败重派去重或检查点恢复。单次质量和耗时不构成优势证据。
