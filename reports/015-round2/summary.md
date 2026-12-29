# 015 第二轮联合调度评测

- 工作树基线 6b77222，报告生成时间 2026-12-29T03:11:57Z
- 仿真与回放命令见 cmd.txt。原始记录在本目录 raw/，不入库。

## 结论边界

V1 使用合成资源和按分片估计的计算时间，不能证明真实加速。V2 的仿真误差受共享模型假设影响。小样本 p99 只作描述。缺失记录跳过。

## V1 负载与决策

主实验参数 {"lam": 1.0, "max_group": 3, "mu": 0.5, "starvation_cap_ms": 60000}

### 决策差异闸（V1 gate）

| cell | 策略数 | 不同决策序列数 | 闸 |
|---|---|---|---|
| forward/batch0 | 10 | 4 | PASS |
| forward/batch1 | 10 | 4 | PASS |
| forward/batch2 | 10 | 5 | PASS |
| reverse/batch0 | 10 | 6 | PASS |
| reverse/batch1 | 10 | 6 | PASS |
| reverse/batch2 | 10 | 6 | PASS |

### 各 cell 最优（按 sum-of-completion，越小越好）与排名反转

| cell | best | fcfs sum_finish | 离线最优† | l1 sum_finish | l1 ring准入 |
|---|---|---|---|---|---|
| forward/batch0 | fastest-first, min-cp | 20495 | 19355 | 19612 | 5 |
| forward/batch1 | capacity-greedy, cost-aware-eft, edd, fastest-first, fcfs-firstfit, l1-joint, min-cp, slo-aware, srtf | 28845 | n/a | 28845 | 0 |
| forward/batch2 | edd, l1-joint, slo-aware, srtf | 64075 | n/a | 40115 | 0 |
| reverse/batch0 | fastest-first, min-cp | 11925 | 11915 | 15683 | 5 |
| reverse/batch1 | fastest-first, min-cp | 20415 | n/a | 25550 | 4 |
| reverse/batch2 | fastest-first, min-cp | 33995 | n/a | 39866 | 4 |

† 离线目标仅适用于全部完成的单域独占方案。协同、拒绝或未完成时不报损失。
仅在完成同一批任务的策略中按完成时刻总和列出所有并列者。
每次只改到达轨迹或批量数，逐对比较完成时刻之和，排除平局。严格换序的策略对与场景组合共 48 项，详见 raw 中 ranking_flips。

## V1 补充场景 scn-flexible-02

批任务可独立放在 A 或 B，交互请求的单域达标选择只有 B。

### 决策差异闸（V1 gate）

| cell | 策略数 | 不同决策序列数 | 闸 |
|---|---|---|---|
| forward/batch1 | 10 | 3 | PASS |
| forward/batch2 | 10 | 6 | PASS |
| reverse/batch1 | 10 | 5 | PASS |
| reverse/batch2 | 10 | 5 | PASS |

### 各 cell 最优（按 sum-of-completion，越小越好）与排名反转

| cell | best | fcfs sum_finish | 离线最优† | l1 sum_finish | l1 ring准入 |
|---|---|---|---|---|---|
| forward/batch1 | cost-aware-eft, fastest-first, l1-joint, min-cp | 25370 | n/a | 24480 | 0 |
| forward/batch2 | static-partition | 39850 | n/a | 39740 | 0 |
| reverse/batch1 | fastest-first, min-cp | 18615 | n/a | 24094 | 5 |
| reverse/batch2 | fastest-first, min-cp | 26970 | n/a | 34159 | 5 |

† 离线目标仅适用于全部完成的单域独占方案。协同、拒绝或未完成时不报损失。
仅在完成同一批任务的策略中按完成时刻总和列出所有并列者。
每次只改到达轨迹或批量数，逐对比较完成时刻之和，排除平局。严格换序的策略对与场景组合共 48 项，详见 raw 中 ranking_flips。

## 原场景 scn-contention-01

### L1 消融（逐项移除机制：谁受益 / 谁延迟）

cell `forward/batch1`：

| arm | 覆写 | SLO met/viol | max wait (ms) | 设备秒 | interactive p99 TTFT | ring 准入 | defers |
|---|---|---|---|---|---|---|---|
| l1-base | {} | 4/1 | 1920 | 12.945 | 3420 | 0 | 6 |
| l1-no-coop | {"max_group": 1} | 4/1 | 1920 | 12.945 | 3420 | 0 | 6 |
| l1-no-externality | {"lam": 0.0} | 4/1 | 1920 | 12.945 | 3420 | 0 | 6 |
| l1-no-risk | {"mu": 0.0} | 4/1 | 1780 | 12.945 | 2780 | 0 | 6 |
| l1-no-starvation-cap | {"starvation_cap_ms": null} | 4/1 | 1920 | 12.945 | 3420 | 0 | 6 |

cell `reverse/batch1`：

| arm | 覆写 | SLO met/viol | max wait (ms) | 设备秒 | interactive p99 TTFT | ring 准入 | defers |
|---|---|---|---|---|---|---|---|
| l1-base | {} | 3/2 | 3926 | 14.997 | 5426 | 4 | 11 |
| l1-no-coop | {"max_group": 1} | 4/1 | 1510 | 11.805 | 3010 | 0 | 4 |
| l1-no-externality | {"lam": 0.0} | 3/2 | 3926 | 15.35 | 4784 | 5 | 12 |
| l1-no-risk | {"mu": 0.0} | 2/3 | 4117 | 15.054 | 5767 | 4 | 11 |
| l1-no-starvation-cap | {"starvation_cap_ms": null} | 3/2 | 3926 | 14.997 | 5426 | 4 | 11 |

## V2 误差归因

- 可行性错误（仿真内）：静态拒绝 0（其中协同本可承接 0）；延后决策次数 6；预测可行但回放缺失实现 0。
- 代价偏差（signed pred-real, ms）：
  - `calibrated`: finish_ms bias=0 mae=0 n=6
  - `projected`: queue_ms bias=0 mae=0 n=6
  - `unknown`: comm_ms bias=0 mae=0 n=6
- 调度损失：见 V1 表（离线最优 vs 各策略 realized sum-of-completion）。

E2/013 真机测量回放（按实验组拟合，仅统计留出样本）：

| arm | 状态 | 样本 | prefill 偏差均值 (ms) | 相对误差范围 |
|---|---|---|---|---|
| adaptive | replayed (mac+laptop (arm-level)) | 2 | 519.627 | 0.065–2.452 |
| cp1 | replayed (mac+laptop (arm-level)) | 2 | -688.984 | 0.433–0.444 |
| ring | replayed (mac+laptop (arm-level)) | 2 | -496.032 | 0.028–0.039 |

- 注意：Arm-level fit only. Per-device rates and full feasibility replay remain unverified.

## V3 真机对照（条件执行）

qwen2-0.5b · float32 · torch 2.11.0 · transformers 5.8.0

单机常驻 CPU 与 MPS 共享内存，每个策略运行同一批突发请求一次，按固定 token 预算贪心解码。首 token 计时到本机读取结果。预热和执行顺序未交错，时长仅用于验证执行流程。

| 策略 | 完成 / 提交 | CPU / MPS 派发数 | 批次耗时 ms | 结束占用数 |
|---|---|---|---|---|
| fcfs-firstfit | 6 / 6 | 3 / 3 | 1540.0 | 0 |
| cost-aware-eft | 6 / 6 | 2 / 4 | 692.3 | 0 |
| l1-joint | 6 / 6 | 3 / 3 | 885.9 | 0 |

各组已完成请求中有 0 个请求的 token 序列出现差异。

- 判定：local-pass
- 原因：Single Mac, CPU + MPS, shared memory, fixed token budget, no cross-host execution.

统计口径见 docs/METRICS.md §15 第二轮修订。
