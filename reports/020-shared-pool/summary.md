# 020 正常独立在线 + RL 四臂共享池

本目录为本机 Qwen2-0.5B float32 真实模型测量，不是仿真。在线均为 MPS 单实例正常独立 decode（无 ring）；RL 使用 LoRA、持续 AdamW、相同 seed/题序/预算。每臂 8 请求、4 批 × 1 题 × 4 样本，初始及每批后固定 8 题留出评估。结果为描述性两轮记录，不构成普适性能或质量优势。

| repeat | arm | SLO met/violated | 合格吞吐/s | TTFT p50/p99/max ms | 有效样本 | AdamW | 留出前→后 | CPU/MPS 设备秒 | 借用批 | 回收请求/释放 | wall s |
|---:|---|---:|---:|---|---:|---:|---|---|---:|---|---:|
| 1 | fixed | 8/0 | 0.1333 | 1331.3/2011.7/2011.7 | 8 | 2 | 0.1250→0.1250 | 15.33/8.32 | 0 | 0/0 | 47.06 |
| 1 | online-priority | 8/0 | 0.1333 | 448.8/1983.5/1983.5 | 8 | 2 | 0.1250→0.1250 | 9.18/13.58 | 0 | 0/0 | 47.60 |
| 1 | idle-borrow | 8/0 | 0.1333 | 1634.6/2740.7/2740.7 | 8 | 2 | 0.1250→0.1250 | 0.00/15.70 | 4 | 3/1 | 47.58 |
| 1 | elastic-shared | 8/0 | 0.1333 | 1616.6/2128.1/2128.1 | 8 | 2 | 0.1250→0.1250 | 4.70/13.34 | 2 | 3/1 | 47.18 |
| 2 | idle-borrow | 8/0 | 0.1333 | 1388.9/2141.2/2141.2 | 8 | 2 | 0.1250→0.1250 | 0.00/15.17 | 4 | 3/1 | 47.89 |
| 2 | elastic-shared | 8/0 | 0.1333 | 2140.4/2288.7/2288.7 | 8 | 2 | 0.1250→0.1250 | 4.14/17.47 | 2 | 3/1 | 48.02 |
| 2 | fixed | 8/0 | 0.1333 | 1583.6/2446.2/2446.2 | 8 | 2 | 0.1250→0.1250 | 19.96/10.31 | 0 | 0/0 | 47.05 |
| 2 | online-priority | 8/0 | 0.1333 | 569.3/2342.6/2342.6 | 8 | 2 | 0.1250→0.1250 | 7.32/13.86 | 0 | 0/0 | 47.99 |

## 四臂实际语义

- fixed：rollout/learner 始终 CPU；不借用 MPS。
- online-priority：rollout 始终 CPU；learner MPS 经在线优先边界租约。
- idle-borrow：只在决策时无在线 pending/active 借 MPS 执行整批；在线工作时暂停。
- elastic-shared：raw 每次决策保存当时 pending/active/SLO 压力和 backlog；按冻结阈值选择 pause/CPU/MPS。

## 实际放置、回收与适配器

| run | rollout 批设备序列 | pause 事件 | 在线 reclaim wait ms | adapter sync ms | 最终 adapter 前 12 位 |
|---|---|---:|---:|---:|---|
| r1-fixed | cpu,cpu,cpu,cpu | 0 | 0.000 | 4.425 | `c0dd306b409c` |
| r1-online-priority | cpu,cpu,cpu,cpu | 0 | 0.000 | 151.750 | `fda67d0df808` |
| r1-idle-borrow | mps,mps,mps,mps | 4 | 2466.860 | 94.528 | `fda67d0df808` |
| r1-elastic-shared | mps,cpu,mps,cpu | 0 | 1726.911 | 118.108 | `fda67d0df808` |
| r2-idle-borrow | mps,mps,mps,mps | 4 | 1718.946 | 97.604 | `fda67d0df808` |
| r2-elastic-shared | mps,cpu,mps,cpu | 0 | 1794.206 | 95.107 | `fda67d0df808` |
| r2-fixed | cpu,cpu,cpu,cpu | 0 | 0.000 | 10.036 | `c0dd306b409c` |
| r2-online-priority | cpu,cpu,cpu,cpu | 0 | 0.000 | 92.279 | `fda67d0df808` |

8 条在线输出跨 8 个 run 逐 token 一致：True；16 个 RL 样本位置的输出一致：True。最终 adapter 有 2 个不同 SHA256 分组，分组为 `c0dd306b409c`: r1-fixed,r2-fixed; `fda67d0df808`: r1-online-priority,r1-idle-borrow,r1-elastic-shared,r2-idle-borrow,r2-elastic-shared,r2-online-priority。fixed 的 CPU learner 与其他 MPS learner 的数值结果不得混为同一 adapter；所有组的五次留出分数均为 0.125，未观察到质量提升。

idle-borrow 两轮均借用 4 个 MPS 批并发生边界回收；elastic-shared 均为 MPS/CPU/MPS/CPU，借用 2 批并发生边界回收。online-priority 的 MPS learner 未与在线请求形成实际回收重叠，0 次是保留的负触发结果；fixed 按定义也为 0。wall 均约 47–48 秒，受 45 秒长请求到达点支配，不能据 wall 排序训练策略。

## 隔离、回收与账本

每次运行保存三个实例全部 290 个基础 tensor 的流式 SHA256、对象/存储交集、LoRA/AdamW identity、KV tensor/device+storage/bytes、在线输出与 RL 逐题质量。基础权重初末哈希一致、三实例存储交集为零；每个 run 的 8 online + 4 rollout + 5 quality 个 KV 记录均释放。终态要求样本 pending/ready=0、online queue/active=0、MPS owner/waiter=0、活动 KV=0。

设备秒按 online、rollout、learner、evaluation 的真实执行区间累计；MPS lease 秒、adapter sync、切换等待和在线 reclaim wait 分列。借用或回收未发生的臂保留零计数；SLO 违例、共享更慢和质量不变均为有效结果。

| run | post-cleanup RSS MiB | MPS current MiB | MPS driver MiB | generated/consumed | 终态 KV/MPS owner |
|---|---:|---:|---:|---:|---:|
| r1-fixed | 872.9 | 0.000 | 1.141 | 16/16 | 0/None |
| r1-online-priority | 347.0 | 24.715 | 170.500 | 16/16 | 0/None |
| r1-idle-borrow | 351.8 | 39.925 | 234.516 | 16/16 | 0/None |
| r1-elastic-shared | 788.1 | 50.855 | 266.516 | 16/16 | 0/None |
| r2-idle-borrow | 340.3 | 57.031 | 290.516 | 16/16 | 0/None |
| r2-elastic-shared | 622.2 | 61.844 | 306.516 | 16/16 | 0/None |
| r2-fixed | 938.9 | 0.000 | 2.516 | 16/16 | 0/None |
| r2-online-priority | 353.6 | 24.715 | 154.516 | 16/16 | 0/None |

`post_cleanup` 是各 `run_arm` 函数内删除模型并调用 `torch.mps.empty_cache()` 后的实际快照，不是进程退出测量。非零 current/driver bytes 原样保留，不改写为零，也不把 RSS 当作可用显存；函数返回和进程结束后的释放不在本记录中宣称。资源守恒验收使用逐操作 KV 释放及终态队列/租约/活动 KV 计数。

本单元未执行故障注入、TTL 重派、checkpoint/resume 或跨机恢复；S20-2 留至下一单元。
