# 020 S20-2 共享池故障重派与独立进程恢复

真实本机 Qwen2-0.5B fixed 共享池：持久 MPS online + CPU RL，不使用 ring。TTL 使用真实单调时钟；执行边界故障和在线 EOF 是预注册合成触发并真实抛出 Python 异常；恢复由独立 PID 完成，不称为硬件故障。

| arm | online SLO met/violated | 失败 online attempt | RL 执行 | 唯一发布 | 接受/消费 | 过期/未发布 | 重复发布/消费 | AdamW | 留出前→后 | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| control | 9/0 | 0 | 20 | 20 | 20/20 | 0/0 | 0/0 | 2 | 0.1250→0.1250 | 76.09 |
| recovered | 9/0 | 1 | 28 | 24 | 20/20 | 4/4 | 4/0 | 2 | 0.1250→0.1250 | 75.84 |

## 故障与恢复证据

恢复臂实际执行 28=20 接受 +4 TTL 过期 +4 发布前未发布；执行前故障产生 0 样本。唯一发布 24=20 接受 +4 过期，ack 重放增加 4 次 duplicate publication，但消费仍为 20 个唯一身份且重复消费为 0。

checkpoint PID 30857，独立 resume PID 30918；恢复窗口 11321.6 ms，其中新进程加载 3120.2 ms。ready batch 2 的 generation PID=30857、update PID=30918，生成结束早于 checkpoint，恢复后未重新生成。

online `burst-1` attempt 0 在真实 decode 后抛出 EOF，输出未发布；attempt 1 用相同 online instance/MPS slot 重试，失败输出、重试输出和参考逐 token 一致。故障后的 TTFT/SLO 原样保留。控制与恢复臂接受的 RL 输出和最终 CPU adapter 一致。

online PID/实例在 RL 子进程退出和 resume 间保持不变，post-resume 请求完成。跨进程窗口只用 wall clock；online TTFT 使用控制进程单调时钟。终态 ready/pending/lease/online queue/MPS owner/KV 均清空，worker/controller post-cleanup memory 保存在 raw。

恢复成功只证明本机可用性与守恒，不构成吞吐、SLO 或质量优势。未做跨机、硬件故障或 ring 恢复。
