# 020 S20-2 共享池故障重派与独立进程恢复

真实本机 Qwen2-0.5B fixed 共享池：持久 MPS online + CPU RL，不使用 ring。TTL 使用真实单调时钟；执行边界故障和在线 EOF 是预注册合成触发并真实抛出 Python 异常；恢复由独立 PID 完成，不称为硬件故障。

| arm | online SLO met/violated | 失败 online attempt | RL 执行 | 唯一发布 | 接受/消费 | 过期/未发布 | 重复发布/消费 | AdamW | 留出前→后 | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| control | 9/0 | 0 | 20 | 20 | 20/20 | 0/0 | 0/0 | 2 | 0.1250→0.1250 | 75.28 |
| recovered | 9/0 | 1 | 28 | 24 | 20/20 | 4/4 | 4/0 | 2 | 0.1250→0.1250 | 76.02 |

## 故障与恢复证据

恢复臂实际执行 28=20 接受 +4 TTL 过期 +4 发布前未发布；执行前故障产生 0 样本。唯一发布 24=20 接受 +4 过期，ack 重放增加 4 次 duplicate publication，但消费仍为 20 个唯一身份且重复消费为 0。

checkpoint PID 31433，独立 resume PID 31485；恢复窗口 9805.2 ms，其中新进程加载 2272.1 ms。ready batch 2 的 generation PID=31433、update PID=31485，生成结束早于 checkpoint，恢复后未重新生成。

online `burst-1` attempt 0 在真实 decode 后抛出 EOF，输出未发布；attempt 1 用相同 online instance/MPS slot 重试，失败输出、重试输出和参考逐 token 一致。最终 TTFT 311.63 ms，500ms SLO met=True；本次故障未造成 SLO 违例，不补造违例。控制与恢复臂接受的 RL 输出和最终 CPU adapter 一致。

恢复窗口内有 23 个 online 事件、3 个请求完成，post-resume 完成为 long-0,post-resume-0。online PID/实例在 RL 子进程退出和 resume 间保持不变，基础权重哈希不变。跨进程窗口只用 wall clock；online TTFT 使用控制进程单调时钟。

checkpoint 时 version=0、optimizer steps=[]，即本预算前两批尚无实际非零更新；保存/恢复的是该真实空 state 与超参数，不冒充非空 AdamW moment。resume 后批 2 产生第 1 步，最终两臂均为 2 步且 adapter 相同。

| arm | controller RSS MiB | MPS current MiB | MPS driver MiB | active KV |
|---|---:|---:|---:|---:|
| control | 363.7 | 0.000 | 31.141 | 0 |
| recovered | 345.3 | 0.000 | 31.141 | 0 |

终态 ready/pending/lease/online queue/MPS owner/KV 均清空。post-cleanup MPS current 均为 0；非零 driver/RSS 原样保留，不解释为全部进程内存归零。

恢复成功只证明本机可用性与守恒，不构成吞吐、SLO 或质量优势。未做跨机、硬件故障或 ring 恢复。
