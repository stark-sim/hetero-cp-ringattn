# 020 验收任务

## S20-1 隔离与正常四臂（本单元）

- [x] 在有效性能运行前落盘 SDD、plan、tasks 和完整预注册；明确真实/合成/仿真边界和停止规则。
- [x] 审计 online/actor/learner 基础权重只读与存储独立、KV/adapter/optimizer 不串用，保存摘要、内存计数和实际输出。
- [x] fixed、online-priority、idle-borrow、elastic-shared 按各自语义执行，相同在线轨迹/seed/训练预算，非同一策略改名。
- [x] 覆盖低谷、突发、长请求和批次边界借用/回收；未触发项保留负结果。
- [x] raw 含逐请求 arrival/TTFT/finish/SLO/输出，逐批 rollout/learner 设备、样本/版本/更新/留出质量和队列事件。
- [x] 汇总 SLO/合格吞吐、有效样本/AdamW/质量、CPU/MPS 设备秒、切换/回收成本和终态资源。
- [x] 定向测试覆盖四臂差异、隔离、借用/回收和账本；保存实际命令、有效 raw、预注册和摘要。
- [x] 两轮预注册轮转完成且离线检查复算一致；负面性能或质量结果不被掩饰。

## S20-2 故障恢复（当前单元）

- [x] 预注册 lease TTL、执行前/发布前/发布后 ack、在线 EOF 故障点、checkpoint 和恢复预算。
- [x] 稳定 request/sample id + attempt 去重，重派不重复发布或消费。
- [x] checkpoint 恢复 LoRA、AdamW、版本、样本与队列，独立 PID resume。
- [x] online 失败后同槽复用及恢复后 SLO/输出/质量/资源守恒复核。
