# 020 实施计划

## 本单元：隔离与正常路径

1. 在任何有效性能运行前写入 SDD、tasks 和不可变预注册，固定真实模型、trace/SLO、四臂、seed、训练与留出预算、两轮轮转和停止规则。
2. 在 `rl/shared_pool.py` 复用 018 LoRA/GRPO-lite/AdamW 数值路径，增加独立 online/actor/learner、KV tensor registry、基础权重流式摘要、adapter/optimizer identity 和内存快照。
3. 在 `experiments/bench/shared_pool.py` 实现可见状态协调器、在线优先 MPS 边界租约和四臂真实编排；online 逐 token 独立执行，RL 逐批 rollout/update，不用 ring。
4. 用定向纯 Python 测试证明四臂决策差异、固定臂不动态迁移、idle 条件、elastic 不读取未来、在线等待优先、借用/回收事件、样本/设备秒/终态账本和隔离检查。测试使用受控 fake executor，不冒充真实性能。
5. 代码和定向检查完成后，在独占 Mac 窗口按预注册轮转执行真实两轮；每臂结束保存增量 raw，开发失败保留且不进入有效重复。
6. 离线 `--check` 重算请求奖励/质量、版本/AdamW、样本守恒、事件时序、设备区间、资源释放和汇总；保存实际命令、运行日志、隔离审计和中文摘要。负结果原样报告。
7. 只勾选本单元 tasks；恢复相关任务保持未勾选，交父 Agent 独立复算和根图记录后再派下一单元。

## S20-2：故障恢复

1. 冻结五批、九请求、四个 RL 故障边界、在线 EOF 点、重试预算、checkpoint 和独立 PID 恢复规则。
2. 复用 019 `RecoveryLedger` 的 attempt 发布去重，新增执行前故障与固定采样 seed 的共享池 runner；checkpoint 包含完整 ready 样本和 AdamW。
3. 控制进程加载一次 online 并生成参考输出，在线 worker 在安全发布边界注入 EOF、释放并以同实例重试；RL control/recover/resume 由独立子进程执行。
4. 定向测试覆盖 TTL、执行前/发布前/ack、稳定 id、checkpoint round-trip、ready 不重生、在线失败同槽复用和跨进程时间口径。
5. 按 control→recover→resume 执行真实测量，合并 wall-clock 事件，复算输出参考、SLO、样本/版本/质量/资源；失败开发记录单独保留，不改 S20-1 raw。
