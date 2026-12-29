# 019 实施计划

1. 实现纯 Python 动态放置控制器：输入 ready queue、learner busy、quota 占用；静态臂固定 CPU，动态臂在空闲时选择 MPS、learner busy 或 queue 非空时选择 CPU。输出不可变决策事件，设备名由实际模型执行记录复核。
2. 实现单 learner、单 in-flight rollout 的有界编排。grant 前检查 queue capacity 和 rollout quota；生成结束 release lease/quota；按版本接收或丢弃；learner quota 包围真实更新；终态统一清算。
3. 复用 `rl.resident` 的模型加载、采样、更新、评估和适配器摘要。static/dynamic 两臂独立运行但相同 seed 和初值，各自 AdamW 跨批连续；不在批间重建 optimizer。
4. 定向离线测试覆盖动态/静态决策、backpressure、staleness 边界、样本守恒、重复消费防护、终态资源清理。真实运行前写入预注册并取得 Mac 性能锁。
5. 真实小规模 static→dynamic 顺序运行，保存逐批 raw、事件、命令、运行时异常和摘要；离线 `--check` 重新核对题序、奖励、版本、样本守恒和终态。
6. S19-2 用稳定 sample id + attempt id 实现 TTL 到期重派、发布前异常重派和发布后未确认重放；分别记录执行、发布、确认边界，重复发布不增加样本计数。
7. 每批完成且下一批入队后写 checkpoint；在预注册的两批边界退出进程，由独立 `--resume` 加载 LoRA/AdamW/版本/ledger/ready queue。恢复后直接消费已入队批次，避免重新生成。
8. 运行不间断 control、故障 recover 进程和独立 resume 进程；离线复核 48 次实际执行样本、40 个唯一已发布 attempt 样本、32 个唯一消费身份、8 个 TTL 丢弃、8 个发布前未发布样本和 8 个幂等重放，并核对终态资源与质量。
