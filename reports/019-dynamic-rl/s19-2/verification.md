# S19-2 验证记录

## 预注册与性能锁

`preregistration.json` 在实现和真实运行前固定 seed 7、每臂 4 批 × 2 题 × 4 样本、固定 32 留出题，以及批 0 TTL、批 1 发布前失败、批 2 发布后未确认和两批后的进程停止点。

Elastic016 明确释放后，DynamicRL019 取得独占 Mac 性能锁，顺序执行 control、recover、独立 resume；约 64 秒正常结束后立即释放。三条真实命令是不同 Python 进程，不是同进程对象序列化演示。

## 分类证据

- **真实 TTL 到期**：批 0 attempt 0 的 lease `ttl_ms=1`，真实生成后的单调时钟 elapsed 超过 TTL；raw `lease_expire.elapsed_ms` 保留实测值。8 个过期发布结果被丢弃，同一样本 id 以 attempt 1 重派并接受。
- **合成注入、真实执行边界异常**：批 1 attempt 0 完成真实生成后、结果发布前实际抛出 `BoundaryFault`；8 个实际执行样本计为 unpublished，随后重派。批 2 attempt 0 已接受并发布结果后实际抛出 `AcknowledgementFault`，相同 attempt/result 重放，没有重新执行生成。
- **独立进程恢复**：recover PID 75990 在完成两批、ready batch 2 非空时写 `raw/checkpoint.pt` 并退出；resume PID 76042 加载 checkpoint。恢复窗口 7680 ms，新进程模型/checkpoint 加载 1962.2 ms；窗口含命令间外部间隔，不是性能指标。

## 样本、模型与 optimizer

| 组 | 实际执行 | 唯一发布 generated | accepted | discarded | unpublished | pending | consumed | duplicate publications | 重派/重放 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 32 | 32 | 32 | 0 | 0 | 0 | 32 | 0 | 0/0 |
| recovered | 48 | 40 | 32 | 8 | 8 | 0 | 32 | 8 | 2/1 |

恢复臂唯一发布守恒为 `40=32+8+0`；实际执行为 `48=32 accepted+8 expired+8 unpublished`。稳定 sample id 最终消费 32 个且集合唯一，duplicate consumption=0、lost=0。ack 重放增加 8 个 duplicate publications，但不增加 generated 或 consumed。

checkpoint 包含 CPU LoRA  tensors、AdamW state、版本、attempt ledger、consumed identities、非空 ready queue、下一批、事件和质量。resume 复核 adapter SHA256 与 optimizer step/version；批 2 仍以 attempt 0 消费，证明 ready 样本未重新生成。两臂终态 ready queue、active lease、rollout/learner 占用均为零。

control 实际 AdamW=3，recovered=1；重派改变实际采样结果，因此不把步数或质量差异解释为恢复收益。两臂固定留出贪心得分均为 3/32→3/32。

## 检查

- `python3 -B -m unittest -q rl.tests.test_recovery rl.tests.test_dynamic`：11 项通过。
- `python3 -B -m rl.recovery --check --out reports/019-dynamic-rl/s19-2`：输出 `019 recovery: TTL, retries, replay, process resume, samples, optimizer, and quality agree`。
- `control.log`、`recover.log`、`resume.log` 保留真实命令输出；`raw/run.json`、`raw/recovery-partial.json` 与 `raw/checkpoint.pt` 保留完整证据。

本结果只证明预注册故障下的重派、幂等与进程恢复，不证明硬件故障覆盖、跨机恢复或性能优势。
