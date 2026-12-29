# S19-1 验证记录

## 执行边界与性能锁

真实运行前已写入 `preregistration.json`。Elastic016 先明确释放 Mac 性能锁，DynamicRL019 随后声明取得独占窗口，按 static→dynamic 顺序执行；真实运行约 41 秒，正常结束后立即明确释放。离线单元测试和 raw 复核不占用性能窗口。没有远程执行、合成故障或恢复实验。

## 真实测量

- 两臂均为本机 Qwen2-0.5B 真实模型，seed 7，固定 32 题留出集，4 批 × 2 题 × 4 样本；原始输出见 `runtime.log`，完整 raw 见 `raw/run.json`。
- static：32 generated / 32 accepted / 0 discarded / 0 pending / 32 consumed，3 次 ready-queue backpressure，最大 lag=1，1 次实际 AdamW 更新。
- dynamic：32 generated / 32 accepted / 0 discarded / 0 pending / 32 consumed，3 次 ready-queue backpressure，最大 lag=1，1 次实际 AdamW 更新。
- 动态批 0 的决策与实际 rollout 均为 MPS（`idle_fast_path`）；批 1/2/3 均因 `learner_busy=true` 决策并实际执行于 CPU。静态四批均为 CPU。
- 两臂终态 ready=0、active_leases=0、rollout_in_use=0、learner_in_use=0；`--check` 复核无重复消费、同初值、逐题奖励、版本、实际更新和适配器摘要。
- 本预算没有 stale discard；实际版本滞后为 1 且被 `max_staleness=1` 接受。要求的背压触发已发生，不把未发生 stale discard 写成已验证。
- 两臂固定留出贪心得分均为 3/32→3/32；质量无变化。单窗口更新耗时差异不作吞吐或策略优势证据。

## 离线定向验证

`python3 -B -m unittest -q rl.tests.test_dynamic`：6 项通过，覆盖动态/静态决策、queue/quota 准入、守恒、重复消费拒绝与 staleness 边界。

`python3 -B -m rl.dynamic --check --out reports/019-dynamic-rl`：输出 `019: dynamic decisions, samples, versions, quality, and terminal resources agree`。

## 本单元未验收

租约 TTL 过期、失败重派、重派去重和 checkpoint/optimizer 恢复留给 S19-2；本单元没有声称实现或验证这些行为。未做跨机、质量收敛或性能排序。
