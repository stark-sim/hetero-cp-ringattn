# 020 验证与证据边界

## 最终有效记录

- `raw/run.json`：`local-pass`，8 个真实 run、64 个在线请求、128 个生成/接受/消费样本；raw SHA256 `ce71ad2782e25853656767de3ad75dec3cfd96ea47ea59ab87c6d0c353607f1f`。
- `preregistration.json`：SHA256 `15aea361cc217eddc869cb095b07ce4866cf90f56cef4f8171b6a8f1ba81d295`；先于有效运行落盘。真实运行前仅把留出评估明确为初始 + 每批，未改变 trace、SLO、seed、四臂或训练预算。
- 运行时模型/数值代码哈希与 raw 内一致：`rl/shared_pool.py` = `62a89cc33c6e5910828c6e0f06ab7f8bc7557438dbd2c132bc82ee3d01f8d911`，`rl/resident.py` = `38ce129ec533370e424742c09e39405991ded041a99101e188332dbd25d43ab2`。
- 运行时 `experiments/bench/shared_pool.py` 哈希保存在 raw。最终离线检查/报告版为 `a356726c781a7d3eff5ea9b3c02376be4237f787635447553d7c78346ff84f27`；运行后变化仅为单个 KV 释放判定和报告扩展，没有重跑或改写事件测量。

## 实际复核

```text
020: isolation, four arms, events, samples, quality, device seconds, and cleanup agree
Ran 11 tests in 0.664s — OK
Ran 13 existing resident/dynamic RL tests in 1.258s — OK
py_compile exit 0
```

`verification.log` 保存最终命令输出；`cmd.txt` 保存命令。检查覆盖预注册轮转、真实独立 online 标记、基础权重初末哈希与存储交集、optimizer ownership、逐请求输出/TTFT/SLO/KV release、逐批样本奖励/版本/设备/AdamW、五次留出质量、MPS lease 不重叠、设备秒汇总和终态资源。

直接复核还确认：8 条在线输出跨 8 个 run 逐 token 一致，16 个 RL 样本位置的输出一致；所有 run generated=accepted=consumed=16、有效优势样本=8、AdamW=2、lag=0，五次留出分数均为 0.125。CPU learner 与 MPS learner 的最终 adapter 哈希分为两组，不能声称最终权重逐位一致。

## 开发失败与最终校验修正

`invalid/` 保留全部开发记录，均不纳入有效重复：LoRA `.base` 名称导致基础摘要误判、KV 地址未包含设备、未诊断的 KV 防护、Python tensor id 复用，以及最终校验器的失败版 raw/log。

有效 8-run 测量完成后，首个最终校验错误地要求每个请求释放 KV 时全局 `active_after=0`；并发另一设备的合法 KV 使该条件失败。修正为检查本 cache `released=true`，终态仍要求全局 `active_kv=0`。同一份 raw 随即通过完整 `validate()`。原始失败 verdict 和 `runtime.log` 保存在 `invalid/final-validator/`；最终 raw 仅修改 verdict/failure 元数据，测量字段未改。

## 限制

- 两轮在线 SLO 全部满足、合格吞吐相同，不证明普适 SLO 优势。wall 受 45 秒长请求到达点支配，不能作为训练速度排序。
- online-priority 没有实际 MPS learner 回收重叠，保留 0 触发；idle-borrow 与 elastic-shared 已实际借用/回收。
- `post_cleanup` 是函数内快照，MPS current/driver 非零值原样保留，不宣称进程退出后的字节级释放。终态守恒依据活动 KV、队列和租约计数。
- 本单元没有故障注入、TTL 重派、checkpoint/resume、跨机执行或 ring 在线路径。S20-2 留待下一单元。
