# 018 质量复核与预注册三臂对照

本目录全部为本机真实模型实测与离线复算，不是仿真或估计。旧 `reports/018-resident-rl/` 未改写。B/C 的真实模型性能运行错峰执行；v2 在 B 明确释放 Mac 性能锁后启动。

## 1. 全零来源与逐题判分

旧档复核见 [zero-baseline.md](zero-baseline.md)：旧 serial 并非所有采样奖励为零，36 个采样中有 4 个正确答案、8 个非零优势样本和 2 次 AdamW 更新；全零的是仅 8 题的贪心留出评估。9 个采样组中 7 组奖励全零、2 组奖励混合，全零组因组内标准差为零而不产生优势。33/36 个采样达到 8-token 上限，常见失败是在等号或操作数后截断。旧 raw 未保存贪心评估文本，新协议已补齐。

新 raw 对每个样本保存生成文本、prompt/output token、终止与截断、最后整数、答案、奖励、解码方式和组内优势。每个运行目录的 summary.md 给出最终留出逐题表及采样失败样例，raw/run.json 保存全部失败，不只保存展示样例。

## 2. 固定留出集与隔离证明

留出集由 `small_add` 固定 seed `20261229` 生成，训练 seed 为 7/17/27 时均使用同一组 32 题；训练题先生成时排除这些有序数对。规范化留出 JSON 的 SHA256 为：

```text
5517a8210d34f1f78157f9ebec04bbd18cf26857fbe704ca961679360ba313fd
```

离线从 raw 配置重新生成并逐 seed 复算：

| seed | 训练出现次数 | 不同训练数对 | 与留出交集 | 三臂初始适配器数 | 每臂样本 |
|---:|---:|---:|---:|---:|---:|
| 7 | 48 | 48 | 0 | 1 | 192 |
| 17 | 48 | 48 | 0 | 1 | 192 |
| 27 | 48 | 48 | 0 | 1 | 192 |

`small_add` 只有 441 个有序数对；本预算无重复。32 题留出后训练池为 409 对，超过时必须显式 `--allow-repeat`，每轮池内无重复、耗尽后才进入下一轮，raw 记录不同数对和重复出现次数。相关边界与隔离回归在 `rl.tests.test_task`。

## 3. 串行质量信号

[serial-seed7-20261229/summary.md](serial-seed7-20261229/summary.md) 的固定间隔记录为：

| 已训练批 | 实际 AdamW 步数/版本 | 贪心留出得分 |
|---:|---:|---:|
| 0 | 0 | 3/32 = 0.09375 |
| 4 | 2 | 3/32 = 0.09375 |
| 8 | 6 | 4/32 = 0.125 |
| 12 | 9 | 7/32 = 0.21875 |

共 192 个采样、92 个非零优势样本；25/48 组奖励全零，没有全一组，3 个无信号批跳过更新。采样得分与贪心评估分列。该可复核质量变化触发了下一阶段，而不是继续扩大无信号训练。

## 4. 预注册多种子三臂结果

运行前写入 [preregistration.json](three-arm-seeds7-17-27-target025-20261229-v2/preregistration.json)：目标固定为贪心留出得分 ≥ 0.25，seed 7/17/27，每臂每 seed 12 批 × 4 题 × 4 采样 = 192 样本，不提前停止。按 seed 交错并轮转臂顺序；同 seed 三臂初值相同，组内 AdamW 连续。static 与 pipeline 均为 CPU 采样 + MPS learner，检验同设备重叠代价。

完整结果见 [v2 summary.md](three-arm-seeds7-17-27-target025-20261229-v2/summary.md)。

| 组 | 达标比例 | 达标运行首次观测用时 | 未达标运行 |
|---|---:|---|---|
| serial | 2/3 | seed 17: 18223.4 ms；seed 27: 17792.5 ms | seed 7，最终 0.21875 |
| static | 2/3 | seed 17: 31793.2 ms；seed 27: 26562.6 ms | seed 7，最终 0.21875 |
| pipeline | 2/3 | seed 17: 33079.1 ms；seed 27: 22942.2 ms | seed 7，最终 0.15625 |

首次达标均在第 8 批评估点。用时从首次训练批开始前到达标评估结束，含中间评估，不含模型加载和初始评估；未达标运行不计算达标用时。最终质量不是单调保证：pipeline 在 seed 27 的第 8/12 批为 0.625/0.59375，seed 7 最终也低于 serial/static。流水版本差最大为 1，serial/static 为 0；实际步数每运行分别为 9–12，全部逐批记录。

### 同设备 static → pipeline 重叠对照

| seed | static 窗口 ms | pipeline 窗口 ms | pipeline 重叠 ms | 窗口差（pipeline − static） |
|---:|---:|---:|---:|---:|
| 7 | 40357.1 | 39341.0 | 7675.5 | −1016.1 |
| 17 | 48438.1 | 44938.3 | 9551.9 | −3499.8（有 GPU hang 警告） |
| 27 | 40372.4 | 34531.1 | 7742.2 | −5841.3 |

流水确有 7.7–9.6 秒重叠，但达标用时不一致：seed 17 比 static 慢 1285.9 ms，seed 27 快 3620.4 ms。seed 17 pipeline 出现 Metal command buffer/GPU hang 警告，详见 [runtime-note.md](three-arm-seeds7-17-27-target025-20261229-v2/runtime-note.md)；该次不作为干净性能排序证据。每对仅一次运行，不能从这三个窗口推断普适加速。serial 使用 MPS 采样，不能与 CPU 采样的 static 直接作纯调度归因。

## 5. 失败记录、验证与边界

首个三臂目录 [three-arm-seeds7-17-27-target025-20261229/](three-arm-seeds7-17-27-target025-20261229/) 保留为无效失败：执行器错误地对所有 seed 复用 seed 7 训练题，离线校验发现后未将其纳入结果；目标、预算和 seed 不变，仅修正训练题生成后以独立 v2 目录重跑。评估屏障处的流水版本校验也增加回归。详见该目录 invalid.md。

最终执行：

```sh
python3 -B -m unittest -q rl.tests.test_resident
python3 -B -m unittest -q rl.tests.test_task
python3 -B -m rl.resident --check
python3 -B -m rl.resident --check --out reports/018-quality/serial-seed7-20261229
python3 -B -m rl.resident --check --out reports/018-quality/three-arm-seeds7-17-27-target025-20261229-v2
```

结果：7 项 resident 测试与 8 项 task 测试通过；旧 018、新 serial 和 v2 三份 raw/汇总一致性检查均通过。命令同时记录于 [cmd.txt](cmd.txt)。

结论仅覆盖 Qwen2-0.5B、small_add、32 道固定留出题、三个 seed 和本机 192 样本预算。它证明质量可测且本预算下出现学习信号，不证明跨任务收敛、跨机收益或流水质量优势。下一步若扩大实验，应重新预注册预算/目标，并增加重复运行和 GPU hang 的隔离检查。
