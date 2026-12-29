# 015 稀缺设备策略反例与消融

反例与消融为标准库离散事件**仿真**，每请求仅用一个设备。真机部分只读复核 OnlineB 已完成的冻结画像与独立留出，未补跑新策略。

## 稀缺类型与可见性

- 硬容量稀缺 `I-hard`: 可执行=['node-b']；可满足 TTFT=['node-b']。
- 软稀缺 `I-soft`: 可执行=['node-a', 'node-b']；可满足 TTFT=['node-b']。

同刻竞争时，批任务占用 node-b 的计数外部性为 0 ms，机会成本为 300 ms；两者 required_devices 均为空，证实原计数遗漏软稀缺。

batch-only 与 future 首次选择分别为 `c-standalone-node-b` / `c-standalone-node-b`，一致=True；future 首次可见集合=['B-soft']。同刻 competition 仅作为 future 的事后反事实。

## 同轨迹单因素对照

order-only 只改选序；placement-only 固定 FCFS 队首、只改 EFT 放置；joint 同时改变两者。λ=20 是离线敏感性值，不是校准参数。


### low-load

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 0/1 | 0.0000 | 3150 | 0 | 3.510 | 0.290 |
| order-only-slo-aware | 0/1 | 0.0000 | 3150 | 0 | 3.510 | 0.251 |
| placement-only-fcfs-eft | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.821 |
| joint-count-risk-on | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.318 |
| joint-opportunity-risk-on | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.524 |
| joint-none-risk-off | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.296 |
| joint-none-risk-on | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.289 |
| joint-count-risk-off | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.309 |
| joint-opportunity-risk-off | 1/1 | 0.1218 | 2100 | 0 | 2.340 | 0.511 |

### competition

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 1/1 | 0.3115 | 2100 | 0 | 2.440 | 0.356 |
| order-only-slo-aware | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.330 |
| placement-only-fcfs-eft | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.338 |
| joint-count-risk-on | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.411 |
| joint-opportunity-risk-on | 1/1 | 0.3115 | 2100 | 0 | 2.440 | 0.804 |
| joint-none-risk-off | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.399 |
| joint-none-risk-on | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.402 |
| joint-count-risk-off | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.428 |
| joint-opportunity-risk-off | 1/1 | 0.3115 | 2100 | 0 | 2.440 | 0.786 |

### burst

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 4.326 |
| order-only-slo-aware | 1/4 | 0.1488 | 6360 | 4280 | 15.700 | 4.231 |
| placement-only-fcfs-eft | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 4.869 |
| joint-count-risk-on | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 10.295 |
| joint-opportunity-risk-on | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 20.636 |
| joint-none-risk-off | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 9.619 |
| joint-none-risk-on | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 9.588 |
| joint-count-risk-off | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 9.603 |
| joint-opportunity-risk-off | 0/4 | 0.0000 | 6660 | 200 | 13.000 | 21.750 |

### reverse

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 0/1 | 0.0000 | 3150 | 0 | 3.510 | 0.245 |
| order-only-slo-aware | 0/1 | 0.0000 | 3150 | 0 | 3.510 | 0.251 |
| placement-only-fcfs-eft | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.258 |
| joint-count-risk-on | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.306 |
| joint-opportunity-risk-on | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.532 |
| joint-none-risk-off | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.339 |
| joint-none-risk-on | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.295 |
| joint-count-risk-off | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.292 |
| joint-opportunity-risk-off | 1/1 | 0.2326 | 2100 | 0 | 2.340 | 0.515 |

### future

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 1/1 | 0.3114 | 2100 | 0 | 2.440 | 0.241 |
| order-only-slo-aware | 1/1 | 0.3114 | 2100 | 0 | 2.440 | 0.242 |
| placement-only-fcfs-eft | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.237 |
| joint-count-risk-on | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.288 |
| joint-opportunity-risk-on | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.505 |
| joint-none-risk-off | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.284 |
| joint-none-risk-on | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.280 |
| joint-count-risk-off | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.283 |
| joint-opportunity-risk-off | 0/1 | 0.0000 | 3150 | 0 | 3.410 | 0.516 |

### hard-capacity

| arm | 交互达标 | 合格吞吐/s | 交互 max TTFT ms | 批 max wait ms | 设备秒 | 决策总耗时 ms |
|---|---:|---:|---:|---:|---:|---:|
| fcfs-firstfit | 4/5 | 0.5827 | 2780 | 0 | 12.945 | 1.568 |
| order-only-slo-aware | 4/5 | 0.5827 | 2790 | 0 | 12.945 | 1.510 |
| placement-only-fcfs-eft | 4/5 | 0.5827 | 2780 | 0 | 12.945 | 1.754 |
| joint-count-risk-on | 4/5 | 0.5827 | 3420 | 0 | 12.945 | 2.957 |
| joint-opportunity-risk-on | 4/5 | 0.5827 | 2790 | 0 | 12.945 | 5.338 |

## 机会成本、风险与逐请求归因

机会成本定义为所有已到达且仍排队任务的 `Σ(新增预计完成等待 + 新增 SLO/deadline 超限)`；两项分别保留在 estimate.params。评分仍是 `finish + λ·externality + μ·risk`，不读取未来到达。

同刻 competition 的 count → opportunity 逐请求变化：

| task | count TTFT | opportunity TTFT | Δms | 达标变化 |
|---|---:|---:|---:|---|
| B-soft | 200 | 300 | +100 | True → True |
| I-soft | 3150 | 2100 | -1050 | False → True |

负结果：burst 中 opportunity 仍为 0/4 达标，决策总耗时由 count 的 10.295 ms 增至 20.636 ms；order-only 虽达到 1/4，但批任务最长等待由 200 ms 增至 4280 ms，设备秒由 13.000 增至 15.700。

5 条软稀缺轨迹 × 3 种 externality 下，risk on/off 的决策序列变化数为 0；本轮 risk 机制未改变选择，不能把收益归给它。所有轨迹均配置 60 s 饥饿上限， starvation_caps=0，未触发。

完整 3×2 externality/risk 消融、逐请求受益/延迟、预测记录和原始事件见 `raw/policy_eval_v1.json`。决策耗时含候选刷新与同次调度 pass 的选择，使用 `perf_counter`，仅为本机离线开销。

## 预测与校准边界

real-machine signed errors are in online.errors; simulator self-consistency is separate
未触发、无差异与负收益均保留在原始表，不据仿真自洽误差宣称真机预测准确。

## OnlineB 真机冻结画像与独立留出

来源 `reports/015-online/raw/online_v2.json`；CPU/MPS 共享物理内存，两轮交错。下表是 B 实际执行，不包含未实测的 opportunity 新臂。

| split | policy | 交互达标 mean | 合格吞吐/s mean | 批 max wait mean ms | 设备秒 mean | 决策总耗时 mean ms |
|---|---|---:|---:|---:|---:|---:|
| calibration | cost-aware-eft | 0.50 | 0.050 | 144.20 | 1.913 | 0.849 |
| calibration | fcfs-firstfit | 0.50 | 0.050 | 78.41 | 2.072 | 0.803 |
| calibration | l1-joint | 1.50 | 0.150 | 3.49 | 1.821 | 0.745 |
| holdout | cost-aware-eft | 0.50 | 0.050 | 41.12 | 2.039 | 0.694 |
| holdout | fcfs-firstfit | 1.00 | 0.100 | 2.73 | 1.924 | 0.686 |
| holdout | l1-joint | 1.00 | 0.100 | 5.46 | 1.634 | 0.642 |

| split | device | service n / bias / MAE ms | TTFT n / bias / MAE ms |
|---|---|---:|---:|
| calibration | all | 36 / -38.87 / 44.76 | 36 / -18.56 / 20.63 |
| calibration | cpu | 13 / -46.63 / 47.44 | 13 / -20.08 / 21.51 |
| calibration | mps | 23 / -34.48 / 43.25 | 23 / -17.70 / 20.14 |
| holdout | all | 36 / -31.73 / 40.68 | 36 / -25.81 / 30.56 |
| holdout | cpu | 14 / -2.94 / 19.44 | 14 / 1.97 / 8.71 |
| holdout | mps | 22 / -50.06 / 54.20 | 22 / -43.49 / 44.47 |

These are the three policies OnlineB actually ran. Opportunity-cost and new ablation arms have no real-machine holdout execution; simulation self-consistency is reported separately.

## B 的稳定调用入口

`sim.joint.policy_api.StandalonePolicy(pool, model_key, policy=..., externality_mode="opportunity")`，每次调用 `decide(pending, now_ms, active=...)`。返回 `entry_index`、`candidate`、`decision_id`、`reason_codes`、`decision_basis`（own service / externality / risk / λ / μ）、绝对 `predicted.start_ms/first_token_ms/finish_ms` 与 `decision_ms`。只枚举 standalone，且只使用调用方已经放入 pending 的请求；执行器仍负责到达、资源提交、完成与释放。

## 实际验证命令与结果

- `python3 -B -m unittest -q sim.tests.test_joint_engine sim.tests.test_joint_policies sim.tests.test_joint_replay sim.tests.test_joint_cost sim.tests.test_joint_candidates sim.tests.test_joint_scarcity sim.tests.test_joint_policy_api sim.tests.test_joint_online_analysis`：**Ran 116 tests，OK**（1.215 s）。
- `python3 -B -m sim.cli joint-policy-eval --online-raw reports/015-online/raw/online_v2.json --out reports/015-policy/raw/policy_eval_v1.json --summary reports/015-policy/summary.md`：**traces=6、每软稀缺轨迹 9 arms，online=audited**。原始记录含完整逐请求事件、候选、决策依据、预测/实现、受益/延迟归因和决策开销。
- 首批离线阶段未运行全仓测试、全量 benchmark 或新真机性能实验；后续第三轮 A+B 冻结真机联调见下节。

## 第三轮：冻结参数的 A+B 真机联调

### 参数选择与隔离

`joint-policy-freeze` 只读取 B 的独立冻结画像和 calibration 轨迹，预先声明 λ∈{0,1,5,20}、μ=0.5，依次最大化交互达标数、最小化批最长等待、设备秒和 λ。Opportunity 在 λ=0 时达到 **2/2、batch wait=0 ms**；λ=1/5/20 均为 **0/2、batch wait=75 ms**，因此冻结 **opportunity λ=0、μ=0.5、max_group=1、starvation_cap=60000**。λ=0 实质关闭 externality 对评分的贡献。输入和全部选择行见 `raw/policy_calibration_input_v1.json`、`raw/policy_freeze_v1.json`。

原 online_v2 holdout 已用于此前的预测误差审计，不再作为调参后的盲验。B 在冻结后构造不同的 `policy-holdout`，先跑 calibration 验证 StandalonePolicy，再跑冻结配置；未重跑原 holdout，未根据新留出回改参数。

### 新独立 policy-holdout 真机结果

单 Mac CPU/MPS 共享物理内存，进程内单调时钟；每臂两次交错，统一观察窗口 10 s。以下为 A 从逐请求记录独立复算的均值，不采用 B 的汇总值。

| arm | 交互达标均值 | 合格吞吐/s | 批最长等待均值 ms | 设备秒 | 决策总耗时均值 ms |
|---|---:|---:|---:|---:|---:|
| FCFS+first-fit | 0.5 | 0.05 | 116.513 | 2.166 | 0.963 |
| FCFS+EFT | 0 | 0 | 176.887 | 2.139 | 0.869 |
| L1 reference（count λ=1） | 1 | 0.1 | 69.954 | 2.052 | 0.898 |
| joint count（λ=0） | 1 | 0.1 | 69.488 | 2.103 | 0.844 |
| joint opportunity（λ=0） | 1 | 0.1 | 70.363 | 2.086 | 1.496 |

count 与 opportunity 在 7 请求×2 次的 14 个配对中设备决策全部相同；λ=0 时 externality 不生效，达标相同是预期结果，不把运行波动归因为机制。Opportunity 决策总耗时相对 count 增加约 77%，没有对应决策或达标收益。**真机同序列只证明 StandalonePolicy 闭环和额外开销，不是机会成本机制有效性的正证据。** 两轮小样本不证明策略排名稳定。

Calibration 真机链路的 count/opportunity 达标均值为 2/1.5，但二者同样使用 λ=0，差异不能归因于算法；FCFS/EFT/L1-reference 参考及逐请求记录均保留在 raw。

### 预测误差、协调与独立验收

- 新留出 5 臂×2 次共 70 条完成请求：service predicted−actual bias/MAE=**-25.38/26.93 ms**；TTFT bias/MAE=**-14.35/15.25 ms**。
- B raw：`reports/015-online/raw/policy_online_v1.json`；A 复算：`raw/policy_online_audit_v1.json`，20 runs、`recomputed-pass`、0 validation errors、终态无占用、新留出与原留出不同。
- Mac 性能运行 holder=OnlineB、peer=RLQualityC，运行后释放。协调原文赛后补录于 B raw/`policy_summary.md`，无可用时间戳；未改动性能测量。
- 实际 B 命令：`python3 -B -m experiments.bench.resident --policy-freeze reports/015-policy/raw/policy_freeze_v1.json --profile-source reports/015-online/raw/online_v2.json --out reports/015-online/raw/policy_online_v1.json --repeats 2 --observation-window-ms 10000`。
- A 复算命令：`python3 -B -m sim.cli joint-policy-online-audit --online-raw reports/015-online/raw/policy_online_v1.json --original-raw reports/015-online/raw/online_v2.json --freeze reports/015-policy/raw/policy_freeze_v1.json --out reports/015-policy/raw/policy_online_audit_v1.json`。
- A+B 组合定向测试（完整命令见 cmd.txt）：**Ran 128 tests，OK**；B 最终 `experiments.bench.tests.test_resident sim.tests.test_joint_policy_api`：**12 项 OK**。
- 上述为 A+B 联调时的范围；C 交付后的最终三线验收见下节。

## 最终三线集成验收

### C 证据直接复核

直接读取 `reports/018-quality/three-arm-seeds7-17-27-target025-20261229-v2/{preregistration.json,runtime-note.md,raw/run.json}` 及首个无效目录的 `invalid.md`，不是只采信汇总转述。独立断言结果：

- 预注册协议、目标 0.25、seed 7/17/27、臂、12 批×4 题×4 采样和实际轮转顺序一致。
- 9 runs 各 192 样本、48 个不重复训练数对、固定 32 题留出交集 0；同 seed 三臂初始 adapter 一致。
- 每个质量评估点 32 题逐条 `reward == (parse_ok && parsed == answer)`，平均与记录 score 一致；serial/static/pipeline 达标均为 2/3，首次达标时间与 C 汇总一致，pipeline 最大 lag=1。
- serial seed 7 从 3/32 升至 7/32。三臂 seed 7 均未达标；没有删除未达标运行。
- seed 17 pipeline 的 Metal command buffer/GPU hang 保留，更新阶段 20349.7 ms；该次不是干净性能排序证据。每对仅一次且达标用时方向不一致，不宣称流水普适加速或质量优势。
- 首个 `three-arm-seeds7-17-27-target025-20261229/` 因复用 seed 7 训练题无效，目录保留且不纳入比例、用时或性能结论。

### 最终检查

- A/B/C 组合命令（见 cmd.txt）：**Ran 143 tests in 2.667s，OK**。
- `python3 -B -m rl.resident --check`：`018: recorded arms, judgments, versions, and summary agree`。
- `python3 -B -m rl.resident --check --out reports/018-quality/serial-seed7-20261229`：同样通过。
- `python3 -B -m rl.resident --check --out reports/018-quality/three-arm-seeds7-17-27-target025-20261229-v2`：同样通过。

### 共享文档与后续边界

已更新 `docs/specs/README.md`、015 spec/tasks、018 spec、`docs/METRICS.md` §15.8 和根 `docs/thesis/plan.md` 第三节；blueprint.md 未改，C 实现/raw 未改。

- **016 可启动**：本机请求级实测已复核；下一步验证独立跨机执行、真实交接/协作、隔离、释放与重派。正 λ 机会成本和跨机协同收益仍未验证。
- **019 可启动**：质量可测且预注册三臂可信；开始动态阶段放置、背压、配额、租约、陈旧样本、重派与恢复。扩大预算或性能排序须重新预注册、增加重复并隔离 GPU hang。
- **020 暂不启动**：016 与 019 尚未分别证明资源让渡、收回和恢复，不做弹性共享性能结论。
- 其余缺口：策略排名重复性、RL 跨任务/跨机收敛、流水质量优势、GPU hang 根因与性能影响；不做 021 广泛外推。
