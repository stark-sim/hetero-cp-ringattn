# 007 rl-scheduling — 技术方案

## 0. 总体思路

零 Rust 改动；新建 `rl/` Python 包（本地编排器纯 stdlib；远程训练/生成脚本跑在 white/laptop）+ `scripts/run_e6_rl_scheduling.sh`；新 schema（`rl-audit-v0` / `rl-event-v0` / `rl-run-v0`）与 002 的 `bench-event-v1` 并列，不改既有 schema；沿用 `experiments/bench` 约定（`meta.data_source`、相对路径 raw、缺 raw 写 skipped 不崩、诚实边界）。

```
PHASE=audit    probe white/laptop/local-mlx/pearl + base 任务 pass rate → raw/rl_backend_audit.json (rl-audit-v0)
PHASE=e6       三臂实跑 A/B/C → raw/rl_e6_{a,b,c}.json (rl-run-v0) + raw/rl_{a,b,c}_events.jsonl (rl-event-v0)
PHASE=analyze  派生 metrics + 渲染 → reports/007-rl-scheduling/{summary.md,cmd.txt}
PHASE=all      audit -> e6 -> analyze (SKIP_AUDIT=1 / SKIP_E6=1 重用已有 raw)
```

`raw/` 落 `reports/007-rl-scheduling/raw/`（被 `.gitignore` 的 `reports/**/raw/` 忽略，不入库）。

## 1. rl/ 模块结构

| 模块 | 职责 |
|---|---|
| `rl/__init__.py` | 常量（`AUDIT_SCHEMA_VERSION="rl-audit-v0"`、`EVENT_SCHEMA_VERSION="rl-event-v0"`、`RUN_SCHEMA_VERSION="rl-run-v0"`、`DATA_SOURCE="measured:e6-rl"`、默认超参） |
| `rl/events.py` | `rl-event-v0` 事件构造与 `validate_event` 校验（kind 白名单、必填字段、单调 seq） |
| `rl/scheduler.py` | 版本/租约/样本队列/staleness 过滤/角色配额（纯 stdlib 状态机，可单测） |
| `rl/task.py` | 合成任务（prompt 生成、答案解析、reward 计算；确定性 seed） |
| `rl/audit.py` | 主机/依赖/模型探测 + 可学习性抽样 → audit json |
| `rl/probe_learnability.py` | 远程可学习性探测脚本（经 ssh base64 下发；greedy 32 eval × 3 变体） |
| `rl/remote.py` | ssh/scp 封装（BatchMode、ConnectTimeout、超时重试一次、仓库/产物同步） |
| `rl/learner.py` | 远程 learner 脚本（transformers+peft：LoRA GRPO-lite，一步/多步 + publish version） |
| `rl/rollout.py` | 远程 rollout worker（CUDA：transformers+peft 加载 adapter 生成） |
| `rl/rollout_mlx.py` / `rl/adapter_convert.py` | 本机 MPS/MLX rollout（`mlx_lm` 或纯 mlx）+ PEFT→MLX LoRA 转换（仅当 FR-701 判定 MPS restored） |
| `rl/e6.py` | 三臂编排：A co-located / B 解耦 / C 异构（+降级逻辑）；事件聚合 → `rl-run-v0` |
| `rl/report.py` | 读 raw → `summary.md`（6 节）+ `cmd.txt` |
| `rl/cli.py` | `python3 -m rl.cli audit|e6|report` |
| `rl/tests/test_*.py` | 单测（事件校验、调度状态机 lease/staleness/quotas、任务 reward、audit 选择逻辑、aggregate、report 渲染、mock 编排） |

`scripts/run_e6_rl_scheduling.sh` 只做 phase 编排 + 环境快照（调 `python3 -m rl.cli ...`），bash 3.2 兼容，与 009/010 脚本风格一致。

## 2. 任务与 reward（FR-703，`rl/task.py`）

- prompt：`Compute {a} + {b}. Reply with the integer only.`，`a,b ∈ [10, 99]`，seed=7 固定；train 64 条（16 条/step × 4 轮）+ eval 32 条（固定）。
- 生成：`max_new_tokens=8`；rollout `temperature=0.8, top_p=0.95, G=4/条`；eval greedy。
- reward：取 completion 中**最后一个**整数 `n`（base 模型会回显算式，如 ` 14 + 86 = 100`，首个整数是回显操作数 a；S7-1 实测修正）；`n == a + b` → 1.0，否则 0.0（无法解析记 `parse_ok=false`）。
- 可学习性（FR-701）：audit 对 base 模型在 32 条 eval prompt 上 greedy 生成（`max_new_tokens=8`），变体依次 `two_digit_add [10,99]` → `small_add [0,20]` → `single_digit_add [0,9]`，选第一个 `0 < pass_rate < 1` 的变体；结果写入 audit JSON 与 `rl-run-v0.meta`。**2026-12-25 audit 实测**：two_digit_add 0.000（8 token 被算式回显截断）、small_add 0.219（7/32）、single_digit_add 0.438（14/32）→ 选定 `small_add`（signal=true）。
- 1.5B：权重不存在 → `model_1_5b: not_available`，不阻塞（验收以 0.5B 为准）。

## 3. 调度原语（FR-702，`rl/scheduler.py`）

状态：`current_version`、`versions: {v: manifest}`、`leases: {lease_id: {version, worker_id, prompts, ttl, state}}`、`queue`（样本）、`max_staleness`。

- `publish_version(manifest)`：仅 learner 调用；`v = current_version + 1`，记 `version_publish`。
- `grant_lease(worker_id, prompts, ttl)`：绑定 `current_version`，记 `lease_grant`；返回 `{lease_id, version}`。
- `release_lease(lease_id)`：记 `lease_release`。
- `ingest(sample)`：`lag = current_version − sample.policy_version`；`lag ≤ max_staleness` → accepted；否则丢弃并记 `sample_discard_stale`（含 `lag`）。
- `quota`：每臂 `{role: quota}`；A 臂 `colocated` 1 slot（串行）；B/C 臂 `rollout` = N workers、`learner` = 1 slot、`prompts_per_step` 批量。
- 事件全部带 `ts_ms`（相对 run 起点）与 `seq`，落 `rl-event-v0` JSONL。
- 确定性：同 events 输入 → 同 metrics 输出（聚合纯函数，可单测）。

## 4. 三组对照编排（FR-703，`rl/e6.py` + 远程脚本）

统一超参（`rl/__init__.py`）：`MODEL="Qwen2-0.5B"`、`STEPS=16`、`PROMPTS_PER_STEP=16`、`GROUP_SIZE=4`、`MAX_NEW_TOKENS=8`、`MAX_STALENESS=2`、LoRA `r=8, alpha=16, targets=[q_proj,k_proj,v_proj,o_proj], lr=1e-4, AdamW`、`eval_every=4`。

- **A co-located 同构**（`rl/colocated_worker.py` 在 white 4090 单进程）：
  - step=1..16：加载当前 adapter（step 1 为 base）→ 16 prompt × G=4 生成 → reward → 组相对优势 → LoRA 更新一步 → 保存/发布 v(step+1)（下一 step 重新加载）。
  - staleness 恒 0；`learner_busy_ms` 只计更新阶段；rollout 与 learner 串行占同一 GPU，window = 全循环 wall。
  - 事件流由本进程写 `raw/rl_a_events.jsonl`。
- **B 解耦同构**（laptop 4060 rollout ∥ white 4090 learner）：
  - 编排器（本地）发布 v0（base 空 manifest）→ 启动 laptop rollout 循环与 white learner 循环（后台 ssh 进程）：rollout 持续拉取当前版本 adapter → 对下发 prompt 批生成 → 追加 `samples.jsonl`；learner 消费样本直到凑满一批 → 过滤 staleness → GRPO 步 → 发布 v+1。
  - 主机间无共享 FS：编排器经 scp 拉/推 `samples.jsonl` 增量与 `versions/v{n}/`（adapter + manifest）；prompt 分配为确定性序号轮转。
  - 异步在途产生 lag：样本带 `policy_version`，learner 按 `max_staleness=2` 过滤；版本发布后 rollout 下一次拉取 adapter 用新版本。
  - 若实测时序导致 staleness 分布不含 >K（未触发 discard）→ 如实记录分布与原因，不人为制造。
- **C 解耦+异构 rollout**：
  - rollout 池 = 并发两个 rollout worker：laptop 4060（CUDA）+ 本机 MPS/MLX（若 audit restored）；两者消费同一版本序列、各分一半 prompt 批；learner 在 white 4090；`max_staleness=2`。
  - MPS 路径：`rl/rollout_mlx.py` 用 `mlx_lm`（或纯 `mlx.core` 最小 forward）加载 Qwen2-0.5B + 转换后 LoRA（`rl/adapter_convert.py`：去 `base_model.model.` 前缀、`lora_A/lora_B` → `lora_a/lora_b`、权重转置；转换后用数值 smoke 校验）。
  - 若 S7-1 判定 MPS 环境 blocked 且无法修复 → 按 FR-701 降级：C 臂 = CUDA 跨设备（laptop 4060 + white 4090 轮转承担 rollout，learner 让出窗口）并标「设备异构非后端异构」；若 pearl HIP 可用则优先 HIP 异构。**S7-1 audit 实测**：干净 venv `~/.venv-rl-mlx`（uv，mlx_lm 0.32.2 + transformers 5.27.1）恢复 MPS/MLX（load+generate smoke 输出 `3 + 5 = 8`）→ C 臂按原计划 CUDA + MPS；pearl HIP 也 restored（ROCm torch 2.13 + peft 0.19.1 + `repo models/Qwen2-0.5B`）记录为备选/降级候选；三臂均 restored。
  - 输出 `raw/rl_c_events.jsonl` + `raw/rl_e6_c.json`。
- 降级/blocked 决策一律写入 `rl-run-v0.meta.degrade_notes` 与 audit JSON，报告 §5 复述。

## 5. 指标派生（`rl/e6.py` aggregate → `rl-run-v0`）

- 从 events 计算：
  - `window_ms` = 末事件 ts_ms − 首事件 ts_ms；
  - `counts` = rollout_start / rollout_finish / sample_discard_stale / learner_step_start / learner_step_finish / version_publish / lease_grant / lease_release 计数；
  - `samples_per_s = accepted / (window_ms/1000)`（`accepted = rollout_finish − discard_stale`）；
  - `learner.busy_ms` = Σ(learner_step_finish − learner_step_start)；`learner_utilization = busy_ms / window_ms`；
  - `staleness`：每 accepted 样本 `lag = consume_version − sample.policy_version`（consume_version 取所在 `learner_step_start.version`）→ max/mean/p50/p90/histogram（key 字符串）；
  - `reward.curve`：每 step `train_reward_mean`；eval 步（每 4 步）`eval_reward`（greedy pass rate）；
  - `data_source = "measured:e6-rl"`；`meta` 含 model / lora / params / env（learner host/device、rollout workers host/device/backend）/ degrade_notes / commit。
- JSON 落 `raw/rl_e6_<arm>.json`；事件流落 `raw/rl_<arm>_events.jsonl`。

## 6. 报告（FR-704，`rl/report.py`）

- 读 `raw/rl_backend_audit.json` + `raw/rl_e6_{a,b,c}.json`（缺 → 「skipped：未找到 raw」，不崩）；渲染 `reports/007-rl-scheduling/summary.md`（6 节）+ `cmd.txt`（命令/环境/关键结果摘要），报告含 commit、raw 相对路径与 sha256。
- `docs/METRICS.md` §13「E6 RL 调度口径（007-rl-scheduling）」：schema（rl-audit-v0 / rl-event-v0 / rl-run-v0）、任务与 reward 定义、staleness 定义（版本滞后）、learner 利用率定义、三臂语义、诚实边界（小规模、n=1、无 RL 算法创新、跨设备非因果、降级说明）。
- 000 tasks M3.1/M3.2 勾选 + 注记（S7-Z）。

## 7. 验证命令

- 单测：`python3 -m unittest discover -s rl/tests -p 'test_*.py' -v`；既有 `python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'`（≥166 不回归）+ `python3 -m unittest discover -s sim/tests -p 'test_*.py'`（168 不回归）。
- 编译：`python3 -m py_compile rl/*.py rl/tests/*.py experiments/bench/*.py sim/*.py`。
- 脚本：`bash -n scripts/run_e6_rl_scheduling.sh`；`PHASE=audit|e6|analyze|all` exit 0。
- 零 Rust：`git diff 3a48eaa..HEAD -- rust/` 为空（3a48eaa = 010 S10-Z graph close）。

## 8. 风险与回退

- **MLX rollout（C 臂）**：本机 `~/.venv-vllm-metal` 的 mlx_lm 被坏 torch 阻断 → S7-1 已用干净 venv `~/.venv-rl-mlx` 恢复（mlx_lm 0.32.2，load+generate smoke 通过）→ 不降级；若 S7-3 adapter 转换/加载失败再按 FR-701 降级 CUDA 跨设备或 pearl HIP（ROCm torch+peft 已 restored，模型在 repo `models/Qwen2-0.5B`）。
- **transformers v5（5.16.1）+ peft 0.20 API 差异**：生成/LoRA 接口以该版本为准；S7-3 先做远程 smoke（单 prompt 生成 + 单步 LoRA 反向）再跑全臂。
- **laptop 4060 8GB**：0.5B 推理 ~1–2GB 可容纳；S7-1 audit 记录 laptop 各 env 均无 peft（torch 2.13/2.11 + transformers 5.14.1 + cuda 可用，rollout_env=`vllm-v1`）→ S7-3 需 pip 安装 peft 或手写 LoRA 注入；均不可用则 B 臂 rollout 也落 white 同机分时并如实标注（不得静默改口径）。
- **GRPO 无梯度（组内 reward 全同 std=0）** → 由可学习性 audit 选题目难度；仍全同则 advantage=0 步如实记录。
- **样本/适配器跨主机搬运**：ssh/scp 轮询 + 增量 jsonl；超时/丢样本 → 编排器重试一次并记事件，不静默。
- **时间预算**：单臂 16 step 预计分钟级（0.5B / 4090）；若慢则降到 8 step 并记录。
- **staleness 未触发 discard**：如实写明分布与配额/速率平衡，不人为制造。
