# 007 rl-scheduling — E6 三组对照：co-located 同构 / 解耦同构 / 解耦+异构 rollout（RL 调度原型）

- 生成时间（UTC）：2026-12-25T13:06:49Z
- 代码基线：`9bc0387508aa256ba5730c0b7311e6612f3d8ca2`（零 Rust 改动：仅 rl/、scripts/、docs/、reports/；`rust/` 未修改）
- 输出性质：`data_source=measured:e6-rl` —— 三设备真实运行实测（white RTX 4090 / laptop RTX 4060 / local-mac Apple Silicon MLX），但为小规模单 seed（Qwen2-0.5B、16 步、samples_per_step=64、一个 learner GPU），不作显著性结论
- 脚本：`scripts/run_e6_rl_scheduling.sh`（本次 PHASE=analyze）；复跑命令与完整环境见同目录 `cmd.txt`
- 原始产物（`raw/`，已由 `.gitignore` 的 `reports/**/raw/` 忽略；本报告由 `PHASE=analyze` 从 raw 生成）：
- `raw/rl_backend_audit.json`（FR-701 环境与后端审计，sha256 `b923ba9ffe2f9f2c58fcccb087227f936c1be5533ed55b48cf1c69a466d1dc7a`）
- `raw/rl_e6_a.json`（FR-703 臂 A run，sha256 `919036f4ea9be22632a072466f9d8b94a8de77d36a8c4abc2724b0fa72a8df13`）
- `raw/rl_a_events.jsonl`（FR-703 臂 A 事件流，2128 行，sha256 `a52c2dc79419fd38106bc6c4969f77ffb66b53100f0c150107eaad20084f0f94`）
- `raw/rl_e6_b.json`（FR-703 臂 B run，sha256 `6c3de4d14510318474fb5bddab592c5ca5c33dbeefbc40407f81c3d6b33066e1`）
- `raw/rl_b_events.jsonl`（FR-703 臂 B 事件流，2224 行，sha256 `c3b9d2a84007c7ff7db818bd04b53cdba214b05c8e3fe0a7ba4f7afa94b9a7b7`）
- `raw/rl_e6_c.json`（FR-703 臂 C run，sha256 `516126b0f838f7d01d895e6a49c3ceab106a97fa349c9d7d9639655208560429`）
- `raw/rl_c_events.jsonl`（FR-703 臂 C 事件流，2272 行，sha256 `9ca492b21cb60c3e4f6eefedd93816c745ad4ffafb9a645e0011a88eca9d6a72`）
- raw 内记录 commit：audit `fd14cae` / A `2db7fc86d7205ae0a67544e366a419b299ab43ab` / B `2db7fc86d7205ae0a67544e366a419b299ab43ab` / C `2db7fc86d7205ae0a67544e366a419b299ab43ab`

## 1. 环境与后端审计（FR-701，`raw/rl_backend_audit.json`）

- schema：`rl-audit-v0`；captured_at：2026-12-25T11:56:04Z；repo_commit：`fd14cae`；model：`Qwen2-0.5B`；model_1_5b：`not_available`
- 任务：prompt `Compute {a} + {b}. Reply with the integer only.`；variants：two_digit_add [10,99] / small_add [0,20] / single_digit_add [0,9]；parse_rule：last_integer_in_completion；reward_rule：1.0 if last integer in completion == a + b else 0.0；train_n=64 eval_n=32 seed=7
- 汇总：hosts_total=4 restored=white,laptop,local-mac,pearl blocked=none；restored_backends=cuda,hip,mps；learnability variant=small_add pass_rate=0.21875 signal=true；arms A_co_located_homo=restored B_decoupled_homo=restored C_decoupled_hetero=restored

### 1.1 主机与依赖（hosts）

| host | backend | kind | role | status | gpu | learner_ready | rollout_ready | models |
|---|---|---|---|---|---|---|---|---|
| white | cuda | remote | learner+rollout (RTX 4090 24GB) | restored | NVIDIA GeForce RTX 4090, 24564 MiB, 245 MiB; | true | true | Qwen2-0.5B=yes, Qwen2.5-1.5B-Instruct=no, Qwen2.5-3B-Instruct=yes |
| laptop | cuda | remote | rollout (RTX 4060 Laptop 8GB) | restored | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 20 MiB; | false | true | Qwen2-0.5B=yes, Qwen2.5-1.5B-Instruct=no, Qwen2.5-3B-Instruct=no |
| local-mac | mps | local | non-CUDA rollout (MPS/MLX) | restored | Apple Silicon (mlx/mps) | false | true | Qwen2-0.5B=yes, Qwen2.5-1.5B-Instruct=no |
| pearl | hip | remote | non-CUDA rollout candidate (HIP) | restored | GPU[0] : Card Series: AMD Radeon RX 9060 XT; | true | true | Qwen2-0.5B=yes, Qwen2.5-1.5B-Instruct=no, Qwen2.5-3B-Instruct=yes |

- smoke：white smoke=ok `3 + 5 = 8`；laptop smoke=ok `3 + 5 = 8`；local-mac smoke=ok `3 + 5 = 8` / mlx_smoke=ok `3 + 5 = 8`；pearl smoke=ok `3 + 5 = 8`

### 1.2 落点环境（learner_env / rollout_env）

| host | role | exe | torch | transformers | peft | cuda | mlx | mlx_lm |
|---|---|---|---|---|---|---|---|---|
| white | learner+rollout | /home/stark/miniconda3/envs/comfyenv/bin/python | 2.14.0+cu130 | 5.16.1 | 0.20.0 | true | - | - |
| laptop | rollout | /home/stark/miniconda3/envs/vllm-v1/bin/python | 2.13.0+cu130 | 5.14.1 | ERR:ModuleNotFoundError | true | - | - |
| local-mac | rollout | /Users/stark_sim/.venv-rl-mlx/bin/python | ERR:ModuleNotFoundError:No module named 'torch' | 5.27.1 | - | false | ok | 0.32.2 |
| pearl | learner | /home/stark/miniconda3/envs/vllm-rocm/bin/python | 2.13.0a0+rocm7.13.0a20260416 | 5.12.1 | 0.19.1 | true | - | - |
| pearl | rollout | /home/stark/miniconda3/envs/vllm/bin/python | 2.5.1+rocm6.2 | 5.12.1 | ERR:ModuleNotFoundError | true | - | - |

- 注：`ERR:...` 表示该环境缺包；local-mac 无 torch/peft，rollout 走 mlx_lm（`rl/rollout_mlx.py`）；learner 仅在 white CUDA（手写 torch LoRA 注入，见 §5）；pearl 为 ROCm/HIP 候选环境，未用于本轮三臂。

### 1.3 可学习性探针（base task pass rate）

- 探针：status=measured；host=white；device=cuda；probe.device=cuda；eval_n=32；seed=7；max_new_tokens=8；parse_rule=last_integer；elapsed_s=4.54
- 选择：chosen_variant=small_add；chosen_pass_rate=0.21875；signal=true；reason=first variant with 0 < pass_rate < 1

| variant | range | n | n_correct | pass_rate | chosen |
|---|---|---|---|---|---|
| two_digit_add | [10, 99] | 32 | 0 | 0 |  |
| small_add | [0, 20] | 32 | 7 | 0.21875 | yes |
| single_digit_add | [0, 9] | 32 | 14 | 0.4375 |  |

- chosen variant（small_add）前 3 条样本（probe.samples）：

| prompt_id | prompt | answer | completion | parsed | correct |
|---|---|---|---|---|---|
| p000 | Compute 1 + 19. Reply with the integer only. | 20 | `1 + 19 =` | 19 | false |
| p001 | Compute 5 + 9. Reply with the integer only. | 14 | `5 + 9 = 1` | 1 | false |
| p002 | Compute 16 + 1. Reply with the integer only. | 17 | `16 + 1 =` | 1 | false |

### 1.4 三臂落点与降级（decisions.arms）

- 同构定义：same backend family (CUDA)；异构定义：cross backend family (CUDA + MPS/MLX or CUDA + HIP)

| arm | status | learner | rollout | max_staleness | degrade_notes |
|---|---|---|---|---|---|
| A_co_located_homo | restored | white/cuda (NVIDIA GeForce RTX 4090, 24564 MiB, 245 MiB;) | white/cuda (co_located_serial, shares_gpu_with_learner=true) | 0 | - |
| B_decoupled_homo | restored | white/cuda (NVIDIA GeForce RTX 4090, 24564 MiB, 245 MiB;) | laptop/cuda (peft=false) | 2 | laptop has no peft: S7-3 rollout adapter loading uses pip install peft or manual LoRA injection (arm semantics unchanged) |
| C_decoupled_hetero | restored | white/cuda (NVIDIA GeForce RTX 4090, 24564 MiB, 245 MiB;) | pool: laptop/cuda (peft=false) + local-mac/mps (mlx_lm) | 2 | - |

- C_decoupled_hetero 备注：true backend-heterogeneous rollout pool (CUDA + MPS/MLX); pearl HIP also restored (ROCm torch + peft, model via repo models/) recorded as extra candidate

## 2. 调度原语与版本/租约/staleness 机制（FR-702）

- 事件模型（`rl-event-v0`，`rl/events.py`）：8 类事件 `lease_grant` / `lease_release` / `rollout_start` / `rollout_finish` / `sample_discard_stale` / `learner_step_start` / `learner_step_finish` / `version_publish`；事件带 `seq`（从 0 起严格递增）与 `ts_ms`（非降），由 `validate_stream` 校验。
- 版本与租约：learner 每完成一步发布新 adapter 版本（`version_publish`）并递增 `current_version`；rollout 批以租约（lease）下发，租约绑定 `version` 与 `prompt_ids`（`ttl_ms` 过期回收），样本带 `policy_version`。
- staleness 与丢弃：learner 取样本时 `lag = current_version − policy_version`；`lag ≤ max_staleness`（A=0，B/C=2）接受并计入 `staleness.histogram`，否则丢弃并记 `sample_discard_stale`（`discarded_histogram` 按 lag 计数）。
- 事件流文件（`rl-event-v0`）：A `raw/rl_a_events.jsonl` 2128 行（sha256 `a52c2dc79419fd38106bc6c4969f77ffb66b53100f0c150107eaad20084f0f94`）；B `raw/rl_b_events.jsonl` 2224 行（sha256 `c3b9d2a84007c7ff7db818bd04b53cdba214b05c8e3fe0a7ba4f7afa94b9a7b7`）；C `raw/rl_c_events.jsonl` 2272 行（sha256 `9ca492b21cb60c3e4f6eefedd93816c745ad4ffafb9a645e0011a88eca9d6a72`）
- 事件流一致性：`rl.events` 重放事件流逐 kind 计数与 run json `counts` 全部一致。

### 2.1 事件计数（按 kind）

| kind | A | B | C | 合计 |
|---|---|---|---|---|
| lease_grant | 16 | 64 | 64 | 144 |
| lease_release | 16 | 64 | 64 | 144 |
| rollout_start | 1024 | 1024 | 1024 | 3072 |
| rollout_finish | 1024 | 1024 | 1024 | 3072 |
| sample_discard_stale | 0 | 0 | 48 | 48 |
| learner_step_start | 16 | 16 | 16 | 48 |
| learner_step_finish | 16 | 16 | 16 | 48 |
| version_publish | 16 | 16 | 16 | 48 |
| **events 行数（jsonl）** | 2128 | 2224 | 2272 | 6624 |

### 2.2 时间线摘要

| arm | window_ms | versions published | learner steps | mean step busy_ms | leases granted | rollout starts | discarded stale |
|---|---|---|---|---|---|---|---|
| A | 74260 | 16 | 16 | 63.12 | 16 | 1024 | 0 |
| B | 1346904 | 16 | 16 | 36519.31 | 64 | 1024 | 0 |
| C | 550465 | 16 | 16 | 33681.56 | 64 | 1024 | 48 |

### 2.3 背压、short steps 与丢弃 lag 分布

- 背压（backpressure）`hparams.backlog_limit_samples`：A 串行无并发池（mode=co_located_serial）；B 无该字段（单 lane 或背压补丁前完成）；C=128（= 2 × samples_per_step）。
- short_steps：A 无；B 无；C: step 16 n_samples 16。
- 丢弃 lag 分布（`staleness.discarded_histogram`）：A 无；B 无；C lag 3 × 48。

## 3. 三组对照表（FR-703 指标：samples/s、learner 利用率、staleness 分布、discarded、versions、window）

- 统一超参（raw `meta.hparams`）：steps=16 prompts_per_step=16 group_size=4 samples_per_step=64 max_new_tokens=8 temperature=0.8 top_p=0.95 eval_every=4；LoRA `rl-lora-v0` r=8 alpha=16 targets=q_proj,k_proj,v_proj,o_proj；lr=0.0001 seed=7 model=Qwen2-0.5B task=small_add
- 三臂差异参数：A {mode=co_located_serial, max_staleness=0, prompts_per_lease=16}；B {max_staleness=2, prompts_per_lease=4, rollout_lanes=1}；C {max_staleness=2, prompts_per_lease=4, rollout_lanes=2, backlog_limit_samples=128}

### 3.1 三臂指标对照

| arm | setup | max_staleness | window_ms | finished | accepted | discarded | samples_per_s | busy_ms | learner_utilization | staleness mean/p50/p90/max | versions | leases |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | A_co_located_homo | 0 | 74260 | 1024 | 1024 | 0 | 13.7894 | 1010 | 0.0136 | 0 / 0 / 0 / 0 | 16 | 16 |
| B | B_decoupled_homo | 2 | 1346904 | 1024 | 1024 | 0 | 0.7603 | 584309 | 0.4338 | 0.4688 / 0 / 1 / 1 | 16 | 64 |
| C | C_decoupled_hetero | 2 | 550465 | 1024 | 976 | 48 | 1.773 | 538905 | 0.979 | 1.6721 / 2 / 2 / 2 | 16 | 64 |

### 3.2 staleness 直方图（consumed 样本，按 lag）

| lag | A | B | C |
|---|---|---|---|
| 0 | 1024 | 544 | 64 |
| 1 | 0 | 480 | 192 |
| 2 | 0 | 0 | 720 |

- 丢弃样本不计入；A 为同卡串行（mode=co_located_serial，事件流由重放构造），staleness 恒 0。

### 3.3 丢弃（sample_discard_stale）

| arm | discarded_count | discarded_histogram |
|---|---|---|
| A | 0 | （无） |
| B | 0 | （无） |
| C | 48 | lag 3 × 48 |

### 3.4 派生观察（由 raw 现算，不写死）

- samples_per_s 排序：A 13.7894, C 1.773, B 0.7603；比值 a/b=18.14、a/c=7.78、b/c=0.43、c/b=2.33。
- learner 利用率排序：C 0.979, B 0.4338, A 0.0136；A 的 busy_ms 仅计 learner update（串行），B/C 的 busy_ms 含 ssh 往返与 adapter base64 传输（见 §5）。
- 远程调用（`meta.remote_calls`）：B rollout { rollout-laptop 64 calls / 1024 samples (mean 2975.95 ms, cuda/transformers) }；learner calls=16 train_ms_mean=523.19 elapsed_ms_mean=1592.06；C rollout { rollout-mac-mlx 47 calls / 752 samples (mean 2563.19 ms, mps/mlx_lm); rollout-laptop 17 calls / 272 samples (mean 2864.18 ms, cuda/transformers) }；learner calls=16 train_ms_mean=522.06 elapsed_ms_mean=1601.62。
- staleness 分布：A { lag 0: 1024 }（mean 0，max 0，0 条丢弃）；B { lag 0: 544, lag 1: 480 }（mean 0.4688，max 1，0 条丢弃）；C { lag 0: 64, lag 1: 192, lag 2: 720 }（mean 1.6721，max 2，48 条丢弃）。
- eval initial→final：A 0.21875→0.8125 (Δ +0.59375)；B 0.21875→0.8125 (Δ +0.59375)；C 0.21875→0.8125 (Δ +0.59375)；initial 全等=true，final 全等=true。
- 样本守恒：A accepted 1024 + discarded 0 == finished 1024（成立）；B accepted 1024 + discarded 0 == finished 1024（成立）；C accepted 976 + discarded 48 == finished 1024（成立）。
- 事件流重放：A 一致（2128 条事件）；B 一致（2224 条事件）；C 一致（2272 条事件）。

## 4. reward–steps 曲线（initial vs final eval reward、train mean）

- 口径：train 每步 64 条（16 prompt × group_size 4），train mean 为步内样本 reward 均值；每 4 步在固定 32 题 eval 集上评（eval_n=32，±1 题 = 0.03125 reward）；task=`small_add`。

### 4.1 eval reward（initial vs final，每 4 步）

| step | A eval | B eval | C eval |
|---|---|---|---|
| 4 | 0.21875 | 0.21875 (7/32) | 0.21875 (7/32) |
| 8 | 0.53125 | 0.8125 (26/32) | 0.21875 (7/32) |
| 12 | 0.75 | 0.8125 (26/32) | 0.8125 (26/32) |
| 16 | 0.8125 | 0.8125 (26/32) | 0.8125 (26/32) |

- A：initial=0.21875（step 4）→ final=0.8125（step 16），Δ +0.59375。
- B：initial=0.21875（step 4）→ final=0.8125（step 16），Δ +0.59375。
- C：initial=0.21875（step 4）→ final=0.8125（step 16），Δ +0.59375。

### 4.2 train reward mean 与 eval 逐步表

| step | A train | A eval | B train | B eval | C train | C eval |
|---|---|---|---|---|---|---|
| 1 | 0.15625 | - | 0.140625 | - | 0.109375 | - |
| 2 | 0.203125 | - | 0.09375 | - | 0.046875 | - |
| 3 | 0.078125 | - | 0.140625 | - | 0.171875 | - |
| 4 | 0.1875 | 0.21875 | 0.15625 | 0.21875 | 0.0625 | 0.21875 |
| 5 | 0.203125 | - | 0.265625 | - | 0.1875 | - |
| 6 | 0.1875 | - | 0.296875 | - | 0.203125 | - |
| 7 | 0.140625 | - | 0.203125 | - | 0.234375 | - |
| 8 | 0.265625 | 0.53125 | 0.359375 | 0.8125 | 0.1875 | 0.21875 |
| 9 | 0.328125 | - | 0.484375 | - | 0.203125 | - |
| 10 | 0.421875 | - | 0.53125 | - | 0.140625 | - |
| 11 | 0.359375 | - | 0.53125 | - | 0.25 | - |
| 12 | 0.390625 | 0.75 | 0.671875 | 0.8125 | 0.390625 | 0.8125 |
| 13 | 0.3125 | - | 0.65625 | - | 0.40625 | - |
| 14 | 0.375 | - | 0.75 | - | 0.375 | - |
| 15 | 0.453125 | - | 0.609375 | - | 0.53125 | - |
| 16 | 0.453125 | 0.8125 | 0.703125 | 0.8125 | 0.3125 | 0.8125 |

- train mean（first→last）：A 0.15625→0.453125；B 0.140625→0.703125；C 0.109375→0.3125。

## 5. 诚实边界

- 规模与显著性：单 seed（seed=7）、单模型 Qwen2-0.5B、16 步、samples_per_step=64、一个 learner GPU；n=1 无重复、无置信区间、无统计显著性；eval_n=32，±1 题即 ±0.03125 reward。
- 不宣称 RL 算法创新：learner 为手写 torch LoRA（`rl-lora-v0`，r=8 / alpha=16，targets q/k/v/o，无 peft）+ GRPO-lite 组内归一化优势；不含 PPO/DPO 或既有 RL 框架的对照实验。
- 三臂同时变动多个因素（同卡串行 vs 跨机同后端 vs 跨机+跨后端），samples_per_s / 利用率 / staleness 只作描述性并列、不作因果结论；网络（Tailscale）与机器负载波动在 n=1 下无法分离。
- 口径差异：A 的 busy_ms 仅计 learner update（co-located 串行，事件流由重放构造，staleness 恒 0）；B/C 的 busy_ms = learner_step_start→learner_step_finish，含 ssh 往返与 adapter base64 传输（remote_calls：B learner_elapsed_ms_mean=1592.06 vs learner_train_ms_mean=523.19；C learner_elapsed_ms_mean=1601.62 vs learner_train_ms_mean=522.06）。
- 模型规模：Qwen2.5-1.5B-Instruct 在全部主机 not_available（audit `model_1_5b`），M3.2 的 1.5B LoRA 未覆盖；本轮全部 0.5B。
- 数据面：rollout 不走 HCP 数据面/ring，adapter 以 base64 经 ssh 在主机间传输；零 Rust 改动。pearl（HIP/ROCm）已恢复为候选但未用于本轮三臂；laptop 无 peft，rollout adapter 以手写 LoRA 注入（语义不变，原样见 meta.degrade_notes）。
- Arm C 丢弃归因：当前 raw 中 C 丢弃 48 条（lag 3 × 48，占 finished 的 4.69%），来自较慢 rollout lane 旧版本租约的样本在按完成顺序入池的 FIFO 队列中排在较新版本样本之后（S7-3 事件流分析），超过 max_staleness=2 被滤除；未放宽阈值。
- Arm C short steps：step 16 n_samples 16（lag>max_staleness 丢弃后余下样本不足每步 64 条）。
- Arm C 过程记录：首跑无背压时 rollout 产出远超 learner、约半数样本因 lag > max_staleness 被丢弃（S7-3 开发期记录，raw 未保留）；引入背压 `backlog_limit_samples=128`（见 C meta.hparams 与 honesty_notes）后重跑得到当前 raw，丢弃降至 48。
- Arm B 为单 rollout lane，在背压补丁前完成（meta.hparams 无 backlog_limit_samples、honesty_notes 无背压条目），本轮丢弃 0。
- raw/ 被 `.gitignore`（`reports/**/raw/`）忽略；本报告全部数值由 `PHASE=analyze` 从 raw 现算（sha256 见头部），缺失 raw 的节写 skipped、不伪造数值。
- raw 记录的降级与诚实注记（meta.degrade_notes / meta.honesty_notes，逐臂原样）：
  - arm A degrade_notes（0）：（无）
  - arm A honesty_notes：staleness identically 0 (serial loop); events replayed from per-step timings through the S7-2 Scheduler
  - arm A honesty_notes：eval (32 greedy prompts) runs after the update on eval steps and adds to the next step wall gap
  - arm B degrade_notes（1）：laptop has no peft: S7-3 rollout adapter loading uses pip install peft or manual LoRA injection (arm semantics unchanged)
  - arm B honesty_notes：single seed, 0.5B model, 16 steps, one learner GPU
  - arm B honesty_notes：adapter transfer and ssh round-trips are included in learner step busy_ms (scheduler event timestamps)
  - arm B honesty_notes：staleness measured by Scheduler ingest (lag = consume_version - policy_version, discard if lag > max_staleness)
  - arm C degrade_notes（0）：（无）
  - arm C honesty_notes：single seed, 0.5B model, 16 steps, one learner GPU
  - arm C honesty_notes：adapter transfer and ssh round-trips are included in learner step busy_ms (scheduler event timestamps)
  - arm C honesty_notes：staleness measured by Scheduler ingest (lag = consume_version - policy_version, discard if lag > max_staleness)
  - arm C honesty_notes：backpressure caps pending samples (pool + in-flight leases) at 2 * samples_per_step to keep the queue bounded
  - arm C honesty_notes：rollout lanes pull leases dynamically: the faster worker takes more batches (heterogeneous load sharing)

## 6. 复现命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
bash -n scripts/run_e6_rl_scheduling.sh
python3 -m py_compile rl/*.py rl/tests/*.py
python3 -m unittest discover -s rl/tests -p 'test_*.py'
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py'
python3 -m unittest discover -s sim/tests -p 'test_*.py'

# 1) 环境与后端审计（FR-701）-> raw/rl_backend_audit.json
PHASE=audit bash scripts/run_e6_rl_scheduling.sh
# 2) 三组对照实跑（FR-703）-> raw/rl_e6_{a,b,c}.json + raw/rl_{a,b,c}_events.jsonl
PHASE=e6 bash scripts/run_e6_rl_scheduling.sh
# 3) 报告生成（FR-704，复用已有 raw）
SKIP_AUDIT=1 SKIP_E6=1 PHASE=analyze bash scripts/run_e6_rl_scheduling.sh
# 或整链：PHASE=all bash scripts/run_e6_rl_scheduling.sh  （audit -> e6 -> analyze；SKIP_AUDIT=1 / SKIP_E6=1 复用已有 raw）
# 产物：reports/007-rl-scheduling/{summary.md,cmd.txt}；raw sha256 见本报告头部
```
