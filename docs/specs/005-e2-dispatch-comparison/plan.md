# 005 e2-dispatch-comparison — 技术方案

## 0. 总体思路

在 `experiments/bench` 包内补三个「runtime 侧」模块（事件生产者 `runtime.py`、负载驱动器 `driver.py`、对照渲染 `compare.py`），全部纯 Python 3.9 stdlib、纯函数可单测；shell 脚本 `scripts/run_e2_dispatch_compare.sh` 沿用 004 的两域启停模板，把 `ring` / `cp1` / `adaptive` 三臂串起来并复用 `gen-trace` / `aggregate` / `report`。**不改 Rust 生产代码**（coordinator / worker / protocol 保持 004 收尾状态 38bd55b 之后不变）。

数据流：

```
trace.jsonl ──(driver)──> HTTP /v1/completions ──(coordinator --trace-jsonl)──> <arm>_trace.jsonl
                                   │
                                   └──> request_map.jsonl ──(runtime-events)──> <arm>_events.jsonl
<trace.jsonl + events.jsonl> ──(aggregate)──> <arm>_bench_report.{json,md} ──(compare-arms)──> e2_compare.{json,md}
```

---

## 1. FR-501 runtime 事件生产者（`experiments/bench/runtime.py`）

### 1.1 纯函数

```python
def coord_trace_to_events(trace_records, coord_records, id_map=None):
    """coordinator RequestTrace JSONL 行 -> bench-event-v1 事件列表（已 validate）。"""
```

- `trace_records`：`trace_gen.load_trace` 读出的 trace 记录（字符串 id、`arrival_ms`）。
- `coord_records`：coordinator `--trace-jsonl` 逐行 `json.loads` 的 dict（`request_id` 为数字）。
- `id_map`：可选；支持 `{coord_id: trace_id}` 或 driver 写出的 `request_map.jsonl` 行列表（`{"trace_request_id","coord_request_id"}`）。缺省映射 `r{coord_id - 1:05d}`。

### 1.2 映射与对齐

- 只转换能映射到 trace 记录的 coordinator 记录；映射不到 trace 或 trace 中没有 coordinator 记录的请求：前者跳过，后者自然只有 trace 计数（不补事件）。
- 时钟对齐：`offset = first_trace_arrival_ms - min(enqueued_elapsed_ms over matched)`；所有事件 `ts_ms = raw + offset`。首条 `arrival` 对齐到 trace 首条 `arrival_ms`，其余相对偏移不变；`raw >= min` 保证平移后非负。
- 每请求事件（按生命周期）：

| 条件 | 事件 |
|---|---|
| 总是 | `arrival` @ `enqueued_elapsed_ms` |
| `group_state == "rejected"` 或 `reject_reason` 非空 | `rejected` @ `completed_elapsed_ms`（0 则 `enqueued_elapsed_ms`），`reason = reject_reason or "rejected"`；**不**发 `error`（coordinator 的 rejected 记录同时带 error） |
| 非 rejected 且 `error` 非空 | `error` @ `completed_elapsed_ms`，`error = error` |
| 非 rejected 且 `group_formed_elapsed_ms > 0` 或 `prefill_accepted_elapsed_ms > 0` | `admitted` @ `group_formed_elapsed_ms`（0 则 `prefill_accepted_elapsed_ms`） |
| 非 rejected 且 `prefill_accepted_elapsed_ms > 0` | `first_token` @ `prefill_accepted_elapsed_ms`（**不**用 `first_token_elapsed_ms`：那是首个 decode step 返回后的坐标，对应第 2 个 token） |
| 非 rejected、无 error、`finish_reason` 非空 | `finished` @ `completed_elapsed_ms`，`output_tokens = decode_steps + 1`（004 冒烟核对：max_tokens=3/decode_steps=2 → usage 3；max_tokens=1/decode_steps=1 → usage 2） |

- 不产出 `prefill_start/prefill_end/decode_start/decode_end` 与 `bytes_in/bytes_out`（trace 只有设备 KV 预留/释放字节，非线上传输字节；宁缺勿造，metrics 中为 `null`/`n/a`）。
- 事件经 `schema.make_event` + `schema.validate_event`，`write_events` 落盘（JSONL 排序：`ts_ms`、`request_id`）。

### 1.3 CLI 与单测

- `cli.py` 增加子命令 `runtime-events --trace <trace.jsonl> --coord-trace <coord.jsonl> [--map <request_map.jsonl>] --out <events.jsonl>`；结束时打印 `events N (matched M / skipped K)`。
- `experiments/bench/tests/test_runtime.py`：成功/拒绝（带 error 的 rejected 不出 error 事件）/解码中途 error/缺省映射/显式映射/对齐平移/`output_tokens` 推导/全事件通过 `validate_event`；端到端用 `aggregate` 断言 `counts`、`ttft`、`goodput` 与手工预期一致。

---

## 2. FR-502 HTTP 混合负载驱动器（`experiments/bench/driver.py`）

### 2.1 纯函数

```python
def plan_schedule(trace_records):
    """按 arrival_ms 稳定排序，返回带 send_at_ms（相对首请求 arrival 的偏移）的计划项。"""

def load_prompts(trace_records, prompt_dir, prefix="prompt_"):
    """校验并读取 prompt_<prompt_tokens>.txt；任一缺失抛 ValueError（fail-closed）。"""

def parse_coord_request_id(response_obj):
    """从响应 JSON 的 id='hcp-completion-<N>' 解析 N；非法/缺失返回 None。"""
```

### 2.2 运行行为

- 请求体与 004 冒烟一致：`{"prompt": <text>, "max_tokens": <max_output_tokens>, "temperature": 0.0}`，POST `{base_url}/v1/completions`。
- 用 `threading` + `time.monotonic()` 按 `send_at_ms` 排程并发投递；每个请求独立 `urllib.request`（`--timeout-s` 作为单请求超时）；某请求失败只记 `driver_error`，不中断其余。
- `responses.jsonl` 每行：`{"trace_request_id", "arrival_ms", "send_at_ms", "coord_request_id", "http_code", "wall_ms", "usage", "finish_reason", "driver_error"}`；`request_map.jsonl` 每行：`{"trace_request_id", "coord_request_id"}`（仅解析出 coordinator id 时写）。
- HTTP 200 但 `finish_reason == "error"` 或 `choices[0].text` 以 `[error:` 开头：标记为失败响应（`driver_error` 置说明），请求事实仍以 coordinator trace 为准。
- `--dry-run`：只打印/写出计划，不发网络请求。
- `--max-wall-s`：达到上限后不再派发未发出的计划项并标注 `not_sent`；已发出线程最多再等 `--timeout-s`。

### 2.3 CLI 与单测

- `cli.py` 增加 `drive --trace --base-url --prompt-dir --out-dir [--timeout-s 600] [--max-wall-s 900] [--dry-run]`。
- `tests/test_driver.py`：`plan_schedule` 偏移/顺序/非法负 arrival；`load_prompts` 缺失 fail-closed；`parse_coord_request_id` 合法/非法/缺省；`--dry-run` 不产生网络调用（可 monkeypatch `urllib.request.urlopen` 断言未调用）。

---

## 3. FR-503 对照渲染与 E2 脚本

### 3.1 `experiments/bench/compare.py`

- `load_report(path)`：读 `{meta, metrics, artifacts}` JSON。
- `compare_reports(arms: dict[str, dict]) -> dict`：按固定字段清单抽取，缺失填 `None`。
- `render_compare_markdown(comparison) -> str`：列 = 臂名；行 = 字段；`None` → `n/a`；附 `meta.commit` / `meta.data_source` / `meta.params`。
- CLI 子命令 `compare-arms --out-json ... --out-md ... arm1=report1.json arm2=report2.json ...`。
- 固定字段：`counts.total/finished/error/rejected/completed_rate/long_total/long_acceptance_rate/long_completion_rate`、`throughput.goodput_per_s/slo_met/slo_violated`、`latency.ttft_ms.{count,p50,p99}`、`latency.tpot_ms.{count,p50,p99}`、`window_ms`。
- 单测：两份合成 report → 表格含臂名与 `n/a` 缺失字段；字段值精确断言。

### 3.2 `scripts/run_e2_dispatch_compare.sh`

- 结构复刻 `scripts/run_cp1_smoke.sh`：`set -euo pipefail`；`RAW_DIR=reports/005-e2-dispatch-comparison/raw`；`PHASE=all|ring|cp1|adaptive|compare`；`shell_quote` / `run_remote` / `kill_remote_worker` / `cleanup` / `trap`；端口 `29710/29711/29712/18190`；`RESERVE=${ACTIVATION_RESERVE_MB:-1536}`（默认容量参数，不再用 6000 构造边界）。
- Trace（固定 seed，可由 env 覆盖）：默认 `TRACE_SEED=7`、`NUM_REQUESTS=4`、`LONG_RATIO=0.34`、短 prompt 32–48、长 prompt 96–128、`max_output_tokens=2`、`ARRIVAL_RATE_PER_S=1.0`、`START_MS=0`；`LONG_SLO_TTFT_MS=5000`、`LONG_SLO_TPOT_MS=1000`（仅用于 goodput 定义，bench 侧评估）；生成 `raw/e2_trace.jsonl`。
- Prompt 预生成：从 trace 提取 distinct `prompt_tokens`，逐个调 `rust/target/release/gen_prompt <tokenizer> <n> raw/prompts/prompt_<n>.txt`（004 沿用的确定性生成器）。
- 每臂流程：
  1. 起服务（coordinator `--dispatch-mode <arm> --scheduling-policy fcfs --activation-reserve-mb ${RESERVE} --trace-jsonl raw/<arm>_trace.jsonl` + worker1 远端 + worker0 本机；等 `/health`，抓 `_workers_before.json`）；
  2. `python3 -m experiments.bench.cli drive --trace raw/e2_trace.jsonl --base-url http://127.0.0.1:${HTTP_PORT} --prompt-dir raw/prompts --out-dir raw/${arm}_drive --timeout-s 900 --max-wall-s 1800`；
  3. 抓 `/metrics`、停服务、统计 worker/coordinator 日志（`[ring_attention]` 行数、StandalonePrefill/Decode 数）写 `<arm>_log_evidence.txt`；
  4. `runtime-events --trace raw/e2_trace.jsonl --coord-trace raw/<arm>_trace.jsonl --map raw/${arm}_drive/request_map.jsonl --out raw/<arm>_events.jsonl`；
  5. `aggregate --trace raw/e2_trace.jsonl --events raw/<arm>_events.jsonl --out-json raw/<arm>_bench_report.json --out-md raw/<arm>_bench_report.md --model qwen2-0.5b --hardware "mac-mps:0+laptop-cuda:0" --data-source runtime:coordinator-trace --meta arm=<arm> --meta param.dispatch_mode=<arm> --meta param.seed=${TRACE_SEED}`；
- `compare` 阶段：`compare-arms --out-json raw/e2_compare.json --out-md raw/e2_compare.md ring=raw/ring_bench_report.json cp1=raw/cp1_bench_report.json adaptive=raw/adaptive_bench_report.json`。

---

## 4. FR-504 报告与文档

- `reports/005-e2-dispatch-comparison/cmd.txt`：基线 commit、trace 参数与 seed、端口、各臂启动/驱动/转换/聚合命令、对比命令。
- `reports/005-e2-dispatch-comparison/summary.md`：trace 说明、各臂指标表、三臂对比表、事件映射与对齐说明、诚实边界（spec FR-504 四条 + 实测与预期不符的任何项）；`raw/` 不入库。
- `docs/METRICS.md` §8 追加一条：runtime producer 由 005 接入（`runtime-events`/`drive`/`compare-arms`），映射规则以 spec 005 为准，`bytes_in/bytes_out` 仍缺省 `null`。
- 编号同步：005 占用后，000 `tasks.md` 的 M3 RL 计划编号由 `005-rl-scheduling` 改为 `006-rl-scheduling`（`docs/METRICS.md` 两处引用同步）。

---

## 5. 验证命令

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py experiments/bench/tests/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
bash -n scripts/run_e2_dispatch_compare.sh
PHASE=all bash scripts/run_e2_dispatch_compare.sh        # 两域实跑（需 network/ssh 权限）
```

---

## 6. 风险与回退

- **时钟偏差**：coordinator trace 是相对 `TraceSink` 启动的 elapsed ms，对齐以 trace 首条 `arrival_ms` 为锚；`enqueued_elapsed_ms` 含 coordinator 启动到首个入队的固定开销，平移抵消之。client `wall_ms` 作旁证写入 responses.jsonl。
- **ring 臂墙钟**：004 观测 ring 单请求 ~72s；默认 4 请求约 5 分钟/臂，`MAX_WALL_S=1800` 兜底；可 env 减 `NUM_REQUESTS`，不得伪造缺失数据。
- **小样本**：n=4 无统计显著性，报告明确标注；统计推断留给 E7 仿真器 / 更大样本。
- **adaptive 预期 ≡ cp1**：若实测不同（例如发生意外准入差异）如实记录并排查，不改数据。
- **零 Rust 改动**：本规格不动生产代码；如发现 coordinator trace 字段缺陷，单独建任务记录，不回改基线。
- **回退**：删除新增 Python 模块/测试/脚本/报告即可，既有 002 行 31 tests 不受影响。
