# `experiments/bench` — bench harness v0

`002-bench-harness-v0` 的实现：确定性混合负载 trace 生成、`bench-event-v1` 事件校验、
指标聚合与可复现 Markdown/JSON 报告。**纯 Python 3.9，零第三方依赖。**

指标公式、字段表与 E1–E7 映射见 [`docs/METRICS.md`](../../docs/METRICS.md)；变更字段前先改文档。

## 模块

| 文件 | 职责 |
|---|---|
| `__init__.py` | `SCHEMA_VERSION = "bench-event-v1"`、`METRICS_VERSION = "bench-metrics-v0"` |
| `trace_gen.py` | `TraceConfig`、`generate_trace`、`write_trace`、`load_trace`、`dump_jsonl`、`config_to_dict` |
| `schema.py` | `EVENT_TYPES`、`make_event`、`validate_event`、`write_events`、`load_events`、`events_to_jsonl` |
| `metrics.py` | `aggregate(trace, events)`、`percentile(values, p)` |
| `report.py` | `sha256_file`、`render_markdown`、`build_artifacts`、`write_report` |
| `synth.py` | `synthesize_events`：**合成夹具，仅测试/演示，不是实测数据** |
| `cli.py` | `gen-trace` / `aggregate` / `demo` 子命令 |
| `tests/test_bench.py` | 31 个单测（trace/schema/metrics/report/CLI 往返） |

## 用法

在仓库根目录（`hetero-cp-ringattn/`）执行：

```bash
# 1) 生成确定性混合负载 trace
python3 -m experiments.bench.cli gen-trace --out /tmp/trace.jsonl \
  --seed 1 --num-requests 100 --long-ratio 0.1 \
  --long-slo-ttft-ms 1500 --long-slo-tpot-ms 80

# 2) 聚合 trace + bench-event-v1 事件日志 → JSON + Markdown
python3 -m experiments.bench.cli aggregate \
  --trace /tmp/trace.jsonl --events /tmp/events.jsonl \
  --out-json /tmp/metrics.json --out-md /tmp/report.md \
  --model qwen2-0.5b --hardware "mac-mps:0+laptop-cuda:0" \
  --data-source runtime:demo --meta param.seed=1

# 3) 管道演示（合成夹具，明确标注 data_source=synthetic-fixture）
python3 -m experiments.bench.cli demo --out-dir /tmp/bench-demo --seed 0 --num-requests 20
```

- `gen-trace` 同参数 + 同 seed **字节一致**（JSONL，sorted keys，LF）。
- `aggregate` 未指定 `--out-json/--out-md` 时把 Markdown 打印到 stdout；
  `--meta param.X=Y` 进入报告的 `params.X`；`--meta k=v` 进入元数据表。
- `demo` 输出 `trace.jsonl`、`events.jsonl`、`metrics.json`、`report.md`，
  其中 `model=none`、`hardware=none`、`data_source=synthetic-fixture`。**禁止把 demo 数值当实验结果引用。**

## 测试

```bash
cd /Users/stark_sim/workspace/hetero_projects/hetero-cp-ringattn
python3 -m py_compile experiments/bench/*.py
python3 -m unittest discover -s experiments/bench/tests -p 'test_*.py' -v
```

当前：`Ran 31 tests ... OK`（2026-12-24）。

## 事件日志最小示例（`bench-event-v1`）

```json
{"event":"arrival","request_id":"r00000","ts_ms":0,"v":"bench-event-v1"}
{"event":"admitted","request_id":"r00000","ts_ms":2,"v":"bench-event-v1"}
{"event":"first_token","request_id":"r00000","ts_ms":120,"v":"bench-event-v1"}
{"bytes_in":2300,"bytes_out":1500,"event":"finished","output_tokens":5,"peak_mem_mb":512,"request_id":"r00000","ts_ms":240,"v":"bench-event-v1"}
```

真实运行时埋点（worker 事件发出）在 `003-scheduler-v1` 接入；v0 只定义 schema 与聚合规则。
