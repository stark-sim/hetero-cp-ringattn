# 003 scheduler-v1 — 任务清单

约定：`[x]` 完成；`[~]` 进行中；`[ ]` 未开始。每个任务完成后勾选、在图记忆记 evidence（source 含 commit 与命令）。

## 任务

- [x] **S1-1 资源注册与握手 v2（FR-301）**：`rust/src/distributed/registry.rs` + `protocol.rs` 握手 v2（向后兼容 v1）+ `worker_sdk/runtime.rs` 发 v2 + Python SDK v2 编解码/开关 + coordinator 接线（`WorkerRegistry` 唯一容量源）+ `GET /workers`。
  - DoD：注册表/握手 v1+v2/非法输入单测通过；`GET /workers` 路由单测；Python `py_compile` + `test_sdk_handshake.py` 通过；`cargo test --lib distributed::` 相关全绿。
- [x] **S1-2 准入模型（FR-302）**：`rust/src/distributed/admission.rs`（P/workspace/D 分解、`evaluate_demand`、`kv_budgets_bytes`、`ActiveKvReservation` 迁入）+ coordinator prefill 准入切换 + `docs/CAPACITY_MODEL.md`。
  - DoD：admission 纯函数单测（分解/越界一字节/联合预算/未知容量/溢出/非法计划）与 ledger 迁移测试全绿；coordinator 既有准入测试不回归；CAPACITY_MODEL.md 写明公式与实测来源。
- [x] **S1-3 策略接口与策略（FR-304）**：`rust/src/distributed/policy.rs`（FCFS/CapacityGreedy/SloAware + 工厂）+ scheduler pending profile + `CompletionRequest`/`InferenceJob` SLO 字段 + `--scheduling-policy` 开关。
  - DoD：三策略纯逻辑单测全绿；HTTP SLO 字段解析/透传单测；默认 `fcfs`。
- [x] **S1-4 请求池与组生命周期（FR-303）**：`rust/src/distributed/groups.rs` + coordinator 主循环接入（不可容纳即拒绝、策略选队、组状态机、计数与 trace 新字段）。
  - DoD：GroupRegistry 状态机单测（恰好一次释放/重复释放幂等/未知 id）；调度决策纯逻辑单测（立即拒绝/贪心越过队头/FCFS 队头等待/SLO 排序）；`/metrics` 新字段与 trace 字段测试；`cargo test --lib` 全绿。
- [x] **S1-5 两域冒烟与 G1/G2 记录（FR-303 / 000 M1.3）**：两域 HTTP 混合请求冒烟（Mac MPS + laptop 4060）落 `reports/003-scheduler-v1-smoke/`；G1 正确性对比 + G2 30k 准入模型级证据与诚实阻塞说明。
  - DoD：`summary.md` 含 commit/命令/结果/诚实边界；`cmd.txt` 可复跑；不伪造成功。
- [ ] **S1-Z 收尾**：更新 `000-thesis-program/tasks.md`（M1.1–M1.4 勾选，M1.3 注记 CP=1 数据面归 004）+ `plan.md` 注记 + `docs/specs/README.md` + graph-memory evidence（子图 + 根图）+ spec 标 closed。

## 汇总（完成后填）
