# 复现清单（011-thesis-repro / FR-1105）

Schema：`repro-manifest-v0`。本文件与 `reports/repro_manifest.json` 由同一注册表生成，不要手改；重新生成用 `python3 -m thesis.cli manifest --write`，校验用 `python3 -m thesis.cli manifest --check`（重算 SHA-256，漂移 / 缺文件即非 0）。

覆盖范围：9 个规范报告（E0、E1–E7）；只列 git tracked 文件（`summary.md` + `cmd.txt`）；`raw/` 被 `.gitignore` 的 `reports/**/raw/` 忽略，不入库、不列内容，只记本地路径；m0.3 无 raw 如实记 `no_raw`。

data_source 口径：四分级 measured / simulator / model-level / archive；复合标签（如 `measured+model-level`）表示该报告同时含实测与模型级结果，逐条口径以 `docs/thesis/claims.md` 为准。

| 实验 | 报告目录 | 入库 commit | data_source | summary.md SHA-256 | cmd.txt SHA-256 | raw | 重跑入口 |
|---|---|---|---|---|---|---|---|
| E0 | `reports/m0.3-two-domain-smoke` | `9721aa9` | measured | `d177940b24f26c2a3e379f4997a23a4796365d7fa742d29b56c045a567f4f589` | `73ee1614febd1b98b74ab03245dbcd2688893a7faac7fed04e33ffabdc8e6184` | `no_raw` | `bash scripts/run_cross_node_2domain_smoke.sh` |
| E1 | `reports/003-scheduler-v1-smoke` | `85873f2` | measured+model-level | `7bbbde2fedff71da18b58e2815b5add40952b9d8c7a5e235c15926b305ca77a6` | `f8190dbf21e5c30023a024e7c972a45e7c7eb06e26f061d0da6e2697c23b2315` | reports/003-scheduler-v1-smoke/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_scheduler_v1_smoke.sh` |
| E1 | `reports/004-cp1-smoke` | `3f2b5cd` | measured+model-level | `93f19bc327367db5894e0376c4d9ca4028de0a87f82b1c107a64bd2817726b9f` | `c7002138f1f16f7336a67eace93dacfb402b29a6da87904423db7858898e55ce` | reports/004-cp1-smoke/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_cp1_smoke.sh` |
| E2 | `reports/005-e2-dispatch-comparison` | `9e37128` | measured | `f0c56db367f8f0fd7bdcfb07862fe12c9ac7fbf4b4ca3a5496ce0fdbeb5ef99f` | `966d370bd5ee7819f80cbbc0c71584c6f6c16fd2bb6b1deab4178afe0c3eb801` | reports/005-e2-dispatch-comparison/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e2_dispatch_compare.sh` |
| E4 | `reports/006-e4-overhead-bandwidth` | `7dd8ee0` | measured+model-level | `67772e86113c9c71dd7c5c632a89dd67072b0d8186c27953ecdc889306f90736` | `6af797885532e3d3d7033b6e65b7062721d09440da88c4e1dea09fe22064970a` | reports/006-e4-overhead-bandwidth/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e4_overhead_analysis.sh` |
| E6 | `reports/007-rl-scheduling` | `04837ce` | measured | `338b155b72e3e5534c5e50d904b402fd9ab05281ddcf1e27a996fe96aeaa297d` | `a07f8c818d313968a7e90e3f814aa305d1f62928f2888ead8a675b3644f29a5f` | reports/007-rl-scheduling/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e6_rl_scheduling.sh` |
| E3 | `reports/008-e3-capacity-scan` | `58896cc` | model-level+measured | `a9638e797846e3b0959ecf2c51afc6eecf9dcac93382953415f70115dbfb4535` | `ec43ae97a32706db64f5eef6e0c690ca857246a90c9ccfa3d6dd3df16837c6fd` | reports/008-e3-capacity-scan/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e3_capacity_scan.sh` |
| E5 | `reports/009-e5-homogeneous-baseline` | `6ed481b` | measured | `34cdb458229d496ba662faada466b777cb16a02048942f449e62f41c7c1e0d8e` | `48a3d7bbe7e3b721326098cd02917a13b9b5290a4996927299af47a7a1c8f124` | reports/009-e5-homogeneous-baseline/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e5_homogeneous_baseline.sh` |
| E7 | `reports/010-e7-simulator` | `966288e` | simulator | `bf1cb0c694c88a467edb2925f5b74e8ad4b8f66fce1c4372597a62a9e32a0fdd` | `647ea6f0301b0fe77ddb4f232793f2a9abcd0ad15f88c623bbdf955efbd754c3` | reports/010-e7-simulator/raw/ (gitignored; not in repo) | `PHASE=all bash scripts/run_e7_simulator.sh` |
| 015 | `reports/015-scheduling-core` | `cc9ec4a` | simulator+measured | `cfdecfdd3083c430933330ab1493fda88013e8b21b13f89e20930530d3b1f437` | `048091835f08583a0743fa71015fb6645c537d302b05a116b013dd00ee83d4ef` | reports/015-scheduling-core/raw/ (gitignored; not in repo) | `python3 -m sim.cli joint-sweep && python3 -m sim.cli joint-replay --policy l1-joint && python3 -m sim.cli joint-replay-e2 && python3 -m sim.cli joint-report` |

备注：
- E7（仿真器）可离线复跑：`MODE=experiments bash scripts/reproduce_thesis.sh` 以 `REPORTS_ROOT` 重定向到 `tmp/`，不污染 tracked 报告；依赖本地 gitignored raw（005/006/008/009），缺失记 `blocked:no_local_raw`。
- E0–E6 重跑需要真机 / SSH 拓扑（Mac MPS + laptop RTX 4060 CUDA / white RTX 4090 等）；`reproduce_thesis.sh` 默认记 `blocked:remote_disabled`，仅在 `RUN_REMOTE=1` 时触发。
- 本清单只做报告内容指纹（SHA-256）；论文数字与章节一致性由 `python3 -m thesis.cli check` 核对。
