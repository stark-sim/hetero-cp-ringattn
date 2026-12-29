# 运行时异常说明

v2 执行在 seed 17 static 完成后、seed 17 pipeline 输出前打印了 Metal/MPS 错误：

```text
Error: command buffer exited with error status.
Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)
```

该进程随后完成全部 9 个运行并以状态 0 结束；最终 `validate(data)` 通过并生成 summary.md，后续独立 `--check` 也用于复核 raw 与汇总。原始样本、适配器摘要和计时仍保留，但此次 hang 的具体 GPU 操作和影响未被隔离。seed 17 pipeline 的更新阶段为 20349.7 ms，明显高于同 seed static 的 11728.8 ms；其达标与重叠耗时必须附带此异常，不作为干净性能排序证据。没有为掩盖异常而删除该运行或改目标。
