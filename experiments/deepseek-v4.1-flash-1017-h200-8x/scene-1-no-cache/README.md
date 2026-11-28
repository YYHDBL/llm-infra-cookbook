# 场景 1 · 无缓存混合请求

[下载 Word 图文报告](report.docx)

每条请求单独设置缓存盐，三种输入输出长度共用同一并发池。早期报告把这一负载称为“场景 0”。比较参数收益时，使用相同并发与输入种子的结果。

- [固定 C64](fixed-c64/)：PDI、Attention DP、NVLS、分块预算、HRRN、Q8 的逐轮成绩、Goodput、检索探针及日志摘录。
- [提高并发上限](concurrency/)：C96/C128 的吞吐与延迟取舍，包含 Mixed Chunk 组合与 C128 五轮复核。
- [35 点基线](../baseline-35/)：混合负载从 C1 到 C64 的参照，以及纯 Prefill 和 Decode 的吞吐上限。
