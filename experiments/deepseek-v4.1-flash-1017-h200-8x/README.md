# DeepSeek-V4.1-Flash-1017 · 单机 8×H200 实验索引

2026-11-26 至 11-28。引擎为 SGLang `0.0.0.dev1+gc1c287a42`。实验依次覆盖无缓存混合负载、共享前缀单轮请求、长多轮对话与 Agent 长链。早期图中“场景 0”对应当前场景 1。基准矩阵独立归档，混合 C64 的 PDI=0 行与场景 1 引用同一次测量。

| 要查的问题 | 入口 |
|---|---|
| 35 个点的 Prefill、Decode、混合吞吐与延迟水平 | [历史基线矩阵](baseline-35/) |
| 从逐请求、逐流间隔、批次与遥测数据自行复算各场景 | [公开日志、窗口索引和分析示例](analysis-data/) |
| DSpark 加速边界、集合通信到达偏斜、Prefill 搬运与分页索引 | [性能剖析报告与证据](profiling-2026-11-29/) |
| 零缓存 C64 下，PDI、Attention DP、NVLS、HRRN、16K 或 Q8 的收益与代价 | [场景 1 · 固定 C64](scene-1-no-cache/fixed-c64/) |
| 放开服务端上限时 C96/C128 的吞吐与长尾 | [场景 1 · 并发探索](scene-1-no-cache/concurrency/) |
| 每轮清空缓存，16 个前缀在轮内自然复用 | [场景 2 · 冷启动基线](scene-2-shared-prefix/cold-baseline/) |
| Delayer、PDI 和 LPM 对首批与补入请求的影响 | [场景 2 · 调度快筛与复核](scene-2-shared-prefix/scheduler/) |
| 相同 320 条提示逐条配对，随后更换问题做五轮热测 | [场景 2 · 热缓存 B1](scene-2-shared-prefix/hot-b1/) |
| 320 个会话跑六轮，HiCache 回载如何影响重算、流事件停顿和逐 token 延迟 | [场景 3 · 长多轮与 HiCache](scene-3-multiturn-hicache/) · [Word](scene-3-multiturn-hicache/report.docx) |
| 256 个 Agent 会话跑 16 轮，比较完整历史、普通 Session API 与 Session Radix | [场景 4 · 27K 长链](scene-4-agent-rollout/) · [Word](scene-4-agent-rollout/report.docx) |

**平台。** TP8/EP8，默认 Attention DP1，FP8 checkpoint、FP4 专家、FlashMLA、FP8 E4M3 KV、DSpark block size 5、HiCache ratio 3 / write_through。mem_fraction_static=0.8。固定 C64 时运行请求上限与 Decode 图上限均为 64，默认 Prefill 分块与总预算均为 8192、FCFS。每组改动在对应记录中列出。完整镜像版本见[早期部署与测量记录](../2026-11-26-dsv41-flash-h200-8x-baseline/)。

**口径。** 总吞吐按逻辑输入与输出 token 数之和除以正式时长，包含复用上下文。场景 1/2 的五轮吞吐取中位数，场景 4 的三窗合并吞吐按总 token 除以总时长。Goodput 按成功且自身 TTFT ≤ 5 s、ITL P99 ≤ 160 ms 的请求数除以总正式时长。场景 3 同时报出原始 SSE 事件间隔与逐 token 折算间隔，两者达标结论不同；与场景 1、2、4 比较时选逐 token 列。服务级目标为整体 TTFT P95 ≤ 5 s、ITL P99 ≤ 160 ms、成功率 100%。

**数据与代码。** 各实验的 CSV 保留未四舍五入的数值。逐批 Prefill 摘录从 TP0 服务日志按顺序提取，保留新增序列数、新算和命中 token 数、运行与排队请求数，每轮重新编号。[无缓存基准程序](../../benchmarks/sglang-integrated/)和[共享前缀采集与配对程序](../../benchmarks/sglang-integrated/shared-prefix/)分别复用原生客户端。

**读表。** 场景 1 的 `round=all` 和场景 2 的五轮汇总行均是上方轮次的聚合，计算总请求数时只取一个层级。TTFT 的 `first` 和 `refill` 统一按每轮提交序号前 64 条和其余请求划分。命中率以服务端逐请求 cached_tokens / input_tokens 加权计算。`tensor50/95` 是活跃窗口（running > 0）中先取八卡均值再算的百分位，`delay_passes` 是 TP0 推迟 Prefill 的调度次数。对比冷热场景时，优先核对命中率和实际输出吞吐。
