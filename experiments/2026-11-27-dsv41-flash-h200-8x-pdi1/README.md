# 混合负载 64 并发下的 Prefill 与 Decode 调度间隔

H200-2 在 2026-11-27 用 DeepSeek-V4.1-Flash-1017 单机 8× H200、TP8/EP8 测试 `--prefill-decode-interval 1`。对照为同机 PDI=0 的[五轮基线规格](../../benchmarks/sglang-integrated/README.md)。SGLang 版本为 `0.0.0.dev1+gc1c287a42`，镜像 ID 为 `sha256:88c2668479afa3a577b654205d49cdbb8e7ecc11e89bde411bc287a3ad0ca0d0`。

两边均使用 8K Prefill 分块与 8K 每批输入预算、DSpark block size 5、FP8 KV、最大运行请求数 64 和 HiCache write-through。候选实例复用原服务实际使用的服务端随机种子 20952542；生效配置比对只有 PDI 的值不同。

## 负载与验收

并发 64，50% 为 2048/512，25% 为 8192/128，25% 为 512/1024。候选先用同形状 64 条请求预热，再跑 5 轮，每轮 320 条，两边各 1,600 条正式请求均成功，缓存命中为零。各轮种子、按序输入指纹与目标输出长度逐条配对。基线引用先前已核验的五轮；候选本次重新运行。服务器日志在候选五个正式窗口均未记录服务期间的 Triton 编译警告。

| 指标 | PDI=0 | PDI=1 | 目标 | 候选结果 |
|---|---:|---:|---:|---|
| 首 token 延迟 P95 | 6.018 s | 5.737 s | ≤ 5 s | 未达标 |
| ITL P99 | 193.17 ms | 194.30 ms | ≤ 160 ms | 未达标 |
| 输出吞吐（五轮中位数） | 2,273.45 tok/s | 2,533.95 tok/s | ≥ 2,160 tok/s | 达标 |
| 成功率 | 100% | 100% | 100% | 达标 |

首批 64 条请求的 TTFT P95 为 7.13 → 7.21 s，后续补入请求为 1.17 → 1.00 s。出现过至少一次 ≥1 s ITL 的请求为 236 → 0，ITL P99.9 为 559.6 → 283.6 ms。ITL 使用原生客户端按块中新 token 个数折算的间隔。各配对轮数值见[逐轮数据](paired-rounds.csv)。

## 独立时间线

同配比额外发出 320 条请求，在第 101 号请求（首个满足触发条件的 8K 补入请求）到达时开启 60 步 CPU/GPU 采集。时间线与正式测量分开计算。按同一 TP rank 主 GPU 流上的 `scheduler.run_batch` 以及 `EXTEND`、`VERIFY` 标记划分阶段。

| Rank 0，前后两次 Decode 之间 | PDI=0 | PDI=1 |
|---|---:|---:|
| 含 Prefill 的完整间隔数 | 5 | 9 |
| 其中连续 Prefill 批次最多 | 2 | 1 |
| 含 Prefill 的等待中位数 | 530.1 ms | 229.0 ms |
| 含 Prefill 的最长等待 | 625.3 ms | 265.3 ms |
| 恢复生成后的 Decode 步时长中位数 | 51.1 ms | 48.8 ms |
| 连续 Decode、未插入 Prefill 的步时长中位数 | 41.5 ms | 41.6 ms |

PDI=1 的八张卡上，含 Prefill 的等待中位数在 228.2～231.0 ms。该窗口两次明确的单请求 8K Prefill 分别引入 229.4 ms 和 226.9 ms 的等待。PDI=0 的窗口曾有两条 8K 连续执行，等待约 530 ms。短窗口用于观察调度行为，全套 SLO 使用未开启 profiler 的五轮结果。

## 归档

正式轮次由 [measure.py](measure.py) 执行，[compare.py](compare.py) 复核 SLO，[analyze_timing.py](analyze_timing.py) 汇总独立的 GPU 时间线。实验结束后原容器已恢复 PDI=0，健康检查 HTTP 200。原启动命令使用自动随机种子，因此恢复后的随机种子重新生成；本次性能对照使用的两组服务端随机种子相同。

服务器实验标识为 `mixed-c64-pdi1-20261127`。其中 `config-check.json` 记录参数差异，`slo-comparison.json` 与 `paired-rounds.csv` 记录正式结果，`trace-comparison.json` 记录逐卡时间线统计，`timeline/` 保存八个原始 trace 及客户端输出事件。基线五轮与基线时间线的标识分别为 `xjj02-dsv41-32k-v2-r5` 和 `mixed-c64-step-trace-20261127`。
