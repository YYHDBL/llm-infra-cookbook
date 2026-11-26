# DeepSeek-V4.1-Flash-1017 · 8× H200 · 三组端到端基线

2026-11-26 在单机 SGLang 一体化服务上完成 18 个正式轮次。共 4,680 条成功请求，20,090,880 个输入 token，2,288,640 个输出 token。此记录对应三组定长负载；新的[40 点规格](../../benchmarks/sglang-integrated/README.md)独立管理。

| 软件与服务 | 实测配置 |
|---|---|
| 引擎 | SGLang `0.0.0.dev1+gc1c287a42`，PyTorch `2.14.1+cu130`，NCCL 2.30.7 |
| 镜像 | 本地镜像 ID `sha256:88c2668479afa3a577b654205d49cdbb8e7ecc11e89bde411bc287a3ad0ca0d0` |
| 推理 | TP8/EP8，FP8 KV cache，FlashMLA，DSpark block size 5，HiCache，max running requests 64，chunked prefill 8192 |

输入/输出为 8192/128、512/1024、2048/512，客户端并发 1、8、32、64、128。每档先用独立种子做同形状预热，正式数据使用官方 SGLang `random-ids`、整数输入、流式、温度 0 和固定输出长度。每档正式发出 `max(100, 5 × 并发)` 条请求。8K/128 另补了并发 48，并复测 32 和 64。

[逐轮结果](summary.csv)记录请求数、时长、实际 token、输出吞吐及各项延迟。8K/128 首轮从并发 32 到 64，输出吞吐由 443.15 增到 461.99 tok/s，TTFT P95 由 6.09 增到 11.83 秒。18 轮中有 8 轮报告了非零前缀命中，总计 35,840 tokens（全部输入的约 0.18%）。断网期间的主机和 GPU 曲线有缺口，服务器侧逐请求结果保留完整。

[历史调度脚本](run.py)和[逐请求记录器](bench.py)按原执行版本归档。历史调度器依赖当时控制端创建的 `monitoring-verified` 标记；后续实验使用独立的 40 点入口。原始归档标识为 `h200-baseline-20261126-01`，按该标识与 CSV 首列的轮次名可定位 `official.jsonl`、`requests.jsonl`、`command.json` 与 `verified.json`。
