# 一体化 SGLang 服务 · 32K 输入、35 点基准

在目标机器上的 SGLang Python 环境中运行。客户端调用正在运行的一体化服务的原生流式 `/generate`。环境需要 Python 3.10+、与服务匹配的 SGLang 客户端、NumPy、Matplotlib 和 prometheus-client。服务须启用 `/metrics` 并支持请求级 `cache_salt`。最大输入为 32,768 tokens，最长 Decode 请求还生成 1,024 tokens，因此服务至少需要 33,792 tokens 的上下文。其他模型或机器按实际部署替换下面的参数。

## 启动

```bash
python3 baseline.py plan

# 只访问服务元信息、指标，离线构造最长请求与混合请求，不调用生成接口。
python3 baseline.py check \
  --model deepseek-v4.1-flash-1017 --tokenizer /models/DeepSeek-V4.1-Flash-1017 \
  --machine xjj02 --url http://127.0.0.1:8000 \
  --gpu-metrics-url http://127.0.0.1:9400/metrics

# 独立的约两分钟冒烟，结果写入新的空目录；正式 run 不读取这里的状态。
python3 smoke.py --model deepseek-v4.1-flash-1017 --tokenizer /models/DeepSeek-V4.1-Flash-1017 \
  --machine xjj02 --gpu-metrics-url http://127.0.0.1:9400/metrics \
  --output /root/.cache/benchmarks/smoke-32k-review-01

# 在服务器持久卷上保存结果。一次启动，依次执行全部 35 点。
python3 baseline.py run \
  --model deepseek-v4.1-flash-1017 --tokenizer /models/DeepSeek-V4.1-Flash-1017 \
  --machine xjj02 --url http://127.0.0.1:8000 \
  --gpu-metrics-url http://127.0.0.1:9400/metrics \
  --output /root/.cache/benchmarks/xjj02-dsv41-32k-v2
```

远程登录时在服务器的 tmux 会话内执行，或使用 Docker 的 `exec -d` 后台启动。服务器侧采集与归档独立于 Mac/VPN。上面的结果路径在当前 H200-2 推理容器内挂载至宿主机；换机器要选择自己的持久卷。GPU 指标地址可省略，此时仍采集引擎指标，应在报告解读中注明缺少 GPU 观测。若服务启用鉴权，通过当前客户端支持的 `OPENAI_API_KEY` 或 `API_KEY` 环境变量传入。

## 固定规格

| 负载 | 输入 / 输出 tokens | 并发 | 点数 |
|---|---|---|---:|
| 偏 Prefill | 8192/1、16384/1、32768/1 | 1、8、16、32、64 | 15 |
| 偏 Decode | 512/1024、8192/1024、32768/1024 | 同上 | 15 |
| 混合 | 每四条按固定种子打乱顺序：两条 2048/512、一条 8192/128、一条 512/1024 | 三类请求共用一个并发池 | 5 |

按表中负载和长度顺序，每种长度从低并发到高并发。使用官方 `random-ids`、整数 token 输入、温度 0、流式、忽略 EOS。不同 tokenizer 上固定的是 token 数和分布规格，不能据此推断真实业务质量。正式轮种子为基础 seed 加轮号，预热用独立种子。每次尝试、每条请求均使用独立缓存命名空间；核验实际命中为 0。未清空线上服务的缓存。

每点默认 1 轮全长度预热、5 轮正式。35 个点共 175 轮正式测量和 35 轮预热。每轮正式发 `max(100,5×并发)` 条，合计 27,300 条正式请求。预热至少覆盖一个并发批次，混合组最少 4 条。每轮全部响应返回、记录核验通过，才开始下一轮。筛选参数可用 `--repeats 3`；波动复查可单独记录。跨配置对比使用相同轮数与种子。

从已有 10 轮结果作五轮对比时，统一选轮号 1～5。吞吐取所选五轮的中位数，延迟分位数按所选轮次的原始样本重新计算。第 6～10 轮保存在原始归档中。

## 互斥、恢复和统计

- 默认锁为运行账号的 `~/.cache/sglang-baseline.lock`。同机多个客户端容器或账号要互斥，应通过 `--lock-file` 传入它们共同挂载的同一锁文件；结果目录还持有独立锁。锁只协调这套脚本，不能阻止外部客户端访问服务。正式测量使用独占测试窗口。
- 同配置重复运行同一条 `run` 命令即可续跑。只跳过已核验并保留原始文件的正式轮次。未完成点重新预热；失败或被中断的尝试保留在独立子目录。恢复前应确认服务器上先前请求已排空。服务、tokenizer、客户端版本、硬件或运行规格与清单不符时，要求使用新目录。不同结果目录可用于完整重测。
- `state.json` 记录当前点、轮次与状态；`manifest.json` 保存环境与规格。每轮有命令、官方详细输出、逐请求 JSONL 和客户端日志，校验结果保存在该轮的 `verified.json`。对账请求数、配比、实际长度、输出总量、吞吐和 TTFT P95。传输失败、空输出、提前结束、缓存命中等情况保留证据并中止。
- 吞吐采用每轮总 token / 整轮墙钟时长，跨轮取中位数。Decode 的整机输出吞吐包含请求的 Prefill 时间；TPOT 和 ITL 用来观察进入生成后的速度。TTFT/E2E/TPOT 按请求合并计算分位数；ITL 合并 SGLang 官方间隔样本，流式块含多 token 时采用该版本客户端折算值。输出一 token 时 TPOT、ITL 无定义。
- 同机 `telemetry.jsonl.gz` 保存带时间戳的引擎、可选 DCGM 指标及采集错误。报告中高波动（吞吐或轮间 P99 的 CV > 10%，或轮间 P99 最大值/中位数 > 1.3）和饱和候选（相邻档吞吐增幅 ≤ 10%、P99 延迟上升 > 10%）作为复查线索。
- 完整结束生成 `report.html`、`points.csv` 和 `mixed.csv`，包含四张阶段热力图、两组吞吐–延迟曲线、混合分类延迟和异常点详情。在至少一个正式轮次完成后可用 `python3 baseline.py report --output 结果目录` 查看已完成部分。正式数据与历史回放示例分开保存。

[SGLang 官方在线服务压测指南](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)

单 token 请求按首个携带正数 `meta_info.completion_tokens` 的流事件计时。特殊 token 可解码为空文本，记录器保存 `empty_text`，并核对服务端实际生成数。混合组按长度配方派生子种子，分组生成后恢复调度器的随机数状态。

每轮 `verified.json` 保存官方 `accept_length`，`points.csv` 汇总各轮可用值的中位数，缺失留空。当前客户端从服务的 `avg_spec_accept_length` 取值，含义依服务统计窗口而定。配置快照同时记录 MoE 后端、SWA 有界回放和 HiCache 配置；遥测保留通用 KV 和 Full/SWA 池的使用率。

在本目录执行 `python3 -B -m unittest test_baseline` 可检查矩阵和互斥。设置 `BASELINE_REPLAY` 为一轮 512/1024、并发 1、100 条请求的原始归档目录，可同时检查真实统计和续跑。首次迁移到另一套 SGLang 环境时先运行 `check`。
