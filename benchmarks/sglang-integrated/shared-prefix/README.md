# 场景 2 · 共享前缀客户端

适用 SGLang `0.0.0.dev1+gc1c287a42`。[实验配置与结果](../../../experiments/deepseek-v4.1-flash-1017-h200-8x/)

| 工具 | 作用 |
|---|---|
| [client.py](client.py) | 原生 GSP 生成和流式请求，记录顺序、指纹、实际输入输出长度、缓存命中和 Prefill 时间戳 |
| [hot_client.py](hot_client.py) | 复用前缀与组序，更换问题，支持发压前核对完整提示和检查跨轮重复 |
| [capture_round.py](capture_round.py) | 检查空闲，按需清缓存并核验成功日志，采集服务配置、引擎与 GPU 遥测、服务日志和 Delayer 决策计数差 |
| [analyze.py](analyze.py) | 用 requests.jsonl 和 official.jsonl 计算分层 TTFT、TPOT、ITL、Goodput 和命中率，支持多轮合并 |
| [diagnostics.py](diagnostics.py) | 对记录了遥测和 TP0 日志的轮次统计 Prefill 批次、新算 token 和活跃 Tensor 分位数 |

从仓库根目录使用 Bash，设置 `MODEL`、`TOKENIZER`、服务地址 `URL`、容器名 `CONTAINER` 及 DCGM 地址 `GPU_METRICS`。以下示例在能读取 Docker 日志且安装对应 SGLang 的环境运行。可在采集器的 `--` 后换用 `docker exec` 启动容器内客户端，前提是两侧共享轮次工作目录。

```bash
TOOLS="$PWD/benchmarks/sglang-integrated/shared-prefix"
RUNS="$PWD/runs/shared-prefix"
common=(--backend sglang --base-url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER"
  --dataset-name generated-shared-prefix --num-prompts 320
  --gsp-num-groups 16 --gsp-prompts-per-group 20 --gsp-system-prompt-len 4096
  --gsp-question-len 512 --gsp-output-len 512 --gsp-range-ratio 1
  --max-concurrency 64 --request-rate inf --temperature 0 --warmup-requests 0
  --cache-report --output-details --disable-tqdm --output-file official.jsonl)
capture=(python3 "$TOOLS/capture_round.py" --url "$URL" --container "$CONTAINER" --gpu-metrics "$GPU_METRICS")
export HF_HUB_OFFLINE=1 SGLANG_IS_IN_CI=0
mkdir -p "$RUNS/warmup"
(cd "$RUNS/warmup" && "${capture[@]}" --flush -- python3 "$TOOLS/client.py" "${common[@]}" --seed 20261126)
```

冷测在新的 r01～r05 目录中复用上述命令，每次加 `--flush`，依次用种子 20261127～20261131。使用 `groups.json` 核对跨轮组指纹与分组数。热测先用种子 20261131 跑一轮准备轮，在同一服务上保留缓存。前缀种子保持 20261131，问题种子单独指定：

```bash
mkdir -p "$RUNS/hot-r01"
(cd "$RUNS/hot-r01" && GSP_QUESTION_SEED=20261132 "${capture[@]}" -- \
  python3 "$TOOLS/hot_client.py" "${common[@]}" --seed 20261131)
python3 "$TOOLS/analyze.py" "$RUNS/hot-r01"
python3 "$TOOLS/diagnostics.py" "$RUNS/hot-r01"
```

复测 B1 时设置 `GSP_REFERENCE_PAIRS` 为原配置热 r01 的 `prefix-pairing.json` 绝对路径，逐条检查相同输入。r02～r05 取消该变量，问题种子递增到 20261136；用 `GSP_PREVIOUS_PAIRS` 串联此前各正式轮的配对文件（使用系统路径分隔符），检查前缀相同、整条提示无重复。每轮使用新目录，多轮汇总可将多个目录同时传给分析程序。原始响应和遥测放在忽略的 `runs/` 下。
