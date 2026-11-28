# 场景 3 · 长多轮对话与 HiCache

[实验报告与数据](../../../experiments/deepseek-v4.1-flash-1017-h200-8x/scene-3-multiturn-hicache/)。使用匹配的 SGLang 源码版本 `c1c287a42` 和 Python 环境，将 `SGLANG_SOURCE` 指向包含 `benchmark/hicache/bench_multiturn.py` 的源码根目录。端口、模型路径与服务实例按部署环境填写。

在仓库之外或忽略的 `runs/` 下新建每个窗口的空目录。正式实验前预热 160 个会话 × 2 轮，确认空闲后清缓存，再开始正式窗口。以下命令将请求和窗口元数据保存到当前目录：
```bash
python3 "$TOOLS/client.py" --num-clients 320 --num-rounds 6 --max-parallel 64 \
  --request-length 2048 --sub-question-input-length 512 --output-length 512 \
  --range-ratio 1.0 --distribution poisson --request-rate 16 --ready-queue-policy random \
  --disable-auto-run --disable-random-sample --model-path "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" --seed 20261128
python3 "$TOOLS/score.py" .
```
`TOOLS` 为本目录绝对路径。对已有 `score.json` 的窗口使用 `score.py --check WINDOW` 只读复算。客户端记录实际 SSE 到达时间，并将上一步真实输出拼入下一轮历史。同种子保证新问题一致，异步完成顺序可变。

[observe.py](observe.py) 的 `Observer(slot)` 提供 `start()` 和 `stop()`，在客户端运行前后采集引擎与 DCGM 指标。将测量窗口的带时间戳服务日志保存为 `server.log`，然后用 `python3 "$TOOLS/observe.py" WINDOW > WINDOW/mechanism.json` 离线汇总。可通过 `ENGINE_METRICS_URL`、`GPU_METRICS_URL` 设置观测端点。原始请求与遥测留在运行目录。
