# 场景 4 · Agent 长链与会话传输

[实验报告与数据](../../../experiments/deepseek-v4.1-flash-1017-h200-8x/scene-4-agent-rollout/)。`SGLANG_SOURCE` 指向与服务匹配的源码根目录，需包含 `benchmark/agentic-rollout/simulate.py`。客户端复用原生生成器、任务组和信号量，额外记录会话开闭、工具等待、上行 token ID 和实际请求体字节数。

在忽略的 `runs/` 下按配置与种子创建独立的窗口目录，设置 `TOOLS` 为本工具目录绝对路径。每次启动使用 2 个会话 × 2 轮预热，在空闲时清缓存，再开始正式窗口。新建窗口中运行：
```bash
python3 "$TOOLS/client.py" --base-url "$URL" --tokenizer "$TOKENIZER" --trust-remote-code \
  --conversations 256 --concurrency 64 --initial-tokens 8192 --tool-tokens 1024 \
  --output-tokens 256 --turns 16 --tool-delay 0.5 2.0 --mode ordinary \
  --seed 20261127 --timeout 600 --output-dir "$PWD/native"
python3 "$TOOLS/score.py" .
```
将 `--mode` 改为 `full-history` 可测完整历史重传。普通 Session API 与服务端 Session Radix 开关分别配置。TTFT 从生成请求提交计起，rollout 时长另计排队、工具等待及会话开闭。`score.py --check WINDOW` 可只读复算归档。

[observe.py](observe.py) 复用[多轮采集器](../multiturn-hicache/observe.py)，另统计活跃 KV/SWA 水位及会话释放计数。用其 `Observer(slot)` 在客户端前后采集，把正式窗口服务日志保存在 `server.log`，运行计分器写出 `window.json` 后执行 `python3 "$TOOLS/observe.py" WINDOW > WINDOW/mechanism.json`。
