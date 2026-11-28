# DeepSeek V4.1 Flash × 8× H200 × SGLang

本文摘录 SGLang 官方 Cookbook 的配置及其验证状态。2026-11-26～28 已在单机 8×H200 上对 1017 完成本地部署、35 点基线及两类场景实测。实际引擎版本、启动参数和结果见[本地实验索引](../../../../experiments/deepseek-v4.1-flash-1017-h200-8x/)。

## 官方配方的验证状态

| 模型权重 | 低延迟 | 高吞吐 |
|---|---|---|
| DeepSeek-V4.1-Flash | 官方已验证 | 官方已验证 |
| DeepSeek-V4.1-Flash-1017 | 官方提供，尚未验证 | 官方提供，尚未验证 |

官方配置源直接标注了上述状态。已验证代表该组合在真实硬件与权重上运行过，不意味着对任何工作负载都是全局最优。1017 权重不能直接继承普通 Flash 的验证结论。

## 环境

- 单节点 8× H200，TP8 + EP8。
- 权重：FP4 路由专家、FP8 稠密权重（官方选择器标为 FP4）。
- Cookbook 当前推荐镜像：`lmsysorg/sglang:latest`。文档同时说明该模型支持尚未进入常规 pip 发布版本；实际部署时应记录镜像 digest 和 SGLang commit，不要把 latest 当固定版本。
- 离线机器使用预先准备好的镜像和挂载的本地模型目录。

## 官方配方：公共配置

下面表格保存 H200 选择器的公共参数，模型路径按权重版本替换。

| 参数 | 值 |
|---|---|
| `--tp` | 8 |
| `--ep-size` | 8 |
| `--mem-fraction-static` | 0.8 |
| `--attention-backend` | dsv4 |
| `--moe-runner-backend` | flashinfer_mxfp4 |
| `--cuda-graph-max-bs-decode` | 64 |
| `--reasoning-parser` | auto |
| `--tool-call-parser` | auto |
| `--trust-remote-code` | 启用（仅使用可信权重及代码） |

## 1017 启动命令

根据官方配置参数重新组装，使用本地路径及本机监听地址。以下是尚待本地验证的候选配置。

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
common=(
  --model-path "$MODEL_PATH"
  --tp 8 --ep-size 8
  --mem-fraction-static 0.8
  --attention-backend dsv4
  --moe-runner-backend flashinfer_mxfp4
  --cuda-graph-max-bs-decode 64
  --reasoning-parser auto --tool-call-parser auto
  --trust-remote-code
  --host 127.0.0.1 --port 30000
)
# 低延迟：官方 1017 H200 选择器附加项
sglang serve "${common[@]}" --enable-decoder-swa-bounded-replay

# 高吞吐：停止上一个测试服务后再启动此配置
# sglang serve "${common[@]}" --max-running-requests 256
```

普通 Flash 官方已验证配置与公共配置一致：低延迟不附加项，高吞吐附加 `--max-running-requests 256`。注意 H200 这四个选择器配置均未显式启用 DSpark，不能直接套用其他 GPU 的低延迟配方。

## 已知注意事项

- H200 的 CUDA Graph 捕获需要保留额外显存。官方选择器将静态显存比例设为 0.8、Decode Graph 最大 batch 设为 64。
- Hopper 不使用 MXFP8 稠密计算路径。不要随意替换 GEMM 后端；启动日志中检查实际选择的 kernel，性能异常时再分析是否落入慢速回退实现。
- SWA bounded replay 会改变数值计算路径；对严格 logprob 一致性的任务需单独验证。
- HiCache、PD 分离等 Playground 选项属于额外实验，请勿将其当成上述 H200 单节点配方的已验证组成部分。

## 压测及本地证据

1017 权重已在本地 DSpark + HiCache 一体化配置上完成端到端压测。上表的官方低延迟、高吞吐候选配置仍待分别验证。[本地环境、实际参数及 18 轮结果](../../../../experiments/2026-11-26-dsv41-flash-h200-8x-baseline/README.md)

## 来源

- [SGLang DeepSeek V4.1 Cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1)
- [官方选择器配置源码（验证状态及参数）](https://github.com/sgl-project/sglang/blob/main/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx)
- [SGLang Benchmark 指南](https://docs.sglang.io/cookbook/base/benchmarks/autoregressive_model_benchmark)
