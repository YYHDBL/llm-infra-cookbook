# llm-infra-cookbook
国产大模型推理与算力调优 Cookbook：跨硬件部署、测试、性能调优与可复用 Agent Skills。

## 项目定位

面向国产大模型与多厂商算力平台的实用推理工程知识库，以 NVIDIA H200 为参考平台，逐步覆盖 PPU、昇腾及其他国产加速卡。复用官方 Cookbook 中已经验证的配置，将本地实验集中在未验证组合、实际业务负载和性能瓶颈上。

## 目录结构

目录按用途组织。目前已有 H200 配方、实时监控模板、SGLang 基准和本地实验记录。

```text
llm-infra-cookbook/
├── README.md            # 项目入口、目录说明、配方索引
├── sop/                 # 通用硬件巡检、压测、诊断与调优流程
├── hardware/            # 厂商及型号相关的硬件、驱动、通信、监控
│   ├── nvidia/h200/
│   ├── alibaba/m890/
│   └── huawei/910b/
├── models/              # 模型架构、权重格式与推理相关注意事项
├── recipes/             # 模型 × 硬件规格 × 推理框架
│   └── deepseek-v4.1-flash-1017/
│       └── h200-8x/sglang/
│           └── README.md
├── benchmarks/          # 统一负载、指标口径、压测工具与脚本
├── experiments/         # 实验原始结果、日志、配置快照及复盘
├── troubleshooting/     # 已知问题、诊断证据与解决办法
└── skills/              # 可复用的 Agent SKILL.md 与执行脚本
```

## 配方索引

| 模型 | 硬件 | 框架 | 状态 |
|---|---|---|---|
| DeepSeek V4.1 Flash / 1017 | 8× H200 | SGLang | [官方配方](recipes/deepseek-v4.1-flash-1017/h200-8x/sglang/README.md)：普通 Flash 官方已验证；1017 待验证 |

## 基准与实验索引

| 内容 | 入口 |
|---|---|
| 一体化 SGLang 服务的 32K 输入基准（35 点）、断点续跑、离线报告 | [基准使用说明](benchmarks/sglang-integrated/README.md) |
| H200 实时性能面板与 Prometheus 抓取配置 | [监控模板](hardware/nvidia/h200/monitoring/README.md) |
| 2026-11-26，DeepSeek-V4.1-Flash-1017，8× H200，三组负载 18 个正式轮次 | [本地实验及逐轮结果](experiments/2026-11-26-dsv41-flash-h200-8x-baseline/README.md) |
| 2026-11-27，8× H200，64 并发混合负载，PDI=0 与 1 | [五轮 SLO 对照与 Decode 等待时间](experiments/2026-11-27-dsv41-flash-h200-8x-pdi1/README.md) |
| 2026-11-27，8× H200，64 并发混合负载，PDI=0、1、2 | [三组延迟、吞吐与调度等待对照](experiments/2026-11-27-dsv41-flash-h200-8x-pdi2/README.md) |

## 如何使用

1. 在 `hardware/` 确认设备规格、运行环境与可用工具。
2. 在 `models/` 了解影响推理的架构特性，在 `recipes/` 选择与当前硬件、模型和框架匹配的配置。
3. 按 `sop/` 和 `benchmarks/` 执行基线测试、定位瓶颈并进行对照实验。
4. 在 `experiments/YYYY-MM-DD-模型-硬件-主题/` 归档运行条件、代码版本、指标汇总、结论及原始归档标识。大型逐请求数据、服务日志、profiler trace 与生成报告保存到持久存储；工作副本可放在忽略的 `runs/` 中。
5. 将已经验证、反复使用的工作流提炼成 `skills/`，供 Agent 调用。

## 配方与实验记录规范

每份配方应记录硬件及卡数、模型 checkpoint 与量化格式、框架和镜像版本、启动命令、压测配置、适用场景、已知限制以及原始来源。性能数字必须注明负载、并发、输入输出长度、预热及缓存状态，并关联实验结果。

验证状态统一区分：**官方已验证**、**官方提供但待验证**、**本地已跑通**、**本地已完成性能验证**。官方配方可以作为初始基线，但不将某个特定场景下的最优配置推广到所有硬件或负载。

Agent 可以提出候选配置、执行实验和整理结论，但测试指标、质量门槛与最终复测应保持独立，避免将未经验证的结果标记为最佳实践。

通用调度、统计和报表代码在 `benchmarks/` 维护一份。后续每次实验引用对应提交，仅将该次特有的启动参数、对照脚本或补丁放入实验目录。稳定的部署经验更新到相应配方，硬件监控模板归入 `hardware/`。

## 参考资料

- [SGLang Cookbook](https://docs.sglang.io/cookbook/intro)
- [SGLang Benchmark and Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling)
- [InferenceBench](https://inferencebench.ai/)
