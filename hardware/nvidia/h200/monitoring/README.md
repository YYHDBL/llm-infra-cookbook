# H200 实时监控

[Prometheus 抓取配置示例](prometheus.example.yml) 假设三个端点对采集进程本机可见。将三个 job 合并到已有配置，按部署位置替换目标地址与 host 标签。远程采集 SGLang 时可使用已有的只读指标代理。用 `promtool check config` 校验后重载，在 Targets 页面确认三个目标均为 UP。

将 [Grafana 仪表板](grafana.json) 导入 Grafana，Prometheus 数据源 UID 为 `h200-prom`。按 host 选择机器。GPU、节点和引擎的 job 名与示例一致。

- DCGM 提供逐卡 GPU 利用率、显存、温度、功率、SM/Tensor Core 活跃度与 NVLink 收发；实际指标取决于 exporter 的字段配置。
- Node Exporter 提供主机 CPU 和内存指标。SGLang 开启 `--enable-metrics` 后可查看队列、运行请求数、KV 占用和引擎侧延迟直方图。
- 正式轮次的 TTFT、TPOT、ITL、端到端延迟和吞吐由[压测客户端](../../../../benchmarks/sglang-integrated/README.md)计算。离线报告读取本机保存的逐请求数据与选定的服务器遥测，实时面板的滑动窗口与单轮统计窗口不同。
