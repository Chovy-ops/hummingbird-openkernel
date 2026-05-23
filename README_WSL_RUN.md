## CUDA 单任务实验结果记录

本地 WSL CUDA 环境已经完成三个单任务真实 CUDA workload 检查，均使用 PyTorch/torchvision 后端运行，并成功采集到 GPU 利用率、显存占用、HP 延迟、LP 吞吐、bubble 利用率和 preemption delay 等指标。

### 实验结论一句话

三个单任务 CUDA 实验均已跑通真实 PyTorch/torchvision 后端并采集到 GPU 指标；ResNet50 和 Transformer 属于较轻推理负载，均有 2/3 的高优先级请求满足 SLO，而 MobileNetV2 训练负载更重，GPU 利用率最高但当前配置下高优先级 SLO 达成率为 0%。

### ResNet50 single CUDA

- 配置文件：`configs/resnet50_single.json`
- 输出日志：`/tmp/hb_resnet50_single_cuda.jsonl`
- HP 请求数：3
- HP SLO 达成率：66.7%
- HP P50 延迟：约 17.05 ms
- HP P99 延迟：约 509.57 ms
- GPU 平均利用率：6.0%
- GPU 最大显存占用：427 MB
- 说明：ResNet50 推理真实 CUDA 路径已跑通，但存在一个冷启动/高延迟请求导致 P99 较高。

### Transformer single CUDA

- 配置文件：`configs/transformer_single.json`
- 输出日志：`/tmp/hb_transformer_single_cuda.jsonl`
- HP 请求数：3
- HP SLO 达成率：66.7%
- HP P50 延迟：约 0.69 ms
- HP P99 延迟：约 255.41 ms
- GPU 平均利用率：1.5%
- GPU 最大显存占用：221 MB
- 说明：Transformer 推理任务较轻，GPU 占用较低，大多数请求延迟很低，但仍有一个高延迟请求影响 P99。

### MobileNetV2 training single CUDA

- 配置文件：`configs/mobilenetv2_train_single.json`
- 输出日志：`/tmp/hb_mobilenetv2_train_single_cuda.jsonl`
- HP 请求数：3
- HP SLO 达成率：0%
- HP P50 延迟：约 41.34 ms
- HP P99 延迟：约 846.71 ms
- GPU 平均利用率：39.5%
- GPU 最大利用率：77.0%
- GPU 最大显存占用：1615 MB
- 说明：MobileNetV2 训练任务明显更重，能够产生较高 GPU 负载，但当前配置下高优先级请求全部未满足 SLO，说明训练负载对延迟影响更明显。

### 当前判断

这三个实验说明本地 WSL 环境已经具备真实 CUDA/PyTorch workload 运行能力，summary 中已经包含 `hp_p50_latency_us`、`hp_p95_latency_us`、`hp_p99_latency_us`、`gpu_util_avg_pct` 和 `gpu_memory_used_max_mb` 等关键指标。后续优化重点不是环境问题，而是调整 warmup、SLO、任务规模以及进一步接入 Hummingbird 的 split-kernel 调度逻辑。
