# Hummingbird 复现交接状态

用途：新开对话时，先读本文件即可了解当前复现进度、关键入口和下一步任务；无需完整通读代码库。

## 当前结论

当前仓库已经从初始骨架推进为一个可构建、可测试、带 CUDA hook、runtime API hint hook、memory hook、synthetic benchmark、trace/evaluation tooling 的 Hummingbird 原型。

仍未达到论文实验级完整复现。baseline 实验已按用户要求排除，不再推进 REEF/Orion/LithOS 对照。

## 已完成内容

### 1. 复现蓝图与约束

- 新增 `REPRODUCTION_BLUEPRINT.md`。
- 包含 Mermaid 架构图、Step 1-5 复现路线、模块接口、日志规范、hook 环境变量、数据集 trace schema。
- 明确安全协议：Shell 清理不得使用强制删除参数，只允许 `rm -r`。

### 2. Kernel Splitter

关键文件：

- `kernel_splitter/include/hummingbird/kernel_splitter/split_log.hpp`
- `kernel_splitter/src/split_log.cpp`
- `kernel_splitter/src/ptx_transform.cpp`
- `kernel_splitter/src/module_hook.cpp`
- `kernel_splitter/src/online_profiler.cpp`
- `kernel_splitter/test/selftest.cu`
- `kernel_splitter/test/smoke_kernel.cu`

已完成：

- `SplitLogWriter` + `SplitLogReader`。
- split log 支持 JSON-lines 读取，并按 fingerprint hash 查最新 split decision。
- `cuLaunchKernel` hook 可优先读取 `HB_SPLIT_LOG`，未命中时回退 `HB_SPLIT_BLOCKS`。
- `HB_TASK_PRIORITY=high|low`：高优先级进程保持原始 launch，低优先级进程才 split。
- `HB_QUEUE_BOUND_SPLITS`：默认每个 LP split launch 后同步 stream，保证 device queue 至多一个 LP split-kernel。
- PTX transform 支持 `__hb_off_x/y/z` 参数注入和 `%ctaid.x/y/z` offset 改写。
- PTX transform 增加幂等保护，避免重复注入 offset 参数。
- PTX transform 增加安全 guard：遇到 `grid.sync` / grid-level sync / cluster barrier 不 transform。
- online profiler 增加 CPU 可测 helper：
  - `make_split_profile_plan()`
  - `finalize_profiled_split()`
  - `append_profiled_split_log()`
- GPU correctness selftest：
  - transformed PTX full launch vs split launches 输出一致。
  - 覆盖 2D `blockIdx.x/y` offset。
- grid decomposition selftest：
  - 体积守恒。
  - 3D grid 无重叠、无遗漏、不越界。

### 3. Runtime Scheduler

关键文件：

- `runtime_scheduler/include/hummingbird/runtime_scheduler/runtime_scheduler_core.hpp`
- `runtime_scheduler/src/runtime_scheduler_core.cpp`
- `runtime_scheduler/include/hummingbird/runtime_scheduler/bubble.hpp`
- `runtime_scheduler/include/hummingbird/runtime_scheduler/cuda_hint_bubble.hpp`
- `runtime_scheduler/include/hummingbird/runtime_scheduler/request_interval_predictor.hpp`
- `runtime_scheduler/include/hummingbird/runtime_scheduler/event_log.hpp`
- `runtime_scheduler/src/runtime_api_hint_hook.cpp`
- `runtime_scheduler/test/scheduler_selftest.cpp`
- `runtime_scheduler/test/runtime_api_hint_hook_selftest.cpp`

已完成：

- `RuntimeScheduler::enqueue_lp_from_log()`：split log decision 可直接驱动 LP 入队。
- `RuntimeSchedulerStats` + `stats_snapshot()`。
- small-bubble host API pattern detector：
  - `cudaMemcpyAsync -> cudaStreamSynchronize`
  - `NcclSendRecv`
- `BubbleDetector::observe_host_api_event()`。
- `RequestIntervalPredictor`：
  - 用 HP request interval EWMA 判断 large bubble 是否适合 consolidation。
- `RuntimeEventLogger`：
  - 直接写 evaluator 可读 JSONL。
  - 支持 `hp_request`、`lp_progress`、`preemption`、`bubble`。
- 新增 `hb_runtime_api_hint_hook` 共享库：
  - 拦截 `cudaMemcpyAsync` / `cudaStreamSynchronize`。
  - 将 host API 序列转换为 small-bubble hint。
  - 支持 `HB_RUNTIME_HINT_HOOK=0` 关闭。
  - 支持 `HB_RUNTIME_HOOK_LOG=/path/to/log.jsonl` 输出 hook 事件。
- 新增 runtime API hook CPU-safe 自测试，验证 `cudaMemcpyAsync -> cudaStreamSynchronize` 与 NCCL hint 事件序列统计。

### 4. NVLink Memory Manager

关键文件：

- `nvlink_memory_manager/include/hummingbird/nvlink_memory_manager/chunk_metadata.hpp`
- `nvlink_memory_manager/src/chunk_metadata.cpp`
- `nvlink_memory_manager/include/hummingbird/nvlink_memory_manager/nvlink_memory_manager.hpp`
- `nvlink_memory_manager/src/nvlink_memory_manager.cpp`
- `nvlink_memory_manager/src/memory_api_hook.cpp`
- `nvlink_memory_manager/test/nvlink_memory_selftest.cpp`

已完成：

- chunk metadata 增加 ownership：
  - `ChunkOwnerPriority::High`
  - `ChunkOwnerPriority::Low`
  - `ChunkOwnerPriority::Unowned`
- `select_low_priority_victim()`：只允许低优先级 chunk 作为 victim。
- `NvLinkMemoryManager::register_allocation()` / `unregister_allocation()`。
- `startup_for_test()` 用于无 GPU/CI 测试。
- 新增 `hb_nvlink_memory_hook` 共享库。
- hook 覆盖：
  - `cuMemAlloc`
  - `cuMemAllocManaged`
  - `cuMemFree`
- `HB_MEMORY_PRIORITY=high|low` 标记 allocation ownership。
- selftest 覆盖 HP 不可驱逐、LP 可驱逐、free 后不可驱逐。

### 5. Evaluation / Dataset / Benchmark

关键文件：

- `scripts/evaluate_logs.py`
- `scripts/generate_request_trace.py`
- `scripts/validate_request_trace.py`
- `scripts/run_trace_workload.py`
- `scripts/run_trace_experiment.sh`
- `scripts/run_standard_workloads.py`
- `scripts/run_standard_experiment.sh`
- `scripts/workloads/standard_tasks.py`
- `configs/standard_workloads.json`
- `configs/standard_workloads_smoke.json`
- `scripts/run_synthetic_with_hooks.sh`
- `scripts/run_llamacpp_with_hummingbird.sh`
- `benchmarks/synthetic_eval.cu`
- `benchmarks/CMakeLists.txt`
- `benchmarks/fixtures/sample_eval.jsonl`
- `datasets/fixtures/request_trace.jsonl`

已完成：

- evaluator 可汇总：
  - HP request count
  - HP SLO attainment
  - HP P99 latency
  - LP throughput
  - preemption P99 delay
  - bubble harvest ratio
- synthetic CUDA benchmark `hb_synthetic_eval`。
- synthetic benchmark 会产出 evaluator 可读 JSONL。
- `run_synthetic_with_hooks.sh`：
  - `LD_PRELOAD` 加载 kernel splitter hook + memory hook。
  - 运行 synthetic benchmark。
  - 自动调用 evaluator。
- request trace schema：
  - `request_id`
  - `arrival_us`
  - `priority`
  - `input_tokens`
  - `output_tokens`
  - `slo_us`
- synthetic BurstGPT-like trace generator。
- trace validator / summarizer。
- trace-driven synthetic workload runner：
  - 输入 request trace JSONL。
  - 输出 evaluator 可读 HP/LP/preemption/bubble JSONL。
  - 用 arrival gap 模拟 small/large bubble harvesting。
  - 用 split tick 模拟 LP split-kernel preemption delay。
- `run_trace_experiment.sh` 端到端串联：
  - validate request trace。
  - run trace workload。
  - evaluate logs 并输出 summary JSON。
- 赛题标准 workload suite：
  - CNN 推理：ResNet50 inference。
  - Transformer 推理：PyTorch TransformerEncoder inference。
  - 批量训练：MobileNetV2 training。
  - `configs/standard_workloads.json` 支持自定义 `priority`、`concurrency`、`batch_size`、`slo_us`。
  - 当前环境未安装 `torch/torchvision` 时会自动使用同名 deterministic synthetic fallback，保证结构和测试可跑。
- `run_standard_experiment.sh` 端到端串联：
  - validate request trace。
  - run standard workloads。
  - evaluate logs 并输出 summary JSON。
- llama.cpp runner 脚本骨架：
  - `run_llamacpp_with_hummingbird.sh`
  - 需要外部提供已构建 llama executable 和 `.gguf` 模型。

## 当前验证状态

常规验证命令：

```bash
cmake --build /root/hummingbird/build-lite
ctest --test-dir /root/hummingbird/build-lite --output-on-failure
```

当前 CTest 已扩展到 9 个测试：

- `hb_kernel_splitter_selftest`
- `hb_runtime_scheduler_selftest`
- `hb_runtime_api_hint_hook_selftest`
- `hb_nvlink_memory_manager_selftest`
- `hb_synthetic_eval_smoke`
- `hb_eval_fixture_check`
- `hb_request_trace_fixture_check`
- `hb_trace_workload_fixture_check`
- `hb_standard_workload_fixture_check`

最近一次结果：`9/9 tests passed`。

hook smoke workflow 已跑通过：

```bash
bash /root/hummingbird/scripts/run_synthetic_with_hooks.sh \
  /root/hummingbird /root/hummingbird/build-lite /tmp/hb_synthetic_hooks.jsonl
```

数据集 fixture 校验入口：

```bash
python3 /root/hummingbird/scripts/validate_request_trace.py \
  /root/hummingbird/datasets/fixtures/request_trace.jsonl --check
```

trace-driven workload 端到端实验入口：

```bash
bash /root/hummingbird/scripts/run_trace_experiment.sh \
  /root/hummingbird \
  /root/hummingbird/datasets/fixtures/request_trace.jsonl \
  /tmp/hb_trace_workload.jsonl \
  /tmp/hb_trace_workload_summary.json
```

最近一次 fixture trace 结果：

```json
{
  "bubble_harvest_ratio": 0.26181818181818184,
  "hp_p99_latency_us": 4176.0,
  "hp_requests": 3.0,
  "hp_slo_attainment": 1.0,
  "lp_throughput_items_per_s": 11764.70588235294,
  "preemption_p99_delay_us": 70.0
}
```

赛题标准 workload 端到端实验入口：

```bash
bash /root/hummingbird/scripts/run_standard_experiment.sh \
  /root/hummingbird \
  /root/hummingbird/configs/standard_workloads.json \
  /root/hummingbird/datasets/fixtures/request_trace.jsonl \
  /tmp/hb_standard_workloads.jsonl \
  /tmp/hb_standard_workloads_summary.json
```

快速 smoke 配置：

```bash
bash /root/hummingbird/scripts/run_standard_experiment.sh \
  /root/hummingbird \
  /root/hummingbird/configs/standard_workloads_smoke.json \
  /root/hummingbird/datasets/fixtures/request_trace.jsonl \
  /tmp/hb_standard_workloads_smoke.jsonl \
  /tmp/hb_standard_workloads_smoke_summary.json
```

最近一次 standard workload smoke 结果：

```json
{
  "bubble_harvest_ratio": 0.022430642857142857,
  "hp_p99_latency_us": 1420.09,
  "hp_requests": 3.0,
  "hp_slo_attainment": 1.0,
  "lp_throughput_items_per_s": 6368.83854675842,
  "preemption_p99_delay_us": 0.0
}
```

## 重要环境变量

Kernel hook：

- `HB_SPLIT_KERNELS=kernel_a,kernel_b`
- `HB_TASK_PRIORITY=high|low`
- `HB_SPLIT_LOG=/path/to/split.jsonl`
- `HB_SPLIT_BLOCKS=128`
- `HB_QUEUE_BOUND_SPLITS=1|0`

Runtime API hint hook：

- `HB_RUNTIME_HINT_HOOK=1|0`
- `HB_RUNTIME_HOOK_LOG=/path/to/runtime-hook-events.jsonl`

Memory hook：

- `HB_MEMORY_PRIORITY=high|low`

Workflow：

- `LD_PRELOAD=<kernel_hook>:<runtime_api_hint_hook>:<memory_hook>`

## 仍待完成内容

baseline 实验不做。剩余任务集中在真实模型 workload、自动 profiling、完整调度接管和多 GPU memory offload。

### A. Workload 接入

当前状态：

- 已完成 trace-driven synthetic workload 闭环：
  - 给定 request trace。
  - 运行 HP/LP synthetic workload model。
  - 输出 evaluator metrics。
- 已完成赛题标准 workload suite 第一版：
  - ResNet50 inference。
  - Transformer inference。
  - MobileNetV2 training。
  - 支持配置优先级与并发数。
  - 有 PyTorch/torchvision 时使用真实模型；当前环境无 PyTorch 时使用 synthetic fallback。
- 已支持 synthetic trace generator 生成较大数据集后直接跑实验。
- 本机 `/root/llama.cpp` 有源码，但未发现已构建 `llama-cli` / `llama-server`。
- 未发现 `.gguf` 模型文件。
- 还没跑真实 llama.cpp HP/LP workload。
- 已接 PyTorch/torchvision workload adapter，但当前环境未安装 PyTorch，尚未用真实 PyTorch backend 验证。

已有入口：

```bash
HB_TASK_PRIORITY=high HB_MEMORY_PRIORITY=high \
  bash /root/hummingbird/scripts/run_llamacpp_with_hummingbird.sh \
  /root/hummingbird /path/to/llama-cli /path/to/model.gguf -p "hello" -n 32
```

下一步：

- 安装/提供 PyTorch 与 torchvision 后，用真实 backend 跑 `run_standard_experiment.sh`。
- 将 `run_standard_workloads.py` 与 Hummingbird CUDA hook/scheduler 更深集成，记录真实 hook 侧 preemption/bubble。
- 构建 llama.cpp。
- 准备小型 `.gguf` 模型。
- 用 HP runner 跑 serving/inference。
- 用 LP runner 跑 background inference/training。
- 将真实 latency / throughput 写成 `RuntimeEventLogger` schema。

### B. 完整 RuntimeScheduler hook 接管

未完成：

- 当前 `cuLaunchKernel` hook 可以 split LP kernel，但还不是完整 RuntimeScheduler 托管。
- 真实 HP/LP kernel queue 尚未完全接入 Driver API hook。
- 当前 queue-bound mode 用 `cuStreamSynchronize` 保证正确抢占边界，开销较高。
- 还未用论文 kernel-tick pacing 替换 hook 里的同步队列控制。

下一步：

- 将 low-priority `cuLaunchKernel` 转换为 `RuntimeScheduler::enqueue_lp_from_log()`。
- 将 high-priority `cuLaunchKernel` 转换为 `RuntimeScheduler::enqueue_hp()`。
- 将 hook 内 split launch 发射迁入 scheduler worker。
- 用 `KernelTickPacer` 控制 split launch interval。

### C. 自动 Online Profiling

未完成：

- 已有 profiling plan 和 decision helper，但还没有真实自动采样循环。
- 没有对每个 kernel 自动试跑多个 candidate split sizes。
- 没有 warmup、收敛、缓存、profiling 状态机。

下一步：

- 在 hook 中识别首次出现的 LP kernel fingerprint。
- 对 candidate blocks 运行 transformed split launches 并记录 cudaEvent time。
- 调用 `finalize_profiled_split()`。
- 写入 split log。
- 后续 launch 直接查 split log。

### D. 完整 small-bubble hooks

当前状态：

- small-bubble pattern detector 已接入 runtime API hint hook。
- 已拦截：
  - `cudaMemcpyAsync`
  - `cudaStreamSynchronize`
- 仍未拦截：
  - NCCL send/recv APIs

下一步：

- 扩展现有 runtime API hint hook，增加 NCCL send/recv interposition。
- 将 hook 产生的 small-bubble hint 与全局 RuntimeScheduler 实例打通。
- 用 CUDA event marker 确认 small bubble start。

### E. NVLink / UVM offload 执行路径

未完成：

- 当前 memory manager 是控制面原型。
- 还没有真实 chunk/page migration。
- 还没有 peer HBM placement 执行。
- 还没有 host DRAM fallback 执行。
- 尚未在多 GPU / NVSwitch 环境验证 congestion score。

下一步：

- 将 low-priority victim chunk 与 `EvictionDestination` 绑定。
- 对 peer HBM 路径实现迁移/映射。
- 对 Host DRAM fallback 实现迁移/释放。
- 记录 memory event JSONL。

### F. 真实数据集

当前状态：

- 已有 synthetic request trace fixture。
- 已有 trace generator 和 validator。
- 没有论文真实 BurstGPT trace。
- 没有模型文件。
- 没有 PyTorch 数据集。

下一步：

- 如果用户提供 BurstGPT trace，转换为当前 JSONL schema。
- 如果没有，使用 `generate_request_trace.py` 生成 synthetic trace 做端到端验证。
- llama.cpp 使用 `.gguf` 模型；PyTorch 训练可先用 synthetic tensors 或 torchvision fake data。

## 建议下一步优先级

1. 构建 llama.cpp 并准备一个小 `.gguf` 模型，跑真实 HP inference smoke。
2. 将 `cuLaunchKernel` hook 真正接到 `RuntimeScheduler` 队列，而不是 hook 内同步 split。
3. 增加自动 online profiling loop，生成真实 split log。
4. 将 runtime API hint hook 与完整 RuntimeScheduler worker 打通，并扩展 NCCL send/recv hook。
5. 扩展 NVLink memory manager 的真实 migration/offload。

## 不要做的事

- 不要再做 baseline 对照实验，用户已明确 baseline 不用跑。
- 不要删除已有 build 目录或产物，除非用户明确要求。
- 如果清理目录，只能使用 `rm -r`，不要使用强制删除参数。
- 不要回滚未确认的用户改动。

