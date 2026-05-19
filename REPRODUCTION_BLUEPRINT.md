# Hummingbird 论文复现蓝图

论文：*Hummingbird: SLO-Oriented GPU Preemption at Microsecond-scale*

目标：采用自底向上的方式复现 Hummingbird，在保证高优先级任务 SLO 的前提下，让低优先级任务以 split-kernel 形式收割 GPU idle bubbles，并在多 GPU 场景下通过 NVLink 扩展低优先级任务可用内存。

## 0. 工程约束

- 规格严格：核心函数必须有清晰输入、输出、边界条件和独立测试入口。
- 数据流追踪：核心实现处必须写明 `输入数据结构/规模 -> 输出数据结构/规模`，尤其是 grid 分解、PTX 改写、调度队列迁移和内存迁移决策。
- 数学到代码映射：论文公式或伪代码落地前，先在代码注释中写出原始 LaTeX 公式或伪代码逻辑，再写实现。
- 安全协议：任何 Shell/Linux 清理指令不得使用强制删除参数；如需清理目录，仅允许使用 `rm -r <path>`。
- 可测性：所有核心类和函数必须能被单独调用和测试，不能只通过完整系统黑盒验证。

## 1. 算法逻辑解析

Hummingbird 的核心不是传统 GPU 空间共享，而是把低优先级 kernel 变成可被微秒级打断的 split-kernel。高优先级任务到来时，调度器停止继续提交低优先级 split-kernel；当检测到小/大 bubble 时，再让低优先级任务 opportunistic 执行。

```mermaid
flowchart TD
    A[Application / Framework] --> B{CUDA API Hook}
    B -->|Low-priority cuLaunchKernel| C[Kernel Splitter]
    B -->|High-priority kernel/API hints| D[Runtime Scheduler]
    B -->|Memory APIs| E[NVLink Memory Manager]

    C --> C1[Kernel Fingerprint]
    C1 --> C2[Hardware + Occupancy Query]
    C2 --> C3[Online Profiling Samples]
    C3 --> C4[Optimal Split Decision]
    C4 --> C5[PTX Offset Injection]
    C5 --> C6[Splitting Log]

    C6 --> D
    D --> D1{Qhp empty?}
    D1 -->|No| D2[Set P_flag = true]
    D2 --> D3[Launch HP Kernel]
    D3 --> D
    D1 -->|Yes| D4[Detect Bubble]
    D4 -->|None| D
    D4 -->|Small| D5[GPU Sync]
    D4 -->|Large| D6[Consolidate LP Kernel]
    D6 --> D5
    D5 --> D7[Set P_flag = false]
    D7 --> D8[Kernel Tick Launch LP Splits]
    D8 -->|P_flag becomes true| D
    D8 -->|LP queue remains| D4

    E --> E1[Priority Memory Guidance]
    E --> E2[NVLink Congestion Monitor]
    E2 --> E3[Eviction Destination Selector]
    E3 -->|Clean NVLink peer| E4[Peer HBM]
    E3 -->|No clean peer| E5[Host DRAM]
```

### 论文逻辑到工程模块

- `kernel_splitter`：对应论文 §4.2 和 §5。负责 kernel fingerprint、硬件/occupancy 查询、split size 推导、PTX 注入、splitting log 生成。
- `runtime_scheduler`：对应论文 §4.3 Algorithm 1。负责高优先级队列、低优先级队列、bubble 检测、consolidation、kernel-tick pacing。
- `nvlink_memory_manager`：对应论文 §4.4。负责高优先级内存隔离、NVLink 拥塞探测、低优先级页面/块迁移目的地选择。

## 2. 数据结构与接口定义

### Mock 输入/输出规范

| 名称 | Mock 输入 | 预期输出 | 作用 |
| --- | --- | --- | --- |
| Kernel fingerprint | kernel name、grid/block dims、shared memory、PTX text | stable fingerprint key | 将运行时 kernel launch 匹配到 splitting log |
| Hardware caps | GPU id 或 mock SM 参数 | SM 数、SM 最大线程数、warp/occupancy 限制 | 计算第一阶段 split size |
| Profiling samples | `[(blocks_per_split, time_us)]` | refined split size、plateau time、memory-bound 标记 | 根据时间平台期确定最佳 split-kernel |
| PTX transform | PTX text、kernel name | injected PTX、diagnostic | 给 kernel 增加 block offset 参数并修正 `%ctaid` |
| Split log | fingerprint、hardware、split decision | JSON-lines record | runtime scheduler 的低优先级 kernel 拆分依据 |
| Runtime queues | `Qhp`、`Qlp`、bubble signal、`P_flag` | HP launch / LP split launch sequence | 复现 Algorithm 1 |
| NVLink monitor | peer latency baseline/current | congestion score matrix | 选择低干扰的 peer HBM |
| Eviction selector | home GPU、peer free bytes、score matrix | peer HBM 或 host DRAM | 低优先级内存迁移策略 |

### 当前骨架接口审计

现有工程已经建立了 CMake 分层和核心测试入口：

- `kernel_splitter/CMakeLists.txt`：`hb_kernel_splitter`、`hb_kernel_splitter_hook`、`hb_kernel_splitter_selftest`。
- `runtime_scheduler/CMakeLists.txt`：`hb_runtime_scheduler`、`hb_runtime_scheduler_selftest`。
- `nvlink_memory_manager/CMakeLists.txt`：`hb_nvlink_memory_manager`、`hb_nvlink_memory_manager_selftest`。

关键接口已存在，下一步应在这些接口上继续补强，而不是重写模块边界：

```cpp
// kernel_splitter: split size decision
OptimalSplitDecision finalize_decision(
    unsigned gx, unsigned gy, unsigned gz,
    const HardwareCaps& hw,
    const OccupancyEstimate& occ,
    const std::vector<std::pair<int, double>>& samples,
    double rel_tol = 0.02);

// kernel_splitter: grid -> split launch specs
std::vector<SplitLaunchSpec> decompose_grid(dim3 full_grid, int max_blocks_per_split);

// kernel_splitter: PTX injection
PtxTransformResult transform_kernel_ptx(const std::string& ptx, const std::string& kernel_name);

// runtime_scheduler: Algorithm 1 control plane
class RuntimeScheduler {
 public:
  void enqueue_hp(HpLaunchFn fn);
  void enqueue_lp(const LpKernelSlot& slot, LpLaunchSplitFn split_launch, LpLaunchConsolidatedFn full_launch);
  void start();
  void stop();
};

// nvlink_memory_manager: tiered eviction decision
EvictionDestination plan_eviction(int home_gpu, const std::vector<PeerCapacity>& peers) const;
```

### 必须补充的接口约束

- `SplitLaunchSpec` 必须保证拆分后总体积守恒：`sum(split.grid.x * split.grid.y * split.grid.z) == full_grid.x * full_grid.y * full_grid.z`。
- `PtxTransformResult` 必须区分“不匹配 kernel”“PTX 不支持”“已注入成功”三类状态，避免 runtime 静默 fallback。
- `RuntimeScheduler` 需要暴露只读统计接口，例如 HP 执行次数、LP split 次数、preemption delay、bubble 命中次数，用于 Step 5 验证。
- `NvLinkMemoryManager` 需要支持无 GPU / 单 GPU mock 模式，确保 CI 上仍可跑通纯 CPU 单元测试。

## 3. 核心模块实现计划

### 3.1 Kernel Splitter

论文公式需要在实现处以 LaTeX 注释保留：

```cpp
// Paper Eq. (1):
// \[
// N_{block} = N_{SM} \cdot o \cdot \frac{SM\_MAX\_THREADS}{THREADS\_PER\_BLOCK}
// \]
// Data flow: HardwareCaps + OccupancyEstimate + grid dims -> OptimalSplitDecision.
```

当前状态：

- 已有 `hardware_only_guess()` 和 `finalize_decision()`，可完成公式第一阶段和 profiling refinement。
- 已有 `decompose_grid()`，用于 `full_grid -> vector<SplitLaunchSpec>`。
- 已有 `transform_kernel_ptx()`，可为 PTX kernel 增加 `__hb_off_x/y/z` 并改写 `%ctaid.{x,y,z}`。
- 已有 `SplitLogWriter`，用于输出 JSON-lines splitting logs。

待完善：

- 为 `finalize_decision()` 增加更严格的边界测试：空 samples、非有限时间、memory-bound 下降曲线、plateau 选择。
- 为 `decompose_grid()` 增加 2D/3D 大 grid 覆盖，并校验 offset 不重叠。
- 为 PTX transform 增加幂等性检查，避免同一 kernel 被重复注入 offset 参数。
- 增加 split log reader，目前只有 writer；runtime scheduler 应通过 reader 消费 fingerprint -> split decision。

独立测试：

- `hb_kernel_splitter_selftest` 保留 CPU-only 路径；无 GPU 时仍测试 PTX transform、split decision 和 grid decomposition。
- 有 GPU 时补充 smoke kernel launch 验证：原 kernel 与 injected offset split-kernel 的输出一致。

### 3.2 Runtime Scheduler

论文 Algorithm 1 需要在实现处保留伪代码映射：

```cpp
// Paper Algorithm 1:
// if !Q_hp.is_empty():
//   P_flag <- True
//   LaunchKernel(Q_hp)
// else:
//   BubbleFlag <- DetectBubbles()
//   if IsLarge(BubbleFlag): Consolidate(Q_lp)
//   GPU_sync()
//   P_flag <- False
//   KernelTick(Q_lp, P_flag)
// Data flow: Qhp/Qlp/BubbleSignal/P_flag -> ordered launch callbacks.
```

当前状态：

- 已有 `RuntimeScheduler`，具备 HP/LP 队列、`P_flag`、worker thread、bubble detection、consolidate 和 kernel-tick 初版。
- 已有 `BubbleDetectorHost` 与 `KernelTickPacer`。
- 已有 `scheduler_selftest.cpp`，可测试 split plan、consolidation、kernel tick interval 和基础调度行为。

待完善：

- 修正/确认 small bubble hint 与 `mark_small_bubble_host_pattern()` 的完整数据流，确保 CUDA event hint 能驱动 `BubbleSignal::Small`。
- 为 `scheduler_loop()` 增加可观测统计，不依赖 sleep 时间判断行为。
- 增加 request-interval predictor 的最小实现，用于 large bubble consolidation policy。
- 将低优先级 split 轮转策略显式测试为 round-robin，覆盖多个 LP kernel slot。

独立测试：

- CPU mock：用 callback 计数验证 HP 抢占 LP、large bubble 触发 consolidated launch、small bubble 触发 split launch。
- GPU smoke：用短 kernel 验证 device queue 上最多一个 LP split-kernel 的调度约束。

### 3.3 NVLink Memory Manager

论文 §4.4 的策略需要在代码注释中保留：

```cpp
// Priority isolation:
// High-priority pages stay on local HBM; only low-priority pages can be eviction victims.
// Interference-aware eviction:
// score(src,dst) = T_curr(src,dst) / T_base(src,dst)
// choose peer HBM with enough capacity and score <= threshold; otherwise fall back to host DRAM.
// Data flow: baseline/current peer latency + peer capacity -> EvictionDestination.
```

当前状态：

- 已有 `PriorityMemoryGuidance`，封装 CUDA preferred location。
- 已有 `NvLinkCongestionMonitor`，包含 baseline calibration、adaptive probing 和 score snapshot。
- 已有 `EvictionDestinationSelector`，按 congestion score 与 peer capacity 选择 peer HBM，否则回退 DRAM。
- 已有 `nvlink_memory_selftest.cpp`，覆盖 chunk free list、eviction selector、priority advise 和 manager smoke。

待完善：

- 增加无 NVLink/单 GPU 环境下的显式 fallback 测试。
- 增加 chunk 元数据状态机校验：free、allocated、evicted、resident 的转换必须可追踪。
- 将 HP/LP allocation ownership 接入 CUDA API hook，确保 victim selector 只选择低优先级 chunks。

独立测试：

- CPU mock：构造 score matrix 和 peer capacities，验证 peer selection 与 host fallback。
- GPU/NVLink smoke：校准 baseline 后至少输出 score matrix，不要求 CI 必须存在 NVLink。

## 4. 系统集成计划

集成顺序必须保持自底向上：

1. `kernel_splitter` 先稳定：PTX transform、split decision、split log reader/writer、grid decomposition 都通过独立测试。
2. `runtime_scheduler` 再接入 split log：低优先级 launch 被转换为 `vector<SplitLaunchSpec>` 并进入 `Qlp`。
3. CUDA API hook 最后接入：`cuModuleLoad/cuModuleGetFunction` 负责 PTX transform，`cuLaunchKernel` 负责 HP/LP 分类和调度转发。
4. `nvlink_memory_manager` 独立跑通后接入 memory API hook：高优先级 allocation 打 preferred-location，低优先级 allocation 纳入 chunk directory。
5. 端到端验证时先用 mock kernels，再接 llama.cpp / PyTorch workload，避免同时引入模型、框架、CUDA hook 三层不确定性。

建议的集成数据流：

```text
Low-priority cuLaunchKernel
  -> KernelFingerprint
  -> SplitLogReader.lookup(fingerprint)
  -> decompose_grid(full_grid, blocks_per_split)
  -> RuntimeScheduler.enqueue_lp(...)
  -> KernelTickPacer.launch_interval()
  -> split launch with block offsets

High-priority cuLaunchKernel / host API hint
  -> RuntimeScheduler.enqueue_hp(...)
  -> P_flag = true
  -> stop issuing LP split-kernels
  -> HP launch
  -> bubble detection resumes LP opportunistically
```

## 5. 验证与日志

### 数据集与 Trace

当前仓库不包含论文真实 BurstGPT trace、`.gguf` 模型或 PyTorch 训练数据；已提供可复现实验管线使用的 trace schema、fixture 和 synthetic generator。

```bash
python3 /root/hummingbird/scripts/validate_request_trace.py /root/hummingbird/datasets/fixtures/request_trace.jsonl --check
python3 /root/hummingbird/scripts/generate_request_trace.py /tmp/hb_trace.jsonl --count 1000 --seed 20260507
```

Trace JSONL 字段：`request_id`、`arrival_us`、`priority`、`input_tokens`、`output_tokens`、`slo_us`。其中 `priority=high` 的请求必须有正 `slo_us`，`priority=low` 作为后台任务。

### 单元测试矩阵

| 模块 | 测试目标 | 当前入口 | 待补强 |
| --- | --- | --- | --- |
| Kernel Splitter | split size、PTX transform、grid decomposition | `hb_kernel_splitter_selftest` | PTX 幂等性、split output correctness |
| Runtime Scheduler | HP/LP 队列、bubble、kernel tick | `hb_runtime_scheduler_selftest` | small bubble、round-robin、统计接口 |
| NVLink Memory | chunk、eviction、priority advise | `hb_nvlink_memory_manager_selftest` | single-GPU fallback、ownership/victim policy |

### 端到端指标

- 高优先级任务：P99 TTFT、P99 TPOT、SLO attainment、preemption delay。
- 低优先级任务：throughput、split-kernel 平均执行时间、consolidated launch 比例。
- GPU：SM active、memory bandwidth、bubble harvest ratio。
- 内存：local HBM 使用量、peer HBM 使用量、host DRAM fallback 次数、NVLink congestion score。

基础日志汇总入口：

```bash
python3 /root/hummingbird/scripts/evaluate_logs.py /root/hummingbird/benchmarks/fixtures/sample_eval.jsonl --check
```

Synthetic CUDA benchmark：

```bash
/root/hummingbird/build-lite/benchmarks/hb_synthetic_eval /tmp/hb_synthetic_eval.jsonl
python3 /root/hummingbird/scripts/evaluate_logs.py /tmp/hb_synthetic_eval.jsonl --check
```

Synthetic hook smoke workflow：

```bash
bash /root/hummingbird/scripts/run_synthetic_with_hooks.sh /root/hummingbird /root/hummingbird/build-lite /tmp/hb_synthetic_hooks.jsonl
```

llama.cpp workload runner（需要先自行构建 llama.cpp 并准备 `.gguf` 模型）：

```bash
HB_TASK_PRIORITY=high HB_MEMORY_PRIORITY=high \
  bash /root/hummingbird/scripts/run_llamacpp_with_hummingbird.sh \
  /root/hummingbird /path/to/llama-cli /path/to/model.gguf -p "hello" -n 32
```

### 日志规范

- Splitter log：`timestamp, kernel_fingerprint, grid, block, occupancy, samples, blocks_per_split, plateau_time_us, appears_memory_bound`。
- Scheduler log：`timestamp, event, qhp_size, qlp_size, bubble_kind, p_flag, split_idx, preemption_delay_us`。
- Memory log：`timestamp, home_gpu, candidate_peer, score, free_bytes, selected_tier, selected_peer`。
- Evaluation JSONL：`hp_request`、`lp_progress`、`preemption`、`bubble` 四类事件可由 `RuntimeEventLogger` 直接写出，并由 `scripts/evaluate_logs.py` 汇总。

### 推荐运行路径

```bash
cmake -S /root/hummingbird -B /root/hummingbird/build-lite
cmake --build /root/hummingbird/build-lite
ctest --test-dir /root/hummingbird/build-lite --output-on-failure
```

### Hook 环境变量

- `HB_SPLIT_KERNELS=kernel_a,kernel_b`：选择需要 PTX offset 注入的低优先级 kernel entry。
- `HB_TASK_PRIORITY=high|low`：高优先级进程保持原始 launch；低优先级进程才进入 split-kernel launch 路径。
- `HB_SPLIT_LOG=/path/to/split.jsonl`：优先使用 splitter/profiler 生成的 `blocks_per_split`。
- `HB_SPLIT_BLOCKS=128`：当 split log 未命中时的 fallback split size。
- `HB_QUEUE_BOUND_SPLITS=1|0`：默认开启；每个 LP split launch 后同步 stream，保证 device queue 至多一个 split-kernel，后续可替换为 kernel-tick pacing。
- `HB_MEMORY_PRIORITY=high|low`：memory hook 用于标记 `cuMemAlloc/cuMemAllocManaged` allocation ownership，高优先级 allocation 不进入 victim selection。

安全 fallback：PTX transform 遇到 grid-level synchronization（如 `grid.sync`）时不会注入 offsets，运行时应保持原始 kernel launch。

如需清理构建目录，遵守安全协议：

```bash
rm -r /root/hummingbird/build-lite
```

## 6. 近期开发检查清单

- [ ] 增加 `SplitLogReader`，让 runtime scheduler 不再依赖手工传入 split size。
- [ ] 增加 PTX transform 幂等性与复杂 kernel smoke test。
- [ ] 为 scheduler 增加 stats snapshot API，支撑 Step 5 日志和指标。
- [ ] 完善 small bubble hint detection，使 `cudaMemcpyAsync -> cudaStreamSynchronize` 模式可观测。
- [ ] 将 large bubble consolidation policy 从固定阈值升级为 request-interval predictor。
- [ ] 增加 HP/LP memory ownership 标记，并接入 victim selection。
- [ ] 构建 mock end-to-end demo：一个 HP 短 kernel、一个 LP 长 kernel、一个可控 bubble generator。

