#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/kernel_splitter/split_log.hpp"
#include "hummingbird/runtime_scheduler/bubble.hpp"
#include "hummingbird/runtime_scheduler/consolidate.hpp"
#include "hummingbird/runtime_scheduler/cuda_hint_bubble.hpp"
#include "hummingbird/runtime_scheduler/kernel_tick.hpp"
#include "hummingbird/runtime_scheduler/request_interval_predictor.hpp"

namespace hummingbird::runtime_scheduler {

struct RuntimeSchedulerStats {
  std::uint64_t hp_launched{};
  std::uint64_t lp_split_launched{};
  std::uint64_t lp_consolidated_launched{};
  std::uint64_t small_bubbles_detected{};
  std::uint64_t large_bubbles_detected{};
  std::uint64_t preemption_requests{};
};

// One logical low-priority kernel the splitter has already characterized (§4.3.2: split vs consolidate).
struct LpKernelSlot {
  dim3 full_grid{};
  int blocks_per_split{1};
};

// Paper Algorithm 1 + §4.3.1–4.3.2: HP/LP queues, P_flag, DETECTBUBBLES, CONSOLIDATE, KERNEL_TICK.
class RuntimeScheduler {
 public:
  using GpuSyncFn = std::function<void()>;
  using HpLaunchFn = std::function<void()>;
  using LpLaunchSplitFn = std::function<void(const kernel_splitter::SplitLaunchSpec&)>;
  using LpLaunchConsolidatedFn = std::function<void()>;

  explicit RuntimeScheduler(BubblePolicyConfig bubble_cfg, GpuSyncFn gpu_sync);

  ~RuntimeScheduler();

  RuntimeScheduler(const RuntimeScheduler&) = delete;
  RuntimeScheduler& operator=(const RuntimeScheduler&) = delete;

  void set_gpu_sync(GpuSyncFn gpu_sync);
  void set_kernel_tick_params(KernelTickParams p);
  void set_consolidated_kernel_time_estimate(std::chrono::microseconds t);

  void enqueue_hp(HpLaunchFn fn);
  void enqueue_lp(const LpKernelSlot& slot, LpLaunchSplitFn split_launch, LpLaunchConsolidatedFn full_launch);
  bool enqueue_lp_from_log(std::uint64_t fp_hash, const kernel_splitter::SplitLogReader& split_log, dim3 full_grid,
                           LpLaunchSplitFn split_launch, LpLaunchConsolidatedFn full_launch);

  RuntimeSchedulerStats stats_snapshot() const noexcept;

  void start();
  void stop();

  // Hook high-priority frameworks: record cudaMemcpyAsync + cudaStreamSynchronize style gaps (§4.3.2).
  cudaError_t mark_small_bubble_host_pattern(cudaStream_t stream);

  std::atomic<bool>& preempt_flag() { return preempt_flag_; }
  const std::atomic<bool>& preempt_flag() const { return preempt_flag_; }

 private:
  struct LpQueued {
    LpKernelSlot slot{};
    std::vector<kernel_splitter::SplitLaunchSpec> splits{};
    LpLaunchSplitFn split_launch{};
    LpLaunchConsolidatedFn full_launch{};
    std::size_t next_idx{0};
  };

  void scheduler_loop();
  void run_lp_tick_phase(bool consolidate);

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<HpLaunchFn> hp_queue_;
  std::deque<LpQueued> lp_queue_;

  std::atomic<bool> stop_{true};
  std::atomic<bool> preempt_flag_{false};
  std::atomic<std::uint64_t> hp_launched_{0};
  std::atomic<std::uint64_t> lp_split_launched_{0};
  std::atomic<std::uint64_t> lp_consolidated_launched_{0};
  std::atomic<std::uint64_t> small_bubbles_detected_{0};
  std::atomic<std::uint64_t> large_bubbles_detected_{0};
  std::atomic<std::uint64_t> preemption_requests_{0};
  std::thread worker_;

  GpuSyncFn gpu_sync_;
  BubbleDetector bubbles_;
  KernelTickPacer tick_pacer_;
  RequestIntervalPredictor request_predictor_{};
  std::chrono::microseconds consolidated_kernel_time_estimate_{400};
};

}  // namespace hummingbird::runtime_scheduler
