#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "fingerprint.hpp"
#include "hardware_caps.hpp"
#include "occupancy.hpp"
#include "optimal_split.hpp"
#include "split_log.hpp"

namespace hummingbird::kernel_splitter {

struct ProfilerStats {
  double ewma_time_us{};
  std::uint64_t sample_count{};
};

struct SplitProfilePlan {
  int first_guess_blocks{};
  int total_thread_blocks{};
  std::vector<int> candidate_blocks{};
};

// Paper §4.2 step-2: start from N_block and gradually reduce block count while
// observing execution time. This helper is deterministic and CPU-testable.
SplitProfilePlan make_split_profile_plan(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                         const OccupancyEstimate& occ, int max_candidates = 8);

// Data flow: profiling samples (blocks_per_split, time_us) -> OptimalSplitDecision -> split log line.
OptimalSplitDecision finalize_profiled_split(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                             const OccupancyEstimate& occ,
                                             const std::vector<std::pair<int, double>>& samples,
                                             double rel_tol = 0.02);

void append_profiled_split_log(SplitLogWriter& writer, const KernelFingerprint& fp, const HardwareCaps& hw,
                               const OptimalSplitDecision& decision, const std::string& note = {});

// Lightweight online timing (paper §5: cudaEvent-based, iterative workloads).
// The hot path only enqueues events; a background thread drains completed pairs.
class OnlineProfiler {
 public:
  explicit OnlineProfiler(cudaStream_t stream = nullptr);
  ~OnlineProfiler();

  OnlineProfiler(const OnlineProfiler&) = delete;
  OnlineProfiler& operator=(const OnlineProfiler&) = delete;

  // Called around a kernel on `stream_` (must match ctor stream for correctness).
  void record_launch_start(const KernelFingerprint& fp);
  void record_launch_end(const KernelFingerprint& fp);

  std::optional<double> average_time_us(const KernelFingerprint& fp) const;

  void start_drainer();
  void stop_drainer();

 private:
  struct Pending {
    KernelFingerprint fp{};
    cudaEvent_t start{};
    cudaEvent_t end{};
  };

  void drain_once();

  cudaStream_t stream_{};
  std::unordered_map<KernelFingerprint, ProfilerStats> stats_;
  mutable std::shared_mutex stats_mu_;

  std::vector<Pending> pending_;
  std::mutex pending_mu_;

  std::atomic<bool> stop_{true};
  std::unique_ptr<std::thread> drainer_;
};

}  // namespace hummingbird::kernel_splitter
