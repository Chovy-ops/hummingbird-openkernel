#pragma once

#include <atomic>
#include <chrono>
#include <thread>

namespace hummingbird::runtime_scheduler {

// §4.3.2 kernel-tick: bound device queue to one kernel; pace launches using predicted split time
// minus host overhead (paper: ~5µs sync API + ~6–7µs launch latency ≈ 12–13µs).
struct KernelTickParams {
  double split_kernel_time_us{77.0};  // paper §4: average split-kernel ~77µs (text); overridden by EWMA
  double launch_overhead_us{12.0};   // §4.3.2 combined overhead
};

class KernelTickPacer {
 public:
  explicit KernelTickPacer(KernelTickParams p = {}) : params_(p) {}

  void set_params(KernelTickParams p) { params_ = p; }
  KernelTickParams params() const { return params_; }

  // Interval between launches so the next kernel is issued as the current nears completion.
  std::chrono::microseconds launch_interval() const {
    const double us = params_.split_kernel_time_us - params_.launch_overhead_us;
    const double clamped = us > 1.0 ? us : 1.0;
    return std::chrono::microseconds(static_cast<long long>(clamped));
  }

 private:
  KernelTickParams params_{};
};

// Sleeps between ticks until `preempt_flag` becomes true (paper P_flag).
template <typename LaunchFn>
void kernel_tick_loop(std::atomic<bool>& preempt_flag, const KernelTickPacer& pacer, LaunchFn&& launch_one) {
  while (!preempt_flag.load(std::memory_order_acquire)) {
    launch_one();
    std::this_thread::sleep_for(pacer.launch_interval());
  }
}

}  // namespace hummingbird::runtime_scheduler
