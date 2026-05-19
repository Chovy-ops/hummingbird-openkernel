#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace hummingbird::nvlink_memory {

// §4.4 + Supplement §B "Real-time Bandwidth Monitoring":
// - Baseline calibration: fixed-size probe (4MB) between GPU pairs → T_base
// - Periodic probing: same packet → T_curr; congestion score = T_curr / T_base
// - Ratio > kContentionRatio signals heavy contention (paper example: 1.5)
// - Adaptive interval between kMinProbePeriodMs and kMaxProbePeriodMs (10–100ms)

constexpr std::size_t kNvLinkProbeBytes = 4u * 1024u * 1024u;
constexpr float kContentionRatioThreshold = 1.5f;
constexpr int kMinProbePeriodMs = 10;
constexpr int kMaxProbePeriodMs = 100;

struct PairCongestion {
  int src_gpu{0};
  int dst_gpu{0};
  float score{1.0f};  // T_curr / T_base; baseline calibration sets base latency
  bool reachable{false};
};

class NvLinkCongestionMonitor {
 public:
  NvLinkCongestionMonitor();
  ~NvLinkCongestionMonitor();

  NvLinkCongestionMonitor(const NvLinkCongestionMonitor&) = delete;
  NvLinkCongestionMonitor& operator=(const NvLinkCongestionMonitor&) = delete;

  // Establish T_base for all ordered peer pairs (interference-free reference).
  void calibrate_baselines();

  // Run one probe round (honours adaptive sleep before returning).
  void probe_once_adaptive();

  // Flat table: for `src_gpu`, scores to each `dst` are at [src_gpu * n + dst].
  std::vector<float> snapshot_scores() const;

  int device_count() const { return device_count_; }

 private:
  void ensure_buffers();
  void resize_pair_table();
  static float timed_peer_copy_ms(int src_gpu, int dst_gpu, void* src, void* dst, std::size_t nbytes);

  int device_count_{0};
  std::vector<void*> probe_src_{};
  std::vector<std::vector<float>> baseline_ms_{};  // [src][dst]
  std::vector<std::vector<float>> last_curr_ms_{};

  std::chrono::steady_clock::time_point last_probe_{};
  bool last_probe_valid_{false};
  int current_period_ms_{kMinProbePeriodMs};

  mutable std::mutex mu_{};
};

}  // namespace hummingbird::nvlink_memory
