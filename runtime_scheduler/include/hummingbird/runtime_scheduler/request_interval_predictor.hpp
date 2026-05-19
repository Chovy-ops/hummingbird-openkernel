#pragma once

#include <chrono>
#include <optional>

namespace hummingbird::runtime_scheduler {

struct RequestIntervalPredictorConfig {
  double ewma_alpha{0.3};
  std::chrono::microseconds safety_margin{200};
};

// §4.3.2 prediction-based consolidation policy:
// use recent high-priority request intervals to decide whether a large bubble is
// long enough to run consolidated LP kernels without harming SLO.
class RequestIntervalPredictor {
 public:
  explicit RequestIntervalPredictor(RequestIntervalPredictorConfig cfg = {}) : cfg_(cfg) {}

  void observe_hp_arrival(std::chrono::steady_clock::time_point now) {
    if (last_arrival_) {
      const auto interval = std::chrono::duration_cast<std::chrono::microseconds>(now - *last_arrival_);
      if (interval.count() > 0) {
        if (!ewma_interval_) {
          ewma_interval_ = interval;
        } else {
          const double us = cfg_.ewma_alpha * static_cast<double>(interval.count()) +
                            (1.0 - cfg_.ewma_alpha) * static_cast<double>(ewma_interval_->count());
          ewma_interval_ = std::chrono::microseconds(static_cast<long long>(us));
        }
      }
    }
    last_arrival_ = now;
  }

  std::optional<std::chrono::microseconds> predicted_interval() const { return ewma_interval_; }

  bool should_consolidate(std::chrono::microseconds estimated_full_kernel_time) const {
    if (!ewma_interval_) {
      return true;
    }
    // Data flow: predicted HP inter-arrival interval + LP full-kernel estimate
    // -> bool controlling CONSOLIDATE(Q_lp) for large bubbles.
    return estimated_full_kernel_time + cfg_.safety_margin < *ewma_interval_;
  }

 private:
  RequestIntervalPredictorConfig cfg_{};
  std::optional<std::chrono::steady_clock::time_point> last_arrival_{};
  std::optional<std::chrono::microseconds> ewma_interval_{};
};

}  // namespace hummingbird::runtime_scheduler
