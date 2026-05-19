#pragma once

#include <chrono>

namespace hummingbird::runtime_scheduler {

enum class BubbleKind { None, Small, Large };

enum class HostApiEvent { CudaMemcpyAsync, CudaStreamSynchronize, NcclSendRecv, Other };

struct BubbleSignal {
  BubbleKind kind{BubbleKind::None};
};

// §4.3.2: thresholds for large bubbles (paper: tens of ms to seconds; implementation uses configurable host-side gap).
struct BubblePolicyConfig {
  std::chrono::milliseconds large_bubble_min_idle{40};  // "just above" small-bubble duration; tunable per HP task
};

// Host-side view: last time an HP kernel was submitted or finished (scheduler bookkeeping).
class BubbleDetectorHost {
 public:
  explicit BubbleDetectorHost(BubblePolicyConfig cfg = {}) : cfg_(cfg) {}

  void notify_hp_kernel_queued_or_launched() {
    last_hp_activity_ = std::chrono::steady_clock::now();
    small_bubble_hint_armed_ = false;
  }

  void arm_small_bubble_hint() { small_bubble_hint_armed_ = true; }

  void notify_small_bubble_hint_consumed() { small_bubble_hint_armed_ = false; }

  bool small_bubble_hint_armed() const { return small_bubble_hint_armed_; }

  // When HP queue is empty: large bubble if no HP activity for threshold (paper §4.3.2).
  BubbleSignal evaluate_large_idle(std::chrono::steady_clock::time_point now) const {
    if (last_hp_activity_.time_since_epoch().count() == 0) {
      return BubbleSignal{BubbleKind::None};
    }
    const auto idle = now - last_hp_activity_;
    if (idle >= cfg_.large_bubble_min_idle) {
      return BubbleSignal{BubbleKind::Large};
    }
    return BubbleSignal{BubbleKind::None};
  }

  const BubblePolicyConfig& config() const { return cfg_; }

 private:
  BubblePolicyConfig cfg_{};
  std::chrono::steady_clock::time_point last_hp_activity_{};
  bool small_bubble_hint_armed_{false};
};

// Paper §4.3.2: small bubbles can be inferred from deterministic host API
// patterns such as cudaMemcpyAsync followed by cudaStreamSynchronize, or NCCL
// send/recv communication markers.
class SmallBubblePatternDetector {
 public:
  bool observe(HostApiEvent event) noexcept {
    // Data flow: host API event stream -> boolean "arm CUDA marker now" decision.
    if (event == HostApiEvent::CudaMemcpyAsync) {
      saw_cuda_memcpy_async_ = true;
      return false;
    }
    if (event == HostApiEvent::CudaStreamSynchronize && saw_cuda_memcpy_async_) {
      saw_cuda_memcpy_async_ = false;
      return true;
    }
    if (event == HostApiEvent::NcclSendRecv) {
      saw_cuda_memcpy_async_ = false;
      return true;
    }
    if (event == HostApiEvent::Other) {
      saw_cuda_memcpy_async_ = false;
    }
    return false;
  }

  void reset() noexcept { saw_cuda_memcpy_async_ = false; }

 private:
  bool saw_cuda_memcpy_async_{false};
};

inline bool is_large(const BubbleSignal& s) noexcept { return s.kind == BubbleKind::Large; }

}  // namespace hummingbird::runtime_scheduler
