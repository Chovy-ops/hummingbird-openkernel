#include "hummingbird/runtime_scheduler/cuda_hint_bubble.hpp"

#include <cuda_runtime.h>

namespace hummingbird::runtime_scheduler {

CudaHintBubbleDetector::CudaHintBubbleDetector() {
  cudaEventCreateWithFlags(&start_, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&end_, cudaEventDisableTiming);
}

CudaHintBubbleDetector::~CudaHintBubbleDetector() {
  if (start_) cudaEventDestroy(start_);
  if (end_) cudaEventDestroy(end_);
}

cudaError_t CudaHintBubbleDetector::record_bubble_start(cudaStream_t stream) {
  last_error_ = cudaEventRecord(start_, stream);
  if (last_error_ == cudaSuccess) {
    armed_.store(true, std::memory_order_release);
  }
  return last_error_;
}

cudaError_t CudaHintBubbleDetector::record_bubble_end(cudaStream_t stream) {
  last_error_ = cudaEventRecord(end_, stream);
  return last_error_;
}

bool CudaHintBubbleDetector::poll_start_complete() {
  if (!armed_.load(std::memory_order_acquire)) {
    return false;
  }
  const cudaError_t st = cudaEventQuery(start_);
  if (st == cudaSuccess) {
    return true;
  }
  if (st == cudaErrorNotReady) {
    return false;
  }
  last_error_ = st;
  return false;
}

BubbleDetector::BubbleDetector(BubblePolicyConfig cfg) : host_(cfg) {}

cudaError_t BubbleDetector::mark_small_bubble_pattern(cudaStream_t stream) {
  host_.arm_small_bubble_hint();
  return cuda_.record_bubble_start(stream);
}

cudaError_t BubbleDetector::observe_host_api_event(HostApiEvent event, cudaStream_t stream) {
  if (!patterns_.observe(event)) {
    return cudaSuccess;
  }
  return mark_small_bubble_pattern(stream);
}

BubbleSignal BubbleDetector::detect(bool hp_queue_empty) {
  if (!hp_queue_empty) {
    return BubbleSignal{BubbleKind::None};
  }
  const auto now = std::chrono::steady_clock::now();
  if (host_.small_bubble_hint_armed() && cuda_.poll_start_complete()) {
    return BubbleSignal{BubbleKind::Small};
  }
  const auto large = host_.evaluate_large_idle(now);
  if (large.kind == BubbleKind::Large) {
    return large;
  }
  if (host_.small_bubble_hint_armed()) {
    // Hint armed but GPU not yet at marker — treat as no bubble for scheduling (paper: real-time detection).
    return BubbleSignal{BubbleKind::None};
  }
  return BubbleSignal{BubbleKind::None};
}

void BubbleDetector::acknowledge_bubble(const BubbleSignal& s) {
  if (s.kind == BubbleKind::Small || s.kind == BubbleKind::Large) {
    host_.notify_small_bubble_hint_consumed();
    cuda_.disarm();
  }
}

}  // namespace hummingbird::runtime_scheduler
