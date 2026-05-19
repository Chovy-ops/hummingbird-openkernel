#pragma once

#include <cuda_runtime.h>

#include <atomic>

#include "bubble.hpp"

namespace hummingbird::runtime_scheduler {

// §4.3.2 hint-based small bubbles: lightweight cudaEvent markers around host-side API patterns.
class CudaHintBubbleDetector {
 public:
  CudaHintBubbleDetector();
  ~CudaHintBubbleDetector();

  CudaHintBubbleDetector(const CudaHintBubbleDetector&) = delete;
  CudaHintBubbleDetector& operator=(const CudaHintBubbleDetector&) = delete;

  // Record a marker at the tail of `stream` (e.g., before cudaMemcpyAsync + cudaStreamSynchronize patterns).
  cudaError_t record_bubble_start(cudaStream_t stream);
  cudaError_t record_bubble_end(cudaStream_t stream);

  // Returns true when the start marker has completed on the GPU timeline (bubble may begin).
  bool poll_start_complete();
  void disarm() { armed_.store(false, std::memory_order_release); }

  cudaError_t last_error() const { return last_error_; }

 private:
  cudaEvent_t start_{};
  cudaEvent_t end_{};
  std::atomic<bool> armed_{false};
  cudaError_t last_error_{cudaSuccess};
};

// Combines CUDA hint completion with idle-based large-bubble detection (Algorithm 1 DETECTBUBBLES).
class BubbleDetector {
 public:
  explicit BubbleDetector(BubblePolicyConfig cfg = {});

  void on_hp_activity() { host_.notify_hp_kernel_queued_or_launched(); }

  cudaError_t mark_small_bubble_pattern(cudaStream_t stream);
  cudaError_t observe_host_api_event(HostApiEvent event, cudaStream_t stream);

  // Call when HP kernel queue is empty (scheduler perspective).
  BubbleSignal detect(bool hp_queue_empty);

  void acknowledge_bubble(const BubbleSignal& s);

  CudaHintBubbleDetector& cuda_hints() { return cuda_; }
  const CudaHintBubbleDetector& cuda_hints() const { return cuda_; }
  BubbleDetectorHost& host() { return host_; }
  const BubbleDetectorHost& host() const { return host_; }

 private:
  BubbleDetectorHost host_{};
  CudaHintBubbleDetector cuda_{};
  SmallBubblePatternDetector patterns_{};
};

}  // namespace hummingbird::runtime_scheduler
