#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#include "hummingbird/runtime_scheduler/cuda_hint_bubble.hpp"

namespace {

using cudaMemcpyAsync_fn = cudaError_t (*)(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
using cudaStreamSynchronize_fn = cudaError_t (*)(cudaStream_t);

struct HookStats {
  std::atomic<std::uint64_t> cuda_memcpy_async_seen{0};
  std::atomic<std::uint64_t> cuda_stream_synchronize_seen{0};
  std::atomic<std::uint64_t> small_bubble_patterns_seen{0};
  std::atomic<std::uint64_t> small_bubbles_detected{0};
};

struct HookState {
  hummingbird::runtime_scheduler::SmallBubblePatternDetector patterns;
  hummingbird::runtime_scheduler::BubbleDetector bubbles;
  HookStats stats;
  std::mutex log_mu;
  FILE* log_file{nullptr};
};

HookState& state() {
  static HookState s;
  return s;
}

template <typename Fn>
Fn resolve_next(const char* name) {
  return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
}

bool hook_enabled() {
  const char* value = std::getenv("HB_RUNTIME_HINT_HOOK");
  return value == nullptr || std::string(value) != "0";
}

void write_log(const char* event, cudaStream_t stream) {
  HookState& s = state();
  std::lock_guard<std::mutex> lk(s.log_mu);
  if (!s.log_file) {
    const char* path = std::getenv("HB_RUNTIME_HOOK_LOG");
    if (!path || path[0] == '\0') {
      return;
    }
    s.log_file = std::fopen(path, "a");
    if (!s.log_file) {
      return;
    }
  }
  std::fprintf(s.log_file, "{\"event\":\"%s\",\"stream\":\"%p\"}\n", event, reinterpret_cast<void*>(stream));
  std::fflush(s.log_file);
}

void observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent event, cudaStream_t stream) {
  HookState& s = state();
  if (event == hummingbird::runtime_scheduler::HostApiEvent::CudaMemcpyAsync) {
    s.stats.cuda_memcpy_async_seen.fetch_add(1, std::memory_order_relaxed);
    write_log("cuda_memcpy_async", stream);
  } else if (event == hummingbird::runtime_scheduler::HostApiEvent::CudaStreamSynchronize) {
    s.stats.cuda_stream_synchronize_seen.fetch_add(1, std::memory_order_relaxed);
    write_log("cuda_stream_synchronize", stream);
  }

  // Data flow: intercepted host API stream -> deterministic small-bubble pattern
  // -> CUDA event marker used by RuntimeScheduler::DETECTBUBBLES.
  if (s.patterns.observe(event)) {
    s.stats.small_bubble_patterns_seen.fetch_add(1, std::memory_order_relaxed);
    write_log("small_bubble_pattern", stream);
    static_cast<void>(s.bubbles.mark_small_bubble_pattern(stream));
  }
}

void poll_small_bubble(cudaStream_t stream) {
  HookState& s = state();
  const auto signal = s.bubbles.detect(/*hp_queue_empty=*/true);
  if (signal.kind == hummingbird::runtime_scheduler::BubbleKind::Small) {
    s.stats.small_bubbles_detected.fetch_add(1, std::memory_order_relaxed);
    write_log("small_bubble_detected", stream);
    s.bubbles.acknowledge_bubble(signal);
  }
}

}  // namespace

extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind,
                                       cudaStream_t stream) {
  static cudaMemcpyAsync_fn real_cudaMemcpyAsync = resolve_next<cudaMemcpyAsync_fn>("cudaMemcpyAsync");
  cudaError_t status = cudaErrorUnknown;
  if (real_cudaMemcpyAsync) {
    status = real_cudaMemcpyAsync(dst, src, count, kind, stream);
  }
  if (hook_enabled()) {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::CudaMemcpyAsync, stream);
  }
  return status;
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static cudaStreamSynchronize_fn real_cudaStreamSynchronize =
      resolve_next<cudaStreamSynchronize_fn>("cudaStreamSynchronize");
  if (hook_enabled()) {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::CudaStreamSynchronize, stream);
  }

  cudaError_t status = cudaErrorUnknown;
  if (real_cudaStreamSynchronize) {
    status = real_cudaStreamSynchronize(stream);
  }

  if (hook_enabled()) {
    poll_small_bubble(stream);
  }
  return status;
}

extern "C" void hb_runtime_hint_hook_reset_stats() {
  HookState& s = state();
  s.patterns.reset();
  s.bubbles.cuda_hints().disarm();
  s.bubbles.host().notify_small_bubble_hint_consumed();
  s.stats.cuda_memcpy_async_seen.store(0, std::memory_order_relaxed);
  s.stats.cuda_stream_synchronize_seen.store(0, std::memory_order_relaxed);
  s.stats.small_bubble_patterns_seen.store(0, std::memory_order_relaxed);
  s.stats.small_bubbles_detected.store(0, std::memory_order_relaxed);
}

extern "C" void hb_runtime_hint_hook_observe_for_test(int event) {
  if (event == 0) {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::CudaMemcpyAsync, nullptr);
  } else if (event == 1) {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::CudaStreamSynchronize, nullptr);
  } else if (event == 2) {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::NcclSendRecv, nullptr);
  } else {
    observe_host_api_event(hummingbird::runtime_scheduler::HostApiEvent::Other, nullptr);
  }
}

extern "C" void hb_runtime_hint_hook_snapshot(std::uint64_t* memcpy_async, std::uint64_t* stream_sync,
                                              std::uint64_t* small_patterns, std::uint64_t* small_detected) {
  HookState& s = state();
  if (memcpy_async) {
    *memcpy_async = s.stats.cuda_memcpy_async_seen.load(std::memory_order_relaxed);
  }
  if (stream_sync) {
    *stream_sync = s.stats.cuda_stream_synchronize_seen.load(std::memory_order_relaxed);
  }
  if (small_patterns) {
    *small_patterns = s.stats.small_bubble_patterns_seen.load(std::memory_order_relaxed);
  }
  if (small_detected) {
    *small_detected = s.stats.small_bubbles_detected.load(std::memory_order_relaxed);
  }
}
