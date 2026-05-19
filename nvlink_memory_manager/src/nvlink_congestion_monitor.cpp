#include "hummingbird/nvlink_memory_manager/nvlink_congestion_monitor.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>

namespace hummingbird::nvlink_memory {

namespace {

bool peer_access_ok(cudaError_t st) {
  return st == cudaSuccess || st == cudaErrorPeerAccessAlreadyEnabled;
}

}  // namespace

NvLinkCongestionMonitor::NvLinkCongestionMonitor() = default;

NvLinkCongestionMonitor::~NvLinkCongestionMonitor() {
  for (void* p : probe_src_) {
    if (p) {
      cudaFree(p);
    }
  }
  probe_src_.clear();
}

void NvLinkCongestionMonitor::ensure_buffers() {
  int n = device_count_;
  if (n <= 0) {
    return;
  }
  if (static_cast<int>(probe_src_.size()) == n) {
    bool all_ok = true;
    for (void* p : probe_src_) {
      if (!p) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) {
      return;
    }
  }
  for (void* p : probe_src_) {
    if (p) {
      cudaFree(p);
    }
  }
  probe_src_.assign(static_cast<std::size_t>(n), nullptr);
  for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    void* buf = nullptr;
    if (cudaMalloc(&buf, kNvLinkProbeBytes) != cudaSuccess) {
      buf = nullptr;
    }
    probe_src_[static_cast<std::size_t>(d)] = buf;
  }
}

void NvLinkCongestionMonitor::resize_pair_table() {
  const int n = device_count_;
  baseline_ms_.assign(static_cast<std::size_t>(n), std::vector<float>(static_cast<std::size_t>(n), 0.0f));
  last_curr_ms_.assign(static_cast<std::size_t>(n), std::vector<float>(static_cast<std::size_t>(n), 0.0f));
}

float NvLinkCongestionMonitor::timed_peer_copy_ms(int src_gpu, int dst_gpu, void* src, void* dst,
                                                  std::size_t nbytes) {
  cudaSetDevice(src_gpu);
  cudaDeviceSynchronize();
  cudaSetDevice(dst_gpu);
  cudaDeviceSynchronize();
  const auto t0 = std::chrono::steady_clock::now();
  cudaMemcpyPeer(dst, dst_gpu, src, src_gpu, nbytes);
  cudaSetDevice(src_gpu);
  cudaDeviceSynchronize();
  cudaSetDevice(dst_gpu);
  cudaDeviceSynchronize();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<float, std::milli>(t1 - t0).count();
}

void NvLinkCongestionMonitor::calibrate_baselines() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
    device_count_ = 0;
    return;
  }
  device_count_ = n;
  ensure_buffers();
  resize_pair_table();

  std::lock_guard<std::mutex> lock(mu_);
  for (int home = 0; home < n; ++home) {
    for (int peer = 0; peer < n; ++peer) {
      if (home == peer) {
        baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = 0.001f;
        continue;
      }
      void* src = probe_src_[static_cast<std::size_t>(home)];
      void* dst = probe_src_[static_cast<std::size_t>(peer)];
      if (!src || !dst) {
        baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = 0.0f;
        continue;
      }
      cudaSetDevice(peer);
      int can = 0;
      if (cudaDeviceCanAccessPeer(&can, home, peer) != cudaSuccess || !can) {
        baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = 0.0f;
        continue;
      }
      if (!peer_access_ok(cudaDeviceEnablePeerAccess(home, 0))) {
        baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = 0.0f;
        continue;
      }
      const float ms = timed_peer_copy_ms(home, peer, src, dst, kNvLinkProbeBytes);
      baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] =
          std::max(ms, 0.0001f);
    }
  }
  last_curr_ms_ = baseline_ms_;
  last_probe_valid_ = false;
  current_period_ms_ = kMinProbePeriodMs;
}

void NvLinkCongestionMonitor::probe_once_adaptive() {
  if (device_count_ <= 0) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (last_probe_valid_) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_probe_).count();
    if (elapsed < current_period_ms_) {
      return;
    }
  }

  const int n = device_count_;
  float worst_ratio = 1.0f;

  {
    std::lock_guard<std::mutex> lock(mu_);
    for (int home = 0; home < n; ++home) {
      for (int peer = 0; peer < n; ++peer) {
        if (home == peer) {
          last_curr_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] =
              baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)];
          continue;
        }
        const float base = baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)];
        void* src = probe_src_[static_cast<std::size_t>(home)];
        void* dst = probe_src_[static_cast<std::size_t>(peer)];
        if (base <= 0.0f || !src || !dst) {
          last_curr_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = 0.0f;
          continue;
        }
        const float ms = timed_peer_copy_ms(home, peer, src, dst, kNvLinkProbeBytes);
        last_curr_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)] = ms;
        worst_ratio = std::max(worst_ratio, ms / base);
      }
    }
    if (worst_ratio > kContentionRatioThreshold) {
      current_period_ms_ = kMinProbePeriodMs;
    } else {
      current_period_ms_ = std::min(kMaxProbePeriodMs, current_period_ms_ + 5);
    }
    last_probe_ = now;
    last_probe_valid_ = true;
  }
}

std::vector<float> NvLinkCongestionMonitor::snapshot_scores() const {
  std::lock_guard<std::mutex> lock(mu_);
  const int n = device_count_;
  std::vector<float> out(static_cast<std::size_t>(n * n), 1.0f);
  if (n <= 0) {
    return out;
  }
  for (int home = 0; home < n; ++home) {
    for (int peer = 0; peer < n; ++peer) {
      const float base = baseline_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)];
      const float cur = last_curr_ms_[static_cast<std::size_t>(home)][static_cast<std::size_t>(peer)];
      float score = 1.0f;
      if (home == peer) {
        score = 1.0f;
      } else if (base <= 0.0f) {
        score = 1.0e6f;  // unreachable NVLink path — force DRAM fallback
      } else if (cur <= 0.0f) {
        score = 1.0f;
      } else {
        score = cur / base;
      }
      out[static_cast<std::size_t>(home) * static_cast<std::size_t>(n) + static_cast<std::size_t>(peer)] = score;
    }
  }
  return out;
}

}  // namespace hummingbird::nvlink_memory
