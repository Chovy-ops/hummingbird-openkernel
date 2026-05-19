#include "hummingbird/kernel_splitter/online_profiler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

namespace hummingbird::kernel_splitter {

namespace {

constexpr double kEwmaAlpha = 0.2;

}  // namespace

SplitProfilePlan make_split_profile_plan(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                         const OccupancyEstimate& occ, int max_candidates) {
  const OptimalSplitDecision base = hardware_only_guess(hw, occ, gx, gy, gz);
  SplitProfilePlan plan{};
  plan.first_guess_blocks = base.first_guess_blocks_per_split;
  plan.total_thread_blocks = base.total_thread_blocks;

  if (max_candidates <= 0 || plan.total_thread_blocks <= 0) {
    return plan;
  }

  // Paper Eq. (1) supplies the starting point:
  // \[
  // N_{block} = N_{SM} \cdot o \cdot \frac{SM\_MAX\_THREADS}{THREADS\_PER\_BLOCK}
  // \]
  // Data flow: hardware/occupancy/grid -> descending candidate block counts.
  int cur = std::max(1, std::min(plan.first_guess_blocks, plan.total_thread_blocks));
  while (cur >= 1 && static_cast<int>(plan.candidate_blocks.size()) < max_candidates) {
    if (plan.candidate_blocks.empty() || plan.candidate_blocks.back() != cur) {
      plan.candidate_blocks.push_back(cur);
    }
    if (cur == 1) {
      break;
    }
    cur = std::max(1, (cur + 1) / 2);
  }
  return plan;
}

OptimalSplitDecision finalize_profiled_split(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                             const OccupancyEstimate& occ,
                                             const std::vector<std::pair<int, double>>& samples, double rel_tol) {
  // Paper §4.2 step-2:
  // \[
  // N^* = \max\{N_i \mid T_i \le (1 + \epsilon)\min_j T_j\}
  // \]
  // Data flow: candidate timing samples -> refined split decision consumed by runtime scheduler.
  return finalize_decision(gx, gy, gz, hw, occ, samples, rel_tol);
}

void append_profiled_split_log(SplitLogWriter& writer, const KernelFingerprint& fp, const HardwareCaps& hw,
                               const OptimalSplitDecision& decision, const std::string& note) {
  writer.append(fp, hw, decision, note);
}

OnlineProfiler::OnlineProfiler(cudaStream_t stream) : stream_(stream) {}

OnlineProfiler::~OnlineProfiler() {
  stop_drainer();
  std::lock_guard<std::mutex> lk(pending_mu_);
  for (auto& p : pending_) {
    if (p.start) {
      cudaEventDestroy(p.start);
    }
    if (p.end) {
      cudaEventDestroy(p.end);
    }
  }
}

void OnlineProfiler::record_launch_start(const KernelFingerprint& fp) {
  cudaEvent_t ev{};
  if (cudaEventCreateWithFlags(&ev, cudaEventDefault) != cudaSuccess) {
    return;
  }
  if (cudaEventRecord(ev, stream_) != cudaSuccess) {
    cudaEventDestroy(ev);
    return;
  }
  std::lock_guard<std::mutex> lk(pending_mu_);
  pending_.push_back(Pending{fp, ev, nullptr});
}

void OnlineProfiler::record_launch_end(const KernelFingerprint& fp) {
  cudaEvent_t ev{};
  if (cudaEventCreateWithFlags(&ev, cudaEventDefault) != cudaSuccess) {
    return;
  }
  if (cudaEventRecord(ev, stream_) != cudaSuccess) {
    cudaEventDestroy(ev);
    return;
  }

  std::lock_guard<std::mutex> lk(pending_mu_);
  for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
    if (it->fp == fp && it->end == nullptr) {
      it->end = ev;
      return;
    }
  }
  cudaEventDestroy(ev);
}

std::optional<double> OnlineProfiler::average_time_us(const KernelFingerprint& fp) const {
  std::shared_lock<std::shared_mutex> lk(stats_mu_);
  auto it = stats_.find(fp);
  if (it == stats_.end()) {
    return std::nullopt;
  }
  return it->second.ewma_time_us;
}

void OnlineProfiler::drain_once() {
  std::vector<Pending> ready;
  {
    std::lock_guard<std::mutex> lk(pending_mu_);
    for (auto it = pending_.begin(); it != pending_.end();) {
      if (it->end != nullptr && cudaEventQuery(it->end) == cudaSuccess) {
        ready.push_back(*it);
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  for (auto& p : ready) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, p.start, p.end) != cudaSuccess) {
      cudaEventDestroy(p.start);
      cudaEventDestroy(p.end);
      continue;
    }
    const double us = static_cast<double>(ms) * 1000.0;
    {
      std::unique_lock<std::shared_mutex> lk(stats_mu_);
      auto& st = stats_[p.fp];
      if (st.sample_count == 0) {
        st.ewma_time_us = us;
      } else {
        st.ewma_time_us = kEwmaAlpha * us + (1.0 - kEwmaAlpha) * st.ewma_time_us;
      }
      st.sample_count++;
    }
    cudaEventDestroy(p.start);
    cudaEventDestroy(p.end);
  }
}

void OnlineProfiler::start_drainer() {
  if (!stop_.exchange(false)) {
    return;
  }
  drainer_ = std::make_unique<std::thread>([this]() {
    while (!stop_.load()) {
      drain_once();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    drain_once();
  });
}

void OnlineProfiler::stop_drainer() {
  if (!stop_.exchange(true)) {
    if (drainer_ && drainer_->joinable()) {
      drainer_->join();
    }
    drainer_.reset();
  }
}

}  // namespace hummingbird::kernel_splitter
