#include "hummingbird/runtime_scheduler/runtime_scheduler_core.hpp"

#include <utility>

#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/runtime_scheduler/split_plan.hpp"

namespace hummingbird::runtime_scheduler {

RuntimeScheduler::RuntimeScheduler(BubblePolicyConfig bubble_cfg, GpuSyncFn gpu_sync)
    : gpu_sync_(std::move(gpu_sync)), bubbles_(bubble_cfg) {}

RuntimeScheduler::~RuntimeScheduler() { stop(); }

void RuntimeScheduler::set_gpu_sync(GpuSyncFn gpu_sync) {
  std::lock_guard<std::mutex> lk(mu_);
  gpu_sync_ = std::move(gpu_sync);
}

void RuntimeScheduler::set_kernel_tick_params(KernelTickParams p) { tick_pacer_.set_params(p); }

void RuntimeScheduler::set_consolidated_kernel_time_estimate(std::chrono::microseconds t) {
  consolidated_kernel_time_estimate_ = t;
}

void RuntimeScheduler::enqueue_hp(HpLaunchFn fn) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    hp_queue_.push_back(std::move(fn));
  }
  request_predictor_.observe_hp_arrival(std::chrono::steady_clock::now());
  preempt_flag_.store(true, std::memory_order_release);
  preemption_requests_.fetch_add(1, std::memory_order_relaxed);
  cv_.notify_all();
}

void RuntimeScheduler::enqueue_lp(const LpKernelSlot& slot, LpLaunchSplitFn split_launch,
                                  LpLaunchConsolidatedFn full_launch) {
  LpQueued q;
  q.slot = slot;
  q.splits = kernel_splitter::decompose_grid(slot.full_grid, slot.blocks_per_split);
  q.split_launch = std::move(split_launch);
  q.full_launch = std::move(full_launch);
  {
    std::lock_guard<std::mutex> lk(mu_);
    lp_queue_.push_back(std::move(q));
  }
  cv_.notify_all();
}

bool RuntimeScheduler::enqueue_lp_from_log(std::uint64_t fp_hash, const kernel_splitter::SplitLogReader& split_log,
                                           dim3 full_grid, LpLaunchSplitFn split_launch,
                                           LpLaunchConsolidatedFn full_launch) {
  const auto rec = split_log.lookup_by_hash(fp_hash);
  if (!rec) {
    return false;
  }

  // Data flow: SplitLogRecord(refined split decision) + runtime full_grid
  // -> LpKernelSlot(blocks_per_split) -> scheduler Q_lp entry.
  const int blocks_per_split = blocks_per_split_from_decision(rec->decision);
  enqueue_lp(LpKernelSlot{full_grid, blocks_per_split}, std::move(split_launch), std::move(full_launch));
  return true;
}

RuntimeSchedulerStats RuntimeScheduler::stats_snapshot() const noexcept {
  RuntimeSchedulerStats s{};
  s.hp_launched = hp_launched_.load(std::memory_order_relaxed);
  s.lp_split_launched = lp_split_launched_.load(std::memory_order_relaxed);
  s.lp_consolidated_launched = lp_consolidated_launched_.load(std::memory_order_relaxed);
  s.small_bubbles_detected = small_bubbles_detected_.load(std::memory_order_relaxed);
  s.large_bubbles_detected = large_bubbles_detected_.load(std::memory_order_relaxed);
  s.preemption_requests = preemption_requests_.load(std::memory_order_relaxed);
  return s;
}

void RuntimeScheduler::start() {
  bool expected = true;
  if (!stop_.compare_exchange_strong(expected, false)) {
    return;
  }
  preempt_flag_.store(false, std::memory_order_release);
  bubbles_.on_hp_activity();
  worker_ = std::thread([this] { scheduler_loop(); });
}

void RuntimeScheduler::stop() {
  stop_.store(true, std::memory_order_release);
  preempt_flag_.store(true, std::memory_order_release);
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

cudaError_t RuntimeScheduler::mark_small_bubble_host_pattern(cudaStream_t stream) {
  return bubbles_.mark_small_bubble_pattern(stream);
}

void RuntimeScheduler::run_lp_tick_phase(bool consolidate) {
  preempt_flag_.store(false, std::memory_order_release);

  while (!stop_.load(std::memory_order_acquire) && !preempt_flag_.load(std::memory_order_acquire)) {
    if (consolidate) {
      LpLaunchConsolidatedFn launch;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (lp_queue_.empty()) {
          break;
        }
        LpQueued job = std::move(lp_queue_.front());
        lp_queue_.pop_front();
        launch = std::move(job.full_launch);
      }
      if (launch) {
        launch();
        lp_consolidated_launched_.fetch_add(1, std::memory_order_relaxed);
      }
      std::this_thread::sleep_for(tick_pacer_.launch_interval());
      continue;
    }

    kernel_splitter::SplitLaunchSpec spec{};
    LpLaunchSplitFn launch;
    bool finished_kernel = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (lp_queue_.empty()) {
        break;
      }
      LpQueued& front = lp_queue_.front();
      if (front.next_idx >= front.splits.size()) {
        lp_queue_.pop_front();
        continue;
      }
      spec = front.splits[front.next_idx];
      ++front.next_idx;
      finished_kernel = front.next_idx >= front.splits.size();
      launch = front.split_launch;
      if (finished_kernel) {
        lp_queue_.pop_front();
      } else if (lp_queue_.size() > 1) {
        LpQueued tmp = std::move(front);
        lp_queue_.pop_front();
        lp_queue_.push_back(std::move(tmp));
      }
    }

    if (launch) {
      launch(spec);
      lp_split_launched_.fetch_add(1, std::memory_order_relaxed);
    }

    std::this_thread::sleep_for(tick_pacer_.launch_interval());
  }
}

void RuntimeScheduler::scheduler_loop() {
  while (!stop_.load(std::memory_order_acquire)) {
    HpLaunchFn hp_task;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] {
        return stop_.load(std::memory_order_acquire) || !hp_queue_.empty() || !lp_queue_.empty();
      });
      if (stop_.load(std::memory_order_acquire)) {
        return;
      }
      if (!hp_queue_.empty()) {
        hp_task = std::move(hp_queue_.front());
        hp_queue_.pop_front();
      }
    }

    if (hp_task) {
      preempt_flag_.store(true, std::memory_order_release);
      hp_task();
      hp_launched_.fetch_add(1, std::memory_order_relaxed);
      bubbles_.on_hp_activity();
      continue;
    }

    bool lp_empty = true;
    {
      std::lock_guard<std::mutex> lk(mu_);
      lp_empty = lp_queue_.empty();
    }
    if (lp_empty) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    constexpr bool hp_queue_empty = true;
    const BubbleSignal sig = bubbles_.detect(hp_queue_empty);
    if (sig.kind == BubbleKind::None) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    bubbles_.acknowledge_bubble(sig);
    if (sig.kind == BubbleKind::Small) {
      small_bubbles_detected_.fetch_add(1, std::memory_order_relaxed);
    } else if (sig.kind == BubbleKind::Large) {
      large_bubbles_detected_.fetch_add(1, std::memory_order_relaxed);
    }
    if (gpu_sync_) {
      gpu_sync_();
    }

    const bool consolidate =
        is_large(sig) && request_predictor_.should_consolidate(consolidated_kernel_time_estimate_);
    run_lp_tick_phase(consolidate);
  }
}

}  // namespace hummingbird::runtime_scheduler
