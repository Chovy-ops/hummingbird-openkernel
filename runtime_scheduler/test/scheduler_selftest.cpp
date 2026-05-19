#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#include "hummingbird/runtime_scheduler.hpp"
#include "hummingbird/runtime_scheduler/request_interval_predictor.hpp"

#include <unistd.h>

using namespace hummingbird::runtime_scheduler;
using namespace hummingbird::kernel_splitter;

static void test_split_plan_and_consolidate() {
  dim3 g{128, 2, 1};
  const auto splits = split_plan_from_log(g, /*blocks_per_split*/ 64);
  assert(!splits.empty());
  const auto one = consolidate_launches(g);
  assert(one.size() == 1u);
  assert(one[0].grid.x == g.x && one[0].grid.y == g.y && one[0].grid.z == g.z);
}

static void test_kernel_tick_interval() {
  KernelTickPacer p;
  p.set_params(KernelTickParams{100.0, 12.0});
  assert(p.launch_interval() == std::chrono::microseconds(88));
}

static void test_small_bubble_api_pattern_detector() {
  SmallBubblePatternDetector detector;
  assert(!detector.observe(HostApiEvent::CudaMemcpyAsync));
  assert(detector.observe(HostApiEvent::CudaStreamSynchronize));
  assert(!detector.observe(HostApiEvent::CudaStreamSynchronize));
  assert(detector.observe(HostApiEvent::NcclSendRecv));
  assert(!detector.observe(HostApiEvent::CudaMemcpyAsync));
  assert(!detector.observe(HostApiEvent::Other));
  assert(!detector.observe(HostApiEvent::CudaStreamSynchronize));
}

static void test_request_interval_predictor() {
  RequestIntervalPredictor predictor;
  const auto t0 = std::chrono::steady_clock::now();
  predictor.observe_hp_arrival(t0);
  predictor.observe_hp_arrival(t0 + std::chrono::milliseconds(10));
  assert(predictor.predicted_interval());
  assert(predictor.should_consolidate(std::chrono::milliseconds(1)));
  assert(!predictor.should_consolidate(std::chrono::milliseconds(20)));
}

static void test_runtime_event_logger() {
  const std::string path = std::string("/tmp/hb_runtime_events_") + std::to_string(getpid()) + ".jsonl";
  std::remove(path.c_str());
  {
    RuntimeEventLogger logger(path);
    assert(logger.ok());
    logger.log_hp_request(900.0, 1000.0);
    logger.log_lp_progress(32.0, 16000.0);
    logger.log_preemption(139.0);
    logger.log_bubble("small", 1000.0, 700.0);
  }
  std::ifstream in(path);
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  assert(content.find("\"event\":\"hp_request\"") != std::string::npos);
  assert(content.find("\"event\":\"bubble\"") != std::string::npos);
  std::remove(path.c_str());
}

static void test_split_log_drives_lp_enqueue() {
  const std::string path = std::string("/tmp/hb_scheduler_split_log_") + std::to_string(getpid()) + ".jsonl";
  std::remove(path.c_str());

  KernelFingerprint fp = KernelFingerprint::from_launch(nullptr, 8, 1, 1, 128, 1, 1, 0);
  HardwareCaps hw{};
  hw.device_name = "mock-gpu";
  hw.multi_processor_count = 1;
  OptimalSplitDecision d{};
  d.total_thread_blocks = 8;
  d.first_guess_blocks_per_split = 4;
  d.refined_blocks_per_split = 2;
  d.plateau_time_us = 77.0;
  {
    SplitLogWriter writer(path);
    writer.append(fp, hw, d, "scheduler-e2e");
  }

  SplitLogReader reader(path);
  const auto rec = reader.lookup_by_hash(fp.hash64());
  assert(rec);
  const auto splits = split_plan_from_log(dim3{8, 1, 1}, blocks_per_split_from_decision(rec->decision));
  assert(splits.size() == 4u);

  BubblePolicyConfig cfg;
  cfg.large_bubble_min_idle = std::chrono::milliseconds(0);
  std::atomic<int> lp_full{0};
  std::atomic<int> lp_splits{0};
  RuntimeScheduler sched(cfg, [] {});
  const bool queued = sched.enqueue_lp_from_log(
      fp.hash64(), reader, dim3{8, 1, 1}, [&](const SplitLaunchSpec&) { lp_splits.fetch_add(1); },
      [&] { lp_full.fetch_add(1); });
  assert(queued);

  sched.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  sched.stop();
  assert(lp_full.load() + lp_splits.load() >= 1);

  std::remove(path.c_str());
}

int main() {
  test_split_plan_and_consolidate();
  test_kernel_tick_interval();
  test_small_bubble_api_pattern_detector();
  test_request_interval_predictor();
  test_runtime_event_logger();
  test_split_log_drives_lp_enqueue();

  BubblePolicyConfig bubble_cfg;
  bubble_cfg.large_bubble_min_idle = std::chrono::milliseconds(0);

  std::atomic<int> hp_runs{0};
  std::atomic<int> lp_full{0};
  std::atomic<int> lp_splits{0};

  RuntimeScheduler sched(bubble_cfg, [] {});

  sched.enqueue_lp(
      LpKernelSlot{dim3{4, 1, 1}, /*blocks_per_split*/ 2},
      [&](const SplitLaunchSpec&) { lp_splits.fetch_add(1); },
      [&] { lp_full.fetch_add(1); });

  sched.start();

  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  sched.enqueue_hp([&] { hp_runs.fetch_add(1); });

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  sched.stop();

  assert(hp_runs.load() == 1);
  assert(lp_splits.load() >= 1 || lp_full.load() >= 1);
  const RuntimeSchedulerStats stats = sched.stats_snapshot();
  assert(stats.preemption_requests == 1);
  assert(stats.hp_launched == 1);
  assert(stats.lp_split_launched + stats.lp_consolidated_launched >= 1);
  assert(stats.large_bubbles_detected >= 1);

  return EXIT_SUCCESS;
}
