#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <string>

#include "hummingbird/runtime_scheduler/event_log.hpp"

namespace {

__global__ void hb_synthetic_kernel(float* out, int n, int iters) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  float x = static_cast<float>(idx);
  for (int i = 0; i < iters; ++i) {
    x = x * 1.000001f + 0.000001f;
  }
  out[idx] = x;
}

double timed_kernel_us(float* out, int n, int blocks, int threads, int iters) {
  cudaEvent_t start{};
  cudaEvent_t stop{};
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  hb_synthetic_kernel<<<blocks, threads>>>(out, n, iters);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return static_cast<double>(ms) * 1000.0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string out_path = argc > 1 ? argv[1] : "hb_synthetic_eval.jsonl";
  hummingbird::runtime_scheduler::RuntimeEventLogger logger(out_path);
  if (!logger.ok()) {
    std::cerr << "failed to open log: " << out_path << "\n";
    return EXIT_FAILURE;
  }

  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
    // Keep CI/no-GPU environments useful: emit a deterministic mock run.
    logger.log_hp_request(900.0, 1000.0);
    logger.log_lp_progress(16.0, 8000.0);
    logger.log_preemption(139.0);
    logger.log_bubble("small", 1000.0, 700.0);
    std::cout << "hb_synthetic_eval: no CUDA device; wrote mock log\n";
    return EXIT_SUCCESS;
  }

  cudaSetDevice(0);
  constexpr int n = 1 << 16;
  constexpr int threads = 128;
  constexpr int blocks = (n + threads - 1) / threads;
  float* out = nullptr;
  if (cudaMalloc(&out, sizeof(float) * n) != cudaSuccess) {
    std::cerr << "cudaMalloc failed\n";
    return EXIT_FAILURE;
  }

  // Data flow: real CUDA timings -> JSONL events -> scripts/evaluate_logs.py metrics.
  double hp_total_us = 0.0;
  for (int i = 0; i < 5; ++i) {
    const double latency_us = timed_kernel_us(out, n, blocks, threads, 64);
    hp_total_us += latency_us;
    logger.log_hp_request(latency_us, latency_us * 1.25);
  }

  const double lp_us = timed_kernel_us(out, n, blocks, threads, 256);
  logger.log_lp_progress(static_cast<double>(n), lp_us);
  logger.log_preemption(hp_total_us / 5.0);
  logger.log_bubble("small", lp_us * 1.5, lp_us);

  cudaFree(out);
  std::cout << "hb_synthetic_eval: wrote " << out_path << "\n";
  return EXIT_SUCCESS;
}
