#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/kernel_splitter/hardware_caps.hpp"
#include "hummingbird/kernel_splitter/online_profiler.hpp"
#include "hummingbird/kernel_splitter/optimal_split.hpp"
#include "hummingbird/kernel_splitter/ptx_transform.hpp"
#include "hummingbird/kernel_splitter/split_log.hpp"

#ifndef HB_SMOKE_PTX_PATH
#define HB_SMOKE_PTX_PATH ""
#endif

namespace {

std::string slurp_file(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

bool expect_contains(const std::string& hay, const char* needle, const char* what) {
  if (hay.find(needle) == std::string::npos) {
    std::cerr << "selftest failed: missing " << what << "\n";
    return false;
  }
  return true;
}

bool check_cuda_driver(CUresult st, const char* what) {
  if (st == CUDA_SUCCESS) {
    return true;
  }
  const char* name = nullptr;
  cuGetErrorName(st, &name);
  std::cerr << "selftest failed: " << what << " returned " << (name ? name : "<unknown>") << "\n";
  return false;
}

bool check_cuda_runtime(cudaError_t st, const char* what) {
  if (st == cudaSuccess) {
    return true;
  }
  std::cerr << "selftest failed: " << what << " returned " << cudaGetErrorString(st) << "\n";
  return false;
}

}  // namespace

int main() {
  // --- CPU-side checks (PTX + algorithms) ---
  const char* ptx_path = HB_SMOKE_PTX_PATH;
  if (!ptx_path || !*ptx_path) {
    std::cerr << "selftest failed: HB_SMOKE_PTX_PATH is empty\n";
    return 2;
  }
  const std::string ptx = slurp_file(ptx_path);
  if (ptx.empty()) {
    std::cerr << "selftest failed: could not read PTX at " << ptx_path << "\n";
    return 2;
  }

  const auto tr = hummingbird::kernel_splitter::transform_kernel_ptx(ptx, "hb_smoke_mov_ctaid");
  if (!tr.modified) {
    std::cerr << "selftest failed: PTX transform did not apply: " << tr.diagnostic << "\n";
    return 3;
  }
  if (!expect_contains(tr.ptx_text, "__hb_off_x", "__hb_off_x")) {
    return 3;
  }
  if (!expect_contains(tr.ptx_text, "add.s32", "add.s32")) {
    return 3;
  }
  const auto again = hummingbird::kernel_splitter::transform_kernel_ptx(tr.ptx_text, "hb_smoke_mov_ctaid");
  if (again.modified || again.ptx_text != tr.ptx_text) {
    std::cerr << "selftest failed: PTX transform must be idempotent\n";
    return 3;
  }
  std::string unsafe_ptx = ptx;
  const std::size_t body_pos = unsafe_ptx.find('{');
  if (body_pos == std::string::npos) {
    std::cerr << "selftest failed: smoke PTX body not found\n";
    return 3;
  }
  unsafe_ptx.insert(body_pos + 1, "\n\tgrid.sync;\n");
  const auto unsafe = hummingbird::kernel_splitter::transform_kernel_ptx(unsafe_ptx, "hb_smoke_mov_ctaid");
  if (unsafe.modified || unsafe.diagnostic.find("unsupported grid-level synchronization") == std::string::npos) {
    std::cerr << "selftest failed: unsafe grid-sync PTX must not be transformed\n";
    return 3;
  }

  const std::vector<std::pair<int, double>> samples{{200, 100.0}, {150, 100.0}, {120, 100.0}};
  const int refined =
      hummingbird::kernel_splitter::refine_blocks_per_split_from_samples(samples, /*first_guess*/ 200,
                                                                         /*max_blocks*/ 200, 0.02);
  if (refined != 200) {
    std::cerr << "selftest failed: refine expected 200 got " << refined << "\n";
    return 4;
  }

  hummingbird::kernel_splitter::HardwareCaps plan_hw{};
  plan_hw.multi_processor_count = 4;
  hummingbird::kernel_splitter::OccupancyEstimate plan_occ{};
  plan_occ.active_blocks_per_sm = 4;
  const auto profile_plan = hummingbird::kernel_splitter::make_split_profile_plan(128, 1, 1, plan_hw, plan_occ, 6);
  if (profile_plan.candidate_blocks.empty() || profile_plan.candidate_blocks.front() != 16 ||
      profile_plan.candidate_blocks.back() < 1) {
    std::cerr << "selftest failed: invalid split profile plan\n";
    return 4;
  }
  const auto profiled_decision = hummingbird::kernel_splitter::finalize_profiled_split(
      128, 1, 1, plan_hw, plan_occ, {{16, 90.0}, {8, 70.0}, {4, 71.0}}, 0.02);
  if (profiled_decision.refined_blocks_per_split != 8 || !profiled_decision.appears_memory_bound) {
    std::cerr << "selftest failed: profiled split decision mismatch\n";
    return 4;
  }

  const auto tiles = hummingbird::kernel_splitter::decompose_grid(dim3{100, 2, 2}, 50);
  int sum = 0;
  for (const auto& t : tiles) {
    sum += static_cast<int>(t.grid.x * t.grid.y * t.grid.z);
  }
  if (sum != 100 * 2 * 2) {
    std::cerr << "selftest failed: decompose volume mismatch sum=" << sum << "\n";
    return 5;
  }
  const dim3 grid3d{7, 5, 3};
  const auto tiles3d = hummingbird::kernel_splitter::decompose_grid(grid3d, 11);
  std::vector<int> covered(static_cast<std::size_t>(grid3d.x * grid3d.y * grid3d.z), 0);
  for (const auto& t : tiles3d) {
    if (t.grid.x * t.grid.y * t.grid.z > 11u) {
      std::cerr << "selftest failed: split tile exceeds max block budget\n";
      return 5;
    }
    for (unsigned z = 0; z < t.grid.z; ++z) {
      for (unsigned y = 0; y < t.grid.y; ++y) {
        for (unsigned x = 0; x < t.grid.x; ++x) {
          const unsigned gx = t.block_offset_x + x;
          const unsigned gy = t.block_offset_y + y;
          const unsigned gz = t.block_offset_z + z;
          const std::size_t idx = static_cast<std::size_t>((gz * grid3d.y + gy) * grid3d.x + gx);
          if (gx >= grid3d.x || gy >= grid3d.y || gz >= grid3d.z || idx >= covered.size()) {
            std::cerr << "selftest failed: split tile out of bounds\n";
            return 5;
          }
          covered[idx] += 1;
        }
      }
    }
  }
  for (const int hits : covered) {
    if (hits != 1) {
      std::cerr << "selftest failed: split coverage must be exact once\n";
      return 5;
    }
  }

  const std::string split_log_path = std::string("/tmp/hb_split_log_selftest_") + std::to_string(getpid()) + ".jsonl";
  std::remove(split_log_path.c_str());
  hummingbird::kernel_splitter::KernelFingerprint fp =
      hummingbird::kernel_splitter::KernelFingerprint::from_launch(nullptr, 100, 2, 2, 128, 1, 1, 0);
  hummingbird::kernel_splitter::HardwareCaps mock_hw{};
  mock_hw.device_name = "mock-gpu";
  mock_hw.multi_processor_count = 108;
  hummingbird::kernel_splitter::OptimalSplitDecision mock_decision{};
  mock_decision.total_thread_blocks = 400;
  mock_decision.first_guess_blocks_per_split = 200;
  mock_decision.refined_blocks_per_split = 128;
  mock_decision.appears_memory_bound = true;
  mock_decision.plateau_time_us = 77.0;
  {
    hummingbird::kernel_splitter::SplitLogWriter writer(split_log_path);
    writer.append(fp, mock_hw, mock_decision, "roundtrip");
  }
  const hummingbird::kernel_splitter::SplitLogReader reader(split_log_path);
  const auto found = reader.lookup_by_hash(fp.hash64());
  if (!found || found->decision.refined_blocks_per_split != 128 || !found->decision.appears_memory_bound ||
      found->note != "roundtrip") {
    std::cerr << "selftest failed: split log roundtrip lookup failed\n";
    std::remove(split_log_path.c_str());
    return 6;
  }
  std::remove(split_log_path.c_str());

  // --- Optional GPU checks ---
  int devs = 0;
  if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) {
    std::cout << "selftest: no CUDA device; CPU checks passed\n";
    return 0;
  }
  cudaSetDevice(0);
  try {
    const auto hw = hummingbird::kernel_splitter::HardwareCaps::query(0);
    if (hw.multi_processor_count <= 0) {
      std::cerr << "selftest failed: invalid SM count\n";
      return 7;
    }
    hummingbird::kernel_splitter::OccupancyEstimate occ{};
    occ.active_blocks_per_sm = 4;
    const auto guess = hummingbird::kernel_splitter::hardware_only_guess(hw, occ, 4096, 1, 1);
    if (guess.first_guess_blocks_per_split <= 0 || guess.refined_blocks_per_split <= 0) {
      std::cerr << "selftest failed: non-positive split guess\n";
      return 8;
    }

    const auto transformed = hummingbird::kernel_splitter::transform_kernel_ptx(ptx, "hb_smoke_mov_ctaid");
    if (!transformed.modified) {
      std::cerr << "selftest failed: transformed PTX unavailable for GPU correctness\n";
      return 10;
    }

    // GPU correctness: full transformed launch (offset=0) -> expected[128],
    // split transformed launches (offsets from decompose_grid) -> actual[128].
    // Data flow: SplitLaunchSpec sequence -> PTX offset params -> identical output buffer.
    constexpr int kGridX = 64;
    constexpr int kGridY = 4;
    constexpr int kBlocks = kGridX * kGridY;
    float* expected_dev = nullptr;
    float* actual_dev = nullptr;
    if (!check_cuda_runtime(cudaMalloc(&expected_dev, sizeof(float) * kBlocks), "cudaMalloc expected") ||
        !check_cuda_runtime(cudaMalloc(&actual_dev, sizeof(float) * kBlocks), "cudaMalloc actual")) {
      cudaFree(expected_dev);
      cudaFree(actual_dev);
      return 10;
    }
    cudaMemset(expected_dev, 0, sizeof(float) * kBlocks);
    cudaMemset(actual_dev, 0, sizeof(float) * kBlocks);

    CUmodule module = nullptr;
    std::string transformed_text = transformed.ptx_text;
    transformed_text.push_back('\0');
    if (!check_cuda_driver(cuModuleLoadDataEx(&module, transformed_text.c_str(), 0, nullptr, nullptr),
                           "cuModuleLoadDataEx")) {
      cudaFree(expected_dev);
      cudaFree(actual_dev);
      return 10;
    }
    CUfunction fn = nullptr;
    if (!check_cuda_driver(cuModuleGetFunction(&fn, module, "hb_smoke_mov_ctaid"), "cuModuleGetFunction")) {
      cuModuleUnload(module);
      cudaFree(expected_dev);
      cudaFree(actual_dev);
      return 10;
    }

    CUdeviceptr expected_ptr = reinterpret_cast<CUdeviceptr>(expected_dev);
    std::uint32_t ox = 0;
    std::uint32_t oy = 0;
    std::uint32_t oz = 0;
    void* full_params[] = {&expected_ptr, &ox, &oy, &oz};
    if (!check_cuda_driver(cuLaunchKernel(fn, kGridX, kGridY, 1, 1, 1, 1, 0, nullptr, full_params, nullptr),
                           "cuLaunchKernel full")) {
      cuModuleUnload(module);
      cudaFree(expected_dev);
      cudaFree(actual_dev);
      return 10;
    }

    CUdeviceptr actual_ptr = reinterpret_cast<CUdeviceptr>(actual_dev);
    void* split_params[] = {&actual_ptr, &ox, &oy, &oz};
    const auto split_specs = hummingbird::kernel_splitter::decompose_grid(dim3{kGridX, kGridY, 1}, 32);
    for (const auto& spec : split_specs) {
      ox = spec.block_offset_x;
      oy = spec.block_offset_y;
      oz = spec.block_offset_z;
      if (!check_cuda_driver(cuLaunchKernel(fn, spec.grid.x, spec.grid.y, spec.grid.z, 1, 1, 1, 0, nullptr,
                                            split_params, nullptr),
                             "cuLaunchKernel split")) {
        cuModuleUnload(module);
        cudaFree(expected_dev);
        cudaFree(actual_dev);
        return 10;
      }
    }
    if (!check_cuda_runtime(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
      cuModuleUnload(module);
      cudaFree(expected_dev);
      cudaFree(actual_dev);
      return 10;
    }
    std::vector<float> expected(kBlocks);
    std::vector<float> actual(kBlocks);
    cudaMemcpy(expected.data(), expected_dev, sizeof(float) * kBlocks, cudaMemcpyDeviceToHost);
    cudaMemcpy(actual.data(), actual_dev, sizeof(float) * kBlocks, cudaMemcpyDeviceToHost);
    cuModuleUnload(module);
    cudaFree(expected_dev);
    cudaFree(actual_dev);
    for (int i = 0; i < kBlocks; ++i) {
      if (std::fabs(expected[static_cast<std::size_t>(i)] - actual[static_cast<std::size_t>(i)]) > 0.0f ||
          actual[static_cast<std::size_t>(i)] != static_cast<float>((i % kGridX) + (i / kGridX) * 1000)) {
        std::cerr << "selftest failed: split PTX output mismatch at " << i << "\n";
        return 10;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "selftest failed: " << e.what() << "\n";
    return 9;
  }

  std::cout << "selftest: ok\n";
  return 0;
}
