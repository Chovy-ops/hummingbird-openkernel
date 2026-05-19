#pragma once

#include <cuda.h>

#include <cstddef>

#include "hardware_caps.hpp"

namespace hummingbird::kernel_splitter {

struct OccupancyEstimate {
  int active_blocks_per_sm{};  // "o" in the paper, via CUDA occupancy APIs
  int max_threads_per_block{};
  int registers_per_thread{};
  std::size_t static_shared_mem_per_block{};
};

// Driver occupancy for a concrete CUfunction + launch shape.
OccupancyEstimate estimate_occupancy(CUfunction fn, int threads_per_block, std::size_t dynamic_shared_mem);

// Paper §4.2 step-1: N_block ≈ N_SM * o * (SM_MAX_THREADS / THREADS_PER_BLOCK) — we use the
// occupancy-derived active blocks per SM instead of the closed-form fraction.
int saturated_wave_block_count(const HardwareCaps& hw, const OccupancyEstimate& occ);

}  // namespace hummingbird::kernel_splitter
