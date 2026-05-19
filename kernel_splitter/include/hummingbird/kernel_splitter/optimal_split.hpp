#pragma once

#include <cuda.h>

#include <cstddef>
#include <utility>
#include <vector>

#include "hardware_caps.hpp"
#include "occupancy.hpp"

namespace hummingbird::kernel_splitter {

struct OptimalSplitDecision {
  int total_thread_blocks{};           // grid volume
  int first_guess_blocks_per_split{};  // §4.2 step-1 (SM / occupancy saturated wave)
  int refined_blocks_per_split{};      // §4.2 step-2 (memory-bandwidth refinement)
  bool appears_memory_bound{};         // time decreased when reducing blocks
  double plateau_time_us{};          // representative split-kernel time at refined size
};

// Count thread blocks in a grid.
int volume_blocks(unsigned gx, unsigned gy, unsigned gz) noexcept;

// Step-1 guess from hardware + occupancy (no timing).
OptimalSplitDecision hardware_only_guess(const HardwareCaps& hw, const OccupancyEstimate& occ,
                                         unsigned gx, unsigned gy, unsigned gz);

// Step-2: given measured execution time (µs) for a split-kernel at various candidate block counts,
// pick the largest block count whose time is within (1+rel_tol) of the minimum observed time.
// `samples` pairs are (blocks_per_split, time_us). Negative or zero blocks are ignored.
int refine_blocks_per_split_from_samples(const std::vector<std::pair<int, double>>& samples, int first_guess,
                                         int max_blocks, double rel_tol = 0.02);

OptimalSplitDecision finalize_decision(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                       const OccupancyEstimate& occ,
                                       const std::vector<std::pair<int, double>>& samples,
                                       double rel_tol = 0.02);

}  // namespace hummingbird::kernel_splitter
