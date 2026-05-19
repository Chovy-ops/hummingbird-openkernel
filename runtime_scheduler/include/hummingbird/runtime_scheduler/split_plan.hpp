#pragma once

#include <cuda_runtime.h>

#include <vector>

#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/kernel_splitter/optimal_split.hpp"

namespace hummingbird::runtime_scheduler {

// Uses splitter logs (§4.2): optimal blocks-per-split drives runtime decomposition (§4.3.2).
inline std::vector<kernel_splitter::SplitLaunchSpec> split_plan_from_log(dim3 full_grid,
                                                                         int blocks_per_split) {
  return kernel_splitter::decompose_grid(full_grid, blocks_per_split);
}

inline int blocks_per_split_from_decision(const kernel_splitter::OptimalSplitDecision& d) noexcept {
  return d.refined_blocks_per_split > 0 ? d.refined_blocks_per_split : d.first_guess_blocks_per_split;
}

}  // namespace hummingbird::runtime_scheduler
