#pragma once

#include <cuda_runtime.h>

#include <vector>

#include "hummingbird/kernel_splitter/grid_decompose.hpp"

namespace hummingbird::runtime_scheduler {

// §4.3.2: upon a large bubble, restore the original grid and reset offsets (CONSOLIDATE).
inline kernel_splitter::SplitLaunchSpec consolidated_spec(dim3 full_grid) noexcept {
  kernel_splitter::SplitLaunchSpec one{};
  one.grid = full_grid;
  one.block_offset_x = 0;
  one.block_offset_y = 0;
  one.block_offset_z = 0;
  return one;
}

inline std::vector<kernel_splitter::SplitLaunchSpec> consolidate_launches(dim3 full_grid) {
  return {consolidated_spec(full_grid)};
}

}  // namespace hummingbird::runtime_scheduler
