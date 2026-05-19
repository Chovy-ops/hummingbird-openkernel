#pragma once

#include <vector>

#include <cuda_runtime.h>

namespace hummingbird::kernel_splitter {

// One split-launch after PTX injection: sub-grid dimensions plus blockIdx offsets (paper Fig. 8).
struct SplitLaunchSpec {
  dim3 grid{};
  unsigned block_offset_x{};
  unsigned block_offset_y{};
  unsigned block_offset_z{};
};

// Recursively subdivides a dense 3D thread-block grid so each launch has at most
// `max_blocks_per_split` thread blocks (Hummingbird runtime uses these with injected offsets).
std::vector<SplitLaunchSpec> decompose_grid(dim3 full_grid, int max_blocks_per_split);

}  // namespace hummingbird::kernel_splitter
