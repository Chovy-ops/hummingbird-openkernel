#include "hummingbird/kernel_splitter/grid_decompose.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace hummingbird::kernel_splitter {

namespace {

unsigned volume(const dim3& g) {
  return g.x * g.y * g.z;
}

void decompose_box(unsigned x0, unsigned y0, unsigned z0, unsigned x1, unsigned y1, unsigned z1, int maxb,
                   std::vector<SplitLaunchSpec>& out) {
  const unsigned dx = x1 - x0;
  const unsigned dy = y1 - y0;
  const unsigned dz = z1 - z0;
  const unsigned vol = dx * dy * dz;
  if (vol == 0) {
    return;
  }
  if (maxb < 1) {
    throw std::invalid_argument("max_blocks_per_split must be >= 1");
  }
  if (static_cast<int>(vol) <= maxb) {
    SplitLaunchSpec s{};
    s.grid = dim3{dx, dy, dz};
    s.block_offset_x = x0;
    s.block_offset_y = y0;
    s.block_offset_z = z0;
    out.push_back(s);
    return;
  }

  // Split along the longest axis to keep tiles closer to cubic when possible.
  std::array<unsigned, 3> lens{dx, dy, dz};
  int axis = 0;
  if (lens[1] >= lens[0] && lens[1] >= lens[2]) {
    axis = 1;
  } else if (lens[2] >= lens[0] && lens[2] >= lens[1]) {
    axis = 2;
  }

  const unsigned len = lens[static_cast<std::size_t>(axis)];
  // Choose split so left piece has <= maxb blocks when possible.
  unsigned left_len = 1;
  if (axis == 0) {
    const unsigned denom = dy * dz;
    left_len = std::max(1u, std::min(len, static_cast<unsigned>(maxb) / std::max(1u, denom)));
  } else if (axis == 1) {
    const unsigned denom = dx * dz;
    left_len = std::max(1u, std::min(len, static_cast<unsigned>(maxb) / std::max(1u, denom)));
  } else {
    const unsigned denom = dx * dy;
    left_len = std::max(1u, std::min(len, static_cast<unsigned>(maxb) / std::max(1u, denom)));
  }
  if (left_len >= len) {
    left_len = std::max(1u, len / 2);
  }

  if (axis == 0) {
    decompose_box(x0, y0, z0, x0 + left_len, y1, z1, maxb, out);
    decompose_box(x0 + left_len, y0, z0, x1, y1, z1, maxb, out);
  } else if (axis == 1) {
    decompose_box(x0, y0, z0, x1, y0 + left_len, z1, maxb, out);
    decompose_box(x0, y0 + left_len, z0, x1, y1, z1, maxb, out);
  } else {
    decompose_box(x0, y0, z0, x1, y1, z0 + left_len, maxb, out);
    decompose_box(x0, y0, z0 + left_len, x1, y1, z1, maxb, out);
  }
}

}  // namespace

std::vector<SplitLaunchSpec> decompose_grid(dim3 full_grid, int max_blocks_per_split) {
  std::vector<SplitLaunchSpec> out;
  if (full_grid.x == 0 || full_grid.y == 0 || full_grid.z == 0) {
    return out;
  }
  decompose_box(0, 0, 0, full_grid.x, full_grid.y, full_grid.z, max_blocks_per_split, out);
  return out;
}

}  // namespace hummingbird::kernel_splitter
