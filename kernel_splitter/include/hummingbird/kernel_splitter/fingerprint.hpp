#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace hummingbird::kernel_splitter {

// Identifies a launch template for profiling / logs (paper: func + grid + block).
struct KernelFingerprint {
  std::uintptr_t function_handle{};
  unsigned grid_x{};
  unsigned grid_y{};
  unsigned grid_z{};
  unsigned block_x{};
  unsigned block_y{};
  unsigned block_z{};
  std::size_t dynamic_shared_mem{};

  static KernelFingerprint from_launch(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                                         unsigned bx, unsigned by, unsigned bz,
                                         std::size_t dynamic_smem = 0);

  std::uint64_t hash64() const noexcept;

  std::string to_string() const;
};

bool operator==(const KernelFingerprint& a, const KernelFingerprint& b) noexcept;

}  // namespace hummingbird::kernel_splitter

namespace std {
template <>
struct hash<hummingbird::kernel_splitter::KernelFingerprint> {
  std::size_t operator()(const hummingbird::kernel_splitter::KernelFingerprint& k) const noexcept {
    return static_cast<std::size_t>(k.hash64());
  }
};
}  // namespace std
