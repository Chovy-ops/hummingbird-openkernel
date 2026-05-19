#include "hummingbird/kernel_splitter/fingerprint.hpp"

#include <sstream>

namespace hummingbird::kernel_splitter {

KernelFingerprint KernelFingerprint::from_launch(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                                                   unsigned bx, unsigned by, unsigned bz,
                                                   std::size_t dynamic_smem) {
  KernelFingerprint k{};
  k.function_handle = reinterpret_cast<std::uintptr_t>(fn);
  k.grid_x = gx;
  k.grid_y = gy;
  k.grid_z = gz;
  k.block_x = bx;
  k.block_y = by;
  k.block_z = bz;
  k.dynamic_shared_mem = dynamic_smem;
  return k;
}

// SplitMix64-ish mixing for stable 64-bit keys in logs / maps.
std::uint64_t KernelFingerprint::hash64() const noexcept {
  std::uint64_t x = function_handle;
  auto mix = [](std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  };
  x = mix(x, grid_x);
  x = mix(x, grid_y);
  x = mix(x, grid_z);
  x = mix(x, block_x);
  x = mix(x, block_y);
  x = mix(x, block_z);
  x = mix(x, static_cast<std::uint64_t>(dynamic_shared_mem));
  return x;
}

std::string KernelFingerprint::to_string() const {
  std::ostringstream oss;
  oss << "fn=0x" << std::hex << function_handle << std::dec << " grid=(" << grid_x << "," << grid_y << "," << grid_z
      << ") block=(" << block_x << "," << block_y << "," << block_z << ") smem_dyn=" << dynamic_shared_mem;
  return oss.str();
}

bool operator==(const KernelFingerprint& a, const KernelFingerprint& b) noexcept {
  return a.function_handle == b.function_handle && a.grid_x == b.grid_x && a.grid_y == b.grid_y &&
         a.grid_z == b.grid_z && a.block_x == b.block_x && a.block_y == b.block_y && a.block_z == b.block_z &&
         a.dynamic_shared_mem == b.dynamic_shared_mem;
}

}  // namespace hummingbird::kernel_splitter
