#pragma once

#include <cstdint>

namespace hummingbird::nvlink_memory {

// Figure 9: NVLink-extended unified memory — three-tier hierarchy (local HBM,
// NVLink-connected HBM, host DRAM).
enum class MemoryTier : std::uint8_t {
  LocalHbm = 0,       // first tier
  NvLinkPeerHbm = 1,  // second tier
  HostDram = 2        // third tier (PCIe)
};

}  // namespace hummingbird::nvlink_memory
