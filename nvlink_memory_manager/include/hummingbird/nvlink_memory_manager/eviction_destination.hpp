#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "memory_tier.hpp"

namespace hummingbird::nvlink_memory {

// Supplement §B "Interference-Aware Eviction Policy": replace round-robin with
// contention-first selection — lowest NVLink congestion among peers with spare
// HBM; if none qualify, fall back to host DRAM (third tier).

struct PeerCapacity {
  int gpu_id{0};
  std::size_t free_bytes{0};
};

struct EvictionDestination {
  MemoryTier tier{MemoryTier::HostDram};
  int peer_gpu{-1};  // valid when tier == NvLinkPeerHbm
};

class EvictionDestinationSelector {
 public:
  // `scores[src_home * n + dst]` must match NvLinkCongestionMonitor layout for
  // transfers originating from `home_gpu` toward peers `dst`.
  static EvictionDestination select(int home_gpu, int gpu_count,
                                    const std::vector<float>& scores,
                                    const std::vector<PeerCapacity>& peers,
                                    float max_score_for_clean_link = kDefaultMaxScore);

  static constexpr float kDefaultMaxScore = 1.5f;

 private:
  static bool link_acceptable(float score, float max_score);
};

}  // namespace hummingbird::nvlink_memory
