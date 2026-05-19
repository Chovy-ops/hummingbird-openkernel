#include "hummingbird/nvlink_memory_manager/eviction_destination.hpp"

#include <cmath>
#include <limits>

#include "hummingbird/nvlink_memory_manager/chunk_metadata.hpp"

namespace hummingbird::nvlink_memory {

bool EvictionDestinationSelector::link_acceptable(float score, float max_score) {
  if (!std::isfinite(score)) {
    return false;
  }
  return score <= max_score;
}

EvictionDestination EvictionDestinationSelector::select(int home_gpu, int gpu_count,
                                                         const std::vector<float>& scores,
                                                         const std::vector<PeerCapacity>& peers,
                                                         float max_score_for_clean_link) {
  EvictionDestination out{};
  out.tier = MemoryTier::HostDram;
  out.peer_gpu = -1;

  if (gpu_count <= 0 || static_cast<int>(scores.size()) != gpu_count * gpu_count) {
    return out;
  }

  float best = std::numeric_limits<float>::infinity();
  int best_peer = -1;

  for (const PeerCapacity& p : peers) {
    if (p.gpu_id == home_gpu) {
      continue;
    }
    if (p.free_bytes < kHummingbirdChunkBytes) {
      continue;
    }
    if (p.gpu_id < 0 || p.gpu_id >= gpu_count) {
      continue;
    }
    const float s = scores[static_cast<std::size_t>(home_gpu) * static_cast<std::size_t>(gpu_count) +
                           static_cast<std::size_t>(p.gpu_id)];
    if (!link_acceptable(s, max_score_for_clean_link)) {
      continue;
    }
    if (s < best || (s == best && p.gpu_id < best_peer)) {
      best = s;
      best_peer = p.gpu_id;
    }
  }

  if (best_peer >= 0) {
    out.tier = MemoryTier::NvLinkPeerHbm;
    out.peer_gpu = best_peer;
  }
  return out;
}

}  // namespace hummingbird::nvlink_memory
