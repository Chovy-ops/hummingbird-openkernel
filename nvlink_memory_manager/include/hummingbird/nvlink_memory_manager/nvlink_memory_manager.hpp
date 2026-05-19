#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <cuda.h>

#include "chunk_metadata.hpp"
#include "eviction_destination.hpp"
#include "nvlink_congestion_monitor.hpp"
#include "priority_memory_guidance.hpp"

namespace hummingbird::nvlink_memory {

// §4.4 Memory Management — NVLink-extended hierarchical offloading (user-space
// control plane mirroring the paper's driver-side HUVM extensions).

class NvLinkMemoryManager {
 public:
  NvLinkMemoryManager();

  NvLinkMemoryManager(const NvLinkMemoryManager&) = delete;
  NvLinkMemoryManager& operator=(const NvLinkMemoryManager&) = delete;

  PriorityMemoryGuidance& priority_guidance() { return guidance_; }
  const PriorityMemoryGuidance& priority_guidance() const { return guidance_; }

  NvLinkCongestionMonitor& congestion_monitor() { return monitor_; }
  const NvLinkCongestionMonitor& congestion_monitor() const { return monitor_; }

  ChunkDirectory& chunks() { return *chunks_; }
  const ChunkDirectory& chunks() const { return *chunks_; }

  // Full startup sequence from the paper: calibrate NVLink baselines, then
  // subsequent `tick()` calls perform adaptive probing.
  void startup();
  void startup_for_test(int gpu_count);
  void tick();

  void register_allocation(CUdeviceptr ptr, std::size_t bytes, int home_gpu, ChunkOwnerPriority owner);
  void unregister_allocation(CUdeviceptr ptr);

  // Plan where a low-priority victim page/chunk should migrate (contention-first).
  EvictionDestination plan_eviction(int home_gpu, const std::vector<PeerCapacity>& peers) const;

 private:
  PriorityMemoryGuidance guidance_{};
  NvLinkCongestionMonitor monitor_{};
  std::unique_ptr<ChunkDirectory> chunks_{};
  std::unordered_map<std::uint64_t, std::size_t> allocation_bytes_{};
};

}  // namespace hummingbird::nvlink_memory
