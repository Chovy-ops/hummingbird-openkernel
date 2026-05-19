#include "hummingbird/nvlink_memory_manager/nvlink_memory_manager.hpp"

namespace hummingbird::nvlink_memory {

NvLinkMemoryManager::NvLinkMemoryManager() = default;

void NvLinkMemoryManager::startup() {
  monitor_.calibrate_baselines();
  chunks_ = std::make_unique<ChunkDirectory>(monitor_.device_count());
}

void NvLinkMemoryManager::startup_for_test(int gpu_count) {
  chunks_ = std::make_unique<ChunkDirectory>(gpu_count);
}

void NvLinkMemoryManager::tick() {
  monitor_.probe_once_adaptive();
}

void NvLinkMemoryManager::register_allocation(CUdeviceptr ptr, std::size_t bytes, int home_gpu,
                                              ChunkOwnerPriority owner) {
  if (!chunks_) {
    startup_for_test(home_gpu + 1);
  }
  if (!chunks_ || home_gpu < 0 || home_gpu >= chunks_->gpu_count() || ptr == 0 || bytes == 0) {
    return;
  }
  // Priority isolation (§4.4):
  // HP allocation -> High owner, protected from victim selection.
  // LP allocation -> Low owner, eligible for offload when memory pressure appears.
  // Data flow: CUdeviceptr + bytes + priority -> resident local chunk metadata.
  chunks_->register_resident_range(home_gpu, static_cast<std::uint64_t>(ptr), bytes, owner, MemoryTier::LocalHbm,
                                   home_gpu);
  allocation_bytes_[static_cast<std::uint64_t>(ptr)] = bytes;
}

void NvLinkMemoryManager::unregister_allocation(CUdeviceptr ptr) {
  if (!chunks_ || ptr == 0) {
    return;
  }
  const auto key = static_cast<std::uint64_t>(ptr);
  const auto it = allocation_bytes_.find(key);
  if (it == allocation_bytes_.end()) {
    return;
  }
  chunks_->release_range(key, it->second);
  allocation_bytes_.erase(it);
}

EvictionDestination NvLinkMemoryManager::plan_eviction(int home_gpu,
                                                     const std::vector<PeerCapacity>& peers) const {
  const int n = monitor_.device_count();
  const std::vector<float> scores = monitor_.snapshot_scores();
  return EvictionDestinationSelector::select(home_gpu, n, scores, peers);
}

}  // namespace hummingbird::nvlink_memory
