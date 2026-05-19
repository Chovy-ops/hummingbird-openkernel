#include <cassert>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "hummingbird/nvlink_memory_manager/chunk_metadata.hpp"
#include "hummingbird/nvlink_memory_manager/eviction_destination.hpp"
#include "hummingbird/nvlink_memory_manager/nvlink_memory_manager.hpp"
#include "hummingbird/nvlink_memory_manager/priority_memory_guidance.hpp"

namespace {

void test_chunk_free_list() {
  hummingbird::nvlink_memory::ChunkDirectory dir(1);
  dir.register_range(0, 0x100000000ULL, hummingbird::nvlink_memory::kHummingbirdChunkBytes * 3);
  assert(dir.chunk_count() == 3);
  auto a = dir.pop_free_chunk_on_gpu(0);
  auto b = dir.pop_free_chunk_on_gpu(0);
  auto c = dir.pop_free_chunk_on_gpu(0);
  assert(a && b && c);
  assert(!dir.pop_free_chunk_on_gpu(0));
  dir.push_free_chunk_on_gpu(0, *b);
  assert(dir.pop_free_chunk_on_gpu(0));
}

void test_low_priority_victim_selection() {
  using hummingbird::nvlink_memory::ChunkOwnerPriority;
  using hummingbird::nvlink_memory::MemoryTier;
  hummingbird::nvlink_memory::ChunkDirectory dir(1);
  dir.register_range(0, 0x200000000ULL, hummingbird::nvlink_memory::kHummingbirdChunkBytes * 3);
  auto hp = dir.pop_free_chunk_on_gpu(0);
  auto lp = dir.pop_free_chunk_on_gpu(0);
  auto spare = dir.pop_free_chunk_on_gpu(0);
  assert(hp && lp && spare);
  dir.mark_allocated(*hp, ChunkOwnerPriority::High, MemoryTier::LocalHbm, 0);
  assert(!dir.select_low_priority_victim(0));
  dir.mark_allocated(*lp, ChunkOwnerPriority::Low, MemoryTier::LocalHbm, 0);
  auto victim = dir.select_low_priority_victim(0);
  assert(victim && *victim == *lp);
  dir.push_free_chunk_on_gpu(0, *lp);
  assert(!dir.select_low_priority_victim(0));
}

void test_eviction_selector() {
  using hummingbird::nvlink_memory::EvictionDestinationSelector;
  using hummingbird::nvlink_memory::MemoryTier;
  using hummingbird::nvlink_memory::PeerCapacity;
  const int n = 3;
  std::vector<float> scores(static_cast<std::size_t>(n * n), 1.0f);
  scores[0 * n + 1] = 2.0f;  // congested
  scores[0 * n + 2] = 1.1f;  // acceptable, higher than peer1 if peer1 were ok
  std::vector<PeerCapacity> peers;
  peers.push_back(PeerCapacity{1, 8u * 1024u * 1024u});
  peers.push_back(PeerCapacity{2, 8u * 1024u * 1024u});
  auto d = EvictionDestinationSelector::select(0, n, scores, peers, 1.5f);
  assert(d.tier == MemoryTier::NvLinkPeerHbm);
  assert(d.peer_gpu == 2);
  scores[0 * n + 2] = 3.0f;
  d = EvictionDestinationSelector::select(0, n, scores, peers, 1.5f);
  assert(d.tier == MemoryTier::HostDram);
}

void test_priority_advise_if_gpu_present() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    return;
  }
  cudaSetDevice(0);
  void* p = nullptr;
  if (cudaMalloc(&p, 1 << 20) != cudaSuccess) {
    return;
  }
  hummingbird::nvlink_memory::PriorityMemoryGuidance g;
  CUdevice dev{};
  if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
    cudaFree(p);
    return;
  }
  const CUresult r = g.advise_preferred_location(reinterpret_cast<CUdeviceptr>(p), 1 << 20, dev);
  if (r != CUDA_SUCCESS) {
    std::cerr << "cuMemAdvise returned " << static_cast<int>(r) << " (driver may reject on this build)\n";
  }
  cudaFree(p);
}

void test_manager_smoke() {
  hummingbird::nvlink_memory::NvLinkMemoryManager mgr;
  mgr.startup();
  mgr.tick();
  std::vector<hummingbird::nvlink_memory::PeerCapacity> peers;
  peers.push_back({1, 64u * 1024u * 1024u});
  const auto plan = mgr.plan_eviction(0, peers);
  (void)plan;
}

void test_manager_allocation_ownership() {
  using hummingbird::nvlink_memory::ChunkOwnerPriority;
  hummingbird::nvlink_memory::NvLinkMemoryManager mgr;
  mgr.startup_for_test(1);
  mgr.register_allocation(static_cast<CUdeviceptr>(0x300000000ULL), hummingbird::nvlink_memory::kHummingbirdChunkBytes,
                          0, ChunkOwnerPriority::High);
  assert(!mgr.chunks().select_low_priority_victim(0));
  mgr.register_allocation(static_cast<CUdeviceptr>(0x400000000ULL), hummingbird::nvlink_memory::kHummingbirdChunkBytes,
                          0, ChunkOwnerPriority::Low);
  assert(mgr.chunks().select_low_priority_victim(0));
  mgr.unregister_allocation(static_cast<CUdeviceptr>(0x400000000ULL));
  assert(!mgr.chunks().select_low_priority_victim(0));
}

}  // namespace

int main() {
  test_chunk_free_list();
  test_low_priority_victim_selection();
  test_eviction_selector();
  test_priority_advise_if_gpu_present();
  test_manager_smoke();
  test_manager_allocation_ownership();
  std::cout << "hb_nvlink_memory_manager_selftest ok\n";
  return EXIT_SUCCESS;
}
