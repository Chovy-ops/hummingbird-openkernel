#include "hummingbird/nvlink_memory_manager/chunk_metadata.hpp"

namespace hummingbird::nvlink_memory {

ChunkDirectory::ChunkDirectory(int gpu_count) : gpu_count_(gpu_count), free_head_per_gpu_(gpu_count, -1) {}

void ChunkDirectory::register_range(int home_gpu, std::uint64_t base_ptr_bits, std::size_t bytes) {
  const std::size_t nchunks = (bytes + kHummingbirdChunkBytes - 1) / kHummingbirdChunkBytes;
  const std::size_t base_index = chunks_.size();
  chunks_.reserve(chunks_.size() + nchunks);
  for (std::size_t i = 0; i < nchunks; ++i) {
    ChunkMetadata m{};
    m.state = ChunkState::Free;
    m.tier = MemoryTier::LocalHbm;
    m.home_gpu = home_gpu;
    m.holder_gpu = home_gpu;
    m.device_ptr_bits = base_ptr_bits + static_cast<std::uint64_t>(i * kHummingbirdChunkBytes);
    m.next_free = -1;
    chunks_.push_back(m);
  }
  // Push in reverse so pop returns low-address chunks first (stable for allocator).
  for (std::size_t i = 0; i < nchunks; ++i) {
    const std::size_t idx = base_index + (nchunks - 1 - i);
    push_free_chunk_on_gpu(home_gpu, idx);
  }
}

void ChunkDirectory::register_resident_range(int home_gpu, std::uint64_t base_ptr_bits, std::size_t bytes,
                                             ChunkOwnerPriority owner, MemoryTier tier, int holder_gpu) {
  const std::size_t nchunks = (bytes + kHummingbirdChunkBytes - 1) / kHummingbirdChunkBytes;
  chunks_.reserve(chunks_.size() + nchunks);
  for (std::size_t i = 0; i < nchunks; ++i) {
    ChunkMetadata m{};
    m.owner_priority = owner;
    m.tier = tier;
    m.home_gpu = home_gpu;
    m.holder_gpu = holder_gpu;
    m.device_ptr_bits = base_ptr_bits + static_cast<std::uint64_t>(i * kHummingbirdChunkBytes);
    m.next_free = -1;
    if (tier == MemoryTier::LocalHbm) {
      m.state = ChunkState::ResidentLocal;
    } else if (tier == MemoryTier::NvLinkPeerHbm) {
      m.state = ChunkState::ResidentPeer;
    } else {
      m.state = ChunkState::ResidentHost;
    }
    chunks_.push_back(m);
  }
}

void ChunkDirectory::release_range(std::uint64_t base_ptr_bits, std::size_t bytes) {
  const std::uint64_t end = base_ptr_bits + static_cast<std::uint64_t>(bytes);
  for (std::size_t i = 0; i < chunks_.size(); ++i) {
    ChunkMetadata& c = chunks_[i];
    if (c.device_ptr_bits < base_ptr_bits || c.device_ptr_bits >= end || c.state == ChunkState::Free) {
      continue;
    }
    push_free_chunk_on_gpu(c.home_gpu, i);
  }
}

std::optional<std::size_t> ChunkDirectory::pop_free_chunk_on_gpu(int gpu) {
  if (gpu < 0 || gpu >= gpu_count_) {
    return std::nullopt;
  }
  std::int32_t head = free_head_per_gpu_[static_cast<std::size_t>(gpu)];
  if (head < 0) {
    return std::nullopt;
  }
  ChunkMetadata& c = chunks_[static_cast<std::size_t>(head)];
  free_head_per_gpu_[static_cast<std::size_t>(gpu)] = c.next_free;
  c.next_free = -1;
  return static_cast<std::size_t>(head);
}

void ChunkDirectory::push_free_chunk_on_gpu(int gpu, std::size_t chunk_index) {
  if (gpu < 0 || gpu >= gpu_count_ || chunk_index >= chunks_.size()) {
    return;
  }
  ChunkMetadata& c = chunks_[chunk_index];
  c.state = ChunkState::Free;
  c.owner_priority = ChunkOwnerPriority::Unowned;
  c.tier = MemoryTier::LocalHbm;
  c.holder_gpu = c.home_gpu;
  c.next_free = free_head_per_gpu_[static_cast<std::size_t>(gpu)];
  free_head_per_gpu_[static_cast<std::size_t>(gpu)] = static_cast<std::int32_t>(chunk_index);
}

void ChunkDirectory::mark_allocated(std::size_t chunk_index, ChunkOwnerPriority owner, MemoryTier tier,
                                    int holder_gpu) {
  if (chunk_index >= chunks_.size()) {
    return;
  }
  ChunkMetadata& c = chunks_[chunk_index];
  // Priority isolation (§4.4):
  // High-priority pages remain protected; only chunks marked Low are eligible
  // for victim selection under memory pressure.
  // Data flow: free chunk index + owner/tier/holder -> resident chunk metadata.
  c.owner_priority = owner;
  c.tier = tier;
  c.holder_gpu = holder_gpu;
  c.next_free = -1;
  if (tier == MemoryTier::LocalHbm) {
    c.state = ChunkState::ResidentLocal;
  } else if (tier == MemoryTier::NvLinkPeerHbm) {
    c.state = ChunkState::ResidentPeer;
  } else {
    c.state = ChunkState::ResidentHost;
  }
}

std::optional<std::size_t> ChunkDirectory::select_low_priority_victim(int home_gpu) const {
  if (home_gpu < 0 || home_gpu >= gpu_count_) {
    return std::nullopt;
  }
  for (std::size_t i = 0; i < chunks_.size(); ++i) {
    const ChunkMetadata& c = chunks_[i];
    if (c.home_gpu == home_gpu && c.state != ChunkState::Free && c.owner_priority == ChunkOwnerPriority::Low) {
      return i;
    }
  }
  return std::nullopt;
}

}  // namespace hummingbird::nvlink_memory
