#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "memory_tier.hpp"

namespace hummingbird::nvlink_memory {

// Supplement §B: Hummingbird manages GPU physical memory at 2MB chunk
// granularity with per-chunk metadata (state + residency). Free chunks are
// tracked in per-GPU intrusive lists for fast harvesting of peer memory.

constexpr std::size_t kHummingbirdChunkBytes = 2u * 1024u * 1024u;

enum class ChunkState : std::uint8_t {
  Free = 0,
  ResidentLocal = 1,
  ResidentPeer = 2,
  ResidentHost = 3,
};

enum class ChunkOwnerPriority : std::uint8_t {
  Unowned = 0,
  High = 1,
  Low = 2,
};

struct ChunkMetadata {
  ChunkState state{ChunkState::Free};
  ChunkOwnerPriority owner_priority{ChunkOwnerPriority::Unowned};
  MemoryTier tier{MemoryTier::LocalHbm};
  int home_gpu{-1};
  int holder_gpu{-1};  // when ResidentPeer: which device currently maps the chunk
  std::uint64_t device_ptr_bits{0};  // opaque CUdeviceptr bits on holder
  std::int32_t next_free{-1};         // intrusive list link for free list on home_gpu
};

class ChunkDirectory {
 public:
  explicit ChunkDirectory(int gpu_count);

  int gpu_count() const { return gpu_count_; }

  // Register a contiguous VA range as consecutive 2MB chunks owned by `home_gpu`.
  void register_range(int home_gpu, std::uint64_t base_ptr_bits, std::size_t bytes);
  void register_resident_range(int home_gpu, std::uint64_t base_ptr_bits, std::size_t bytes,
                               ChunkOwnerPriority owner, MemoryTier tier, int holder_gpu);
  void release_range(std::uint64_t base_ptr_bits, std::size_t bytes);

  const ChunkMetadata& chunk(std::size_t index) const { return chunks_[index]; }
  ChunkMetadata& chunk(std::size_t index) { return chunks_[index]; }

  std::size_t chunk_count() const { return chunks_.size(); }

  std::optional<std::size_t> pop_free_chunk_on_gpu(int gpu);
  void push_free_chunk_on_gpu(int gpu, std::size_t chunk_index);

  void mark_allocated(std::size_t chunk_index, ChunkOwnerPriority owner, MemoryTier tier, int holder_gpu);
  std::optional<std::size_t> select_low_priority_victim(int home_gpu) const;

 private:
  int gpu_count_{0};
  std::vector<ChunkMetadata> chunks_{};
  std::vector<std::int32_t> free_head_per_gpu_{};
};

}  // namespace hummingbird::nvlink_memory
