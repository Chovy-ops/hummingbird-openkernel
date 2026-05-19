#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace hummingbird::nvlink_memory {

// Supplement §B "Priority-based Memory Guidance": apply
// CU_MEM_ADVISE_SET_PREFERRED_LOCATION so high-priority pages stay on the local
// GPU and are skipped by the UVM victim selector under pressure.

class PriorityMemoryGuidance {
 public:
  PriorityMemoryGuidance();
  ~PriorityMemoryGuidance();

  PriorityMemoryGuidance(const PriorityMemoryGuidance&) = delete;
  PriorityMemoryGuidance& operator=(const PriorityMemoryGuidance&) = delete;

  // Pin the allocation to `device` (CU_DEVICE_CPU is invalid here — must be GPU).
  CUresult advise_preferred_location(CUdeviceptr ptr, std::size_t bytes, CUdevice device);

  CUresult last_driver_result() const { return last_; }

 private:
  bool initialized_{false};
  CUresult last_{CUDA_SUCCESS};
};

}  // namespace hummingbird::nvlink_memory
