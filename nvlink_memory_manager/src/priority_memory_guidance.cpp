#include "hummingbird/nvlink_memory_manager/priority_memory_guidance.hpp"

namespace hummingbird::nvlink_memory {

PriorityMemoryGuidance::PriorityMemoryGuidance() {
  last_ = cuInit(0);
  if (last_ == CUDA_SUCCESS) {
    initialized_ = true;
  }
}

PriorityMemoryGuidance::~PriorityMemoryGuidance() = default;

CUresult PriorityMemoryGuidance::advise_preferred_location(CUdeviceptr ptr, std::size_t bytes,
                                                             CUdevice device) {
  if (!initialized_) {
    last_ = CUDA_ERROR_NOT_INITIALIZED;
    return last_;
  }
  last_ = cuMemAdvise(ptr, bytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, device);
  return last_;
}

}  // namespace hummingbird::nvlink_memory
