#include "hummingbird/kernel_splitter/occupancy.hpp"

#include "hummingbird/kernel_splitter/hardware_caps.hpp"

#include <cuda.h>

#include <mutex>
#include <stdexcept>

namespace hummingbird::kernel_splitter {

namespace {

std::once_flag init_flag;

void ensure_driver_init() {
  std::call_once(init_flag, []() {
    if (cuInit(0) != CUDA_SUCCESS) {
      throw std::runtime_error("cuInit failed");
    }
  });
}

}  // namespace

OccupancyEstimate estimate_occupancy(CUfunction fn, int threads_per_block, std::size_t dynamic_shared_mem) {
  ensure_driver_init();
  OccupancyEstimate out{};
  int active_blocks = 0;
  CUresult res = cuOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, threads_per_block, dynamic_shared_mem);
  if (res != CUDA_SUCCESS) {
    throw std::runtime_error("cuOccupancyMaxActiveBlocksPerMultiprocessor failed");
  }
  out.active_blocks_per_sm = active_blocks;

  int regs_per_thread = 0;
  CUresult ra = cuFuncGetAttribute(&regs_per_thread, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
  if (ra != CUDA_SUCCESS) {
    throw std::runtime_error("cuFuncGetAttribute(NUM_REGS) failed");
  }
  out.registers_per_thread = regs_per_thread;

  int max_threads = 0;
  if (cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) != CUDA_SUCCESS) {
    throw std::runtime_error("cuFuncGetAttribute(MAX_THREADS_PER_BLOCK) failed");
  }
  out.max_threads_per_block = max_threads;

  int static_smem = 0;
  if (cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) != CUDA_SUCCESS) {
    throw std::runtime_error("cuFuncGetAttribute(SHARED_SIZE_BYTES) failed");
  }
  out.static_shared_mem_per_block = static_cast<std::size_t>(static_smem);

  return out;
}

int saturated_wave_block_count(const HardwareCaps& hw, const OccupancyEstimate& occ) {
  if (hw.multi_processor_count <= 0 || occ.active_blocks_per_sm <= 0) {
    return 1;
  }
  return hw.multi_processor_count * occ.active_blocks_per_sm;
}

}  // namespace hummingbird::kernel_splitter
