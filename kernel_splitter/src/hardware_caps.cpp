#include "hummingbird/kernel_splitter/hardware_caps.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace hummingbird::kernel_splitter {

HardwareCaps HardwareCaps::query(int cuda_device_index) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, cuda_device_index) != cudaSuccess) {
    throw std::runtime_error("cudaGetDeviceProperties failed");
  }
  HardwareCaps h{};
  h.device_id = cuda_device_index;
  h.device_name = prop.name;
  h.multi_processor_count = prop.multiProcessorCount;
  h.max_threads_per_multiprocessor = prop.maxThreadsPerMultiProcessor;
  h.warp_size = prop.warpSize;
  h.total_global_mem = prop.totalGlobalMem;
  h.memory_clock_khz = prop.memoryClockRate;
  h.mem_bus_width_bits = prop.memoryBusWidth;
  // Peak DRAM bandwidth (B/s): 2 * clock_hz * bus_width_bits / 8 (DDR).
  const double mem_hz = static_cast<double>(h.memory_clock_khz) * 1000.0;
  h.theoretical_mem_bandwidth_bps = 2.0 * mem_hz * (static_cast<double>(h.mem_bus_width_bits) / 8.0);
  return h;
}

}  // namespace hummingbird::kernel_splitter
