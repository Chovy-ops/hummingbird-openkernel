#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace hummingbird::kernel_splitter {

// Snapshot of hardware features referenced in Hummingbird §4.2 (SM / HBM-related).
struct HardwareCaps {
  int device_id{};
  std::string device_name;
  int multi_processor_count{};             // N_SM
  int max_threads_per_multiprocessor{};      // SM_MAX_THREADS (hardware cap)
  int warp_size{};
  std::size_t total_global_mem{};
  int memory_clock_khz{};
  int mem_bus_width_bits{};
  // Rough peak device memory bandwidth (B/s); used for logging / heuristics only.
  double theoretical_mem_bandwidth_bps{};

  static HardwareCaps query(int cuda_device_index = 0);
};

}  // namespace hummingbird::kernel_splitter
