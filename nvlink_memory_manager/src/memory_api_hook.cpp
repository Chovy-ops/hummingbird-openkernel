#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "hummingbird/nvlink_memory_manager/nvlink_memory_manager.hpp"

#include <cuda.h>

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

namespace hummingbird::nvlink_memory {
namespace {

using cuMemAlloc_fn = CUresult (*)(CUdeviceptr*, std::size_t);
using cuMemAllocManaged_fn = CUresult (*)(CUdeviceptr*, std::size_t, unsigned int);
using cuMemFree_fn = CUresult (*)(CUdeviceptr);
using cuCtxGetDevice_fn = CUresult (*)(CUdevice*);

std::once_flag sym_once;
cuMemAlloc_fn real_cuMemAlloc = nullptr;
cuMemAllocManaged_fn real_cuMemAllocManaged = nullptr;
cuMemFree_fn real_cuMemFree = nullptr;
cuCtxGetDevice_fn real_cuCtxGetDevice = nullptr;

std::mutex manager_mu;
NvLinkMemoryManager manager;

void ensure_real_symbols() {
  std::call_once(sym_once, []() {
    real_cuMemAlloc = reinterpret_cast<cuMemAlloc_fn>(dlsym(RTLD_NEXT, "cuMemAlloc"));
    real_cuMemAllocManaged = reinterpret_cast<cuMemAllocManaged_fn>(dlsym(RTLD_NEXT, "cuMemAllocManaged"));
    real_cuMemFree = reinterpret_cast<cuMemFree_fn>(dlsym(RTLD_NEXT, "cuMemFree"));
    real_cuCtxGetDevice = reinterpret_cast<cuCtxGetDevice_fn>(dlsym(RTLD_NEXT, "cuCtxGetDevice"));
  });
}

ChunkOwnerPriority priority_from_env() {
  const char* env = std::getenv("HB_MEMORY_PRIORITY");
  if (env && std::strcmp(env, "high") == 0) {
    return ChunkOwnerPriority::High;
  }
  return ChunkOwnerPriority::Low;
}

int current_device_id() {
  if (!real_cuCtxGetDevice) {
    return 0;
  }
  CUdevice dev = 0;
  if (real_cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
    return 0;
  }
  return static_cast<int>(dev);
}

}  // namespace
}  // namespace hummingbird::nvlink_memory

extern "C" {

CUresult cuMemAlloc(CUdeviceptr* dptr, std::size_t bytesize) {
  hummingbird::nvlink_memory::ensure_real_symbols();
  if (!hummingbird::nvlink_memory::real_cuMemAlloc) {
    return CUDA_ERROR_UNKNOWN;
  }
  const CUresult st = hummingbird::nvlink_memory::real_cuMemAlloc(dptr, bytesize);
  if (st != CUDA_SUCCESS || !dptr || *dptr == 0 || bytesize == 0) {
    return st;
  }

  std::lock_guard<std::mutex> lk(hummingbird::nvlink_memory::manager_mu);
  hummingbird::nvlink_memory::manager.register_allocation(
      *dptr, bytesize, hummingbird::nvlink_memory::current_device_id(),
      hummingbird::nvlink_memory::priority_from_env());
  return st;
}

CUresult cuMemAllocManaged(CUdeviceptr* dptr, std::size_t bytesize, unsigned int flags) {
  hummingbird::nvlink_memory::ensure_real_symbols();
  if (!hummingbird::nvlink_memory::real_cuMemAllocManaged) {
    return CUDA_ERROR_UNKNOWN;
  }
  const CUresult st = hummingbird::nvlink_memory::real_cuMemAllocManaged(dptr, bytesize, flags);
  if (st != CUDA_SUCCESS || !dptr || *dptr == 0 || bytesize == 0) {
    return st;
  }

  std::lock_guard<std::mutex> lk(hummingbird::nvlink_memory::manager_mu);
  // Data flow: managed allocation -> same HP/LP ownership directory as device allocation.
  hummingbird::nvlink_memory::manager.register_allocation(
      *dptr, bytesize, hummingbird::nvlink_memory::current_device_id(),
      hummingbird::nvlink_memory::priority_from_env());
  return st;
}

CUresult cuMemFree(CUdeviceptr dptr) {
  hummingbird::nvlink_memory::ensure_real_symbols();
  {
    std::lock_guard<std::mutex> lk(hummingbird::nvlink_memory::manager_mu);
    hummingbird::nvlink_memory::manager.unregister_allocation(dptr);
  }
  if (!hummingbird::nvlink_memory::real_cuMemFree) {
    return CUDA_ERROR_UNKNOWN;
  }
  return hummingbird::nvlink_memory::real_cuMemFree(dptr);
}

}  // extern "C"
