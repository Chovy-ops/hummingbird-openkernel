#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "hummingbird/kernel_splitter/module_hook.hpp"
#include "hummingbird/kernel_splitter/fingerprint.hpp"
#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/kernel_splitter/ptx_transform.hpp"
#include "hummingbird/kernel_splitter/split_log.hpp"

#include <cuda.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

namespace hummingbird::kernel_splitter {

namespace {

std::once_flag sym_once;
using cuModuleLoadDataEx_fn = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
using cuModuleLoadData_fn = CUresult (*)(CUmodule*, const void*);
using cuModuleLoad_fn = CUresult (*)(CUmodule*, const char*);
using cuModuleGetFunction_fn = CUresult (*)(CUfunction*, CUmodule, const char*);
using cuLaunchKernel_fn =
    CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                 unsigned int, CUstream, void**, void**);
using cuStreamSynchronize_fn = CUresult (*)(CUstream);

constexpr std::size_t kOffsetParamCount = 3;
constexpr std::size_t kOffsetBytes = sizeof(std::uint32_t) * kOffsetParamCount;

struct FunctionRewriteInfo {
  std::size_t orig_param_count{};
};

cuModuleLoadDataEx_fn real_cuModuleLoadDataEx = nullptr;
cuModuleLoadData_fn real_cuModuleLoadData = nullptr;
cuModuleLoad_fn real_cuModuleLoad = nullptr;
cuModuleGetFunction_fn real_cuModuleGetFunction = nullptr;
cuLaunchKernel_fn real_cuLaunchKernel = nullptr;
cuStreamSynchronize_fn real_cuStreamSynchronize = nullptr;

std::mutex rewrite_mu;
std::unordered_map<CUfunction, FunctionRewriteInfo> rewritten_functions;

void ensure_real_symbols() {
  std::call_once(sym_once, []() {
    real_cuModuleLoadDataEx =
        reinterpret_cast<cuModuleLoadDataEx_fn>(dlsym(RTLD_NEXT, "cuModuleLoadDataEx"));
    real_cuModuleLoadData = reinterpret_cast<cuModuleLoadData_fn>(dlsym(RTLD_NEXT, "cuModuleLoadData"));
    real_cuModuleLoad = reinterpret_cast<cuModuleLoad_fn>(dlsym(RTLD_NEXT, "cuModuleLoad"));
    real_cuModuleGetFunction = reinterpret_cast<cuModuleGetFunction_fn>(dlsym(RTLD_NEXT, "cuModuleGetFunction"));
    real_cuLaunchKernel = reinterpret_cast<cuLaunchKernel_fn>(dlsym(RTLD_NEXT, "cuLaunchKernel"));
    real_cuStreamSynchronize = reinterpret_cast<cuStreamSynchronize_fn>(dlsym(RTLD_NEXT, "cuStreamSynchronize"));
  });
}

std::vector<std::string> kernels_from_env() {
  const char* env = std::getenv("HB_SPLIT_KERNELS");
  if (!env || !*env) {
    return {};
  }
  std::vector<std::string> out;
  std::string cur;
  for (const char* p = env; *p; ++p) {
    if (*p == ',') {
      if (!cur.empty()) {
        out.push_back(cur);
      }
      cur.clear();
    } else if (!std::isspace(static_cast<unsigned char>(*p))) {
      cur.push_back(*p);
    }
  }
  if (!cur.empty()) {
    out.push_back(cur);
  }
  return out;
}

std::size_t image_upper_bound(const void* image) {
  // cuModuleLoadData is documented for PTX as a NUL-terminated text image; fatbin images are binary.
  // Keep a conservative bound for scanning heuristics.
  (void)image;
  return static_cast<std::size_t>(64) * 1024 * 1024;
}

int split_blocks_from_env() {
  const char* env = std::getenv("HB_SPLIT_BLOCKS");
  if (!env || !*env) {
    return 128;
  }
  const long parsed = std::strtol(env, nullptr, 10);
  if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
    return 128;
  }
  return static_cast<int>(parsed);
}

std::optional<int> split_blocks_from_log(CUfunction f, unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                         unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                         unsigned int sharedMemBytes) {
  const char* path = std::getenv("HB_SPLIT_LOG");
  if (!path || !*path) {
    return std::nullopt;
  }
  try {
    // Data flow: cuLaunchKernel dimensions -> KernelFingerprint hash -> SplitLogRecord
    // -> refined blocks_per_split used for runtime grid decomposition.
    const KernelFingerprint fp =
        KernelFingerprint::from_launch(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
    const SplitLogReader reader(path);
    const auto rec = reader.lookup_by_hash(fp.hash64());
    if (!rec) {
      return std::nullopt;
    }
    const int refined = rec->decision.refined_blocks_per_split;
    const int first = rec->decision.first_guess_blocks_per_split;
    if (refined > 0) {
      return refined;
    }
    if (first > 0) {
      return first;
    }
  } catch (...) {
    return std::nullopt;
  }
  return std::nullopt;
}

int split_blocks_for_launch(CUfunction f, unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                            unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                            unsigned int sharedMemBytes) {
  if (const auto from_log =
          split_blocks_from_log(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes)) {
    return *from_log;
  }
  return split_blocks_from_env();
}

bool splitting_enabled() {
  const char* env = std::getenv("HB_ENABLE_SPLIT");
  if (!env || !*env) {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

bool low_priority_task_enabled() {
  const char* env = std::getenv("HB_TASK_PRIORITY");
  if (!env || !*env) {
    return true;
  }
  // Paper invariant: high-priority kernels must keep strict isolation and must
  // not be rewritten into scheduler-controlled split launches.
  // Data flow: process priority env -> split eligibility for cuLaunchKernel.
  return std::strcmp(env, "high") != 0;
}

bool queue_bound_split_launches() {
  const char* env = std::getenv("HB_QUEUE_BOUND_SPLITS");
  if (!env || !*env) {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

CUresult bound_split_queue_if_needed(CUstream stream) {
  if (!queue_bound_split_launches() || !real_cuStreamSynchronize) {
    return CUDA_SUCCESS;
  }
  // Paper §4.3.2 queue bound:
  // device queue should contain at most one low-priority split-kernel so HP
  // preemption delay is bounded by one split-kernel execution.
  return real_cuStreamSynchronize(stream);
}

bool find_entry_param_close(const std::string& s, const std::string& kernel_name, std::size_t& open_paren,
                            std::size_t& close_paren) {
  const std::string needle = ".visible .entry " + kernel_name;
  std::size_t pos = s.find(needle);
  if (pos == std::string::npos) {
    return false;
  }
  pos = s.find('(', pos + needle.size());
  if (pos == std::string::npos) {
    return false;
  }
  open_paren = pos;
  int depth = 0;
  for (std::size_t i = pos; i < s.size(); ++i) {
    if (s[i] == '(') {
      depth++;
    } else if (s[i] == ')') {
      depth--;
      if (depth == 0) {
        close_paren = i;
        return true;
      }
    }
  }
  return false;
}

std::optional<std::size_t> count_params_for_kernel(const std::string& ptx, const std::string& kernel_name) {
  std::size_t open = 0;
  std::size_t close = 0;
  if (!find_entry_param_close(ptx, kernel_name, open, close)) {
    return std::nullopt;
  }
  const std::string param_list = ptx.substr(open + 1, close - open - 1);
  std::size_t count = 0;
  std::size_t pos = 0;
  while ((pos = param_list.find(".param", pos)) != std::string::npos) {
    ++count;
    pos += 6;
  }
  return count;
}

std::unordered_map<std::string, std::size_t> collect_param_counts(const std::string& ptx,
                                                                   const std::vector<std::string>& names) {
  std::unordered_map<std::string, std::size_t> out;
  for (const auto& name : names) {
    if (name.empty()) {
      continue;
    }
    const auto cnt = count_params_for_kernel(ptx, name);
    if (cnt) {
      out.emplace(name, *cnt);
    }
  }
  return out;
}

void register_transformed_functions(CUmodule module, const std::unordered_map<std::string, std::size_t>& param_counts) {
  if (!module || param_counts.empty() || !real_cuModuleGetFunction) {
    return;
  }
  std::lock_guard<std::mutex> lk(rewrite_mu);
  for (const auto& kv : param_counts) {
    CUfunction fn = nullptr;
    if (real_cuModuleGetFunction(&fn, module, kv.first.c_str()) == CUDA_SUCCESS && fn) {
      rewritten_functions[fn] = FunctionRewriteInfo{kv.second};
    }
  }
}

std::optional<FunctionRewriteInfo> get_rewrite_info(CUfunction f) {
  std::lock_guard<std::mutex> lk(rewrite_mu);
  const auto it = rewritten_functions.find(f);
  if (it == rewritten_functions.end()) {
    return std::nullopt;
  }
  return it->second;
}

struct ExtraRewriteBuffers {
  std::vector<std::uint32_t> offsets;
  std::vector<unsigned char> param_buf;
  std::vector<void*> extra_kv;
  std::size_t rewritten_size{};
};

CUresult launch_split_with_kernel_params(CUfunction f, unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                         unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                         unsigned int sharedMemBytes, CUstream hStream, void** kernelParams,
                                         const FunctionRewriteInfo& info) {
  const int blocks_per_split =
      split_blocks_for_launch(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
  const auto splits = decompose_grid(dim3{gridX, gridY, gridZ}, blocks_per_split);
  if (splits.size() <= 1) {
    return real_cuLaunchKernel(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes, hStream, kernelParams,
                               nullptr);
  }
  std::vector<void*> params;
  params.reserve(info.orig_param_count + kOffsetParamCount);
  for (std::size_t i = 0; i < info.orig_param_count; ++i) {
    params.push_back(kernelParams[i]);
  }
  std::uint32_t offsets[kOffsetParamCount] = {0u, 0u, 0u};
  params.push_back(&offsets[0]);
  params.push_back(&offsets[1]);
  params.push_back(&offsets[2]);

  for (const auto& s : splits) {
    offsets[0] = s.block_offset_x;
    offsets[1] = s.block_offset_y;
    offsets[2] = s.block_offset_z;
    const CUresult st = real_cuLaunchKernel(f, s.grid.x, s.grid.y, s.grid.z, blockX, blockY, blockZ, sharedMemBytes,
                                            hStream, params.data(), nullptr);
    if (st != CUDA_SUCCESS) {
      return st;
    }
    const CUresult sync = bound_split_queue_if_needed(hStream);
    if (sync != CUDA_SUCCESS) {
      return sync;
    }
  }
  return CUDA_SUCCESS;
}

bool rewrite_extra_for_split(void** extra, std::uint32_t ox, std::uint32_t oy, std::uint32_t oz,
                             ExtraRewriteBuffers& bufs, void*** out_extra) {
  if (!extra) {
    return false;
  }
  void* buffer_ptr = nullptr;
  std::size_t buffer_size = 0;
  bufs.extra_kv.clear();

  for (void** p = extra;; p += 2) {
    void* token = p[0];
    if (token == nullptr) {
      return false;
    }
    if (token == CU_LAUNCH_PARAM_END) {
      break;
    }
    if (p[1] == nullptr) {
      return false;
    }
    if (token == CU_LAUNCH_PARAM_BUFFER_POINTER) {
      buffer_ptr = p[1];
    } else if (token == CU_LAUNCH_PARAM_BUFFER_SIZE) {
      buffer_size = *reinterpret_cast<std::size_t*>(p[1]);
    } else {
      bufs.extra_kv.push_back(p[0]);
      bufs.extra_kv.push_back(p[1]);
    }
  }
  if (!buffer_ptr || buffer_size == 0) {
    return false;
  }

  bufs.param_buf.resize(buffer_size + kOffsetBytes);
  std::memcpy(bufs.param_buf.data(), buffer_ptr, buffer_size);
  bufs.offsets = {ox, oy, oz};
  std::memcpy(bufs.param_buf.data() + buffer_size, bufs.offsets.data(), kOffsetBytes);

  bufs.extra_kv.push_back(reinterpret_cast<void*>(CU_LAUNCH_PARAM_BUFFER_POINTER));
  bufs.extra_kv.push_back(bufs.param_buf.data());
  bufs.rewritten_size = bufs.param_buf.size();
  bufs.extra_kv.push_back(reinterpret_cast<void*>(CU_LAUNCH_PARAM_BUFFER_SIZE));
  bufs.extra_kv.push_back(&bufs.rewritten_size);
  bufs.extra_kv.push_back(reinterpret_cast<void*>(CU_LAUNCH_PARAM_END));
  bufs.extra_kv.push_back(nullptr);
  *out_extra = bufs.extra_kv.data();
  return true;
}

CUresult launch_split_with_extra(CUfunction f, unsigned int gridX, unsigned int gridY, unsigned int gridZ,
                                 unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                 unsigned int sharedMemBytes, CUstream hStream, void** extra) {
  const int blocks_per_split =
      split_blocks_for_launch(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes);
  const auto splits = decompose_grid(dim3{gridX, gridY, gridZ}, blocks_per_split);
  if (splits.size() <= 1) {
    return real_cuLaunchKernel(f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes, hStream, nullptr,
                               extra);
  }
  ExtraRewriteBuffers bufs;
  for (const auto& s : splits) {
    void** rewritten_extra = nullptr;
    if (!rewrite_extra_for_split(extra, s.block_offset_x, s.block_offset_y, s.block_offset_z, bufs, &rewritten_extra)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult st =
        real_cuLaunchKernel(f, s.grid.x, s.grid.y, s.grid.z, blockX, blockY, blockZ, sharedMemBytes, hStream, nullptr,
                            rewritten_extra);
    if (st != CUDA_SUCCESS) {
      return st;
    }
    const CUresult sync = bound_split_queue_if_needed(hStream);
    if (sync != CUDA_SUCCESS) {
      return sync;
    }
  }
  return CUDA_SUCCESS;
}

}  // namespace

void install_cu_module_hooks() {
  // Interposition is implemented by exporting cuModuleLoadData(Ex) from this shared object.
}

}  // namespace hummingbird::kernel_splitter

extern "C" {

CUresult cuModuleLoad(CUmodule* module, const char* fname) {
  hummingbird::kernel_splitter::ensure_real_symbols();
  if (!fname || !hummingbird::kernel_splitter::real_cuModuleLoad) {
    return CUDA_ERROR_UNKNOWN;
  }
  std::ifstream in(fname, std::ios::binary);
  if (!in) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  in.seekg(0, std::ios::end);
  const auto end = in.tellg();
  if (end <= 0) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  const std::size_t nbytes = static_cast<std::size_t>(end);
  in.seekg(0, std::ios::beg);
  std::vector<char> raw(nbytes);
  if (!in.read(raw.data(), static_cast<std::streamsize>(nbytes)) || in.gcount() != static_cast<std::streamsize>(nbytes)) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  if (!hummingbird::kernel_splitter::looks_like_ptx_text(raw.data(), nbytes)) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  const auto names = hummingbird::kernel_splitter::kernels_from_env();
  if (names.empty() || !hummingbird::kernel_splitter::real_cuModuleLoadDataEx) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  std::string ptx(raw.data(), raw.data() + nbytes);
  const auto param_counts = hummingbird::kernel_splitter::collect_param_counts(ptx, names);
  auto tr = hummingbird::kernel_splitter::transform_selected_kernels_ptx(ptx, names);
  if (!tr.modified) {
    return hummingbird::kernel_splitter::real_cuModuleLoad(module, fname);
  }
  std::vector<char> buf(tr.ptx_text.begin(), tr.ptx_text.end());
  buf.push_back('\0');
  const CUresult st = hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, buf.data(), 0, nullptr, nullptr);
  if (st == CUDA_SUCCESS && module && *module) {
    hummingbird::kernel_splitter::register_transformed_functions(*module, param_counts);
  }
  return st;
}

CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int numOptions, CUjit_option* options,
                            void** optionValues) {
  hummingbird::kernel_splitter::ensure_real_symbols();
  if (!hummingbird::kernel_splitter::real_cuModuleLoadDataEx) {
    return CUDA_ERROR_UNKNOWN;
  }
  const std::size_t cap = hummingbird::kernel_splitter::image_upper_bound(image);
  if (!image || !hummingbird::kernel_splitter::looks_like_ptx_text(image, cap)) {
    return hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, image, numOptions, options, optionValues);
  }
  const std::size_t nbytes = ::strnlen(static_cast<const char*>(image), cap);
  if (nbytes == 0) {
    return hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, image, numOptions, options, optionValues);
  }
  const auto names = hummingbird::kernel_splitter::kernels_from_env();
  if (names.empty()) {
    return hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, image, numOptions, options, optionValues);
  }
  std::string ptx(static_cast<const char*>(image), static_cast<const char*>(image) + nbytes);
  const auto param_counts = hummingbird::kernel_splitter::collect_param_counts(ptx, names);
  auto tr = hummingbird::kernel_splitter::transform_selected_kernels_ptx(ptx, names);
  if (!tr.modified) {
    return hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, image, numOptions, options, optionValues);
  }
  std::vector<char> buf(tr.ptx_text.begin(), tr.ptx_text.end());
  buf.push_back('\0');
  const CUresult st = hummingbird::kernel_splitter::real_cuModuleLoadDataEx(module, buf.data(), numOptions, options, optionValues);
  if (st == CUDA_SUCCESS && module && *module) {
    hummingbird::kernel_splitter::register_transformed_functions(*module, param_counts);
  }
  return st;
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  return cuModuleLoadDataEx(module, image, 0, nullptr, nullptr);
}

CUresult cuLaunchKernel(CUfunction f, unsigned int gridX, unsigned int gridY, unsigned int gridZ, unsigned int blockX,
                        unsigned int blockY, unsigned int blockZ, unsigned int sharedMemBytes, CUstream hStream,
                        void** kernelParams, void** extra) {
  hummingbird::kernel_splitter::ensure_real_symbols();
  if (!hummingbird::kernel_splitter::real_cuLaunchKernel) {
    return CUDA_ERROR_UNKNOWN;
  }
  if (!hummingbird::kernel_splitter::splitting_enabled() ||
      !hummingbird::kernel_splitter::low_priority_task_enabled()) {
    return hummingbird::kernel_splitter::real_cuLaunchKernel(f, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                             sharedMemBytes, hStream, kernelParams, extra);
  }
  const auto info = hummingbird::kernel_splitter::get_rewrite_info(f);
  const int blocks_per_split =
      hummingbird::kernel_splitter::split_blocks_for_launch(f, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                            sharedMemBytes);
  if (!info || (gridX * gridY * gridZ) <= static_cast<unsigned>(blocks_per_split)) {
    return hummingbird::kernel_splitter::real_cuLaunchKernel(f, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                             sharedMemBytes, hStream, kernelParams, extra);
  }
  if (kernelParams) {
    return hummingbird::kernel_splitter::launch_split_with_kernel_params(
        f, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes, hStream, kernelParams, *info);
  }
  if (extra) {
    return hummingbird::kernel_splitter::launch_split_with_extra(f, gridX, gridY, gridZ, blockX, blockY, blockZ,
                                                                 sharedMemBytes, hStream, extra);
  }
  return CUDA_ERROR_INVALID_VALUE;
}

}  // extern "C"
