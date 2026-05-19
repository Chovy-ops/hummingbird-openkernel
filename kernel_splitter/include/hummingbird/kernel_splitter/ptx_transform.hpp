#pragma once

#include <optional>
#include <string>
#include <vector>

namespace hummingbird::kernel_splitter {

struct PtxTransformResult {
  std::string ptx_text{};
  bool modified{};
  std::string diagnostic{};
};

// Inject three u32 offset parameters and rewrite `%ctaid.{x,y,z}` mov patterns (Listing 1, §4.2).
// This is a pragmatic text pass suitable for AOT/JIT PTX; complex control-flow around ctaid may
// require manual handling (paper: persistent kernels / grid sync are out of scope).
PtxTransformResult transform_kernel_ptx(const std::string& ptx, const std::string& kernel_name);

// Transform every `.visible .entry` kernel whose name is listed (empty => no kernels transformed).
PtxTransformResult transform_selected_kernels_ptx(const std::string& ptx,
                                                    const std::vector<std::string>& kernel_names);

bool looks_like_ptx_text(const void* image, std::size_t nbytes) noexcept;

}  // namespace hummingbird::kernel_splitter
