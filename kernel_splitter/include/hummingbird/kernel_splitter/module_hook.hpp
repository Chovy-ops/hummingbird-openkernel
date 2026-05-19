#pragma once

namespace hummingbird::kernel_splitter {

// `libhb_kernel_splitter_hook.so` exports `cuModuleLoad`, `cuModuleLoadData`, and `cuModuleLoadDataEx`
// for LD_PRELOAD (PTX text path only; cubin/fatbin on disk is forwarded to the real driver).
// Environment:
//   HB_SPLIT_KERNELS — comma-separated `.visible .entry` kernel names to rewrite when loading PTX text.
// PTX-only images are detected heuristically; binary images are passed through unchanged.
void install_cu_module_hooks();

}  // namespace hummingbird::kernel_splitter
