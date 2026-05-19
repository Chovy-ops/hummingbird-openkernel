#include "hummingbird/kernel_splitter/module_hook.hpp"

namespace hummingbird::kernel_splitter {

void install_cu_module_hooks() {
  // Interposition lives in libhb_kernel_splitter_hook.so (LD_PRELOAD). The static library is analysis/PTX only.
}

}  // namespace hummingbird::kernel_splitter
