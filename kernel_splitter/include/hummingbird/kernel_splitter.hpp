#pragma once

// Hummingbird component (1/3): kernel splitter — §4.2 + PTX transform (Listing 1) + §5 module hook.
#include "hummingbird/kernel_splitter/fingerprint.hpp"
#include "hummingbird/kernel_splitter/grid_decompose.hpp"
#include "hummingbird/kernel_splitter/hardware_caps.hpp"
#include "hummingbird/kernel_splitter/module_hook.hpp"
#include "hummingbird/kernel_splitter/occupancy.hpp"
#include "hummingbird/kernel_splitter/online_profiler.hpp"
#include "hummingbird/kernel_splitter/optimal_split.hpp"
#include "hummingbird/kernel_splitter/ptx_transform.hpp"
#include "hummingbird/kernel_splitter/split_log.hpp"
