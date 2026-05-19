cmake_minimum_required(VERSION 3.18)
project(hummingbird_kernel_splitter LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

add_library(hb_kernel_splitter STATIC
  src/fingerprint.cpp
  src/hardware_caps.cpp
  src/occupancy.cpp
  src/optimal_split.cpp
  src/online_profiler.cpp
  src/split_log.cpp
  src/ptx_transform.cpp
  src/grid_decompose.cpp
  src/module_hook_stub.cpp
)

target_include_directories(hb_kernel_splitter
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_kernel_splitter
  PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
)

target_compile_definitions(hb_kernel_splitter PUBLIC HUMMINGBIRD_KERNEL_SPLITTER=1)

# Optional LD_PRELOAD hook library (CUDA Driver module load path)
add_library(hb_kernel_splitter_hook SHARED
  src/fingerprint.cpp
  src/grid_decompose.cpp
  src/module_hook.cpp
  src/split_log.cpp
  src/ptx_transform.cpp
)
set_target_properties(hb_kernel_splitter_hook PROPERTIES OUTPUT_NAME "hb_kernel_splitter_hook")

target_include_directories(hb_kernel_splitter_hook
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_kernel_splitter_hook
  PRIVATE
    CUDA::cuda_driver
    dl
)

set(HB_SMOKE_PTX ${CMAKE_CURRENT_BINARY_DIR}/hb_smoke.ptx)
add_custom_command(
  OUTPUT ${HB_SMOKE_PTX}
  COMMAND "${CMAKE_CUDA_COMPILER}" -ptx -arch=sm_60
          "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke_kernel.cu"
          -o "${HB_SMOKE_PTX}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke_kernel.cu"
  VERBATIM
)

add_custom_target(hb_gen_smoke_ptx DEPENDS ${HB_SMOKE_PTX})

add_executable(hb_kernel_splitter_selftest
  test/selftest.cu
)

add_dependencies(hb_kernel_splitter_selftest hb_gen_smoke_ptx)

target_compile_definitions(hb_kernel_splitter_selftest
  PRIVATE
    "HB_SMOKE_PTX_PATH=\"${HB_SMOKE_PTX}\""
)

target_link_libraries(hb_kernel_splitter_selftest
  PRIVATE
    hb_kernel_splitter
    CUDA::cudart
    CUDA::cuda_driver
)

enable_testing()
add_test(NAME hb_kernel_splitter_selftest COMMAND hb_kernel_splitter_selftest)
