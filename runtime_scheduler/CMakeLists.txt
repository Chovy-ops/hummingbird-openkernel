cmake_minimum_required(VERSION 3.18)
project(hummingbird_runtime_scheduler LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

add_library(hb_runtime_scheduler STATIC
  src/cuda_hint_bubble.cpp
  src/runtime_scheduler_core.cpp
)

target_include_directories(hb_runtime_scheduler
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_runtime_scheduler
  PUBLIC
    hb_kernel_splitter
    CUDA::cudart
)

target_compile_definitions(hb_runtime_scheduler PUBLIC HUMMINGBIRD_RUNTIME_SCHEDULER=1)

add_library(hb_runtime_api_hint_hook SHARED
  src/runtime_api_hint_hook.cpp
)

target_include_directories(hb_runtime_api_hint_hook
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_runtime_api_hint_hook
  PRIVATE
    hb_runtime_scheduler
    CUDA::cudart
    ${CMAKE_DL_LIBS}
)

add_executable(hb_runtime_scheduler_selftest
  test/scheduler_selftest.cpp
)

target_link_libraries(hb_runtime_scheduler_selftest
  PRIVATE
    hb_runtime_scheduler
    CUDA::cudart
)

add_executable(hb_runtime_api_hint_hook_selftest
  test/runtime_api_hint_hook_selftest.cpp
)

target_link_libraries(hb_runtime_api_hint_hook_selftest
  PRIVATE
    hb_runtime_api_hint_hook
)

enable_testing()
add_test(NAME hb_runtime_scheduler_selftest COMMAND hb_runtime_scheduler_selftest)
add_test(NAME hb_runtime_api_hint_hook_selftest COMMAND hb_runtime_api_hint_hook_selftest)
