cmake_minimum_required(VERSION 3.18)
project(hummingbird_nvlink_memory_manager LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

add_library(hb_nvlink_memory_manager STATIC
  src/priority_memory_guidance.cpp
  src/chunk_metadata.cpp
  src/eviction_destination.cpp
  src/nvlink_congestion_monitor.cpp
  src/nvlink_memory_manager.cpp
)

target_include_directories(hb_nvlink_memory_manager
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_nvlink_memory_manager
  PUBLIC
    CUDA::cuda_driver
    CUDA::cudart
)

target_compile_definitions(hb_nvlink_memory_manager PUBLIC HUMMINGBIRD_NVLINK_MEMORY_MANAGER=1)

add_library(hb_nvlink_memory_hook SHARED
  src/memory_api_hook.cpp
)
set_target_properties(hb_nvlink_memory_hook PROPERTIES OUTPUT_NAME "hb_nvlink_memory_hook")

target_include_directories(hb_nvlink_memory_hook
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hb_nvlink_memory_hook
  PRIVATE
    hb_nvlink_memory_manager
    CUDA::cuda_driver
    dl
)

add_executable(hb_nvlink_memory_manager_selftest
  test/nvlink_memory_selftest.cpp
)

target_link_libraries(hb_nvlink_memory_manager_selftest
  PRIVATE
    hb_nvlink_memory_manager
    CUDA::cuda_driver
    CUDA::cudart
)

enable_testing()
add_test(NAME hb_nvlink_memory_manager_selftest COMMAND hb_nvlink_memory_manager_selftest)
