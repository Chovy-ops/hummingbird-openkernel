cmake_minimum_required(VERSION 3.18)
project(hummingbird LANGUAGES CXX CUDA)

enable_testing()

add_subdirectory(kernel_splitter)
add_subdirectory(runtime_scheduler)
add_subdirectory(nvlink_memory_manager)
add_subdirectory(benchmarks)
