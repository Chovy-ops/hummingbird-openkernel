cmake_minimum_required(VERSION 3.18)
project(hummingbird_benchmarks LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(hb_synthetic_eval
  synthetic_eval.cu
)

target_include_directories(hb_synthetic_eval
  PRIVATE
    ${CMAKE_SOURCE_DIR}/runtime_scheduler/include
)

target_link_libraries(hb_synthetic_eval
  PRIVATE
    CUDA::cudart
)

add_test(NAME hb_synthetic_eval_smoke
  COMMAND hb_synthetic_eval "${CMAKE_CURRENT_BINARY_DIR}/hb_synthetic_eval.jsonl"
)

add_test(NAME hb_eval_fixture_check
  COMMAND python3 "${CMAKE_SOURCE_DIR}/scripts/evaluate_logs.py"
          "${CMAKE_SOURCE_DIR}/benchmarks/fixtures/sample_eval.jsonl" --check
)

add_test(NAME hb_request_trace_fixture_check
  COMMAND python3 "${CMAKE_SOURCE_DIR}/scripts/validate_request_trace.py"
          "${CMAKE_SOURCE_DIR}/datasets/fixtures/request_trace.jsonl" --check
)

add_test(NAME hb_trace_workload_fixture_check
  COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/run_trace_experiment.sh"
          "${CMAKE_SOURCE_DIR}"
          "${CMAKE_SOURCE_DIR}/datasets/fixtures/request_trace.jsonl"
          "${CMAKE_CURRENT_BINARY_DIR}/hb_trace_workload.jsonl"
          "${CMAKE_CURRENT_BINARY_DIR}/hb_trace_workload_summary.json"
)

add_test(NAME hb_standard_workload_fixture_check
  COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/run_standard_experiment.sh"
          "${CMAKE_SOURCE_DIR}"
          "${CMAKE_SOURCE_DIR}/configs/standard_workloads_smoke.json"
          "${CMAKE_SOURCE_DIR}/datasets/fixtures/request_trace.jsonl"
          "${CMAKE_CURRENT_BINARY_DIR}/hb_standard_workloads.jsonl"
          "${CMAKE_CURRENT_BINARY_DIR}/hb_standard_workloads_summary.json"
)
