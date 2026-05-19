#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-/root/hummingbird}"
BUILD_DIR="${2:-${ROOT_DIR}/build-lite}"
OUT_LOG="${3:-/tmp/hb_synthetic_hooks.jsonl}"

KERNEL_HOOK="${BUILD_DIR}/kernel_splitter/libhb_kernel_splitter_hook.so"
RUNTIME_HOOK="${BUILD_DIR}/runtime_scheduler/libhb_runtime_api_hint_hook.so"
MEMORY_HOOK="${BUILD_DIR}/nvlink_memory_manager/libhb_nvlink_memory_hook.so"
BENCH="${BUILD_DIR}/benchmarks/hb_synthetic_eval"

cmake --build "${BUILD_DIR}"

export HB_TASK_PRIORITY="${HB_TASK_PRIORITY:-low}"
export HB_MEMORY_PRIORITY="${HB_MEMORY_PRIORITY:-low}"
export HB_SPLIT_KERNELS="${HB_SPLIT_KERNELS:-hb_synthetic_kernel}"
export HB_SPLIT_BLOCKS="${HB_SPLIT_BLOCKS:-64}"
export LD_PRELOAD="${KERNEL_HOOK}:${RUNTIME_HOOK}:${MEMORY_HOOK}${LD_PRELOAD:+:${LD_PRELOAD}}"

"${BENCH}" "${OUT_LOG}"
python3 "${ROOT_DIR}/scripts/evaluate_logs.py" "${OUT_LOG}" --check
