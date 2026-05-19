#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <hummingbird-root> <llama-executable> <model.gguf> [llama args...]" >&2
  exit 2
fi

ROOT_DIR="$1"
LLAMA_EXE="$2"
MODEL="$3"
shift 3

BUILD_DIR="${HB_BUILD_DIR:-${ROOT_DIR}/build-lite}"
KERNEL_HOOK="${BUILD_DIR}/kernel_splitter/libhb_kernel_splitter_hook.so"
MEMORY_HOOK="${BUILD_DIR}/nvlink_memory_manager/libhb_nvlink_memory_hook.so"

if [[ ! -x "${LLAMA_EXE}" ]]; then
  echo "llama executable not found or not executable: ${LLAMA_EXE}" >&2
  exit 3
fi
if [[ ! -f "${MODEL}" ]]; then
  echo "model file not found: ${MODEL}" >&2
  exit 4
fi

export HB_TASK_PRIORITY="${HB_TASK_PRIORITY:-high}"
export HB_MEMORY_PRIORITY="${HB_MEMORY_PRIORITY:-high}"
export HB_SPLIT_KERNELS="${HB_SPLIT_KERNELS:-}"
export HB_SPLIT_LOG="${HB_SPLIT_LOG:-}"
export HB_SPLIT_BLOCKS="${HB_SPLIT_BLOCKS:-128}"
export LD_PRELOAD="${KERNEL_HOOK}:${MEMORY_HOOK}${LD_PRELOAD:+:${LD_PRELOAD}}"

exec "${LLAMA_EXE}" -m "${MODEL}" "$@"
