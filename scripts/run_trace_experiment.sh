#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-/root/hummingbird}"
TRACE="${2:-${ROOT_DIR}/datasets/fixtures/request_trace.jsonl}"
OUT_LOG="${3:-/tmp/hb_trace_workload.jsonl}"
SUMMARY="${4:-/tmp/hb_trace_workload_summary.json}"

python3 "${ROOT_DIR}/scripts/validate_request_trace.py" "${TRACE}" --check >/dev/null
python3 "${ROOT_DIR}/scripts/run_trace_workload.py" "${TRACE}" "${OUT_LOG}"
python3 "${ROOT_DIR}/scripts/evaluate_logs.py" "${OUT_LOG}" --check | tee "${SUMMARY}"
