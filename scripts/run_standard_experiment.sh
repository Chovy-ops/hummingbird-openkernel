#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-/root/hummingbird}"
CONFIG="${2:-${ROOT_DIR}/configs/standard_workloads.json}"
TRACE="${3:-}"
OUT_LOG="${4:-}"
SUMMARY="${5:-}"

if [[ -z "${TRACE}" ]]; then
  TRACE="$(python3 - "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg.get("trace", "/root/hummingbird/datasets/fixtures/request_trace.jsonl"))
PY
)"
fi

if [[ -z "${OUT_LOG}" ]]; then
  OUT_LOG="$(python3 - "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg.get("output_log", "/tmp/hb_standard_workloads.jsonl"))
PY
)"
fi

if [[ -z "${SUMMARY}" ]]; then
  SUMMARY="$(python3 - "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg.get("summary", "/tmp/hb_standard_workloads_summary.json"))
PY
)"
fi

python3 "${ROOT_DIR}/scripts/validate_request_trace.py" "${TRACE}" --check >/dev/null
python3 - "${ROOT_DIR}" "${CONFIG}" "${TRACE}" "${OUT_LOG}" <<'PY'
import sys
from pathlib import Path

root_dir = Path(sys.argv[1])
config_path = Path(sys.argv[2])
trace_path = Path(sys.argv[3])
output_path = Path(sys.argv[4])

sys.path.insert(0, str(root_dir / "scripts"))
import run_standard_workloads as runner  # noqa: E402

runner.run_standard_workloads(config_path, trace_path, output_path)
PY
python3 "${ROOT_DIR}/scripts/evaluate_logs.py" "${OUT_LOG}" --check | tee "${SUMMARY}"
