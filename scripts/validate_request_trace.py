#!/usr/bin/env python3
"""Validate and summarize Hummingbird request trace JSONL files."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


REQUIRED = {"request_id", "arrival_us", "priority", "input_tokens", "output_tokens", "slo_us"}


@dataclass
class TraceSummary:
    requests: int = 0
    hp_requests: int = 0
    lp_requests: int = 0
    duration_us: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def validate_row(row: dict, line_no: int, last_arrival: int) -> None:
    missing = REQUIRED - set(row)
    if missing:
        raise ValueError(f"line {line_no}: missing fields {sorted(missing)}")
    if row["priority"] not in {"high", "low"}:
        raise ValueError(f"line {line_no}: priority must be high or low")
    if int(row["arrival_us"]) < last_arrival:
        raise ValueError(f"line {line_no}: arrival_us must be monotonic")
    if int(row["input_tokens"]) <= 0 or int(row["output_tokens"]) <= 0:
        raise ValueError(f"line {line_no}: token counts must be positive")
    if row["priority"] == "high" and int(row["slo_us"]) <= 0:
        raise ValueError(f"line {line_no}: high-priority request must have positive slo_us")


def summarize(path: Path) -> TraceSummary:
    summary = TraceSummary()
    last_arrival = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            validate_row(row, line_no, last_arrival)
            arrival = int(row["arrival_us"])
            last_arrival = arrival
            summary.duration_us = max(summary.duration_us, arrival)
            summary.requests += 1
            summary.hp_requests += int(row["priority"] == "high")
            summary.lp_requests += int(row["priority"] == "low")
            summary.input_tokens += int(row["input_tokens"])
            summary.output_tokens += int(row["output_tokens"])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    summary = summarize(args.trace)
    print(json.dumps(summary.__dict__, indent=2, sort_keys=True))
    if args.check:
        assert summary.requests > 0
        assert summary.hp_requests + summary.lp_requests == summary.requests
        assert summary.duration_us >= 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
