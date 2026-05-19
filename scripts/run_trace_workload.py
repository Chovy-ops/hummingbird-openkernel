#!/usr/bin/env python3
"""Run a trace-driven synthetic Hummingbird workload.

Input schema is the request trace JSONL used by validate_request_trace.py.
Output schema is the evaluator JSONL used by evaluate_logs.py.

Data flow:
  request trace rows
    -> HP latency events with SLO
    -> LP background backlog
    -> idle-gap bubble harvesting
    -> preemption delay samples
    -> paper-style aggregate metrics via scripts/evaluate_logs.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_us: int
    priority: str
    input_tokens: int
    output_tokens: int
    slo_us: int


@dataclass
class WorkloadConfig:
    hp_base_us: float = 650.0
    hp_prefill_us_per_token: float = 18.0
    hp_decode_us_per_token: float = 42.0
    lp_us_per_token: float = 85.0
    split_tick_us: float = 140.0
    small_bubble_min_us: float = 500.0
    large_bubble_min_us: float = 40_000.0
    harvest_efficiency: float = 0.72
    tail_drain_us: float = 100_000.0


@dataclass
class WorkloadState:
    last_arrival_us: int = 0
    lp_backlog_tokens: float = 0.0
    lp_backlog_work_us: float = 0.0


def iter_requests(path: Path) -> Iterator[Request]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield Request(
                request_id=str(row["request_id"]),
                arrival_us=int(row["arrival_us"]),
                priority=str(row["priority"]),
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                slo_us=int(row["slo_us"]),
            )


def emit(handle, event: dict) -> None:
    handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")


def harvest_lp_bubble(handle, cfg: WorkloadConfig, state: WorkloadState, gap_us: float) -> None:
    if gap_us < cfg.small_bubble_min_us or state.lp_backlog_work_us <= 0.0:
        return

    kind = "large" if gap_us >= cfg.large_bubble_min_us else "small"
    harvestable_us = gap_us * cfg.harvest_efficiency
    used_us = min(state.lp_backlog_work_us, harvestable_us)
    if used_us <= 0.0:
        return

    items = used_us / cfg.lp_us_per_token
    state.lp_backlog_tokens = max(0.0, state.lp_backlog_tokens - items)
    state.lp_backlog_work_us = max(0.0, state.lp_backlog_work_us - used_us)

    emit(handle, {"event": "bubble", "kind": kind, "duration_us": gap_us, "harvested_us": used_us})
    emit(handle, {"event": "lp_progress", "items": items, "duration_us": used_us})


def hp_service_time_us(req: Request, cfg: WorkloadConfig) -> float:
    return cfg.hp_base_us + req.input_tokens * cfg.hp_prefill_us_per_token + req.output_tokens * cfg.hp_decode_us_per_token


def preemption_delay_us(cfg: WorkloadConfig, state: WorkloadState) -> float:
    if state.lp_backlog_work_us <= 0.0:
        return 0.0
    # Split-kernel preemption waits for the currently issued LP split to finish.
    return min(cfg.split_tick_us, state.lp_backlog_work_us) * 0.5


def run_workload(trace_path: Path, out_path: Path, cfg: WorkloadConfig) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = WorkloadState()

    with out_path.open("w", encoding="utf-8") as out:
        for req in iter_requests(trace_path):
            gap_us = max(0, req.arrival_us - state.last_arrival_us)
            harvest_lp_bubble(out, cfg, state, gap_us)
            state.last_arrival_us = req.arrival_us

            if req.priority == "low":
                tokens = float(req.input_tokens + req.output_tokens)
                state.lp_backlog_tokens += tokens
                state.lp_backlog_work_us += tokens * cfg.lp_us_per_token
                continue

            delay_us = preemption_delay_us(cfg, state)
            if delay_us > 0.0:
                emit(out, {"event": "preemption", "delay_us": delay_us})
            latency_us = hp_service_time_us(req, cfg) + delay_us
            emit(out, {"event": "hp_request", "latency_us": latency_us, "slo_us": float(req.slo_us)})

        harvest_lp_bubble(out, cfg, state, cfg.tail_drain_us)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="request trace JSONL")
    parser.add_argument("output", type=Path, help="evaluation event JSONL")
    parser.add_argument("--hp-base-us", type=float, default=WorkloadConfig.hp_base_us)
    parser.add_argument("--hp-prefill-us-per-token", type=float, default=WorkloadConfig.hp_prefill_us_per_token)
    parser.add_argument("--hp-decode-us-per-token", type=float, default=WorkloadConfig.hp_decode_us_per_token)
    parser.add_argument("--lp-us-per-token", type=float, default=WorkloadConfig.lp_us_per_token)
    parser.add_argument("--split-tick-us", type=float, default=WorkloadConfig.split_tick_us)
    parser.add_argument("--small-bubble-min-us", type=float, default=WorkloadConfig.small_bubble_min_us)
    parser.add_argument("--large-bubble-min-us", type=float, default=WorkloadConfig.large_bubble_min_us)
    parser.add_argument("--harvest-efficiency", type=float, default=WorkloadConfig.harvest_efficiency)
    parser.add_argument("--tail-drain-us", type=float, default=WorkloadConfig.tail_drain_us)
    args = parser.parse_args()

    cfg = WorkloadConfig(
        hp_base_us=args.hp_base_us,
        hp_prefill_us_per_token=args.hp_prefill_us_per_token,
        hp_decode_us_per_token=args.hp_decode_us_per_token,
        lp_us_per_token=args.lp_us_per_token,
        split_tick_us=args.split_tick_us,
        small_bubble_min_us=args.small_bubble_min_us,
        large_bubble_min_us=args.large_bubble_min_us,
        harvest_efficiency=args.harvest_efficiency,
        tail_drain_us=args.tail_drain_us,
    )
    run_workload(args.trace, args.output, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
