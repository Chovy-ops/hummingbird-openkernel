#!/usr/bin/env python3
"""Summarize Hummingbird JSONL evaluation logs.

Expected event schema is intentionally small and stable:
  {"event":"hp_request","latency_us":1234,"slo_us":2000}
  {"event":"lp_progress","items":32,"duration_us":10000}
  {"event":"preemption","delay_us":139}
  {"event":"bubble","kind":"small","duration_us":800,"harvested_us":640}
  {"event":"gpu_sample","util_gpu_pct":87,"memory_used_mb":2048}

Data flow: JSONL event stream -> aggregate metrics for paper-style reporting.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Metrics:
    hp_requests: int = 0
    hp_slo_hits: int = 0
    hp_latency_us: list[float] = field(default_factory=list)
    hp_latency_us_by_task: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    lp_items: float = 0.0
    lp_duration_us: float = 0.0
    lp_items_by_task: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    lp_duration_us_by_task: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    preemption_delay_us: list[float] = field(default_factory=list)
    bubble_count: int = 0
    bubble_duration_us: float = 0.0
    bubble_harvested_us: float = 0.0
    gpu_sample_count: int = 0
    gpu_util_pct: list[float] = field(default_factory=list)
    gpu_mem_util_pct: list[float] = field(default_factory=list)
    gpu_memory_used_mb: list[float] = field(default_factory=list)
    gpu_power_w: list[float] = field(default_factory=list)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(math.ceil(q * len(ordered))) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return ordered[idx]


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def iter_events(paths: Iterable[Path]) -> Iterator[dict]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSONL event") from exc


def summarize(events: Iterable[dict]) -> dict[str, object]:
    m = Metrics()
    for event in events:
        kind = event.get("event")
        if kind == "hp_request":
            latency = float(event["latency_us"])
            slo = float(event["slo_us"])
            task = str(event.get("task", "unknown"))
            m.hp_requests += 1
            m.hp_slo_hits += int(latency <= slo)
            m.hp_latency_us.append(latency)
            m.hp_latency_us_by_task[task].append(latency)
        elif kind == "lp_progress":
            task = str(event.get("task", "unknown"))
            items = float(event.get("items", 0.0))
            duration_us = float(event.get("duration_us", 0.0))
            m.lp_items += items
            m.lp_duration_us += duration_us
            m.lp_items_by_task[task] += items
            m.lp_duration_us_by_task[task] += duration_us
        elif kind == "preemption":
            m.preemption_delay_us.append(float(event["delay_us"]))
        elif kind == "bubble":
            m.bubble_count += 1
            m.bubble_duration_us += float(event.get("duration_us", 0.0))
            m.bubble_harvested_us += float(event.get("harvested_us", 0.0))
        elif kind == "gpu_sample":
            m.gpu_sample_count += 1
            _append_optional_float(m.gpu_util_pct, event.get("util_gpu_pct"))
            _append_optional_float(m.gpu_mem_util_pct, event.get("util_mem_pct"))
            _append_optional_float(m.gpu_memory_used_mb, event.get("memory_used_mb"))
            _append_optional_float(m.gpu_power_w, event.get("power_w"))

    return {
        "hp_requests": float(m.hp_requests),
        "hp_slo_attainment": (m.hp_slo_hits / m.hp_requests) if m.hp_requests else 0.0,
        "hp_p50_latency_us": percentile(m.hp_latency_us, 0.50),
        "hp_p95_latency_us": percentile(m.hp_latency_us, 0.95),
        "hp_p99_latency_us": percentile(m.hp_latency_us, 0.99),
        "hp_avg_latency_us": average(m.hp_latency_us),
        "hp_p99_latency_us_by_task": {
            task: percentile(values, 0.99) for task, values in sorted(m.hp_latency_us_by_task.items())
        },
        "lp_throughput_items_per_s": (m.lp_items * 1_000_000.0 / m.lp_duration_us) if m.lp_duration_us else 0.0,
        "lp_throughput_items_per_s_by_task": {
            task: (m.lp_items_by_task[task] * 1_000_000.0 / duration_us) if duration_us else 0.0
            for task, duration_us in sorted(m.lp_duration_us_by_task.items())
        },
        "lp_items_total": m.lp_items,
        "lp_duration_total_us": m.lp_duration_us,
        "preemption_count": float(len(m.preemption_delay_us)),
        "preemption_avg_delay_us": average(m.preemption_delay_us),
        "preemption_p95_delay_us": percentile(m.preemption_delay_us, 0.95),
        "preemption_p99_delay_us": percentile(m.preemption_delay_us, 0.99),
        "bubble_count": float(m.bubble_count),
        "bubble_duration_total_us": m.bubble_duration_us,
        "bubble_harvested_total_us": m.bubble_harvested_us,
        "bubble_harvest_ratio": (m.bubble_harvested_us / m.bubble_duration_us) if m.bubble_duration_us else 0.0,
        "gpu_sample_count": float(m.gpu_sample_count),
        "gpu_util_avg_pct": average(m.gpu_util_pct),
        "gpu_util_max_pct": max(m.gpu_util_pct) if m.gpu_util_pct else 0.0,
        "gpu_mem_util_avg_pct": average(m.gpu_mem_util_pct),
        "gpu_memory_used_max_mb": max(m.gpu_memory_used_mb) if m.gpu_memory_used_mb else 0.0,
        "power_avg_w": average(m.gpu_power_w),
    }


def _append_optional_float(target: list[float], value: object) -> None:
    if value is None:
        return
    try:
        target.append(float(value))
    except (TypeError, ValueError):
        return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="JSONL log files")
    parser.add_argument("--check", action="store_true", help="assert the fixture-style summary is sane")
    args = parser.parse_args()

    summary = summarize(iter_events(args.logs))
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.check:
        assert float(summary["hp_requests"]) > 0
        assert 0.0 <= float(summary["hp_slo_attainment"]) <= 1.0
        assert float(summary["hp_p99_latency_us"]) > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
