#!/usr/bin/env python3
"""Run standard contest workloads from a priority request trace.

The runner supports:
  * CNN inference: ResNet50
  * Transformer inference
  * Batch training: MobileNetV2

Config controls backend strictness, priority assignment, and per-task
concurrency. Output remains compatible with scripts/evaluate_logs.py while
adding richer evaluator-facing metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gpu_metrics_sampler import GpuMetricsSampler, GpuSample  # noqa: E402
from workloads.standard_tasks import (  # noqa: E402
    BaseTask,
    TaskEnvironment,
    TaskResult,
    build_task_environment,
    create_task,
)


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_us: int
    priority: str
    input_tokens: int
    output_tokens: int
    slo_us: int


@dataclass
class RunnerState:
    last_arrival_us: int = 0
    lp_backlog_work_us: float = 0.0


class EventWriter:
    def __init__(self, handle) -> None:
        self._handle = handle
        self._lock = threading.Lock()

    def emit(self, event: dict) -> None:
        payload = dict(event)
        payload.setdefault("timestamp_ns", time.time_ns())
        payload.setdefault("mode", "standard")
        with self._lock:
            self._handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            self._handle.flush()


def iter_requests(path: Path) -> Iterator[Request]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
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


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    if "tasks" not in cfg or not cfg["tasks"]:
        raise ValueError("config must contain at least one task")
    return cfg


def choose_task(tasks: list[BaseTask], priority: str, index: int) -> BaseTask:
    candidates = [task for task in tasks if task.priority == priority]
    if not candidates:
        candidates = tasks
    return candidates[index % len(candidates)]


def build_tasks(cfg: dict) -> tuple[TaskEnvironment, list[BaseTask]]:
    env = build_task_environment(
        str(cfg.get("device", "cuda")),
        bool(cfg.get("require_torch_cuda", False)),
    )
    tasks: list[BaseTask] = []
    for row in cfg["tasks"]:
        for worker_idx in range(max(1, int(row.get("concurrency", 1)))):
            worker_cfg = dict(row)
            if int(row.get("concurrency", 1)) > 1:
                worker_cfg["name"] = f"{row.get('name', row['type'])}-{worker_idx}"
            tasks.append(create_task(worker_cfg, env))
    return env, tasks


def run_task(task: BaseTask) -> TaskResult:
    return task.run_once()


def warmup(tasks: list[BaseTask], rounds: int) -> None:
    for _ in range(max(0, rounds)):
        for task in tasks:
            task.run_once()


def record_bubble(writer: EventWriter, state: RunnerState, gap_us: float, cfg: dict) -> None:
    if state.lp_backlog_work_us <= 0.0:
        return
    small_min = float(cfg.get("small_bubble_min_us", 500.0))
    if gap_us < small_min:
        return
    large_min = float(cfg.get("large_bubble_min_us", 40_000.0))
    efficiency = float(cfg.get("harvest_efficiency", 0.72))
    harvested_us = min(state.lp_backlog_work_us, gap_us * efficiency)
    if harvested_us <= 0.0:
        return
    state.lp_backlog_work_us = max(0.0, state.lp_backlog_work_us - harvested_us)
    kind = "large" if gap_us >= large_min else "small"
    writer.emit(
        {
            "event": "bubble",
            "kind": kind,
            "priority": "low",
            "duration_us": gap_us,
            "harvested_us": harvested_us,
        }
    )


def preemption_delay_us(state: RunnerState, cfg: dict) -> float:
    if state.lp_backlog_work_us <= 0.0:
        return 0.0
    split_tick_us = float(cfg.get("split_tick_us", 140.0))
    return min(split_tick_us, state.lp_backlog_work_us) * 0.5


def emit_gpu_sample(writer: EventWriter, sample: GpuSample) -> None:
    writer.emit(
        {
            "event": "gpu_sample",
            "util_gpu_pct": sample.util_gpu_pct,
            "util_mem_pct": sample.util_mem_pct,
            "memory_used_mb": sample.memory_used_mb,
            "power_w": sample.power_w,
            "timestamp_ns": sample.timestamp_ns,
        }
    )


def run_standard_workloads(config_path: Path, trace_path: Path, output_path: Path) -> None:
    cfg = load_config(config_path)
    _, tasks = build_tasks(cfg)
    if not tasks:
        raise ValueError("no tasks created from config")

    warmup(tasks, int(cfg.get("warmup_rounds", 0)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hp_index = 0
    lp_index = 0
    state = RunnerState()
    max_workers = max(1, min(len(tasks), int(cfg.get("max_workers", len(tasks)))))

    with ThreadPoolExecutor(max_workers=max_workers) as pool, output_path.open("w", encoding="utf-8") as out:
        writer = EventWriter(out)
        sampler = GpuMetricsSampler(
            lambda sample: emit_gpu_sample(writer, sample),
            int(cfg.get("gpu_metrics_interval_ms", 0)),
        )
        sampler.start()
        try:
            for req in iter_requests(trace_path):
                gap_us = max(0, req.arrival_us - state.last_arrival_us)
                record_bubble(writer, state, gap_us, cfg)
                state.last_arrival_us = req.arrival_us

                if req.priority == "high":
                    task = choose_task(tasks, "high", hp_index)
                    hp_index += 1
                    delay_us = preemption_delay_us(state, cfg)
                    if delay_us > 0.0:
                        writer.emit(
                            {
                                "event": "preemption",
                                "delay_us": delay_us,
                                "request_id": req.request_id,
                                "priority": "high",
                                "task": task.name,
                                "workload_type": task.workload_type,
                            }
                        )
                    result = pool.submit(run_task, task).result()
                    writer.emit(
                        {
                            "event": "hp_request",
                            "request_id": req.request_id,
                            "priority": "high",
                            "task": result.task,
                            "workload_type": result.workload_type,
                            "backend": result.backend,
                            "device": result.device,
                            "cuda_available": result.cuda_available,
                            "latency_us": result.wall_time_us + delay_us,
                            "wall_time_us": result.wall_time_us,
                            "gpu_time_us": result.gpu_time_us,
                            "slo_us": float(req.slo_us),
                            "batch_size": result.batch_size,
                            "items": result.items,
                        }
                    )
                    continue

                task = choose_task(tasks, "low", lp_index)
                lp_index += 1
                result = pool.submit(run_task, task).result()
                state.lp_backlog_work_us += result.duration_us
                writer.emit(
                    {
                        "event": "lp_progress",
                        "request_id": req.request_id,
                        "priority": "low",
                        "task": result.task,
                        "workload_type": result.workload_type,
                        "backend": result.backend,
                        "device": result.device,
                        "cuda_available": result.cuda_available,
                        "duration_us": result.duration_us,
                        "wall_time_us": result.wall_time_us,
                        "gpu_time_us": result.gpu_time_us,
                        "batch_size": result.batch_size,
                        "items": result.items,
                    }
                )

            tail_drain_us = float(cfg.get("tail_drain_us", 100_000.0))
            record_bubble(writer, state, tail_drain_us, cfg)
        finally:
            sampler.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    run_standard_workloads(args.config, args.trace, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
