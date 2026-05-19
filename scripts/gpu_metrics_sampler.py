#!/usr/bin/env python3
"""Lightweight GPU metrics sampling for standard Hummingbird workload runs."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class GpuSample:
    timestamp_ns: int
    util_gpu_pct: float | None
    util_mem_pct: float | None
    memory_used_mb: float | None
    power_w: float | None


class GpuMetricsSampler:
    def __init__(self, emit_sample: Callable[[GpuSample], None], interval_ms: int = 0) -> None:
        self._emit_sample = emit_sample
        self._interval_ms = max(0, int(interval_ms))
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._warned = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.sample_once()
        if not self.available() or self._interval_ms <= 0:
            return
        self._thread = threading.Thread(target=self._run_loop, name="hb-gpu-metrics", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.sample_once()

    def available(self) -> bool:
        return self._nvidia_smi is not None

    def sample_once(self) -> None:
        sample = self._query_once()
        if sample is not None:
            self._emit_sample(sample)

    def _run_loop(self) -> None:
        while not self._stop.wait(self._interval_ms / 1000.0):
            self.sample_once()

    def _warn_once(self, message: str) -> None:
        if self._warned:
            return
        self._warned = True
        print(f"warning: {message}", file=sys.stderr)

    def _query_once(self) -> GpuSample | None:
        if not self._nvidia_smi:
            self._warn_once("nvidia-smi not found; GPU metrics sampling disabled")
            return None

        try:
            result = subprocess.run(
                [
                    self._nvidia_smi,
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            self._warn_once(f"failed to query nvidia-smi; GPU metrics sampling disabled ({exc})")
            self._nvidia_smi = None
            return None

        line = next((row.strip() for row in result.stdout.splitlines() if row.strip()), "")
        if not line:
            return GpuSample(time.time_ns(), None, None, None, None)

        values = [part.strip() for part in line.split(",")]
        while len(values) < 4:
            values.append("")
        return GpuSample(
            timestamp_ns=time.time_ns(),
            util_gpu_pct=_parse_float(values[0]),
            util_mem_pct=_parse_float(values[1]),
            memory_used_mb=_parse_float(values[2]),
            power_w=_parse_float(values[3]),
        )


def _parse_float(value: str) -> float | None:
    text = value.strip()
    if not text or text.lower() in {"n/a", "[not supported]"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None
