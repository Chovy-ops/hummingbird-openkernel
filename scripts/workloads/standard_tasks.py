#!/usr/bin/env python3
"""Standard benchmark tasks required by the Hummingbird contest workload suite.

The first-class path uses real PyTorch / torchvision backends when available.
A deterministic synthetic fallback is preserved for smoke tests and bare
systems unless the config explicitly requires torch CUDA.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol


try:
    import torch
except Exception:  # pragma: no cover - depends on host environment
    torch = None  # type: ignore[assignment]

try:
    from torchvision import models
except Exception:  # pragma: no cover - depends on host environment
    models = None  # type: ignore[assignment]


class BackendConfigurationError(RuntimeError):
    """Raised when the requested backend cannot be satisfied."""


@dataclass(frozen=True)
class TaskEnvironment:
    requested_device: str
    resolved_device: str
    require_torch_cuda: bool
    cuda_available: bool


@dataclass(frozen=True)
class TaskResult:
    duration_us: float
    wall_time_us: float
    gpu_time_us: float | None
    items: float
    task: str
    workload_type: str
    backend: str
    device: str
    cuda_available: bool
    batch_size: int


class StandardTask(Protocol):
    name: str
    workload_type: str
    priority: str
    concurrency: int

    def run_once(self) -> TaskResult:
        ...


@dataclass(frozen=True)
class TaskSpec:
    name: str
    workload_type: str
    priority: str
    concurrency: int = 1
    batch_size: int = 1
    seq_len: int = 128
    input_size: int = 224
    num_classes: int = 1000
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    synthetic_iters: int = 256
    slo_us: float | None = None
    micro_batch_size: int | None = None
    grad_accum_steps: int = 1


def torch_available() -> bool:
    return torch is not None


def torchvision_available() -> bool:
    return torch is not None and models is not None


def detect_cuda_available() -> bool:
    return torch is not None and bool(torch.cuda.is_available())


def build_task_environment(requested_device: str, require_torch_cuda: bool) -> TaskEnvironment:
    requested = requested_device.lower().strip()
    if requested not in {"auto", "cpu", "cuda"}:
        raise BackendConfigurationError(f"unsupported device setting: {requested_device}")

    has_torch = torch is not None
    cuda_available = detect_cuda_available()

    if require_torch_cuda:
        if torch is None:
            raise BackendConfigurationError("require_torch_cuda=true but importing torch failed")
        if requested == "cpu":
            raise BackendConfigurationError("require_torch_cuda=true is incompatible with device=cpu")
        if not cuda_available:
            raise BackendConfigurationError("require_torch_cuda=true but torch.cuda.is_available() is false")
        resolved = "cuda"
    elif requested == "auto":
        if cuda_available:
            resolved = "cuda"
        elif has_torch:
            resolved = "cpu"
        else:
            resolved = "synthetic"
    elif requested == "cuda":
        if cuda_available:
            resolved = "cuda"
        elif has_torch:
            resolved = "cpu"
        else:
            resolved = "synthetic"
    else:
        resolved = "cpu" if has_torch else "synthetic"

    return TaskEnvironment(
        requested_device=requested,
        resolved_device=resolved,
        require_torch_cuda=require_torch_cuda,
        cuda_available=cuda_available,
    )


def _require_torchvision_if_needed(env: TaskEnvironment, workload_type: str) -> None:
    if env.require_torch_cuda and not torchvision_available():
        raise BackendConfigurationError(
            f"require_torch_cuda=true but torchvision is unavailable for workload {workload_type}"
        )


def synchronize_if_needed(device: str) -> None:
    if torch is not None and device == "cuda":
        torch.cuda.synchronize()


class BaseTask:
    def __init__(self, spec: TaskSpec, env: TaskEnvironment) -> None:
        self.spec = spec
        self.name = spec.name
        self.workload_type = spec.workload_type
        self.priority = spec.priority
        self.concurrency = max(1, spec.concurrency)
        self.device = env.resolved_device
        self.cuda_available = env.cuda_available
        self.require_torch_cuda = env.require_torch_cuda
        self.backend = "synthetic"

    def run_once(self) -> TaskResult:
        wall_time_us, gpu_time_us = self._measure_run()
        return TaskResult(
            duration_us=wall_time_us,
            wall_time_us=wall_time_us,
            gpu_time_us=gpu_time_us,
            items=float(self.items_per_run()),
            task=self.name,
            workload_type=self.workload_type,
            backend=self.backend,
            device=self.device,
            cuda_available=self.cuda_available,
            batch_size=self.spec.batch_size,
        )

    def _measure_run(self) -> tuple[float, float | None]:
        if self.device == "cuda":
            if torch is None:
                raise BackendConfigurationError("device resolved to cuda but torch is unavailable")
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            synchronize_if_needed(self.device)
            start_wall_ns = time.perf_counter_ns()
            start_event.record()
            self._run_impl()
            end_event.record()
            synchronize_if_needed(self.device)
            wall_time_us = (time.perf_counter_ns() - start_wall_ns) / 1000.0
            gpu_time_us = float(start_event.elapsed_time(end_event)) * 1000.0
            return wall_time_us, gpu_time_us

        start_wall_ns = time.perf_counter_ns()
        self._run_impl()
        wall_time_us = (time.perf_counter_ns() - start_wall_ns) / 1000.0
        return wall_time_us, None

    def items_per_run(self) -> int:
        return max(1, self.spec.batch_size)

    def _run_impl(self) -> None:
        raise NotImplementedError


def synthetic_work(units: int, iters: int) -> None:
    # Data flow: task shape (units, iters) -> deterministic CPU work duration.
    acc = 0.0
    span = max(1, min(units, 4096))
    rounds = max(1, iters)
    for r in range(rounds):
        x = (r + 1) * 0.0001
        for i in range(span):
            acc += math.sin(x + i * 0.00001) * math.cos(x)
    if acc == float("inf"):
        raise RuntimeError("unreachable synthetic accumulator overflow")


class ResNet50InferenceTask(BaseTask):
    def __init__(self, spec: TaskSpec, env: TaskEnvironment) -> None:
        super().__init__(spec, env)
        self.model: Any | None = None
        self.inputs: Any | None = None
        if self.device != "synthetic":
            _require_torchvision_if_needed(env, spec.workload_type)
        if torchvision_available() and torch is not None and self.device in {"cpu", "cuda"}:
            backend_prefix = "torchvision"
            self.backend = f"{backend_prefix}_{self.device}"
            self.model = models.resnet50(weights=None).to(self.device).eval()
            self.inputs = torch.randn(spec.batch_size, 3, spec.input_size, spec.input_size, device=self.device)

    def _run_impl(self) -> None:
        if self.model is None or self.inputs is None or torch is None:
            synthetic_work(self.spec.batch_size * self.spec.input_size, self.spec.synthetic_iters)
            return
        with torch.no_grad():
            _ = self.model(self.inputs)


class TransformerInferenceTask(BaseTask):
    def __init__(self, spec: TaskSpec, env: TaskEnvironment) -> None:
        super().__init__(spec, env)
        self.model: Any | None = None
        self.inputs: Any | None = None
        if self.require_torch_cuda and torch is None:
            raise BackendConfigurationError("require_torch_cuda=true but importing torch failed")
        if torch_available() and self.device in {"cpu", "cuda"}:
            self.backend = f"torch_{self.device}"
            layer = torch.nn.TransformerEncoderLayer(
                d_model=spec.d_model,
                nhead=spec.num_heads,
                batch_first=True,
                dim_feedforward=spec.d_model * 4,
            )
            self.model = torch.nn.TransformerEncoder(layer, num_layers=spec.num_layers).to(self.device).eval()
            self.inputs = torch.randn(spec.batch_size, spec.seq_len, spec.d_model, device=self.device)

    def items_per_run(self) -> int:
        return max(1, self.spec.batch_size * self.spec.seq_len)

    def _run_impl(self) -> None:
        if self.model is None or self.inputs is None or torch is None:
            synthetic_work(self.spec.batch_size * self.spec.seq_len * self.spec.d_model, self.spec.synthetic_iters)
            return
        with torch.no_grad():
            _ = self.model(self.inputs)


class MobileNetV2TrainingTask(BaseTask):
    def __init__(self, spec: TaskSpec, env: TaskEnvironment) -> None:
        super().__init__(spec, env)
        self.model: Any | None = None
        self.inputs: Any | None = None
        self.targets: Any | None = None
        self.optim: Any | None = None
        self.micro_batch_size = max(1, spec.micro_batch_size or spec.batch_size)
        self.grad_accum_steps = max(1, spec.grad_accum_steps)
        if math.ceil(spec.batch_size / self.micro_batch_size) > self.grad_accum_steps:
            raise ValueError(
                f"task {spec.name}: batch_size={spec.batch_size} requires more than "
                f"grad_accum_steps={self.grad_accum_steps} with micro_batch_size={self.micro_batch_size}"
            )
        if self.device != "synthetic":
            _require_torchvision_if_needed(env, spec.workload_type)
        if torchvision_available() and torch is not None and self.device in {"cpu", "cuda"}:
            self.backend = f"torchvision_{self.device}"
            self.model = models.mobilenet_v2(weights=None).to(self.device).train()
            self.inputs = torch.randn(spec.batch_size, 3, spec.input_size, spec.input_size, device=self.device)
            self.targets = torch.randint(0, spec.num_classes, (spec.batch_size,), device=self.device)
            self.optim = torch.optim.SGD(self.model.parameters(), lr=0.001)

    def _run_impl(self) -> None:
        if self.model is None or self.inputs is None or self.targets is None or self.optim is None or torch is None:
            synthetic_work(self.spec.batch_size * self.spec.input_size, self.spec.synthetic_iters * 2)
            return

        self.optim.zero_grad(set_to_none=True)
        chunks = []
        for start in range(0, self.spec.batch_size, self.micro_batch_size):
            end = min(self.spec.batch_size, start + self.micro_batch_size)
            chunks.append((start, end))
        scale = float(max(1, len(chunks)))
        for start, end in chunks:
            logits = self.model(self.inputs[start:end])
            loss = torch.nn.functional.cross_entropy(logits, self.targets[start:end]) / scale
            loss.backward()
        self.optim.step()


def task_spec_from_config(row: dict[str, Any]) -> TaskSpec:
    task_type = str(row["type"])
    batch_size = int(row.get("batch_size", 1))
    return TaskSpec(
        name=str(row.get("name", task_type)),
        workload_type=task_type,
        priority=str(row.get("priority", "high")),
        concurrency=int(row.get("concurrency", 1)),
        batch_size=batch_size,
        seq_len=int(row.get("seq_len", 128)),
        input_size=int(row.get("input_size", 224)),
        num_classes=int(row.get("num_classes", 1000)),
        d_model=int(row.get("d_model", 128)),
        num_heads=int(row.get("num_heads", 4)),
        num_layers=int(row.get("num_layers", 2)),
        synthetic_iters=int(row.get("synthetic_iters", 256)),
        slo_us=float(row["slo_us"]) if "slo_us" in row else None,
        micro_batch_size=int(row.get("micro_batch_size", batch_size)),
        grad_accum_steps=int(row.get("grad_accum_steps", 1)),
    )


def create_task(row: dict[str, Any], env: TaskEnvironment) -> BaseTask:
    spec = task_spec_from_config(row)
    if spec.priority not in {"high", "low"}:
        raise ValueError(f"task {spec.name}: priority must be high or low")
    if spec.concurrency <= 0:
        raise ValueError(f"task {spec.name}: concurrency must be positive")
    if spec.workload_type == "resnet50_inference":
        return ResNet50InferenceTask(spec, env)
    if spec.workload_type == "transformer_inference":
        return TransformerInferenceTask(spec, env)
    if spec.workload_type == "mobilenetv2_training":
        return MobileNetV2TrainingTask(spec, env)
    raise ValueError(f"unsupported workload type: {spec.workload_type}")
