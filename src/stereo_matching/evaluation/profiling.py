"""Latency and memory profiling."""

from __future__ import annotations

import statistics
import time
from typing import Optional, Union

import torch


def profile_latency(
    model: Union[str, torch.nn.Module],
    input_height: int = 384,
    input_width: int = 640,
    batch_size: int = 1,
    num_warmup: int = 5,
    num_runs: int = 20,
    device: Optional[str] = None,
    half: bool = False,
) -> dict:
    """Time the forward pass of a stereo model on random image pairs.

    Args:
        model: Variant ID or a loaded model. A loaded model is moved to
            ``device`` (and halved, with ``half=True``) in place.
        input_height, input_width: Size of each view.
        batch_size: Pairs per forward pass.
        num_warmup: Untimed passes before measuring.
        num_runs: Timed passes.
        device: Device string; auto-detected if None.
        half: Run in FP16.

    Returns:
        ``mean_ms``, ``std_ms``, ``min_ms``, ``max_ms``, ``p50_ms``, ``p95_ms``,
        ``fps``, ``memory_mb`` (CUDA only, else None), ``model_id``, ``device``
        and ``input_shape``.
    """
    from ..modeling_utils import _auto_detect_device
    from ..models.auto import AutoStereoModel

    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}")
    device = device or _auto_detect_device()
    model_id = model if isinstance(model, str) else None
    module: torch.nn.Module = (
        AutoStereoModel.from_pretrained(model, device=device)
        if isinstance(model, str)
        else model
    )
    module = module.to(device).eval()
    if half:
        module = module.half()

    shape = (batch_size, 3, input_height, input_width)
    dtype = torch.float16 if half else torch.float32
    left = torch.randn(shape, dtype=dtype, device=device)
    right = torch.randn(shape, dtype=dtype, device=device)
    is_cuda = device.startswith("cuda")

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(num_warmup):
            module(left, right)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        latencies = []
        for _ in range(num_runs):
            _sync()
            start = time.perf_counter()
            module(left, right)
            _sync()
            latencies.append((time.perf_counter() - start) * 1000.0)

    ordered = sorted(latencies)

    def _percentile(p: float) -> float:
        return ordered[min(int(len(ordered) * p / 100), len(ordered) - 1)]

    mean_ms = statistics.mean(latencies)
    return {
        "mean_ms": mean_ms,
        "std_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "p50_ms": _percentile(50),
        "p95_ms": _percentile(95),
        "fps": batch_size * 1000.0 / mean_ms,
        "memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2
        if is_cuda
        else None,
        "model_id": model_id,
        "device": device,
        "input_shape": shape,
    }
