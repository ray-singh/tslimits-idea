"""Latency profiling harness per README §6.

Must be run on a dedicated, non-shared GPU (RunPod/Vast.ai) — Kaggle/Colab
are shared/virtualized and add jitter that isn't representative of the
sub-millisecond claims this study is making. This module doesn't enforce
that; it's a protocol note for whoever runs `scripts/run_latency_profile.py`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch


@dataclass
class LatencyStats:
    n_samples: int
    median_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    raw_ms: list[float] = field(repr=False, default_factory=list)

    def to_dict(self) -> dict[str, float]:
        return {
            "n_samples": self.n_samples,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "mean_ms": self.mean_ms,
        }


def profile_latency(
    predict_fn: Callable[[], None],
    warmup_passes: int = 100,
    timed_passes: int = 1000,
    device: str = "cuda",
) -> LatencyStats:
    """Time `predict_fn` (a zero-arg closure doing one batch=1 forward pass).

    Synchronizes CUDA around each timed call so GPU work is actually included,
    not just kernel-launch overhead.
    """
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()

    for _ in range(warmup_passes):
        predict_fn()
    if is_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(timed_passes):
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        predict_fn()
        if is_cuda:
            torch.cuda.synchronize()
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    arr = np.array(times_ms)
    return LatencyStats(
        n_samples=timed_passes,
        median_ms=float(np.median(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        mean_ms=float(np.mean(arr)),
        raw_ms=times_ms,
    )
