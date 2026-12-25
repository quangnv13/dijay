"""Root pytest configuration: keep parallel test runs responsive (~60% CPU cap)."""

from __future__ import annotations

import math
import os

# Prevent BLAS/OpenMP libraries inside each xdist worker from oversubscribing all CPU cores.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")


def pytest_xdist_auto_num_workers(config: object) -> int:
    """Cap `-n auto` workers to ~60% of logical CPUs (override via DIJAY_PYTEST_CPU_RATIO)."""
    cpu_count = os.cpu_count() or 1
    raw = os.environ.get("DIJAY_PYTEST_CPU_RATIO", "0.6").strip()
    try:
        ratio = float(raw)
    except ValueError:
        ratio = 0.6
    ratio = max(0.1, min(1.0, ratio))
    return max(1, math.floor(cpu_count * ratio))
