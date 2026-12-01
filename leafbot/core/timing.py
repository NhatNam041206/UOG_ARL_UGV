"""Per-stage latency and frame timing helpers."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def time_stage(timings_ms: dict[str, float], stage_name: str) -> Iterator[None]:
    """Measure elapsed wall time in milliseconds and store it under `stage_name`."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms[stage_name] = round(elapsed_ms, 4)
