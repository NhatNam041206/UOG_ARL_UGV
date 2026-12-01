"""Frame pacing for file-backed sources: yield each frame at its own timestamp (P6b)."""

from __future__ import annotations

import time


class FramePacer:
    """Sleeps so that frame k is released at `(timestamp_k - timestamp_0) / speed` seconds.

    The first frame is released immediately. Time is measured with `time.monotonic()` from the
    first call, so processing time does not accumulate drift across frames.
    """

    def __init__(self, speed: float = 1.0) -> None:
        if speed <= 0.0:
            raise ValueError("pace_speed must be greater than 0.")
        self._speed = float(speed)
        self._start_wall: float | None = None
        self._start_ts: float = 0.0

    def wait_until(self, timestamp: float) -> None:
        """Block until the frame with `timestamp` is due."""
        if self._start_wall is None:
            self._start_wall = time.monotonic()
            self._start_ts = float(timestamp)
            return
        due = self._start_wall + (float(timestamp) - self._start_ts) / self._speed
        delay = due - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)
