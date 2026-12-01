"""FPS-paced source wrapper for realtime file playback in the Live web page (P8)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

from leafbot.core.types import Frame


class PacedSourceWrapper:
    """Wraps a file-backed `FrameSource` (`video:` or `replay:`) to yield frames at native FPS.

    Without pacing, `Pipeline` in `realtime` mode reads frames from disk as fast as OpenCV can
    decode them, overflowing the size-1 capture queue and dropping almost every frame. Wrapping
    the source inside `leafbot.web.services` keeps `leafbot.core.pipeline` untouched while
    delivering smooth playback on the Live page.
    """

    def __init__(
        self,
        source: Any,
        *,
        stop_event: threading.Event | None = None,
        fallback_fps: float = 10.0,
        loop: bool = False,
        speed_multiplier: float = 1.0,
    ) -> None:
        self._source = source
        self.name: str = getattr(source, "name", "paced")
        self._stop_event = stop_event
        self._fallback_fps = max(0.1, float(fallback_fps))
        self._loop = bool(loop)
        self._speed = max(0.05, float(speed_multiplier))

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`; return True if stopped early."""
        if seconds <= 0.0:
            return bool(self._stop_event and self._stop_event.is_set())
        if self._stop_event is not None:
            return self._stop_event.wait(timeout=seconds)
        time.sleep(seconds)
        return False

    def __iter__(self) -> Iterator[Frame]:
        while True:
            start_wall = time.monotonic()
            first_ts: float | None = None
            yielded_any = False

            for idx, frame in enumerate(self._source):
                if self._stop_event is not None and self._stop_event.is_set():
                    return
                yielded_any = True

                fps = float(frame.meta.get("fps") or getattr(self._source, "fps", 0.0) or 0.0)
                if fps <= 0.0:
                    fps = self._fallback_fps

                if first_ts is None:
                    first_ts = float(frame.timestamp)
                    target_offset = 0.0
                else:
                    ts_delta = float(frame.timestamp) - first_ts
                    if ts_delta > 0.0:
                        target_offset = ts_delta / self._speed
                    else:
                        target_offset = (idx / fps) / self._speed

                wait_s = (start_wall + target_offset) - time.monotonic()
                if wait_s > 0.0 and self._sleep_interruptible(wait_s):
                    return

                yield frame

            if not self._loop or not yielded_any:
                return
            if self._stop_event is not None and self._stop_event.is_set():
                return

    def close(self) -> None:
        """Forward cleanup to the wrapped source."""
        if hasattr(self._source, "close"):
            self._source.close()
