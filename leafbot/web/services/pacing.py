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
        unpaced: bool = False,
    ) -> None:
        self._source = source
        self.name: str = getattr(source, "name", "paced")
        self._stop_event = stop_event
        self._fallback_fps = max(0.1, float(fallback_fps))
        self._loop = bool(loop)
        self._speed = max(0.05, float(speed_multiplier))
        self._unpaced = bool(unpaced)
        self._pause_cond = threading.Condition()
        self._paused = False
        self._step_credits = 0
        self._reset_clock = False

    @property
    def paused(self) -> bool:
        with self._pause_cond:
            return self._paused

    def pause(self) -> None:
        """Pause playback before the next frame is yielded."""
        with self._pause_cond:
            self._paused = True
            self._pause_cond.notify_all()

    def resume(self) -> None:
        """Resume playback cleanly without jumping forward in wall-clock time."""
        with self._pause_cond:
            self._paused = False
            self._reset_clock = True
            self._pause_cond.notify_all()

    def step(self, count: int = 1) -> None:
        """Stay paused and allow exactly `count` frame(s) to advance immediately."""
        with self._pause_cond:
            self._paused = True
            self._step_credits += max(1, int(count))
            self._pause_cond.notify_all()

    def wake(self) -> None:
        """Wake a paused iterator (called on session stop)."""
        with self._pause_cond:
            self._pause_cond.notify_all()

    def _wait_if_paused(self) -> tuple[bool, bool]:
        """Block while paused unless a step credit is available or stop is set.

        Returns `(stopped, stepped)`.
        """
        with self._pause_cond:
            while self._paused and self._step_credits <= 0:
                if self._stop_event is not None and self._stop_event.is_set():
                    return True, False
                self._pause_cond.wait(timeout=0.05)
            if self._stop_event is not None and self._stop_event.is_set():
                return True, False
            if self._step_credits > 0:
                self._step_credits -= 1
                return False, True
            return False, False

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

                stopped, stepped = self._wait_if_paused()
                if stopped:
                    return
                yielded_any = True

                with self._pause_cond:
                    if self._reset_clock:
                        start_wall = time.monotonic()
                        first_ts = float(frame.timestamp)
                        self._reset_clock = False

                if not self._unpaced and not stepped:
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
        """Forward cleanup to the wrapped source and wake any paused waiter."""
        self.wake()
        if hasattr(self._source, "close"):
            self._source.close()
