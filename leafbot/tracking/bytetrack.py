"""ByteTrack-style leaf tracker plugin."""

from __future__ import annotations

from typing import Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import TRACKERS
from leafbot.core.types import Detection, Frame


class ByteTrackConfig(StrictConfig):
    """Strict configuration schema for the ByteTrack tracker plugin (full tracking in P6.2)."""

    type: Literal["bytetrack"] = "bytetrack"
    enabled: bool = True
    track_thresh: float = 0.5
    match_thresh: float = 0.8
    track_buffer: int = 30


@TRACKERS.register("bytetrack", config_model=ByteTrackConfig)
class ByteTrackTracker:
    """Stub ByteTrack plugin for P1 (assigns sequential IDs when enabled; full tracking in P6.2)."""

    name = "bytetrack"
    config_model = ByteTrackConfig

    def __init__(self, cfg: ByteTrackConfig) -> None:
        self.cfg = cfg
        self._next_id = 1

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Assign deterministic IDs to detections lacking a track_id."""
        _ = frame
        if not self.cfg.enabled:
            return detections
        for det in detections:
            if det.track_id is None:
                det.track_id = self._next_id
                self._next_id += 1
        return detections

    def reset(self) -> None:
        """Reset sequential ID counter."""
        self._next_id = 1
