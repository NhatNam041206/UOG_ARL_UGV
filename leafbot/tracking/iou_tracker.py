"""Lightweight dependency-free IoU leaf tracker and pass-through `none` tracker plugins."""

from __future__ import annotations

from typing import Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import TRACKERS
from leafbot.core.types import Detection, Frame


class NoOpTrackerConfig(StrictConfig):
    """Strict configuration for the pass-through `none` tracker."""

    type: Literal["none"] = "none"
    enabled: bool = False


@TRACKERS.register("none", config_model=NoOpTrackerConfig)
class NoOpTracker:
    """Pass-through tracker that leaves detections unmodified."""

    name = "none"
    config_model = NoOpTrackerConfig

    def __init__(self, cfg: NoOpTrackerConfig) -> None:
        self.cfg = cfg

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Return detections unchanged."""
        _ = frame
        return detections

    def reset(self) -> None:
        """No internal state to reset."""
