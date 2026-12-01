"""Multi-leaf tracking plugins (`none`, `iou`, `bytetrack`) with EMA and k-of-n stability."""

from __future__ import annotations

from leafbot.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from leafbot.tracking.iou_tracker import (
    IouTracker,
    IouTrackerConfig,
    NoOpTracker,
    NoOpTrackerConfig,
    TrackState,
)

__all__ = [
    "ByteTrackConfig",
    "ByteTrackTracker",
    "IouTracker",
    "IouTrackerConfig",
    "NoOpTracker",
    "NoOpTrackerConfig",
    "TrackState",
]
