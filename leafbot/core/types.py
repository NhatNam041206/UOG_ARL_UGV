"""Shared dataclasses and protocol interfaces (Frame, Detection, FrameResult, stage protocols)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class Frame:
    """Single video/image frame flowing through the perception pipeline."""

    image: np.ndarray  # HxWx3 BGR uint8, original resolution (e.g. 640x480)
    frame_id: int
    timestamp: float
    session_id: str
    camera_id: str
    meta: dict[str, Any] = field(default_factory=dict)  # quality stats filled by Preprocess


@dataclass
class Detection:
    """Single leaf detection in original full-frame pixel coordinates."""

    box_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) original image pixels
    score_raw: float  # backend's own raw score
    score_cal: float | None = None  # calibrated probability
    mask: np.ndarray | None = None  # HxW bool, if backend supports masks
    track_id: int | None = None
    truncated: bool = False
    status: str = "accepted"  # "accepted" | "uncertain" | "rejected"
    reject_reason: str | None = None


@dataclass
class RoiCrop:
    """A cropped/tiled view produced by an ROI plugin along with its full-frame offset."""

    frame: Frame
    offset_xy: tuple[float, float] = (0.0, 0.0)


@dataclass
class FrameResult:
    """Complete output of one frame passing through all pipeline stages."""

    frame: Frame
    detections: list[Detection]
    frame_status: str  # "ok" | "rejected"
    frame_reject_reason: str | None
    timings_ms: dict[str, float]  # per-stage latencies in milliseconds
    backend: str  # e.g. "yolo26n@sha256:ab12.." or "dummy"
    crops: list[np.ndarray] = field(default_factory=list)


class FrameSource(Protocol):
    """Protocol implemented by all registered frame source plugins."""

    name: str

    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


class Preprocessor(Protocol):
    """Protocol implemented by all registered image preprocessing plugins."""

    name: str

    def process(self, frame: Frame) -> Frame: ...


class RoiProcessor(Protocol):
    """Protocol implemented by all registered ROI plugins."""

    name: str

    def extract(self, frame: Frame) -> list[RoiCrop]: ...

    def remap(
        self,
        crop_detections: list[list[Detection]],
        crops: list[RoiCrop],
        orig_frame: Frame,
    ) -> list[Detection]: ...


class Detector(Protocol):
    """Protocol implemented by all registered leaf detector backends."""

    name: str

    def load(self, cfg: dict[str, Any]) -> None: ...

    def warmup(self, n: int = 10) -> None: ...

    def detect(self, frames: list[Frame]) -> list[list[Detection]]: ...

    def info(self) -> dict[str, Any]: ...


class Tracker(Protocol):
    """Protocol implemented by all registered multi-object tracker plugins."""

    name: str

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]: ...

    def reset(self) -> None: ...


class Sink(Protocol):
    """Protocol implemented by all registered pipeline output sink plugins."""

    name: str

    def write(self, result: FrameResult) -> None: ...

    def close(self) -> None: ...
