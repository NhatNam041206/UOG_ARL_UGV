"""OpenCV video file frame source plugin."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SOURCES
from leafbot.core.types import Frame
from leafbot.sources.pacing import FramePacer


class VideoSourceConfig(StrictConfig):
    """Strict configuration for the OpenCV video file frame source."""

    type: Literal["video"] = "video"
    path: str | None = None
    width: int | None = None
    height: int | None = None
    session_id: str = "video"
    camera_id: str = "video"
    max_frames: int | None = None
    pace: bool = False
    pace_speed: float = Field(default=1.0, gt=0.0)


@SOURCES.register("video", config_model=VideoSourceConfig)
class VideoSource:
    """Frame source reading video frames while preserving original FPS and timestamps."""

    name = "video"
    config_model = VideoSourceConfig

    def __init__(self, cfg: VideoSourceConfig) -> None:
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self.fps: float = 0.0
        self.frame_count: int = 0
        self.read_failures: int = 0

    def __iter__(self) -> Iterator[Frame]:
        if not self.cfg.path:
            raise ValueError("VideoSource requires a non-empty 'path'.")
        video_path = Path(self.cfg.path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video file: {video_path}")

        self._cap = cap
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.fps = raw_fps if raw_fps > 0.0 else 30.0
        self.frame_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
        self.read_failures = 0

        pacer = FramePacer(self.cfg.pace_speed) if self.cfg.pace else None
        frame_id = 0
        try:
            while True:
                if self.cfg.max_frames is not None and frame_id >= self.cfg.max_frames:
                    break
                ok, image = cap.read()
                if not ok or image is None:
                    if self.frame_count > 0 and frame_id < self.frame_count:
                        self.read_failures += 1
                    break
                if self.cfg.width is not None and self.cfg.height is not None:
                    image = cv2.resize(image, (self.cfg.width, self.cfg.height))
                timestamp = frame_id / self.fps
                if pacer is not None:
                    pacer.wait_until(timestamp)
                yield Frame(
                    image=image,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    session_id=self.cfg.session_id,
                    camera_id=self.cfg.camera_id,
                    meta={"source_path": str(video_path), "fps": self.fps},
                )
                frame_id += 1
        finally:
            self.close()

    def close(self) -> None:
        """Release the underlying OpenCV VideoCapture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
