"""MP4 video writer sink for rendered overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import FrameResult
from leafbot.sinks.overlay import render_overlay


class VideoWriterSinkConfig(StrictConfig):
    """Strict configuration for the MP4 overlay video writer sink."""

    type: Literal["video_writer"] = "video_writer"
    path: str = "runs/"
    filename: str = "overlay.mp4"
    fps: float = 10.0
    codec: str = "mp4v"


@SINKS.register("video_writer", config_model=VideoWriterSinkConfig)
class VideoWriterSink:
    """Renders overlays and encodes them into an MP4 video file."""

    name = "video_writer"
    config_model = VideoWriterSinkConfig

    def __init__(self, cfg: VideoWriterSinkConfig) -> None:
        self.cfg = cfg
        raw_path = Path(cfg.path)
        self.output_path = (
            raw_path if raw_path.suffix.lower() in {".mp4", ".avi"} else raw_path / cfg.filename
        )
        self._writer: cv2.VideoWriter | None = None
        self.frames_written: int = 0

    def _ensure_open(self, width: int, height: int, fps: float) -> cv2.VideoWriter:
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*self.cfg.codec)  # type: ignore[attr-defined]
            writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter for: {self.output_path}")
            self._writer = writer
        return self._writer

    def write(self, result: FrameResult) -> None:
        """Render overlay and append the frame to the output MP4."""
        rendered = render_overlay(result)
        h, w = rendered.shape[:2]
        src_fps = result.frame.meta.get("fps")
        fps = float(src_fps) if isinstance(src_fps, (int, float)) and src_fps > 0 else self.cfg.fps
        writer = self._ensure_open(w, h, fps)
        writer.write(rendered)
        self.frames_written += 1

    def close(self) -> None:
        """Finalize and release the underlying OpenCV VideoWriter."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
