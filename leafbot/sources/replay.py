"""Recorded session replay frame source plugin."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SOURCES
from leafbot.core.types import Frame
from leafbot.sources.pacing import FramePacer


class ReplaySourceConfig(StrictConfig):
    """Strict configuration for replaying a recorded session (`JPEG` + `index.csv`)."""

    type: Literal["replay"] = "replay"
    path: str | None = None
    session_id: str | None = None
    camera_id: str | None = None
    max_frames: int | None = None
    pace: bool = False
    pace_speed: float = Field(default=1.0, gt=0.0)


@SOURCES.register("replay", config_model=ReplaySourceConfig)
class ReplaySource:
    """Frame source replaying recorded JPEG frames and exact timestamps from `index.csv`."""

    name = "replay"
    config_model = ReplaySourceConfig

    def __init__(self, cfg: ReplaySourceConfig) -> None:
        self.cfg = cfg

    def __iter__(self) -> Iterator[Frame]:
        if not self.cfg.path:
            raise ValueError("ReplaySource requires a non-empty 'path'.")
        session_dir = Path(self.cfg.path)
        index_path = session_dir / "index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"Recording index.csv not found: {index_path}")

        pacer = FramePacer(self.cfg.pace_speed) if self.cfg.pace else None
        count = 0
        with index_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if self.cfg.max_frames is not None and count >= self.cfg.max_frames:
                    break
                frame_id = int(row["frame_id"])
                timestamp = float(row["timestamp"])
                filename = row.get("filename") or f"frame_{frame_id:06d}.jpg"
                img_path = session_dir / filename
                if not img_path.is_file():
                    raise FileNotFoundError(f"Recorded frame file not found: {img_path}")
                image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Failed to decode recorded frame: {img_path}")
                if pacer is not None:
                    pacer.wait_until(timestamp)
                yield Frame(
                    image=image,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    session_id=self.cfg.session_id or row.get("session_id") or session_dir.name,
                    camera_id=self.cfg.camera_id or row.get("camera_id") or "replay",
                    meta={"source_path": str(img_path), "replay_dir": str(session_dir)},
                )
                count += 1

    def close(self) -> None:
        """No persistent resources to release."""
