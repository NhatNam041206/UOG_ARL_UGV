"""Sorted image-folder frame source plugin."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SOURCES
from leafbot.core.types import Frame


class FolderSourceConfig(StrictConfig):
    """Strict configuration for the sorted image-folder frame source."""

    type: Literal["folder"] = "folder"
    path: str | None = None
    glob: str = "*"
    extensions: list[str] = Field(default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp"])
    fps: float = 10.0
    width: int | None = None
    height: int | None = None
    session_id: str = "folder"
    camera_id: str = "folder"
    max_frames: int | None = None


@SOURCES.register("folder", config_model=FolderSourceConfig)
class FolderSource:
    """Frame source that iterates sorted images matching a glob inside a directory."""

    name = "folder"
    config_model = FolderSourceConfig

    def __init__(self, cfg: FolderSourceConfig) -> None:
        self.cfg = cfg

    def list_files(self) -> list[Path]:
        """Return deterministically sorted image paths matching the configured glob."""
        if not self.cfg.path:
            raise ValueError("FolderSource requires a non-empty 'path'.")
        root = Path(self.cfg.path)
        if not root.is_dir():
            raise FileNotFoundError(f"Image folder not found: {root}")
        allowed_exts = {ext.lower() for ext in self.cfg.extensions}
        files = sorted(
            p for p in root.glob(self.cfg.glob) if p.is_file() and p.suffix.lower() in allowed_exts
        )
        if self.cfg.max_frames is not None:
            files = files[: self.cfg.max_frames]
        return files

    def __iter__(self) -> Iterator[Frame]:
        fps = self.cfg.fps if self.cfg.fps > 0 else 10.0
        for frame_id, img_path in enumerate(self.list_files()):
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Failed to decode image file: {img_path}")
            if self.cfg.width is not None and self.cfg.height is not None:
                image = cv2.resize(image, (self.cfg.width, self.cfg.height))
            yield Frame(
                image=image,
                frame_id=frame_id,
                timestamp=frame_id / fps,
                session_id=self.cfg.session_id,
                camera_id=self.cfg.camera_id,
                meta={"source_path": str(img_path), "fps": fps},
            )

    def close(self) -> None:
        """No persistent resources to release."""
