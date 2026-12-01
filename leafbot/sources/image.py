"""Single-image frame source plugin."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SOURCES
from leafbot.core.types import Frame


class ImageSourceConfig(StrictConfig):
    """Strict configuration for the single-image frame source."""

    type: Literal["image"] = "image"
    path: str | None = None
    width: int | None = None
    height: int | None = None
    session_id: str = "image"
    camera_id: str = "image"
    timestamp: float = 0.0


@SOURCES.register("image", config_model=ImageSourceConfig)
class ImageSource:
    """Frame source that yields a single BGR image from disk."""

    name = "image"
    config_model = ImageSourceConfig

    def __init__(self, cfg: ImageSourceConfig) -> None:
        self.cfg = cfg

    def __iter__(self) -> Iterator[Frame]:
        if not self.cfg.path:
            raise ValueError("ImageSource requires a non-empty 'path'.")
        img_path = Path(self.cfg.path)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to decode image file: {img_path}")
        if self.cfg.width is not None and self.cfg.height is not None:
            image = cv2.resize(image, (self.cfg.width, self.cfg.height))
        yield Frame(
            image=image,
            frame_id=0,
            timestamp=float(self.cfg.timestamp),
            session_id=self.cfg.session_id,
            camera_id=self.cfg.camera_id,
            meta={"source_path": str(img_path)},
        )

    def close(self) -> None:
        """No persistent resources to release."""
