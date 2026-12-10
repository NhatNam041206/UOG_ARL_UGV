"""Live camera frame source plugin with orientation flags and camera config support."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from leafbot.core.config import StrictConfig, load_yaml
from leafbot.core.registry import SOURCES
from leafbot.core.types import Frame


class CameraSourceConfig(StrictConfig):
    """Strict configuration for the OpenCV live camera frame source."""

    type: Literal["camera"] = "camera"
    device: int | str = 0
    width: int = 640
    height: int = 480
    fps: float | None = None
    flip_h: bool = False
    flip_v: bool = False
    rotate: Literal[0, 90, 180, 270] = 0
    camera_config: str | None = None
    session_id: str = "camera"
    camera_id: str = "cam0"
    max_frames: int | None = None


def apply_orientation(
    image: np.ndarray,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate: int = 0,
) -> np.ndarray:
    """Apply camera mounting flip and rotation flags so downstream stages see upright images."""
    out = image
    if rotate == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rotate == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate != 0:
        raise ValueError(f"Unsupported rotation angle: {rotate}. Expected one of 0, 90, 180, 270.")

    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)
    return out


def resolve_camera_config(cfg: CameraSourceConfig) -> CameraSourceConfig:
    """Merge optional `configs/cameras/*.yaml` defaults with explicit CameraSourceConfig values."""
    if not cfg.camera_config:
        return cfg
    cam_yaml = load_yaml(Path(cfg.camera_config))
    explicit = cfg.model_dump(exclude_unset=True)
    merged = {**cam_yaml, **explicit, "type": "camera"}
    return CameraSourceConfig.model_validate(merged)


@SOURCES.register("camera", config_model=CameraSourceConfig)
class CameraSource:
    """OpenCV live camera source supporting 640x480 capture and mounting orientation flags."""

    name = "camera"
    config_model = CameraSourceConfig

    def __init__(self, cfg: CameraSourceConfig) -> None:
        self.cfg = resolve_camera_config(cfg)
        self._cap: cv2.VideoCapture | None = None
        self.read_failures: int = 0

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.cfg.device)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open camera device: {self.cfg.device!r}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        if self.cfg.fps is not None:
            cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))

        self._cap = cap
        self.read_failures = 0
        frame_id = 0
        try:
            while True:
                if self.cfg.max_frames is not None and frame_id >= self.cfg.max_frames:
                    break
                ok, image = cap.read()
                if not ok or image is None:
                    self.read_failures += 1
                    break
                image = apply_orientation(
                    image,
                    flip_h=self.cfg.flip_h,
                    flip_v=self.cfg.flip_v,
                    rotate=self.cfg.rotate,
                )
                yield Frame(
                    image=image,
                    frame_id=frame_id,
                    timestamp=time.time(),
                    session_id=self.cfg.session_id,
                    camera_id=self.cfg.camera_id,
                    meta={"device": self.cfg.device},
                )
                frame_id += 1
        finally:
            self.close()

    def close(self) -> None:
        """Release the underlying OpenCV camera handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
