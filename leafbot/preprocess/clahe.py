"""CLAHE on the L channel of CIE LAB preprocessing plugin (P1)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class ClaheLabConfig(StrictConfig):
    """Strict configuration for LAB-space CLAHE contrast normalization (P1)."""

    method: Literal["clahe_lab"] = "clahe_lab"
    clip_limit: float = Field(default=2.0, gt=0.0)
    tile_grid_size: tuple[int, int] = (8, 8)


@PREPROCESSORS.register("clahe_lab", config_model=ClaheLabConfig)
class ClaheLabPreprocessor:
    """Apply Contrast Limited Adaptive Histogram Equalization on the LAB L channel."""

    name = "clahe_lab"
    config_model = ClaheLabConfig

    def __init__(self, cfg: ClaheLabConfig) -> None:
        self.cfg = cfg
        gx, gy = int(cfg.tile_grid_size[0]), int(cfg.tile_grid_size[1])
        if gx <= 0 or gy <= 0:
            raise ValueError(f"tile_grid_size must be positive, got {cfg.tile_grid_size}")
        self._clahe = cv2.createCLAHE(clipLimit=float(cfg.clip_limit), tileGridSize=(gx, gy))

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a new BGR uint8 image with CLAHE applied to its LAB L channel."""
        if image_bgr.size == 0:
            return image_bgr.copy()
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def process(self, frame: Frame) -> Frame:
        """Compute input quality stats and return a preprocessed copy of `frame`."""
        meta = dict(frame.meta)
        meta["quality"] = compute_quality_stats(frame)
        meta["preprocess"] = self.name
        return Frame(
            image=self.transform_image(frame.image),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            meta=meta,
        )
