"""Gray-world white balance preprocessing plugin (P2)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class GrayWorldConfig(StrictConfig):
    """Strict configuration for gray-world color-cast white balance (P2)."""

    method: Literal["grayworld"] = "grayworld"
    max_gain: float = Field(default=4.0, gt=0.0)
    eps: float = Field(default=1e-6, gt=0.0)


@PREPROCESSORS.register("grayworld", config_model=GrayWorldConfig)
class GrayWorldPreprocessor:
    """Scale each BGR channel toward the global mean intensity (gray-world assumption)."""

    name = "grayworld"
    config_model = GrayWorldConfig

    def __init__(self, cfg: GrayWorldConfig) -> None:
        self.cfg = cfg

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a white-balanced BGR uint8 image using fast per-channel gain LUTs."""
        if image_bgr.size == 0:
            return image_bgr.copy()
        ch_means = np.array(
            [float(np.mean(image_bgr[:, :, c])) for c in range(3)],
            dtype=np.float64,
        )
        gray_mean = float(ch_means.mean())
        if gray_mean <= self.cfg.eps:
            return image_bgr.copy()
        gains = np.clip(
            gray_mean / np.maximum(ch_means, self.cfg.eps),
            1.0 / self.cfg.max_gain,
            self.cfg.max_gain,
        )
        ramp = np.arange(256, dtype=np.float32)
        lut = np.stack(
            [np.clip(ramp * float(gains[c]), 0.0, 255.0).astype(np.uint8) for c in range(3)],
            axis=-1,
        ).reshape(256, 1, 3)
        return cv2.LUT(image_bgr, lut)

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
