"""Auto-gamma exposure correction preprocessing plugin (P3)."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class AutoGammaConfig(StrictConfig):
    """Strict configuration for automatic mean-brightness gamma correction (P3)."""

    method: Literal["auto_gamma"] = "auto_gamma"
    target_brightness: float = Field(default=128.0, gt=1.0, lt=254.0)
    min_gamma: float = Field(default=0.4, gt=0.0)
    max_gamma: float = Field(default=2.5, gt=0.0)


@PREPROCESSORS.register("auto_gamma", config_model=AutoGammaConfig)
class AutoGammaPreprocessor:
    """Compute gamma from mean grayscale brightness and apply via fast 256-entry LUT."""

    name = "auto_gamma"
    config_model = AutoGammaConfig

    def __init__(self, cfg: AutoGammaConfig) -> None:
        if cfg.min_gamma > cfg.max_gamma:
            raise ValueError(f"min_gamma ({cfg.min_gamma}) must be <= max_gamma ({cfg.max_gamma}).")
        self.cfg = cfg
        self._norm_ramp = np.arange(256, dtype=np.float32) / 255.0

    def compute_gamma(self, image_bgr: np.ndarray) -> float:
        """Estimate gamma so `mean_norm ** gamma == target_norm`, clamped to `[min, max]`."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        mean_val = float(np.mean(gray))
        # Clamp away from 0 and 255 to avoid log(0)
        mean_norm = min(max(mean_val / 255.0, 1.0 / 255.0), 254.0 / 255.0)
        target_norm = self.cfg.target_brightness / 255.0
        raw_gamma = math.log(target_norm) / math.log(mean_norm)
        return float(min(max(raw_gamma, self.cfg.min_gamma), self.cfg.max_gamma))

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return an exposure-adjusted BGR uint8 image."""
        if image_bgr.size == 0:
            return image_bgr.copy()
        gamma = self.compute_gamma(image_bgr)
        lut = np.clip(np.power(self._norm_ramp, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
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
