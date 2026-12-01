"""Bilateral / fast NL-means denoising preprocessing plugin (P5)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class BilateralDenoiseConfig(StrictConfig):
    """Strict configuration for bilateral or fast NL-means denoising (P5)."""

    method: Literal["bilateral"] = "bilateral"
    mode: Literal["bilateral", "nlmeans"] = "bilateral"
    d: int = Field(default=7, ge=1)
    sigma_color: float = Field(default=50.0, gt=0.0)
    sigma_space: float = Field(default=50.0, gt=0.0)
    h: float = Field(default=7.0, gt=0.0)
    h_color: float = Field(default=7.0, gt=0.0)
    template_window_size: int = Field(default=7, ge=3)
    search_window_size: int = Field(default=21, ge=5)


@PREPROCESSORS.register("bilateral", config_model=BilateralDenoiseConfig)
class BilateralDenoisePreprocessor:
    """Edge-preserving sensor noise reduction via OpenCV bilateral or fast NL-means filter."""

    name = "bilateral"
    config_model = BilateralDenoiseConfig

    def __init__(self, cfg: BilateralDenoiseConfig) -> None:
        self.cfg = cfg

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a denoised BGR uint8 image."""
        if image_bgr.size == 0:
            return image_bgr.copy()
        if self.cfg.mode == "nlmeans":
            return cv2.fastNlMeansDenoisingColored(
                image_bgr,
                None,
                h=float(self.cfg.h),
                hColor=float(self.cfg.h_color),
                templateWindowSize=int(self.cfg.template_window_size),
                searchWindowSize=int(self.cfg.search_window_size),
            )
        return cv2.bilateralFilter(
            image_bgr,
            d=int(self.cfg.d),
            sigmaColor=float(self.cfg.sigma_color),
            sigmaSpace=float(self.cfg.sigma_space),
        )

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
