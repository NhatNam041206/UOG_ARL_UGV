"""Vegetation-mask (ExG + Otsu) background-darkening preprocessing plugin (P6)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class ExgMaskPreprocessConfig(StrictConfig):
    """Strict configuration for ExG + Otsu non-green background darkening (P6)."""

    method: Literal["exg_mask"] = "exg_mask"
    darken_factor: float = Field(default=0.25, ge=0.0, le=1.0)
    exg_min_threshold: int = Field(default=20, ge=0, le=255)
    morph_kernel: int = Field(default=5, ge=1)
    dilate_iterations: int = Field(default=1, ge=0)


def compute_vegetation_mask(
    image_bgr: np.ndarray,
    *,
    exg_min_threshold: int = 20,
    morph_kernel: int = 5,
    dilate_iterations: int = 1,
) -> np.ndarray:
    """Compute a cleaned boolean/uint8 (0/255) ExG + floored-Otsu vegetation mask."""
    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    exg = np.clip((g << 1) - r - b, 0, 255).astype(np.uint8)

    otsu_val, mask = cv2.threshold(exg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < exg_min_threshold:
        _, mask = cv2.threshold(exg, exg_min_threshold, 255, cv2.THRESH_BINARY)

    k = max(1, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if dilate_iterations > 0:
        mask = cv2.dilate(mask, kernel, iterations=int(dilate_iterations))
    return mask


@PREPROCESSORS.register("exg_mask", config_model=ExgMaskPreprocessConfig)
class ExgMaskPreprocessor:
    """Darken non-vegetation pixels using an ExG + Otsu mask to suppress soil/gravel FPs."""

    name = "exg_mask"
    config_model = ExgMaskPreprocessConfig

    def __init__(self, cfg: ExgMaskPreprocessConfig) -> None:
        self.cfg = cfg
        self._darken_lut = np.clip(
            np.arange(256, dtype=np.float32) * float(cfg.darken_factor),
            0.0,
            255.0,
        ).astype(np.uint8)

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Darken pixels outside the vegetation mask by `darken_factor`."""
        if image_bgr.size == 0:
            return image_bgr.copy()
        mask = compute_vegetation_mask(
            image_bgr,
            exg_min_threshold=self.cfg.exg_min_threshold,
            morph_kernel=self.cfg.morph_kernel,
            dilate_iterations=self.cfg.dilate_iterations,
        )
        fg = mask > 0
        if np.all(fg):
            return image_bgr.copy()
        darkened = cv2.LUT(image_bgr, self._darken_lut)
        return np.where(fg[:, :, None], image_bgr, darkened)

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
