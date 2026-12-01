"""Multi-Scale Retinex with Color Restoration (MSRCR) preprocessing plugin (P4)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class MsrcrConfig(StrictConfig):
    """Strict configuration for Multi-Scale Retinex with Color Restoration (P4)."""

    method: Literal["msrcr"] = "msrcr"
    sigmas: tuple[float, ...] = (15.0, 80.0, 250.0)
    alpha: float = Field(default=125.0, gt=0.0)
    beta: float = Field(default=46.0, gt=0.0)
    low_clip: float = Field(default=1.0, ge=0.0, lt=50.0)
    high_clip: float = Field(default=99.0, gt=50.0, le=100.0)
    fast_surround: bool = True


def _gaussian_surround(img_f: np.ndarray, sigma: float, *, fast_surround: bool) -> np.ndarray:
    """Compute Gaussian surround; optionally downsample large sigmas to avoid huge 1D kernels."""
    if not fast_surround or sigma <= 16.0:
        return cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    h, w = img_f.shape[:2]
    scale = min(8.0, max(2.0, sigma / 12.0))
    sw = max(8, int(round(w / scale)))
    sh = max(8, int(round(h / scale)))
    small = cv2.resize(img_f, (sw, sh), interpolation=cv2.INTER_AREA)
    s_sigma = max(1.0, sigma / scale)
    blurred_small = cv2.GaussianBlur(small, (0, 0), sigmaX=s_sigma, sigmaY=s_sigma)
    return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)


@PREPROCESSORS.register("msrcr", config_model=MsrcrConfig)
class MsrcrPreprocessor:
    """Multi-Scale Retinex with Color Restoration for strong uneven lighting (P4)."""

    name = "msrcr"
    config_model = MsrcrConfig

    def __init__(self, cfg: MsrcrConfig) -> None:
        if not cfg.sigmas or any(s <= 0.0 for s in cfg.sigmas):
            raise ValueError(f"sigmas must be a non-empty tuple of positive floats: {cfg.sigmas}")
        self.cfg = cfg

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply MSRCR and percentile contrast stretch to return a BGR uint8 image."""
        if image_bgr.size == 0:
            return image_bgr.copy()

        img_f = image_bgr.astype(np.float32) + 1.0
        log_img = np.log(img_f)

        # Multi-scale Retinex reflectance estimate
        retinex = np.zeros_like(img_f, dtype=np.float32)
        weight = 1.0 / float(len(self.cfg.sigmas))
        for sigma in self.cfg.sigmas:
            blur = _gaussian_surround(
                img_f,
                float(sigma),
                fast_surround=self.cfg.fast_surround,
            )
            retinex += weight * (log_img - np.log(np.maximum(blur, 1.0)))

        # Color restoration factor: beta * (log(alpha * I_c) - log(sum_c I_c))
        img_sum = np.sum(img_f, axis=2, keepdims=True)
        color_restoration = float(self.cfg.beta) * (
            np.log(float(self.cfg.alpha) * img_f) - np.log(np.maximum(img_sum, 1.0))
        )
        msrcr = retinex * color_restoration

        # Per-channel percentile contrast stretch to [0, 255]
        out = np.empty_like(image_bgr, dtype=np.uint8)
        for c in range(msrcr.shape[2]):
            ch = msrcr[:, :, c]
            lo, hi = np.percentile(ch, (self.cfg.low_clip, self.cfg.high_clip))
            if hi - lo < 1e-6:
                out[:, :, c] = image_bgr[:, :, c]
            else:
                scaled = (np.clip(ch, lo, hi) - lo) / (hi - lo) * 255.0
                out[:, :, c] = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
        return out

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
