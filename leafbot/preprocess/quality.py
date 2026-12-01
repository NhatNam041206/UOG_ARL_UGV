"""Cheap per-frame quality metrics (brightness, overexposure, blur, ExG fraction)."""

from __future__ import annotations

import cv2
import numpy as np

from leafbot.core.types import Frame


def compute_quality_stats(frame: Frame) -> dict[str, float]:
    """Compute cheap frame quality statistics used by downstream rejection rules."""
    img = frame.image
    if img.size == 0:
        return {
            "mean_brightness": 0.0,
            "overexposed_frac": 0.0,
            "blur_laplacian": 0.0,
            "exg_frac": 0.0,
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mean_brightness = float(np.mean(gray))
    overexposed_frac = float(np.mean(gray >= 250))
    blur_laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if img.ndim == 3 and img.shape[2] >= 3:
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b
        exg_frac = float(np.mean(exg > 20.0))
    else:
        exg_frac = 0.0

    return {
        "mean_brightness": round(mean_brightness, 4),
        "overexposed_frac": round(overexposed_frac, 4),
        "blur_laplacian": round(blur_laplacian, 4),
        "exg_frac": round(exg_frac, 4),
    }
