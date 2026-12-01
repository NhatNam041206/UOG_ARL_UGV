"""Top-K crop selector with padding and optional mask background blanking."""

from __future__ import annotations

import numpy as np

from leafbot.core.config import CropsConfig
from leafbot.core.types import Detection, Frame


def select_crops(
    frame: Frame,
    detections: list[Detection],
    cfg: CropsConfig,
) -> list[np.ndarray]:
    """Select up to `cfg.max_per_frame` accepted leaves and extract padded BGR crops."""
    if cfg.max_per_frame <= 0 or frame.image.size == 0:
        return []

    accepted = [d for d in detections if d.status == "accepted"]
    accepted.sort(
        key=lambda d: (
            d.score_cal if d.score_cal is not None else d.score_raw,
            (d.box_xyxy[2] - d.box_xyxy[0]) * (d.box_xyxy[3] - d.box_xyxy[1]),
        ),
        reverse=True,
    )

    h, w = frame.image.shape[:2]
    crops: list[np.ndarray] = []
    for det in accepted[: cfg.max_per_frame]:
        x1, y1, x2, y2 = det.box_xyxy
        pad_x = (x2 - x1) * cfg.pad
        pad_y = (y2 - y1) * cfg.pad
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        crop = frame.image[cy1:cy2, cx1:cx2].copy()
        if cfg.mask_background and det.mask is not None:
            mask_slice = det.mask[cy1:cy2, cx1:cx2]
            crop[~mask_slice] = 0
        crops.append(crop)
    return crops
