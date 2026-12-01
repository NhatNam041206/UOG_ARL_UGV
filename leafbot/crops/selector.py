"""Top-K crop selector with padding, mask background blanking, and T2 batching (P6.5)."""

from __future__ import annotations

from collections.abc import Collection, Sequence

import cv2
import numpy as np

from leafbot.core.config import CropsConfig
from leafbot.core.types import Detection, Frame


def select_crops(
    frame: Frame,
    detections: list[Detection],
    cfg: CropsConfig,
    *,
    allow_truncated: bool = False,
    skip_track_ids: Collection[int] | None = None,
) -> list[np.ndarray]:
    """Select up to `cfg.max_per_frame` accepted leaves and extract padded BGR crops.

    Rules (design plan 2.1, P6.5):
    - Never returns more than `cfg.max_per_frame` (default 5) crops.
    - Excludes `truncated` leaves when `allow_truncated=False` (default).
    - Optionally skips tracks already classified (`skip_track_ids`).
    - Ranks candidates by `(calibrated_score, box_area)` descending.
    - Applies `cfg.pad` relative padding clipped to frame bounds and optional mask blanking.
    """
    if cfg.max_per_frame <= 0 or frame.image.size == 0:
        return []

    skipped = set(skip_track_ids) if skip_track_ids else set()
    accepted = [
        d
        for d in detections
        if d.status == "accepted"
        and (allow_truncated or not d.truncated)
        and (d.track_id is None or d.track_id not in skipped)
    ]
    accepted.sort(
        key=lambda d: (
            d.score_cal if d.score_cal is not None else d.score_raw,
            max(0.0, d.box_xyxy[2] - d.box_xyxy[0]) * max(0.0, d.box_xyxy[3] - d.box_xyxy[1]),
        ),
        reverse=True,
    )

    h, w = frame.image.shape[:2]
    crops: list[np.ndarray] = []
    for det in accepted[: cfg.max_per_frame]:
        x1, y1, x2, y2 = det.box_xyxy
        pad_x = max(0.0, x2 - x1) * float(cfg.pad)
        pad_y = max(0.0, y2 - y1) * float(cfg.pad)
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        crop = frame.image[cy1:cy2, cx1:cx2].copy()
        if cfg.mask_background and det.mask is not None:
            mask_slice = det.mask[cy1:cy2, cx1:cx2]
            if mask_slice.shape[:2] == crop.shape[:2]:
                crop[~mask_slice.astype(bool)] = 0
        crops.append(crop)
    return crops


def batch_crops_for_t2(
    crops: Sequence[np.ndarray],
    *,
    target_size: tuple[int, int] = (224, 224),
    channels_first: bool = False,
    normalize: bool = False,
) -> np.ndarray:
    """Resize and stack up to K BGR crops into one batched array for downstream T2 inference.

    Returns shape `(N, H, W, 3)` `uint8` (or `(N, 3, H, W)` `float32` in `[0, 1]` when
    `channels_first=True` and `normalize=True`). For empty `crops`, returns an empty batch
    with `N=0` and the exact target shape/dtype.
    """
    tw, th = int(target_size[0]), int(target_size[1])
    if tw <= 0 or th <= 0:
        raise ValueError(f"target_size must be positive (width, height), got {target_size}")

    dtype = np.float32 if normalize else np.uint8
    if not crops:
        shape = (0, 3, th, tw) if channels_first else (0, th, tw, 3)
        return np.empty(shape, dtype=dtype)

    resized_list = [
        cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
        if (crop.shape[1], crop.shape[0]) != (tw, th)
        else crop.copy()
        for crop in crops
    ]
    batch = np.stack(resized_list, axis=0)
    if normalize:
        batch = batch.astype(np.float32) / 255.0
    if channels_first:
        batch = np.ascontiguousarray(np.transpose(batch, (0, 3, 1, 2)))
    return batch
