"""Training-free box-prompted leaf segmenter (`classical_grabcut`): GrabCut + ExG/HSV prior."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SEGMENTERS
from leafbot.core.rle import encode_mask_rle, mask_to_polygon
from leafbot.core.types import MaskResult


class GrabCutSegmenterConfig(StrictConfig):
    """Strict configuration for the training-free GrabCut + ExG/HSV box segmenter."""

    type: Literal["classical_grabcut"] = "classical_grabcut"
    iters: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of GrabCut EM iterations per box.",
    )
    max_box_side: int = Field(
        default=160,
        ge=48,
        le=512,
        description="Downscale longer side of padded box crop to this size before GrabCut.",
    )
    pad_frac: float = Field(
        default=0.1,
        ge=0.0,
        le=0.35,
        description="Fractional padding around bbox used as definite background ring.",
    )
    use_green_prior: bool = Field(
        default=True,
        description="Seed GrabCut trimap with an ExG + HSV foliar prior inside the box.",
    )
    min_mask_quality: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Reject masks whose foreground quality ratio is below this threshold.",
    )
    min_leaf_area_px: int = Field(
        default=200,
        ge=1,
        description="Reject masks whose pixel area is below this threshold.",
    )


def _foliar_prior_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute a soft foliar (green + yellow/rust leaf) prior inside an RGB/BGR crop."""
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)
    exg = 2 * g - r - b

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Green foliar band (OpenCV H in [25, 95]) + strong ExG, plus diseased yellow-green band
    green_hsv = (h_ch >= 22) & (h_ch <= 95) & (s_ch >= 30) & (v_ch >= 25)
    exg_pos = (exg >= 18) & (s_ch >= 20) & (v_ch >= 20)
    return green_hsv | exg_pos


def _keep_primary_components(mask_u8: np.ndarray) -> np.ndarray:
    """Keep the largest connected foreground component (plus any major companion >= 20%)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area <= 0:
        return np.zeros_like(mask_u8)
    out = np.zeros_like(mask_u8)
    min_keep = max(1, int(0.2 * max_area))
    for idx, area in enumerate(areas, start=1):
        if int(area) >= min_keep:
            out[labels == idx] = 1
    return out


@SEGMENTERS.register("classical_grabcut", config_model=GrabCutSegmenterConfig)
class GrabCutSegmenter:
    """Training-free box-prompted leaf segmenter using GrabCut seeded by bbox + ExG/HSV prior."""

    name = "classical_grabcut"
    config_model = GrabCutSegmenterConfig

    def __init__(self, cfg: GrabCutSegmenterConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            self.cfg = GrabCutSegmenterConfig.model_validate(cfg)

    def warmup(self, n: int = 2) -> None:
        _ = n

    def _segment_one(
        self, frame_bgr: np.ndarray, box: tuple[float, float, float, float]
    ) -> MaskResult:
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(box[0]))))
        y1 = max(0, min(h - 1, int(round(box[1]))))
        x2 = max(x1 + 1, min(w, int(round(box[2]))))
        y2 = max(y1 + 1, min(h, int(round(box[3]))))
        bw = x2 - x1
        bh = y2 - y1
        box_area = max(1, bw * bh)

        pad_x = max(4, int(round(bw * self.cfg.pad_frac)))
        pad_y = max(4, int(round(bh * self.cfg.pad_frac)))
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w, x2 + pad_x)
        ry2 = min(h, y2 + pad_y)
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]

        # Downscale large crops so CPU GrabCut stays fast (~5-15 ms/box)
        scale = min(1.0, float(self.cfg.max_box_side) / float(max(rh, rw, 1)))
        if scale < 1.0:
            sw = max(8, int(round(rw * scale)))
            sh = max(8, int(round(rh * scale)))
            work = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = rw, rh
            work = roi

        # Box bounds inside the downscaled work ROI
        bx1 = max(0, min(sw - 1, int(round((x1 - rx1) * (sw / max(1, rw))))))
        by1 = max(0, min(sh - 1, int(round((y1 - ry1) * (sh / max(1, rh))))))
        bx2 = max(bx1 + 1, min(sw, int(round((x2 - rx1) * (sw / max(1, rw))))))
        by2 = max(by1 + 1, min(sh, int(round((y2 - ry1) * (sh / max(1, rh))))))

        trimap = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
        prior_box: np.ndarray | None = None
        used_prior = False

        if self.cfg.use_green_prior:
            sub = work[by1:by2, bx1:bx2]
            prior_box = _foliar_prior_mask(sub)
            prior_frac = float(prior_box.mean()) if prior_box.size else 0.0
            if 0.05 <= prior_frac <= 0.95:
                used_prior = True
                box_trimap = np.full(prior_box.shape, cv2.GC_PR_BGD, dtype=np.uint8)
                box_trimap[prior_box] = cv2.GC_PR_FGD
                # Erode foliar mask slightly for definite foreground seed
                k_erode = max(3, min(7, min(sub.shape[:2]) // 10 | 1))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode))
                core = cv2.erode(prior_box.astype(np.uint8), kernel, iterations=1) > 0
                if int(core.sum()) >= 8:
                    box_trimap[core] = cv2.GC_FGD
                trimap[by1:by2, bx1:bx2] = box_trimap

        if not used_prior:
            trimap[by1:by2, bx1:bx2] = cv2.GC_PR_FGD
            # Ensure at least a 2px background border when bbox touches frame edges
            if not np.any(trimap == cv2.GC_BGD):
                trimap[:2, :] = cv2.GC_BGD
                trimap[-2:, :] = cv2.GC_BGD
                trimap[:, :2] = cv2.GC_BGD
                trimap[:, -2:] = cv2.GC_BGD

        has_fg = bool(np.any((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)))
        has_bg = bool(np.any((trimap == cv2.GC_BGD) | (trimap == cv2.GC_PR_BGD)))

        if has_fg and has_bg and sw >= 6 and sh >= 6:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    work,
                    trimap,
                    None,
                    bgd_model,
                    fgd_model,
                    int(self.cfg.iters),
                    cv2.GC_INIT_WITH_MASK,
                )
                fg_small = ((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)).astype(np.uint8)
            except cv2.error:
                fg_small = np.zeros((sh, sw), dtype=np.uint8)
                if prior_box is not None and used_prior:
                    fg_small[by1:by2, bx1:bx2] = prior_box.astype(np.uint8)
                else:
                    fg_small[by1:by2, bx1:bx2] = 1
        else:
            fg_small = np.zeros((sh, sw), dtype=np.uint8)
            fg_small[by1:by2, bx1:bx2] = 1

        # Clip strictly to the detected bounding box and clean small islands/holes
        box_clip = np.zeros_like(fg_small)
        box_clip[by1:by2, bx1:bx2] = fg_small[by1:by2, bx1:bx2]
        k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        box_clip = cv2.morphologyEx(box_clip, cv2.MORPH_CLOSE, k_morph)
        box_clip = cv2.morphologyEx(box_clip, cv2.MORPH_OPEN, k_morph)
        box_clip = _keep_primary_components(box_clip)

        # Upscale back into full-frame HxW boolean mask
        if scale < 1.0:
            fg_roi = cv2.resize(box_clip, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        else:
            fg_roi = box_clip > 0

        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[ry1:ry2, rx1:rx2] = fg_roi
        # Strict box clamp at full resolution
        clamp = np.zeros((h, w), dtype=bool)
        clamp[y1:y2, x1:x2] = True
        full_mask &= clamp

        leaf_area_px = int(full_mask.sum())
        fg_ratio = float(leaf_area_px) / float(box_area)
        mask_quality = round(float(np.clip(fg_ratio, 0.0, 1.0)), 4)

        status: Literal["accepted", "uncertain", "rejected"] = "accepted"
        reason: str | None = None
        if leaf_area_px < self.cfg.min_leaf_area_px:
            status = "rejected"
            reason = "SMALL_MASK_AREA"
        elif mask_quality < self.cfg.min_mask_quality:
            status = "rejected"
            reason = "LOW_MASK_QUALITY"

        return MaskResult(
            mask=full_mask,
            leaf_area_px=leaf_area_px,
            mask_quality=mask_quality,
            polygon=mask_to_polygon(full_mask),
            rle=encode_mask_rle(full_mask),
            status=status,
            reason=reason,
        )

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]:
        if not boxes_xyxy:
            return []
        return [self._segment_one(frame_bgr, box) for box in boxes_xyxy]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "training_free": True,
            "iters": self.cfg.iters,
            "max_box_side": self.cfg.max_box_side,
            "use_green_prior": self.cfg.use_green_prior,
        }
