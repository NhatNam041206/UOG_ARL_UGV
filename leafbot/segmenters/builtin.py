"""Built-in Stage 3 (L3) stub segmenters: `none` and `dummy_segmenter`."""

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


class NoneSegmenterConfig(StrictConfig):
    """Disabled Stage 3 segmenter (default for L1/L2)."""

    type: Literal["none"] = "none"


@SEGMENTERS.register("none", config_model=NoneSegmenterConfig)
class NoneSegmenter:
    """No-op Stage 3 segmenter used when level < L3."""

    name = "none"
    config_model = NoneSegmenterConfig

    def __init__(self, cfg: NoneSegmenterConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        _ = cfg

    def warmup(self, n: int = 2) -> None:
        _ = n

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]:
        _ = frame_bgr, boxes_xyxy
        return []

    def info(self) -> dict[str, Any]:
        return {"name": self.name}


class DummySegmenterConfig(StrictConfig):
    """Deterministic box-prompted ellipse segmenter for unit tests."""

    type: Literal["dummy_segmenter"] = "dummy_segmenter"
    mask_quality: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Fixed mask quality emitted per box."
    )
    min_mask_quality: float = Field(
        default=0.2, ge=0.0, le=1.0, description="Minimum mask quality to accept a mask."
    )
    min_leaf_area_px: int = Field(
        default=100, ge=1, description="Minimum mask pixel area to accept a mask."
    )


@SEGMENTERS.register("dummy_segmenter", config_model=DummySegmenterConfig)
class DummySegmenter:
    """Produces an inscribed ellipse inside each box for fast deterministic tests."""

    name = "dummy_segmenter"
    config_model = DummySegmenterConfig

    def __init__(self, cfg: DummySegmenterConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            self.cfg = DummySegmenterConfig.model_validate(cfg)

    def warmup(self, n: int = 2) -> None:
        _ = n

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]:
        h, w = frame_bgr.shape[:2]
        results: list[MaskResult] = []
        for box in boxes_xyxy:
            x1 = max(0, min(w - 1, int(round(box[0]))))
            y1 = max(0, min(h - 1, int(round(box[1]))))
            x2 = max(x1 + 1, min(w, int(round(box[2]))))
            y2 = max(y1 + 1, min(h, int(round(box[3]))))
            mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            rx = max(1, (x2 - x1) // 2 - 1)
            ry = max(1, (y2 - y1) // 2 - 1)
            cv2.ellipse(mask_u8, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            mask = mask_u8 > 0
            area = int(mask.sum())
            qual = float(self.cfg.mask_quality)
            status: Literal["accepted", "uncertain", "rejected"] = "accepted"
            reason: str | None = None
            if area < self.cfg.min_leaf_area_px:
                status = "rejected"
                reason = "SMALL_MASK_AREA"
            elif qual < self.cfg.min_mask_quality:
                status = "rejected"
                reason = "LOW_MASK_QUALITY"
            results.append(
                MaskResult(
                    mask=mask,
                    leaf_area_px=area,
                    mask_quality=round(qual, 4),
                    polygon=mask_to_polygon(mask),
                    rle=encode_mask_rle(mask),
                    status=status,
                    reason=reason,
                )
            )
        return results

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "training_free": True}
