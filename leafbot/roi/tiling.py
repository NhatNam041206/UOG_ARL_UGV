"""SAHI-style overlapping tiling ROI plugin with NMS/WBF merging (R4)."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import ROIS
from leafbot.core.types import Detection, Frame, RoiCrop
from leafbot.postprocess.merge import merge_detections, remap_detection_from_crop


class TilingRoiConfig(StrictConfig):
    """Strict configuration for overlapping grid tiling inside full frame or ROI (R4)."""

    type: Literal["tiling"] = "tiling"
    grid: tuple[int, int] = (2, 2)  # (rows, cols)
    overlap: float = Field(default=0.20, ge=0.0, lt=0.5)
    include_full_frame: bool = False
    merge_method: Literal["wbf", "nms"] = "wbf"
    merge_iou: float = Field(default=0.55, gt=0.0, le=1.0)
    roi_crop_xyxy: tuple[float, float, float, float] | None = None


def compute_tile_spans(start: int, end: int, count: int, overlap: float) -> list[tuple[int, int]]:
    """Divide `[start, end)` into `count` overlapping spans covering the entire range."""
    length = end - start
    if count <= 1 or length <= 0:
        return [(start, end)]

    # Solve tile_len * (count - (count - 1) * overlap) >= length
    denom = float(count) - float(count - 1) * float(overlap)
    tile_len = min(length, max(1, int(math.ceil(length / max(denom, 1e-6)))))
    if count == 1 or tile_len >= length:
        return [(start, end)]

    stride = float(length - tile_len) / float(count - 1)
    spans: list[tuple[int, int]] = []
    for idx in range(count):
        if idx == count - 1:
            t_end = end
            t_start = max(start, end - tile_len)
        else:
            t_start = start + int(round(idx * stride))
            t_end = min(end, t_start + tile_len)
        spans.append((t_start, t_end))
    return spans


@ROIS.register("tiling", config_model=TilingRoiConfig)
class TilingRoi:
    """Split frame (or sub-ROI) into overlapping tiles and merge detections in full-frame space."""

    name = "tiling"
    config_model = TilingRoiConfig

    def __init__(self, cfg: TilingRoiConfig) -> None:
        rows, cols = int(cfg.grid[0]), int(cfg.grid[1])
        if rows < 1 or cols < 1:
            raise ValueError(f"Tiling grid must be >= (1, 1), got {cfg.grid}")
        self.cfg = cfg

    def extract(self, frame: Frame) -> list[RoiCrop]:
        """Extract overlapping tiles (and optional full view) with exact `(x0, y0)` offsets."""
        image = frame.image
        if image.size == 0:
            return []
        height, width = image.shape[:2]

        if self.cfg.roi_crop_xyxy is not None:
            rx1 = max(0, min(width, int(round(self.cfg.roi_crop_xyxy[0]))))
            ry1 = max(0, min(height, int(round(self.cfg.roi_crop_xyxy[1]))))
            rx2 = max(0, min(width, int(round(self.cfg.roi_crop_xyxy[2]))))
            ry2 = max(0, min(height, int(round(self.cfg.roi_crop_xyxy[3]))))
        else:
            rx1, ry1, rx2, ry2 = 0, 0, width, height

        if rx2 <= rx1 or ry2 <= ry1:
            return []

        frame.meta["roi_box_xyxy"] = (float(rx1), float(ry1), float(rx2), float(ry2))
        rows, cols = int(self.cfg.grid[0]), int(self.cfg.grid[1])
        y_spans = compute_tile_spans(ry1, ry2, rows, self.cfg.overlap)
        x_spans = compute_tile_spans(rx1, rx2, cols, self.cfg.overlap)

        crops: list[RoiCrop] = []
        for ty1, ty2 in y_spans:
            for tx1, tx2 in x_spans:
                tile_frame = Frame(
                    image=image[ty1:ty2, tx1:tx2].copy(),
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    session_id=frame.session_id,
                    camera_id=frame.camera_id,
                    meta=dict(frame.meta),
                )
                crops.append(RoiCrop(frame=tile_frame, offset_xy=(float(tx1), float(ty1))))

        if self.cfg.include_full_frame:
            full_frame = Frame(
                image=image[ry1:ry2, rx1:rx2].copy(),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                session_id=frame.session_id,
                camera_id=frame.camera_id,
                meta=dict(frame.meta),
            )
            crops.append(RoiCrop(frame=full_frame, offset_xy=(float(rx1), float(ry1))))

        return crops

    def remap(
        self,
        crop_detections: list[list[Detection]],
        crops: list[RoiCrop],
        orig_frame: Frame,
    ) -> list[Detection]:
        """Map all tile detections back to full-frame pixel coordinates and merge overlaps."""
        if not crop_detections or not crops:
            return []
        height, width = orig_frame.image.shape[:2]

        all_mapped: list[Detection] = []
        for dets, crop in zip(crop_detections, crops, strict=True):
            for det in dets:
                mapped = remap_detection_from_crop(det, crop.offset_xy, width, height)
                if mapped is not None:
                    all_mapped.append(mapped)

        if not all_mapped:
            return []
        return merge_detections(
            all_mapped,
            method=self.cfg.merge_method,
            iou_threshold=self.cfg.merge_iou,
            num_models=1,
        )
