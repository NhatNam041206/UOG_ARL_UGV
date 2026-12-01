"""Dynamic vegetation ROI plugin (R2: ExG mask bounding box padded by 10%)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import ROIS
from leafbot.core.types import Detection, Frame, RoiCrop
from leafbot.postprocess.merge import remap_detection_from_crop
from leafbot.preprocess.exg_mask import compute_vegetation_mask


class VegetationRoiConfig(StrictConfig):
    """Strict configuration for dynamic ExG vegetation-mask ROI extraction (R2)."""

    type: Literal["vegetation"] = "vegetation"
    pad_frac: float = Field(default=0.10, ge=0.0, le=1.0)
    exg_min_threshold: int = Field(default=20, ge=0, le=255)
    morph_kernel: int = Field(default=5, ge=1)
    min_green_frac: float = Field(default=0.002, ge=0.0, le=1.0)
    min_crop_px: int = Field(default=32, ge=1)


@ROIS.register("vegetation", config_model=VegetationRoiConfig)
class VegetationRoi:
    """Dynamic ROI cropping to the padded bounding box of vegetation pixels (R2).

    Returns an empty crop list on leaf-free frames whose vegetation fraction falls below
    `min_green_frac`, allowing the pipeline to skip the detector quickly.
    """

    name = "vegetation"
    config_model = VegetationRoiConfig

    def __init__(self, cfg: VegetationRoiConfig) -> None:
        self.cfg = cfg

    def extract(self, frame: Frame) -> list[RoiCrop]:
        """Compute ExG mask bbox padded by `pad_frac` and return 0 or 1 `RoiCrop`."""
        image = frame.image
        if image.size == 0:
            return []
        height, width = image.shape[:2]

        mask = compute_vegetation_mask(
            image,
            exg_min_threshold=self.cfg.exg_min_threshold,
            morph_kernel=self.cfg.morph_kernel,
            dilate_iterations=0,
        )
        ys, xs = np.nonzero(mask)
        green_frac = float(ys.size) / float(width * height)
        frame.meta["roi_green_frac"] = round(green_frac, 6)

        if ys.size == 0 or green_frac < self.cfg.min_green_frac:
            frame.meta["roi_box_xyxy"] = None
            return []

        raw_x1 = int(xs.min())
        raw_y1 = int(ys.min())
        raw_x2 = int(xs.max()) + 1
        raw_y2 = int(ys.max()) + 1

        pad_x = int(round((raw_x2 - raw_x1) * self.cfg.pad_frac))
        pad_y = int(round((raw_y2 - raw_y1) * self.cfg.pad_frac))
        x1 = max(0, raw_x1 - pad_x)
        y1 = max(0, raw_y1 - pad_y)
        x2 = min(width, raw_x2 + pad_x)
        y2 = min(height, raw_y2 + pad_y)

        # Ensure crop meets min_crop_px where image bounds allow
        if (x2 - x1) < self.cfg.min_crop_px:
            cx = (x1 + x2) // 2
            half = self.cfg.min_crop_px // 2
            x1 = max(0, cx - half)
            x2 = min(width, x1 + self.cfg.min_crop_px)
            x1 = max(0, x2 - self.cfg.min_crop_px)
        if (y2 - y1) < self.cfg.min_crop_px:
            cy = (y1 + y2) // 2
            half = self.cfg.min_crop_px // 2
            y1 = max(0, cy - half)
            y2 = min(height, y1 + self.cfg.min_crop_px)
            y1 = max(0, y2 - self.cfg.min_crop_px)

        frame.meta["roi_box_xyxy"] = (float(x1), float(y1), float(x2), float(y2))
        crop_frame = Frame(
            image=image[y1:y2, x1:x2].copy(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            meta=dict(frame.meta),
        )
        return [RoiCrop(frame=crop_frame, offset_xy=(float(x1), float(y1)))]

    def remap(
        self,
        crop_detections: list[list[Detection]],
        crops: list[RoiCrop],
        orig_frame: Frame,
    ) -> list[Detection]:
        """Map vegetation-ROI detections back to full-frame pixel coordinates."""
        if not crop_detections or not crops:
            return []
        height, width = orig_frame.image.shape[:2]
        offset_xy = crops[0].offset_xy
        remapped: list[Detection] = []
        for det in crop_detections[0]:
            mapped = remap_detection_from_crop(det, offset_xy, width, height)
            if mapped is not None:
                remapped.append(mapped)
        return remapped
