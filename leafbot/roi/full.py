"""Full-frame pass-through ROI plugin (R0)."""

from __future__ import annotations

from typing import Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import ROIS
from leafbot.core.types import Detection, Frame, RoiCrop


class FullRoiConfig(StrictConfig):
    """Strict configuration for the full-frame pass-through ROI plugin."""

    type: Literal["full"] = "full"


@ROIS.register("full", config_model=FullRoiConfig)
class FullRoi:
    """Full-frame ROI plugin returning the original frame without cropping."""

    name = "full"
    config_model = FullRoiConfig

    def __init__(self, cfg: FullRoiConfig) -> None:
        self.cfg = cfg

    def extract(self, frame: Frame) -> list[RoiCrop]:
        """Return a single RoiCrop wrapping the full frame with zero offset."""
        return [RoiCrop(frame=frame, offset_xy=(0.0, 0.0))]

    def remap(
        self,
        crop_detections: list[list[Detection]],
        crops: list[RoiCrop],
        orig_frame: Frame,
    ) -> list[Detection]:
        """Return flattened detections in original full-frame coordinates."""
        _ = (crops, orig_frame)
        if not crop_detections:
            return []
        return list(crop_detections[0])
