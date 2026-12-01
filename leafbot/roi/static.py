"""Static camera-geometry ROI plugin (R1: polygon or crop from config / camera YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from leafbot.core.config import StrictConfig, load_yaml
from leafbot.core.registry import ROIS
from leafbot.core.types import Detection, Frame, RoiCrop
from leafbot.postprocess.merge import remap_detection_from_crop


class StaticRoiConfig(StrictConfig):
    """Strict configuration for static camera-mount ROI filtering and cropping (R1)."""

    type: Literal["static"] = "static"
    polygon: list[tuple[float, float]] | None = None
    crop_xyxy: tuple[float, float, float, float] | None = None
    normalized: bool = False
    camera_config: str | None = None
    mask_outside: bool = True
    filter_outside_centers: bool = True


def _resolve_camera_roi(
    cfg: StaticRoiConfig,
) -> tuple[list[tuple[float, float]] | None, tuple[float, float, float, float] | None, bool]:
    """Load optional `roi_polygon` / `roi_crop_xyxy` from `cfg.camera_config` if unset."""
    polygon = cfg.polygon
    crop_xyxy = cfg.crop_xyxy
    normalized = cfg.normalized

    if polygon is None and crop_xyxy is None and cfg.camera_config:
        cam_yaml = load_yaml(Path(cfg.camera_config))
        if "roi_polygon" in cam_yaml and cam_yaml["roi_polygon"] is not None:
            polygon = [(float(pt[0]), float(pt[1])) for pt in cam_yaml["roi_polygon"]]
        if "roi_crop_xyxy" in cam_yaml and cam_yaml["roi_crop_xyxy"] is not None:
            raw_box = cam_yaml["roi_crop_xyxy"]
            crop_xyxy = (
                float(raw_box[0]),
                float(raw_box[1]),
                float(raw_box[2]),
                float(raw_box[3]),
            )
        if "roi_normalized" in cam_yaml:
            normalized = bool(cam_yaml["roi_normalized"])
    return polygon, crop_xyxy, normalized


@ROIS.register("static", config_model=StaticRoiConfig)
class StaticRoi:
    """Static ROI from camera geometry (polygon or crop excluding robot body and sky, R1)."""

    name = "static"
    config_model = StaticRoiConfig

    def __init__(self, cfg: StaticRoiConfig) -> None:
        self.cfg = cfg
        self._polygon, self._crop_xyxy, self._normalized = _resolve_camera_roi(cfg)
        if self._polygon is not None and len(self._polygon) < 3:
            raise ValueError(f"StaticRoi polygon requires at least 3 vertices: {self._polygon}")

    def _resolve_pixel_bounds(
        self,
        width: int,
        height: int,
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None]:
        """Compute pixel `(x1, y1, x2, y2)` crop bounds and optional polygon vertices `(N, 2)`."""
        poly_px: np.ndarray | None = None
        if self._polygon is not None:
            pts = np.asarray(self._polygon, dtype=np.float64)
            if self._normalized:
                pts[:, 0] *= float(width)
                pts[:, 1] *= float(height)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height))
            poly_px = np.round(pts).astype(np.int32)
            x1 = max(0, int(poly_px[:, 0].min()))
            y1 = max(0, int(poly_px[:, 1].min()))
            x2 = min(width, int(poly_px[:, 0].max()))
            y2 = min(height, int(poly_px[:, 1].max()))
            return (x1, y1, x2, y2), poly_px

        if self._crop_xyxy is not None:
            cx1, cy1, cx2, cy2 = self._crop_xyxy
            if self._normalized:
                cx1 *= float(width)
                cy1 *= float(height)
                cx2 *= float(width)
                cy2 *= float(height)
            x1 = max(0, min(width, int(round(cx1))))
            y1 = max(0, min(height, int(round(cy1))))
            x2 = max(0, min(width, int(round(cx2))))
            y2 = max(0, min(height, int(round(cy2))))
            return (x1, y1, x2, y2), None

        return (0, 0, width, height), None

    def extract(self, frame: Frame) -> list[RoiCrop]:
        """Extract the static ROI crop (masking pixels outside polygon when configured)."""
        height, width = frame.image.shape[:2]
        (x1, y1, x2, y2), poly_px = self._resolve_pixel_bounds(width, height)
        if x2 <= x1 or y2 <= y1:
            frame.meta["roi_box_xyxy"] = (float(x1), float(y1), float(x2), float(y2))
            return []

        crop_img = frame.image[y1:y2, x1:x2].copy()
        if poly_px is not None and self.cfg.mask_outside:
            shifted = poly_px - np.array([[x1, y1]], dtype=np.int32)
            mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.fillPoly(mask, [shifted], 255)
            crop_img[mask == 0] = 0

        frame.meta["roi_box_xyxy"] = (float(x1), float(y1), float(x2), float(y2))
        if poly_px is not None:
            frame.meta["roi_polygon_px"] = poly_px.tolist()

        crop_frame = Frame(
            image=crop_img,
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
        """Map static-ROI detections back to full-frame pixel coordinates."""
        if not crop_detections or not crops:
            return []
        height, width = orig_frame.image.shape[:2]
        _, poly_px = self._resolve_pixel_bounds(width, height)
        offset_xy = crops[0].offset_xy

        remapped: list[Detection] = []
        for det in crop_detections[0]:
            mapped = remap_detection_from_crop(det, offset_xy, width, height)
            if mapped is None:
                continue
            if poly_px is not None and self.cfg.filter_outside_centers:
                cx = 0.5 * (mapped.box_xyxy[0] + mapped.box_xyxy[2])
                cy = 0.5 * (mapped.box_xyxy[1] + mapped.box_xyxy[3])
                if cv2.pointPolygonTest(poly_px.astype(np.float32), (cx, cy), False) < 0:
                    continue
            remapped.append(mapped)
        return remapped
