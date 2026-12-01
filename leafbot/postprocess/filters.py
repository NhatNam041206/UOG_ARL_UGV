"""Score, NMS, size, ROI mask, and border-truncation postprocessing filters (P6.1)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from leafbot.core.config import PostprocessConfig
from leafbot.core.types import Detection, Frame
from leafbot.postprocess.merge import nms_detections

_ROI_MASK_CACHE: dict[tuple[str, int, int], np.ndarray] = {}


def load_roi_mask(mask_path: str | Path, width: int, height: int) -> np.ndarray:
    """Load an ROI inclusion mask (`HxW` bool, True=inside) from an image or JSON/YAML polygon."""
    path = Path(mask_path)
    key = (str(path.resolve()), int(width), int(height))
    if key in _ROI_MASK_CACHE:
        return _ROI_MASK_CACHE[key]

    if not path.is_file():
        raise FileNotFoundError(f"ROI mask file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".json", ".yaml", ".yml"}:
        raw = (
            json.loads(path.read_text(encoding="utf-8"))
            if suffix == ".json"
            else yaml.safe_load(path.read_text(encoding="utf-8"))
        )
        if isinstance(raw, dict):
            pts_raw = raw.get("polygon") or raw.get("roi_polygon")
            normalized = bool(raw.get("normalized", raw.get("roi_normalized", False)))
        else:
            pts_raw = raw
            normalized = False
        if not isinstance(pts_raw, list) or len(pts_raw) < 3:
            raise ValueError(f"ROI polygon file must contain >= 3 [x, y] vertices: {path}")
        pts = np.asarray(pts_raw, dtype=np.float64)
        if normalized:
            pts[:, 0] *= float(width)
            pts[:, 1] *= float(height)
        poly_px = np.round(pts).astype(np.int32)
        mask_u8 = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [poly_px], 255)
        mask = mask_u8 > 0
    else:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read ROI mask image: {path}")
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = img > 0

    _ROI_MASK_CACHE[key] = mask
    return mask


def apply_postprocess(
    detections: list[Detection],
    frame: Frame,
    cfg: PostprocessConfig,
    *,
    min_score: float | None = None,
    apply_nms: bool = True,
    border_margin_px: float = 2.0,
) -> list[Detection]:
    """Apply optional score floor, class-agnostic NMS, size bounds, ROI mask, and truncation flag.

    Rejected detections are preserved with `status='rejected'` and an explicit `reject_reason`
    (`LOW_SCORE`, `TOO_SMALL`, `TOO_LARGE`, `OUTSIDE_ROI`) for downstream logging and analysis.
    """
    if not detections:
        return []

    h, w = frame.image.shape[:2]
    candidates = list(detections)

    if apply_nms and 0.0 < cfg.nms_iou < 1.0 and len(candidates) > 1:
        candidates = nms_detections(candidates, iou_threshold=float(cfg.nms_iou))

    roi_mask: np.ndarray | None = None
    if cfg.roi_mask:
        roi_mask = load_roi_mask(cfg.roi_mask, w, h)

    margin = float(border_margin_px)
    out: list[Detection] = []
    for det in candidates:
        x1, y1, x2, y2 = det.box_xyxy
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        det.truncated = x1 <= margin or y1 <= margin or x2 >= (w - margin) or y2 >= (h - margin)

        score = det.score_cal if det.score_cal is not None else det.score_raw
        if min_score is not None and score < min_score:
            det.status = "rejected"
            det.reject_reason = "LOW_SCORE"
        elif min(bw, bh) < cfg.min_box_px:
            det.status = "rejected"
            det.reject_reason = "TOO_SMALL"
        elif cfg.max_box_px is not None and max(bw, bh) > cfg.max_box_px:
            det.status = "rejected"
            det.reject_reason = "TOO_LARGE"
        elif roi_mask is not None:
            cx = min(max(0, int(round(0.5 * (x1 + x2)))), w - 1)
            cy = min(max(0, int(round(0.5 * (y1 + y2)))), h - 1)
            if not bool(roi_mask[cy, cx]):
                det.status = "rejected"
                det.reject_reason = "OUTSIDE_ROI"

        out.append(det)
    return out
