"""Score, size, ROI mask, and border-truncation postprocessing filters."""

from __future__ import annotations

from leafbot.core.config import PostprocessConfig
from leafbot.core.types import Detection, Frame


def apply_postprocess(
    detections: list[Detection],
    frame: Frame,
    cfg: PostprocessConfig,
) -> list[Detection]:
    """Flag border truncation and filter/reject boxes failing size bounds."""
    h, w = frame.image.shape[:2]
    margin = 2.0
    out: list[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        det.truncated = x1 <= margin or y1 <= margin or x2 >= (w - margin) or y2 >= (h - margin)

        if min(bw, bh) < cfg.min_box_px:
            det.status = "rejected"
            det.reject_reason = "TOO_SMALL"
        elif cfg.max_box_px is not None and max(bw, bh) > cfg.max_box_px:
            det.status = "rejected"
            det.reject_reason = "TOO_LARGE"
        out.append(det)
    return out
