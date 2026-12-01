"""Leaf-level and frame-level rejection rules with explicit reason codes."""

from __future__ import annotations

from leafbot.core.config import ConfidenceConfig
from leafbot.core.types import Detection, Frame


def apply_confidence_and_reject(
    detections: list[Detection],
    frame: Frame,
    cfg: ConfidenceConfig,
) -> tuple[list[Detection], str, str | None]:
    """Attach calibrated score (raw fallback in P1) and apply threshold rejection rules."""
    _ = frame
    for det in detections:
        if det.score_cal is None:
            det.score_cal = det.score_raw
        if det.status == "accepted" and det.score_cal < cfg.accept_threshold:
            det.status = "rejected"
            det.reject_reason = "LOW_SCORE"
    return detections, "ok", None
