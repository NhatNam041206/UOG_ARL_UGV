"""Confidence calibration and leaf/frame rejection utilities (P6.3, P6.4)."""

from __future__ import annotations

from leafbot.confidence.calibrate import (
    Calibrator,
    IsotonicCalibrator,
    TemperatureCalibrator,
    fit_calibrator,
    load_calibrator,
    match_detections_to_gt_labels,
)
from leafbot.confidence.leafness_guard import (
    LeafnessFeatures,
    LeafnessGuard,
    LeafnessGuardConfig,
    LeafnessVerdict,
    NoOpGuard,
    NoOpGuardConfig,
)
from leafbot.confidence.reject import (
    RejectPolicy,
    apply_confidence_and_reject,
    evaluate_frame_rejection,
    select_reject_threshold,
)

__all__ = [
    "Calibrator",
    "IsotonicCalibrator",
    "LeafnessFeatures",
    "LeafnessGuard",
    "LeafnessGuardConfig",
    "LeafnessVerdict",
    "NoOpGuard",
    "NoOpGuardConfig",
    "RejectPolicy",
    "TemperatureCalibrator",
    "apply_confidence_and_reject",
    "evaluate_frame_rejection",
    "fit_calibrator",
    "load_calibrator",
    "match_detections_to_gt_labels",
    "select_reject_threshold",
]
