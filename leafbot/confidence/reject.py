"""Leaf-level and frame-level rejection rules with explicit reason codes (P6.4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import Field

from leafbot.confidence.calibrate import Calibrator
from leafbot.core.config import ConfidenceConfig, StrictConfig
from leafbot.core.types import Detection, Frame


class RejectPolicy(StrictConfig):
    """Strict configuration for frame-level and leaf-level rejection rules (design plan 6)."""

    accept_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    reject_truncated: bool = False
    require_stable_track: bool = False
    enable_frame_gates: bool = True
    min_blur_laplacian: float = Field(default=5.0, ge=0.0)
    max_overexposed_frac: float = Field(default=0.50, ge=0.0, le=1.0)
    min_brightness: float = Field(default=10.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=245.0, ge=0.0, le=255.0)
    blocked_max_exg_frac: float = Field(default=0.005, ge=0.0, le=1.0)
    blocked_max_blur: float = Field(default=5.0, ge=0.0)


def evaluate_frame_rejection(frame: Frame, policy: RejectPolicy) -> tuple[str, str | None]:
    """Evaluate frame-level quality gates (`CAMERA_BLOCKED`, `BLURRY_FRAME`, exposure)."""
    if not policy.enable_frame_gates:
        return "ok", None

    quality = frame.meta.get("quality")
    if not isinstance(quality, dict):
        return "ok", None

    blur = float(quality.get("blur_laplacian", 100.0))
    overexp = float(quality.get("overexposed_frac", 0.0))
    brightness = float(quality.get("mean_brightness", 128.0))
    exg_frac = float(quality.get("exg_frac", 0.1))

    # Blocked lens: virtually no green AND virtually no texture (distinct from bare textured soil)
    if exg_frac <= policy.blocked_max_exg_frac and blur < policy.blocked_max_blur:
        return "rejected", "CAMERA_BLOCKED"
    if blur < policy.min_blur_laplacian:
        return "rejected", "BLURRY_FRAME"
    if overexp > policy.max_overexposed_frac or brightness > policy.max_brightness:
        return "rejected", "OVEREXPOSED"
    if brightness < policy.min_brightness:
        return "rejected", "UNDEREXPOSED"
    return "ok", None


def apply_confidence_and_reject(
    detections: list[Detection],
    frame: Frame,
    cfg: ConfidenceConfig,
    *,
    calibrator: Calibrator | None = None,
    reject_policy: RejectPolicy | None = None,
    tracker: Any | None = None,
) -> tuple[list[Detection], str, str | None]:
    """Calibrate scores, apply tracker EMA smoothing, and enforce leaf and frame reject rules."""
    policy = (
        reject_policy
        if reject_policy is not None
        else RejectPolicy(accept_threshold=float(cfg.accept_threshold))
    )
    frame_status, frame_reason = evaluate_frame_rejection(frame, policy)

    tracks_meta = frame.meta.get("tracks") if isinstance(frame.meta.get("tracks"), dict) else {}
    has_smoother = tracker is not None and callable(getattr(tracker, "smooth_confidence", None))

    for det in detections:
        if calibrator is not None:
            cal_val = float(calibrator.predict_one(det.score_raw))
        elif det.score_cal is not None:
            cal_val = float(det.score_cal)
        else:
            cal_val = float(det.score_raw)

        if has_smoother and det.track_id is not None:
            cal_val = float(tracker.smooth_confidence(det.track_id, cal_val))

        det.score_cal = round(float(np.clip(cal_val, 0.0, 1.0)), 6)

        if frame_status == "rejected":
            if det.status == "accepted":
                det.status = "rejected"
                det.reject_reason = frame_reason
            continue

        if det.status != "accepted":
            continue

        if det.score_cal < policy.accept_threshold:
            det.status = "rejected"
            det.reject_reason = "LOW_SCORE"
            continue

        if policy.reject_truncated and det.truncated:
            det.status = "rejected"
            det.reject_reason = "TRUNCATED"
            continue

        if det.track_id is not None and det.track_id in tracks_meta:
            tinfo = tracks_meta[det.track_id]
            k_req = int(tinfo.get("k_required", 1))
            is_stable = bool(tinfo.get("is_stable", True))
            if (policy.require_stable_track or k_req > 1) and not is_stable:
                det.status = "rejected"
                det.reject_reason = "UNSTABLE_TRACK"

    return detections, frame_status, frame_reason


def select_reject_threshold(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    max_error_rate: float = 0.05,
    split: str = "val",
) -> dict[str, Any]:
    """Choose the lowest threshold on `split='val'` keeping accepted errors <= `max_error_rate`.

    Refuses any `split != 'val'` with `PermissionError` so the held-out test split is never used
    for threshold tuning.
    """
    if split != "val":
        raise PermissionError(
            f"Rejection threshold selection is only permitted on split='val', got split={split!r}. "
            "Never tune thresholds on 'test' or 'train'."
        )
    if not (0.0 <= max_error_rate <= 1.0):
        raise ValueError(f"max_error_rate must be in [0, 1], got {max_error_rate}")

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.size == 0 or s.size != y.size:
        raise ValueError("Scores and labels must be non-empty and equal length.")

    n_total = int(s.size)
    candidates = sorted({float(v) for v in s})
    best: dict[str, Any] | None = None

    for thr in candidates:
        mask = s >= thr
        n_acc = int(np.count_nonzero(mask))
        if n_acc == 0:
            continue
        n_err = int(np.count_nonzero(y[mask] == 0))
        err_rate = float(n_err / n_acc)
        if err_rate <= max_error_rate + 1e-12:
            best = {
                "threshold": round(thr, 6),
                "coverage": round(float(n_acc / n_total), 6),
                "accepted_count": n_acc,
                "error_rate": round(err_rate, 6),
                "accepted_precision": round(1.0 - err_rate, 6),
                "max_error_rate": float(max_error_rate),
                "target_met": True,
                "split": split,
            }
            break

    if best is not None:
        return best

    # Fallback: no threshold achieves <= max_error_rate; pick highest threshold (strictest)
    thr_max = candidates[-1]
    mask = s >= thr_max
    n_acc = int(np.count_nonzero(mask))
    err_rate = float(np.count_nonzero(y[mask] == 0) / max(1, n_acc))
    return {
        "threshold": round(min(1.0, thr_max + 1e-4), 6),
        "coverage": 0.0,
        "accepted_count": 0,
        "error_rate": round(err_rate, 6),
        "accepted_precision": round(1.0 - err_rate, 6),
        "max_error_rate": float(max_error_rate),
        "target_met": False,
        "split": split,
    }
