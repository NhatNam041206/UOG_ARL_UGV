"""P6.4 risk-coverage / AURC oracles and leaf/frame reject rules with reason codes."""

from __future__ import annotations

import numpy as np
import pytest

from leafbot.confidence.calibrate import TemperatureCalibrator
from leafbot.confidence.reject import (
    RejectPolicy,
    apply_confidence_and_reject,
    evaluate_frame_rejection,
    select_reject_threshold,
)
from leafbot.core.config import ConfidenceConfig
from leafbot.core.types import Detection, Frame
from leafbot.eval.risk_coverage import compute_risk_coverage


def _frame(quality: dict[str, float] | None = None) -> Frame:
    meta: dict[str, object] = {}
    if quality is not None:
        meta["quality"] = quality
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_id=0,
        timestamp=0.0,
        session_id="t",
        camera_id="t",
        meta=meta,
    )


def _det(score: float, *, truncated: bool = False, track_id: int | None = None) -> Detection:
    return Detection(
        box_xyxy=(100.0, 100.0, 160.0, 160.0),
        score_raw=score,
        truncated=truncated,
        track_id=track_id,
    )


# ---------------------------------------------------------------- risk-coverage / AURC


def test_aurc_matches_hand_computed_four_sample_example() -> None:
    # Sorted by score descending: y = [1, 0, 1, 0] -> errors e = [0, 1, 0, 1].
    # Prefix risks: k=1: 0/1 = 0; k=2: 1/2 = 0.5; k=3: 1/3; k=4: 2/4 = 0.5.
    # AURC = (0 + 0.5 + 1/3 + 0.5) / 4 = 1.333333 / 4 = 0.333333.
    # Oracle ordering puts both TPs first: errors [0, 0, 1, 1] -> risks [0, 0, 1/3, 1/2].
    # Optimal AURC = (0 + 0 + 1/3 + 1/2) / 4 = 0.208333. E-AURC = 0.125.
    rc = compute_risk_coverage([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0])
    assert rc["aurc"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert rc["optimal_aurc"] == pytest.approx(0.208333, abs=1e-6)
    assert rc["e_aurc"] == pytest.approx(0.125, abs=1e-6)
    assert rc["overall_error_rate"] == pytest.approx(0.5)
    assert rc["coverages"] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert rc["risks"] == pytest.approx([0.0, 0.5, 1.0 / 3.0, 0.5], abs=1e-6)


def test_aurc_with_tied_scores_uses_group_average() -> None:
    # Both scores tie at 0.5, so the two errors are averaged over the tie group: e = [0.5, 0.5].
    # Risks [0.5, 0.5] -> AURC = 0.5. Oracle (TP first): errors [0, 1] -> risks [0, 0.5]
    # -> optimal = 0.25. E-AURC = 0.25.
    rc = compute_risk_coverage([0.5, 0.5], [1, 0])
    assert rc["aurc"] == pytest.approx(0.5)
    assert rc["optimal_aurc"] == pytest.approx(0.25)
    assert rc["e_aurc"] == pytest.approx(0.25)


def test_aurc_perfect_ranking_has_zero_excess() -> None:
    rc = compute_risk_coverage([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert rc["e_aurc"] == pytest.approx(0.0, abs=1e-12)


def test_aurc_empty_input() -> None:
    rc = compute_risk_coverage([], [])
    assert rc["num_samples"] == 0
    assert rc["aurc"] == 0.0


def test_select_reject_threshold_hand_example() -> None:
    # Scores [0.9, 0.8, 0.7, 0.6, 0.5], labels [1, 1, 1, 0, 0], max error 5%.
    #   thr 0.5: accepts 5, errors 2 -> 0.40 (fail)
    #   thr 0.6: accepts 4, errors 1 -> 0.25 (fail)
    #   thr 0.7: accepts 3, errors 0 -> 0.00 (pass, lowest passing threshold)
    best = select_reject_threshold([0.9, 0.8, 0.7, 0.6, 0.5], [1, 1, 1, 0, 0], split="val")
    assert best["threshold"] == pytest.approx(0.7)
    assert best["coverage"] == pytest.approx(0.6)
    assert best["accepted_count"] == 3
    assert best["error_rate"] == 0.0
    assert best["target_met"] is True


def test_select_reject_threshold_reports_unmet_target() -> None:
    # Every threshold has at least one error above 5%: no accepted set meets the target.
    best = select_reject_threshold([0.9, 0.8, 0.7], [0, 0, 1], split="val")
    assert best["target_met"] is False
    assert best["coverage"] == 0.0


# ---------------------------------------------------------------- frame-level gates


def test_frame_gates_reason_codes() -> None:
    policy = RejectPolicy()
    # Camera blocked: no green (exg_frac 0) AND almost no texture (blur 1 < 5).
    assert evaluate_frame_rejection(
        _frame(
            {
                "exg_frac": 0.0,
                "blur_laplacian": 1.0,
                "overexposed_frac": 0.0,
                "mean_brightness": 100.0,
            }
        ),
        policy,
    ) == ("rejected", "CAMERA_BLOCKED")
    # Blurry but green: not blocked, just blurry.
    assert evaluate_frame_rejection(
        _frame(
            {
                "exg_frac": 0.2,
                "blur_laplacian": 2.0,
                "overexposed_frac": 0.0,
                "mean_brightness": 100.0,
            }
        ),
        policy,
    ) == ("rejected", "BLURRY_FRAME")
    # Overexposed fraction 0.6 > 0.50.
    assert evaluate_frame_rejection(
        _frame(
            {
                "exg_frac": 0.2,
                "blur_laplacian": 50.0,
                "overexposed_frac": 0.6,
                "mean_brightness": 100.0,
            }
        ),
        policy,
    ) == ("rejected", "OVEREXPOSED")
    # Brightness 5 < 10.
    assert evaluate_frame_rejection(
        _frame(
            {
                "exg_frac": 0.2,
                "blur_laplacian": 50.0,
                "overexposed_frac": 0.0,
                "mean_brightness": 5.0,
            }
        ),
        policy,
    ) == ("rejected", "UNDEREXPOSED")
    # Healthy frame.
    assert evaluate_frame_rejection(
        _frame(
            {
                "exg_frac": 0.2,
                "blur_laplacian": 50.0,
                "overexposed_frac": 0.0,
                "mean_brightness": 100.0,
            }
        ),
        policy,
    ) == ("ok", None)
    # Missing quality stats: no gate can fire.
    assert evaluate_frame_rejection(_frame(None), policy) == ("ok", None)


# ---------------------------------------------------------------- leaf-level rules


def test_low_score_threshold_and_boundary() -> None:
    cfg = ConfidenceConfig(accept_threshold=0.55)
    dets = [_det(0.6), _det(0.5), _det(0.55)]
    out, frame_status, reason = apply_confidence_and_reject(dets, _frame(), cfg)
    assert frame_status == "ok" and reason is None
    assert [d.status for d in out] == ["accepted", "rejected", "accepted"]
    assert out[1].reject_reason == "LOW_SCORE"


def test_calibrator_is_applied_before_threshold_with_hand_value() -> None:
    # T = 2: raw 0.8 -> 2/3 = 0.666667 (kept at 0.55); raw 0.5 -> sigmoid(0) = 0.5 (LOW_SCORE).
    cal = TemperatureCalibrator(2.0)
    cfg = ConfidenceConfig(accept_threshold=0.55)
    out, _, _ = apply_confidence_and_reject([_det(0.8), _det(0.5)], _frame(), cfg, calibrator=cal)
    assert out[0].score_cal == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert out[0].status == "accepted"
    assert out[1].score_cal == pytest.approx(0.5, abs=1e-6)
    assert out[1].reject_reason == "LOW_SCORE"


def test_truncated_rule_is_policy_controlled() -> None:
    cfg = ConfidenceConfig(accept_threshold=0.55)
    keep, _, _ = apply_confidence_and_reject([_det(0.9, truncated=True)], _frame(), cfg)
    assert keep[0].status == "accepted"  # default reject_truncated=False

    policy = RejectPolicy(accept_threshold=0.55, reject_truncated=True)
    out, _, _ = apply_confidence_and_reject(
        [_det(0.9, truncated=True)], _frame(), cfg, reject_policy=policy
    )
    assert out[0].reject_reason == "TRUNCATED"


def test_unstable_track_is_rejected_until_k_of_n_is_met() -> None:
    cfg = ConfidenceConfig(accept_threshold=0.55)
    frame = _frame()
    frame.meta["tracks"] = {
        7: {"k_required": 3, "is_stable": False},
        8: {"k_required": 3, "is_stable": True},
    }
    dets = [_det(0.9, track_id=7), _det(0.9, track_id=8)]
    out, _, _ = apply_confidence_and_reject(dets, frame, cfg)
    assert out[0].reject_reason == "UNSTABLE_TRACK"
    assert out[1].status == "accepted"


def test_frame_rejection_overrides_accepted_leaves() -> None:
    cfg = ConfidenceConfig(accept_threshold=0.55)
    frame = _frame(
        {"exg_frac": 0.0, "blur_laplacian": 1.0, "overexposed_frac": 0.0, "mean_brightness": 100.0}
    )
    out, frame_status, reason = apply_confidence_and_reject([_det(0.95)], frame, cfg)
    assert (frame_status, reason) == ("rejected", "CAMERA_BLOCKED")
    assert out[0].status == "rejected"
    assert out[0].reject_reason == "CAMERA_BLOCKED"
