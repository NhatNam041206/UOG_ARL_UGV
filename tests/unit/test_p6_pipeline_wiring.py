"""P6 wiring through the unified Pipeline: calibrator, reject policy, EMA, crops, video eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leafbot.confidence.calibrate import TemperatureCalibrator
from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.eval.video_eval import evaluate_video_stability
from leafbot.testing.synth import generate_synthetic_video


def _leafy_frame() -> Frame:
    """Seeded green-dominant texture: passes the frame gates (not blocked, sharp, not blown out).

    A black frame would correctly trip the CAMERA_BLOCKED gate, which would hide leaf-level rules.
    """
    rng = np.random.default_rng(7)
    img = rng.integers(60, 200, size=(480, 640, 3), dtype=np.uint8)
    img[..., 1] = rng.integers(120, 250, size=(480, 640), dtype=np.uint8)
    return Frame(
        image=img,
        frame_id=0,
        timestamp=0.0,
        session_id="t",
        camera_id="t",
    )


def _pipeline(
    tmp_path: Path,
    confidence: dict,
    tracker: dict | None = None,
    crops: dict | None = None,
) -> Pipeline:
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "image", "path": str(tmp_path / "unused.png")},
            "detector": {"type": "dummy"},  # fixed boxes with raw scores 0.92 and 0.35
            "tracker": tracker or {"type": "iou", "enabled": True},
            "confidence": confidence,
            "crops": crops or {"max_per_frame": 5},
            "sinks": [],
        }
    )
    return Pipeline(cfg)


def test_metadata_threshold_drives_leaf_decisions(tmp_path: Path) -> None:
    # Identity calibrator (T = 1) whose metadata carries a val-selected threshold of 0.5.
    cal_path = TemperatureCalibrator(1.0, meta={"selected_threshold": 0.5}).save(
        tmp_path / "cal.json"
    )
    pipe = _pipeline(tmp_path, {"calibrator": str(cal_path)})
    assert pipe.calibrator is not None
    assert pipe.reject_policy is not None
    assert pipe.reject_policy.accept_threshold == pytest.approx(0.5)

    result = pipe.process_frame(_leafy_frame())
    high, low = result.detections
    assert high.status == "accepted"
    assert high.score_cal == pytest.approx(0.92, abs=1e-6)
    assert high.track_id == 1
    assert low.status == "rejected"
    assert low.reject_reason == "LOW_SCORE"
    assert len(result.crops) == 1  # only the accepted leaf is cropped


def test_explicit_config_threshold_wins_over_calibrator_metadata(tmp_path: Path) -> None:
    cal_path = TemperatureCalibrator(1.0, meta={"selected_threshold": 0.5}).save(
        tmp_path / "cal.json"
    )
    pipe = _pipeline(tmp_path, {"calibrator": str(cal_path), "accept_threshold": 0.95})
    assert pipe.reject_policy is not None
    assert pipe.reject_policy.accept_threshold == pytest.approx(0.95)
    result = pipe.process_frame(_leafy_frame())
    # 0.92 < 0.95 -> LOW_SCORE; the explicit config value overrides the metadata 0.5.
    assert result.detections[0].reject_reason == "LOW_SCORE"


def test_without_calibrator_config_threshold_is_used(tmp_path: Path) -> None:
    pipe = _pipeline(tmp_path, {"accept_threshold": 0.55})
    assert pipe.calibrator is None
    assert pipe.reject_policy is not None
    assert pipe.reject_policy.accept_threshold == pytest.approx(0.55)
    result = pipe.process_frame(_leafy_frame())
    assert result.detections[0].status == "accepted"  # 0.92 >= 0.55
    assert result.detections[1].reject_reason == "LOW_SCORE"  # 0.35 < 0.55


def test_crop_cap_is_enforced_through_pipeline(tmp_path: Path) -> None:
    pipe = _pipeline(tmp_path, {"accept_threshold": 0.1}, crops={"max_per_frame": 1})
    result = pipe.process_frame(_leafy_frame())
    assert sum(d.status == "accepted" for d in result.detections) == 2
    assert len(result.crops) == 1


def test_ema_smoothing_is_applied_per_track_across_frames(tmp_path: Path) -> None:
    # Frame 1 and 2 use the same dummy boxes (matched by IoU). With a calibrator T = 1 the
    # calibrated score is the raw score, so the per-track EMA stays at 0.92 for the high leaf.
    cal_path = TemperatureCalibrator(1.0).save(tmp_path / "cal.json")
    pipe = _pipeline(tmp_path, {"calibrator": str(cal_path), "accept_threshold": 0.1})
    first = pipe.process_frame(_leafy_frame()).detections[0]
    second = pipe.process_frame(_leafy_frame()).detections[0]
    assert first.track_id == second.track_id == 1
    assert second.score_cal == pytest.approx(0.92, abs=1e-6)
    assert second.score_cal == pytest.approx(first.score_cal)


def test_video_eval_end_to_end_on_synthetic_clip(tmp_path: Path) -> None:
    clip = generate_synthetic_video(tmp_path / "clip.mp4", num_frames=12, fps=10.0)
    cfg = PipelineConfig.model_validate(
        {
            "detector": {"type": "classical_exg"},
            "tracker": {"type": "iou", "enabled": True, "iou_threshold": 0.3},
            "sinks": [],
        }
    )
    run_dir = tmp_path / "video_run"
    metrics = evaluate_video_stability(cfg, clip, out_dir=run_dir, dataset_version="synthetic")
    assert metrics["num_frames"] == 12
    assert metrics["tracker"] == "iou"
    assert metrics["backend"] == "classical_exg"
    assert 0.0 <= metrics["flicker_rate"] <= 1.0
    assert metrics["id_switches_per_100_frames"] >= 0.0
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "video_metrics.json").is_file()
