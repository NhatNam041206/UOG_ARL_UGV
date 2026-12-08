"""Unit tests for training-free LeafnessGuard, config, overlay, and L1 default-off safety."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.confidence.leafness_guard import (
    LeafnessGuard,
    LeafnessGuardConfig,
    NoOpGuard,
    NoOpGuardConfig,
)
from leafbot.core.config import PipelineConfig, load_config
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import GUARDS, register_builtin_plugins
from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.sinks.jsonl import OUTPUT_SCHEMA_VERSION
from leafbot.sinks.overlay import render_overlay

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_scene_with_green_yellow_and_wall() -> tuple[
    Frame,
    Detection,
    Detection,
    Detection,
]:
    img = np.full((480, 640, 3), (185, 185, 190), dtype=np.uint8)  # smooth gray indoor wall
    # 1. Healthy green textured leaf
    cv2.ellipse(img, (140, 220), (85, 45), 10, 0, 360, (35, 155, 45), thickness=-1)
    for dy in (-20, 0, 20):
        cv2.line(img, (70, 220 + dy), (210, 220 + dy), (55, 200, 65), thickness=2)
    # 2. Severely yellowed / rust-orange diseased coffee leaf (non-green!)
    cv2.ellipse(img, (440, 220), (80, 42), -12, 0, 360, (35, 145, 195), thickness=-1)  # rust-yellow
    for dy in (-18, 0, 18):
        cv2.line(img, (375, 220 + dy), (505, 220 + dy), (25, 95, 165), thickness=2)

    frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="s1", camera_id="c0")
    det_green = Detection(box_xyxy=(50.0, 165.0, 230.0, 275.0), score_raw=0.85, score_cal=0.85)
    det_diseased = Detection(box_xyxy=(355.0, 170.0, 525.0, 270.0), score_raw=0.80, score_cal=0.80)
    det_wall = Detection(box_xyxy=(240.0, 20.0, 340.0, 120.0), score_raw=0.60, score_cal=0.60)
    return frame, det_green, det_diseased, det_wall


def test_guard_registry_and_strict_config_validation() -> None:
    register_builtin_plugins()
    assert "leafness" in GUARDS
    assert "none" in GUARDS

    cfg = LeafnessGuardConfig()
    assert cfg.enabled is False  # default OFF for AC-GUARD-04
    assert cfg.type == "leafness"

    with pytest.raises(ValidationError):
        LeafnessGuardConfig(tau_reject=0.8, tau_accept=0.5)
    with pytest.raises(ValidationError):
        LeafnessGuardConfig(hsv_h_min=90, hsv_h_max=20)
    with pytest.raises(ValidationError):
        LeafnessGuardConfig(unknown_key=123)  # type: ignore[call-arg]

    noop = NoOpGuard(NoOpGuardConfig())
    frame, det_green, _, _ = _make_scene_with_green_yellow_and_wall()
    assert noop.evaluate([det_green], frame) == [det_green]


def test_guard_soft_components_protect_diseased_leaves_and_penalize_wall() -> None:
    frame, det_green, det_diseased, det_wall = _make_scene_with_green_yellow_and_wall()
    guard = LeafnessGuard(LeafnessGuardConfig(enabled=True, use_temporal=False))

    v_green = guard.score_detection(det_green, frame)
    v_diseased = guard.score_detection(det_diseased, frame)
    v_wall = guard.score_detection(det_wall, frame)

    # Soft dual-zone color keeps BOTH green AND rust-yellow diseased leaves high!
    assert v_green.features.color_score > 0.80
    assert v_diseased.features.color_score > 0.80
    assert v_wall.features.color_score < 0.25

    # Cheap texture cue distinguishes veined leaf from smooth wall
    assert v_green.features.texture_score > v_wall.features.texture_score
    assert v_diseased.features.texture_score > v_wall.features.texture_score

    # Combined leafness accepts both real leaves and rejects/flags the smooth gray wall
    assert v_green.status == "accepted"
    assert v_diseased.status == "accepted"
    assert v_wall.status in ("rejected", "uncertain")
    assert v_wall.leafness_score < v_diseased.leafness_score < v_green.leafness_score + 0.1


def test_guard_switchable_component_toggles() -> None:
    frame, det_green, _, det_wall = _make_scene_with_green_yellow_and_wall()
    g_no_color = LeafnessGuard(
        LeafnessGuardConfig(
            enabled=True,
            use_detector_score=True,
            use_box_plausibility=False,
            use_foliar_color=False,
            use_texture_cue=False,
            use_temporal=False,
        )
    )
    f_green = g_no_color.extract_features(det_green, frame)
    f_wall = g_no_color.extract_features(det_wall, frame)
    assert f_green.box_score == 0.5 and f_wall.box_score == 0.5
    assert f_green.color_score == 0.5 and f_wall.color_score == 0.5
    assert f_green.texture_score == 0.5 and f_wall.texture_score == 0.5
    assert f_green.det_score == pytest.approx(0.85)
    assert f_wall.det_score == pytest.approx(0.60)


def test_guard_temporal_min_hits_and_ema() -> None:
    frame, det_green, _, _ = _make_scene_with_green_yellow_and_wall()
    det_green.track_id = 7
    guard = LeafnessGuard(
        LeafnessGuardConfig(
            enabled=True,
            use_temporal=True,
            min_hits=2,
            ema_alpha=0.5,
            tau_reject=0.30,
            tau_accept=0.50,
        )
    )

    # Frame 1: hits=1 < min_hits=2 -> marked uncertain (UNSTABLE_TRACK)
    frame.meta["tracks"] = {7: {"hits": 1, "misses": 0}}
    d1 = Detection(box_xyxy=det_green.box_xyxy, score_raw=0.85, score_cal=0.85, track_id=7)
    guard.evaluate([d1], frame)
    assert d1.status == "uncertain"
    assert d1.reject_reason == "UNSTABLE_TRACK"

    # Frame 2: hits=2 >= min_hits=2 -> accepted
    frame.meta["tracks"] = {7: {"hits": 2, "misses": 0}}
    d2 = Detection(box_xyxy=det_green.box_xyxy, score_raw=0.85, score_cal=0.85, track_id=7)
    guard.evaluate([d2], frame)
    assert d2.status == "accepted"
    assert d2.reject_reason is None

    guard.reset()
    assert guard._track_ema == {}


def test_overlay_renders_guard_rejected_grey_and_uncertain_orange() -> None:
    frame, det_green, det_diseased, det_wall = _make_scene_with_green_yellow_and_wall()
    det_green.status = "accepted"
    det_diseased.status = "uncertain"
    det_diseased.reject_reason = "LOW_LEAFNESS"
    det_wall.status = "rejected"
    det_wall.reject_reason = "NON_LEAF_GUARD"

    res = FrameResult(
        frame=frame,
        detections=[det_green, det_diseased, det_wall],
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 12.0},
        backend="openvino-cpu",
    )
    canvas = render_overlay(res)
    # Check box border colors drawn on top edge of each box
    assert tuple(int(c) for c in canvas[165, 100]) == (0, 200, 0)  # green accepted
    assert tuple(int(c) for c in canvas[170, 400]) == (0, 165, 255)  # orange uncertain
    assert tuple(int(c) for c in canvas[120, 280]) == (140, 140, 140)  # grey guard-rejected


def test_default_off_keeps_v1_configs_and_schema_unchanged(tmp_path: Path) -> None:
    """AC-GUARD-04: existing configs default to guard.enabled=False and keep schema=1 unchanged."""
    for rel in (
        "configs/pipeline/sample_onnx_cpu.yaml",
        "configs/pipeline/v2_l1_cpu_fast.yaml",
    ):
        cfg = load_config(REPO_ROOT / rel, PipelineConfig)
        assert cfg.guard.enabled is False

    in_dir = tmp_path / "imgs"
    in_dir.mkdir()
    frame, _, _, _ = _make_scene_with_green_yellow_and_wall()
    cv2.imwrite(str(in_dir / "f0.png"), frame.image)

    out_off = tmp_path / "out_off"
    cfg_off = PipelineConfig.model_validate(
        {
            "source": {"type": "folder", "path": str(in_dir)},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": {"type": "dummy"},
            "tracker": {"type": "none", "enabled": False},
            "confidence": {"accept_threshold": 0.5},
            "sinks": [{"type": "jsonl", "path": str(out_off), "filename": "results.jsonl"}],
            "mode": "sync",
        }
    )
    res_off = Pipeline(cfg_off).run(max_frames=1)
    assert "guard" not in res_off[0].timings_ms
    assert "guard" not in res_off[0].frame.meta
    rec = json.loads((out_off / "results.jsonl").read_text(encoding="utf-8").strip())
    assert rec["schema"] == OUTPUT_SCHEMA_VERSION == 1


def test_webcam_openvino_guard_yaml_loads_strictly() -> None:
    from leafbot.core.config import load_config

    cfg_path = Path("configs/pipeline/webcam_openvino_guard.yaml")
    cfg = load_config(cfg_path, PipelineConfig)
    assert isinstance(cfg.guard, LeafnessGuardConfig)
    assert cfg.guard.enabled is True
    assert cfg.guard.use_temporal is True
    assert cfg.guard.min_hits == 2
    assert cfg.guard.bias == pytest.approx(-12.8823)
    assert cfg.guard.tau_accept == pytest.approx(0.1893)
    assert cfg.detector.type == "openvino"
    assert cfg.sinks[0].type == "overlay"
