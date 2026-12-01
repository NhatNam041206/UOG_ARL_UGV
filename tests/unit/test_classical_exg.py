"""Unit tests for P3.1 classical vegetation detectors (C0) and postprocess box merging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pytest

from leafbot.core.types import Detection, Frame
from leafbot.detectors.classical_exg import ClassicalExgConfig, ClassicalExgDetector
from leafbot.postprocess.merge import compute_iou, nms_detections, wbf_detections
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import (
    generate_soil_background,
    generate_synthetic_frame,
    generate_synthetic_video,
)


@pytest.mark.parametrize("variant", ["exg_otsu", "exg_exr", "hsv", "watershed"])
def test_all_four_classical_variants_detect_synthetic_leaves_and_skip_soil(
    variant: Literal["exg_otsu", "exg_exr", "hsv", "watershed"],
) -> None:
    """All 4 C0 variants detect green leaves on brown soil and stay quiet on soil negatives."""
    rng = np.random.default_rng(42)
    img_leaves, gt_boxes = generate_synthetic_frame(rng, width=640, height=480, num_leaves=3)
    img_soil = generate_soil_background(np.random.default_rng(7), width=640, height=480)

    det = ClassicalExgDetector(ClassicalExgConfig(variant=variant))
    det.load({})
    det.warmup(2)

    frame_pos = Frame(image=img_leaves, frame_id=0, timestamp=0.0, session_id="s", camera_id="c")
    frame_neg = Frame(image=img_soil, frame_id=1, timestamp=0.1, session_id="s", camera_id="c")

    dets_pos, dets_neg = det.detect([frame_pos, frame_neg])
    assert len(dets_pos) >= 1
    assert len(gt_boxes) == 3
    for d in dets_pos:
        x1, y1, x2, y2 = d.box_xyxy
        assert 0.0 <= x1 < x2 <= 640.0
        assert 0.0 <= y1 < y2 <= 480.0
        assert 0.0 < d.score_raw <= 1.0
    assert len(dets_neg) == 0


def test_watershed_splits_touching_leaves() -> None:
    """Watershed variant separates two overlapping green circles into two detections."""
    img = np.full((300, 400, 3), (45, 70, 105), dtype=np.uint8)
    cv2.circle(img, (150, 150), 48, (30, 185, 40), -1)
    cv2.circle(img, (225, 150), 48, (30, 185, 40), -1)

    det = ClassicalExgDetector(ClassicalExgConfig(variant="watershed", watershed_dist_ratio=0.45))
    frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="s", camera_id="c")
    results = det.detect([frame])[0]
    assert len(results) == 2


def test_classical_exg_runs_at_least_30_fps_on_cpu(tmp_path: Path) -> None:
    """P3.1 Done when: classical baseline runs on sample video at >= 30 FPS on CPU."""
    video_path = generate_synthetic_video(
        tmp_path / "sample.mp4", seed=42, num_frames=50, fps=10.0, width=640, height=480
    )
    frames = list(VideoSource(VideoSourceConfig(path=str(video_path))))
    det = ClassicalExgDetector(ClassicalExgConfig(variant="exg_otsu"))
    det.warmup(5)

    t0 = time.perf_counter()
    for frame in frames:
        det.detect([frame])
    elapsed_s = time.perf_counter() - t0
    fps = len(frames) / elapsed_s
    assert fps >= 30.0, f"Expected >= 30 FPS on CPU, got {fps:.1f} FPS"


def test_postprocess_nms_and_wbf() -> None:
    """NMS suppresses overlapping duplicates; WBF fuses overlapping boxes by weighted average."""
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0

    dets = [
        Detection(box_xyxy=(10.0, 10.0, 110.0, 110.0), score_raw=0.9),
        Detection(box_xyxy=(14.0, 12.0, 112.0, 112.0), score_raw=0.7),
        Detection(box_xyxy=(300.0, 300.0, 380.0, 380.0), score_raw=0.8),
    ]

    kept = nms_detections(dets, iou_threshold=0.6)
    assert len(kept) == 2
    assert kept[0].score_raw == 0.9

    fused = wbf_detections(dets, iou_threshold=0.55, num_models=2)
    assert len(fused) == 2
    assert 10.0 < fused[0].box_xyxy[0] < 14.0
