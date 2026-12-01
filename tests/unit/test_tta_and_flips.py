"""Unit tests for P5.3 TTA wrapper, F0-F3 training flip configs, and P5.4 sweep YAMLs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import DETECTORS, PREPROCESSORS, ROIS, register_builtin_plugins
from leafbot.core.types import Detection, Frame
from leafbot.detectors.tta import (
    FlipAugConfig,
    unflip_box_horizontal,
    unflip_detections_horizontal,
)
from leafbot.postprocess.merge import compute_iou
from leafbot.testing.synth import generate_soil_background, generate_synthetic_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_asymmetric_leaf_frame(
    center: tuple[int, int] = (110, 180),
    *,
    width: int = 640,
    height: int = 480,
) -> tuple[Frame, tuple[float, float, float, float]]:
    rng = np.random.default_rng(99)
    img = generate_soil_background(rng, width=width, height=height)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, center, (36, 20), 15.0, 0, 360, 255, thickness=-1)
    ys, xs = np.nonzero(mask)
    img[ys, xs] = (30, 190, 40)
    gt_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="s01", camera_id="cam0")
    return frame, gt_box


@pytest.mark.parametrize("merge_method", ["wbf", "nms"])
def test_tta_flipped_image_gives_mirrored_boxes_before_merge(merge_method: str) -> None:
    """P5.3 Done when: flipped image produces mirrored boxes before unflip and merge."""
    register_builtin_plugins()
    assert "tta" in DETECTORS

    width = 640
    frame, gt_box = _make_asymmetric_leaf_frame(center=(110, 180), width=width, height=480)
    tta = DETECTORS.create(
        "tta",
        {
            "type": "tta",
            "base_detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "enabled": True,
            "horizontal_flip": True,
            "merge_method": merge_method,
            "merge_iou": 0.55,
        },
    )
    tta.load({})

    orig_dets, raw_flip_dets, unflipped_dets, merged_dets = tta.detect_views(frame)
    assert len(orig_dets) == 1
    assert len(raw_flip_dets) == 1
    assert len(unflipped_dets) == 1
    assert len(merged_dets) == 1

    orig_box = orig_dets[0].box_xyxy
    raw_flip_box = raw_flip_dets[0].box_xyxy

    # Before merge, raw detection on the flipped image MUST sit at mirrored X coordinates
    expected_mirrored = (width - orig_box[2], orig_box[1], width - orig_box[0], orig_box[3])
    assert abs(raw_flip_box[0] - expected_mirrored[0]) <= 2.0
    assert abs(raw_flip_box[2] - expected_mirrored[2]) <= 2.0
    assert abs(raw_flip_box[1] - expected_mirrored[1]) <= 2.0
    assert abs(raw_flip_box[3] - expected_mirrored[3]) <= 2.0

    # After unflip and merge, box aligns tightly with original GT box
    assert compute_iou(unflipped_dets[0].box_xyxy, orig_box) > 0.95
    assert compute_iou(merged_dets[0].box_xyxy, gt_box) > 0.85

    # Determinism check
    batch1 = tta.detect([frame])
    batch2 = tta.detect([frame])
    assert len(batch1[0]) == len(batch2[0]) == 1
    assert batch1[0][0].box_xyxy == batch2[0][0].box_xyxy
    assert batch1[0][0].score_raw == batch2[0][0].score_raw


def test_tta_disabled_t0_and_mask_unflip_and_strict_config() -> None:
    """T0 passes through base detector; mask unflip mirrors pixels; bad configs fail."""
    register_builtin_plugins()
    frame, _ = _make_asymmetric_leaf_frame()

    t0 = DETECTORS.create(
        "tta",
        {
            "type": "tta",
            "base_detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "enabled": False,
        },
    )
    base = DETECTORS.create("classical_exg", {"type": "classical_exg", "variant": "exg_otsu"})
    assert [d.box_xyxy for d in t0.detect([frame])[0]] == [
        d.box_xyxy for d in base.detect([frame])[0]
    ]
    assert t0.info()["tta"]["enabled"] is False

    # Mask horizontal unflip check
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:5, 1:4] = True
    det = Detection(box_xyxy=(1.0, 2.0, 4.0, 5.0), score_raw=0.8, mask=mask)
    unflipped = unflip_detections_horizontal([det], width=20)
    assert unflipped[0].box_xyxy == unflip_box_horizontal((1.0, 2.0, 4.0, 5.0), 20)
    assert unflipped[0].box_xyxy == (16.0, 2.0, 19.0, 5.0)
    assert unflipped[0].mask is not None
    assert unflipped[0].mask[3, 17] and not unflipped[0].mask[3, 2]

    # Strict config rejects unknown keys and nested TTA
    with pytest.raises(ValidationError):
        DETECTORS.validate_config("tta", {"type": "tta", "bogus": True})
    with pytest.raises(ValidationError):
        DETECTORS.validate_config("tta", {"type": "tta", "base_detector": {"type": "tta"}})


def test_tta_runs_in_unified_pipeline(tmp_path: Path) -> None:
    """`tta` detector runs cleanly inside Pipeline via PipelineConfig."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth",
        seed=3,
        num_train=1,
        num_val=1,
        num_negatives=0,
        video_seconds=0.2,
    )
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "image", "path": str(synth.sample_image)},
            "detector": {
                "type": "tta",
                "base_detector": {"type": "classical_exg", "variant": "exg_otsu"},
                "enabled": True,
            },
            "sinks": [],
        }
    )
    results = Pipeline(cfg).run()
    assert len(results) == 1
    assert results[0].backend.startswith("tta(")


def test_flip_train_configs_f0_to_f3_valid() -> None:
    """All four F0-F3 training flip configs validate strictly against FlipAugConfig."""
    expected = {
        "f0_no_flip.yaml": ("F0", 0.0, 0.0, False),
        "f1_hflip.yaml": ("F1", 0.5, 0.0, False),
        "f2_hvflip.yaml": ("F2", 0.5, 0.5, False),
        "f3_hvflip_rot90.yaml": ("F3", 0.5, 0.5, True),
    }
    for fname, (name, fliplr, flipud, rot90) in expected.items():
        path = REPO_ROOT / "configs" / "train" / fname
        assert path.is_file(), f"Missing flip config: {path}"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = FlipAugConfig.model_validate(raw)
        assert (cfg.name, cfg.fliplr, cfg.flipud, cfg.rot90) == (name, fliplr, flipud, rot90)


def test_sweep_yaml_configs_s3_s4_s5_reference_registered_plugins() -> None:
    """S3, S4, and S5 sweep YAML configs parse cleanly and reference valid registered plugins."""
    register_builtin_plugins()

    s3 = yaml.safe_load(
        (REPO_ROOT / "configs" / "sweeps" / "s3_preprocess.yaml").read_text(encoding="utf-8")
    )
    assert s3["split"] == "val"
    for method in s3["vary"]["preprocess.method"]:
        assert method in PREPROCESSORS

    s4 = yaml.safe_load(
        (REPO_ROOT / "configs" / "sweeps" / "s4_roi.yaml").read_text(encoding="utf-8")
    )
    assert s4["split"] == "val"
    for roi_cfg in s4["vary"]["roi"]:
        assert roi_cfg["type"] in ROIS
        ROIS.validate_config(roi_cfg["type"], roi_cfg)

    s5 = yaml.safe_load(
        (REPO_ROOT / "configs" / "sweeps" / "s5_flip.yaml").read_text(encoding="utf-8")
    )
    assert s5["split"] == "val"
    for rel_flip in s5["vary"]["train.flip_config"]:
        assert (REPO_ROOT / rel_flip).is_file()
