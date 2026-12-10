"""Unit tests for L2-L4 scaffolding, orphan-stage guards, RLE, GrabCut, SAM, and L3 pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from leafbot.core.config import PipelineConfig, load_config
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import CLASSIFIERS, HEALTH, SEGMENTERS, register_builtin_plugins
from leafbot.core.rle import decode_mask_rle, encode_mask_rle, mask_to_polygon
from leafbot.segmenters.grabcut import GrabCutSegmenter, GrabCutSegmenterConfig
from leafbot.segmenters.sam_box import (
    SAM_WEIGHTS_ENV,
    SamBoxSegmenter,
    SamBoxSegmenterConfig,
    resolve_sam_weights_path,
)
from leafbot.sinks.jsonl import OUTPUT_SCHEMA_V2, OUTPUT_SCHEMA_VERSION, frame_result_to_record
from leafbot.sinks.overlay import render_overlay

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_local_sam_weights(filename: str, env_override: str) -> Path | None:
    """Locate local external SAM weights without copying into `models/` or downloading."""
    for env_name in (env_override, SAM_WEIGHTS_ENV):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            cand = Path(raw).expanduser()
            if cand.is_file() and (env_name == env_override or cand.name == filename):
                return cand
    for cand in (
        REPO_ROOT.parent / "weights_ext" / "sam" / filename,
        REPO_ROOT / "weights_ext" / "sam" / filename,
        REPO_ROOT / "models" / filename,
    ):
        if cand.is_file():
            return cand
    return None


MOBILE_SAM_WEIGHTS = _find_local_sam_weights("mobile_sam.pt", "LEAFBOT_MOBILE_SAM_WEIGHTS")
SAM21_WEIGHTS = _find_local_sam_weights("sam2.1_t.pt", "LEAFBOT_SAM21_WEIGHTS")


def _make_synthetic_leaf_scene() -> tuple[
    np.ndarray, np.ndarray, tuple[float, float, float, float]
]:
    """Build a textured non-green background with a distinct green elliptical coffee leaf."""
    rng = np.random.default_rng(7)
    h, w = 240, 320
    # Warm earthy soil/wood background (brown/grey with light texture)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = rng.integers(85, 115, size=(h, w), dtype=np.uint8)  # B
    bg[:, :, 1] = rng.integers(95, 125, size=(h, w), dtype=np.uint8)  # G
    bg[:, :, 2] = rng.integers(125, 160, size=(h, w), dtype=np.uint8)  # R

    gt_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(gt_u8, (160, 120), (62, 34), -18, 0, 360, 1, -1)
    gt_mask = gt_u8 > 0

    img = bg.copy()
    # Natural green leaf shading + midrib vein
    img[gt_mask, 0] = 35
    img[gt_mask, 1] = 155
    img[gt_mask, 2] = 45
    cv2.line(img, (105, 138), (215, 102), (55, 195, 75), 2)

    ys, xs = np.nonzero(gt_mask)
    box = (
        float(xs.min() - 6),
        float(ys.min() - 6),
        float(xs.max() + 6),
        float(ys.max() + 6),
    )
    return img, gt_mask, box


def test_registries_and_demo_config_load() -> None:
    register_builtin_plugins()
    for name in ("none", "dummy_classifier", "passthrough_coffee"):
        assert name in CLASSIFIERS
    for name in ("none", "dummy_segmenter", "classical_grabcut", "sam_box"):
        assert name in SEGMENTERS
    for name in ("none", "dummy_health"):
        assert name in HEALTH

    cfg = load_config(REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_l3_demo.yaml")
    assert cfg.level == "L3"
    assert cfg.detector.type == "openvino"
    assert cfg.classifier.type == "passthrough_coffee"
    assert cfg.segmenter.type == "classical_grabcut"
    assert cfg.schedule.every_n_frames == 15
    assert cfg.schedule.on_new_track is True

    sam_cfg = load_config(REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_l3_mobilesam.yaml")
    assert sam_cfg.level == "L3"
    assert sam_cfg.detector.type == "openvino"
    assert sam_cfg.classifier.type == "passthrough_coffee"
    assert sam_cfg.segmenter.type == "sam_box"
    assert sam_cfg.segmenter.weights == "weights_ext/sam/mobile_sam.pt"
    assert sam_cfg.schedule.every_n_frames == 15
    assert sam_cfg.schedule.on_new_track is True


@pytest.mark.parametrize(
    ("raw_cfg", "match_text"),
    [
        ({"level": "L2"}, "classifier"),
        ({"level": "L3", "classifier": {"type": "passthrough_coffee"}}, "segmenter"),
        (
            {
                "level": "L4",
                "classifier": {"type": "passthrough_coffee"},
                "segmenter": {"type": "classical_grabcut"},
            },
            "health",
        ),
        ({"level": "L1", "classifier": {"type": "passthrough_coffee"}}, "Orphan stage"),
        ({"level": "L1", "segmenter": {"type": "classical_grabcut"}}, "Orphan stage"),
        (
            {
                "level": "L2",
                "classifier": {"type": "passthrough_coffee"},
                "segmenter": {"type": "classical_grabcut"},
            },
            "Orphan stage",
        ),
        (
            {
                "level": "L3",
                "classifier": {"type": "passthrough_coffee"},
                "segmenter": {"type": "classical_grabcut"},
                "health": {"type": "dummy_health"},
            },
            "Orphan stage",
        ),
    ],
)
def test_orphan_stage_and_prerequisite_guards(raw_cfg: dict[str, Any], match_text: str) -> None:
    with pytest.raises(ValueError, match=match_text):
        PipelineConfig.model_validate(raw_cfg)


def test_rle_round_trip_and_polygon() -> None:
    # Empty mask
    empty = np.zeros((20, 30), dtype=bool)
    assert np.array_equal(decode_mask_rle(encode_mask_rle(empty)), empty)
    assert mask_to_polygon(empty) == []

    # Full mask (starts with 1 -> leading zero run in COCO RLE)
    full = np.ones((15, 17), dtype=bool)
    rle_full = encode_mask_rle(full)
    assert rle_full["counts"][0] == 0
    assert np.array_equal(decode_mask_rle(rle_full), full)

    # Arbitrary synthetic leaf mask
    _, gt_mask, _ = _make_synthetic_leaf_scene()
    rle = encode_mask_rle(gt_mask)
    decoded = decode_mask_rle(rle)
    assert decoded.dtype == np.bool_
    assert np.array_equal(decoded, gt_mask)
    poly = mask_to_polygon(gt_mask)
    assert len(poly) >= 6


def test_grabcut_segmenter_iou_above_0_8_on_synthetic_leaf() -> None:
    img, gt_mask, box = _make_synthetic_leaf_scene()
    seg = GrabCutSegmenter(GrabCutSegmenterConfig())
    results = seg.segment(img, [box])
    assert len(results) == 1
    res = results[0]

    assert res.status == "accepted"
    assert res.reason is None
    assert res.leaf_area_px > 200
    assert res.rle is not None
    assert np.array_equal(decode_mask_rle(res.rle), res.mask)

    inter = int((res.mask & gt_mask).sum())
    union = int((res.mask | gt_mask).sum())
    iou = inter / max(1, union)
    assert iou > 0.80, f"Expected GrabCut IoU > 0.80 on synthetic leaf, got {iou:.3f}"

    # Reject thresholds trigger explicit reasons
    strict_area = GrabCutSegmenter(GrabCutSegmenterConfig(min_leaf_area_px=999_999))
    r_small = strict_area.segment(img, [box])[0]
    assert r_small.status == "rejected"
    assert r_small.reason == "SMALL_MASK_AREA"

    strict_qual = GrabCutSegmenter(GrabCutSegmenterConfig(min_mask_quality=0.99))
    r_lowq = strict_qual.segment(img, [box])[0]
    assert r_lowq.status == "rejected"
    assert r_lowq.reason == "LOW_MASK_QUALITY"


def test_sam_box_refuses_missing_weights_without_downloading(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist_mobile_sam.pt"
    seg = SamBoxSegmenter(SamBoxSegmenterConfig(weights=str(missing), device="cpu"))
    with pytest.raises(FileNotFoundError, match="Automatic downloading is disabled"):
        seg.load({})
    assert not missing.exists()


def test_sam_box_resolves_env_var_for_weights_ext_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pt = tmp_path / "custom_sam.pt"
    fake_pt.write_bytes(b"stub")
    monkeypatch.setenv(SAM_WEIGHTS_ENV, str(fake_pt))
    resolved = resolve_sam_weights_path("weights_ext/sam/mobile_sam.pt", repo_root=tmp_path)
    assert resolved == fake_pt
    # Explicit missing absolute path is NEVER silently overridden by LEAFBOT_SAM_WEIGHTS
    missing = tmp_path / "explicit_missing.pt"
    assert resolve_sam_weights_path(str(missing), repo_root=tmp_path) == missing


@pytest.mark.parametrize(
    ("label", "weights_path"),
    [
        ("mobile_sam", MOBILE_SAM_WEIGHTS),
        ("sam2.1_t", SAM21_WEIGHTS),
    ],
)
def test_sam_box_real_weights_smoke(label: str, weights_path: Path | None) -> None:
    if weights_path is None or not weights_path.is_file():
        pytest.skip(f"Local SAM weights ({label}) absent; no auto-download.")
    img, gt_mask, box = _make_synthetic_leaf_scene()
    seg = SamBoxSegmenter(SamBoxSegmenterConfig(weights=str(weights_path), device="cpu"))
    seg.load({})
    seg.warmup(1)
    res = seg.segment(img, [box])
    assert len(res) == 1
    m = res[0]
    assert m.status == "accepted"
    assert m.reason is None
    assert m.leaf_area_px > 200
    assert m.mask_quality >= 0.5
    assert m.rle is not None
    assert np.array_equal(decode_mask_rle(m.rle), m.mask)
    inter = int((m.mask & gt_mask).sum())
    union = int((m.mask | gt_mask).sum())
    iou = inter / max(1, union)
    assert iou > 0.80, f"Expected {label} IoU > 0.80 on synthetic leaf, got {iou:.3f}"
    assert seg.last_encode_ms is not None and seg.last_encode_ms > 0.0
    assert seg.last_decode_ms is not None and seg.last_decode_ms > 0.0
    assert seg.last_decode_ms < seg.last_encode_ms


def test_l3_pipeline_schedule_cache_schema2_and_overlay_toggle(tmp_path: Path) -> None:
    img, gt_mask, box = _make_synthetic_leaf_scene()
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    for idx in range(5):
        cv2.imwrite(str(img_dir / f"f_{idx:03d}.png"), img)

    out_jsonl = tmp_path / "l3_results.jsonl"
    cfg = PipelineConfig.model_validate(
        {
            "level": "L3",
            "source": {"type": "folder", "path": str(img_dir)},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": {"type": "dummy", "boxes": [box], "scores": [0.92], "conf": 0.1},
            "tracker": {"type": "iou", "enabled": True},
            "confidence": {"accept_threshold": 0.5},
            "classifier": {"type": "passthrough_coffee"},
            "segmenter": {"type": "classical_grabcut", "iters": 2},
            "schedule": {"every_n_frames": 3, "on_new_track": True, "max_leaves_per_frame": 5},
            "sinks": [{"type": "jsonl", "path": str(out_jsonl)}],
            "mode": "sync",
        }
    )

    seg_calls = 0
    pipe = Pipeline(cfg, warmup_frames=0)
    orig_segment = pipe.segmenter.segment

    def _counting_segment(frame_bgr: np.ndarray, boxes: list[Any]) -> list[Any]:
        nonlocal seg_calls
        seg_calls += 1
        return orig_segment(frame_bgr, boxes)

    pipe.segmenter.segment = _counting_segment
    results = pipe.run()

    assert len(results) == 5
    # Frame 0 (new track) + Frame 3 (every_n_frames=3) => exactly 2 segmenter calls for 5 frames!
    assert seg_calls == 2

    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5
    r0 = lines[0]
    assert r0["schema"] == OUTPUT_SCHEMA_V2 == 2
    assert r0["level"] == "L3"
    assert r0["segmenter"] == "classical_grabcut"
    assert r0["classifier"] == "passthrough_coffee"
    leaf0 = r0["leaves"][0]
    assert leaf0["species"] == "coffee"
    assert leaf0["species_conf"] is None
    assert leaf0["species_demo"] is True
    assert leaf0["leaf_area_px"] > 200
    assert leaf0["mask_quality"] > 0.15
    assert "mask_rle" in leaf0
    assert np.array_equal(decode_mask_rle(leaf0["mask_rle"]), results[0].detections[0].mask)
    assert leaf0["cache_age_frames"] == 0
    # Frame 1 reused the cached heavy result
    assert lines[1]["leaves"][0]["cache_age_frames"] == 1
    # Frame 3 refreshed
    assert lines[3]["leaves"][0]["cache_age_frames"] == 0

    # Overlay with masks on vs masks off produces visibly different renders
    ov_on = render_overlay(results[0], show_masks=True)
    ov_off = render_overlay(results[0], show_masks=False)
    assert not np.array_equal(ov_on, ov_off)


def test_l1_default_remains_schema1_and_zero_heavy_stages(tmp_path: Path) -> None:
    img, _, box = _make_synthetic_leaf_scene()
    img_path = tmp_path / "one.png"
    cv2.imwrite(str(img_path), img)
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "image", "path": str(img_path)},
            "detector": {"type": "dummy", "boxes": [box], "scores": [0.92]},
            "tracker": {"type": "none", "enabled": False},
            "mode": "sync",
        }
    )
    assert cfg.level == "L1"
    pipe = Pipeline(cfg, warmup_frames=0)
    assert pipe.classifier is None
    assert pipe.segmenter is None
    assert pipe.health is None
    res = pipe.run()[0]
    rec = frame_result_to_record(res)
    assert rec["schema"] == OUTPUT_SCHEMA_VERSION == 1
    assert "level" not in rec
    assert "classifier" not in res.timings_ms
    assert "segmenter" not in res.timings_ms
