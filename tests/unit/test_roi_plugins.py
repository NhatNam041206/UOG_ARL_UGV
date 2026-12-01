"""Unit tests for P5.2 ROI plugins (full, static, vegetation, tiling) and full-frame GT eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import DETECTORS, ROIS, register_builtin_plugins
from leafbot.core.types import Detection, Frame
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.postprocess.merge import compute_iou
from leafbot.testing.synth import generate_soil_background


def _draw_single_leaf_frame(
    center: tuple[int, int],
    axes: tuple[int, int] = (34, 20),
    *,
    width: int = 640,
    height: int = 480,
    seed: int = 42,
) -> tuple[Frame, tuple[float, float, float, float]]:
    rng = np.random.default_rng(seed)
    img = generate_soil_background(rng, width=width, height=height)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0.0, 0, 360, 255, thickness=-1)
    ys, xs = np.nonzero(mask)
    img[ys, xs] = (30, 185, 40)
    gt_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="s01", camera_id="cam0")
    return frame, gt_box


@pytest.mark.parametrize("roi_type", ["full", "static", "vegetation", "tiling"])
def test_roi_strict_config_rejects_unknown_keys(roi_type: str) -> None:
    """Every registered ROI plugin rejects unknown configuration keys."""
    register_builtin_plugins()
    assert roi_type in ROIS
    with pytest.raises(ValidationError):
        ROIS.validate_config(roi_type, {"type": roi_type, "unknown_key": 99})


def test_static_roi_polygon_and_camera_config_and_determinism(tmp_path: Path) -> None:
    """StaticRoi loads polygon from camera YAML, masks outside pixels, and remaps accurately."""
    register_builtin_plugins()
    cam_yaml = tmp_path / "cam_roi.yaml"
    cam_yaml.write_text(
        yaml.safe_dump(
            {
                "device": 0,
                "width": 640,
                "height": 480,
                "roi_polygon": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
                "roi_normalized": True,
            }
        ),
        encoding="utf-8",
    )

    frame, gt_box = _draw_single_leaf_frame(center=(320, 240))
    roi = ROIS.create("static", {"type": "static", "camera_config": str(cam_yaml)})

    crops1 = roi.extract(frame)
    crops2 = roi.extract(frame)
    assert len(crops1) == 1
    assert crops1[0].offset_xy == (160.0, 120.0)
    assert crops1[0].frame.image.shape == (240, 320, 3)
    assert crops1[0].frame.image.dtype == np.uint8
    assert np.array_equal(crops1[0].frame.image, crops2[0].frame.image)

    # Detect in crop space and remap back to full-frame coordinates
    det = DETECTORS.create("classical_exg", {"type": "classical_exg", "variant": "exg_otsu"})
    crop_dets = det.detect([crops1[0].frame])
    remapped = roi.remap(crop_dets, crops1, frame)
    assert len(remapped) == 1
    assert compute_iou(remapped[0].box_xyxy, gt_box) > 0.85


def test_vegetation_roi_crops_leaf_and_skips_empty_soil() -> None:
    """VegetationRoi crops around ExG vegetation with 10% pad and skips empty soil frames."""
    register_builtin_plugins()
    roi = ROIS.create("vegetation", {"type": "vegetation", "pad_frac": 0.10})

    # Leaf frame -> padded crop containing leaf and accurate remapping
    frame, gt_box = _draw_single_leaf_frame(center=(420, 300))
    crops = roi.extract(frame)
    assert len(crops) == 1
    ox, oy = crops[0].offset_xy
    ch, cw = crops[0].frame.image.shape[:2]
    assert ox <= gt_box[0] and oy <= gt_box[1]
    assert ox + cw >= gt_box[2] and oy + ch >= gt_box[3]

    det = DETECTORS.create("classical_exg", {"type": "classical_exg", "variant": "exg_otsu"})
    remapped = roi.remap(det.detect([crops[0].frame]), crops, frame)
    assert len(remapped) == 1
    assert compute_iou(remapped[0].box_xyxy, gt_box) > 0.85

    # Empty soil frame -> 0 crops (detector skipped)
    soil = generate_soil_background(np.random.default_rng(11), width=640, height=480)
    empty_frame = Frame(image=soil, frame_id=1, timestamp=0.1, session_id="s01", camera_id="cam0")
    assert roi.extract(empty_frame) == []


@pytest.mark.parametrize("merge_method", ["wbf", "nms"])
def test_tiling_roi_maps_tile_detection_to_full_frame_and_merges_overlap(
    merge_method: str,
) -> None:
    """P5.2 Done when: a box detected in a tile maps accurately to full-frame coordinates."""
    register_builtin_plugins()
    roi = ROIS.create(
        "tiling",
        {
            "type": "tiling",
            "grid": [2, 2],
            "overlap": 0.20,
            "merge_method": merge_method,
            "merge_iou": 0.50,
        },
    )
    det = DETECTORS.create("classical_exg", {"type": "classical_exg", "variant": "exg_otsu"})

    # Case 1: leaf strictly inside bottom-right tile (non-zero offset)
    frame_br, gt_br = _draw_single_leaf_frame(center=(520, 390), axes=(32, 18))
    crops_br = roi.extract(frame_br)
    assert len(crops_br) == 4
    # Bottom-right tile has strictly positive (x, y) offset
    assert crops_br[3].offset_xy[0] > 0.0 and crops_br[3].offset_xy[1] > 0.0

    tile_dets = det.detect([c.frame for c in crops_br])
    # Leaf must be detected in the bottom-right tile in tile-local coords
    assert len(tile_dets[3]) == 1
    assert tile_dets[3][0].box_xyxy[0] < gt_br[0]  # local coordinate < full-frame coordinate
    remapped_br = roi.remap(tile_dets, crops_br, frame_br)
    assert len(remapped_br) == 1
    assert compute_iou(remapped_br[0].box_xyxy, gt_br) > 0.85

    # Case 2: leaf on the center overlap seam seen by multiple tiles -> merged to 1 box
    frame_mid, gt_mid = _draw_single_leaf_frame(center=(320, 240), axes=(30, 18))
    crops_mid = roi.extract(frame_mid)
    mid_tile_dets = det.detect([c.frame for c in crops_mid])
    assert sum(len(d) for d in mid_tile_dets) >= 2
    merged_mid = roi.remap(mid_tile_dets, crops_mid, frame_mid)
    assert len(merged_mid) == 1
    assert compute_iou(merged_mid[0].box_xyxy, gt_mid) > 0.80


def test_tiling_roi_preserves_masks_on_remap() -> None:
    """Crop remapping preserves boolean instance masks in full-frame dimensions."""
    register_builtin_plugins()
    roi = ROIS.create(
        "static",
        {"type": "static", "crop_xyxy": [100.0, 50.0, 300.0, 250.0]},
    )
    frame, _ = _draw_single_leaf_frame(center=(200, 150))
    crops = roi.extract(frame)
    local_mask = np.zeros((200, 200), dtype=bool)
    local_mask[20:40, 30:60] = True
    local_det = Detection(box_xyxy=(30.0, 20.0, 60.0, 40.0), score_raw=0.9, mask=local_mask)
    remapped = roi.remap([[local_det]], crops, frame)
    assert len(remapped) == 1
    assert remapped[0].box_xyxy == (130.0, 70.0, 160.0, 90.0)
    assert remapped[0].mask is not None
    assert remapped[0].mask.shape == (480, 640)
    assert remapped[0].mask[75, 140]
    assert not remapped[0].mask[10, 10]


def test_roi_metrics_scored_against_full_frame_ground_truth(tmp_path: Path) -> None:
    """Design 3.5 / P5.2: leaves excluded by an ROI count as misses on full-frame GT eval."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(77)
    img = generate_soil_background(rng, width=640, height=480)

    # Draw two leaves: one in left half (inside ROI), one in right half (outside ROI)
    boxes: list[list[float]] = []
    for cx, cy in ((140, 240), (500, 240)):
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (34, 20), 0.0, 0, 360, 255, thickness=-1)
        ys, xs = np.nonzero(mask)
        img[ys, xs] = (30, 185, 40)
        x1, y1 = float(xs.min()), float(ys.min())
        boxes.append([x1, y1, float(xs.max() + 1) - x1, float(ys.max() + 1) - y1])

    img_path = img_dir / "two_leaves.jpg"
    cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
    coco_path = tmp_path / "coco_val.json"
    coco: dict[str, Any] = {
        "images": [{"id": 1, "file_name": "two_leaves.jpg", "width": 640, "height": 480}],
        "annotations": [
            {
                "id": idx + 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            }
            for idx, box in enumerate(boxes)
        ],
        "categories": [{"id": 1, "name": "leaf", "supercategory": "plant"}],
    }
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    # Full-frame ROI detects both leaves (recall == 1.0)
    full_cfg = PipelineConfig.model_validate(
        {
            "roi": {"type": "full"},
            "detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "confidence": {"accept_threshold": 0.2},
            "sinks": [],
        }
    )
    m_full = evaluate_detector_on_coco(full_cfg, coco_path, img_dir, tmp_path / "eval_full")

    # Left-half StaticRoi excludes the right leaf -> full-frame GT counts it as FN (recall == 0.5)
    left_cfg = PipelineConfig.model_validate(
        {
            "roi": {"type": "static", "crop_xyxy": [0.0, 0.0, 320.0, 480.0]},
            "detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "confidence": {"accept_threshold": 0.2},
            "sinks": [],
        }
    )
    m_left = evaluate_detector_on_coco(left_cfg, coco_path, img_dir, tmp_path / "eval_left")

    assert m_full["recall_at_op"] == 1.0
    assert m_left["recall_at_op"] == 0.5
    assert m_left["fn"] == 1

    # Verify TilingRoi also runs smoothly inside Pipeline
    tile_cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "image", "path": str(img_path)},
            "roi": {"type": "tiling", "grid": [2, 2], "overlap": 0.20},
            "detector": {"type": "classical_exg", "variant": "exg_otsu"},
            "sinks": [],
        }
    )
    res = Pipeline(tile_cfg).run()
    assert len(res) == 1 and len(res[0].detections) == 2
