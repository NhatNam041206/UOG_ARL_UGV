"""Metric reference tests for leafbot.eval.coco_eval (P3.2)."""

from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
from typing import Any

import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from leafbot.core.config import PipelineConfig
from leafbot.eval.coco_eval import evaluate_coco_dicts, evaluate_detector_on_coco


def _make_toy_coco_data() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a toy COCO dataset with small/medium/large leaves and an ignore annotation."""
    gt_coco: dict[str, Any] = {
        "info": {},
        "licenses": [],
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 480},
        ],
        "annotations": [
            # Small leaf (20x20 = 400 < 32^2)
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [50.0, 50.0, 20.0, 20.0],
                "area": 400.0,
                "iscrowd": 0,
                "ignore": 0,
            },
            # Medium leaf (60x60 = 3600 in [32^2, 96^2])
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [200.0, 150.0, 60.0, 60.0],
                "area": 3600.0,
                "iscrowd": 0,
                "ignore": 0,
            },
            # Large leaf (120x120 = 14400 >= 96^2)
            {
                "id": 3,
                "image_id": 2,
                "category_id": 1,
                "bbox": [100.0, 100.0, 120.0, 120.0],
                "area": 14400.0,
                "iscrowd": 0,
                "ignore": 0,
            },
            # Ignored tiny/occluded leaf (should NOT count as FP or FN)
            {
                "id": 4,
                "image_id": 2,
                "category_id": 1,
                "bbox": [400.0, 300.0, 50.0, 50.0],
                "area": 2500.0,
                "iscrowd": 1,
                "ignore": 1,
            },
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }

    predictions: list[dict[str, Any]] = [
        # Exact match to small leaf (id 1)
        {"image_id": 1, "category_id": 1, "bbox": [50.0, 50.0, 20.0, 20.0], "score": 0.92},
        # Slight shift match to medium leaf (id 2)
        {"image_id": 1, "category_id": 1, "bbox": [204.0, 152.0, 58.0, 58.0], "score": 0.85},
        # False positive on img 1
        {"image_id": 1, "category_id": 1, "bbox": [450.0, 350.0, 40.0, 40.0], "score": 0.60},
        # Match to large leaf (id 3)
        {"image_id": 2, "category_id": 1, "bbox": [105.0, 102.0, 118.0, 118.0], "score": 0.90},
        # Prediction inside ignore box (id 4) -> must NOT count as FP!
        {"image_id": 2, "category_id": 1, "bbox": [400.0, 300.0, 50.0, 50.0], "score": 0.88},
    ]
    return gt_coco, predictions


def test_coco_eval_matches_pycocotools_reference_to_4_decimals() -> None:
    """P3.2 Done when: coco_eval matches direct pycocotools reference to 4 decimal places."""
    gt_coco, predictions = _make_toy_coco_data()

    # Direct pycocotools reference
    with contextlib.redirect_stdout(io.StringIO()):
        ref_gt = COCO()
        ref_gt.dataset = copy.deepcopy(gt_coco)
        ref_gt.createIndex()
        ref_dt = ref_gt.loadRes(copy.deepcopy(predictions))
        ref_eval = COCOeval(ref_gt, ref_dt, iouType="bbox")
        ref_eval.evaluate()
        ref_eval.accumulate()
        ref_eval.summarize()

    got = evaluate_coco_dicts(gt_coco, predictions, operating_threshold=0.55)

    assert got["map_50_95"] == pytest.approx(float(ref_eval.stats[0]), abs=1e-4)
    assert got["map_50"] == pytest.approx(float(ref_eval.stats[1]), abs=1e-4)
    assert got["recall_small"] == pytest.approx(float(ref_eval.stats[9]), abs=1e-4)
    assert got["recall_medium"] == pytest.approx(float(ref_eval.stats[10]), abs=1e-4)
    assert got["recall_large"] == pytest.approx(float(ref_eval.stats[11]), abs=1e-4)

    # Operating point check: 3 TPs, 1 real FP (ignore box pred excluded!), 0 FNs
    assert got["tp"] == 3
    assert got["fp"] == 1
    assert got["fn"] == 0
    assert got["precision_at_op"] == pytest.approx(0.75, abs=1e-4)
    assert got["recall_at_op"] == pytest.approx(1.0, abs=1e-4)


def test_coco_eval_refuses_test_split_before_freeze(tmp_path: Path) -> None:
    """CLAUDE.md rule: evaluating on `test` split without freeze flag must raise PermissionError."""
    cfg = PipelineConfig.model_validate({"detector": {"type": "classical_exg"}})
    with pytest.raises(PermissionError, match="forbidden before phase P9"):
        evaluate_detector_on_coco(
            cfg,
            tmp_path / "coco_test.json",
            tmp_path / "images",
            tmp_path / "out",
            split="test",
        )
