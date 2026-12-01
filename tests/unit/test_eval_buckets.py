"""Unit tests for P2b-scale (3): data-driven tercile size buckets in leafbot.eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.core.config import PipelineConfig
from leafbot.eval.coco_eval import (
    DEFAULT_AREA_RANGES,
    derive_area_ranges_from_coco,
    evaluate_coco_dicts,
    evaluate_detector_on_coco,
)
from leafbot.testing.synth import generate_synthetic_dataset

runner = CliRunner()


def test_derive_area_ranges_terciles_and_frame_scale_normalization() -> None:
    """`derive_area_ranges_from_coco` computes exact terciles at 640x480 frame scale."""
    # 6 active boxes at 640x480 with areas 100, 200, 300, 400, 500, 600 + 1 ignored huge box
    gt_480: dict[str, Any] = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
        "annotations": [
            {
                "id": i + 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 10.0, float(area / 10.0)],
                "area": float(area),
                "iscrowd": 0,
                "ignore": 0,
            }
            for i, area in enumerate([100, 200, 300, 400, 500, 600])
        ]
        + [
            {
                "id": 99,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 200.0, 200.0],
                "area": 40000.0,
                "iscrowd": 1,
                "ignore": 1,
            }
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }

    ranges, meta = derive_area_ranges_from_coco(gt_480)
    assert meta["source"] == "derived"
    assert meta["method"] == "terciles_at_frame_scale"
    assert meta["num_gt_boxes"] == 6
    t1, t2 = meta["thresholds_px2"]
    assert t1 == pytest.approx(266.67, abs=0.1)
    assert t2 == pytest.approx(433.33, abs=0.1)
    assert ranges == [[0.0, 1e10], [0.0, t1], [t1, t2], [t2, 1e10]]

    # Same scene at 2x resolution (1280x960) with 4x areas -> identical 640x480-scale terciles!
    gt_960: dict[str, Any] = {
        "images": [{"id": 1, "file_name": "b.jpg", "width": 1280, "height": 960}],
        "annotations": [
            {
                "id": i + 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0.0, 0.0, 20.0, float((area * 4) / 20.0)],
                "area": float(area * 4),
                "iscrowd": 0,
                "ignore": 0,
            }
            for i, area in enumerate([100, 200, 300, 400, 500, 600])
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    ranges_960, meta_960 = derive_area_ranges_from_coco(gt_960)
    assert ranges_960 == ranges
    assert meta_960["thresholds_px2"] == [t1, t2]

    # Empty GT raises ValueError
    with pytest.raises(ValueError, match="no active GT boxes"):
        derive_area_ranges_from_coco({"images": [], "annotations": [], "categories": []})


def test_metrics_json_records_coco_default_and_derived_area_ranges(tmp_path: Path) -> None:
    """Default eval records `coco_default`; `--area-ranges-from` records derived terciles."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth",
        seed=42,
        num_train=6,
        num_val=4,
        num_negatives=2,
        video_seconds=0.5,
    )
    cfg = PipelineConfig.model_validate({"detector": {"type": "classical_exg"}})

    # 1) Default run -> coco_default
    out_default = tmp_path / "eval_default"
    m_def = evaluate_detector_on_coco(
        cfg,
        synth.coco_val,
        synth.root / "images",
        out_default,
        split="val",
    )
    assert m_def["area_ranges_source"] == "coco_default"
    assert m_def["area_ranges"]["small"] == DEFAULT_AREA_RANGES[1]
    assert m_def["area_ranges"]["medium"] == DEFAULT_AREA_RANGES[2]
    assert m_def["area_ranges"]["large"] == DEFAULT_AREA_RANGES[3]
    disk_def = json.loads((out_default / "metrics.json").read_text(encoding="utf-8"))
    assert disk_def["area_ranges_source"] == "coco_default"

    # 2) Derived run via CLI --area-ranges-from
    out_derived = tmp_path / "eval_derived"
    res = runner.invoke(
        app,
        [
            "eval",
            "detect",
            "--detector",
            "classical_exg",
            "--dataset",
            str(synth.root),
            "--split",
            "val",
            "--area-ranges-from",
            str(synth.coco_train),
            "--out",
            str(out_derived),
        ],
    )
    assert res.exit_code == 0, res.output
    disk_der = json.loads((out_derived / "metrics.json").read_text(encoding="utf-8"))
    assert disk_der["area_ranges_source"] == "derived"
    assert "area_ranges_meta" in disk_der
    t1, t2 = disk_der["area_ranges_meta"]["thresholds_px2"]
    assert disk_der["area_ranges"]["small"] == [0.0, t1]
    assert disk_der["area_ranges"]["medium"] == [t1, t2]
    assert disk_der["area_ranges"]["large"] == [t2, 1e10]
    # Overall mAP@0.5 and operating point stay unchanged between default and derived buckets!
    assert disk_der["map_50"] == m_def["map_50"]
    assert disk_der["map_50_95"] == m_def["map_50_95"]
    assert disk_der["recall_at_op"] == m_def["recall_at_op"]
    # Every derived tercile bucket has GT boxes on synth_val -> non-null recalls
    assert disk_der["recall_small"] is not None
    assert disk_der["recall_medium"] is not None
    assert disk_der["recall_large"] is not None

    # 3) Empty-prediction edge case also records area_ranges_source
    empty_res = evaluate_coco_dicts(
        {
            "images": [{"id": 1, "file_name": "x.jpg", "width": 640, "height": 480}],
            "annotations": [],
            "categories": [{"id": 1, "name": "leaf"}],
        },
        [],
    )
    assert empty_res["area_ranges_source"] == "coco_default"
