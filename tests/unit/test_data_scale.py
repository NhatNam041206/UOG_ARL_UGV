"""Unit tests for P2b-scale: stats scale quantiles/warnings and export scale normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from pycocotools import mask as mask_utils
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data.export_coco import (
    export_coco_to_mmdet,
    export_coco_to_rfdetr,
    import_coco_export,
)
from leafbot.data.export_scale import compute_dataset_scale_plan
from leafbot.data.export_yolo import export_coco_to_yolo, import_yolo_to_coco
from leafbot.data.stats import (
    compute_dataset_stats,
    compute_scale_mismatch_warnings,
    write_inventory,
)

runner = CliRunner()


def _create_synthetic_coco_with_resolution(
    root: Path,
    *,
    width: int,
    height: int,
    boxes_per_image: list[list[tuple[float, float, float, float]]],
    include_rle: bool = False,
    extra_resolution: tuple[int, int] | None = None,
) -> tuple[Path, Path]:
    """Build a synthetic COCO dataset (images + boxes + polygons + optional RLE) inside a test."""
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    coco: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "leaf", "supercategory": "plant"}],
    }
    ann_id = 1
    for idx, img_boxes in enumerate(boxes_per_image, start=1):
        w, h = (
            extra_resolution
            if (extra_resolution and idx == len(boxes_per_image))
            else (width, height)
        )
        canvas = np.full((h, w, 3), (45, 70, 100), dtype=np.uint8)
        for bx, by, bw, bh in img_boxes:
            x1, y1 = int(round(bx)), int(round(by))
            x2, y2 = int(round(bx + bw)), int(round(by + bh))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (35, 180, 45), thickness=-1)
        fname = f"img_{idx:03d}.png"
        cv2.imwrite(str(img_dir / fname), canvas)
        coco["images"].append({"id": idx, "file_name": fname, "width": w, "height": h})

        for bx, by, bw, bh in img_boxes:
            poly = [bx, by, bx + bw, by, bx + bw, by + bh, bx, by + bh]
            ann: dict[str, Any] = {
                "id": ann_id,
                "image_id": idx,
                "category_id": 1,
                "bbox": [bx, by, bw, bh],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "ignore": 0,
            }
            if include_rle and ann_id == 1:
                binary = np.zeros((h, w), dtype=np.uint8)
                binary[
                    int(round(by)) : int(round(by + bh)),
                    int(round(bx)) : int(round(bx + bw)),
                ] = 1
                rle = mask_utils.encode(np.asfortranarray(binary))
                rle["counts"] = rle["counts"].decode("utf-8")
                ann["segmentation"] = rle
            else:
                ann["segmentation"] = [poly]
            coco["annotations"].append(ann)
            ann_id += 1

    coco_path = root / "coco.json"
    coco_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return coco_path, img_dir


def test_stats_resolution_histogram_scale_quantiles_and_mismatch_warning(tmp_path: Path) -> None:
    """P2b (1): stats computes relative & 640x480-eq quantiles and warns on >2x median mismatch."""
    # Dataset A: 1920x1080 (+ one 1280x720) with large leaves (~300 px short side -> 133.33 px @480)
    coco_a, _ = _create_synthetic_coco_with_resolution(
        tmp_path / "ds_big",
        width=1920,
        height=1080,
        boxes_per_image=[
            [(100.0, 100.0, 360.0, 300.0), (600.0, 200.0, 320.0, 300.0)],
            [(100.0, 100.0, 240.0, 200.0)],
        ],
        extra_resolution=(1280, 720),
    )
    # Dataset B: 640x480 with small leaves (40 px short side -> 40.0 px @480)
    coco_b, _ = _create_synthetic_coco_with_resolution(
        tmp_path / "ds_cam",
        width=640,
        height=480,
        boxes_per_image=[
            [(50.0, 50.0, 50.0, 40.0), (200.0, 150.0, 40.0, 50.0)],
        ],
    )

    st_a = compute_dataset_stats("ds_big", coco_a)
    st_b = compute_dataset_stats("ds_cam", coco_b)

    assert st_a.resolutions == {"1280x720": 1, "1920x1080": 1}
    assert st_b.resolutions == {"640x480": 1}
    # All boxes in ds_big have short_side / H == 300/1080 == 200/720 == 0.2778 -> 133.33 px @ 480
    for key in ("p5", "p25", "p50", "p75", "p95"):
        assert st_a.short_side_rel_h_quantiles[key] == pytest.approx(300.0 / 1080.0, abs=1e-3)
        assert st_a.short_side_640x480_px_quantiles[key] == pytest.approx(133.33, abs=0.1)
        assert st_b.short_side_640x480_px_quantiles[key] == pytest.approx(40.0, abs=0.1)
    assert st_b.box_height_rel_h_quantiles["p50"] == pytest.approx(45.0 / 480.0, abs=1e-3)

    # Mismatch ratio 133.33 / 40.0 = 3.33x > 2.0x -> one-line warning emitted
    warnings = compute_scale_mismatch_warnings([st_a, st_b])
    assert len(warnings) == 1
    assert "Scale mismatch" in warnings[0]
    assert "\n" not in warnings[0]

    # Same scale datasets -> zero warnings
    assert compute_scale_mismatch_warnings([st_b, st_b]) == []

    # INVENTORY.md, JSON output, and CLI all include the warning and quantiles
    inv_md = tmp_path / "INVENTORY.md"
    inv_json = tmp_path / "inventory.json"
    write_inventory({"ds_big": coco_a, "ds_cam": coco_b}, out_path=inv_md, json_out_path=inv_json)
    md_text = inv_md.read_text(encoding="utf-8")
    assert "Scale Mismatch Warnings" in md_text
    assert "640x480-Equivalent" in md_text
    assert "1920x1080" in md_text

    json_data = json.loads(inv_json.read_text(encoding="utf-8"))
    assert json_data["reference_height_px"] == 480
    assert len(json_data["scale_warnings"]) == 1
    assert len(json_data["datasets"]) == 2
    assert "short_side_640x480_px_quantiles" in json_data["datasets"][0]

    cli_res = runner.invoke(
        app,
        [
            "data",
            "stats",
            "--coco",
            f"ds_big={coco_a}",
            "--coco",
            f"ds_cam={coco_b}",
            "--out",
            str(tmp_path / "cli_inv.md"),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "WARNING: Scale mismatch" in cli_res.output


def test_export_scale_to_median_leaf_px_round_trip_and_clamping(tmp_path: Path) -> None:
    """P2b (2): multi-resolution export scaling round-trips within 1 px, clamps, and caps."""
    # High-res dataset (1280x960) with 100 px short-side leaves -> target 50 px => factor 0.5
    coco_hi, img_hi = _create_synthetic_coco_with_resolution(
        tmp_path / "hi_res",
        width=1280,
        height=960,
        boxes_per_image=[
            [(120.0, 80.0, 120.0, 100.0), (600.0, 400.0, 100.0, 140.0)],
            [(200.0, 200.0, 100.0, 100.0)],
        ],
        include_rle=True,
    )

    # 1) YOLO export with scale-to-median-leaf-px=50 -> 640x480 output, boxes scaled by 0.5
    yolo_dir = tmp_path / "out_yolo"
    res_y = export_coco_to_yolo(
        coco_hi,
        img_hi,
        yolo_dir,
        split_name="train",
        scale_to_median_leaf_px=50.0,
        dataset_name="hi_res",
    )
    assert res_y.scale_factor == pytest.approx(0.5, abs=1e-4)
    assert res_y.scale_factors_json is not None and res_y.scale_factors_json.is_file()
    sf = json.loads(res_y.scale_factors_json.read_text(encoding="utf-8"))
    ds_sf = sf["datasets"]["hi_res"]
    assert ds_sf["scale_factor"] == pytest.approx(0.5, abs=1e-4)
    assert ds_sf["source_resolutions"] == {"1280x960": 2}
    assert ds_sf["output_resolutions"] == {"640x480": 2}
    assert ds_sf["resulting_median_leaf_short_side_px"] == pytest.approx(50.0, abs=0.5)

    re_yolo = import_yolo_to_coco(yolo_dir, split_name="train")
    assert all((im["width"], im["height"]) == (640, 480) for im in re_yolo["images"])
    expected_scaled_boxes = sorted(
        [
            [60.0, 40.0, 60.0, 50.0],
            [300.0, 200.0, 50.0, 70.0],
            [100.0, 100.0, 50.0, 50.0],
        ]
    )
    got_yolo_boxes = sorted(ann["bbox"] for ann in re_yolo["annotations"])
    assert len(got_yolo_boxes) == len(expected_scaled_boxes)
    for exp_b, got_b in zip(expected_scaled_boxes, got_yolo_boxes, strict=True):
        assert all(abs(e - g) <= 1.0 for e, g in zip(exp_b, got_b, strict=True))

    # 2) RF-DETR & MMDet exports preserve polygons AND RLE masks consistently within 1 px
    rf_dir = tmp_path / "out_rfdetr"
    res_rf = export_coco_to_rfdetr(
        coco_hi,
        img_hi,
        rf_dir,
        split_name="train",
        scale_to_median_leaf_px=50.0,
        dataset_name="hi_res",
    )
    assert res_rf.scale_factors_json is not None and res_rf.scale_factors_json.is_file()
    re_rf = import_coco_export(rf_dir, fmt="rfdetr", split_name="train")
    got_rf_boxes = sorted(ann["bbox"] for ann in re_rf["annotations"])
    for exp_b, got_b in zip(expected_scaled_boxes, got_rf_boxes, strict=True):
        assert all(abs(e - g) <= 1.0 for e, g in zip(exp_b, got_b, strict=True))

    # Check scaled RLE mask dimensions match (480, 640) and polygon vertices match scaled box
    rle_ann = next(a for a in re_rf["annotations"] if isinstance(a.get("segmentation"), dict))
    assert rle_ann["segmentation"]["size"] == [480, 640]
    decoded = mask_utils.decode(
        {
            "size": rle_ann["segmentation"]["size"],
            "counts": rle_ann["segmentation"]["counts"].encode("utf-8"),
        }
    )
    assert int(decoded.sum()) == pytest.approx(60 * 50, rel=0.05)

    poly_ann = next(a for a in re_rf["annotations"] if isinstance(a.get("segmentation"), list))
    poly_pts = poly_ann["segmentation"][0]
    xs = poly_pts[0::2]
    ys = poly_pts[1::2]
    bx, by, bw, bh = poly_ann["bbox"]
    assert abs(min(xs) - bx) <= 1.0 and abs(max(xs) - (bx + bw)) <= 1.0
    assert abs(min(ys) - by) <= 1.0 and abs(max(ys) - (by + bh)) <= 1.0

    # 3) Low-res dataset (320x240) with 20 px leaves + target 80 px -> raw 4.0 clamped to 2.0,
    #    AND --max-long-side 500 caps 320*2=640 down to 500!
    coco_lo, img_lo = _create_synthetic_coco_with_resolution(
        tmp_path / "lo_res",
        width=320,
        height=240,
        boxes_per_image=[[(40.0, 40.0, 20.0, 24.0)]],
    )
    mm_dir = tmp_path / "out_mmdet"
    res_mm = export_coco_to_mmdet(
        coco_lo,
        img_lo,
        mm_dir,
        split_name="train",
        scale_to_median_leaf_px=80.0,
        max_long_side=500,
        dataset_name="lo_res",
    )
    assert res_mm.scale_factor == 2.0
    re_mm = import_coco_export(mm_dir, fmt="mmdet", split_name="train")
    assert re_mm["images"][0]["width"] == 500
    assert re_mm["images"][0]["height"] == 375  # 240 * (500 / 320)
    scale_eff = 500.0 / 320.0
    got_box = re_mm["annotations"][0]["bbox"]
    exp_box = [40.0 * scale_eff, 40.0 * scale_eff, 20.0 * scale_eff, 24.0 * scale_eff]
    assert all(abs(e - g) <= 1.0 for e, g in zip(exp_box, got_box, strict=True))
    sf_mm = json.loads((mm_dir / "scale_factors.json").read_text(encoding="utf-8"))
    assert sf_mm["datasets"]["lo_res"]["clamped"] is True
    assert sf_mm["datasets"]["lo_res"]["max_long_side_capped_images"] == 1

    # 4) Lower clamp check: 400 px leaf -> target 50 px => raw 0.125 clamped to 0.25
    plan_lo_clamp = compute_dataset_scale_plan(
        {"annotations": [{"bbox": [0, 0, 400, 400], "ignore": 0}]},
        scale_to_median_leaf_px=50.0,
    )
    assert plan_lo_clamp.factor == 0.25
    assert plan_lo_clamp.clamped is True

    # 5) Default (scale_to_median_leaf_px=None) leaves --max-long-side unchanged & no scale json
    res_default = export_coco_to_yolo(
        coco_hi,
        img_hi,
        tmp_path / "out_default",
        split_name="train",
        max_long_side=640,
    )
    assert res_default.scale_factor == 1.0
    assert res_default.scale_factors_json is None

    # 6) CLI --scale-to-median-leaf-px --format all writes top-level scale_factors.json
    cli_out = tmp_path / "cli_all"
    cli_res = runner.invoke(
        app,
        [
            "data",
            "export",
            "--coco",
            str(coco_hi),
            "--images",
            str(img_hi),
            "--out",
            str(cli_out),
            "--format",
            "all",
            "--split",
            "train",
            "--scale-to-median-leaf-px",
            "50",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert (cli_out / "scale_factors.json").is_file()
