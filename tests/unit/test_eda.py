"""Unit tests for `leafbot.data.eda` (per-dataset EDA) and `leafbot data eda`.

Datasets are generated at test time with hand-checkable boxes; every count is derived by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data.eda import EdaError, render_eda_markdown, run_eda, write_eda_summary

runner = CliRunner()


def _noise_image(seed: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def _write_image(path: Path, seed: int, height: int, width: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), _noise_image(seed, height, width))


def _coco(
    images: list[dict[str, Any]], annotations: list[dict[str, Any]], *, categories: bool = True
) -> dict:
    data: dict[str, Any] = {"images": images, "annotations": annotations}
    if categories:
        data["categories"] = [{"id": 1, "name": "leaf"}]
    return data


def _ann(ann_id: int, image_id: int, bbox: list[float], **attrs: Any) -> dict[str, Any]:
    ann: dict[str, Any] = {
        "id": ann_id,
        "image_id": image_id,
        "category_id": 1,
        "bbox": bbox,
        "area": bbox[2] * bbox[3],
        "iscrowd": 0,
    }
    if attrs:
        ann["attributes"] = attrs
    return ann


def _clean_640(tmp_path: Path) -> tuple[Path, Path]:
    """Three 640x480 images: two with boxes (2 and 1), one empty. Known sizes, known boxes."""
    img_dir = tmp_path / "images"
    for i in (1, 2, 3):
        _write_image(img_dir / f"im{i}.jpg", seed=i, height=480, width=640)
    coco = _coco(
        images=[
            {"id": 1, "file_name": "im1.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "im2.jpg", "width": 640, "height": 480},
            {"id": 3, "file_name": "im3.jpg", "width": 640, "height": 480},
        ],
        annotations=[
            _ann(1, 1, [10, 10, 40, 20]),  # 40x20: short 20, area 800, aspect 2.0
            _ann(2, 1, [100, 100, 30, 30]),  # 30x30: short 30, area 900, aspect 1.0
            _ann(3, 2, [0, 0, 50, 50]),  # 50x50: short 50, area 2500, aspect 1.0
        ],
    )
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    return coco_path, img_dir


def test_hand_checked_counts_and_sizes_640(tmp_path: Path) -> None:
    coco_path, img_dir = _clean_640(tmp_path)
    res = run_eda("clean640", coco_path, img_dir, tmp_path / "eda")
    s = res.summary
    c = s["counts"]
    assert (c["images"], c["annotated_images"], c["empty_images"]) == (3, 2, 1)
    assert (c["boxes"], c["valid_boxes"], c["missing_image_files"], c["corrupt_image_files"]) == (
        3,
        3,
        0,
        0,
    )
    assert s["resolutions"] == {"640x480": 3}
    assert s["boxes_per_image"]["histogram"] == {"0": 1, "1": 1, "2": 1}
    # Scale is 480/480 = 1 here, so equivalent sizes equal raw sizes.
    assert s["box_size"]["short_side_640x480_px_quantiles"]["p50"] == pytest.approx(30.0)
    assert s["box_size"]["area_640x480_px2_quantiles"]["p50"] == pytest.approx(900.0)
    assert s["box_size"]["height_rel_to_image_quantiles"]["p50"] == pytest.approx(
        30 / 480, rel=1e-3
    )
    assert s["aspect"]["histogram"]["1.0-1.5"] == 2
    assert s["aspect"]["histogram"][">=2.0 (wide)"] == 1
    assert s["sanity"]["outside_image"]["count"] == 0
    assert s["sanity"]["zero_or_negative_area"]["count"] == 0
    assert s["sanity"]["duplicate_boxes"]["count"] == 0
    assert s["sanity"]["images_without_annotations"]["count"] == 1
    assert res.eda_json.is_file() and res.eda_md.is_file()
    assert (res.out_dir / "plots" / "sample_grid.png").is_file()
    assert {"aspect.png", "area_raw.png", "area_eq480.png", "boxes_per_image.png"} <= {
        p.name for p in res.plots
    }


def test_resolution_1280_scales_to_640_equivalent(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    _write_image(img_dir / "big.jpg", seed=9, height=960, width=1280)
    coco = _coco(
        [{"id": 1, "file_name": "big.jpg", "width": 1280, "height": 960}],
        [_ann(1, 1, [100, 100, 200, 200])],  # short 200 px at 1280x960; x0.5 at 480 px height
    )
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    res = run_eda("big", coco_path, img_dir, tmp_path / "eda")
    assert res.summary["resolutions"] == {"1280x960": 1}
    assert res.summary["box_size"]["short_side_640x480_px_quantiles"]["p50"] == pytest.approx(100.0)
    assert res.summary["box_size"]["short_side_raw_px_median"] == pytest.approx(200.0)
    assert res.summary["box_size"]["area_640x480_px2_quantiles"]["p50"] == pytest.approx(10000.0)


def test_sanity_checks_fire_on_broken_data(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    _write_image(img_dir / "good.jpg", seed=1, height=480, width=640)
    _write_image(img_dir / "copy_of_good.jpg", seed=1, height=480, width=640)  # duplicate image
    _write_image(img_dir / "wrong_size.jpg", seed=2, height=240, width=320)  # declared 640x480
    (img_dir / "corrupt.jpg").write_bytes(b"not a jpeg at all")
    coco = _coco(
        images=[
            {"id": 1, "file_name": "good.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "copy_of_good.jpg", "width": 640, "height": 480},
            {"id": 3, "file_name": "wrong_size.jpg", "width": 640, "height": 480},
            {"id": 4, "file_name": "corrupt.jpg", "width": 640, "height": 480},
            {"id": 5, "file_name": "missing.jpg", "width": 640, "height": 480},
            {"id": 6, "file_name": "good.jpg", "width": 640, "height": 480},
        ],
        annotations=[
            _ann(1, 1, [600, 400, 100, 100]),  # extends past 640x480: outside
            _ann(2, 1, [10, 10, 0, 5]),  # zero width: zero area
            _ann(3, 1, [50, 50, 30, 30]),  # duplicate pair in image 1
            _ann(4, 1, [50, 50, 30, 30]),
            _ann(5, 3, [5, 5, 20, 20]),
            _ann(6, 2, [5, 5, 20, 20]),
            _ann(7, 5, [5, 5, 20, 20]),  # on a missing file: still counted as a box
        ],
    )
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    res = run_eda("broken", coco_path, img_dir, tmp_path / "eda")
    s = res.summary
    assert s["sanity"]["outside_image"]["count"] == 1
    assert s["sanity"]["zero_or_negative_area"]["count"] == 1
    assert s["sanity"]["duplicate_boxes"]["count"] == 1
    assert s["sanity"]["corrupt_image_files"]["count"] == 1
    assert s["sanity"]["missing_image_files"]["count"] == 1
    assert s["sanity"]["size_mismatch"]["count"] == 1
    assert s["counts"]["size_mismatch_images"] == 1
    assert s["duplicates"]["checked"] is True
    assert s["duplicates"]["groups"] >= 1
    assert s["duplicates"]["redundant_images"] >= 1
    md = res.eda_md.read_text(encoding="utf-8")
    assert "Near-duplicate images" in md and "outside image" in md


def test_missing_optional_fields_degrade_without_crashing(tmp_path: Path) -> None:
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 48}]}
    coco_path = tmp_path / "bare.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    res = run_eda("bare", coco_path, None, tmp_path / "eda")
    assert res.summary["counts"]["boxes"] == 0
    notes = " ".join(res.notes)
    assert "No annotations" in notes
    assert "Images directory missing" in notes
    assert "categories" in notes
    assert res.summary["leakage"]["checked"] is False
    assert "not available" in render_eda_markdown(
        res.summary
    ).lower() or "Not checked" in render_eda_markdown(res.summary)


def test_missing_coco_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(EdaError, match="canonical COCO file not found"):
        run_eda("nope", tmp_path / "absent.json", None, tmp_path / "eda")


def test_leakage_check_fires_when_a_plant_is_in_two_splits(tmp_path: Path) -> None:
    coco_path, img_dir = _clean_640(tmp_path)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image,plant_id,session_id,lighting,occlusion,background,labeler,label_version,"
        "dedup_group,is_negative,notes\n"
        "im1.jpg,plantA,s1,sun,low,soil,x,v1,,false,\n"
        "im2.jpg,plantA,s1,sun,low,soil,x,v1,,false,\n"
        "im3.jpg,plantB,s2,sun,low,soil,x,v1,,false,\n",
        encoding="utf-8",
    )
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.txt").write_text("im1.jpg\n", encoding="utf-8")
    (splits / "val.txt").write_text("im2.jpg\n", encoding="utf-8")
    (splits / "test.txt").write_text("im3.jpg\n", encoding="utf-8")
    res = run_eda(
        "leak", coco_path, img_dir, tmp_path / "eda", manifest_path=manifest, splits_dir=splits
    )
    leakage = res.summary["leakage"]
    assert leakage["checked"] is True
    assert leakage["violations"], "a plant in both train and val must be reported"


def test_leakage_not_checked_without_split_files(tmp_path: Path) -> None:
    coco_path, img_dir = _clean_640(tmp_path)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image,plant_id,session_id,lighting,occlusion,background,labeler,label_version,"
        "dedup_group,is_negative,notes\nim1.jpg,p,s,sun,low,soil,x,v1,,false,\n",
        encoding="utf-8",
    )
    res = run_eda("nosplit", coco_path, img_dir, tmp_path / "eda", manifest_path=manifest)
    assert res.summary["leakage"]["checked"] is False
    assert res.summary["leakage"]["manifest_rows"] == 1


def test_original_class_side_and_grid_are_reported_and_deterministic(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    for i in range(1, 7):
        _write_image(img_dir / f"s{i}.jpg", seed=20 + i, height=240, width=320)
    anns = [
        _ann(i, i, [10, 10, 40, 40], original_class="lettuce" if i % 2 else "basil", side="adaxial")
        for i in range(1, 7)
    ]
    coco = _coco(
        [{"id": i, "file_name": f"s{i}.jpg", "width": 320, "height": 240} for i in range(1, 7)],
        anns,
    )
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    a = run_eda("sides", coco_path, img_dir, tmp_path / "a", grid_samples=4, seed=7)
    b = run_eda("sides", coco_path, img_dir, tmp_path / "b", grid_samples=4, seed=7)
    assert a.summary["original_classes"] == {"lettuce": 3, "basil": 3}
    assert a.summary["side_labels"] == {"adaxial": 6}
    assert a.summary["sample_grid"]["samples"] == 4
    assert (a.out_dir / "plots" / "sample_grid.png").read_bytes() == (
        b.out_dir / "plots" / "sample_grid.png"
    ).read_bytes()


def test_summary_warns_on_scale_mismatch_between_resolutions(tmp_path: Path) -> None:
    coco_a, img_a = _clean_640(tmp_path / "a")  # median 640-equivalent short side = 30 px
    run_eda("ds_640", coco_a, img_a, tmp_path / "eda" / "ds_640")
    img_dir = tmp_path / "b" / "images"
    _write_image(img_dir / "hi.jpg", seed=40, height=960, width=1280)
    coco_b = tmp_path / "b" / "coco.json"
    coco_b.parent.mkdir(parents=True, exist_ok=True)
    coco_b.write_text(
        json.dumps(
            _coco(
                [{"id": 1, "file_name": "hi.jpg", "width": 1280, "height": 960}],
                [_ann(1, 1, [100, 100, 200, 200]), _ann(2, 1, [400, 400, 200, 200])],
            )
        ),
        encoding="utf-8",
    )
    run_eda("ds_1280", coco_b, img_dir, tmp_path / "eda" / "ds_1280")
    summary = write_eda_summary(tmp_path / "eda")
    text = summary.read_text(encoding="utf-8")
    assert "| ds_640 |" in text and "| ds_1280 |" in text
    assert "WARNING: Scale mismatch" in text
    assert "ratio=" in text


def test_cli_data_eda_writes_outputs(tmp_path: Path) -> None:
    coco_path, img_dir = _clean_640(tmp_path)
    out = tmp_path / "eda_cli"
    res = runner.invoke(
        app,
        ["data", "eda", "--coco", str(coco_path), "--images", str(img_dir), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert (out / "eda.json").is_file() and (out / "EDA.md").is_file()
    assert "boxes=3" in res.output


def test_cli_data_eda_card_uses_canonical_layout(tmp_path: Path) -> None:
    art = tmp_path / "art"
    coco_path, img_dir = _clean_640(tmp_path / "src")
    canon = art / "data" / "canonical" / "mini"
    canon.mkdir(parents=True)
    (canon / "coco.json").write_text(coco_path.read_text(encoding="utf-8"), encoding="utf-8")
    (canon / "meta.json").write_text(json.dumps({"images_dir": str(img_dir)}), encoding="utf-8")
    res = runner.invoke(app, ["data", "eda", "--card", "mini", "--artifact-root", str(art)])
    assert res.exit_code == 0, res.output
    assert (art / "data" / "eda" / "mini" / "eda.json").is_file()


def test_cli_data_eda_needs_an_input(tmp_path: Path) -> None:
    res = runner.invoke(app, ["data", "eda", "--out", str(tmp_path / "x")])
    assert res.exit_code == 2
    assert "--coco" in res.output or "--card" in res.output
