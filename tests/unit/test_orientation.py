"""EXIF orientation: labels stay on the same object in the training copy (synthetic JPEGs).

The scene is 80x40 stored pixels with two blocks. The red block's position depends on the
orientation so that a label drawn on the displayed frame cannot also fit the stored frame. The
green block only fits the stored frame. Displayed-frame coordinates come from Pillow's
`exif_transpose`, not from this file's own rotation arithmetic. Read-back uses `cv2.imread` with
default flags, which is the read the trainer does.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from leafbot.data import eda as eda_mod
from leafbot.data.coco_utils import save_coco
from leafbot.data.orientation import (
    annotate_label_frames,
    decide_frame,
    read_in_frame,
    stored_image_info,
    write_training_copy,
)

STORED_W, STORED_H = 80, 40


def _scene(orientation: int) -> np.ndarray:
    arr = np.full((STORED_H, STORED_W, 3), 200, np.uint8)  # RGB, stored frame
    red_x0 = 60 if orientation == 6 else 0
    arr[0:10, red_x0 : red_x0 + 20] = (255, 0, 0)
    arr[20:30, 60:80] = (0, 255, 0)
    return arr


def _write(path: Path, arr: np.ndarray, orientation: int | None) -> None:
    img = Image.fromarray(arr)
    if orientation is None:
        img.save(path, "JPEG", quality=100, subsampling=0)
        return
    exif = Image.Exif()
    exif[274] = orientation
    img.save(path, "JPEG", quality=100, subsampling=0, exif=exif.tobytes())


def _mask(rgb: np.ndarray, colour: str) -> np.ndarray:
    r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    if colour == "red":
        return (r > 150) & (g < 100) & (b < 100)
    return (g > 150) & (r < 100) & (b < 100)


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    assert xs.size, "colour block not found"
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _close(
    box: tuple[int, int, int, int], expected: tuple[int, int, int, int], tol: int = 2
) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(box, expected, strict=True))


def _displayed_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _coco(file_name: str, w: int, h: int, box: tuple[int, int, int, int], **img_extra: Any) -> dict:
    x0, y0, x1, y1 = box
    return {
        "images": [
            {
                "id": 1,
                "file_name": file_name,
                "width": w,
                "height": h,
                "attributes": {},
                **img_extra,
            }
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": (x1 - x0) * (y1 - y0),
                "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]],
            }
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }


@pytest.mark.parametrize("orientation", [6, 8])
def test_stored_frame_label_lands_on_the_same_object_in_the_training_copy(
    tmp_path: Path, orientation: int
) -> None:
    src = tmp_path / "leaf.jpg"
    _write(src, _scene(orientation), orientation)
    green_box = (60, 20, 80, 30)  # stored-only: x > 40 cannot fit the displayed width of 40
    coco = _coco("leaf.jpg", STORED_W, STORED_H, green_box)
    report = annotate_label_frames(coco, tmp_path)
    img = coco["images"][0]
    assert img["attributes"]["label_frame"] == "stored"
    assert (img["width"], img["height"]) == (STORED_W, STORED_H)
    assert report["counts"]["stored"] == 1 and report["ambiguous"] == []

    dst = tmp_path / "copy.jpg"
    assert write_training_copy(src, dst, "stored", orientation) == "restamped"
    read_back = cv2.imread(str(dst))  # the trainer's read: default flags
    assert read_back.shape[:2] == (STORED_H, STORED_W)
    assert _close(_bbox(_mask(read_back[..., ::-1], "green")), green_box)


@pytest.mark.parametrize("orientation", [6, 8])
def test_displayed_frame_label_lands_on_the_same_object_in_the_training_copy(
    tmp_path: Path, orientation: int
) -> None:
    src = tmp_path / "leaf.jpg"
    _write(src, _scene(orientation), orientation)
    red_box = _bbox(_mask(_displayed_rgb(src), "red"))  # the label, in displayed coordinates
    assert red_box[1] >= STORED_H, "scene must make the label impossible in the stored frame"
    coco = _coco("leaf.jpg", STORED_W, STORED_H, red_box)
    annotate_label_frames(coco, tmp_path)
    img = coco["images"][0]
    assert img["attributes"]["label_frame"] == "displayed"
    assert (img["width"], img["height"]) == (STORED_H, STORED_W)  # canonical size = displayed size

    dst = tmp_path / "copy.jpg"
    assert write_training_copy(src, dst, "displayed", orientation) == "rotated"
    read_back = cv2.imread(str(dst))
    assert read_back.shape[:2] == (STORED_W, STORED_H)
    assert _close(_bbox(_mask(read_back[..., ::-1], "red")), red_box)


def test_labels_fitting_neither_frame_are_ambiguous_and_listed(tmp_path: Path) -> None:
    _write(tmp_path / "leaf.jpg", _scene(6), 6)
    coco = _coco("leaf.jpg", STORED_W, STORED_H, (30, 30, 80, 60))
    report = annotate_label_frames(coco, tmp_path)
    assert coco["images"][0]["attributes"]["label_frame"] == "ambiguous"
    assert report["counts"]["ambiguous"] == 1
    assert report["ambiguous"][0]["file_name"] == "leaf.jpg"
    assert "neither frame" in report["ambiguous"][0]["reason"]


def test_declared_size_decides_for_voc_images(tmp_path: Path) -> None:
    _write(tmp_path / "leaf.jpg", _scene(6), 6)
    cases = {
        (STORED_W, STORED_H): "stored",
        (STORED_H, STORED_W): "displayed",
        (50, 50): "ambiguous",
    }
    for declared, frame in cases.items():
        coco = _coco(
            "leaf.jpg",
            declared[0],
            declared[1],
            (1, 1, 5, 5),
            attributes={"size_source": "xml"},
        )
        coco["images"][0]["attributes"] = {"size_source": "xml"}
        annotate_label_frames(coco, tmp_path)
        assert coco["images"][0]["attributes"]["label_frame"] == frame, declared


@pytest.mark.parametrize("orientation", [3])
def test_orientations_that_keep_the_size_are_ambiguous(tmp_path: Path, orientation: int) -> None:
    _write(tmp_path / "leaf.jpg", _scene(6), orientation)
    coco = _coco("leaf.jpg", STORED_W, STORED_H, (60, 20, 80, 30))
    annotate_label_frames(coco, tmp_path)
    attrs = coco["images"][0]["attributes"]
    assert attrs["label_frame"] == "ambiguous"
    assert "keeps the size" in attrs["frame_reason"]


def test_orientation_one_copies_the_file_byte_for_byte(tmp_path: Path) -> None:
    src = tmp_path / "leaf.jpg"
    _write(src, _scene(6), None)
    coco = _coco("leaf.jpg", STORED_W, STORED_H, (60, 20, 80, 30))
    annotate_label_frames(coco, tmp_path)
    assert coco["images"][0]["attributes"]["label_frame"] == "none"
    dst = tmp_path / "copy.jpg"
    assert write_training_copy(src, dst, "none", 1) == "copied"
    assert dst.read_bytes() == src.read_bytes()


def test_decide_frame_rules_without_files() -> None:
    assert decide_frame((80, 40), 6, [(10, 60), (30, 70)]).frame == "displayed"
    assert decide_frame((80, 40), 6, [(10, 10)]).frame == "ambiguous"  # fits both
    assert decide_frame((80, 40), 6, []).frame == "stored"  # no labels: nothing to match
    assert decide_frame((80, 40), 1, [(90, 10)]).frame == "none"  # no rotation: no frame question


def test_stored_size_and_orientation_are_read_without_decoding(tmp_path: Path) -> None:
    _write(tmp_path / "leaf.jpg", _scene(8), 8)
    assert stored_image_info(tmp_path / "leaf.jpg") == (STORED_W, STORED_H, 8)
    stored = read_in_frame(tmp_path / "leaf.jpg", "stored")
    assert stored.shape[:2] == (STORED_H, STORED_W)


def test_eda_sees_no_outside_boxes_when_labels_match_their_frame(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    src = images / "leaf.jpg"
    _write(src, _scene(6), 6)
    coco = _coco("leaf.jpg", STORED_W, STORED_H, _bbox(_mask(_displayed_rgb(src), "red")))
    annotate_label_frames(coco, images)
    coco_path = tmp_path / "coco.json"
    save_coco(coco, coco_path)
    out = tmp_path / "eda"
    eda_mod.run_eda("synthetic", coco_path, images, out, grid_samples=1, seed=0)
    report = json.loads((out / "eda.json").read_text(encoding="utf-8"))["sanity"]
    assert report["outside_image"]["count"] == 0
    assert report["size_mismatch"]["count"] == 0
