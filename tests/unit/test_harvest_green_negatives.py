"""Unit tests for scripts/harvest_green_negatives.py (Phase R3 Part C)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.harvest_green_negatives import (
    assign_stratified_50_50_split,
    build_contact_sheet,
    calibrate_green_hard_thresholds,
    compute_green_score,
    score_jpeg_bytes,
)


def test_compute_green_score_separates_green_blob_from_gray_wall() -> None:
    gray = np.full((300, 400, 3), (140, 142, 145), dtype=np.uint8)
    s_gray = compute_green_score(gray, max_side=256)
    assert s_gray.ok is True
    assert s_gray.width == 400 and s_gray.height == 300
    assert s_gray.hsv_green_frac == 0.0
    assert s_gray.largest_green_blob_frac == 0.0

    green_scene = gray.copy()
    cv2.rectangle(green_scene, (60, 40), (320, 250), (30, 175, 35), thickness=-1)
    s_green = compute_green_score(green_scene, max_side=256)
    assert s_green.ok is True
    assert s_green.hsv_green_frac > 0.40
    assert s_green.exg_otsu_frac > 0.40
    assert s_green.largest_green_blob_frac > 0.40

    ok_enc, buf = cv2.imencode(".jpg", green_scene)
    assert ok_enc
    s_jpg = score_jpeg_bytes(buf.tobytes(), max_side=256)
    assert s_jpg.ok and s_jpg.hsv_green_frac > 0.35


def test_calibrate_thresholds_and_split_and_contact_sheet(tmp_path: Path) -> None:
    fake_scores = [
        {"hsv_green_frac": i / 100.0, "largest_green_blob_frac": 0.05 if i >= 50 else 0.005}
        for i in range(100)
    ]
    thr_hsv, thr_blob = calibrate_green_hard_thresholds(
        fake_scores, target_min=10, target_max=20, min_blob_frac=0.015
    )
    assert thr_blob == pytest.approx(0.015)
    assert 0.80 <= thr_hsv <= 0.90

    rows = [
        {"rel_path": f"coco/easy/img_{i:03d}.jpg", "source": "coco", "group": "easy"}
        for i in range(10)
    ]
    split = assign_stratified_50_50_split(rows)
    assert sum(1 for r in split if r["split"] == "dev") == 5
    assert sum(1 for r in split if r["split"] == "test") == 5

    # Contact sheet smoke test
    gdir = tmp_path / "imgs"
    gdir.mkdir()
    paths = []
    for i in range(4):
        p = gdir / f"00000{i}.jpg"
        cv2.imwrite(str(p), np.full((64, 64, 3), (40, 150, 40), dtype=np.uint8))
        paths.append(p)
    sheet = build_contact_sheet(
        {"green_hard_negative": paths, "easy": paths},
        tmp_path / "sheet.png",
        samples_per_group=4,
    )
    assert sheet.is_file()
    out_img = cv2.imread(str(sheet))
    assert out_img is not None and out_img.shape[0] > 100
