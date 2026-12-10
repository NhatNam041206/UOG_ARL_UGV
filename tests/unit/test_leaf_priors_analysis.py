"""Unit tests for Phase R3 reusable leaf-ness prior feature & rule-evaluation functions."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from scripts.analysis.eval_part_c_negatives import (
    garwood_poisson_fppi_ci_95,
    summarize_group_fppi,
    wilson_ci_95,
)
from scripts.analysis.leaf_priors_features import (
    FEATURE_NAMES,
    apply_rule_metrics,
    compute_auroc,
    extract_box_leaf_features,
    fit_simple_rule_on_train,
    match_predictions_to_gt,
)


def _make_synthetic_leaf_and_wall() -> tuple[
    np.ndarray,
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]:
    img = np.full((240, 320, 3), (180, 185, 190), dtype=np.uint8)  # gray indoor wall
    # Green elliptical leaf with veins on the left
    cv2.ellipse(img, (80, 120), (45, 22), 15, 0, 360, (35, 155, 40), thickness=-1)
    cv2.line(img, (40, 110), (120, 130), (60, 200, 65), thickness=2)
    for dx in (-20, -5, 10, 22):
        cv2.line(img, (80 + dx, 120), (80 + dx + 8, 104), (55, 190, 60), thickness=1)
        cv2.line(img, (80 + dx, 120), (80 + dx + 8, 136), (55, 190, 60), thickness=1)
    leaf_box = (30.0, 92.0, 130.0, 148.0)
    wall_box = (180.0, 60.0, 290.0, 180.0)
    return img, leaf_box, wall_box


def test_extract_box_leaf_features_separates_leaf_from_wall() -> None:
    img, leaf_box, wall_box = _make_synthetic_leaf_and_wall()
    leaf_f = extract_box_leaf_features(img, leaf_box)
    wall_f = extract_box_leaf_features(img, wall_box)

    assert set(leaf_f.keys()) == set(FEATURE_NAMES)
    assert leaf_f["exg_frac"] > 0.5
    assert wall_f["exg_frac"] == 0.0
    assert leaf_f["lab_a_mean"] < -10.0
    assert abs(wall_f["lab_a_mean"]) < 5.0
    assert leaf_f["green_fill_ratio"] > 0.4
    assert leaf_f["blob_solidity"] > 0.85
    assert leaf_f["blob_ellipse_iou"] > 0.8
    assert leaf_f["vein_response"] > wall_f["vein_response"]


def test_match_predictions_classifies_tp_and_fp_subtypes() -> None:
    gt = np.array([[10.0, 10.0, 110.0, 110.0]], dtype=np.float64)
    preds = np.array(
        [
            [12.0, 12.0, 108.0, 108.0],  # TP (highest score, IoU ~0.92)
            [15.0, 15.0, 105.0, 105.0],  # duplicate (lower score, IoU ~0.81)
            [60.0, 60.0, 160.0, 160.0],  # partial_or_mislocalized (IoU ~0.14)
            [200.0, 200.0, 260.0, 260.0],  # background_non_gt (IoU 0.0)
        ],
        dtype=np.float64,
    )
    scores = np.array([0.95, 0.80, 0.65, 0.50], dtype=np.float64)
    res = match_predictions_to_gt(preds, scores, gt, iou_threshold=0.5, partial_iou_floor=0.1)
    assert [r.is_tp for r in res] == [True, False, False, False]
    assert [r.fp_type for r in res] == [
        "tp",
        "duplicate",
        "partial_or_mislocalized",
        "background_non_gt",
    ]


def test_auroc_and_train_to_val_rule_evaluation() -> None:
    train_vals = np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.1, 0.2, 0.3, 0.15, 0.25])
    train_lbls = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    assert compute_auroc(train_vals, train_lbls) == pytest.approx(1.0)

    rule = fit_simple_rule_on_train(train_vals, train_lbls, min_tp_retention=0.95)
    assert rule["direction"] == ">="
    assert rule["threshold"] >= 0.7
    assert rule["train_fp_reduction"] == pytest.approx(1.0)

    val_vals = np.array([0.82, 0.78, 0.20, 0.10])
    val_lbls = np.array([1, 1, 0, 0])
    ev = apply_rule_metrics(
        val_vals,
        val_lbls,
        direction=rule["direction"],
        threshold=rule["threshold"],
        total_gt=2,
    )
    assert ev["precision_before"] == pytest.approx(0.5)
    assert ev["precision_after"] == pytest.approx(1.0)
    assert ev["recall_after"] == pytest.approx(1.0)
    assert ev["fp_reduction_pct"] == pytest.approx(100.0)


def test_part_c_fppi_stats() -> None:
    lo, hi = wilson_ci_95(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99
    f_lo, f_hi = garwood_poisson_fppi_ci_95(0, 200)
    assert f_lo == 0.0 and 0.015 < f_hi < 0.020

    grp = summarize_group_fppi([0, 0, 2, 0, 1])
    assert grp["n_images"] == 5
    assert grp["total_fp_boxes"] == 3
    assert grp["fppi"] == pytest.approx(0.6)
    assert grp["empty_tnr"] == pytest.approx(0.6)
