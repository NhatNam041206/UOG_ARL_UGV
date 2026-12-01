"""P6.3 calibration: ECE hand-binned oracle, temperature/isotonic fits, and the val-only rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leafbot.confidence.calibrate import (
    IsotonicCalibrator,
    TemperatureCalibrator,
    fit_calibrator,
    load_calibrator,
    match_detections_to_gt_labels,
)
from leafbot.confidence.reject import select_reject_threshold
from leafbot.confidence.run_fit import fit_run_calibration
from leafbot.eval.calibration import compute_ece


def test_ece_matches_hand_computed_two_bin_example() -> None:
    # n_bins = 10. Scores 0.1, 0.1 fall in bin 0 [0, 0.1]; scores 0.9, 0.9 in bin 9 (0.8, 0.9].
    #   bin 0: count 2, conf 0.1, acc (0+1)/2 = 0.5, gap 0.4 -> contributes 2/4 * 0.4 = 0.2
    #   bin 9: count 2, conf 0.9, acc (1+1)/2 = 1.0, gap 0.1 -> contributes 2/4 * 0.1 = 0.05
    # ECE = 0.25
    res = compute_ece([0.1, 0.1, 0.9, 0.9], [0, 1, 1, 1], n_bins=10)
    assert res["ece"] == pytest.approx(0.25, abs=1e-9)
    assert res["num_samples"] == 4
    counted = sum(b["count"] for b in res["bins"])
    assert counted == 4  # every sample lands in exactly one bin


def test_ece_is_zero_for_perfect_calibration() -> None:
    # Score 0.5 with a 50/50 label mix: conf 0.5 == acc 0.5 in one bin.
    res = compute_ece([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0], n_bins=10)
    assert res["ece"] == pytest.approx(0.0, abs=1e-12)


def test_ece_default_has_15_bins_and_accounts_for_all_samples() -> None:
    scores = np.linspace(0.0, 1.0, 101)
    labels = (scores > 0.5).astype(int)
    res = compute_ece(scores, labels)
    assert res["n_bins"] == 15
    assert len(res["bins"]) == 15
    assert sum(b["count"] for b in res["bins"]) == 101


def test_ece_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        compute_ece([0.1, 0.2], [1])


def test_temperature_fit_recovers_known_temperature_and_lowers_ece() -> None:
    # Population-level setup: true P(y=1) = sigmoid(z), but the detector reports
    # s = sigmoid(2 z), i.e. logit(s) = 2 z. The NLL-optimal temperature for
    # sigmoid(logit(s) / T) is T = 2 (logit(s)/2 = z). Seeded, N = 20000.
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 2.0, size=20000)
    labels = (rng.uniform(size=z.size) < 1.0 / (1.0 + np.exp(-z))).astype(int)
    scores = 1.0 / (1.0 + np.exp(-2.0 * z))

    before = compute_ece(scores, labels)["ece"]
    cal = fit_calibrator(scores, labels, method="temperature", split="val")
    assert isinstance(cal, TemperatureCalibrator)
    assert cal.temperature == pytest.approx(2.0, abs=0.15)
    after = compute_ece(cal.predict(scores), labels)["ece"]
    assert after < before


def test_temperature_predict_hand_value() -> None:
    # logit(0.8) = ln 4 ; with T = 2: sigmoid(ln 4 / 2) = sigmoid(ln 2) = 2 / 3.
    cal = TemperatureCalibrator(temperature=2.0)
    assert cal.predict_one(0.8) == pytest.approx(2.0 / 3.0, abs=1e-9)
    # T = 1 is the identity on probabilities.
    assert TemperatureCalibrator(1.0).predict_one(0.8) == pytest.approx(0.8, abs=1e-9)


def test_temperature_rejects_non_positive_temperature() -> None:
    with pytest.raises(ValueError):
        TemperatureCalibrator(temperature=0.0)


def test_isotonic_fit_is_monotone_and_bounded() -> None:
    rng = np.random.default_rng(1)
    scores = rng.uniform(0.0, 1.0, size=500)
    labels = (rng.uniform(size=500) < scores**2).astype(int)
    cal = fit_calibrator(scores, labels, method="isotonic", split="val")
    assert isinstance(cal, IsotonicCalibrator)
    grid = np.linspace(0.0, 1.0, 201)
    out = cal.predict(grid)
    assert np.all(np.diff(out) >= -1e-12)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_calibrator_save_and_load_round_trip(tmp_path: Path) -> None:
    temp = TemperatureCalibrator(1.7, meta={"selected_threshold": 0.6})
    path = temp.save(tmp_path / "t.json")
    loaded = load_calibrator(path)
    assert isinstance(loaded, TemperatureCalibrator)
    assert loaded.temperature == pytest.approx(1.7)
    assert loaded.meta["selected_threshold"] == 0.6

    iso = IsotonicCalibrator([0.0, 0.5, 1.0], [0.0, 0.2, 1.0])
    loaded_iso = load_calibrator(iso.save(tmp_path / "i.json"))
    assert isinstance(loaded_iso, IsotonicCalibrator)
    assert loaded_iso.predict_one(0.25) == pytest.approx(0.1, abs=1e-9)


def test_fit_calibrator_refuses_test_split() -> None:
    scores = np.array([0.2, 0.8])
    labels = np.array([0, 1])
    with pytest.raises(PermissionError):
        fit_calibrator(scores, labels, method="temperature", split="test")
    with pytest.raises(PermissionError):
        fit_calibrator(scores, labels, method="isotonic", split="test")
    with pytest.raises(PermissionError):
        TemperatureCalibrator().fit(scores, labels, split="test")
    with pytest.raises(PermissionError):
        IsotonicCalibrator().fit(scores, labels, split="train")


def test_reject_threshold_refuses_test_split() -> None:
    with pytest.raises(PermissionError):
        select_reject_threshold([0.9, 0.1], [1, 0], split="test")


def test_run_fit_refuses_test_split_before_touching_any_file(tmp_path: Path) -> None:
    # Nothing exists under tmp_path; the refusal must come first, not a FileNotFoundError.
    with pytest.raises(PermissionError):
        fit_run_calibration(
            tmp_path / "eval",
            tmp_path / "val.json",
            tmp_path / "cal.json",
            split="test",
        )
    assert not (tmp_path / "cal.json").exists()


def test_match_detections_to_gt_hand_labels_and_ignore_regions() -> None:
    # Image 1 has one GT box (0,0,10,10) and one ignore region (50,50,10,10).
    # Predictions in xywh, processed by descending score:
    #   0.9 at (0,0,10,10): matches the GT -> TP (label 1)
    #   0.8 at (50,50,10,10): overlaps the ignore region -> dropped
    #   0.7 at (1,1,10,10): GT already matched -> FP (label 0)
    #   0.6 at (100,100,10,10): no overlap -> FP (label 0)
    gt = {
        "annotations": [
            {"image_id": 1, "bbox": [0, 0, 10, 10], "category_id": 1},
            {"image_id": 1, "bbox": [50, 50, 10, 10], "category_id": 1, "ignore": 1},
        ]
    }
    preds = [
        {"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "bbox": [50, 50, 10, 10], "score": 0.8},
        {"image_id": 1, "bbox": [1, 1, 10, 10], "score": 0.7},
        {"image_id": 1, "bbox": [100, 100, 10, 10], "score": 0.6},
    ]
    scores, labels = match_detections_to_gt_labels(gt, preds, iou_threshold=0.5)
    assert scores.tolist() == pytest.approx([0.9, 0.7, 0.6])
    assert labels.tolist() == [1, 0, 0]
