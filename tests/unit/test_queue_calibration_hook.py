"""P6.3 hook in the training queue: calibrator fitted on val detections after each run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import leafbot.train.queue as queue_mod
from leafbot.confidence.calibrate import load_calibrator
from leafbot.confidence.run_fit import fit_run_calibration
from leafbot.storage import ArtifactStore
from leafbot.train.run_state import TrainRunConfig, compute_run_id

N_IMAGES = 40


def _make_gt_and_predictions() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Each image has one GT leaf; a TP prediction (rising score) and an FP (no GT)."""
    annotations = []
    predictions = []
    for i in range(N_IMAGES):
        annotations.append({"image_id": i, "bbox": [10, 10, 20, 20], "category_id": 1})
        predictions.append(
            {"image_id": i, "bbox": [10, 10, 20, 20], "score": 0.5 + 0.5 * (i / N_IMAGES)}
        )
        predictions.append(
            {"image_id": i, "bbox": [100, 100, 20, 20], "score": 0.1 + 0.4 * (i / N_IMAGES)}
        )
    gt = {"images": [], "annotations": annotations, "categories": []}
    return gt, predictions


def _write_gt_and_predictions(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    gt, predictions = _make_gt_and_predictions()
    gt_path = tmp_path / "val_gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    return gt_path, predictions


def test_fit_run_calibration_writes_calibrator_and_metrics(tmp_path: Path) -> None:
    gt_path, predictions = _write_gt_and_predictions(tmp_path)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "detections.json").write_text(json.dumps(predictions), encoding="utf-8")

    out = tmp_path / "calibration" / "calibrator.json"
    summary = fit_run_calibration(eval_dir, gt_path, out, split="val")
    assert summary is not None
    assert summary["split"] == "val"
    assert summary["num_samples"] == 80  # 40 TPs + 40 FPs, all matched or unmatched
    assert 0.0 <= summary["ece_before"] <= 1.0
    assert 0.0 <= summary["ece_after"] <= 1.0
    assert (eval_dir / "calibration.json").is_file()

    cal = load_calibrator(out)
    assert cal.meta["split"] == "val"
    assert cal.meta["num_samples"] == 80


def test_fit_run_calibration_returns_none_without_detections(tmp_path: Path) -> None:
    gt_path, _ = _write_gt_and_predictions(tmp_path)
    eval_dir = tmp_path / "empty_eval"
    eval_dir.mkdir()
    assert fit_run_calibration(eval_dir, gt_path, tmp_path / "c.json", split="val") is None
    assert not (tmp_path / "c.json").exists()


def test_fit_run_calibration_refuses_test_split(tmp_path: Path) -> None:
    gt_path, predictions = _write_gt_and_predictions(tmp_path)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "detections.json").write_text(json.dumps(predictions), encoding="utf-8")
    with pytest.raises(PermissionError):
        fit_run_calibration(eval_dir, gt_path, tmp_path / "c.json", split="test")
    assert not (tmp_path / "c.json").exists()
    assert not (eval_dir / "calibration.json").exists()


def _fake_evaluator(
    cfg: Any,
    coco_gt_path: Any,
    images_root: Any,
    out_dir: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Stand-in for the COCO evaluator: writes the raw detections the real one would write."""
    _, predictions = _make_gt_and_predictions()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "detections.json").write_text(json.dumps(predictions), encoding="utf-8")
    return {
        "map_50": 0.5,
        "map_50_95": 0.3,
        "precision_at_op": 0.9,
        "recall_at_op": 0.8,
    }


def test_post_train_artifacts_fits_calibrator_on_val_after_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue_mod, "evaluate_detector_on_coco", _fake_evaluator)
    store = ArtifactStore(tmp_path / "artifact_root")
    cfg = TrainRunConfig(family="dummy", model="dummy", size="n", imgsz=160, epochs=1)
    run_id = compute_run_id(cfg)
    gt_path, _ = _write_gt_and_predictions(tmp_path)
    images_root = tmp_path / "images"
    images_root.mkdir()

    result = queue_mod._post_train_artifacts(
        cfg,
        run_id,
        {"status": "done", "train_time_s": 1.0, "device": "cpu"},
        store,
        coco_val_json=gt_path,
        images_root=images_root,
        export_onnx=False,
        register_model=False,
    )

    val_metrics = result["val_metrics"]
    assert val_metrics["map_50"] == 0.5
    assert "ece_before" in val_metrics and "ece_after" in val_metrics
    assert "aurc_after" in val_metrics and "reject_threshold" in val_metrics

    calib_path = store.train_run_dir(run_id) / "calibration" / "calibrator.json"
    assert calib_path.is_file()
    assert load_calibrator(calib_path).meta["split"] == "val"


def test_post_train_artifacts_without_val_set_skips_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue_mod, "evaluate_detector_on_coco", _fake_evaluator)
    store = ArtifactStore(tmp_path / "artifact_root")
    cfg = TrainRunConfig(family="dummy", model="dummy", size="n", imgsz=160, epochs=1)
    run_id = compute_run_id(cfg)

    result = queue_mod._post_train_artifacts(
        cfg,
        run_id,
        {"status": "done", "train_time_s": 1.0, "device": "cpu"},
        store,
        coco_val_json=None,
        images_root=None,
        export_onnx=False,
        register_model=False,
    )
    assert "ece_before" not in result["val_metrics"]
    assert not (store.train_run_dir(run_id) / "calibration").exists()
