"""Real CPU kill-and-resume, corrupted-checkpoint fallback, and ONNX parity test (P4.5)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import pytest
import torch

from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.export.onnx_export import export_ultralytics_to_onnx
from leafbot.storage import ArtifactStore, atomic_write_bytes
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.run_state import TrainRunConfig
from leafbot.train.train import train


def test_real_cpu_kill_and_resume_and_corrupted_last_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """P4.5: Stop at epoch 1 -> resume to epoch 2 -> check CSV, best.pt, fallback, ONNX."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=7, num_train=4, num_val=2, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "drive_artifacts")

    cfg = TrainRunConfig(
        family="ultralytics",
        model="yolo26n",
        size="n",
        imgsz=160,
        epochs=2,
        batch=2,
        seed=42,
        dataset_version="synth_p45",
        data_yaml=str(synth.yolo_yaml),
        pretrained="yolo26n.yaml",
        device="cpu",
        workers=0,
        snapshot_every=1,
        keep_snapshots=3,
    )

    # 1. Start training and simulate runtime interruption after epoch 1
    out_1 = train(cfg, store=store, resume="auto", stop_after_epoch=1)
    assert out_1["status"] == "interrupted"
    assert out_1["completed_epoch"] == 1
    assert out_1["resumed"] is False

    run_id = out_1["run_id"]
    ckpt_dir = store.train_checkpoints_dir(run_id)
    results_csv = store.train_run_dir(run_id) / "results.csv"

    assert (ckpt_dir / "last.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()
    assert (ckpt_dir / "epoch_001.pt").is_file()
    assert results_csv.is_file()

    # Verify Drive last.pt is a valid, unstripped PyTorch checkpoint at epoch 0 (0-indexed)
    ckpt_data = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert isinstance(ckpt_data, dict) and ckpt_data.get("epoch", -1) >= 0

    with results_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_after_1 = list(csv.reader(fh))
    assert len(rows_after_1) == 2  # header + epoch 1

    # 2. Resume training automatically -> continues at epoch 2 (not 1) and finishes
    out_2 = train(cfg, store=store, resume="auto")
    assert out_2["status"] == "done"
    assert out_2["resumed"] is True
    assert out_2["resume_source"] == "last.pt"
    assert out_2["resumed_from_epoch"] == 1
    assert out_2["completed_epoch"] == 2

    with results_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_after_2 = list(csv.reader(fh))
    assert len(rows_after_2) == 3  # header + epochs 1 and 2
    epoch_nums = [int(float(r[0].strip())) for r in rows_after_2[1:]]
    assert epoch_nums == [1, 2], f"Expected unique epochs [1, 2], got {epoch_nums}"

    # Verify final best.pt loads in UltralyticsDetector and runs inference
    register_builtin_plugins()
    det_cfg = {
        "type": "yolo_ultralytics",
        "weights": str(ckpt_dir / "best.pt"),
        "imgsz": 160,
        "conf": 0.01,
        "device": "cpu",
    }
    det = DETECTORS.create("yolo_ultralytics", det_cfg)
    det.load(det_cfg)
    det.warmup(1)
    import cv2

    sample_img = cv2.imread(str(synth.sample_image))
    assert sample_img is not None
    dets = det.detect(
        [Frame(image=sample_img, frame_id=0, timestamp=0.0, session_id="p45", camera_id="c0")]
    )
    assert len(dets) == 1

    # 3. Export best.pt to ONNX (opset 17) and verify numerical parity
    onnx_out = store.train_run_dir(run_id) / "export" / "model.onnx"
    export_res = export_ultralytics_to_onnx(
        ckpt_dir / "best.pt", onnx_out, imgsz=160, opset=17, verify_images=[sample_img]
    )
    assert export_res.onnx_path.is_file()
    assert export_res.parity_passed is True

    # 4. Corrupted last.pt fallback test on a second run: corrupt last.pt after epoch 1,
    #    then resume -> must log warning, fall back to epoch_001.pt, and complete epoch 2!
    cfg_corrupt = cfg.model_copy(update={"seed": 99})
    c1 = train(cfg_corrupt, store=store, resume="auto", stop_after_epoch=1)
    assert c1["status"] == "interrupted" and c1["completed_epoch"] == 1

    c_ckpt_dir = store.train_checkpoints_dir(c1["run_id"])
    assert (c_ckpt_dir / "epoch_001.pt").is_file()
    atomic_write_bytes(c_ckpt_dir / "last.pt", b"NOT_A_VALID_TORCH_ZIP_CHECKPOINT")

    with caplog.at_level(logging.WARNING):
        c2 = train(cfg_corrupt, store=store, resume="auto")

    assert c2["status"] == "done"
    assert c2["resumed"] is True
    assert c2["resume_source"] == "fallback:epoch_001.pt"
    assert c2["completed_epoch"] == 2
    assert any("Corrupted checkpoint" in rec.message for rec in caplog.records)
    assert any("Falling back to snapshot epoch_001.pt" in rec.message for rec in caplog.records)
