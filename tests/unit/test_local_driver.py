"""Unit tests for the Drive-free local training driver and WSL GPU helpers (synthetic & fast)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.data.colab import prepare_training_data
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.local_driver import LocalTrainConfig, run_local_pipeline
from leafbot.train.queue import expand_sweep
from leafbot.train.run_state import RunStateStore, compute_run_id
from leafbot.train.ultralytics_train import resolve_device

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_device_handles_auto_and_explicit() -> None:
    resolved_auto = resolve_device("auto")
    resolved_none = resolve_device(None)
    assert resolved_auto in {"0", "cpu"}
    assert resolved_auto == resolved_none
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("0") == "0"


def test_expand_sweep_overrides_preserve_s0_run_id() -> None:
    s0 = REPO_ROOT / "configs" / "sweeps" / "s0_first_run.yaml"
    _, base_cfgs = expand_sweep(s0, dataset_version="wsl_v1")
    _, local_cfgs = expand_sweep(
        s0,
        dataset_version="wsl_v1",
        data_yaml="/tmp/wsl_v1/yolo/dataset.yaml",
        batch=8,
        workers=2,
        device="0",
    )
    assert len(base_cfgs) == 1 and len(local_cfgs) == 1
    assert compute_run_id(base_cfgs[0]) == compute_run_id(local_cfgs[0])
    assert local_cfgs[0].batch == 8
    assert local_cfgs[0].workers == 2
    assert local_cfgs[0].device == "0"


def _stage_canonical_synth(artifact_root: Path, tmp_path: Path, name: str = "synth_local") -> None:
    synth = generate_synthetic_dataset(
        tmp_path / "synth_src", seed=11, num_train=8, num_val=4, num_negatives=0, video_seconds=0.5
    )
    canonical = artifact_root / "data" / "canonical" / name
    canonical.mkdir(parents=True, exist_ok=True)
    coco = json.loads(synth.coco_train.read_text(encoding="utf-8"))
    (canonical / "coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    (canonical / "meta.json").write_text(
        json.dumps({"images_dir": str(synth.root / "images"), "source_format": "synthetic"}),
        encoding="utf-8",
    )


def test_local_driver_resume_val_only_and_atomic_checkpoint_sync(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    local_stage = tmp_path / "data_local"
    sync_mirror = tmp_path / "ckpt_mirror"
    _stage_canonical_synth(artifact_root, tmp_path)

    prep = prepare_training_data(
        artifact_root,
        dataset_version="local_synth_v1",
        names=["synth_local"],
        local_root=local_stage,
        seed=42,
    )
    assert Path(prep["local_data_yaml"]).is_file()
    assert Path(prep["local_coco_val"]).is_file()
    assert (artifact_root / "data" / "training" / "local_synth_v1" / "coco_test.json").is_file()

    sweep_file = tmp_path / "local_dummy_sweep.yaml"
    sweep_file.write_text(
        yaml.safe_dump(
            {
                "name": "local_dummy_sweep",
                "base": {
                    "family": "dummy",
                    "epochs": 2,
                    "imgsz": 160,
                    "batch": 2,
                    "dataset_version": "local_synth_v1",
                    "snapshot_every": 1,
                },
                "runs": [{"model": "dummy_local", "size": "n"}],
            }
        ),
        encoding="utf-8",
    )

    # 1. Interrupted after epoch 1: checkpoints synced atomically + mirrored locally
    cfg1 = LocalTrainConfig(
        sweep_path=sweep_file,
        artifact_root=artifact_root,
        local_data_root=local_stage,
        dataset_version="local_synth_v1",
        skip_data_prep=True,
        export_onnx=False,
        register_model=True,
        heartbeat_interval_s=0.1,
        checkpoint_sync_dir=sync_mirror,
        stop_after_epoch=1,
    )
    out1 = run_local_pipeline(cfg1)
    run_id = out1["queue"]["runs"][0]["run_id"]
    state1 = RunStateStore(
        artifact_root / "runs" / "train" / run_id, run_id=run_id, total_epochs=2
    ).read()
    assert state1.status == "interrupted"
    assert state1.epoch == 1
    assert state1.heartbeat_utc is not None
    assert (sync_mirror / run_id / "checkpoints" / "last.pt").is_file()
    assert (sync_mirror / run_id / "status.json").is_file()
    assert not list((sync_mirror / run_id / "checkpoints").glob("*.tmp*"))

    # 2. Resume to completion: evaluates val ONLY, builds leaderboard, updates mirror
    cfg2 = LocalTrainConfig(
        sweep_path=sweep_file,
        artifact_root=artifact_root,
        local_data_root=local_stage,
        dataset_version="local_synth_v1",
        skip_data_prep=True,
        export_onnx=False,
        register_model=True,
        heartbeat_interval_s=0.1,
        checkpoint_sync_dir=sync_mirror,
    )
    out2 = run_local_pipeline(cfg2)
    assert out2["queue"]["executed_ids"] == [run_id]
    assert out2["queue"]["runs"][0]["status"] == "done"
    assert out2["queue"]["runs"][0]["epoch"] == 2
    assert len(out2["evaluated"]) == 1
    metrics = json.loads(Path(out2["evaluated"][0]).read_text(encoding="utf-8"))
    assert metrics["split"] == "val"
    assert out2["leaderboard_md"] and Path(out2["leaderboard_md"]).is_file()
    assert (sync_mirror / run_id / "checkpoints" / "best.pt").is_file()

    # 3. Third run skips completed run (zero duplicate work)
    out3 = run_local_pipeline(cfg2)
    assert out3["queue"]["executed_ids"] == []
    assert out3["queue"]["skipped_ids"] == [run_id]


def test_train_local_cli_and_script_entrypoint(tmp_path: Path) -> None:
    runner = CliRunner()
    help_res = runner.invoke(app, ["train", "local", "--help"], env={"COLUMNS": "160"})
    assert help_res.exit_code == 0
    assert "--artifact-root" in help_res.output
    assert "--checkpoint-sync-dir" in help_res.output

    bad_batch = runner.invoke(
        app,
        [
            "train",
            "local",
            "--sweep",
            str(REPO_ROOT / "configs/sweeps/s0_first_run.yaml"),
            "--artifact-root",
            str(tmp_path / "art"),
            "--batch",
            "not_an_int",
        ],
    )
    assert bad_batch.exit_code == 2


def test_prepare_training_data_preserves_same_named_images_in_different_folders(
    tmp_path: Path,
) -> None:
    """RV01-001: same basename in TRAIN/ and TEST/ stays distinct on disk and in YOLO exports."""
    import cv2
    import numpy as np

    artifact_root = tmp_path / "artifacts"
    raw_imgs = artifact_root / "data" / "raw" / "plantdoc_like"
    (raw_imgs / "TRAIN").mkdir(parents=True)
    (raw_imgs / "TEST").mkdir(parents=True)

    # Create 10 distinct images, including two with identical basename '0.jpg' and different sizes.
    specs: list[tuple[str, int, int]] = [
        ("TRAIN/0.jpg", 220, 376),
        ("TEST/0.jpg", 480, 360),
        ("TRAIN/1.jpg", 320, 240),
        ("TEST/1.jpg", 400, 300),
        ("TRAIN/2.jpg", 300, 300),
        ("TRAIN/3.jpg", 310, 250),
        ("TRAIN/4.jpg", 330, 260),
        ("TRAIN/5.jpg", 340, 270),
        ("TRAIN/6.jpg", 350, 280),
        ("TRAIN/7.jpg", 360, 290),
    ]
    rng = np.random.default_rng(123)
    coco_images = []
    coco_anns = []
    for idx, (rel, w, h) in enumerate(specs, start=1):
        img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(raw_imgs / rel), img)
        coco_images.append({"id": idx, "file_name": rel, "width": w, "height": h})
        coco_anns.append(
            {
                "id": idx,
                "image_id": idx,
                "category_id": 1,
                "bbox": [10.0, 10.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            }
        )

    canonical = artifact_root / "data" / "canonical" / "plantdoc_like"
    canonical.mkdir(parents=True)
    (canonical / "coco.json").write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_anns,
                "categories": [{"id": 1, "name": "leaf"}],
            }
        ),
        encoding="utf-8",
    )
    (canonical / "meta.json").write_text(
        json.dumps({"images_dir": str(raw_imgs), "source_format": "voc"}), encoding="utf-8"
    )

    prep = prepare_training_data(
        artifact_root,
        dataset_version="dup_test_v1",
        names=["plantdoc_like"],
        local_root=tmp_path / "local_stage",
        seed=42,
    )
    assert prep["images"] == len(specs)
    train_root = artifact_root / "data" / "training" / "dup_test_v1"
    disk_imgs = list((train_root / "images").iterdir())
    assert len(disk_imgs) == len(specs)

    # Every split's COCO image count == distinct file_names == YOLO files (train/val),
    # and every copied image has the exact dimensions recorded in its COCO entry.
    seen_all: set[str] = set()
    for split in ("train", "val", "test"):
        sub = json.loads((train_root / f"coco_{split}.json").read_text(encoding="utf-8"))
        names = [im["file_name"] for im in sub["images"]]
        assert len(names) == len(set(names))
        seen_all.update(names)
        for im in sub["images"]:
            arr = cv2.imread(str(train_root / "images" / im["file_name"]))
            assert arr is not None
            assert (arr.shape[1], arr.shape[0]) == (im["width"], im["height"])
        if split in ("train", "val"):
            yolo_imgs = list((train_root / "yolo" / "images" / split).iterdir())
            yolo_lbls = list((train_root / "yolo" / "labels" / split).iterdir())
            assert len(yolo_imgs) == len(names) == len(yolo_lbls)
    assert len(seen_all) == len(specs)


def test_prepare_training_data_fails_hard_on_duplicate_filename(tmp_path: Path) -> None:
    """RV01-001: two non-ambiguous records mapping to the same filename must fail hard."""
    import cv2
    import numpy as np
    import pytest

    artifact_root = tmp_path / "artifacts"
    raw_imgs = artifact_root / "data" / "raw" / "dup_ds"
    raw_imgs.mkdir(parents=True)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(raw_imgs / "same.jpg"), img)

    canonical = artifact_root / "data" / "canonical" / "dup_ds"
    canonical.mkdir(parents=True)
    (canonical / "coco.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "same.jpg", "width": 160, "height": 120},
                    {"id": 2, "file_name": "same.jpg", "width": 160, "height": 120},
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "leaf"}],
            }
        ),
        encoding="utf-8",
    )
    (canonical / "meta.json").write_text(
        json.dumps({"images_dir": str(raw_imgs), "source_format": "voc"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Duplicate training filename"):
        prepare_training_data(
            artifact_root,
            dataset_version="dup_fail",
            names=["dup_ds"],
            local_root=tmp_path / "local_stage",
            seed=42,
        )
