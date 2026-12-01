"""Unit tests for smoke-level parameter table, Colab Drive temp cleanup, and subprocess kill."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

import leafbot.testing.smoke as smoke_mod
from leafbot.export.onnx_export import OnnxExportResult
from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text
from leafbot.testing.smoke import (
    SMOKE_LEVEL_PARAMS,
    get_smoke_level_params,
    run_smoke,
    run_subprocess_kill_and_resume,
)
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.run_state import TrainRunConfig, compute_run_id


def test_smoke_level_parameter_table() -> None:
    """Both `cpu` and `colab` smoke levels match plan section 3 parameters."""
    assert set(SMOKE_LEVEL_PARAMS) == {"cpu", "colab"}

    cpu = get_smoke_level_params("cpu")
    assert cpu.imgsz == 160
    assert cpu.epochs == 2
    assert cpu.interrupt_after_epoch == 1
    assert cpu.device == "cpu"
    assert cpu.use_artifact_root_temp is False
    assert cpu.hard_kill_subprocess is False

    colab = get_smoke_level_params("colab")
    assert colab.imgsz == 320
    assert colab.epochs == 3
    assert colab.interrupt_after_epoch == 1
    assert colab.device == "0"
    assert colab.use_artifact_root_temp is True
    assert colab.hard_kill_subprocess is True


def test_colab_smoke_creates_and_cleans_temp_folder_under_artifact_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Colab level puts its temp store under ARTIFACT_ROOT and removes ONLY that folder on exit."""
    fake_drive = tmp_path / "MyDrive_leafbot"
    fake_drive.mkdir()
    precious = fake_drive / "keep_me.txt"
    precious.write_text("existing-drive-data", encoding="utf-8")
    monkeypatch.setenv("ARTIFACT_ROOT", str(fake_drive))

    observed: dict[str, Any] = {}

    def fake_kill_and_resume(
        train_cfg: TrainRunConfig,
        store: ArtifactStore,
        *,
        interrupt_after_epoch: int = 1,
        **_kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        observed["imgsz"] = train_cfg.imgsz
        observed["epochs"] = train_cfg.epochs
        observed["device"] = train_cfg.device
        observed["interrupt_after_epoch"] = interrupt_after_epoch
        observed["store_root"] = store.root
        assert store.root.parent == fake_drive
        assert store.root.name.startswith("leafbot_smoke_colab_")

        run_id = compute_run_id(train_cfg)
        ckpt_dir = store.train_checkpoints_dir(run_id)
        atomic_write_bytes(ckpt_dir / "last.pt", b"MOCK_LAST")
        atomic_write_bytes(ckpt_dir / "best.pt", b"MOCK_BEST")
        rows = ["epoch,mAP50"] + [f"{ep},0.5" for ep in range(1, train_cfg.epochs + 1)]
        atomic_write_text(store.train_run_dir(run_id) / "results.csv", "\n".join(rows) + "\n")
        return (
            {"run_id": run_id, "killed": True, "killed_at_epoch": 1},
            {
                "run_id": run_id,
                "status": "done",
                "resumed": True,
                "resumed_from_epoch": 1,
                "completed_epoch": train_cfg.epochs,
                "train_time_s": 0.1,
            },
        )

    real_eval = smoke_mod.evaluate_detector_on_coco

    def fake_eval(cfg: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if cfg.detector.type == "yolo_ultralytics":
            out_dir = Path(args[2])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "run.json").write_text("{}", encoding="utf-8")
            (out_dir / "metrics.json").write_text("{}", encoding="utf-8")
            return {"backend": "yolo_ultralytics", "map_50": 0.5}
        return real_eval(cfg, *args, **kwargs)

    def fake_export(
        _weights: Path, out_onnx: Path, *, imgsz: int, opset: int = 17, **_kw: Any
    ) -> OnnxExportResult:
        atomic_write_bytes(out_onnx, b"MOCK_ONNX")
        from leafbot.storage import sha256_file

        return OnnxExportResult(
            onnx_path=out_onnx,
            onnx_sha256=sha256_file(out_onnx),
            opset=opset,
            imgsz=imgsz,
            max_abs_diff=0.0,
            parity_passed=True,
        )

    def fake_web_steps(
        _laptop_dir: Path, _model_id: str, _synth: Any
    ) -> list[smoke_mod.SmokeStepResult]:
        return [
            smoke_mod.SmokeStepResult(name="web_infer_image", passed=True, detail="mocked"),
            smoke_mod.SmokeStepResult(name="web_video_job", passed=True, detail="mocked"),
            smoke_mod.SmokeStepResult(name="web_live_stream", passed=True, detail="mocked"),
        ]

    monkeypatch.setattr(smoke_mod, "run_subprocess_kill_and_resume", fake_kill_and_resume)
    monkeypatch.setattr(smoke_mod, "evaluate_detector_on_coco", fake_eval)
    monkeypatch.setattr(smoke_mod, "export_ultralytics_to_onnx", fake_export)
    monkeypatch.setattr(smoke_mod, "_run_web_smoke_steps", fake_web_steps)

    steps = run_smoke(level="colab", skip_colab_check=True)
    assert len(steps) >= 17  # 11 P1-P4 steps + 3 P6 steps + 3 web steps
    assert all(s.passed for s in steps)
    assert observed["imgsz"] == 320
    assert observed["epochs"] == 3
    assert observed["device"] == "0"
    assert observed["interrupt_after_epoch"] == 1

    # Temp folder under ARTIFACT_ROOT was deleted, while sibling files remain untouched
    assert not observed["store_root"].exists()
    assert precious.is_file() and precious.read_text(encoding="utf-8") == "existing-drive-data"


def test_subprocess_hard_kill_and_resume_on_cpu(tmp_path: Path) -> None:
    """Exercises the real subprocess hard-kill + resume helper on CPU synthetic data."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=13, num_train=4, num_val=2, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "drive_smoke")
    train_cfg = TrainRunConfig(
        family="ultralytics",
        model="yolo26n",
        size="n",
        imgsz=160,
        epochs=3,
        batch=2,
        seed=42,
        dataset_version="synth_kill_test",
        data_yaml=str(synth.yolo_yaml),
        pretrained="yolo26n.yaml",
        device="cpu",
        workers=0,
        snapshot_every=1,
        keep_snapshots=3,
    )

    killed_info, resumed = run_subprocess_kill_and_resume(train_cfg, store, interrupt_after_epoch=1)
    assert killed_info["killed"] is True
    assert 1 <= killed_info["killed_at_epoch"] < 3
    assert resumed["status"] == "done"
    assert resumed["resumed"] is True
    assert resumed["completed_epoch"] == 3

    results_csv = store.train_run_dir(resumed["run_id"]) / "results.csv"
    with results_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    epochs = [int(float(r[0].strip())) for r in rows[1:]]
    assert epochs == [1, 2, 3], f"Expected unique epochs [1, 2, 3], got {epochs}"
