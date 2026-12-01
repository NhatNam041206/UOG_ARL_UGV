"""Unit tests for training queue, registry, CLI, optional trainers, docs & notebook (P4.6-P4.11)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text
from leafbot.train.mmdet_train import build_mmdet_train_command, train_mmdet
from leafbot.train.queue import expand_sweep, get_queue_status, run_queue
from leafbot.train.registry import ModelEntry, ModelRegistry, sync_models
from leafbot.train.rfdetr_train import build_rfdetr_train_kwargs, train_rfdetr
from leafbot.train.run_state import RunStateStore, TrainRunConfig, compute_run_id
from leafbot.train.train import TRAINERS, register_trainer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sweep_yamls_expand_cleanly() -> None:
    s1_t1_name, s1_t1 = expand_sweep(REPO_ROOT / "configs/sweeps/s1_models_tier1.yaml")
    s1_t2_name, s1_t2 = expand_sweep(REPO_ROOT / "configs/sweeps/s1_models_tier2.yaml")
    s2_name, s2 = expand_sweep(REPO_ROOT / "configs/sweeps/s2_imgsz.yaml")

    assert s1_t1_name == "s1_models_tier1"
    assert len(s1_t1) == 6
    assert {c.model for c in s1_t1} == {
        "yolo26n",
        "yolo26s",
        "yolo11n",
        "yolov8n",
        "rfdetr-n",
        "yolo26n-seg",
    }

    assert s1_t2_name == "s1_models_tier2"
    assert len(s1_t2) == 6

    assert s2_name == "s2_imgsz"
    assert len(s2) == 9  # 3 models x 3 input sizes (416, 512, 640)
    assert {c.imgsz for c in s2} == {416, 512, 640}


def test_queue_running_twice_does_no_duplicate_work(tmp_path: Path) -> None:
    sweep_file = tmp_path / "dummy_sweep.yaml"
    sweep_file.write_text(
        yaml.safe_dump(
            {
                "name": "dummy_test_sweep",
                "base": {
                    "family": "dummy",
                    "epochs": 3,
                    "imgsz": 160,
                    "dataset_version": "synth_v1",
                    "data_yaml": "unused.yaml",
                    "snapshot_every": 1,
                },
                "runs": [
                    {"model": "dummy_a", "size": "n"},
                    {"model": "dummy_b", "size": "s"},
                ],
            }
        ),
        encoding="utf-8",
    )

    store = ArtifactStore(tmp_path / "artifacts")

    # First run executes both runs and registers both models
    first = run_queue(sweep_file, store=store, export_onnx=False, register_model=True)
    assert first["total_runs"] == 2
    assert len(first["executed_ids"]) == 2
    assert first["skipped_ids"] == []
    assert Path(first["queue_file"]).is_file()

    # Second run skips both runs (zero duplicate work)
    second = run_queue(sweep_file, store=store, export_onnx=False, register_model=True)
    assert second["executed_ids"] == []
    assert len(second["skipped_ids"]) == 2

    # Queue status reports both done
    status_rows = get_queue_status(sweep_file, store)
    assert all(r["status"] == "done" and r["epoch"] == 3 for r in status_rows)


def test_queue_resumes_interrupted_and_respects_max_hours_and_retry_failed(tmp_path: Path) -> None:
    sweep_file = tmp_path / "resume_sweep.yaml"
    sweep_file.write_text(
        yaml.safe_dump(
            {
                "name": "resume_sweep",
                "base": {
                    "family": "dummy",
                    "epochs": 3,
                    "imgsz": 160,
                    "dataset_version": "synth_v1",
                    "data_yaml": "unused.yaml",
                },
                "runs": [
                    {"model": "m1", "size": "n"},
                    {"model": "m2", "size": "s"},
                ],
            }
        ),
        encoding="utf-8",
    )
    store = ArtifactStore(tmp_path / "artifacts")

    # max_hours=0.0 stops before starting any run
    capped = run_queue(sweep_file, store=store, max_hours=0.0, export_onnx=False)
    assert capped["stopped_by_time_budget"] is True
    assert capped["executed_ids"] == []

    # Mark second run as failed; without retry_failed it is skipped
    _, cfgs = expand_sweep(sweep_file)
    rid2 = compute_run_id(cfgs[1])
    RunStateStore(store.train_run_dir(rid2), run_id=rid2, total_epochs=3).transition(
        "failed", error="boom"
    )

    partial = run_queue(sweep_file, store=store, retry_failed=False, export_onnx=False)
    assert len(partial["executed_ids"]) == 1
    assert rid2 in partial["skipped_ids"]

    # With retry_failed=True, only the failed run executes
    retried = run_queue(sweep_file, store=store, retry_failed=True, export_onnx=False)
    assert retried["executed_ids"] == [rid2]


def test_p411_custom_dummy_backend_registered_and_trained_through_queue(tmp_path: Path) -> None:
    """Follows docs/ADDING_A_METHOD.md: register a new family trainer and run through queue."""
    family_name = "custom_doc_demo"
    calls: list[str] = []

    @register_trainer(family_name)
    def _train_custom_demo(
        run_cfg: TrainRunConfig,
        *,
        run_id: str,
        store: ArtifactStore,
        state_store: RunStateStore,
        syncer: Any,
        resume: str = "auto",
        stop_after_epoch: int | None = None,
    ) -> dict[str, Any]:
        _ = (store, state_store, resume, stop_after_epoch)
        calls.append(run_id)
        local_dir = tmp_path / "custom_local"
        local_dir.mkdir(exist_ok=True)
        for ep in range(1, run_cfg.epochs + 1):
            lp = local_dir / "last.pt"
            bp = local_dir / "best.pt"
            cp = local_dir / "results.csv"
            atomic_write_bytes(lp, f"CUSTOM:{ep}".encode())
            atomic_write_bytes(bp, f"CUSTOM:{ep}".encode())
            atomic_write_text(cp, f"epoch,mAP50\n{ep},0.75\n")
            syncer.sync_epoch(ep, local_last=lp, local_best=bp, local_results_csv=cp)
        return {
            "run_id": run_id,
            "completed_epoch": run_cfg.epochs,
            "interrupted_early": False,
            "best_val_map50": 0.75,
            "train_time_s": 0.05,
            "device": "cpu",
            "batch": 1,
        }

    try:
        sweep_file = tmp_path / "custom_sweep.yaml"
        sweep_file.write_text(
            yaml.safe_dump(
                {
                    "name": "custom_demo_sweep",
                    "base": {
                        "family": family_name,
                        "epochs": 2,
                        "imgsz": 160,
                        "dataset_version": "doc_test",
                        "data_yaml": "unused.yaml",
                    },
                    "runs": [{"model": "custom_net", "size": "tiny"}],
                }
            ),
            encoding="utf-8",
        )
        store = ArtifactStore(tmp_path / "artifacts")
        res = run_queue(sweep_file, store=store, export_onnx=False, register_model=True)
        assert len(res["executed_ids"]) == 1
        assert len(calls) == 1
        models = ModelRegistry(store.registry_path()).list_models(only_done=True)
        assert len(models) == 1 and models[0].family == family_name
    finally:
        TRAINERS.pop(family_name, None)


def test_model_registry_sync_and_cli_commands(tmp_path: Path) -> None:
    """P4.8: Laptop lists the exact same models as Drive after `leafbot models sync`."""
    drive_store = ArtifactStore(tmp_path / "drive")
    weights_path = drive_store.train_checkpoints_dir("run_1") / "best.pt"
    onnx_path = drive_store.train_run_dir("run_1") / "export" / "model.onnx"
    atomic_write_bytes(weights_path, b"FAKE_PT_WEIGHTS")
    atomic_write_bytes(onnx_path, b"FAKE_ONNX_MODEL")

    from leafbot.storage import sha256_file

    entry = ModelEntry(
        id="yolo26n_n_640_abc123",
        family="ultralytics",
        size="n",
        imgsz=640,
        run_id="run_1",
        status="done",
        weights_pt=weights_path.relative_to(drive_store.root).as_posix(),
        weights_onnx=onnx_path.relative_to(drive_store.root).as_posix(),
        sha256=sha256_file(weights_path),
        onnx_sha256=sha256_file(onnx_path),
        dataset_version="combined_v1",
        val_metrics={"map_50": 0.87, "map_50_95": 0.61},
        gpu_type="T4",
        train_time_s=120.5,
        license="AGPL-3.0",
    )
    ModelRegistry(drive_store.registry_path()).register(entry)

    laptop_root = tmp_path / "laptop"
    runner = CliRunner()

    sync_res = runner.invoke(
        app,
        ["models", "sync", "--from", str(drive_store.root), "--to", str(laptop_root)],
    )
    assert sync_res.exit_code == 0, sync_res.output

    drive_list = runner.invoke(
        app, ["models", "list", "--artifact-root", str(drive_store.root), "--json"]
    )
    laptop_list = runner.invoke(
        app, ["models", "list", "--artifact-root", str(laptop_root), "--json"]
    )
    assert drive_list.exit_code == 0 and laptop_list.exit_code == 0
    assert json.loads(drive_list.output) == json.loads(laptop_list.output)
    assert (laptop_root / entry.weights_pt).is_file()
    assert (laptop_root / str(entry.weights_onnx)).is_file()

    # SHA-256 mismatch detection during sync
    bad_store = ArtifactStore(tmp_path / "bad_drive")
    bad_pt = bad_store.train_checkpoints_dir("run_bad") / "best.pt"
    atomic_write_bytes(bad_pt, b"ORIGINAL")
    ModelRegistry(bad_store.registry_path()).register(
        entry.model_copy(
            update={
                "id": "bad_model",
                "weights_pt": bad_pt.relative_to(bad_store.root).as_posix(),
                "weights_onnx": None,
                "sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_models(bad_store, tmp_path / "bad_laptop")


def test_optional_trainer_builders_and_lazy_imports(tmp_path: Path) -> None:
    rf_cfg = TrainRunConfig(
        family="rfdetr",
        model="rfdetr-n",
        size="N",
        imgsz=560,
        epochs=10,
        batch=4,
        dataset_version="v1",
        data_yaml=str(tmp_path / "coco_dir"),
    )
    rf_kwargs = build_rfdetr_train_kwargs(
        rf_cfg, output_dir=tmp_path / "out", resume_ckpt=tmp_path / "last.pt"
    )
    assert rf_kwargs["epochs"] == 10
    assert rf_kwargs["resolution"] == 560
    assert rf_kwargs["resume"] == str(tmp_path / "last.pt")

    mm_cfg = TrainRunConfig(
        family="mmdet",
        model="rtmdet-tiny",
        size="tiny",
        imgsz=640,
        epochs=12,
        dataset_version="v1",
        data_yaml=str(tmp_path / "mmdet_cfg.py"),
    )
    mm_cmd = build_mmdet_train_command(
        mm_cfg, work_dir=tmp_path / "mm_work", resume_ckpt=tmp_path / "last.pt"
    )
    assert "--resume" in mm_cmd and str(tmp_path / "last.pt") in mm_cmd

    store = ArtifactStore(tmp_path / "artifacts")
    state_store = RunStateStore(store.train_run_dir("r_opt"), run_id="r_opt", total_epochs=1)
    from leafbot.train.checkpoint_sync import CheckpointSyncer

    syncer = CheckpointSyncer(store, "r_opt", state_store)
    if importlib.util.find_spec("rfdetr") is None:
        with pytest.raises(ImportError, match="rfdetr"):
            train_rfdetr(
                rf_cfg, run_id="r_opt", store=store, state_store=state_store, syncer=syncer
            )
    if importlib.util.find_spec("mmdet") is None:
        with pytest.raises(ImportError, match="mmdet"):
            train_mmdet(mm_cfg, run_id="r_opt", store=store, state_store=state_store, syncer=syncer)


def test_colab_notebook_is_valid_nbformat_and_thin() -> None:
    """P4.9: Notebook is valid nbformat v4 JSON, has all sections, and has no training logic."""
    nb_path = REPO_ROOT / "notebooks" / "leafbot_train_compare.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 10

    full_markdown = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "markdown"
    )
    for section_marker in (
        "## 0. Settings",
        "## 1. Setup",
        "## 1b. Smoke Test",
        "## 2. Data",
        "## 3. Queue Status",
        "## 4. Train",
        "## 5. Evaluate",
        "## 6. Compare",
        "## 7. Register and Export",
        "## 8. Quick Preview",
    ):
        assert section_marker in full_markdown, f"Notebook missing section {section_marker}"

    # Verify every Python code cell parses cleanly (ignoring `!shell` magics) and defines no
    # training loops, functions, or classes.
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        py_lines = [
            line
            for line in cell.get("source", [])
            if not line.lstrip().startswith("!") and not line.lstrip().startswith("%")
        ]
        src = "".join(py_lines).strip()
        if not src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            assert not isinstance(
                node, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ), f"Notebook cell {cell.get('id')} must stay thin (found {type(node).__name__})"
