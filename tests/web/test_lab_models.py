"""Model picker data for the Web Lab (step 3): formats, sizes and measured FPS/mAP."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app


def _seed(store: ArtifactStore) -> None:
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_pick") / "best.pt"
    atomic_write_bytes(pt, b"X" * 1234)
    reg.register(
        ModelEntry(
            id="yolo_picker_int8",
            family="dummy",
            size="n",
            imgsz=512,
            run_id="run_pick",
            status="done",
            weights_pt=pt.relative_to(store.root).as_posix(),
            sha256=sha256_file(pt),
            dataset_version="wsl_v2",
            val_metrics={"map_50": 0.8158},
            license="AGPL-3.0",
        )
    )
    atomic_write_text(
        store.eval_run_dir("val_run_pick") / "bench.json",
        json.dumps({"fps": 42.5, "latency_ms": 23.5}),
    )
    pending = store.train_checkpoints_dir("run_todo") / "best.pt"
    atomic_write_bytes(pending, b"TODO")
    reg.register(
        ModelEntry(
            id="todo_model",
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_todo",
            status="running",
            weights_pt=pending.relative_to(store.root).as_posix(),
            sha256=sha256_file(pending),
            dataset_version="wsl_v2",
            val_metrics={},
        )
    )


def test_model_picker_lists_eligible_models_with_measured_numbers(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "art")
    _seed(store)
    app = create_app(artifact_root=store.root, lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        resp = client.get("/api/lab/models")
    assert resp.status_code == 200, resp.text
    rows = resp.json()["models"]
    assert [r["id"] for r in rows] == ["yolo_picker_int8"]  # not-done models are hidden
    row = rows[0]
    assert row["input_size"] == 512
    assert row["available_formats"] == ["pytorch"]
    assert row["artifacts"][0]["precision"] == "unknown"  # name has no precision token
    assert row["size_on_disk_bytes"] == 1234
    assert row["measured"]["fps"] == 42.5
    assert row["measured"]["fps_source"] == "eval bench.json"
    assert row["measured"]["map_50"] == 0.8158
    assert row["measured"]["map_50_source"] == "registry"
    assert "copyleft" in row["license"]


def test_model_picker_reports_missing_measurements_as_null(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "art")
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_bare")
    atomic_write_bytes(pt / "best.pt", b"Y")
    reg.register(
        ModelEntry(
            id="bare_model",
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_bare",
            status="done",
            weights_pt=(pt / "best.pt").relative_to(store.root).as_posix(),
            sha256=sha256_file(pt / "best.pt"),
            dataset_version="wsl_v2",
            val_metrics={"map_50": 0.5},
            license="MIT",
        )
    )
    app = create_app(artifact_root=store.root, lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        row = client.get("/api/lab/models").json()["models"][0]
    assert row["measured"]["fps"] is None
    assert row["measured"]["fps_source"] is None
    assert row["license"] == "MIT"
