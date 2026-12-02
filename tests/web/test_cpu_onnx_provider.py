"""Unit tests for ONNX Runtime selection and CPU-only provider pinning in `PipelineService`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app
from leafbot.web.services.pipeline_service import PipelineService


def _seed_ultralytics_entry(
    store: ArtifactStore,
    *,
    with_onnx: bool = True,
    with_engine: bool = False,
) -> ModelEntry:
    run_id = "yolo11n_deadbeef1234"
    pt_path = store.train_checkpoints_dir(run_id) / "best.pt"
    atomic_write_bytes(pt_path, b"FAKE_PT_WEIGHTS")

    onnx_rel: str | None = None
    onnx_hash: str | None = None
    if with_onnx:
        onnx_path = store.train_run_dir(run_id) / "export" / "model.onnx"
        atomic_write_bytes(onnx_path, b"FAKE_ONNX_WEIGHTS")
        onnx_rel = onnx_path.relative_to(store.root).as_posix()
        onnx_hash = sha256_file(onnx_path)
        if with_engine:
            atomic_write_bytes(onnx_path.with_suffix(".engine"), b"FAKE_TRT_ENGINE")

    entry = ModelEntry(
        id="yolo11n_n_640_deadbeef1234",
        family="ultralytics",
        size="n",
        imgsz=640,
        run_id=run_id,
        status="done",
        weights_pt=pt_path.relative_to(store.root).as_posix(),
        weights_onnx=onnx_rel,
        sha256=sha256_file(pt_path),
        onnx_sha256=onnx_hash,
        dataset_version="synth_v1",
        val_metrics={"map_50": 0.85, "map_50_95": 0.61},
        gpu_type="cpu",
        train_time_s=10.0,
        license="AGPL-3.0",
    )
    ModelRegistry(store.registry_path()).register(entry)
    return entry


def test_ultralytics_prefers_onnx_and_pins_cpu_provider_via_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    entry = _seed_ultralytics_entry(store, with_onnx=True, with_engine=True)

    monkeypatch.setenv("LEAFBOT_WEB_CPU_ONLY", "1")
    monkeypatch.delenv("LEAFBOT_WEB_PROVIDERS", raising=False)

    svc = PipelineService(store)
    try:
        _, cfg = svc.build_pipeline_config(
            entry.id,
            overrides={"detector": {"conf": 0.2, "providers": ["CUDAExecutionProvider"]}},
        )
        assert cfg.detector.type == "onnx"
        dumped = cfg.detector.model_dump()
        assert dumped["providers"] == ["CPUExecutionProvider"]
        assert dumped["conf"] == pytest.approx(0.2)
    finally:
        svc.shutdown()


def test_ultralytics_pt_fallback_forces_cpu_in_cpu_only_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    entry = _seed_ultralytics_entry(store, with_onnx=False)

    monkeypatch.setenv("LEAFBOT_WEB_PROVIDERS", "CPUExecutionProvider")
    monkeypatch.delenv("LEAFBOT_WEB_CPU_ONLY", raising=False)

    svc = PipelineService(store)
    try:
        _, cfg = svc.build_pipeline_config(
            entry.id,
            overrides={"detector": {"device": "0", "half": True, "conf": 0.15}},
        )
        assert cfg.detector.type == "yolo_ultralytics"
        dumped = cfg.detector.model_dump()
        assert dumped["device"] == "cpu"
        assert dumped["half"] is False
        assert dumped["conf"] == pytest.approx(0.15)
    finally:
        svc.shutdown()


def test_api_configs_reports_cpu_only_and_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    _seed_ultralytics_entry(store, with_onnx=True)
    monkeypatch.setenv("LEAFBOT_WEB_CPU_ONLY", "1")
    monkeypatch.delenv("LEAFBOT_WEB_PROVIDERS", raising=False)

    app = create_app(artifact_root=store.root)
    with TestClient(app) as client:
        resp = client.get("/api/configs")
        assert resp.status_code == 200
        body = resp.json()
        assert body["cpu_only"] is True
        assert body["ort_providers"] == ["CPUExecutionProvider"]
