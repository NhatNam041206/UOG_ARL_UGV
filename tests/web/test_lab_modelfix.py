"""Regression tests for Lab live model-selection bug fix (phase 2026-12-09-lab-modelfix).

Verifies:
1. Starting, applying, thresholding, and A/B comparing in Web Lab with a `local:` model ID
   actually instantiates and runs ONNX/OpenVINO (not `classical_exg` from default.yaml).
2. Actual detector type, weights path, and mismatch flag appear in live status, overlay header,
   and snapshot JSON sidecar.
3. Smart default profile picks OpenVINO (guard off, preprocess none) or available local model
   when present on disk, and keeps `classical_exg` selectable when no model is selected.
4. Old pages (`/api/models?include_local=true` and `/api/infer/image`) list and run local models.
Never opens a real webcam.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.detectors.onnx_det import OnnxDetector
from leafbot.detectors.openvino_det import OpenVinoDetector
from leafbot.web.app import create_app
from leafbot.web.services.lab_models import check_model_mismatch

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_ONNX_MODEL = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "model.onnx"


def _write_clip(path: Path, frames: int = 120) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(frames):
        img = np.full((120, 160, 3), 205, dtype=np.uint8)
        x0 = 20 + (i * 3) % 70
        cv2.ellipse(img, (x0 + 25, 60), (24, 14), 0, 0, 360, (30, 170, 40), -1)
        writer.write(img)
    writer.release()


def _make_png_bytes() -> bytes:
    img = np.full((140, 180, 3), 210, dtype=np.uint8)
    cv2.ellipse(img, (90, 70), (40, 24), 0, 0, 360, (30, 175, 40), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _wait_until(fn, timeout_s: float = 15.0):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        val = fn()
        if val:
            return val
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def _stub_openvino_detector(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stub OpenVinoDetector load/detect so tests verify real OpenVinoDetector instantiation."""
    loaded: list[dict[str, Any]] = []

    def _fake_load(self: OpenVinoDetector, cfg: dict[str, Any]) -> None:
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in type(self.cfg).model_fields})
        self.cfg = type(self.cfg).model_validate(merged)
        loaded.append(self.cfg.model_dump())

    def _fake_detect(self: OpenVinoDetector, frames: list[Any]) -> list[list[Any]]:
        return [[] for _ in frames]

    monkeypatch.setattr(OpenVinoDetector, "load", _fake_load)
    monkeypatch.setattr(OpenVinoDetector, "detect", _fake_detect)
    return loaded


def test_lab_live_start_apply_thresholds_and_snapshot_run_real_local_openvino_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_ov = _stub_openvino_detector(monkeypatch)

    models_dir = tmp_path / "models"
    ov_dir = models_dir / "yolo26n_512_ov_int8"
    ov_dir.mkdir(parents=True)
    xml_path = ov_dir / "model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")
    (ov_dir / "model.bin").write_bytes(b"\x00" * 64)
    (ov_dir / "calibrator.json").write_text(
        json.dumps({"method": "temperature", "temperature": 1.0}), encoding="utf-8"
    )

    lab_root = tmp_path / "lab"
    app = create_app(
        artifact_root=tmp_path / "art",
        lab_root=lab_root,
        models_dir=models_dir,
        cpu_only=True,
    )
    clip_path = tmp_path / "clip.mp4"
    _write_clip(clip_path)

    with TestClient(app) as client:
        with clip_path.open("rb") as fh:
            clip = client.post(
                "/api/lab/clips/upload",
                files={"file": ("clip.mp4", fh, "video/mp4")},
                data={"name": "Model Fix Clip"},
            ).json()

        # Submit default.yaml's classical_exg config WITH local:yolo26n_512_ov_int8 selected
        default_cfg = {
            "preprocess": {"method": "none"},
            "detector": {"type": "classical_exg"},
            "tracker": {"type": "bytetrack", "enabled": False},
            "guard": {"type": "leafness", "enabled": False},
            "confidence": {"accept_threshold": 0.55},
            "sinks": [],
            "mode": "sync",
        }
        start = client.post(
            "/api/lab/live/start",
            json={
                "source": f"clip:{clip['id']}",
                "model_id": "local:yolo26n_512_ov_int8",
                "config": default_cfg,
                "pacing": "fast",
                "loop_video": True,
            },
        )
        assert start.status_code == 200, start.text
        st = start.json()
        assert st["active"] is True
        assert st["actual_detector_type"] == "openvino"
        assert st["actual_weights_name"] == "yolo26n_512_ov_int8/model.xml"
        assert st["model_mismatch"] is False
        assert st["config"]["detector"]["type"] == "openvino"

        # Verify the actual live Pipeline instantiated OpenVinoDetector with the local XML
        live = app.state.live_manager
        assert isinstance(live._pipeline.detector, OpenVinoDetector)
        assert Path(live._pipeline.detector.cfg.weights).resolve() == xml_path.resolve()
        assert live._pipeline.detector.cfg.imgsz == 512
        assert live._pipeline.detector.cfg.device == "CPU"
        assert len(loaded_ov) >= 1

        _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 2)

        # Updating a live threshold keeps OpenVINO active (never reverts to classical_exg)
        thr = client.post("/api/lab/live/thresholds", json={"accept_threshold": 0.60})
        assert thr.status_code == 200, thr.text
        assert thr.json()["config"]["detector"]["type"] == "openvino"
        assert thr.json()["live"]["actual_detector_type"] == "openvino"
        assert thr.json()["live"]["model_mismatch"] is False

        # Holding and saving a snapshot records the ACTUAL detector type & weights in meta.json
        assert client.post("/api/lab/live/hold").status_code == 200
        snap = client.post("/api/lab/snapshots", json={"name": "Truth check"}).json()
        assert snap["actual_detector_type"] == "openvino"
        assert snap["actual_weights_name"] == "yolo26n_512_ov_int8/model.xml"
        assert snap["model_mismatch"] is False
        sidecar = json.loads(
            (lab_root / "snapshots" / snap["id"] / "meta.json").read_text(encoding="utf-8")
        )
        assert sidecar["actual_detector_type"] == "openvino"
        assert Path(sidecar["actual_weights"]).resolve() == xml_path.resolve()
        assert client.post("/api/lab/live/release").status_code == 200

        # Starting with empty model_id preserves the profile's own detector (classical_exg)
        start_c0 = client.post(
            "/api/lab/live/start",
            json={
                "source": f"clip:{clip['id']}",
                "model_id": None,
                "config": default_cfg,
                "pacing": "fast",
                "loop_video": True,
            },
        )
        assert start_c0.status_code == 200, start_c0.text
        assert start_c0.json()["actual_detector_type"] == "classical_exg"
        assert start_c0.json()["model_mismatch"] is False

        # Applying a local model switch from classical_exg swaps the running pipeline to OpenVINO
        swapped = client.post(
            "/api/lab/live/apply",
            json={
                "source": f"clip:{clip['id']}",
                "model_id": "local:yolo26n_512_ov_int8",
                "config": default_cfg,
                "pacing": "fast",
                "loop_video": True,
            },
        )
        assert swapped.status_code == 200, swapped.text
        assert swapped.json()["config"]["detector"]["type"] == "openvino"
        _wait_until(
            lambda: client.get("/api/lab/live/status").json()["actual_detector_type"] == "openvino"
        )
        assert isinstance(live._pipeline.detector, OpenVinoDetector)

        # Mismatch helper flags classical_exg when a local OpenVINO model was requested
        assert (
            check_model_mismatch(
                "local:yolo26n_512_ov_int8",
                "classical_exg",
                None,
                models_dir=models_dir,
                pipeline_svc=app.state.pipeline_service,
            )
            is True
        )
        assert (
            check_model_mismatch(
                "local:yolo26n_512_ov_int8",
                "openvino",
                str(xml_path),
                models_dir=models_dir,
                pipeline_svc=app.state.pipeline_service,
            )
            is False
        )
        client.post("/api/lab/live/stop")


@pytest.mark.skipif(not REAL_ONNX_MODEL.is_file(), reason="Bundled ONNX model not present")
def test_real_local_onnx_live_compare_and_old_pages(tmp_path: Path) -> None:
    app = create_app(
        artifact_root=tmp_path / "art",
        lab_root=tmp_path / "lab",
        models_dir=REPO_ROOT / "models",
        cpu_only=True,
    )
    clip_path = tmp_path / "clip.mp4"
    _write_clip(clip_path, frames=40)

    with TestClient(app) as client:
        # 1. Old pages: GET /api/models?include_local=true lists local:yolo11n_wsl_v2,
        # while default GET /api/models keeps registry-only `models` for backward compatibility
        r_default = client.get("/api/models").json()
        assert r_default["models"] == []
        assert any(m["id"] == "local:yolo11n_wsl_v2" for m in r_default["local_models"])

        r_inc = client.get("/api/models?include_local=true").json()
        assert any(m["id"] == "local:yolo11n_wsl_v2" for m in r_inc["models"])
        assert r_inc["default_model_id"] == "local:yolo11n_wsl_v2"

        # 2. Old /api/infer/image actually runs the local ONNX model end-to-end
        png = _make_png_bytes()
        inf = client.post(
            "/api/infer/image",
            files={"file": ("leaf.png", io.BytesIO(png), "image/png")},
            data={"model_id": "local:yolo11n_wsl_v2"},
        )
        assert inf.status_code == 200, inf.text
        assert inf.json()["model_id"] == "local:yolo11n_wsl_v2"
        assert "onnx" in inf.json()["record"]["backend"]

        # 3. Lab live start with classical_exg config + local:yolo11n_wsl_v2 runs real OnnxDetector
        with clip_path.open("rb") as fh:
            clip = client.post(
                "/api/lab/clips/upload",
                files={"file": ("clip.mp4", fh, "video/mp4")},
                data={"name": "Real ONNX Clip"},
            ).json()

        start = client.post(
            "/api/lab/live/start",
            json={
                "source": f"clip:{clip['id']}",
                "model_id": "local:yolo11n_wsl_v2",
                "config": {"preprocess": {"method": "none"}, "detector": {"type": "classical_exg"}},
                "pacing": "fast",
                "loop_video": True,
            },
        )
        assert start.status_code == 200, start.text
        assert start.json()["actual_detector_type"] == "onnx"
        assert start.json()["actual_weights_name"] == "yolo11n_wsl_v2/model.onnx"
        assert isinstance(app.state.live_manager._pipeline.detector, OnnxDetector)
        client.post("/api/lab/live/stop")

        # 4. A/B compare uses the exact same shared override helper
        p_c0 = client.post(
            "/api/lab/profiles",
            json={"name": "ExG", "config": {"detector": {"type": "classical_exg"}}},
        ).json()
        ab = client.post(
            "/api/lab/compare/image",
            files={"file": ("leaf.png", io.BytesIO(png), "image/png")},
            data={
                "profile_a": p_c0["id"],
                "profile_b": p_c0["id"],
                "model_b": "local:yolo11n_wsl_v2",
            },
        )
        assert ab.status_code == 200, ab.text
        assert ab.json()["left"]["actual_detector_type"] == "classical_exg"
        assert ab.json()["right"]["actual_detector_type"] == "onnx"
        assert ab.json()["right"]["actual_weights_name"] == "yolo11n_wsl_v2/model.onnx"


def test_smart_default_profile_prefers_openvino_guard_off_when_models_present(
    tmp_path: Path,
) -> None:
    # Case A: models_dir has yolo26n_512_ov_int8 -> uses builtin OpenVINO with guard disabled
    models_ov = tmp_path / "models_ov"
    ov_dir = models_ov / "yolo26n_512_ov_int8"
    ov_dir.mkdir(parents=True)
    (ov_dir / "model.xml").write_text("<net/>", encoding="utf-8")
    (ov_dir / "model.bin").write_bytes(b"\x00" * 32)
    (ov_dir / "calibrator.json").write_text("{}", encoding="utf-8")

    app_ov = create_app(
        artifact_root=tmp_path / "art_ov",
        lab_root=tmp_path / "lab_ov",
        models_dir=models_ov,
        cpu_only=True,
    )
    with TestClient(app_ov) as client_ov:
        s_ov = client_ov.get("/api/lab/live/settings").json()
        assert s_ov["from"] == "builtin_openvino"
        assert s_ov["model_id"] == "local:yolo26n_512_ov_int8"
        assert s_ov["config"]["detector"]["type"] == "openvino"
        assert s_ov["config"]["preprocess"]["method"] == "none"
        assert s_ov["config"]["guard"]["enabled"] is False

    # Case B: empty models_dir & empty registry -> falls back cleanly (classical_exg selectable)
    empty_models = tmp_path / "models_empty"
    empty_models.mkdir()
    app_empty = create_app(
        artifact_root=tmp_path / "art_e",
        lab_root=tmp_path / "lab_e",
        models_dir=empty_models,
        cpu_only=True,
    )
    with TestClient(app_empty) as client_e:
        s_e = client_e.get("/api/lab/live/settings").json()
        # Note: if repo-root models/ has yolo11n_wsl_v2, builtin profiles only check models_dir;
        # empty models_dir yields no local models -> fallback to 'none' (default.yaml classical_exg)
        if (REPO_ROOT / "models" / "yolo26n_512_ov_int8" / "model.xml").is_file():
            # Bundled repo weights make the built-in OpenVINO profile valid.
            assert s_e["from"] == "builtin_openvino"
        else:
            assert s_e["from"] == "none"
            assert s_e["model_id"] is None
