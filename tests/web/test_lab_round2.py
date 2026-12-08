"""Round 2 Web Lab tests: registry/models_dir, A/B compare, pause/step, raw overlay, presets."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.sinks.overlay import render_overlay, render_raw_vs_guarded_overlay
from leafbot.web.app import create_app


def _make_synthetic_video(path: Path, *, frames: int = 12, fps: float = 10.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    for i in range(frames):
        img = np.full((120, 160, 3), 210, dtype=np.uint8)
        # Green leaf-like blob that moves across frames
        x0 = 20 + (i * 5) % 80
        cv2.ellipse(img, (x0 + 25, 60), (22, 14), 0, 0, 360, (35, 165, 45), -1)
        writer.write(img)
    writer.release()
    assert path.is_file()
    return path


def _make_synthetic_png_bytes() -> bytes:
    img = np.full((160, 200, 3), 220, dtype=np.uint8)
    cv2.ellipse(img, (100, 80), (45, 25), 0, 0, 360, (30, 170, 40), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_builtin_openvino_and_preset_plugins_validate_with_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    monkeypatch.setenv("LEAFBOT_MODELS_DIR", str(empty_models))

    app = create_app(artifact_root=tmp_path / "art", lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        caps = client.get("/api/lab/capabilities").json()
        by_id = {m["id"]: m for m in caps["modules"]}
        assert "openvino" in by_id["detector"]["choices"]
        assert "onnx" in by_id["detector"]["choices"]
        assert "preset" in by_id["preprocess"]["choices"]
        assert by_id["preprocess"]["preset_choices"] == ["none", "light", "full", "auto", "custom"]

        # Built-in webcam_openvino_guard validates cleanly, reporting clear 'missing' model status
        prof = client.get("/api/lab/profiles/builtin:webcam_openvino_guard").json()
        assert prof["valid"] is True, prof.get("error")
        # The repo-root fallback finds bundled weights when they exist (publish branch).
        bundled = (
            Path(__file__).resolve().parents[2] / "models" / "yolo26n_512_ov_int8" / "model.xml"
        ).exists()
        if bundled:
            assert prof["model_status"] == "ok"
        else:
            assert prof["model_status"] == "missing"
            assert any("model file missing" in m for m in prof["missing_files"])

        # Every built-in profile validates (zero skipped built-ins!)
        all_profs = client.get("/api/lab/profiles").json()["profiles"]
        builtins = [p for p in all_profs if p["builtin"]]
        assert len(builtins) >= 4
        assert all(p["valid"] for p in builtins), [
            (p["id"], p["error"]) for p in builtins if not p["valid"]
        ]

    # Populate LEAFBOT_MODELS_DIR with the expected files -> model_status becomes 'ok' & listed
    ov_dir = empty_models / "yolo26n_512_ov_int8"
    ov_dir.mkdir(parents=True)
    (ov_dir / "model.xml").write_text("<net/>", encoding="utf-8")
    (ov_dir / "model.bin").write_bytes(b"\x00" * 64)
    (ov_dir / "calibrator.json").write_text("{}", encoding="utf-8")
    (ov_dir / "metrics.json").write_text('{"fps": 93.2, "map_50": 0.812}', encoding="utf-8")

    app2 = create_app(artifact_root=tmp_path / "art2", lab_root=tmp_path / "lab2")
    with TestClient(app2) as client2:
        prof2 = client2.get("/api/lab/profiles/builtin:webcam_openvino_guard").json()
        assert prof2["valid"] is True
        assert prof2["model_status"] == "ok"
        assert prof2["missing_files"] == []

        models_resp = client2.get("/api/lab/models").json()
        local_ids = [m["id"] for m in models_resp["models"] if m.get("source") == "models_dir"]
        assert "local:yolo26n_512_ov_int8" in local_ids
        ov_row = next(m for m in models_resp["models"] if m["id"] == "local:yolo26n_512_ov_int8")
        assert ov_row["measured"]["fps"] == pytest.approx(93.2)
        assert ov_row["measured"]["map_50"] == pytest.approx(0.812)


def test_preprocess_presets_validation_and_custom_steps(tmp_path: Path) -> None:
    app = create_app(artifact_root=tmp_path / "art", lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        for preset in ("none", "light", "full", "auto"):
            resp = client.post(
                "/api/lab/profiles",
                json={
                    "name": f"preset-{preset}",
                    "config": {
                        "preprocess": {"method": "preset", "preset": preset},
                        "detector": {"type": "classical_exg"},
                    },
                },
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["config"]["preprocess"]["preset"] == preset

        custom_ok = client.post(
            "/api/lab/profiles",
            json={
                "name": "preset-custom",
                "config": {
                    "preprocess": {
                        "method": "preset",
                        "preset": "custom",
                        "steps": [{"method": "grayworld"}, {"method": "clahe_lab"}],
                    },
                    "detector": {"type": "classical_exg"},
                },
            },
        )
        assert custom_ok.status_code == 200, custom_ok.text

        custom_bad = client.post(
            "/api/lab/profiles",
            json={
                "name": "preset-custom-empty",
                "config": {
                    "preprocess": {"method": "preset", "preset": "custom", "steps": []},
                    "detector": {"type": "classical_exg"},
                },
            },
        )
        assert custom_bad.status_code == 422


def test_raw_vs_guarded_overlay_renders_side_by_side_and_changes_live_mjpeg(
    tmp_path: Path,
) -> None:
    # Direct unit test of render_raw_vs_guarded_overlay dimensions & guard-rejected rendering
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    frame = Frame(image=img, frame_id=1, timestamp=0.0, session_id="s", camera_id="c")
    res = FrameResult(
        frame=frame,
        detections=[
            Detection((10, 10, 50, 50), 0.9, 0.9, status="accepted"),
            Detection(
                (60, 20, 100, 70), 0.7, 0.7, status="rejected", reject_reason="NON_LEAF_GUARD"
            ),
        ],
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 10.0},
        backend="dummy",
    )
    guarded = render_overlay(res)
    side_by_side = render_raw_vs_guarded_overlay(res)
    assert guarded.shape == (100, 120, 3)
    assert side_by_side.shape == (100, 242, 3)  # 120 + 2px divider + 120

    # Live replay toggle test (no webcam: synthetic uploaded clip + classical_exg detector)
    vid = _make_synthetic_video(tmp_path / "clip.mp4", frames=15, fps=10.0)
    app = create_app(artifact_root=tmp_path / "art", lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        up = client.post(
            "/api/lab/clips/upload",
            files={"file": ("clip.mp4", io.BytesIO(vid.read_bytes()), "video/mp4")},
            data={"name": "raw-toggle-clip"},
        )
        assert up.status_code == 200, up.text
        clip_id = up.json()["id"]

        cfg: dict[str, Any] = {
            "detector": {"type": "classical_exg"},
            "tracker": {"type": "bytetrack", "enabled": True},
            "guard": {"type": "leafness", "enabled": True},
        }
        st = client.post(
            "/api/lab/live/start",
            json={
                "source": f"clip:{clip_id}",
                "model_id": "",
                "config": cfg,
                "pacing": "fast",
                "loop_video": True,
                "raw_overlay": False,
            },
        )
        assert st.status_code == 200, st.text

        # Wait until at least 1 frame is rendered, then pause
        for _ in range(50):
            if client.get("/api/lab/live/status").json()["processed_frames"] >= 1:
                break
            time.sleep(0.05)
        pause_res = client.post("/api/lab/live/pause")
        assert pause_res.status_code == 200
        assert pause_res.json()["paused"] is True

        live_mgr = app.state.live_manager
        jpeg_guarded = live_mgr._latest_jpeg
        assert jpeg_guarded
        im_guarded = cv2.imdecode(np.frombuffer(jpeg_guarded, np.uint8), cv2.IMREAD_COLOR)
        assert im_guarded is not None and im_guarded.shape[1] == 160

        # Toggle raw_overlay=True -> immediately re-renders side-by-side image (width 322)
        ov_res = client.post("/api/lab/live/overlay", json={"raw_overlay": True})
        assert ov_res.status_code == 200
        assert ov_res.json()["raw_overlay"] is True
        jpeg_raw = live_mgr._latest_jpeg
        assert jpeg_raw and jpeg_raw != jpeg_guarded
        im_raw = cv2.imdecode(np.frombuffer(jpeg_raw, np.uint8), cv2.IMREAD_COLOR)
        assert im_raw is not None and im_raw.shape[1] == 322

        # Single-step advances exact frames while remaining paused
        before_frames = client.get("/api/lab/live/status").json()["processed_frames"]
        step1 = client.post("/api/lab/live/step", json={"steps": 1})
        assert step1.status_code == 200
        assert step1.json()["paused"] is True
        assert step1.json()["processed_frames"] == before_frames + 1

        step2 = client.post("/api/lab/live/step", json={"steps": 2})
        assert step2.status_code == 200
        assert step2.json()["processed_frames"] == before_frames + 3

        # Resume continues cleanly, then stop
        res_resume = client.post("/api/lab/live/resume")
        assert res_resume.status_code == 200
        assert res_resume.json()["paused"] is False

        stop_res = client.post("/api/lab/live/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["active"] is False


def test_ab_compare_image_and_clip_sequential_different_profiles_and_models(
    tmp_path: Path,
) -> None:
    app = create_app(artifact_root=tmp_path / "art", lab_root=tmp_path / "lab")
    with TestClient(app) as client:
        # Profile A: classical_exg without guard; Profile B: dummy detector with guard enabled
        pa = client.post(
            "/api/lab/profiles",
            json={
                "name": "Profile A raw",
                "config": {
                    "preprocess": {"method": "preset", "preset": "none"},
                    "detector": {"type": "classical_exg"},
                    "guard": {"type": "leafness", "enabled": False},
                },
            },
        ).json()
        pb = client.post(
            "/api/lab/profiles",
            json={
                "name": "Profile B guarded",
                "config": {
                    "preprocess": {"method": "preset", "preset": "light"},
                    "detector": {"type": "dummy"},
                    "guard": {"type": "leafness", "enabled": True},
                },
            },
        ).json()

        # 1. Image A/B compare
        png_bytes = _make_synthetic_png_bytes()
        resp_img = client.post(
            "/api/lab/compare/image",
            files={"file": ("leaf.png", io.BytesIO(png_bytes), "image/png")},
            data={"profile_a": pa["id"], "profile_b": pb["id"]},
        )
        assert resp_img.status_code == 200, resp_img.text
        data_img = resp_img.json()
        assert data_img["execution"] == "sequential"
        assert data_img["left"]["detector_type"] == "classical_exg"
        assert data_img["right"]["detector_type"] == "dummy"
        assert data_img["left"]["guard_enabled"] is False
        assert data_img["right"]["guard_enabled"] is True
        assert data_img["config_diff"]
        # Both side overlays are served via /api/web-assets
        assert client.get(data_img["left"]["overlay_url"]).status_code == 200
        assert client.get(data_img["right"]["overlay_url"]).status_code == 200

        # 2. Clip A/B compare
        vid = _make_synthetic_video(tmp_path / "ab.mp4", frames=6, fps=10.0)
        clip_id = client.post(
            "/api/lab/clips/upload",
            files={"file": ("ab.mp4", io.BytesIO(vid.read_bytes()), "video/mp4")},
            data={"name": "ab-clip"},
        ).json()["id"]

        resp_clip = client.post(
            "/api/lab/compare/clip",
            json={"clip_id": clip_id, "profile_a": pa["id"], "profile_b": pb["id"]},
        )
        assert resp_clip.status_code == 200, resp_clip.text
        data_clip = resp_clip.json()
        assert data_clip["execution"] == "sequential"
        assert data_clip["left"]["metrics"]["frames"] == 6
        assert data_clip["right"]["metrics"]["frames"] == 6
        assert client.get(data_clip["left"]["video_url"]).status_code == 200
        assert client.get(data_clip["right"]["video_url"]).status_code == 200
