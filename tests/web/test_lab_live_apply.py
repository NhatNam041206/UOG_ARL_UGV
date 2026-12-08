"""Live apply of Lab settings: valid hot apply, invalid config, restart and fallback (AC-LAB-04/08).

The live session runs a registered `dummy` detector on a synthetic clip. No camera is used.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.sources.video import VideoSource
from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app

MODEL_ID = "lab_dummy_model"


def _seed_dummy(store: ArtifactStore) -> None:
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_lab_dummy") / "best.pt"
    atomic_write_bytes(pt, b"DUMMY")
    reg.register(
        ModelEntry(
            id=MODEL_ID,
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_lab_dummy",
            status="done",
            weights_pt=pt.relative_to(store.root).as_posix(),
            sha256=sha256_file(pt),
            dataset_version="synthetic",
            val_metrics={"map_50": 0.5},
            license="MIT",
        )
    )


def _write_clip(path: Path, frames: int = 400) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), (i * 3) % 255, dtype=np.uint8))
    writer.release()


def _config(base: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.pop("source", None)
    return cfg


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    store = ArtifactStore(tmp_path / "art")
    _seed_dummy(store)
    closes: list[int] = []
    original_close = VideoSource.close

    def _counting_close(self: VideoSource) -> None:
        closes.append(1)
        original_close(self)

    monkeypatch.setattr(VideoSource, "close", _counting_close)
    app = create_app(artifact_root=store.root, lab_root=tmp_path / "lab")
    video = tmp_path / "clip.mp4"
    _write_clip(video)
    with TestClient(app) as client:
        with video.open("rb") as fh:
            meta = client.post(
                "/api/lab/clips/upload",
                files={"file": ("clip.mp4", fh, "video/mp4")},
                data={"name": "Replay source"},
            ).json()
        base = {
            "detector": {"type": "dummy"},
            "tracker": {"type": "bytetrack", "enabled": False},
            "guard": {"type": "leafness", "enabled": False},
            "confidence": {"accept_threshold": 0.55},
            "sinks": [],
            "mode": "realtime",
        }
        yield client, meta["id"], base, closes
        client.post("/api/lab/live/stop")


def _start(client: TestClient, clip_id: str, base: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/api/lab/live/start",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": _config(base),
            "pacing": "fast",
            "loop_video": True,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _wait_until(fn, timeout_s: float = 20.0):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def test_valid_change_is_applied_live_without_restart(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, _ = env
    started = _start(client, clip_id, base)
    assert started["active"] is True
    first_seq_frames = started["processed_frames"]

    changed = _config(base)
    changed["confidence"] = {"accept_threshold": 0.8}
    resp = client.post(
        "/api/lab/live/apply",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": changed,
            "pacing": "fast",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["applied"] == "queued"

    _wait_until(
        lambda: (
            (client.get("/api/lab/live/settings").json()["active_config"] or {})
            .get("confidence", {})
            .get("accept_threshold")
            == 0.8
        )
    )
    status = client.get("/api/lab/live/status").json()
    assert status["active"] is True
    assert status["processed_frames"] > first_seq_frames  # the stream kept running
    assert status["last_apply"]["ok"] is True


def test_invalid_config_is_rejected_and_the_stream_keeps_running(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, _ = env
    _start(client, clip_id, base)
    before = client.get("/api/lab/live/status").json()["processed_frames"]

    bad = _config(base)
    bad["guard"] = {"type": "leafness", "enabled": True, "tau_reject": 0.9, "tau_accept": 0.1}
    resp = client.post(
        "/api/lab/live/apply",
        json={"source": f"clip:{clip_id}", "model_id": MODEL_ID, "config": bad, "pacing": "fast"},
    )
    assert resp.status_code == 422
    assert "tau_reject" in resp.json()["detail"]

    unknown = _config(base)
    unknown["detector"] = {"type": "no_such_detector"}
    assert (
        client.post(
            "/api/lab/live/apply",
            json={"source": f"clip:{clip_id}", "model_id": MODEL_ID, "config": unknown},
        ).status_code
        == 422
    )

    status = client.get("/api/lab/live/status").json()
    assert status["active"] is True
    assert status["processed_frames"] > before


def test_restart_stage_change_restarts_the_session(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, _ = env
    _start(client, clip_id, base)
    changed = _config(base)
    changed["preprocess"] = {"method": "clahe_lab"}
    resp = client.post(
        "/api/lab/live/apply",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": changed,
            "pacing": "fast",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["applied"] == "restarted"
    assert body["restart_fields"] == ["preprocess"]
    active = client.get("/api/lab/live/settings").json()["active_config"]
    assert active["preprocess"]["method"] == "clahe_lab"


def test_failed_restart_falls_back_to_the_previous_session(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, _ = env
    _start(client, clip_id, base)
    broken = _config(base)
    broken["confidence"] = {
        "accept_threshold": 0.55,
        "calibrator": "/nonexistent/lab_calibrator.json",
    }
    resp = client.post(
        "/api/lab/live/apply",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": broken,
            "pacing": "fast",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["applied"] == "fallback"
    assert body["error"]
    status = client.get("/api/lab/live/status").json()
    assert status["active"] is True  # the previous session is back
    assert status["model_id"] == MODEL_ID


def test_failed_detector_reload_keeps_the_previous_detector(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, _ = env
    _start(client, clip_id, base)
    swap = _config(base)
    swap["detector"] = {"type": "yolo_ultralytics", "weights": "/nonexistent/lab_weights.pt"}
    resp = client.post(
        "/api/lab/live/apply",
        json={"source": f"clip:{clip_id}", "model_id": MODEL_ID, "config": swap, "pacing": "fast"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["applied"] == "queued"
    last = _wait_until(lambda: client.get("/api/lab/live/status").json().get("last_apply"))
    assert last["ok"] is False
    assert "kept" in last["message"]
    status = client.get("/api/lab/live/status").json()
    assert status["active"] is True
    assert status["model_id"] == MODEL_ID


def test_stopping_the_session_releases_its_source(env) -> None:  # type: ignore[no-untyped-def]
    client, clip_id, base, closes = env
    _start(client, clip_id, base)
    stopped = client.post("/api/lab/live/stop")
    assert stopped.status_code == 200
    assert stopped.json()["active"] is False
    assert len(closes) >= 1  # the source's close() ran once the session ended
