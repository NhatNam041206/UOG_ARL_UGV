"""Web Lab API tests for L3 level selector, segmenter controls, orphan 422, and mask toggle."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app

MODEL_ID = "lab_l3_dummy"


def _seed_dummy(store: ArtifactStore) -> None:
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_lab_l3_dummy") / "best.pt"
    atomic_write_bytes(pt, b"DUMMY")
    reg.register(
        ModelEntry(
            id=MODEL_ID,
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_lab_l3_dummy",
            status="done",
            weights_pt=pt.relative_to(store.root).as_posix(),
            sha256=sha256_file(pt),
            dataset_version="synthetic",
            val_metrics={"map_50": 0.5},
            license="MIT",
        )
    )


def _write_leaf_clip(path: Path, frames: int = 80) -> None:
    rng = np.random.default_rng(11)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(frames):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:, :, 0] = rng.integers(85, 115, size=(240, 320), dtype=np.uint8)
        img[:, :, 1] = rng.integers(95, 125, size=(240, 320), dtype=np.uint8)
        img[:, :, 2] = rng.integers(125, 160, size=(240, 320), dtype=np.uint8)
        cv2.ellipse(img, (190, 160), (58, 36), 0, 0, 360, (30, 165, 40), -1)
        cv2.line(img, (138, 160), (242, 160), (55, 195, 75), 2)
        writer.write(img)
    writer.release()


def _wait_until(fn, timeout_s: float = 15.0):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        val = fn()
        if val:
            return val
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def test_lab_capabilities_and_live_l3_grabcut_mask_toggle(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "art")
    _seed_dummy(store)
    app = create_app(artifact_root=store.root, lab_root=tmp_path / "lab")
    clip_path = tmp_path / "leaf.mp4"
    _write_leaf_clip(clip_path)

    with TestClient(app) as client:
        caps = client.get("/api/lab/capabilities").json()
        by_id = {m["id"]: m for m in caps["modules"]}
        assert by_id["level"]["status"] == "built"
        assert by_id["level"]["choices"] == ["L1", "L2", "L3", "L4"]
        assert "passthrough_coffee" in by_id["classifier"]["choices"]
        assert "classical_grabcut" in by_id["segmenter"]["choices"]
        assert "sam_box" in by_id["segmenter"]["choices"]
        assert by_id["schedule"]["status"] == "built"

        # Orphan segmenter at L1 returns HTTP 422
        orphan = client.post(
            "/api/lab/profiles",
            json={
                "name": "Bad orphan",
                "config": {
                    "level": "L1",
                    "detector": {"type": "classical_exg"},
                    "segmenter": {"type": "classical_grabcut"},
                },
            },
        )
        assert orphan.status_code == 422

        # Upload clip and start Lab live at L3 with passthrough_coffee + classical_grabcut
        with clip_path.open("rb") as fh:
            clip = client.post(
                "/api/lab/clips/upload",
                files={"file": ("leaf.mp4", fh, "video/mp4")},
                data={"name": "L3 Leaf Clip"},
            ).json()

        start = client.post(
            "/api/lab/live/start",
            json={
                "source": f"clip:{clip['id']}",
                "model_id": MODEL_ID,
                "config": {
                    "level": "L3",
                    "preprocess": {"method": "none"},
                    "detector": {"type": "dummy", "conf": 0.1},
                    "tracker": {"type": "iou", "enabled": True},
                    "confidence": {"accept_threshold": 0.5},
                    "classifier": {"type": "passthrough_coffee"},
                    "segmenter": {"type": "classical_grabcut", "iters": 2},
                    "schedule": {"every_n_frames": 15, "on_new_track": True},
                },
                "pacing": "fast",
                "loop_video": True,
                "show_masks": True,
            },
        )
        assert start.status_code == 200, start.text
        assert start.json()["show_masks"] is True

        _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 2)
        assert client.post("/api/lab/live/pause").status_code == 200
        assert client.post("/api/lab/live/step", json={"steps": 1}).status_code == 200
        time.sleep(0.05)

        st = client.get("/api/lab/live/status").json()
        assert st["latest"]["schema"] == 2
        assert st["latest"]["level"] == "L3"
        assert st["latest"]["segmenter"] == "classical_grabcut"
        assert st["latest"]["leaves"], st["latest"]
        assert st["latest"]["leaves"][0].get("leaf_area_px", 0) > 0, st["latest"]["leaves"]

        # Toggling show_masks off immediately re-renders the paused JPEG
        live = app.state.live_manager
        jpg_on = live.latest_jpeg()
        off = client.post("/api/lab/live/overlay", json={"show_masks": False})
        assert off.status_code == 200
        assert off.json()["show_masks"] is False
        jpg_off = live.latest_jpeg()
        assert jpg_on is not None and jpg_off is not None and jpg_on != jpg_off

        client.post("/api/lab/live/stop")
