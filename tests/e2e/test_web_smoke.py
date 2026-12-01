"""End-to-end web application smoke test (P8.3)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app


def test_web_smoke_end_to_end(tmp_path: Path) -> None:
    """Start web app, upload synthetic image & 5 s video, read results, open live stream."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=4, num_val=2, num_negatives=1, video_seconds=5.0
    )
    store = ArtifactStore(tmp_path / "web_artifacts")
    dummy_pt = store.train_checkpoints_dir("smoke_dummy") / "best.pt"
    atomic_write_bytes(dummy_pt, b"SMOKE_DUMMY_WEIGHTS")

    entry = ModelEntry(
        id="dummy_smoke_640",
        family="dummy",
        size="n",
        imgsz=640,
        run_id="smoke_dummy",
        status="done",
        weights_pt=dummy_pt.relative_to(store.root).as_posix(),
        sha256=sha256_file(dummy_pt),
        dataset_version="synth_smoke",
        val_metrics={"map_50": 0.5},
        gpu_type="cpu",
        train_time_s=0.1,
        license="MIT",
    )
    ModelRegistry(store.registry_path()).register(entry)

    app = create_app(artifact_root=store.root)
    with TestClient(app) as client:
        # 1. Upload synthetic image
        img_resp = client.post(
            "/api/infer/image",
            files={
                "file": (synth.sample_image.name, synth.sample_image.read_bytes(), "image/jpeg")
            },
            data={"model_id": entry.id},
        )
        assert img_resp.status_code == 200, img_resp.text
        img_data = img_resp.json()
        assert img_data["record"]["schema"] == 1
        assert client.get(img_data["overlay_url"]).status_code == 200

        # 2. Upload synthetic 5 s video (50 frames) and poll to completion
        vid_resp = client.post(
            "/api/jobs/video",
            files={"file": (synth.video_path.name, synth.video_path.read_bytes(), "video/mp4")},
            data={"model_id": entry.id},
        )
        assert vid_resp.status_code == 200, vid_resp.text
        job_id = vid_resp.json()["job_id"]

        deadline = time.monotonic() + 60.0
        job_data = {}
        while time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            job_data = r.json()
            if job_data["status"] in {"done", "failed"}:
                break
            time.sleep(0.1)

        assert job_data["status"] == "done", job_data
        assert job_data["summary"]["frames_processed"] == 50
        mp4_r = client.get(f"/api/jobs/{job_id}/video")
        jsonl_r = client.get(f"/api/jobs/{job_id}/results.jsonl")
        assert mp4_r.status_code == 200 and len(mp4_r.content) > 0
        lines = [json.loads(ln) for ln in jsonl_r.text.splitlines() if ln.strip()]
        assert len(lines) == 50

        # 3. Open live stream from synthetic video: source (MJPEG + WS)
        start_r = client.post(
            "/api/live/start",
            json={
                "source": f"video:{synth.video_path}",
                "model_id": entry.id,
                "max_frames": 8,
                "loop_video": False,
                "speed_multiplier": 5.0,
            },
        )
        assert start_r.status_code == 200, start_r.text
        with client.stream("GET", "/api/live/stream.mjpg?max_frames=3") as mjpg_r:
            assert mjpg_r.status_code == 200
            stream_bytes = b"".join(mjpg_r.iter_bytes())
        assert b"Content-Type: image/jpeg" in stream_bytes and b"\xff\xd8" in stream_bytes

        stop_r = client.post("/api/live/stop")
        assert stop_r.status_code == 200
        assert stop_r.json()["active"] is False
