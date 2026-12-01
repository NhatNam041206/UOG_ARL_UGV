"""Unit tests for every FastAPI endpoint, registry rules, model switching, and FPS pacing (P8.1)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text, sha256_file
from leafbot.testing.synth import generate_synthetic_dataset
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app
from leafbot.web.services.pacing import PacedSourceWrapper


def _seed_registry(store: ArtifactStore) -> tuple[ModelEntry, ModelEntry, ModelEntry]:
    """Populate a registry with two eligible models (dummy + classical_exg) and one ineligible."""
    reg = ModelRegistry(store.registry_path())

    pt_a = store.train_checkpoints_dir("run_dummy_a") / "best.pt"
    pt_b = store.train_checkpoints_dir("run_c0_b") / "best.pt"
    pt_pending = store.train_checkpoints_dir("run_pending") / "best.pt"
    atomic_write_bytes(pt_a, b"DUMMY_A_WEIGHTS")
    atomic_write_bytes(pt_b, b"CLASSICAL_B_WEIGHTS")
    atomic_write_bytes(pt_pending, b"PENDING_WEIGHTS")
    atomic_write_text(
        store.train_run_dir("run_dummy_a") / "results.csv",
        "epoch,metrics/mAP50(B)\n1,0.55\n2,0.72\n",
    )

    dummy_entry = ModelEntry(
        id="dummy_n_640_aaa",
        family="dummy",
        size="n",
        imgsz=640,
        run_id="run_dummy_a",
        status="done",
        weights_pt=pt_a.relative_to(store.root).as_posix(),
        sha256=sha256_file(pt_a),
        dataset_version="synth_v1",
        val_metrics={"map_50": 0.72, "map_50_95": 0.48},
        gpu_type="cpu",
        train_time_s=1.2,
        license="MIT",
    )
    c0_entry = ModelEntry(
        id="classical_exg_n_640_bbb",
        family="classical_exg",
        size="n",
        imgsz=640,
        run_id="run_c0_b",
        status="done",
        weights_pt=pt_b.relative_to(store.root).as_posix(),
        sha256=sha256_file(pt_b),
        dataset_version="synth_v1",
        val_metrics={"map_50": 0.78, "map_50_95": 0.51},
        gpu_type="cpu",
        train_time_s=0.1,
        license="MIT",
    )
    ineligible_entry = ModelEntry(
        id="incomplete_model_ccc",
        family="dummy",
        size="n",
        imgsz=640,
        run_id="run_pending",
        status="running",
        weights_pt=pt_pending.relative_to(store.root).as_posix(),
        sha256=sha256_file(pt_pending),
        dataset_version="synth_v1",
        val_metrics={},
        gpu_type="cpu",
        train_time_s=0.0,
        license="MIT",
    )
    reg.register(dummy_entry)
    reg.register(c0_entry)
    reg.register(ineligible_entry)
    return dummy_entry, c0_entry, ineligible_entry


def test_models_configs_sync_and_registry_eligibility(tmp_path: Path) -> None:
    src_store = ArtifactStore(tmp_path / "drive_src")
    dummy_e, c0_e, incomplete_e = _seed_registry(src_store)

    laptop_store = ArtifactStore(tmp_path / "laptop_app")
    app = create_app(artifact_root=laptop_store.root)

    with TestClient(app) as client:
        # Initially empty before sync
        r0 = client.get("/api/models")
        assert r0.status_code == 200
        assert r0.json()["models"] == []

        # Sync from source store
        sync_r = client.post(
            "/api/models/sync",
            json={"source_root": str(src_store.root)},
        )
        assert sync_r.status_code == 200, sync_r.text
        assert sync_r.json()["synced_count"] == 3

        # GET /api/models excludes incomplete/no-metrics models
        r1 = client.get("/api/models")
        assert r1.status_code == 200
        listed_ids = {m["id"] for m in r1.json()["models"]}
        assert listed_ids == {dummy_e.id, c0_e.id}
        assert incomplete_e.id not in listed_ids

        # Synced results.csv shows training curves on /api/models
        atomic_write_text(
            laptop_store.train_run_dir(dummy_e.run_id) / "results.csv",
            "epoch,metrics/mAP50(B)\n1,0.55\n2,0.72\n",
        )
        r1b = client.get("/api/models")
        dummy_row = next(m for m in r1b.json()["models"] if m["id"] == dummy_e.id)
        assert dummy_row["has_training_curves"] is True
        assert len(dummy_row["training_curves"]) == 2

        # Set default model for Live
        def_r = client.post(f"/api/models/{c0_e.id}/default")
        assert def_r.status_code == 200
        assert def_r.json()["default_model_id"] == c0_e.id

        # GET /api/configs exposes plugins and limits
        cfg_r = client.get("/api/configs")
        assert cfg_r.status_code == 200
        cfg_data = cfg_r.json()
        assert "dummy" in cfg_data["plugins"]["detectors"]
        assert "clahe_lab" in cfg_data["plugins"]["preprocessors"]
        assert "tiling" in cfg_data["plugins"]["rois"]
        assert cfg_data["limits"]["max_image_bytes"] == 20 * 1024 * 1024
        assert cfg_data["limits"]["max_video_bytes"] == 500 * 1024 * 1024
        assert cfg_data["default_model_id"] == c0_e.id


def test_infer_image_compare_single_resident_and_upload_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=2, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "artifacts")
    dummy_e, c0_e, incomplete_e = _seed_registry(store)
    app = create_app(artifact_root=store.root)
    img_bytes = synth.sample_image.read_bytes()

    with TestClient(app) as client:
        # Reject ineligible model
        bad_r = client.post(
            "/api/infer/image",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
            data={"model_id": incomplete_e.id},
        )
        assert bad_r.status_code == 400

        # Infer single + multi image with overrides (preprocess + TTA)
        ok_r = client.post(
            "/api/infer/image",
            files=[
                ("files", ("leaf1.jpg", img_bytes, "image/jpeg")),
                ("files", ("leaf2.jpg", img_bytes, "image/jpeg")),
            ],
            data={
                "model_id": dummy_e.id,
                "overrides": json.dumps({"preprocess": "clahe_lab", "tta": True}),
            },
        )
        assert ok_r.status_code == 200, ok_r.text
        payload = ok_r.json()
        assert payload["count"] == 2
        assert payload["record"]["schema"] == 1
        assert app.state.pipeline_service.active_model_id == dummy_e.id
        switches_after_first = app.state.pipeline_service.switch_count

        # Overlay PNG asset resolves
        ov_r = client.get(payload["overlay_url"])
        assert ov_r.status_code == 200
        assert ov_r.content.startswith(b"\x89PNG")

        # POST /api/compare runs model A then model B sequentially (switching active model!)
        cmp_r = client.post(
            "/api/compare",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
            data={
                "model_a": dummy_e.id,
                "model_b": c0_e.id,
                "overrides_a": json.dumps({"preprocess": "none"}),
                "overrides_b": json.dumps({"preprocess": "clahe_lab"}),
            },
        )
        assert cmp_r.status_code == 200, cmp_r.text
        cmp_data = cmp_r.json()
        assert cmp_data["left"]["model_id"] == dummy_e.id
        assert cmp_data["right"]["model_id"] == c0_e.id
        assert app.state.pipeline_service.active_model_id == c0_e.id
        assert app.state.pipeline_service.switch_count > switches_after_first

        # Verify 20 MB image upload limit returns 413 (patched small limit to avoid huge alloc)
        monkeypatch.setattr("leafbot.web.api.routes.MAX_IMAGE_UPLOAD_BYTES", 64)
        too_big_img = client.post(
            "/api/infer/image",
            files={"file": ("big.jpg", b"x" * 128, "image/jpeg")},
            data={"model_id": dummy_e.id},
        )
        assert too_big_img.status_code == 413

        # Verify 500 MB video upload limit returns 413 (patched small limit)
        monkeypatch.setattr("leafbot.web.api.routes.MAX_VIDEO_UPLOAD_BYTES", 64)
        too_big_vid = client.post(
            "/api/jobs/video",
            files={"file": ("big.mp4", b"x" * 128, "video/mp4")},
            data={"model_id": dummy_e.id},
        )
        assert too_big_vid.status_code == 413


def test_video_job_queue_and_outputs(tmp_path: Path) -> None:
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=2, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "artifacts")
    dummy_e, _, _ = _seed_registry(store)
    app = create_app(artifact_root=store.root)

    with TestClient(app) as client:
        submit_r = client.post(
            "/api/jobs/video",
            files={"file": ("clip.mp4", synth.video_path.read_bytes(), "video/mp4")},
            data={"model_id": dummy_e.id},
        )
        assert submit_r.status_code == 200, submit_r.text
        job_id = submit_r.json()["job_id"]

        deadline = time.monotonic() + 30.0
        state = {}
        while time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            state = r.json()
            if state["status"] in {"done", "failed"}:
                break
            time.sleep(0.05)

        assert state["status"] == "done", state
        assert state["summary"]["frames_processed"] == 10
        assert state["summary"]["fps"] > 0

        mp4_r = client.get(f"/api/jobs/{job_id}/video")
        assert mp4_r.status_code == 200 and len(mp4_r.content) > 0

        jsonl_r = client.get(f"/api/jobs/{job_id}/results.jsonl")
        assert jsonl_r.status_code == 200
        lines = [json.loads(ln) for ln in jsonl_r.text.splitlines() if ln.strip()]
        assert len(lines) == 10
        assert all(rec["schema"] == 1 for rec in lines)


def test_live_start_mjpeg_ws_record_stop(tmp_path: Path) -> None:
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=2, num_negatives=1, video_seconds=2.0
    )
    store = ArtifactStore(tmp_path / "artifacts")
    dummy_e, _, _ = _seed_registry(store)
    app = create_app(artifact_root=store.root)

    with TestClient(app) as client:
        start_r = client.post(
            "/api/live/start",
            json={
                "source": f"video:{synth.video_path}",
                "model_id": dummy_e.id,
                "loop_video": True,
                "speed_multiplier": 4.0,
            },
        )
        assert start_r.status_code == 200, start_r.text
        assert start_r.json()["active"] is True

        # Start recording on active live stream
        rec_on = client.post(
            "/api/live/record", json={"enabled": True, "session_id": "web_rec_s01"}
        )
        assert rec_on.status_code == 200
        assert rec_on.json()["recording"] is True

        # Read 2 JPEG frames from MJPEG stream
        with client.stream("GET", "/api/live/stream.mjpg?max_frames=2") as stream_r:
            assert stream_r.status_code == 200
            body = b"".join(stream_r.iter_bytes())
        assert b"Content-Type: image/jpeg" in body and b"\xff\xd8" in body

        # Read 1 contract message from WebSocket /ws/live
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["schema"] == 1
            assert "leaves" in msg and "timings_ms" in msg

        # Stop recording and verify files exist
        rec_off = client.post("/api/live/record", json={"enabled": False})
        assert rec_off.status_code == 200
        assert rec_off.json()["recording"] is False
        rec_dir = store.root / "recordings" / "web_rec_s01"
        assert (rec_dir / "index.csv").is_file()

        # Stop live stream
        stop_r = client.post("/api/live/stop")
        assert stop_r.status_code == 200
        assert stop_r.json()["active"] is False


def test_leaderboard_and_run_detail_endpoints(tmp_path: Path) -> None:
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=3, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "artifacts")
    eval_dir = store.eval_run_dir("S1_c0_baseline")
    eval_cfg = PipelineConfig.model_validate(
        {"detector": {"type": "classical_exg", "variant": "exg_otsu"}, "sinks": []}
    )
    evaluate_detector_on_coco(
        eval_cfg,
        synth.coco_val,
        synth.root / "images",
        eval_dir,
        split="val",
        negatives_dir=synth.root / "images" / "negatives",
        dataset_version="synth_lb",
        top_n_gallery=2,
    )

    app = create_app(artifact_root=store.root)
    with TestClient(app) as client:
        lb_r = client.get("/api/leaderboard")
        assert lb_r.status_code == 200
        rows = lb_r.json()["rows"]
        assert len(rows) == 1
        assert rows[0]["run_id"] == "S1_c0_baseline"
        assert rows[0]["stage"] == "S1"

        # Stage filter excludes non-matching stages
        lb_s2 = client.get("/api/leaderboard?stage=S2")
        assert lb_s2.status_code == 200
        assert lb_s2.json()["rows"] == []

        # Run detail + PR curve asset
        detail_r = client.get("/api/runs/S1_c0_baseline")
        assert detail_r.status_code == 200
        detail = detail_r.json()
        assert detail["metrics"]["backend"].startswith("classical_exg")
        assert "pr_curve.png" in detail["plots"]

        plot_r = client.get(detail["plots"]["pr_curve.png"])
        assert plot_r.status_code == 200 and plot_r.content.startswith(b"\x89PNG")

        # Path traversal attempt must fail
        trav_r = client.get("/api/runs/S1_c0_baseline/asset/../../etc/passwd")
        assert trav_r.status_code in {400, 403, 404}


def test_paced_source_wrapper_paces_video_in_realtime_mode(tmp_path: Path) -> None:
    """Review requirement: realtime mode on video:<path> paced at native FPS avoids drops."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=1, num_val=1, num_negatives=1, video_seconds=1.0
    )
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "video", "path": str(synth.video_path), "max_frames": 6},
            "detector": {"type": "dummy"},
            "sinks": [],
            "mode": "realtime",
        }
    )
    pipe = Pipeline(cfg)
    # Synthetic video is 10 FPS -> 6 frames span 0.5 s at speed_multiplier=1.0
    pipe.source = PacedSourceWrapper(pipe.source, stop_event=pipe._stop_event, loop=False)
    t0 = time.monotonic()
    results = pipe.run()
    elapsed = time.monotonic() - t0

    assert len(results) >= 5, (
        f"Expected paced playback to process almost all frames, got {len(results)}"
    )
    assert pipe.dropped_frames <= 1
    assert elapsed >= 0.35, (
        f"Expected pacing near 10 FPS (~0.5 s), finished too fast in {elapsed:.3f}s"
    )


def test_single_model_slot_busy_returns_409_for_every_entry_point(tmp_path: Path) -> None:
    """Image, video job, and live start share one resident-model slot (409 while it is held)."""
    synth = generate_synthetic_dataset(
        tmp_path / "synth", seed=42, num_train=2, num_val=2, num_negatives=1, video_seconds=1.0
    )
    store = ArtifactStore(tmp_path / "artifacts")
    dummy_e, _, _ = _seed_registry(store)
    app = create_app(artifact_root=store.root)
    img_bytes = synth.sample_image.read_bytes()
    vid_bytes = synth.video_path.read_bytes()

    with TestClient(app) as client:
        svc = app.state.pipeline_service
        svc.acquire_slot("live:held-by-test")

        busy_img = client.post(
            "/api/infer/image",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
            data={"model_id": dummy_e.id},
        )
        assert busy_img.status_code == 409
        assert "live:held-by-test" in busy_img.json()["detail"]

        busy_vid = client.post(
            "/api/jobs/video",
            files={"file": ("clip.mp4", vid_bytes, "video/mp4")},
            data={"model_id": dummy_e.id},
        )
        assert busy_vid.status_code == 409

        busy_live = client.post(
            "/api/live/start",
            json={"source": f"video:{synth.video_path}", "model_id": dummy_e.id},
        )
        assert busy_live.status_code == 409

        # A non-owner cannot release the slot
        svc.release_slot("someone-else")
        assert svc.slot_owner == "live:held-by-test"

        svc.release_slot("live:held-by-test")
        assert svc.slot_owner is None
        ok_img = client.post(
            "/api/infer/image",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
            data={"model_id": dummy_e.id},
        )
        assert ok_img.status_code == 200, ok_img.text
        assert svc.slot_owner is None
