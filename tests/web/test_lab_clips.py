"""Clip CRUD, recording, replay round-trip, trash/undo and negatives (AC-LAB-05/06/08/11).

No test opens a webcam: recording uses `FakeCapture`, a synthetic frame source injected via
`create_app(capture_factory=...)`. Uploads and trims use a real MP4 generated with OpenCV.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.web.app import create_app

N_FRAMES = 40
FPS = 10.0
SIZE = (64, 48)  # width, height


class FakeCapture:
    """Synthetic stand-in for `cv2.VideoCapture` that never touches hardware."""

    opened: list[FakeCapture] = []

    def __init__(self, device: Any) -> None:
        self.device = device
        self.index = 0
        self.released = 0
        FakeCapture.opened.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV API
        return True

    def get(self, prop: int) -> float:
        return FPS if prop == cv2.CAP_PROP_FPS else 0.0

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.index >= N_FRAMES:
            return False, None
        frame = np.full((SIZE[1], SIZE[0], 3), (self.index * 6) % 255, dtype=np.uint8)
        self.index += 1
        return True, frame

    def release(self) -> None:
        self.released += 1


def _write_mp4(path: Path, frames: int, fps: float = FPS) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    assert writer.isOpened(), "OpenCV mp4v writer is not available in this environment"
    for i in range(frames):
        writer.write(np.full((SIZE[1], SIZE[0], 3), (i * 9) % 255, dtype=np.uint8))
    writer.release()


@pytest.fixture()
def client(tmp_path: Path):  # type: ignore[no-untyped-def]
    FakeCapture.opened.clear()
    app = create_app(
        artifact_root=tmp_path / "artifacts",
        lab_root=tmp_path / "lab",
        capture_factory=FakeCapture,
    )
    with TestClient(app) as test_client:
        yield test_client


def _wait_recording(client: TestClient, timeout_s: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = client.get("/api/lab/clips/recording").json()
        if not status["recording"]:
            return status
        time.sleep(0.02)
    raise AssertionError("recording did not finish")


def _upload(client: TestClient, path: Path, name: str = "Upload A") -> dict[str, Any]:
    with path.open("rb") as fh:
        resp = client.post(
            "/api/lab/clips/upload",
            files={"file": (path.name, fh, "video/mp4")},
            data={"name": name, "notes": "field test", "tags": "orchard, morning"},
        )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_upload_probe_and_list(client: TestClient, tmp_path: Path) -> None:
    video = tmp_path / "in.mp4"
    _write_mp4(video, 30)
    meta = _upload(client, video)
    assert meta["frames"] == 30
    assert meta["width"] == SIZE[0] and meta["height"] == SIZE[1]
    assert meta["fps"] == pytest.approx(FPS, rel=1e-3)
    assert meta["tags"] == ["orchard", "morning"]
    listed = client.get("/api/lab/clips").json()["clips"]
    assert [c["id"] for c in listed] == [meta["id"]]
    assert client.get(f"/api/lab/clips/{meta['id']}/thumbnail").status_code == 200


def test_record_then_replay_round_trip_frame_count_matches(client: TestClient) -> None:
    """AC-LAB-06: the recorded clip has exactly the frames the camera delivered."""
    resp = client.post("/api/lab/clips/record/start", json={"device": 0, "name": "Cam Test"})
    assert resp.status_code == 200, resp.text
    status = _wait_recording(client)
    assert status["error"] is None
    assert status["stop_reason"] == "camera_ended"
    meta = client.get(f"/api/lab/clips/{resp.json()['clip_id']}").json()
    assert meta["source"] == "webcam"
    assert meta["frames"] == N_FRAMES
    assert meta["status"] == "done"

    raw = client.get(f"/api/lab/clips/{meta['id']}/download")
    assert raw.status_code == 200
    out = Path(client.app.state.lab.clips.raw_path(meta["id"]))  # type: ignore[attr-defined]
    cap = cv2.VideoCapture(str(out))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == N_FRAMES


def test_webcam_is_released_when_recording_stops(client: TestClient) -> None:
    """AC-LAB-08: the camera handle is released after the recording thread ends."""
    client.post("/api/lab/clips/record/start", json={"device": 0})
    _wait_recording(client)
    assert len(FakeCapture.opened) == 1
    assert FakeCapture.opened[0].released == 1


def test_stop_recording_mid_way_releases_camera(client: TestClient) -> None:
    client.post("/api/lab/clips/record/start", json={"device": "0", "max_seconds": 3600})
    stopped = client.post("/api/lab/clips/record/stop")
    assert stopped.status_code == 200
    assert FakeCapture.opened[-1].released == 1
    assert FakeCapture.opened[-1].device == 0  # numeric string coerced to an int device


def test_recording_refused_when_live_session_uses_camera(client: TestClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    live = client.app.state.live_manager  # type: ignore[attr-defined]
    monkeypatch.setattr(live, "status", lambda: {"active": True, "source": "camera:0"})
    resp = client.post("/api/lab/clips/record/start", json={"device": 0})
    assert resp.status_code == 409
    assert FakeCapture.opened == []


def test_rename_notes_tags_and_trim_creates_exact_frame_count(
    client: TestClient, tmp_path: Path
) -> None:
    video = tmp_path / "in.mp4"
    _write_mp4(video, 30)
    meta = _upload(client, video)
    patched = client.patch(
        f"/api/lab/clips/{meta['id']}",
        json={"name": "Renamed", "notes": "edited", "tags": ["x"]},
    )
    assert patched.status_code == 200
    assert patched.json()["name"] == "Renamed"
    assert patched.json()["id"] == meta["id"]

    trimmed = client.post(
        f"/api/lab/clips/{meta['id']}/trim", json={"start_frame": 5, "end_frame": 20}
    )
    assert trimmed.status_code == 200, trimmed.text
    assert trimmed.json()["frames"] == 15
    assert trimmed.json()["source"] == "trim"
    assert trimmed.json()["parent"] == meta["id"]

    bad = client.post(f"/api/lab/clips/{meta['id']}/trim", json={"start_frame": 20, "end_frame": 5})
    assert bad.status_code == 422
    beyond = client.post(
        f"/api/lab/clips/{meta['id']}/trim", json={"start_frame": 0, "end_frame": 31}
    )
    assert beyond.status_code == 422


def test_trash_and_undo_restores_byte_identical_clip(client: TestClient, tmp_path: Path) -> None:
    video = tmp_path / "in.mp4"
    _write_mp4(video, 12)
    meta = _upload(client, video, name="Keep me")
    clip_dir = client.app.state.lab.clips.dir / meta["id"]  # type: ignore[attr-defined]
    before = {p.name: p.read_bytes() for p in clip_dir.iterdir() if p.is_file()}

    assert client.delete(f"/api/lab/clips/{meta['id']}").status_code == 400
    deleted = client.delete(f"/api/lab/clips/{meta['id']}?confirm=true")
    assert deleted.status_code == 200
    assert not clip_dir.exists()
    assert client.get(f"/api/lab/clips/{meta['id']}").status_code == 404

    restored = client.post(f"/api/lab/clips/trash/{deleted.json()['trash_id']}/restore")
    assert restored.status_code == 200, restored.text
    after = {p.name: p.read_bytes() for p in clip_dir.iterdir() if p.is_file()}
    assert after == before


def test_negatives_mark_and_export_with_manifest(client: TestClient) -> None:
    client.post("/api/lab/clips/record/start", json={"device": 0, "name": "False positives"})
    recorded = _wait_recording(client)
    clip_id = client.get("/api/lab/clips").json()["clips"][0]["id"]
    assert recorded["error"] is None

    marked = client.post(f"/api/lab/clips/{clip_id}/negatives", json={"frames": [0, 7, 39]})
    assert marked.status_code == 200
    assert marked.json()["negative_frames"] == [0, 7, 39]
    assert (
        client.post(f"/api/lab/clips/{clip_id}/negatives", json={"frames": [N_FRAMES]}).status_code
        == 422
    )

    exported = client.post(f"/api/lab/clips/{clip_id}/negatives/export")
    assert exported.status_code == 200, exported.text
    assert exported.json()["exported"] == 3
    lab_root = client.app.state.lab.lab_root  # type: ignore[attr-defined]
    assert (lab_root / "negatives" / "webcam" / clip_id / "frame_000007.jpg").is_file()
    with (lab_root / "negatives" / "manifest.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {row["source"] for row in rows} == {"webcam"}
    assert [row["frame_index"] for row in rows] == ["0", "7", "39"]


def test_clip_run_saves_jsonl_and_video_linked_to_clip(client: TestClient, tmp_path: Path) -> None:
    video = tmp_path / "in.mp4"
    _write_mp4(video, 12)
    meta = _upload(client, video)
    started = client.post(
        f"/api/lab/clips/{meta['id']}/runs",
        json={"config": {"detector": {"type": "dummy"}}},
    )
    assert started.status_code == 200, started.text
    run_id = started.json()["run_id"]
    client.app.state.lab.clips.wait_for_runs(timeout_s=60)  # type: ignore[attr-defined]
    run = next(
        r
        for r in client.get(f"/api/lab/clips/{meta['id']}").json()["runs"]
        if r["run_id"] == run_id
    )
    assert run["status"] == "done", run
    assert run["frames"] == 12  # replay of the clip yields exactly its frame count
    jsonl = client.get(f"/api/lab/clips/{meta['id']}/runs/{run_id}/results.jsonl")
    assert jsonl.status_code == 200
    assert len([ln for ln in jsonl.text.splitlines() if ln.strip()]) == 12
    overlay = client.get(f"/api/lab/clips/{meta['id']}/runs/{run_id}/overlay.mp4")
    assert overlay.status_code == 200 and len(overlay.content) > 0


def test_quota_refuses_recording_and_upload(client: TestClient, tmp_path: Path) -> None:
    """AC-LAB-11: at or above quota, recording and uploads are refused with HTTP 507."""
    video = tmp_path / "in.mp4"
    _write_mp4(video, 5)
    _upload(client, video)
    quota = client.put("/api/lab/storage/quota", json={"quota_gb": 1e-9})
    assert quota.status_code == 200
    assert quota.json()["used_bytes"] >= quota.json()["quota_bytes"]

    assert client.post("/api/lab/clips/record/start", json={"device": 0}).status_code == 507
    with video.open("rb") as fh:
        resp = client.post("/api/lab/clips/upload", files={"file": ("in.mp4", fh, "video/mp4")})
    assert resp.status_code == 507
    assert FakeCapture.opened == []
