"""Tests for Lab Hold frame (freeze), auto-hold events, and Snapshots (AC-LAB-17..20).

Uses synthetic frames and clips with the registered `dummy` detector. Never opens a real webcam.
"""

from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.sources.video import VideoSource
from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app
from leafbot.web.services.live_manager import evaluate_auto_hold_trigger

MODEL_ID = "lab_hold_dummy"


def _seed_dummy(store: ArtifactStore) -> None:
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_lab_hold_dummy") / "best.pt"
    atomic_write_bytes(pt, b"DUMMY")
    reg.register(
        ModelEntry(
            id=MODEL_ID,
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_lab_hold_dummy",
            status="done",
            weights_pt=pt.relative_to(store.root).as_posix(),
            sha256=sha256_file(pt),
            dataset_version="synthetic",
            val_metrics={"map_50": 0.5},
            license="MIT",
        )
    )


def _write_clip(path: Path, frames: int = 400) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(frames):
        img = np.full((120, 160, 3), 200, dtype=np.uint8)
        x0 = 20 + (i * 4) % 70
        cv2.ellipse(img, (x0 + 25, 60), (24, 14), 0, 0, 360, (30, 170, 40), -1)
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


def _make_rich_raw_result(frame_id: int = 12) -> FrameResult:
    img = np.full((120, 160, 3), 180, dtype=np.uint8)
    cv2.ellipse(img, (80, 60), (35, 22), 0, 0, 360, (30, 175, 40), -1)
    frame = Frame(image=img, frame_id=frame_id, timestamp=1.2, session_id="s", camera_id="c")
    dets = [
        Detection((10, 10, 50, 50), 0.91),
        Detection((60, 10, 100, 50), 0.62),
        Detection((110, 10, 150, 50), 0.38),
    ]
    return FrameResult(
        frame=frame,
        detections=dets,
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"detector": 3.5, "total": 6.25},
        backend="dummy",
    )


# ---------------------------------------------------------------------------
# Unit tests: auto-hold event rules (AC-LAB-18)
# ---------------------------------------------------------------------------


def test_evaluate_auto_hold_triggers_all_modes() -> None:
    acc = Detection((10, 10, 40, 40), 0.9, 0.9, status="accepted")
    unc = Detection((10, 10, 40, 40), 0.5, 0.5, status="uncertain")
    rej = Detection((10, 10, 40, 40), 0.2, 0.2, status="rejected", reject_reason="LOW_SCORE")

    # off never triggers
    assert evaluate_auto_hold_trigger("off", [rej, unc], positive_streak=5, min_streak=2) == (
        False,
        0,
    )

    # first_rejected triggers iff any detection is rejected
    assert (
        evaluate_auto_hold_trigger("first_rejected", [acc, unc], positive_streak=0, min_streak=3)[0]
        is False
    )
    assert (
        evaluate_auto_hold_trigger("first_rejected", [acc, rej], positive_streak=0, min_streak=3)[0]
        is True
    )

    # any_uncertain triggers iff any detection is uncertain
    assert (
        evaluate_auto_hold_trigger("any_uncertain", [acc, rej], positive_streak=0, min_streak=3)[0]
        is False
    )
    assert (
        evaluate_auto_hold_trigger("any_uncertain", [acc, unc], positive_streak=0, min_streak=3)[0]
        is True
    )

    # zero_after_n: needs >= N consecutive frames with detections, then a 0-detection frame
    streak = 0
    for _ in range(2):
        hit, streak = evaluate_auto_hold_trigger(
            "zero_after_n", [acc], positive_streak=streak, min_streak=3
        )
        assert hit is False
    assert streak == 2
    # Early 0 resets streak without triggering
    hit, streak = evaluate_auto_hold_trigger(
        "zero_after_n", [], positive_streak=streak, min_streak=3
    )
    assert hit is False and streak == 0

    # Now accumulate 3 positive frames then 0 -> triggers!
    for _ in range(3):
        hit, streak = evaluate_auto_hold_trigger(
            "zero_after_n", [acc], positive_streak=streak, min_streak=3
        )
        assert hit is False
    assert streak == 3
    hit, streak = evaluate_auto_hold_trigger(
        "zero_after_n", [], positive_streak=streak, min_streak=3
    )
    assert hit is True and streak == 0


# ---------------------------------------------------------------------------
# FastAPI client fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def hold_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    store = ArtifactStore(tmp_path / "art")
    _seed_dummy(store)
    closes: list[int] = []
    orig_close = VideoSource.close

    def _counting_close(self: VideoSource) -> None:
        closes.append(1)
        orig_close(self)

    monkeypatch.setattr(VideoSource, "close", _counting_close)
    lab_root = tmp_path / "lab"
    app = create_app(artifact_root=store.root, lab_root=lab_root)
    clip_path = tmp_path / "hold_clip.mp4"
    _write_clip(clip_path)
    with TestClient(app) as client:
        with clip_path.open("rb") as fh:
            meta = client.post(
                "/api/lab/clips/upload",
                files={"file": ("hold_clip.mp4", fh, "video/mp4")},
                data={"name": "Hold Test Clip"},
            ).json()
        base_cfg: dict[str, Any] = {
            "detector": {"type": "dummy", "conf": 0.25},
            "postprocess": {"nms_iou": 0.60},
            "tracker": {"type": "bytetrack", "enabled": False},
            "guard": {"type": "leafness", "enabled": False},
            "confidence": {"accept_threshold": 0.55},
            "sinks": [],
            "mode": "sync",
        }
        yield client, app, lab_root, meta["id"], base_cfg, closes
        client.post("/api/lab/live/stop")


def _start_replay(client: TestClient, clip_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(
        "/api/lab/live/start",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": copy.deepcopy(cfg),
            "pacing": "fast",
            "loop_video": True,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------------------------
# Integration tests: Hold, relabel while held, release, coexistence with Pause/Step
# ---------------------------------------------------------------------------


def test_hold_relabel_display_and_release_without_restart(hold_env) -> None:  # type: ignore[no-untyped-def]
    client, app, _lab_root, clip_id, base_cfg, closes = hold_env
    _start_replay(client, clip_id, base_cfg)
    _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 3)

    live = app.state.live_manager
    thread_before = live._thread
    closes_before = len(closes)

    # Hold freezes the displayed frame without restarting the stream
    h_resp = client.post("/api/lab/live/hold")
    assert h_resp.status_code == 200, h_resp.text
    st_held = h_resp.json()
    assert st_held["active"] is True
    assert st_held["held"] is True
    assert st_held["hold_reason"] == "manual"
    assert st_held["held_at_utc"] is not None

    # Inject a deterministic rich raw result as the held frame to verify live relabel & display
    rich = _make_rich_raw_result(frame_id=42)
    with live._frame_cond:
        live._held_raw_result = rich
        live._held_result = rich
        live._latest_raw_result = rich
        live._latest_result = rich
        live._latest_jpeg = live._encode_result_jpeg(rich)

    # Step +1 while held is refused explicitly (Hold vs Pause/Step)
    step_while_held = client.post("/api/lab/live/step", json={"steps": 1})
    assert step_while_held.status_code == 400

    # Threshold changes immediately re-label the held frame with 0 model reload & 0 restart
    t1 = client.post("/api/lab/live/thresholds", json={"accept_threshold": 0.35})
    assert t1.status_code == 200, t1.text
    assert t1.json()["relabeled"] is True
    assert t1.json()["counts"]["accepted"] == 3
    assert t1.json()["detector_reload_count"] == 0
    assert t1.json()["live"]["held"] is True
    assert t1.json()["live"]["latest"]["timings_ms"]["detector"] == pytest.approx(3.5)

    t2 = client.post("/api/lab/live/thresholds", json={"accept_threshold": 0.75})
    assert t2.status_code == 200, t2.text
    assert t2.json()["counts"]["accepted"] == 1
    assert t2.json()["counts"]["rejected"] == 2
    assert t2.json()["detector_reload_count"] == 0

    # Display mode & labels toggle immediately re-render the held JPEG
    jpg_before = live.latest_jpeg()
    ov = client.post(
        "/api/lab/live/overlay",
        json={"display_mode": "raw", "show_labels": False},
    )
    assert ov.status_code == 200, ov.text
    assert ov.json()["held"] is True
    assert ov.json()["display_mode"] == "raw"
    assert ov.json()["show_labels"] is False
    assert live.latest_jpeg() != jpg_before

    # Release resumes live frames without restarting source or reloading model
    frames_at_release = client.get("/api/lab/live/status").json()["processed_frames"]
    rel = client.post("/api/lab/live/release")
    assert rel.status_code == 200, rel.text
    assert rel.json()["held"] is False
    assert rel.json()["active"] is True
    _wait_until(
        lambda: (
            client.get("/api/lab/live/status").json()["processed_frames"] >= frames_at_release + 3
        )
    )
    st_resumed = client.get("/api/lab/live/status").json()
    assert st_resumed["detector_reload_count"] == 0
    assert live._thread is thread_before
    assert len(closes) == closes_before

    # Coexistence with replay Pause / Step: Pause -> Hold -> Release stays paused & allows Step +1
    assert client.post("/api/lab/live/pause").status_code == 200
    assert client.post("/api/lab/live/step", json={"steps": 1}).status_code == 200
    assert client.post("/api/lab/live/hold").json()["held"] is True
    after_rel = client.post("/api/lab/live/release").json()
    assert after_rel["held"] is False
    assert after_rel["paused"] is True
    assert client.post("/api/lab/live/step", json={"steps": 1}).status_code == 200


# ---------------------------------------------------------------------------
# Integration tests: Auto-hold triggers & HTTP 422 safety
# ---------------------------------------------------------------------------


def test_auto_hold_first_rejected_and_invalid_422(hold_env) -> None:  # type: ignore[no-untyped-def]
    client, _app, _lab_root, clip_id, base_cfg, _closes = hold_env

    # Configure auto-hold to trigger on first rejected box BEFORE starting
    ah = client.post("/api/lab/live/auto-hold", json={"mode": "first_rejected", "min_streak": 3})
    assert ah.status_code == 200, ah.text
    assert ah.json()["auto_hold_mode"] == "first_rejected"

    # Start replay; dummy detector on 160x120 produces a rejected (TOO_SMALL) box -> auto-holds
    _start_replay(client, clip_id, base_cfg)

    def _poll_held() -> dict[str, Any] | None:
        st = client.get("/api/lab/live/status").json()
        return st if st.get("held") else None

    st_held = _wait_until(_poll_held)
    assert st_held["held"] is True
    assert st_held["hold_reason"] == "first_rejected"
    assert st_held["active"] is True

    # Invalid auto-hold payloads return HTTP 422 and never stop the running stream
    for bad_body in ({"mode": "bogus"}, {"mode": "zero_after_n", "min_streak": 0}):
        bad = client.post("/api/lab/live/auto-hold", json=bad_body)
        assert bad.status_code == 422
        assert client.get("/api/lab/live/status").json()["active"] is True

    # Turn off auto-hold and release -> stream keeps advancing cleanly
    assert client.post("/api/lab/live/auto-hold", json={"mode": "off"}).status_code == 200
    assert client.post("/api/lab/live/release").json()["held"] is False


# ---------------------------------------------------------------------------
# Integration tests: Snapshots CRUD, negative export, leaf-missed, trash/undo, quota, security
# ---------------------------------------------------------------------------


def test_snapshots_save_negative_leaf_missed_trash_quota_and_security(hold_env) -> None:  # type: ignore[no-untyped-def]
    client, app, lab_root, clip_id, base_cfg, _closes = hold_env

    # Saving without holding a frame returns 400
    no_hold = client.post("/api/lab/snapshots", json={"name": "Too early"})
    assert no_hold.status_code == 400

    # Start, pause, hold a rich frame
    _start_replay(client, clip_id, base_cfg)
    _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 2)
    assert client.post("/api/lab/live/hold").status_code == 200
    live = app.state.live_manager
    rich = _make_rich_raw_result(frame_id=77)
    with live._frame_cond:
        live._held_raw_result = rich
        live._held_result = rich

    # 1. Save held frame (PNG + annotated + JSON sidecar)
    s1_resp = client.post(
        "/api/lab/snapshots",
        json={
            "name": "Coffee leaf test",
            "format": "png",
            "include_annotated": True,
            "profile_id": "builtin:default",
            "notes": "Held for tuning",
            "tags": ["field", "check"],
        },
    )
    assert s1_resp.status_code == 200, s1_resp.text
    s1 = s1_resp.json()
    sid1 = s1["id"]
    assert s1["format"] == "png"
    assert s1["has_annotated"] is True
    assert s1["leaf_missed"] is False
    assert s1["profile_id"] == "builtin:default"
    assert s1["model_id"] == MODEL_ID
    assert s1["frame_id"] == 77
    assert (lab_root / "snapshots" / sid1 / "raw.png").is_file()
    assert (lab_root / "snapshots" / sid1 / "annotated.jpg").is_file()
    sidecar = json.loads((lab_root / "snapshots" / sid1 / "meta.json").read_text(encoding="utf-8"))
    assert sidecar["thresholds"]["accept_threshold"] == pytest.approx(0.55)
    assert len(sidecar["detections"]) == 3

    # Preview raw, annotated, download sidecar, list & search
    assert client.get(f"/api/lab/snapshots/{sid1}/image?kind=raw").status_code == 200
    assert client.get(f"/api/lab/snapshots/{sid1}/image?kind=annotated").status_code == 200
    assert client.get(f"/api/lab/snapshots/{sid1}/sidecar").status_code == 200
    listed = client.get("/api/lab/snapshots?q=coffee").json()["snapshots"]
    assert any(item["id"] == sid1 for item in listed)

    # Rename via PATCH
    renamed = client.patch(f"/api/lab/snapshots/{sid1}", json={"name": "Renamed Snap"}).json()
    assert renamed["name"] == "Renamed Snap"

    # 2. Mark as no-leaf (negative) -> writes negatives/webcam/snapshots/<id>.jpg + manifest.csv
    neg_resp = client.post(f"/api/lab/snapshots/{sid1}/negative")
    assert neg_resp.status_code == 200, neg_resp.text
    neg_jpg = lab_root / "negatives" / "webcam" / "snapshots" / f"{sid1}.jpg"
    assert neg_jpg.is_file()
    manifest_path = lab_root / "negatives" / "manifest.csv"
    assert manifest_path.is_file()
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["source", "clip_id", "frame_index", "file", "exported_utc"]
    assert any(
        r[1] == f"snapshot:{sid1}" and r[3] == f"webcam/snapshots/{sid1}.jpg" for r in rows[1:]
    )

    # Cannot mark an already-exported negative as leaf-missed (422)
    mix_err = client.patch(f"/api/lab/snapshots/{sid1}", json={"leaf_missed": True})
    assert mix_err.status_code == 422

    # 3. Mark as leaf-missed -> sidecar only, NEVER written into negatives/
    s2_resp = client.post(
        "/api/lab/snapshots",
        json={
            "name": "Missed leaf FN",
            "format": "jpg",
            "include_annotated": False,
            "leaf_missed": True,
        },
    )
    assert s2_resp.status_code == 200, s2_resp.text
    s2 = s2_resp.json()
    sid2 = s2["id"]
    assert s2["leaf_missed"] is True
    assert "leaf-missed" in s2["tags"]
    assert s2["has_annotated"] is False
    assert client.get(f"/api/lab/snapshots/{sid2}/image?kind=annotated").status_code == 404
    assert not (lab_root / "negatives" / "webcam" / "snapshots" / f"{sid2}.jpg").exists()

    # Refuses exporting leaf-missed snapshot as a negative (422) & never touches manifest.csv
    refuse_neg = client.post(f"/api/lab/snapshots/{sid2}/negative")
    assert refuse_neg.status_code == 422
    # Refuses creating a snapshot with both leaf_missed and export_as_negative (422)
    both_bad = client.post(
        "/api/lab/snapshots",
        json={"leaf_missed": True, "export_as_negative": True},
    )
    assert both_bad.status_code == 422

    # 4. Delete to trash (requires confirm=true) and Undo restore byte-identical
    raw_bytes_before = (lab_root / "snapshots" / sid1 / "raw.png").read_bytes()
    assert client.delete(f"/api/lab/snapshots/{sid1}").status_code == 400
    del_resp = client.delete(f"/api/lab/snapshots/{sid1}?confirm=true")
    assert del_resp.status_code == 200, del_resp.text
    trash_id = del_resp.json()["trash_id"]
    assert client.get(f"/api/lab/snapshots/{sid1}").status_code == 404
    assert any(
        t["trash_id"] == trash_id for t in client.get("/api/lab/snapshots/trash").json()["trash"]
    )

    restored = client.post(f"/api/lab/snapshots/trash/{trash_id}/restore")
    assert restored.status_code == 200, restored.text
    assert restored.json()["id"] == sid1
    assert (lab_root / "snapshots" / sid1 / "raw.png").read_bytes() == raw_bytes_before

    # 5. Storage summary reports snapshots_bytes & quota enforcement returns 507 when full
    storage = client.get("/api/lab/storage").json()
    assert storage["snapshots_bytes"] > 0
    app.state.lab.clips.set_quota(1)  # 1 byte -> over quota
    over_quota = client.post("/api/lab/snapshots", json={"name": "Over quota"})
    assert over_quota.status_code == 507
    assert client.get("/api/lab/live/status").json()["active"] is True

    # 6. Same-origin CSRF check (403) & path containment (400/404)
    csrf_hold = client.post("/api/lab/live/hold", headers={"Origin": "http://evil.example"})
    assert csrf_hold.status_code == 403
    csrf_snap = client.post(
        "/api/lab/snapshots",
        json={"name": "csrf"},
        headers={"Origin": "http://evil.example"},
    )
    assert csrf_snap.status_code == 403
    bad_id = client.get("/api/lab/snapshots/..%2Fsecret")
    assert bad_id.status_code in {400, 404}
