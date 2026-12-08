"""Tests for Lab display filter modes, labels toggle, and live decision thresholds (AC-LAB-13..16).

Uses synthetic detections and synthetic clips with the registered `dummy` / `classical_exg`
detectors. Never opens a real webcam.
"""

from __future__ import annotations

import copy
import io
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from leafbot.core.config import PipelineConfig
from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.sinks.overlay import (
    VALID_DISPLAY_MODES,
    filter_detections_for_display,
    render_overlay,
)
from leafbot.sources.video import VideoSource
from leafbot.storage import ArtifactStore, atomic_write_bytes, sha256_file
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.web.app import create_app
from leafbot.web.services.live_manager import compute_score_histogram, relabel_frame_result

MODEL_ID = "lab_display_dummy"


def _make_synthetic_result() -> FrameResult:
    img = np.full((120, 180, 3), 20, dtype=np.uint8)
    frame = Frame(image=img, frame_id=7, timestamp=1.0, session_id="s", camera_id="c")
    dets = [
        Detection(
            box_xyxy=(10, 10, 50, 50),
            score_raw=0.92,
            score_cal=0.90,
            status="accepted",
        ),
        Detection(
            box_xyxy=(60, 10, 100, 50),
            score_raw=0.48,
            score_cal=0.45,
            status="uncertain",
            reject_reason="LOW_CONFIDENCE",
        ),
        Detection(
            box_xyxy=(110, 10, 150, 50),
            score_raw=0.72,
            score_cal=0.70,
            status="rejected",
            reject_reason="NON_LEAF_GUARD",
        ),
        Detection(
            box_xyxy=(10, 65, 50, 105),
            score_raw=0.22,
            score_cal=0.20,
            status="rejected",
            reject_reason="TOO_BLURRY",
        ),
    ]
    return FrameResult(
        frame=frame,
        detections=dets,
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 5.0},
        backend="dummy",
    )


def _seed_dummy(store: ArtifactStore) -> None:
    reg = ModelRegistry(store.registry_path())
    pt = store.train_checkpoints_dir("run_lab_display_dummy") / "best.pt"
    atomic_write_bytes(pt, b"DUMMY")
    reg.register(
        ModelEntry(
            id=MODEL_ID,
            family="dummy",
            size="n",
            imgsz=640,
            run_id="run_lab_display_dummy",
            status="done",
            weights_pt=pt.relative_to(store.root).as_posix(),
            sha256=sha256_file(pt),
            dataset_version="synthetic",
            val_metrics={"map_50": 0.5},
            license="MIT",
        )
    )


def _write_leaf_clip(path: Path, frames: int = 400) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(frames):
        img = np.full((120, 160, 3), 210, dtype=np.uint8)
        x0 = 25 + (i * 3) % 70
        cv2.ellipse(img, (x0 + 25, 60), (24, 14), 0, 0, 360, (30, 170, 40), -1)
        writer.write(img)
    writer.release()


def _make_png_bytes() -> bytes:
    img = np.full((140, 180, 3), 220, dtype=np.uint8)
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


# ---------------------------------------------------------------------------
# Unit tests: 5 display filter modes, labels toggle, default backward compat
# ---------------------------------------------------------------------------


def test_filter_detections_for_all_five_display_modes() -> None:
    res = _make_synthetic_result()
    dets = res.detections

    assert VALID_DISPLAY_MODES == frozenset(
        {"passed", "passed+uncertain", "all", "rejected", "raw"}
    )

    passed = filter_detections_for_display(dets, "passed")
    assert [d.status for d in passed] == ["accepted"]

    passed_unc = filter_detections_for_display(dets, "passed+uncertain")
    assert [d.status for d in passed_unc] == ["accepted", "uncertain"]

    all_dets = filter_detections_for_display(dets, "all")
    assert len(all_dets) == 4
    assert [d.status for d in all_dets] == ["accepted", "uncertain", "rejected", "rejected"]

    rejected = filter_detections_for_display(dets, "rejected")
    assert len(rejected) == 2
    assert all(d.status == "rejected" for d in rejected)

    raw = filter_detections_for_display(dets, "raw")
    assert len(raw) == 4

    with pytest.raises(ValueError, match="display_mode"):
        filter_detections_for_display(dets, "unknown_mode")  # type: ignore[arg-type]


def test_render_overlay_modes_colors_labels_and_default_unchanged() -> None:
    res = _make_synthetic_result()

    # Default call (display_mode=None, show_labels=True) matches exact legacy behavior
    legacy = render_overlay(res)
    assert legacy.shape == res.frame.image.shape

    # 'raw' renders side-by-side (2 * W + 2)
    raw_img = render_overlay(res, display_mode="raw", show_labels=True)
    assert raw_img.shape == (res.frame.image.shape[0], res.frame.image.shape[1] * 2 + 2, 3)

    # 'passed' draws only accepted box (10,10)-(50,50) in green; sample bottom edges below top HUD
    passed_img = render_overlay(res, display_mode="passed", show_labels=False)
    assert tuple(int(c) for c in passed_img[50, 30]) == (0, 200, 0)  # accepted green border
    assert tuple(int(c) for c in passed_img[50, 80]) == (20, 20, 20)  # uncertain box not drawn
    assert tuple(int(c) for c in passed_img[50, 130]) == (20, 20, 20)  # rejected box not drawn

    # 'passed+uncertain' draws accepted (green) + uncertain (orange), omits rejected
    pu_img = render_overlay(res, display_mode="passed+uncertain", show_labels=False)
    assert tuple(int(c) for c in pu_img[50, 30]) == (0, 200, 0)
    assert tuple(int(c) for c in pu_img[50, 80]) == (0, 165, 255)  # uncertain orange
    assert tuple(int(c) for c in pu_img[50, 130]) == (20, 20, 20)

    # 'all' draws accepted (green), uncertain (orange), guard-rejected (grey), other (red-orange)
    all_img = render_overlay(res, display_mode="all", show_labels=False)
    assert tuple(int(c) for c in all_img[50, 30]) == (0, 200, 0)
    assert tuple(int(c) for c in all_img[50, 80]) == (0, 165, 255)
    assert tuple(int(c) for c in all_img[50, 130]) == (140, 140, 140)  # NON_LEAF_GUARD grey
    assert tuple(int(c) for c in all_img[105, 30]) == (0, 80, 255)  # TOO_BLURRY red-orange

    # 'rejected' draws only rejected boxes, omits accepted & uncertain
    rej_img = render_overlay(res, display_mode="rejected", show_labels=False)
    assert tuple(int(c) for c in rej_img[50, 30]) == (20, 20, 20)
    assert tuple(int(c) for c in rej_img[50, 80]) == (20, 20, 20)
    assert tuple(int(c) for c in rej_img[50, 130]) == (140, 140, 140)
    assert tuple(int(c) for c in rej_img[105, 30]) == (0, 80, 255)

    # Labels toggle visibly changes rendered pixels when enabled vs disabled
    with_labels = render_overlay(res, display_mode="all", show_labels=True)
    without_labels = render_overlay(res, display_mode="all", show_labels=False)
    assert not np.array_equal(with_labels, without_labels)


def test_relabel_frame_result_updates_decisions_and_nms() -> None:
    img = np.full((120, 180, 3), 200, dtype=np.uint8)
    frame = Frame(image=img, frame_id=1, timestamp=0.0, session_id="s", camera_id="c")
    # Two overlapping boxes + one separate low-score box
    raw_dets = [
        Detection(box_xyxy=(20, 20, 80, 80), score_raw=0.82),
        Detection(box_xyxy=(22, 22, 82, 82), score_raw=0.60),
        Detection(box_xyxy=(110, 20, 160, 70), score_raw=0.40),
    ]
    base = FrameResult(
        frame=frame,
        detections=raw_dets,
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 5.0},
        backend="dummy",
    )

    # High accept_threshold=0.75, low conf=0.20, NMS=0.5 suppresses overlapping second box
    cfg_hi = PipelineConfig.model_validate(
        {
            "detector": {"type": "dummy", "conf": 0.20},
            "postprocess": {"nms_iou": 0.50},
            "confidence": {"accept_threshold": 0.75},
            "guard": {"type": "leafness", "enabled": False},
        }
    )
    r_hi = relabel_frame_result(base, cfg_hi)
    assert len(r_hi.detections) == 2
    assert r_hi.detections[0].status == "accepted"
    assert r_hi.detections[1].status == "rejected"
    assert r_hi.detections[1].reject_reason == "LOW_SCORE"

    # Lowering accept_threshold to 0.35 promotes the 0.40 detection to accepted
    cfg_lo = PipelineConfig.model_validate(
        {
            "detector": {"type": "dummy", "conf": 0.20},
            "postprocess": {"nms_iou": 0.50},
            "confidence": {"accept_threshold": 0.35},
            "guard": {"type": "leafness", "enabled": False},
        }
    )
    r_lo = relabel_frame_result(base, cfg_lo)
    assert len(r_lo.detections) == 2
    assert [d.status for d in r_lo.detections] == ["accepted", "accepted"]

    # Raising detector.conf to 0.50 drops the 0.40 detection before postprocess
    cfg_conf = PipelineConfig.model_validate(
        {
            "detector": {"type": "dummy", "conf": 0.50},
            "postprocess": {"nms_iou": 0.50},
            "confidence": {"accept_threshold": 0.35},
            "guard": {"type": "leafness", "enabled": False},
        }
    )
    r_conf = relabel_frame_result(base, cfg_conf)
    assert len(r_conf.detections) == 1
    assert r_conf.detections[0].score_raw == pytest.approx(0.82)

    # Histogram helper sanity
    hist = compute_score_histogram([0.1, 0.55, 0.99])
    assert hist["total"] == 3
    assert len(hist["counts"]) == 10
    assert hist["counts"][1] == 1
    assert hist["counts"][5] == 1
    assert hist["counts"][9] == 1


# ---------------------------------------------------------------------------
# FastAPI client integration tests: paused overlay switch, live thresholds,
# 0 reload / 0 restart, 422 safety, profile save round-trip, clip & A/B options
# ---------------------------------------------------------------------------


@pytest.fixture()
def lab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    store = ArtifactStore(tmp_path / "art")
    _seed_dummy(store)
    closes: list[int] = []
    orig_close = VideoSource.close

    def _counting_close(self: VideoSource) -> None:
        closes.append(1)
        orig_close(self)

    monkeypatch.setattr(VideoSource, "close", _counting_close)
    app = create_app(artifact_root=store.root, lab_root=tmp_path / "lab")
    clip_path = tmp_path / "leaf_clip.mp4"
    _write_leaf_clip(clip_path)
    with TestClient(app) as client:
        with clip_path.open("rb") as fh:
            meta = client.post(
                "/api/lab/clips/upload",
                files={"file": ("leaf_clip.mp4", fh, "video/mp4")},
                data={"name": "Leaf Display Clip"},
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
        yield client, app, meta["id"], base_cfg, closes
        client.post("/api/lab/live/stop")


def test_display_filter_and_labels_switch_instantly_while_paused(lab_env) -> None:  # type: ignore[no-untyped-def]
    client, app, clip_id, base_cfg, closes = lab_env
    start = client.post(
        "/api/lab/live/start",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": copy.deepcopy(base_cfg),
            "pacing": "fast",
            "loop_video": True,
        },
    )
    assert start.status_code == 200, start.text
    assert start.json()["display_mode"] == "passed+uncertain"
    assert start.json()["show_labels"] is True

    _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 2)
    assert client.post("/api/lab/live/pause").status_code == 200
    # Step once so the worker thread is guaranteed parked inside PacedSourceWrapper._wait_if_paused
    assert client.post("/api/lab/live/step", json={"steps": 1}).status_code == 200
    time.sleep(0.05)

    # Inject a rich multi-status frame result so every mode produces a distinct JPEG
    live = app.state.live_manager
    rich = _make_synthetic_result()
    with live._frame_cond:
        live._latest_raw_result = rich
        live._latest_result = rich
        live._latest_jpeg = live._encode_result_jpeg(rich)

    closes_before = len(closes)
    thread_before = live._thread
    jpegs: dict[str, bytes] = {}
    for mode in ("passed", "passed+uncertain", "all", "rejected", "raw"):
        resp = client.post(
            "/api/lab/live/overlay",
            json={"display_mode": mode, "show_labels": True},
        )
        assert resp.status_code == 200, resp.text
        st = resp.json()
        assert st["active"] is True
        assert st["paused"] is True
        assert st["display_mode"] == mode
        assert st["show_labels"] is True
        jpg = live.latest_jpeg()
        assert jpg is not None and len(jpg) > 100
        jpegs[mode] = jpg

    # Every mode produced a distinct rendered JPEG while paused without restarting the stream
    assert len(set(jpegs.values())) == 5
    assert live._thread is thread_before
    assert len(closes) == closes_before

    # Labels toggle also re-renders the paused JPEG immediately
    resp_nolabel = client.post(
        "/api/lab/live/overlay",
        json={"display_mode": "all", "show_labels": False},
    )
    assert resp_nolabel.status_code == 200
    assert resp_nolabel.json()["show_labels"] is False
    jpg_nolabel = live.latest_jpeg()
    assert jpg_nolabel is not None and jpg_nolabel != jpegs["all"]

    # Invalid display_mode returns 422 without stopping stream
    bad = client.post("/api/lab/live/overlay", json={"display_mode": "bogus"})
    assert bad.status_code == 422
    assert client.get("/api/lab/live/status").json()["active"] is True


def test_live_thresholds_relabel_without_reload_and_422_safety(lab_env) -> None:  # type: ignore[no-untyped-def]
    client, app, clip_id, base_cfg, closes = lab_env
    start = client.post(
        "/api/lab/live/start",
        json={
            "source": f"clip:{clip_id}",
            "model_id": MODEL_ID,
            "config": copy.deepcopy(base_cfg),
            "pacing": "fast",
            "loop_video": True,
        },
    )
    assert start.status_code == 200, start.text
    _wait_until(lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= 2)
    assert client.post("/api/lab/live/pause").status_code == 200
    # Step once so the worker thread is guaranteed parked inside PacedSourceWrapper._wait_if_paused
    assert client.post("/api/lab/live/step", json={"steps": 1}).status_code == 200
    time.sleep(0.05)

    # Seed cached pre-decision frame with known detection scores: 0.90, 0.65, 0.40
    live = app.state.live_manager
    img = np.full((120, 160, 3), 200, dtype=np.uint8)
    frame = Frame(image=img, frame_id=9, timestamp=1.0, session_id="s", camera_id="c")
    raw_res = FrameResult(
        frame=frame,
        detections=[
            Detection((10, 10, 50, 50), 0.90),
            Detection((60, 10, 100, 50), 0.65),
            Detection((110, 10, 150, 50), 0.40),
        ],
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"total": 5.0},
        backend="dummy",
    )
    with live._frame_cond:
        live._latest_raw_result = raw_res
        live._latest_result = raw_res

    # GET /api/lab/live/thresholds returns defaults and current values
    thr_get = client.get("/api/lab/live/thresholds")
    assert thr_get.status_code == 200
    body_get = thr_get.json()
    assert body_get["values"]["accept_threshold"] == pytest.approx(0.55)
    assert body_get["defaults"]["accept_threshold"] == pytest.approx(0.55)
    assert body_get["display_mode"] == "passed+uncertain"

    closes_before = len(closes)
    thread_before = live._thread

    # Lower accept_threshold to 0.35 -> all 3 pass immediately in memory
    r1 = client.post("/api/lab/live/thresholds", json={"accept_threshold": 0.35})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["relabeled"] is True
    assert d1["counts"]["accepted"] == 3
    assert d1["would_pass_at_threshold"] == 3
    assert d1["detector_reload_count"] == 0
    assert d1["live"]["active"] is True

    # Raise accept_threshold to 0.80 -> only 1 passes, 2 rejected (LOW_SCORE)
    r2 = client.post("/api/lab/live/thresholds", json={"accept_threshold": 0.80})
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["relabeled"] is True
    assert d2["counts"]["accepted"] == 1
    assert d2["counts"]["rejected"] == 2
    assert d2["would_pass_at_threshold"] == 1
    assert d2["detector_reload_count"] == 0

    # Raise detector_conf to 0.70 and adjust nms_iou + guard thresholds -> 0 model reload, 0 restart
    r3 = client.post(
        "/api/lab/live/thresholds",
        json={
            "detector_conf": 0.70,
            "nms_iou": 0.45,
            "accept_threshold": 0.55,
            "tau_accept": 0.65,
            "tau_reject": 0.30,
            "min_hits": 3,
            "ema_alpha": 0.5,
        },
    )
    assert r3.status_code == 200, r3.text
    d3 = r3.json()
    assert d3["counts"]["accepted"] == 1
    assert d3["would_pass_at_threshold"] == 1
    assert d3["detector_reload_count"] == 0
    assert len(closes) == closes_before

    # Resume briefly and confirm live thread applies queued hot params with 0 detector reloads
    assert client.post("/api/lab/live/resume").status_code == 200
    before_frames = client.get("/api/lab/live/status").json()["processed_frames"]
    _wait_until(
        lambda: client.get("/api/lab/live/status").json()["processed_frames"] >= before_frames + 3
    )
    st_after = client.get("/api/lab/live/status").json()
    assert st_after["active"] is True
    assert st_after["detector_reload_count"] == 0
    assert live._thread is thread_before
    assert len(closes) == closes_before

    # Invalid threshold values return HTTP 422 and never stop the running stream
    invalid_payloads = [
        {"accept_threshold": 1.5},
        {"detector_conf": -0.1},
        {"nms_iou": 1.2},
        {"tau_accept": 0.30, "tau_reject": 0.80},
        {"min_hits": 0},
        {"ema_alpha": 0.0},
    ]
    for bad_payload in invalid_payloads:
        bad = client.post("/api/lab/live/thresholds", json=bad_payload)
        assert bad.status_code == 422, (
            f"Expected 422 for {bad_payload}, got {bad.status_code}: {bad.text}"
        )
        st_chk = client.get("/api/lab/live/status").json()
        assert st_chk["active"] is True, f"Stream died after {bad_payload}: {st_chk}"


def test_threshold_tuning_profile_save_roundtrip_and_version_conflict(lab_env) -> None:  # type: ignore[no-untyped-def]
    client, _app, _clip_id, base_cfg, _closes = lab_env
    created = client.post(
        "/api/lab/profiles",
        json={"name": "Threshold Tuning Profile", "config": base_cfg, "model_id": MODEL_ID},
    )
    assert created.status_code == 200, created.text
    prof = created.json()
    pid = prof["id"]
    ver1 = prof["version"]

    # Tune thresholds live (even while idle) and get canonical config back
    tuned = client.post(
        "/api/lab/live/thresholds",
        json={
            "detector_conf": 0.33,
            "nms_iou": 0.52,
            "accept_threshold": 0.67,
            "tau_accept": 0.62,
            "tau_reject": 0.38,
            "min_hits": 4,
            "ema_alpha": 0.55,
        },
    )
    assert tuned.status_code == 200, tuned.text
    canonical_cfg = tuned.json()["config"]

    # Save into profile using existing optimistic-lock update endpoint
    saved = client.put(
        f"/api/lab/profiles/{pid}",
        json={"base_version": ver1, "config": canonical_cfg},
    )
    assert saved.status_code == 200, saved.text
    ver2 = saved.json()["version"]
    assert ver2 != ver1

    # Reload profile and verify every tuned threshold persisted
    reloaded = client.get(f"/api/lab/profiles/{pid}").json()
    cfg = reloaded["config"]
    assert cfg["detector"]["conf"] == pytest.approx(0.33)
    assert cfg["postprocess"]["nms_iou"] == pytest.approx(0.52)
    assert cfg["confidence"]["accept_threshold"] == pytest.approx(0.67)
    assert cfg["guard"]["tau_accept"] == pytest.approx(0.62)
    assert cfg["guard"]["tau_reject"] == pytest.approx(0.38)
    assert cfg["guard"]["min_hits"] == 4
    assert cfg["guard"]["ema_alpha"] == pytest.approx(0.55)

    # Stale base_version is still rejected with 409 Conflict
    stale = client.put(
        f"/api/lab/profiles/{pid}",
        json={"base_version": ver1, "config": canonical_cfg},
    )
    assert stale.status_code == 409


def test_ab_compare_and_clip_run_accept_display_mode_and_labels(tmp_path: Path) -> None:
    app = create_app(artifact_root=tmp_path / "art", lab_root=tmp_path / "lab")
    clip_path = tmp_path / "short.mp4"
    _write_leaf_clip(clip_path, frames=6)
    with TestClient(app) as client:
        p1 = client.post(
            "/api/lab/profiles",
            json={"name": "ExG A", "config": {"detector": {"type": "classical_exg"}}},
        ).json()
        p2 = client.post(
            "/api/lab/profiles",
            json={
                "name": "ExG B",
                "config": {
                    "detector": {"type": "classical_exg"},
                    "guard": {"type": "leafness", "enabled": True},
                },
            },
        ).json()

        # A/B compare image with explicit display_mode & show_labels
        png = _make_png_bytes()
        ab_ok = client.post(
            "/api/lab/compare/image",
            files={"file": ("leaf.png", io.BytesIO(png), "image/png")},
            data={
                "profile_a": p1["id"],
                "profile_b": p2["id"],
                "display_mode": "all",
                "show_labels": "false",
            },
        )
        assert ab_ok.status_code == 200, ab_ok.text
        ab_data = ab_ok.json()
        assert ab_data["display_mode"] == "all"
        assert ab_data["show_labels"] is False
        assert ab_data["left"]["overlay_url"]
        assert ab_data["right"]["overlay_url"]

        # Invalid display_mode on A/B compare returns 422
        ab_bad = client.post(
            "/api/lab/compare/image",
            files={"file": ("leaf.png", io.BytesIO(png), "image/png")},
            data={
                "profile_a": p1["id"],
                "profile_b": p2["id"],
                "display_mode": "invalid_mode",
            },
        )
        assert ab_bad.status_code == 422

        # Clip run accepts explicit display_mode & show_labels
        with clip_path.open("rb") as fh:
            clip = client.post(
                "/api/lab/clips/upload",
                files={"file": ("short.mp4", fh, "video/mp4")},
                data={"name": "Short Clip"},
            ).json()
        run_resp = client.post(
            f"/api/lab/clips/{clip['id']}/runs",
            json={"profile_id": p1["id"], "display_mode": "rejected", "show_labels": False},
        )
        assert run_resp.status_code == 200, run_resp.text
        run_meta = run_resp.json()
        run_id = run_meta["run_id"]
        assert run_meta["display_mode"] == "rejected"
        assert run_meta["show_labels"] is False

        def _run_done() -> dict[str, Any] | None:
            meta = client.get(f"/api/lab/clips/{clip['id']}").json()
            for r in meta.get("runs", []):
                if r.get("run_id") == run_id and r.get("status") in {"done", "failed"}:
                    return r
            return None

        final_run = _wait_until(_run_done)
        assert final_run["status"] == "done", final_run.get("error")
        assert final_run["display_mode"] == "rejected"
        assert final_run["show_labels"] is False
        ov_resp = client.get(f"/api/lab/clips/{clip['id']}/runs/{run_id}/overlay.mp4")
        assert ov_resp.status_code == 200
        assert len(ov_resp.content) > 0
