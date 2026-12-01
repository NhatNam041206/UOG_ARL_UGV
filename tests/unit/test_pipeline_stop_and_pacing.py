"""P6b: public Pipeline.stop_event semantics and optional FPS pacing of file sources."""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.sources.pacing import FramePacer
from leafbot.sources.replay import ReplaySourceConfig
from leafbot.sources.video import VideoSourceConfig
from leafbot.testing.synth import generate_synthetic_video

CLIP_FRAMES = 20
CLIP_FPS = 10.0  # 20 frames at 10 fps span 1.9 s from first to last frame


def _video_cfg(path: Path, mode: str, **source_extra: object) -> PipelineConfig:
    source: dict[str, object] = {"type": "video", "path": str(path), **source_extra}
    return PipelineConfig.model_validate(
        {"source": source, "detector": {"type": "dummy"}, "sinks": [], "mode": mode}
    )


def _clip(tmp_path: Path) -> Path:
    return generate_synthetic_video(
        tmp_path / "clip.mp4",
        seed=7,
        num_frames=CLIP_FRAMES,
        fps=CLIP_FPS,
        width=320,
        height=240,
    )


def _replay_session(tmp_path: Path) -> Path:
    """Write a recorded session (JPEG frames + index.csv) at 10 fps, same layout as recorder."""
    session = tmp_path / "session"
    session.mkdir()
    with (session / "index.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame_id", "timestamp", "filename"])
        for i in range(CLIP_FRAMES):
            name = f"frame_{i:06d}.jpg"
            img = np.full((240, 320, 3), (i * 7) % 255, dtype=np.uint8)
            assert cv2.imwrite(str(session / name), img)
            writer.writerow([i, f"{i / CLIP_FPS:.6f}", name])
    return session


# --- stop_event -------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "realtime"])
def test_stop_event_is_public_and_stop_before_iteration_yields_zero_frames(
    tmp_path: Path, mode: str
) -> None:
    pipe = Pipeline(_video_cfg(_clip(tmp_path), mode))
    assert isinstance(pipe.stop_event, threading.Event)

    pipe.stop()  # issued before the loop starts: must not be lost
    assert list(pipe.iter_results()) == []

    # The stop request was consumed by that run, so the next run works normally.
    second = list(pipe.iter_results())
    assert len(second) >= 1


@pytest.mark.parametrize("mode", ["sync", "realtime"])
def test_stop_event_set_mid_run_ends_the_run(tmp_path: Path, mode: str) -> None:
    pipe = Pipeline(_video_cfg(_clip(tmp_path), mode))
    seen = 0
    for _ in pipe.iter_results():
        seen += 1
        if seen == 3:
            pipe.stop_event.set()
    assert seen == 3


def test_stop_event_is_the_same_object_used_by_stop(tmp_path: Path) -> None:
    pipe = Pipeline(_video_cfg(_clip(tmp_path), "sync"))
    pipe.stop()
    assert pipe.stop_event.is_set()


# --- pacing --------------------------------------------------------------------


def test_paced_video_realtime_takes_about_two_seconds_and_drops_nothing(tmp_path: Path) -> None:
    """20 frames at 10 fps paced in realtime mode: ~1.9 s to the last frame, no drops."""
    pipe = Pipeline(_video_cfg(_clip(tmp_path), "realtime", pace=True))
    t0 = time.monotonic()
    results = list(pipe.iter_results())
    elapsed = time.monotonic() - t0

    assert len(results) == CLIP_FRAMES
    assert pipe.dropped_frames == 0
    # Tolerance: last frame due at 1.9 s; allow 0.2 s under and 0.9 s over for scheduler jitter
    # and per-frame processing on a loaded laptop.
    assert 1.7 <= elapsed <= 2.8, f"paced playback took {elapsed:.3f}s"


def test_paced_video_speed_multiplier_halves_duration(tmp_path: Path) -> None:
    pipe = Pipeline(_video_cfg(_clip(tmp_path), "realtime", pace=True, pace_speed=2.0))
    t0 = time.monotonic()
    results = list(pipe.iter_results())
    elapsed = time.monotonic() - t0

    assert len(results) == CLIP_FRAMES
    assert pipe.dropped_frames == 0
    # Due at 0.95 s with speed 2.0; same tolerance style as the 1x test.
    assert 0.75 <= elapsed <= 1.6, f"2x paced playback took {elapsed:.3f}s"


def test_paced_replay_realtime_takes_about_two_seconds_and_drops_nothing(tmp_path: Path) -> None:
    session = _replay_session(tmp_path)
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "replay", "path": str(session), "pace": True},
            "detector": {"type": "dummy"},
            "sinks": [],
            "mode": "realtime",
        }
    )
    pipe = Pipeline(cfg)
    t0 = time.monotonic()
    results = list(pipe.iter_results())
    elapsed = time.monotonic() - t0

    assert len(results) == CLIP_FRAMES
    assert pipe.dropped_frames == 0
    assert 1.7 <= elapsed <= 2.8, f"paced replay took {elapsed:.3f}s"


def test_unpaced_default_is_unchanged_and_fast(tmp_path: Path) -> None:
    """Default (pace=false) reads as fast as possible; each frame is processed or dropped."""
    pipe = Pipeline(_video_cfg(_clip(tmp_path), "realtime"))
    t0 = time.monotonic()
    results = list(pipe.iter_results())
    elapsed = time.monotonic() - t0

    assert len(results) >= 1
    assert pipe.processed_frames + pipe.dropped_frames == CLIP_FRAMES
    assert elapsed < 1.5, f"unpaced playback unexpectedly slow: {elapsed:.3f}s"


def test_pacer_releases_frames_at_timestamps() -> None:
    pacer = FramePacer(speed=1.0)
    t0 = time.monotonic()
    pacer.wait_until(0.0)  # first frame: no wait
    assert time.monotonic() - t0 < 0.05
    pacer.wait_until(0.3)
    assert 0.25 <= time.monotonic() - t0 <= 0.5


def test_pace_config_is_strict_and_validated() -> None:
    with pytest.raises(ValidationError):
        VideoSourceConfig.model_validate({"path": "x.mp4", "pace_speed": 0.0})
    with pytest.raises(ValidationError):
        ReplaySourceConfig.model_validate({"path": "x", "pace_speed": -1.0})
    with pytest.raises(ValidationError):
        VideoSourceConfig.model_validate({"path": "x.mp4", "pacing": True})  # unknown key
    cfg = VideoSourceConfig.model_validate({"path": "x.mp4"})
    assert cfg.pace is False and cfg.pace_speed == 1.0


def test_cli_eval_video_writes_run_record_and_metrics(tmp_path: Path) -> None:
    """`leafbot eval video` runs the tracking-stability harness and writes run.json + metrics."""
    from typer.testing import CliRunner

    from leafbot.cli import app

    clip = _clip(tmp_path)
    out = tmp_path / "video_eval"
    result = CliRunner().invoke(
        app,
        ["eval", "video", "--video", str(clip), "--out", str(out), "--detector", "dummy"],
    )
    assert result.exit_code == 0, result.output
    assert "Video eval done" in result.output
    assert (out / "run.json").is_file()
    assert (out / "video_metrics.json").is_file()


def test_cli_eval_video_requires_clip(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from leafbot.cli import app

    result = CliRunner().invoke(app, ["eval", "video", "--out", str(tmp_path / "x")])
    assert result.exit_code == 2
    assert "--video" in result.output
