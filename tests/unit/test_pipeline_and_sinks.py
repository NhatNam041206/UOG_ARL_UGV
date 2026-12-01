"""Unit tests for P1.4 Pipeline runner (sync & realtime) and P1.5 sinks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.sinks.overlay import render_overlay
from leafbot.testing.smoke import REQUIRED_TIMING_STAGES
from leafbot.testing.synth import generate_synthetic_video


def test_pipeline_sync_dummy_detector_timings_and_sinks(tmp_path: Path) -> None:
    """P1.4 & P1.5: Pipeline runs dummy detector, records every stage timing, writes JSONL & MP4."""
    video_path = generate_synthetic_video(
        tmp_path / "clip.mp4", seed=11, num_frames=8, fps=10.0, width=640, height=480
    )
    out_dir = tmp_path / "out"

    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "video", "path": str(video_path), "session_id": "s05"},
            "detector": {"type": "dummy"},
            "tracker": {"type": "bytetrack", "enabled": True},
            "sinks": [
                {"type": "jsonl", "path": str(out_dir)},
                {"type": "overlay", "show": False},
                {"type": "video_writer", "path": str(out_dir)},
            ],
            "mode": "sync",
        }
    )

    pipe = Pipeline(cfg)
    results = pipe.run()

    assert len(results) == 8
    assert pipe.processed_frames == 8
    assert pipe.dropped_frames == 0

    for res in results:
        for stage in REQUIRED_TIMING_STAGES:
            assert stage in res.timings_ms
            assert res.timings_ms[stage] >= 0.0
        assert "quality" in res.frame.meta
        assert len(res.detections) == 2
        assert res.detections[0].status == "accepted"
        assert res.detections[1].status == "rejected"
        assert res.detections[1].reject_reason == "LOW_SCORE"
        assert len(res.crops) == 1  # only the accepted detection is cropped

    # Verify JSONL output contract (design plan 2.3 + schema: 1)
    jsonl_path = out_dir / "results.jsonl"
    assert jsonl_path.is_file()
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 8
    rec0 = records[0]
    assert rec0["schema"] == 1
    assert rec0["frame_id"] == 0
    assert rec0["session"] == "s05"
    assert rec0["status"] == "ok"
    assert rec0["backend"] == "dummy"
    assert rec0["leaves"][0]["status"] == "accepted"
    assert rec0["leaves"][1]["status"] == "rejected"
    assert rec0["leaves"][1]["reason"] == "LOW_SCORE"

    # Verify overlay rendering modifies canvas and MP4 is decodable
    overlay_img = render_overlay(results[0])
    assert overlay_img.shape == results[0].frame.image.shape
    assert not np.array_equal(overlay_img, results[0].frame.image)

    mp4_path = out_dir / "overlay.mp4"
    assert mp4_path.is_file() and mp4_path.stat().st_size > 0
    cap = cv2.VideoCapture(str(mp4_path))
    decoded_count = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        decoded_count += 1
    cap.release()
    assert decoded_count == 8


def test_pipeline_realtime_mode_drops_stale_frames(tmp_path: Path) -> None:
    """P1.4: realtime mode uses a capture thread + size-1 queue and counts dropped stale frames."""
    video_path = generate_synthetic_video(
        tmp_path / "fast.mp4", seed=12, num_frames=25, fps=30.0, width=320, height=240
    )
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "video", "path": str(video_path)},
            "detector": {"type": "dummy"},
            "sinks": [],
            "mode": "realtime",
        }
    )
    pipe = Pipeline(cfg)

    # Slow down consumer so the fast capture thread must overwrite stale frames in size-1 queue
    processed: list[Frame] = []
    for res in pipe.iter_results():
        processed.append(res.frame)
        time.sleep(0.015)

    assert len(processed) >= 1
    assert pipe.processed_frames == len(processed)
    assert pipe.dropped_frames >= 1
    assert pipe.processed_frames + pipe.dropped_frames == 25
