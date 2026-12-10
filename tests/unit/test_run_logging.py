"""Unit tests for progress bar, stage logs, per-run problem summaries, and `leafbot runs` CLI."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from leafbot.cli import app
from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.run_logging import (
    ProgressAwareStreamHandler,
    RunMetricsTracker,
    RunProgress,
    probe_source_info,
)
from leafbot.core.types import Detection, Frame, FrameResult, SpeciesResult
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import generate_synthetic_video

runner = CliRunner()


def _make_frame_result(
    frame_id: int,
    *,
    level: str = "L1",
    species: str | None = None,
    num_dets: int = 1,
) -> FrameResult:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    frame = Frame(
        image=img, frame_id=frame_id, timestamp=frame_id * 0.1, session_id="s", camera_id="c"
    )
    dets: list[Detection] = []
    for idx in range(num_dets):
        sp = (
            SpeciesResult(species=species, species_conf=0.9, status="accepted")
            if species is not None
            else None
        )
        dets.append(
            Detection(
                box_xyxy=(5.0, 5.0, 30.0, 30.0),
                score_raw=0.9,
                score_cal=0.9,
                track_id=idx + 1,
                status="accepted",
                species=sp,
            )
        )
    return FrameResult(
        frame=frame,
        detections=dets,
        frame_status="ok",
        frame_reject_reason=None,
        timings_ms={"source": 1.0, "detector": 4.0, "total": 6.0},
        backend="dummy",
        level=level,
    )


def _strip_timings(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    out.pop("latency_ms", None)
    out.pop("timings_ms", None)
    return out


class _ConstLinearNet(torch.nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("bias", torch.tensor(logits, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        zero = x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1) * 0.0
        return zero + self.bias.unsqueeze(0)


class _BoxEchoUnet(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 3:4, :, :] * 6.0 - 3.0


def _export_tiny_onnx(mod: torch.nn.Module, example: torch.Tensor, path: Path) -> Path:
    mod.eval()
    torch.onnx.export(
        mod,
        example,
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return path


def test_probe_video_source_frame_total_and_max_frames_cap(tmp_path: Path) -> None:
    clip = generate_synthetic_video(tmp_path / "clip.mp4", seed=1, num_frames=12, fps=15.0)
    src = VideoSource(VideoSourceConfig(path=str(clip)))

    info_full = probe_source_info(src)
    assert info_full["type"] == "video"
    assert info_full["frame_count"] == 12
    assert info_full["expected_frames"] == 12
    assert info_full["width"] == 640 and info_full["height"] == 480

    info_capped = probe_source_info(src, max_frames=5)
    assert info_capped["frame_count"] == 12
    assert info_capped["expected_frames"] == 5


def test_progress_bar_tty_and_non_tty_fallback_and_log_interleaving() -> None:
    # 1. Non-TTY mode: plain newline-terminated lines, no carriage return
    buf_plain = io.StringIO()
    bar_plain = RunProgress(
        total=10,
        enabled=True,
        level="L2",
        stream=buf_plain,
        is_tty=False,
        non_tty_interval_s=2.0,
    )
    bar_plain.start_time = 100.0
    bar_plain.update(_make_frame_result(0, level="L2", species="coffee"), now=100.1)
    bar_plain.update(_make_frame_result(1, level="L2", species="uncertain"), now=100.5)
    bar_plain.update(_make_frame_result(2, level="L2", species="other"), now=102.5)
    bar_plain.finish(now=102.6)

    out_plain = buf_plain.getvalue()
    assert "\r" not in out_plain
    lines = [ln for ln in out_plain.splitlines() if ln.strip()]
    assert len(lines) == 2  # frame 1 (first) + frame 3 (interval elapsed)
    assert "1/10" in lines[0] and "coffee=1" in lines[0]
    assert "3/10" in lines[1] and "coffee=1 unc=1 other=1" in lines[1]

    # 2. TTY mode with unknown total (counter form) + ProgressAwareStreamHandler clearing line
    buf_tty = io.StringIO()
    bar_tty = RunProgress(
        total=None,
        enabled=True,
        level="L1",
        stream=buf_tty,
        is_tty=True,
        min_interval_s=0.25,
    )
    bar_tty.start_time = 200.0
    bar_tty.update(_make_frame_result(0, level="L1"), now=200.1)
    handler = ProgressAwareStreamHandler(stream=buf_tty, progress=bar_tty)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    rec = logging.LogRecord("leafbot", logging.INFO, "", 0, "stage event", (), None)
    handler.emit(rec)
    bar_tty.finish(now=200.5)

    out_tty = buf_tty.getvalue()
    assert "\rFrames: 1" in out_tty
    assert "\rINFO:stage event\n" in out_tty


def test_cli_run_writes_ok_summary_and_log_and_runs_check_list(tmp_path: Path) -> None:
    clip = generate_synthetic_video(tmp_path / "ok.mp4", seed=3, num_frames=8, fps=10.0)
    runs_root = tmp_path / "runs"
    out_dir = runs_root / "run_ok"

    res = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "dummy",
            "--out",
            str(out_dir),
            "--max-frames",
            "6",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Processed 6 frame(s)" in res.output

    log_path = out_dir / "run.log"
    summary_path = out_dir / "run_summary.json"
    assert log_path.is_file()
    assert summary_path.is_file()

    log_text = log_path.read_text(encoding="utf-8")
    assert "Config loaded:" in log_text
    assert "Loaded stage=detector plugin=dummy" in log_text
    assert "Source opened: type=video" in log_text
    assert "Run started:" in log_text
    assert "Run finished: status=ok" in log_text
    assert "Output files:" in log_text

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "ok"
    assert summary["frames_processed"] == 6
    assert summary["source"]["frame_count"] == 8
    assert summary["source"]["expected_frames"] == 6
    assert summary["counts"]["leaves_total"] == 12
    assert "detector" in summary["stage_timings_ms"]
    assert "mean" in summary["stage_timings_ms"]["detector"]
    assert "p95" in summary["stage_timings_ms"]["detector"]
    assert summary["problems"] == []

    chk = runner.invoke(app, ["runs", "check", str(out_dir)])
    assert chk.exit_code == 0, chk.output
    assert "Verdict: OK" in chk.output

    lst = runner.invoke(app, ["runs", "list", str(runs_root)])
    assert lst.exit_code == 0, lst.output
    assert "run_ok" in lst.output
    assert "ok" in lst.output


def test_cli_run_failed_missing_video_and_missing_model_and_runs_check_nonzero(
    tmp_path: Path,
) -> None:
    # 1. Missing video -> SOURCE_OPEN_FAILED + EXCEPTION
    out_vid = tmp_path / "fail_video"
    res_vid = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{tmp_path / 'does_not_exist.mp4'}",
            "--detector",
            "dummy",
            "--out",
            str(out_vid),
        ],
    )
    assert res_vid.exit_code == 1
    sum_vid = json.loads((out_vid / "run_summary.json").read_text(encoding="utf-8"))
    assert sum_vid["status"] == "failed"
    codes_vid = {p["code"] for p in sum_vid["problems"]}
    assert "SOURCE_OPEN_FAILED" in codes_vid
    assert "EXCEPTION" in codes_vid

    chk_vid = runner.invoke(app, ["runs", "check", str(out_vid)])
    assert chk_vid.exit_code == 1
    assert "Verdict: FAILED" in chk_vid.output
    assert "SOURCE_OPEN_FAILED" in chk_vid.output

    # 2. Missing model -> MODEL_LOAD_FAILED + EXCEPTION
    clip = generate_synthetic_video(tmp_path / "ok2.mp4", seed=2, num_frames=4, fps=10.0)
    out_mod = tmp_path / "fail_model"
    res_mod = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "onnx",
            "--set",
            f"detector.weights={tmp_path / 'missing_model.onnx'}",
            "--out",
            str(out_mod),
        ],
    )
    assert res_mod.exit_code == 1
    sum_mod = json.loads((out_mod / "run_summary.json").read_text(encoding="utf-8"))
    assert sum_mod["status"] == "failed"
    codes_mod = {p["code"] for p in sum_mod["problems"]}
    assert "MODEL_LOAD_FAILED" in codes_mod
    assert "EXCEPTION" in codes_mod

    chk_mod = runner.invoke(app, ["runs", "check", str(out_mod)])
    assert chk_mod.exit_code == 1
    assert "MODEL_LOAD_FAILED" in chk_mod.output


def test_cli_run_interrupted_writes_interrupted_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = generate_synthetic_video(tmp_path / "int.mp4", seed=4, num_frames=10, fps=10.0)
    out_dir = tmp_path / "out_int"
    orig_iter = Pipeline.iter_results

    def _interrupt_after_two(self: Pipeline, *, max_frames: int | None = None):
        for idx, res in enumerate(orig_iter(self, max_frames=max_frames)):
            if idx == 2:
                raise KeyboardInterrupt()
            yield res

    monkeypatch.setattr(Pipeline, "iter_results", _interrupt_after_two)
    res = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "dummy",
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 130
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted"
    assert summary["frames_processed"] == 2

    chk = runner.invoke(app, ["runs", "check", str(out_dir)])
    assert chk.exit_code == 1
    assert "Verdict: INTERRUPTED" in chk.output


def test_metrics_tracker_problem_heuristics() -> None:
    tracker = RunMetricsTracker(
        command_line=["leafbot", "run"],
        config_path=None,
        config_hash_val="abc",
        level="L1",
        mode="sync",
        low_fps_threshold=1000.0,
    )
    tracker.source_info = {"type": "video", "expected_frames": 10, "paced": False}
    tracker.start_mono -= 2.0  # force avg_fps ~ 3.0 < 1000.0
    for i in range(6):
        tracker.record_frame(_make_frame_result(i, num_dets=0))

    summary = tracker.finalize_summary(status="ok", dropped_frames=3, frame_read_failures=1)
    codes = {p["code"] for p in summary["problems"]}
    assert {
        "FRAME_READ_FAILED",
        "FRAME_COUNT_MISMATCH",
        "NO_DETECTIONS_IN_RUN",
        "DROPPED_FRAMES",
        "LOW_FPS",
    }.issubset(codes)


def test_cli_run_streams_without_calling_pipeline_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = generate_synthetic_video(tmp_path / "stream.mp4", seed=5, num_frames=5, fps=10.0)
    out_dir = tmp_path / "out_stream"

    def _forbid_run(self: Pipeline, *, max_frames: int | None = None):
        raise AssertionError("CLI must stream via iter_results(), not Pipeline.run()")

    monkeypatch.setattr(Pipeline, "run", _forbid_run)
    res = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "dummy",
            "--out",
            str(out_dir),
            "--no-progress",
            "--quiet",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Processed 5 frame(s)" in res.output


def test_byte_identical_jsonl_l1_and_l4_cli_vs_pipeline(tmp_path: Path) -> None:
    clip = generate_synthetic_video(tmp_path / "ident.mp4", seed=9, num_frames=8, fps=10.0)

    # --- L1 comparison ---
    out_l1_cli = tmp_path / "l1_cli"
    out_l1_ref = tmp_path / "l1_ref"
    res_l1 = runner.invoke(
        app,
        [
            "run",
            "--source",
            f"video:{clip}",
            "--detector",
            "dummy",
            "--mode",
            "sync",
            "--out",
            str(out_l1_cli),
        ],
    )
    assert res_l1.exit_code == 0, res_l1.output

    cfg_l1 = PipelineConfig.model_validate(
        {
            "source": {"type": "video", "path": str(clip)},
            "detector": {"type": "dummy"},
            "mode": "sync",
            "sinks": [
                {"type": "jsonl", "path": str(out_l1_ref)},
                {"type": "video_writer", "path": str(out_l1_ref)},
            ],
        }
    )
    Pipeline(cfg_l1).run()

    l1_cli_lines = [
        _strip_timings(json.loads(ln))
        for ln in (out_l1_cli / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    l1_ref_lines = [
        _strip_timings(json.loads(ln))
        for ln in (out_l1_ref / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert l1_cli_lines == l1_ref_lines

    # --- L4 comparison (tiny synthetic ONNX models) ---
    ex3 = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    ex4 = torch.zeros((1, 4, 64, 64), dtype=torch.float32)
    i2 = _export_tiny_onnx(_ConstLinearNet([3.5]), ex3, tmp_path / "i2.onnx")
    i3 = _export_tiny_onnx(_BoxEchoUnet(), ex4, tmp_path / "i3.onnx")
    i4 = _export_tiny_onnx(
        _ConstLinearNet([2.0, -4.0, -4.0, -4.0, -4.0, -4.0]), ex3, tmp_path / "i4.onnx"
    )

    cfg_yaml = tmp_path / "l4_test.yaml"
    cfg_dict = {
        "level": "L4",
        "source": {"type": "video", "path": str(clip)},
        "preprocess": {"method": "none"},
        "roi": {"type": "full"},
        "detector": {"type": "dummy"},
        "tracker": {"type": "iou", "enabled": True},
        "confidence": {"accept_threshold": 0.5},
        "classifier": {"type": "onnx_species", "weights": str(i2), "imgsz": 64},
        "segmenter": {"type": "onnx_unet_box", "weights": str(i3), "imgsz": 64},
        "health": {"type": "onnx_disease", "weights": str(i4), "imgsz": 64},
        "mode": "sync",
    }
    import yaml

    cfg_yaml.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    out_l4_cli = tmp_path / "l4_cli"
    out_l4_ref = tmp_path / "l4_ref"
    res_l4 = runner.invoke(
        app,
        ["run", "-c", str(cfg_yaml), "--out", str(out_l4_cli)],
    )
    assert res_l4.exit_code == 0, res_l4.output

    cfg_l4_ref = PipelineConfig.model_validate(
        {
            **cfg_dict,
            "sinks": [
                {"type": "jsonl", "path": str(out_l4_ref)},
                {"type": "video_writer", "path": str(out_l4_ref)},
            ],
        }
    )
    Pipeline(cfg_l4_ref).run()

    l4_cli_lines = [
        _strip_timings(json.loads(ln))
        for ln in (out_l4_cli / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    l4_ref_lines = [
        _strip_timings(json.loads(ln))
        for ln in (out_l4_ref / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert l4_cli_lines == l4_ref_lines
    assert l4_cli_lines[0]["schema"] == 2 and l4_cli_lines[0]["level"] == "L4"

    # Overlay MP4 frame count matches
    cap_cli = cv2.VideoCapture(str(out_l4_cli / "overlay.mp4"))
    cap_ref = cv2.VideoCapture(str(out_l4_ref / "overlay.mp4"))
    try:
        assert int(cap_cli.get(cv2.CAP_PROP_FRAME_COUNT)) == int(
            cap_ref.get(cv2.CAP_PROP_FRAME_COUNT)
        )
    finally:
        cap_cli.release()
        cap_ref.release()
