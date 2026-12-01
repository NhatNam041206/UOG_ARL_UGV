"""P7.3 real-time runner: paced capture, end-to-end timing, drop accounting, run record."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leafbot.core.config import PipelineConfig
from leafbot.runtime.realtime_bench import PacedVideoSource, benchmark_realtime
from leafbot.testing.synth import generate_synthetic_video


@pytest.fixture(scope="module")
def clip_40(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_synthetic_video(
        tmp_path_factory.mktemp("p7_clip") / "clip.mp4", num_frames=40, fps=30.0
    )


def test_paced_source_releases_frames_at_the_requested_rate(clip_40: Path) -> None:
    src = PacedVideoSource(clip_40, fps=100.0, max_frames=11)
    frames = list(src)
    assert [f.frame_id for f in frames] == list(range(11))
    times = [src.capture_times[i] for i in range(11)]
    assert src.start_time is not None
    # Frame k is released no earlier than start + k * (1 / 100) s (the schedule).
    for k, t in enumerate(times):
        assert t >= src.start_time + k * 0.01 - 1e-6
    # ...and not much later than that (sleep overshoot stays well under one period).
    assert times[-1] - (src.start_time + 10 * 0.01) < 0.05


def test_paced_source_unpaced_returns_all_frames_quickly(clip_40: Path) -> None:
    src = PacedVideoSource(clip_40, fps=None, max_frames=None)
    frames = list(src)
    assert len(frames) == 40
    assert frames[0].image.shape == (480, 640, 3)


def test_paced_source_rejects_bad_fps_and_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        PacedVideoSource(tmp_path / "x.mp4", fps=0.0, max_frames=1)
    with pytest.raises(FileNotFoundError):
        list(PacedVideoSource(tmp_path / "missing.mp4", fps=None, max_frames=1))


def test_realtime_benchmark_paced_reports_consistent_numbers(clip_40: Path, tmp_path: Path) -> None:
    cfg = PipelineConfig.model_validate(
        {
            "detector": {
                "type": "onnx",
                "weights": _onnx_path(tmp_path),
                "imgsz": 160,
                "conf": 0.05,
            },
            "tracker": {"type": "iou"},
            "sinks": [],
        }
    )
    out = tmp_path / "bench"
    res = benchmark_realtime(cfg, clip_40, frames=20, warmup=5, source_fps=20.0, out_dir=out)

    assert res["mode"] == "realtime"
    assert res["backend"] == "onnxruntime-cpu"
    assert res["captured_frames"] == 25  # frames + warmup were released by the paced source
    assert res["results_total"] + res["dropped_frames"] <= res["captured_frames"]
    assert res["timed_results"] <= 20
    assert res["fps"] > 0
    assert res["e2e_p95_ms"] >= res["e2e_p50_ms"] > 0
    assert res["process_p95_ms"] >= res["process_p50_ms"] > 0
    # end-to-end includes queue wait and processing, so it is not below the processing time median
    assert res["e2e_p50_ms"] >= res["process_p50_ms"] * 0.9
    assert res["engine_versions"]["onnxruntime"] is not None

    run_json = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run_json["run_kind"] == "runtime_realtime_bench"
    assert run_json["realtime_bench"]["backend"] == "onnxruntime-cpu"
    assert run_json["engine"]["onnxruntime"] is not None  # engine versions recorded in run.json
    assert run_json["engine"]["tensorrt"] is None  # not installed here
    assert (out / "runtime_bench.json").is_file()


def test_realtime_benchmark_counts_drops_when_source_outpaces_detector(
    clip_40: Path, tmp_path: Path
) -> None:
    """An unpaced source with a 640 px ONNX detector must drop frames (size-1 queue)."""
    cfg = PipelineConfig.model_validate(
        {
            "detector": {"type": "onnx", "weights": _onnx_path(tmp_path, imgsz=640), "imgsz": 640},
            "tracker": {"type": "none", "enabled": False},
            "sinks": [],
        }
    )
    # 100 fps releases a frame every 10 ms, faster than the ~100 ms 640 px detector can process.
    res = benchmark_realtime(cfg, clip_40, frames=40, warmup=0, source_fps=100.0)
    assert res["dropped_frames"] > 0
    assert res["results_total"] < res["captured_frames"]


def test_realtime_benchmark_refuses_fewer_than_two_frames(clip_40: Path, tmp_path: Path) -> None:
    cfg = PipelineConfig.model_validate(
        {
            "detector": {"type": "onnx", "weights": _onnx_path(tmp_path), "imgsz": 160},
            "tracker": {"type": "none", "enabled": False},
            "sinks": [],
        }
    )
    with pytest.raises(ValueError):
        benchmark_realtime(cfg, clip_40, frames=1, warmup=0)


def _onnx_path(tmp_path: Path, imgsz: int = 160) -> str:
    """Export a random-init YOLO26n at `imgsz` (raw check only) for the benchmark tests."""
    from leafbot.export.onnx_export import export_ultralytics_to_onnx, make_random_checkpoint

    weights_dir = tmp_path.parent / "p7_runtime_weights"
    weights_dir.mkdir(exist_ok=True)
    pt = weights_dir / "rand.pt"
    if not pt.is_file():
        make_random_checkpoint(pt, seed=0)
    onnx_out = weights_dir / f"rand_{imgsz}.onnx"
    if not onnx_out.is_file():
        export_ultralytics_to_onnx(pt, onnx_out, imgsz=imgsz, box_check_images=0)
    return str(onnx_out)
