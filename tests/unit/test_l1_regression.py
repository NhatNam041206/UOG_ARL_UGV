"""L1 regression & Phase I1 helper tests (AC-L1-04, train-only calibration guard, bench stats)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leafbot.core.config import PipelineConfig, load_config
from leafbot.core.pipeline import Pipeline
from leafbot.sinks.jsonl import OUTPUT_SCHEMA_VERSION, frame_result_to_record
from scripts.bench_cpu import (
    build_frame_pool,
    run_pipeline_sustained_benchmark,
    run_sustained_benchmark,
    summarize_latencies,
)
from scripts.export_int8 import assert_train_only_calib_dir, collect_calibration_images

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sample_onnx_cpu_config_unchanged_defaults() -> None:
    """AC-L1-04: configs/pipeline/sample_onnx_cpu.yaml loads cleanly with unchanged v1 defaults."""
    cfg = load_config(REPO_ROOT / "configs" / "pipeline" / "sample_onnx_cpu.yaml", PipelineConfig)
    assert cfg.detector.type == "onnx"
    assert cfg.detector.providers == ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    assert cfg.detector.intra_op_num_threads is None  # type: ignore[attr-defined]
    assert cfg.detector.inter_op_num_threads is None  # type: ignore[attr-defined]
    assert cfg.detector.execution_mode is None  # type: ignore[attr-defined]
    assert cfg.detector.precision == "fp32"  # type: ignore[attr-defined]


def test_v2_l1_cpu_fast_config_loads_strictly() -> None:
    """Phase I1 default fast CPU config validates against strict PipelineConfig."""
    cfg = load_config(REPO_ROOT / "configs" / "pipeline" / "v2_l1_cpu_fast.yaml", PipelineConfig)
    assert cfg.preprocess.method == "preset"
    assert cfg.preprocess.preset == "none"  # type: ignore[attr-defined]
    assert cfg.detector.type == "openvino"
    assert cfg.detector.imgsz == 512  # type: ignore[attr-defined]
    assert cfg.detector.device == "CPU"  # type: ignore[attr-defined]
    assert cfg.detector.num_threads == 6  # type: ignore[attr-defined]
    assert cfg.detector.performance_hint == "LATENCY"  # type: ignore[attr-defined]
    assert cfg.detector.precision == "int8"  # type: ignore[attr-defined]


def test_l1_v1_schema_output_unchanged(tmp_path: Path) -> None:
    """AC-L1-04: L1 pipeline produces exact schema=1 JSONL record with unchanged keys."""
    import cv2

    from leafbot.testing.synth import generate_synthetic_frame

    in_dir = tmp_path / "frames"
    in_dir.mkdir()
    rng = __import__("numpy").random.default_rng(1)
    for i in range(2):
        img, _ = generate_synthetic_frame(rng, width=320, height=240, num_leaves=2)
        cv2.imwrite(str(in_dir / f"f{i}.png"), img)

    out_dir = tmp_path / "l1_out"
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "folder", "path": str(in_dir)},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": {"type": "dummy"},
            "tracker": {"type": "none", "enabled": False},
            "confidence": {"accept_threshold": 0.5},
            "sinks": [{"type": "jsonl", "path": str(out_dir), "filename": "results.jsonl"}],
            "mode": "sync",
        }
    )
    pipe = Pipeline(cfg)
    results = pipe.run(max_frames=2)
    assert len(results) == 2

    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["schema"] == OUTPUT_SCHEMA_VERSION == 1
    assert set(rec.keys()) <= {
        "schema",
        "frame_id",
        "ts",
        "session",
        "status",
        "leaves",
        "latency_ms",
        "backend",
        "reason",
    }
    expected = frame_result_to_record(results[0])
    assert {k: v for k, v in rec.items() if k != "latency_ms"} == {
        k: v for k, v in expected.items() if k != "latency_ms"
    }
    assert rec["latency_ms"] <= expected["latency_ms"]


def test_export_int8_refuses_val_or_test_calibration_dirs(tmp_path: Path) -> None:
    for bad_name in ("val", "test", "validation", "holdout"):
        bad_dir = tmp_path / "images" / bad_name
        bad_dir.mkdir(parents=True)
        with pytest.raises(ValueError, match="TRAIN split only"):
            assert_train_only_calib_dir(bad_dir)

    train_dir = tmp_path / "images" / "train"
    train_dir.mkdir(parents=True)
    for i in range(10):
        (train_dir / f"img_{i:02d}.jpg").write_bytes(b"fake")
    sampled = collect_calibration_images(train_dir, max_images=4)
    assert len(sampled) == 4
    assert sampled[0].name == "img_00.jpg"
    assert sampled[-1].name == "img_09.jpg"


def test_bench_cpu_summary_and_sustained_loop() -> None:
    summary = summarize_latencies([10.0, 20.0, 30.0, 40.0], elapsed_s=0.1)
    assert summary["frames"] == 4
    assert summary["fps"] == pytest.approx(40.0, rel=1e-3)
    assert summary["mean_ms"] == pytest.approx(25.0, rel=1e-3)

    class _FastDummy:
        def detect(self, frames: list) -> list[list]:
            return [[] for _ in frames]

        def info(self) -> dict:
            return {"name": "fast-dummy"}

    pool = build_frame_pool(width=640, height=480, count=2)
    res = run_sustained_benchmark(_FastDummy(), pool, duration_s=0.05, warmup_frames=2)
    assert res["frames"] >= 1
    assert res["fps"] > 0
    assert res["input_hw"] == [480, 640]


def test_bench_cpu_full_pipeline_breakdown(tmp_path: Path) -> None:
    """RV01-001: Full L1 pipeline benchmark reports end-to-end FPS and per-stage timing split."""
    import cv2
    import numpy as np

    from leafbot.testing.synth import generate_synthetic_frame

    vid_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    rng = np.random.default_rng(7)
    for _ in range(12):
        img, _ = generate_synthetic_frame(rng, width=320, height=240, num_leaves=2)
        writer.write(img)
    writer.release()

    out_dir = tmp_path / "jsonl_out"
    cfg = PipelineConfig.model_validate(
        {
            "source": {"type": "video", "path": str(vid_path), "width": 320, "height": 240},
            "preprocess": {"method": "preset", "preset": "none"},
            "roi": {"type": "full"},
            "detector": {"type": "dummy"},
            "tracker": {"type": "bytetrack", "enabled": True},
            "confidence": {"accept_threshold": 0.55},
            "sinks": [
                {"type": "jsonl", "path": str(out_dir), "filename": "results.jsonl"},
                {"type": "overlay", "show": False},
            ],
            "mode": "sync",
        }
    )
    res = run_pipeline_sustained_benchmark(cfg, duration_s=0.05, warmup_frames=2)
    assert res["bench_kind"] == "full_l1_pipeline"
    assert res["frames"] >= 1
    assert res["fps"] > 0
    assert set(res["stage_breakdown_ms"].keys()) >= {
        "source",
        "preprocess",
        "detector",
        "postprocess",
        "tracker",
        "confidence",
        "sinks",
        "total",
    }
