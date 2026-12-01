"""Laptop-only latency, FPS, VRAM, CPU %, GPU temp, and dropped-frame benchmark (P3.4)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.testing.synth import generate_synthetic_frame


def is_colab_runtime() -> bool:
    """Return True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab") is not None


def _query_gpu_temp_c() -> float | None:
    """Query NVIDIA GPU temperature in Celsius via `nvidia-smi` if available."""
    try:
        out = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            .decode("utf-8")
            .strip()
        )
        first_line = out.splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def _query_cuda_state() -> tuple[bool, float | None]:
    """Return `(gpu_present, peak_vram_mb_or_none)`."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            return True, peak_mb
    except ImportError:
        pass
    return False, None


def _load_bench_frames(
    *,
    video_path: str | Path | None,
    width: int,
    height: int,
    pool_size: int = 32,
    seed: int = 42,
) -> list[np.ndarray]:
    """Prepare a pool of 640x480 BGR frames from `video_path` or deterministic synthetic scenes."""
    frames: list[np.ndarray] = []
    if video_path is not None:
        vpath = Path(video_path)
        if not vpath.is_file():
            raise FileNotFoundError(f"Benchmark video not found: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open benchmark video: {vpath}")
        try:
            while len(frames) < pool_size:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                if img.shape[1] != width or img.shape[0] != height:
                    img = cv2.resize(img, (width, height))
                frames.append(img)
        finally:
            cap.release()

    if not frames:
        rng = np.random.default_rng(seed)
        for _ in range(pool_size):
            img, _ = generate_synthetic_frame(rng, width=width, height=height, num_leaves=4)
            frames.append(img)

    return frames


def benchmark_pipeline(
    cfg: PipelineConfig,
    *,
    out_dir: str | Path | None = None,
    frames: int = 500,
    warmup: int = 50,
    width: int = 640,
    height: int = 480,
    video_path: str | Path | None = None,
    allow_cloud: bool = False,
    dataset_version: str = "synthetic",
) -> dict[str, Any]:
    """Run the standard laptop latency protocol (50 warmup + 500 timed frames at 640x480).

    Refuses to run on Google Colab unless `allow_cloud=True` is explicitly passed.
    """
    if is_colab_runtime() and not allow_cloud:
        raise RuntimeError(
            "Benchmarking must run on the laptop, not on Google Colab "
            "(pass allow_cloud=True / --allow-cloud only for debugging)."
        )

    bench_cfg = cfg.model_copy(deep=True)
    bench_cfg.sinks = []
    bench_cfg.mode = "sync"

    frame_pool = _load_bench_frames(
        video_path=video_path, width=width, height=height, pool_size=min(32, max(8, frames))
    )

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    pipeline = Pipeline(bench_cfg)
    stage_samples: dict[str, list[float]] = {}
    cpu_samples: list[float] = []
    proc = psutil.Process()
    proc.cpu_percent(interval=None)  # prime CPU measurement

    try:
        # Warm-up frames (excluded from latency statistics)
        for i in range(max(0, warmup)):
            img = frame_pool[i % len(frame_pool)]
            frame = Frame(
                image=img, frame_id=i, timestamp=float(i), session_id="warmup", camera_id="bench"
            )
            pipeline.process_frame(frame)

        # Timed frames
        for i in range(frames):
            img = frame_pool[i % len(frame_pool)]
            frame = Frame(
                image=img, frame_id=i, timestamp=float(i), session_id="bench", camera_id="bench"
            )
            res = pipeline.process_frame(frame)
            for stage_name, val_ms in res.timings_ms.items():
                stage_samples.setdefault(stage_name, []).append(float(val_ms))
            if i % 25 == 24 or i == frames - 1:
                cpu_samples.append(float(proc.cpu_percent(interval=None)))
    finally:
        pipeline.close()

    det_info = pipeline.detector.info()
    backend_name = str(det_info.get("name") or bench_cfg.detector.type)
    weights_hash = str(det_info.get("weights_hash") or "none")

    stages_summary: dict[str, dict[str, float]] = {}
    for stage_name, vals in stage_samples.items():
        arr = np.array(vals, dtype=np.float64)
        stages_summary[stage_name] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "mean_ms": round(float(np.mean(arr)), 4),
        }

    total_stats = stages_summary.get("total", {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0})
    mean_total_ms = total_stats["mean_ms"]
    p50_total_ms = total_stats["p50_ms"]
    fps = round(1000.0 / mean_total_ms, 2) if mean_total_ms > 0.0 else 0.0
    fps_p50 = round(1000.0 / p50_total_ms, 2) if p50_total_ms > 0.0 else 0.0

    gpu_present, peak_vram_mb = _query_cuda_state()
    gpu_temp_c = _query_gpu_temp_c() if gpu_present else None
    cpu_pct = round(float(np.mean(cpu_samples)), 2) if cpu_samples else 0.0

    bench_result: dict[str, Any] = {
        "backend": backend_name,
        "resolution": [width, height],
        "warmup_frames": warmup,
        "timed_frames": frames,
        "fps": fps,
        "fps_p50": fps_p50,
        "p50_ms": total_stats["p50_ms"],
        "p95_ms": total_stats["p95_ms"],
        "mean_ms": total_stats["mean_ms"],
        "stages": stages_summary,
        "gpu_present": gpu_present,
        "peak_vram_mb": peak_vram_mb,
        "cpu_percent": cpu_pct,
        "gpu_temp_c": gpu_temp_c,
        "dropped_frames": pipeline.dropped_frames,
    }

    if out_dir is not None:
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_record = build_run_record(
            bench_cfg,
            weights_hash=weights_hash,
            dataset_version=dataset_version,
            run_kind="bench",
            extra={"backend": backend_name, "resolution": [width, height]},
        )
        write_run_record(run_dir, run_record)
        (run_dir / "bench.json").write_text(json.dumps(bench_result, indent=2), encoding="utf-8")

    return bench_result
