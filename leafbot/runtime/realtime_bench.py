"""Real-time benchmark (P7.3): the core realtime pipeline on a clip paced like a camera.

Why a separate module: `leafbot/core/**` is not edited here. The core already provides the
threaded capture, the size-1 queue and the dropped-frame count (`Pipeline(mode="realtime")`). This
module adds what the existing `eval bench` lacks: it runs the realtime path (not the sync loop),
paces frames at a fixed source rate, and measures the end-to-end latency per frame as
(result arrival time) minus (frame capture time), so queue wait is included.

Measured numbers are reported as they are. Nothing is scaled or estimated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.export.trt_build import engine_version_info


class PacedVideoSource:
    """Frame source that replays a video file at `fps` and records each frame's capture time.

    With `fps=None` frames are released as fast as they decode. Capture times are monotonic
    (`time.perf_counter`) and keyed by `frame_id`.
    """

    name = "paced_video"

    def __init__(self, path: str | Path, *, fps: float | None, max_frames: int | None) -> None:
        if fps is not None and fps <= 0:
            raise ValueError("fps must be positive or None")
        self.path = Path(path)
        self.fps = fps
        self.max_frames = max_frames
        self.capture_times: dict[int, float] = {}
        self.start_time: float | None = None

    def __iter__(self):  # type: ignore[no-untyped-def]
        if not self.path.is_file():
            raise FileNotFoundError(f"Clip not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open clip: {self.path}")
        start = time.perf_counter()
        self.start_time = start
        period = (1.0 / self.fps) if self.fps else 0.0
        frame_id = 0
        try:
            while self.max_frames is None or frame_id < self.max_frames:
                ok, image = cap.read()
                if not ok or image is None:
                    break
                if self.fps:
                    # Frame k is released no earlier than start + k * period (camera-like pacing).
                    wait = start + frame_id * period - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                now = time.perf_counter()
                self.capture_times[frame_id] = now
                yield Frame(
                    image=image,
                    frame_id=frame_id,
                    timestamp=frame_id * period if self.fps else float(frame_id),
                    session_id="bench",
                    camera_id="bench",
                )
                frame_id += 1
        finally:
            cap.release()

    def close(self) -> None:
        """Nothing to release: the capture handle is closed when iteration ends."""


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 3)


def benchmark_realtime(
    cfg: PipelineConfig,
    clip: str | Path,
    *,
    frames: int = 300,
    warmup: int = 20,
    source_fps: float | None = 30.0,
    out_dir: str | Path | None = None,
    dataset_version: str = "synthetic",
) -> dict[str, Any]:
    """Run `cfg` in realtime mode on `clip` and report FPS, end-to-end latency and drops.

    - `fps`: results per second over the timed window (first timed result to last).
    - `e2e_p50_ms`, `e2e_p95_ms`: per frame, from capture (source yield) to result arrival.
    - `process_p50_ms`, `process_p95_ms`: per frame, the pipeline's own `timings_ms["total"]`.
    - `dropped_frames`: frames the size-1 queue discarded because the pipeline was busy.
    The first `warmup` results are excluded from every statistic.
    """
    if frames < 2:
        raise ValueError("frames must be >= 2")
    bench_cfg = cfg.model_copy(deep=True)
    bench_cfg.mode = "realtime"
    bench_cfg.sinks = []

    total = frames + warmup
    pipeline = Pipeline(bench_cfg)
    # Prime detector session/CUDA kernels before starting paced capture so cold-start latency
    # does not consume a short paced clip.
    pipeline.detector.warmup(1)
    # The configured source (a camera by default) is replaced before any frame is read.
    source = PacedVideoSource(clip, fps=source_fps, max_frames=total)
    pipeline.source = source

    proc = psutil.Process()
    proc.cpu_percent(interval=None)

    arrivals: list[float] = []
    e2e_ms: list[float] = []
    process_ms: list[float] = []
    seen = 0
    for result in pipeline.iter_results(max_frames=total):
        arrived = time.perf_counter()
        seen += 1
        if seen <= warmup:
            continue
        capture = source.capture_times.get(result.frame.frame_id)
        if capture is not None:
            e2e_ms.append((arrived - capture) * 1000.0)
        # The core's "total" includes the source wait (`source`), which is the paced sleep here.
        # Processing time is reported without it.
        total = float(result.timings_ms.get("total", 0.0))
        source_wait = float(result.timings_ms.get("source", 0.0))
        process_ms.append(max(0.0, total - source_wait))
        arrivals.append(arrived)

    if len(arrivals) < 2:
        raise RuntimeError(f"Only {len(arrivals)} timed results; increase frames or the clip.")
    wall_s = arrivals[-1] - arrivals[0]
    fps = (len(arrivals) - 1) / wall_s if wall_s > 0 else 0.0

    detector_info = pipeline.detector.info()
    result: dict[str, Any] = {
        "mode": "realtime",
        "backend": pipeline.detector.name,
        "clip": str(clip),
        "source_fps": source_fps,
        "captured_frames": len(source.capture_times),
        "results_total": seen,
        "timed_results": len(arrivals),
        "warmup_results": min(warmup, seen),
        "dropped_frames": int(pipeline.dropped_frames),
        "fps": round(fps, 3),
        "e2e_p50_ms": _percentile(e2e_ms, 50),
        "e2e_p95_ms": _percentile(e2e_ms, 95),
        "process_p50_ms": _percentile(process_ms, 50),
        "process_p95_ms": _percentile(process_ms, 95),
        "cpu_percent": round(float(proc.cpu_percent(interval=None)), 2),
        "power_note": "not recorded automatically; see docs/DEPLOY_EDGE.md (power plan)",
        "detector_info": detector_info,
        "engine_versions": engine_version_info(),
    }

    if out_dir is not None:
        run_dir = Path(out_dir)
        record = build_run_record(
            bench_cfg,
            weights_hash=str(detector_info.get("weights_hash") or "none"),
            dataset_version=dataset_version,
            run_kind="runtime_realtime_bench",
            extra={"realtime_bench": result, "engine": result["engine_versions"]},
        )
        write_run_record(run_dir, record)
        (run_dir / "runtime_bench.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result
