"""Sustained CPU detector benchmark at 640x480 input resolution (Phase I1)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig, load_yaml
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.testing.synth import generate_synthetic_frame

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def read_cpu_temp_c() -> float | None:
    """Read package/CPU temperature in Celsius if exposed by the OS, else None."""
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.is_dir():
        temps: list[float] = []
        for zone in sorted(thermal_root.glob("thermal_zone*")):
            tfile = zone / "temp"
            if tfile.is_file():
                try:
                    raw = int(tfile.read_text(encoding="utf-8").strip())
                    val = raw / 1000.0 if raw > 200 else float(raw)
                    if 10.0 <= val <= 120.0:
                        temps.append(val)
                except Exception:
                    continue
        if temps:
            return round(max(temps), 1)
    return None


def read_bg_cpu_stats() -> dict[str, Any]:
    """Capture background CPU utilization and load average before starting a benchmark."""
    stats: dict[str, Any] = {"cpu_percent": None, "loadavg_1m": None}
    try:
        import psutil

        stats["cpu_percent"] = round(float(psutil.cpu_percent(interval=0.5)), 2)
    except Exception:
        pass
    if hasattr(os, "getloadavg"):
        try:
            stats["loadavg_1m"] = round(float(os.getloadavg()[0]), 3)
        except OSError:
            pass
    return stats


def build_frame_pool(
    *,
    width: int = 640,
    height: int = 480,
    count: int = 32,
    frames_dir: Path | None = None,
    seed: int = 42,
) -> list[Frame]:
    """Build a pool of `count` BGR frames resized to `(width, height)`."""
    frames: list[Frame] = []
    if frames_dir is not None and frames_dir.is_dir():
        paths = sorted(
            p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )[:count]
        for idx, p in enumerate(paths):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            resized = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(
                Frame(
                    image=resized,
                    frame_id=idx,
                    timestamp=float(idx),
                    session_id="bench_i1",
                    camera_id="bench",
                )
            )
    if not frames:
        rng = np.random.default_rng(seed)
        for idx in range(max(1, count)):
            img, _ = generate_synthetic_frame(rng, width=width, height=height, num_leaves=4)
            frames.append(
                Frame(
                    image=img,
                    frame_id=idx,
                    timestamp=float(idx),
                    session_id="bench_i1",
                    camera_id="bench",
                )
            )
    return frames


def summarize_latencies(latencies_ms: list[float], elapsed_s: float) -> dict[str, float | int]:
    """Compute throughput and percentile latency statistics."""
    if not latencies_ms or elapsed_s <= 0:
        raise ValueError("Need at least one timed frame and positive elapsed_s.")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "frames": int(arr.size),
        "elapsed_s": round(float(elapsed_s), 3),
        "fps": round(float(arr.size / elapsed_s), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_sustained_benchmark(
    detector: Any,
    frames: list[Frame],
    *,
    duration_s: float = 60.0,
    warmup_frames: int = 30,
) -> dict[str, Any]:
    """Warm up `detector`, then time continuous inference over `frames` for `duration_s`."""
    bg_start = read_bg_cpu_stats()
    temp_start = read_cpu_temp_c()

    for i in range(max(0, int(warmup_frames))):
        detector.detect([frames[i % len(frames)]])

    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    deadline = t_start + float(duration_s)
    idx = 0
    while True:
        t0 = time.perf_counter()
        detector.detect([frames[idx % len(frames)]])
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        idx += 1
        if t1 >= deadline:
            break
    elapsed_s = time.perf_counter() - t_start
    temp_end = read_cpu_temp_c()

    summary = summarize_latencies(latencies_ms, elapsed_s)
    return {
        **summary,
        "warmup_frames": int(warmup_frames),
        "target_duration_s": float(duration_s),
        "input_hw": [int(frames[0].image.shape[0]), int(frames[0].image.shape[1])],
        "bg_cpu_start": bg_start,
        "cpu_temp_start_c": temp_start,
        "cpu_temp_end_c": temp_end,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "detector_info": detector.info(),
    }


PIPELINE_STAGES: tuple[str, ...] = (
    "source",
    "preprocess",
    "roi",
    "detector",
    "postprocess",
    "tracker",
    "confidence",
    "crops",
    "sinks",
    "total",
)


def run_pipeline_sustained_benchmark(
    cfg: PipelineConfig,
    *,
    duration_s: float = 60.0,
    warmup_frames: int = 50,
) -> dict[str, Any]:
    """Run the full `Pipeline` end-to-end for `duration_s` (excluding `warmup_frames`)
    and report overall FPS/percentiles plus per-stage timing breakdown.
    """
    bg_start = read_bg_cpu_stats()
    temp_start = read_cpu_temp_c()

    pipeline = Pipeline(cfg, warmup_frames=0)
    stage_samples: dict[str, list[float]] = {k: [] for k in PIPELINE_STAGES}
    wall_latencies_ms: list[float] = []
    input_hw: list[int] | None = None

    warmed = 0
    t_start: float | None = None
    deadline: float | None = None
    t_prev = time.perf_counter()

    for result in pipeline.iter_results():
        t_now = time.perf_counter()
        if input_hw is None:
            h, w = result.frame.image.shape[:2]
            input_hw = [int(h), int(w)]
        if warmed < warmup_frames:
            warmed += 1
            t_prev = t_now
            if warmed == warmup_frames:
                t_start = t_now
                deadline = t_start + float(duration_s)
            continue
        if t_start is None:
            t_start = t_prev
            deadline = t_start + float(duration_s)

        wall_latencies_ms.append((t_now - t_prev) * 1000.0)
        t_prev = t_now
        for stage in PIPELINE_STAGES:
            stage_samples[stage].append(float(result.timings_ms.get(stage, 0.0)))

        if deadline is not None and t_now >= deadline:
            pipeline.stop()
            break

    elapsed_s = (time.perf_counter() - t_start) if t_start is not None else 0.0
    temp_end = read_cpu_temp_c()

    summary = summarize_latencies(wall_latencies_ms, elapsed_s)
    total_mean_ms = float(np.mean(stage_samples["total"])) if stage_samples["total"] else 0.0
    stage_breakdown: dict[str, dict[str, float]] = {}
    for stage in PIPELINE_STAGES:
        arr = np.asarray(stage_samples[stage], dtype=np.float64)
        mean_val = float(np.mean(arr))
        stage_breakdown[stage] = {
            "mean_ms": round(mean_val, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "pct_of_total": round(
                (mean_val / total_mean_ms * 100.0) if total_mean_ms > 0 else 0.0, 2
            ),
        }

    return {
        **summary,
        "bench_kind": "full_l1_pipeline",
        "warmup_frames": int(warmed),
        "target_duration_s": float(duration_s),
        "dropped_frames": int(pipeline.dropped_frames),
        "input_hw": input_hw or [0, 0],
        "stage_breakdown_ms": stage_breakdown,
        "bg_cpu_start": bg_start,
        "cpu_temp_start_c": temp_start,
        "cpu_temp_end_c": temp_end,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "detector_info": pipeline.detector.info(),
        "mode": cfg.mode,
        "sinks": [s.type for s in cfg.sinks],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a sustained CPU detector or full L1 pipeline benchmark at 640x480."
    )
    parser.add_argument(
        "--pipeline-config",
        type=Path,
        default=None,
        help="Path to a PipelineConfig YAML to benchmark the full L1 pipeline end-to-end.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional video path override when using --pipeline-config.",
    )
    parser.add_argument(
        "--mode",
        choices=("sync", "realtime"),
        default=None,
        help="Optional pipeline mode override when using --pipeline-config.",
    )
    parser.add_argument(
        "--jsonl-dir",
        type=Path,
        default=None,
        help="Optional JSONL sink directory override when using --pipeline-config.",
    )
    parser.add_argument("--runtime", choices=("openvino", "onnx"), default=None)
    parser.add_argument("--weights", default=None, help="Path to .xml (openvino) or .onnx (onnx).")
    parser.add_argument("--imgsz", type=int, default=None, help="Model imgsz.")
    parser.add_argument("--threads", type=int, default=6, help="CPU inference threads.")
    parser.add_argument("--precision", choices=("fp32", "fp16", "int8"), default="fp32")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--label", default="", help="Optional human label stored in JSON.")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    register_builtin_plugins()
    if args.pipeline_config is not None:
        raw = load_yaml(args.pipeline_config)
        if args.video is not None:
            raw["source"] = {
                "type": "video",
                "path": str(args.video),
                "width": args.width,
                "height": args.height,
            }
        if args.mode is not None:
            raw["mode"] = args.mode
        if args.jsonl_dir is not None:
            for sink in raw.get("sinks", []):
                if sink.get("type") == "jsonl":
                    sink["path"] = str(args.jsonl_dir)
        cfg = PipelineConfig.model_validate(raw)
        result = run_pipeline_sustained_benchmark(
            cfg,
            duration_s=args.duration_s,
            warmup_frames=args.warmup,
        )
        result["label"] = args.label or args.pipeline_config.stem
        result["pipeline_config"] = str(args.pipeline_config)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"[{result['label']}] full-L1 fps={result['fps']:.2f} "
            f"mean={result['mean_ms']:.2f}ms p50={result['p50_ms']:.2f}ms "
            f"p95={result['p95_ms']:.2f}ms frames={result['frames']}"
        )
        return 0

    if not args.runtime or not args.weights or args.imgsz is None:
        parser.error(
            "--runtime, --weights, and --imgsz are required unless --pipeline-config is set."
        )

    if args.runtime == "openvino":
        det_cfg: dict[str, Any] = {
            "type": "openvino",
            "weights": args.weights,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "device": "CPU",
            "performance_hint": "LATENCY",
            "num_threads": args.threads,
            "precision": args.precision,
        }
    else:
        det_cfg = {
            "type": "onnx",
            "weights": args.weights,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "precision": args.precision,
            "providers": ["CPUExecutionProvider"],
            "intra_op_num_threads": args.threads,
            "inter_op_num_threads": 1,
            "execution_mode": "sequential",
        }

    detector = DETECTORS.create(args.runtime, det_cfg)
    detector.load({})
    frames = build_frame_pool(
        width=args.width,
        height=args.height,
        count=32,
        frames_dir=args.frames_dir,
    )
    result = run_sustained_benchmark(
        detector,
        frames,
        duration_s=args.duration_s,
        warmup_frames=args.warmup,
    )
    result["label"] = args.label
    result["runtime"] = args.runtime
    result["precision"] = args.precision
    result["model_imgsz"] = args.imgsz
    result["num_threads"] = args.threads
    result["weights"] = args.weights

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{args.label or args.runtime}] fps={result['fps']:.2f} "
        f"mean={result['mean_ms']:.2f}ms p50={result['p50_ms']:.2f}ms "
        f"p95={result['p95_ms']:.2f}ms threads={args.threads}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
