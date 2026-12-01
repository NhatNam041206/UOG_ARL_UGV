"""`leafbot runtime` commands: real-time benchmark on a paced clip (P7.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from leafbot.core.config import PipelineConfig, load_config
from leafbot.runtime.realtime_bench import benchmark_realtime
from leafbot.testing.synth import generate_synthetic_video

runtime_app = typer.Typer(help="Edge runtime benchmarks (real-time runner, P7.3).")


@runtime_app.command("bench")
def runtime_bench_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Pipeline YAML config.")],
    clip: Annotated[
        Path | None,
        typer.Option("--clip", help="640x480 video. Default: a generated synthetic clip."),
    ] = None,
    frames: Annotated[int, typer.Option("--frames", help="Timed frames.")] = 300,
    warmup: Annotated[int, typer.Option("--warmup", help="Warm-up frames (excluded).")] = 20,
    source_fps: Annotated[
        float,
        typer.Option("--source-fps", help="Pace the clip at this rate (0 = as fast as decoded)."),
    ] = 30.0,
    out: Annotated[
        Path, typer.Option("--out", help="Run folder (run.json, runtime_bench.json).")
    ] = Path("runs/runtime_bench"),
) -> None:
    """Run the real-time pipeline on a clip and report FPS, end-to-end p50/p95 and drops."""
    cfg = load_config(config, PipelineConfig)
    out.mkdir(parents=True, exist_ok=True)
    clip_path = clip
    if clip_path is None:
        clip_path = generate_synthetic_video(
            out / "synthetic_640x480.mp4",
            num_frames=frames + warmup,
            fps=source_fps if source_fps > 0 else 30.0,
        )
    result = benchmark_realtime(
        cfg,
        clip_path,
        frames=frames,
        warmup=warmup,
        source_fps=source_fps if source_fps > 0 else None,
        out_dir=out,
    )
    typer.echo(json.dumps({k: v for k, v in result.items() if k != "detector_info"}, indent=2))
