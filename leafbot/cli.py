"""Command-line interface for the Leafbot vision pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from leafbot.core.config import (
    PipelineConfig,
    apply_overrides,
    config_hash,
    load_yaml,
)
from leafbot.core.pipeline import Pipeline
from leafbot.testing.smoke import run_smoke

app = typer.Typer(
    name="leafbot",
    help="Leafbot leaf detection pipeline CLI.",
    no_args_is_help=True,
)


def parse_source_spec(spec: str) -> dict[str, Any]:
    """Parse a shorthand `--source <type>:<arg>` specification into a source config dict."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid --source value {spec!r}: expected '<type>:<path_or_device>' "
            "(e.g. 'video:clip.mp4', 'image:leaf.jpg', 'folder:frames/', 'camera:0', "
            "'replay:recordings/s01')."
        )
    src_type, raw_arg = spec.split(":", 1)
    src_type = src_type.strip()
    raw_arg = raw_arg.strip()
    if not src_type or not raw_arg:
        raise ValueError(f"Invalid --source value {spec!r}: type and target must not be empty.")

    if src_type == "camera":
        device: int | str = int(raw_arg) if raw_arg.isdigit() else raw_arg
        return {"type": "camera", "device": device}
    return {"type": src_type, "path": raw_arg}


@app.command()
def run(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to a pipeline YAML config file."),
    ] = None,
    source: Annotated[
        str | None,
        typer.Option(
            "--source",
            "-s",
            help="Source shorthand '<type>:<target>' (image, folder, video, camera, replay).",
        ),
    ] = None,
    detector: Annotated[
        str | None,
        typer.Option("--detector", "-d", help="Detector plugin name override (e.g. dummy)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output directory for JSONL and overlay MP4."),
    ] = None,
    mode: Annotated[
        Literal["sync", "realtime"] | None,
        typer.Option("--mode", help="Pipeline execution mode (sync or realtime)."),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", help="Maximum number of frames to process."),
    ] = None,
    show: Annotated[
        bool,
        typer.Option("--show", help="Display live OpenCV overlay window."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate config and print its hash without running."),
    ] = False,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override config values as key=value (repeatable)."),
    ] = None,
) -> None:
    """Run the perception pipeline on an image, folder, video, replay, or camera."""
    try:
        raw: dict[str, Any] = load_yaml(config) if config is not None else {}
        if source is not None:
            raw["source"] = parse_source_spec(source)
        if detector is not None:
            raw["detector"] = {"type": detector}
        if mode is not None:
            raw["mode"] = mode

        if out is not None:
            out_str = str(out)
            raw["sinks"] = [
                {"type": "jsonl", "path": out_str},
                {"type": "video_writer", "path": out_str},
            ]
        elif config is None and "sinks" not in raw:
            default_out = "runs/latest"
            raw["sinks"] = [
                {"type": "jsonl", "path": default_out},
                {"type": "video_writer", "path": default_out},
            ]

        if show:
            sinks_list = list(raw.get("sinks", []))
            sinks_list.append({"type": "overlay", "show": True})
            raw["sinks"] = sinks_list

        if set_overrides:
            raw = apply_overrides(raw, set_overrides)

        resolved = PipelineConfig.model_validate(raw)
    except Exception as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(f"Resolved config hash: {config_hash(resolved)}")
    if dry_run:
        return

    try:
        pipeline = Pipeline(resolved)
        results = pipeline.run(max_frames=max_frames)
    except Exception as exc:
        typer.echo(f"Pipeline error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Processed {len(results)} frame(s) "
        f"(mode={resolved.mode}, dropped={pipeline.dropped_frames}, "
        f"detector={resolved.detector.type})."
    )


@app.command()
def smoke(
    level: Annotated[
        Literal["cpu", "colab"],
        typer.Option("--level", help="Smoke test level: cpu (local) or colab (GPU + Drive)."),
    ] = "cpu",
) -> None:
    """Run the synthetic end-to-end smoke test (no real data needed)."""
    try:
        steps = run_smoke(level=level)
    except Exception as exc:
        typer.echo(f"Smoke test FAILED ({level}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for step in steps:
        status = "PASS" if step.passed else "FAIL"
        typer.echo(f"[{status}] {step.name}: {step.detail}")
    typer.echo(f"Smoke test ({level}) passed: {len(steps)}/{len(steps)} checks.")


@app.command()
def data() -> None:
    """Download, convert, inspect, split, and export datasets (P2)."""
    typer.echo("Data tooling is stubbed in P1 and will be implemented in phase P2.")


@app.command()
def train() -> None:
    """Run resumable Colab training queues and manage checkpoints (P4)."""
    typer.echo("Training commands are stubbed in P1 and will be implemented in phase P4.")


@app.command(name="eval")
def eval_cmd() -> None:
    """Run COCO evaluation, slicing, benchmarking, and leaderboard comparison (P3)."""
    typer.echo("Evaluation commands are stubbed in P1 and will be implemented in phase P3.")


@app.command()
def export() -> None:
    """Export trained models to ONNX and laptop-local TensorRT engines (P7)."""
    typer.echo("Export commands are stubbed in P1 and will be implemented in phase P7.")


@app.command()
def web() -> None:
    """Launch the offline FastAPI web application for inference and leaderboards (P8)."""
    typer.echo("Web application is stubbed in P1 and will be implemented in phase P8.")


if __name__ == "__main__":
    app()
