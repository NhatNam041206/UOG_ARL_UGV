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


from leafbot.data.cli import data_app  # noqa: E402

app.add_typer(data_app, name="data")


from leafbot.train.cli import models_app, train_app  # noqa: E402

app.add_typer(train_app, name="train")
app.add_typer(models_app, name="models")

from leafbot.freeze.cli import freeze_app  # noqa: E402

app.add_typer(freeze_app, name="freeze")


@app.command(name="eval")
def eval_cmd(
    action: Annotated[
        Literal["detect", "bench", "compare", "video", "final"],
        typer.Argument(
            help="Evaluation action: detect, bench, compare, video (tracking), or final (P9.2)."
        ),
    ],
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional pipeline YAML config path."),
    ] = None,
    detector: Annotated[
        str | None,
        typer.Option("--detector", "-d", help="Detector plugin name (e.g. classical_exg)."),
    ] = None,
    dataset: Annotated[
        Path | None,
        typer.Option("--dataset", help="Dataset root dir or COCO ground-truth JSON (detect)."),
    ] = None,
    images_dir: Annotated[
        Path | None,
        typer.Option("--images-dir", help="Images root dir for COCO file_name paths (detect)."),
    ] = None,
    split: Annotated[
        Literal["val", "train", "test"],
        typer.Option("--split", help="Dataset split to evaluate (test requires freeze flag)."),
    ] = "val",
    allow_test_freeze: Annotated[
        bool,
        typer.Option("--allow-test-freeze", help="Permit evaluating held-out test split (P9)."),
    ] = False,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Optional manifest.csv for per-tag slice metrics."),
    ] = None,
    negatives: Annotated[
        Path | None,
        typer.Option("--negatives", help="Optional directory of leaf-free negative images."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output run directory (detect/bench) or leaderboard .md."),
    ] = None,
    frames: Annotated[
        int,
        typer.Option("--frames", help="Number of timed frames for bench (default 500)."),
    ] = 500,
    warmup: Annotated[
        int,
        typer.Option("--warmup", help="Number of warm-up frames for bench (default 50)."),
    ] = 50,
    video: Annotated[
        Path | None,
        typer.Option(
            "--video",
            help="Video file (bench, video); recording dir with --source-type replay.",
        ),
    ] = None,
    allow_cloud: Annotated[
        bool,
        typer.Option("--allow-cloud", help="Allow bench on Colab for debugging only."),
    ] = False,
    metrics: Annotated[
        list[Path] | None,
        typer.Option("--metrics", help="metrics.json or run dir path(s) for compare (repeatable)."),
    ] = None,
    dataset_version: Annotated[
        str,
        typer.Option("--dataset-version", help="Dataset version label stored in run.json."),
    ] = "synthetic",
    top_n: Annotated[
        int,
        typer.Option("--top-n", help="Top-N FP and FN failure gallery overlays (detect)."),
    ] = 10,
    area_ranges_from: Annotated[
        Path | None,
        typer.Option(
            "--area-ranges-from",
            help="Optional COCO GT JSON to derive tercile small/medium/large area buckets.",
        ),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override config values as key=value (repeatable)."),
    ] = None,
    source_type: Annotated[
        Literal["video", "replay"],
        typer.Option("--source-type", help="Clip type for video: video file or replay dir."),
    ] = "video",
    freeze: Annotated[
        Path | None,
        typer.Option("--freeze", help="freeze.yaml for final (P9.2); must verify and be approved."),
    ] = None,
    dry_run_synthetic: Annotated[
        bool,
        typer.Option(
            "--dry-run-synthetic",
            help="final: run the same code on the synthetic freeze (no approval, no lock).",
        ),
    ] = False,
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="ARTIFACT_ROOT for final (default: env var)."),
    ] = None,
) -> None:
    """Run COCO evaluation, slicing, benchmarking, tracking stability, and leaderboard (P3, P6)."""
    from leafbot.eval.bench import benchmark_pipeline
    from leafbot.eval.coco_eval import evaluate_detector_on_coco
    from leafbot.eval.compare import compare_runs
    from leafbot.eval.video_eval import evaluate_video_stability

    if action == "final":
        from leafbot.eval.final import FinalRefused, run_final
        from leafbot.storage import ArtifactStore, get_artifact_root

        if freeze is None:
            typer.echo("Final error: --freeze <freeze.yaml> is required.", err=True)
            raise typer.Exit(code=2)
        try:
            store = ArtifactStore(get_artifact_root(artifact_root))
            report_path = run_final(
                freeze,
                out_root=store.root / "runs" / "eval",
                reports_dir=store.reports_dir(),
                dry_run=dry_run_synthetic,
                bench_frames=frames,
                bench_warmup=warmup,
            )
        except FinalRefused as exc:
            typer.echo(f"Final refused: {exc}", err=True)
            raise typer.Exit(code=3) from exc
        except Exception as exc:
            typer.echo(f"Final error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(f"Final report written: {report_path}")
        return

    if action == "compare":
        if not metrics:
            typer.echo("Compare error: provide at least one --metrics path.", err=True)
            raise typer.Exit(code=2)
        out_md = out if out is not None else Path("reports/leaderboard.md")
        try:
            rows = compare_runs(metrics, out_md=out_md)
        except Exception as exc:
            typer.echo(f"Compare error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(
            f"Wrote leaderboard ({len(rows)} run(s)) to {out_md} and {out_md.with_suffix('.csv')}."
        )
        return

    try:
        raw: dict[str, Any] = load_yaml(config) if config is not None else {}
        if detector is not None:
            raw["detector"] = {"type": detector}
        if set_overrides:
            raw = apply_overrides(raw, set_overrides)
        resolved = PipelineConfig.model_validate(raw)
    except Exception as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if action == "video":
        if video is None:
            typer.echo("Video eval error: --video <clip or recording dir> is required.", err=True)
            raise typer.Exit(code=2)
        out_dir = out if out is not None else Path("runs/eval/video_latest")
        try:
            metrics = evaluate_video_stability(
                resolved,
                video,
                source_type=source_type,
                out_dir=out_dir,
                dataset_version=dataset_version,
            )
        except Exception as exc:
            typer.echo(f"Eval video error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(
            f"Video eval done ({metrics['backend']}, tracker={metrics['tracker']}): "
            f"frames={metrics['num_frames']}, tracks={metrics['num_tracks']}, "
            f"id_switches_per_100_frames={metrics['id_switches_per_100_frames']:.4f}, "
            f"flicker_rate={metrics['flicker_rate']:.4f} -> {out_dir}"
        )
        return

    if action == "detect":
        if dataset is None:
            typer.echo("Detect error: --dataset is required.", err=True)
            raise typer.Exit(code=2)
        if dataset.is_file():
            coco_gt = dataset
            img_root = images_dir if images_dir is not None else dataset.parent.parent / "images"
        else:
            coco_gt = dataset / "annotations" / f"coco_{split}.json"
            img_root = images_dir if images_dir is not None else dataset / "images"
        out_dir = out if out is not None else Path("runs/eval/latest")
        try:
            result = evaluate_detector_on_coco(
                resolved,
                coco_gt,
                img_root,
                out_dir,
                split=split,
                allow_test_freeze=allow_test_freeze,
                manifest_path=manifest,
                negatives_dir=negatives,
                dataset_version=dataset_version,
                top_n_gallery=top_n,
                area_ranges_from=area_ranges_from,
            )
        except Exception as exc:
            typer.echo(f"Eval detect error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(
            f"Eval detect done ({result['backend']}): mAP@0.5={result['map_50']:.4f}, "
            f"mAP@0.5:0.95={result['map_50_95']:.4f}, P@op={result['precision_at_op']:.4f}, "
            f"R@op={result['recall_at_op']:.4f} -> {out_dir}"
        )
        return

    # action == "bench"
    try:
        bench_res = benchmark_pipeline(
            resolved,
            out_dir=out,
            frames=frames,
            warmup=warmup,
            video_path=video,
            allow_cloud=allow_cloud,
            dataset_version=dataset_version,
        )
    except Exception as exc:
        typer.echo(f"Eval bench error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Bench done ({bench_res['backend']}): FPS={bench_res['fps']:.2f}, "
        f"p50={bench_res['p50_ms']:.2f} ms, p95={bench_res['p95_ms']:.2f} ms, "
        f"gpu_present={bench_res['gpu_present']}, dropped={bench_res['dropped_frames']}"
    )


@app.command()
def export() -> None:
    """Export trained models to ONNX and laptop-local TensorRT engines (P7)."""
    typer.echo("Export commands are stubbed in P1 and will be implemented in phase P7.")


@app.command()
def web(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address (use 0.0.0.0 for LAN access)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port number."),
    ] = 8000,
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable uvicorn auto-reload (development only)."),
    ] = False,
) -> None:
    """Launch the offline FastAPI web application for inference and leaderboards (P8)."""
    import os

    import uvicorn

    if artifact_root is not None:
        os.environ["ARTIFACT_ROOT"] = str(artifact_root)

    if reload:
        uvicorn.run("leafbot.web.app:create_app", factory=True, host=host, port=port, reload=True)
    else:
        from leafbot.web.app import create_app

        web_app = create_app(artifact_root=artifact_root)
        uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
