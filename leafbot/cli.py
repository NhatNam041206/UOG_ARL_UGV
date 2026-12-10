"""Command-line interface for the Leafbot vision pipeline."""

from __future__ import annotations

import logging
import sys
import time
import traceback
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
from leafbot.core.run_logging import (
    PERIODIC_LOG_INTERVAL_S,
    RunLogContext,
    RunMetricsTracker,
    RunProgress,
    probe_source_info,
    relative_path_label,
    write_run_summary,
)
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


def _resolve_run_out_dir(out: Path | None, cfg: PipelineConfig) -> Path:
    """Resolve the directory for `run.log` and `run_summary.json`."""
    if out is not None:
        return out
    for sink in cfg.sinks:
        raw_path = getattr(sink, "path", None)
        if raw_path:
            p = Path(str(raw_path))
            return p.parent if p.suffix.lower() in {".jsonl", ".mp4", ".avi"} else p
    return Path("runs/latest")


def _collect_sink_outputs(pipeline: Pipeline | None) -> list[str]:
    if pipeline is None:
        return []
    paths: list[str] = []
    for sink in pipeline.sinks:
        out_p = getattr(sink, "output_path", None)
        if out_p is not None:
            paths.append(relative_path_label(out_p) or str(out_p))
    return paths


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
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bar/counter on stderr."),
    ] = True,
    log_level: Annotated[
        Literal["DEBUG", "INFO", "WARNING", "ERROR"],
        typer.Option("--log-level", help="Console stage log level."),
    ] = "INFO",
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress console stage logs below ERROR."),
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

    cfg_hash = config_hash(resolved)
    typer.echo(f"Resolved config hash: {cfg_hash}")
    if dry_run:
        return

    run_out_dir = _resolve_run_out_dir(out, resolved)
    log_path = run_out_dir / "run.log"
    summary_path = run_out_dir / "run_summary.json"
    console_lvl = logging.ERROR if quiet else getattr(logging, log_level.upper(), logging.INFO)

    bar = RunProgress(total=None, enabled=progress, level=resolved.level, stream=sys.stderr)
    tracker = RunMetricsTracker(
        command_line=list(sys.argv),
        config_path=relative_path_label(config) if config is not None else None,
        config_hash_val=cfg_hash,
        level=resolved.level,
        mode=resolved.mode,
    )
    tracker.outputs = {
        "out_dir": relative_path_label(run_out_dir) or str(run_out_dir),
        "run_log": relative_path_label(log_path) or str(log_path),
        "run_summary": relative_path_label(summary_path) or str(summary_path),
        "sinks": [],
    }

    pipeline: Pipeline | None = None
    phase = "load"
    status = "ok"
    exit_code = 0
    err_msg: str | None = None

    with RunLogContext(console_level=console_lvl, log_file=log_path, progress=bar):
        logger = logging.getLogger("leafbot.cli")
        sink_names = ",".join(s.type for s in resolved.sinks) or "none"
        stage_desc = (
            f"source={resolved.source.type} preprocess={resolved.preprocess.method} "
            f"roi={resolved.roi.type} detector={resolved.detector.type} "
            f"tracker={resolved.tracker.type if resolved.tracker.enabled else 'off'} "
            f"guard={resolved.guard.type if resolved.guard.enabled else 'off'}"
        )
        if resolved.level != "L1":
            stage_desc += (
                f" classifier={resolved.classifier.type} "
                f"segmenter={resolved.segmenter.type} health={resolved.health.type}"
            )
        logger.info(
            "Config loaded: path=%s hash=%s level=%s mode=%s stages=[%s] sinks=[%s]",
            tracker.config_path or "<defaults>",
            cfg_hash[:12],
            resolved.level,
            resolved.mode,
            stage_desc,
            sink_names,
        )

        try:
            pipeline = Pipeline(resolved)
            tracker.stages_info = dict(pipeline.stage_load_info)
            tracker.outputs["sinks"] = _collect_sink_outputs(pipeline)

            src_info = probe_source_info(pipeline.source, max_frames=max_frames)
            tracker.source_info = src_info
            expected = src_info.get("expected_frames")
            bar.total = expected if (isinstance(expected, int) and expected > 0) else None
            bar.start_time = time.monotonic()

            src_target = (
                relative_path_label(src_info.get("path"))
                if src_info.get("path") is not None
                else src_info.get("device")
            )
            res_str = (
                f"{src_info.get('width')}x{src_info.get('height')}"
                if src_info.get("width") and src_info.get("height")
                else "unknown"
            )
            logger.info(
                "Source opened: type=%s target=%s resolution=%s fps=%s frame_count=%s",
                src_info.get("type"),
                src_target,
                res_str,
                src_info.get("fps") if src_info.get("fps") is not None else "unknown",
                src_info.get("frame_count")
                if src_info.get("frame_count") is not None
                else "unknown",
            )
            logger.info(
                "Run started: mode=%s max_frames=%s expected_frames=%s",
                resolved.mode,
                max_frames if max_frames is not None else "unlimited",
                expected if expected is not None else "unknown",
            )

            phase = "run"
            last_periodic_t = time.monotonic()
            for result in pipeline.iter_results(max_frames=max_frames):
                tracker.record_frame(result)
                bar.update(result)
                now = time.monotonic()
                if (now - last_periodic_t) >= PERIODIC_LOG_INTERVAL_S:
                    elapsed = max(1e-6, now - tracker.start_mono)
                    fps_now = tracker.frames_processed / elapsed
                    means = tracker.mean_timings_ms()
                    means_str = " ".join(f"{k}={v:.1f}ms" for k, v in means.items())
                    logger.info(
                        "Periodic summary: frames=%d fps=%.1f dropped=%d stages=[%s]",
                        tracker.frames_processed,
                        fps_now,
                        pipeline.dropped_frames,
                        means_str,
                    )
                    last_periodic_t = now
        except KeyboardInterrupt:
            status = "interrupted"
            exit_code = 130
            if pipeline is not None:
                pipeline.stop()
                pipeline.close()
            logger.warning("Run interrupted by user (KeyboardInterrupt).")
        except Exception as exc:
            status = "failed"
            exit_code = 1
            err_msg = str(exc)
            tracker.record_exception(exc, phase=phase)
            logger.error("Run failed during %s: %s", phase, exc)
            logger.debug("Exception traceback:\n%s", traceback.format_exc())
        finally:
            bar.finish()
            dropped = pipeline.dropped_frames if pipeline is not None else 0
            read_fails = (
                int(getattr(pipeline.source, "read_failures", 0)) if pipeline is not None else 0
            )
            summary = tracker.finalize_summary(
                status=status,
                dropped_frames=dropped,
                frame_read_failures=read_fails,
            )
            write_run_summary(summary_path, summary)
            logger.info(
                "Run finished: status=%s frames=%d dropped=%d wall=%.2fs fps=%.1f problems=%d",
                status,
                summary["frames_processed"],
                summary["dropped_frames"],
                summary["wall_seconds"],
                summary["avg_fps"],
                len(summary["problems"]),
            )
            all_outs = [
                *tracker.outputs.get("sinks", []),
                tracker.outputs["run_log"],
                tracker.outputs["run_summary"],
            ]
            logger.info("Output files: %s", ", ".join(all_outs))

    if status == "failed":
        typer.echo(f"Pipeline error: {err_msg}", err=True)
        raise typer.Exit(code=exit_code)
    if status == "interrupted":
        typer.echo("Run interrupted.", err=True)
        raise typer.Exit(code=exit_code)

    typer.echo(
        f"Processed {tracker.frames_processed} frame(s) "
        f"(mode={resolved.mode}, dropped={dropped}, "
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


from leafbot.export.cli import export_app  # noqa: E402

app.add_typer(export_app, name="export")


from leafbot.runtime.cli import runtime_app  # noqa: E402

app.add_typer(runtime_app, name="runtime")

from leafbot.runs_cli import runs_app  # noqa: E402

app.add_typer(runs_app, name="runs")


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
