"""CLI subcommands for training (`leafbot train ...`) and model registry (`leafbot models ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml

from leafbot.storage import ArtifactStore
from leafbot.train.queue import get_queue_status, run_queue
from leafbot.train.registry import ModelRegistry, sync_models
from leafbot.train.run_state import TrainRunConfig
from leafbot.train.train import train

train_app = typer.Typer(
    name="train",
    help="Run resumable Colab training jobs and queues with Drive checkpoint sync (P4).",
    no_args_is_help=True,
)

models_app = typer.Typer(
    name="models",
    help="Inspect and sync trained models from the artifact registry (P4.8).",
    no_args_is_help=True,
)


@train_app.command(name="run")
def train_run_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to a training run YAML config."),
    ],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    data_yaml: Annotated[
        Path | None,
        typer.Option("--data-yaml", help="Override dataset YAML path."),
    ] = None,
    resume: Annotated[
        Literal["auto", "never", "force"],
        typer.Option("--resume", help="Resume policy: auto, never, or force."),
    ] = "auto",
    stop_after_epoch: Annotated[
        int | None,
        typer.Option(
            "--stop-after-epoch", help="Optional epoch at which to stop (resume testing)."
        ),
    ] = None,
) -> None:
    """Run a single training config with atomic checkpoint sync and auto-resume."""
    try:
        raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        if data_yaml is not None:
            raw["data_yaml"] = str(data_yaml)
        run_cfg = TrainRunConfig.model_validate(raw)
        store = ArtifactStore(artifact_root)
        outcome = train(
            run_cfg,
            store=store,
            resume=resume,
            stop_after_epoch=stop_after_epoch,
        )
    except Exception as exc:
        typer.echo(f"Train run error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Run {outcome['run_id']}: status={outcome['status']}, "
        f"epoch={outcome.get('completed_epoch')}, skipped={outcome.get('skipped')}"
    )


@train_app.command(name="queue")
def train_queue_cmd(
    sweep: Annotated[
        Path,
        typer.Option("--sweep", "-s", help="Path to a sweep YAML file under configs/sweeps/."),
    ],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    dataset_version: Annotated[
        str | None,
        typer.Option("--dataset-version", help="Override dataset_version for all runs in sweep."),
    ] = None,
    data_yaml: Annotated[
        Path | None,
        typer.Option("--data-yaml", help="Override data_yaml path for all runs in sweep."),
    ] = None,
    retry_failed: Annotated[
        bool,
        typer.Option("--retry-failed", help="Retry runs previously marked failed."),
    ] = False,
    max_hours: Annotated[
        float | None,
        typer.Option("--max-hours", help="Stop starting new runs after this wall-clock budget."),
    ] = None,
    coco_val: Annotated[
        Path | None,
        typer.Option("--coco-val", help="Optional COCO val JSON for post-train P3 evaluation."),
    ] = None,
    images_dir: Annotated[
        Path | None,
        typer.Option("--images-dir", help="Images root dir corresponding to --coco-val."),
    ] = None,
    export_onnx: Annotated[
        bool,
        typer.Option("--export-onnx/--no-export-onnx", help="Export ONNX after training."),
    ] = True,
    register_model: Annotated[
        bool,
        typer.Option("--register/--no-register", help="Register finished models in registry."),
    ] = True,
) -> None:
    """Expand a sweep YAML and process runs in order (skip done, resume interrupted)."""
    try:
        store = ArtifactStore(artifact_root)
        summary = run_queue(
            sweep,
            store=store,
            dataset_version=dataset_version,
            data_yaml=str(data_yaml) if data_yaml is not None else None,
            retry_failed=retry_failed,
            max_hours=max_hours,
            coco_val_json=coco_val,
            images_root=images_dir,
            export_onnx=export_onnx,
            register_model=register_model,
        )
    except Exception as exc:
        typer.echo(f"Train queue error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Queue '{summary['sweep_name']}' done: total={summary['total_runs']}, "
        f"executed={len(summary['executed_ids'])}, skipped={len(summary['skipped_ids'])}, "
        f"time_budget_stop={summary['stopped_by_time_budget']} -> {summary['queue_file']}"
    )


@train_app.command(name="status")
def train_status_cmd(
    sweep: Annotated[
        Path,
        typer.Option("--sweep", "-s", help="Path to a sweep YAML file."),
    ],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Override ARTIFACT_ROOT directory."),
    ] = None,
    dataset_version: Annotated[
        str | None,
        typer.Option("--dataset-version", help="Override dataset_version."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON instead of a table."),
    ] = False,
) -> None:
    """Display status, epoch progress, and ETA for every run in a sweep."""
    try:
        store = ArtifactStore(artifact_root)
        rows = get_queue_status(sweep, store, dataset_version=dataset_version)
    except Exception as exc:
        typer.echo(f"Train status error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    typer.echo(f"{'RUN_ID':<28} {'STATUS':<12} {'EPOCH':<10} {'BEST_MAP50':<12} {'ETA_H':<8}")
    for row in rows:
        ep = f"{row['epoch']}/{row['total_epochs']}"
        bm = f"{row['best_val_map50']:.4f}" if row["best_val_map50"] is not None else "-"
        eta = f"{row['est_hours_left']:.2f}" if row["est_hours_left"] is not None else "-"
        typer.echo(f"{row['run_id']:<28} {row['status']:<12} {ep:<10} {bm:<12} {eta:<8}")


@models_app.command(name="list")
def models_list_cmd(
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Artifact root containing registry/models.yaml."),
    ] = None,
    only_done: Annotated[
        bool,
        typer.Option("--only-done", help="Show only models with status=done."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output."),
    ] = False,
) -> None:
    """List registered models from `registry/models.yaml`."""
    store = ArtifactStore(artifact_root)
    reg = ModelRegistry(store.registry_path())
    entries = reg.list_models(only_done=only_done)

    if as_json:
        typer.echo(json.dumps([e.model_dump(mode="json") for e in entries], indent=2))
        return

    if not entries:
        typer.echo(f"No registered models found in {reg.path}")
        return

    typer.echo(f"{'ID':<32} {'FAMILY':<12} {'IMGSZ':<6} {'STATUS':<8} {'DATASET':<14} {'MAP50':<8}")
    for e in entries:
        m50 = e.val_metrics.get("map_50", e.val_metrics.get("train_best_map50"))
        m50_s = f"{float(m50):.4f}" if m50 is not None else "-"
        typer.echo(
            f"{e.id:<32} {e.family:<12} {e.imgsz:<6} "
            f"{e.status:<8} {e.dataset_version:<14} {m50_s:<8}"
        )


@models_app.command(name="sync")
def models_sync_cmd(
    to: Annotated[
        Path,
        typer.Option("--to", help="Destination laptop folder to copy registry and weights into."),
    ],
    source_root: Annotated[
        Path | None,
        typer.Option("--from", help="Source ARTIFACT_ROOT (defaults to env ARTIFACT_ROOT)."),
    ] = None,
    model_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--model", "-m", help="Specific model ID(s) to sync (repeatable; default all)."
        ),
    ] = None,
) -> None:
    """Sync only `registry/models.yaml` and chosen model weights/ONNX/calibrators to `--to`."""
    try:
        src_store = ArtifactStore(source_root)
        synced = sync_models(src_store, to, model_ids=model_ids)
    except Exception as exc:
        typer.echo(f"Models sync error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Synced {len(synced)} model(s) from {src_store.root} -> {to}")
