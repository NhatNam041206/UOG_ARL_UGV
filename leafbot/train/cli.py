"""CLI subcommands for training (`leafbot train ...`) and model registry (`leafbot models ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml

from leafbot.storage import ArtifactStore
from leafbot.train.colab_gate import enforce_training_gate
from leafbot.train.drive_jobs import (
    DriveJobRunner,
    clear_control_signal,
    write_control_signal,
)
from leafbot.train.local_driver import LocalTrainConfig, run_local_pipeline
from leafbot.train.queue import get_queue_status, run_queue
from leafbot.train.registry import ModelRegistry, sync_models
from leafbot.train.run_state import DEFAULT_HEARTBEAT_INTERVAL_SECONDS, TrainRunConfig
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
        store = ArtifactStore(artifact_root)
        enforce_training_gate(store.root)
        raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        if data_yaml is not None:
            raw["data_yaml"] = str(data_yaml)
        run_cfg = TrainRunConfig.model_validate(raw)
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
        enforce_training_gate(store.root)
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


@train_app.command(name="local")
def train_local_cmd(
    sweep: Annotated[
        Path,
        typer.Option("--sweep", "-s", help="Path to a sweep YAML file under configs/sweeps/."),
    ],
    artifact_root: Annotated[
        Path,
        typer.Option(
            "--artifact-root",
            help="Local ARTIFACT_ROOT on fast storage (e.g. ~/leafbot-run/artifacts on WSL ext4).",
        ),
    ],
    dataset_version: Annotated[
        str,
        typer.Option("--dataset-version", help="Prepared training dataset version name."),
    ] = "wsl_v1",
    local_data_root: Annotated[
        Path | None,
        typer.Option("--local-data-root", help="Optional local staging directory for dataset."),
    ] = None,
    zips_dir: Annotated[
        Path | None,
        typer.Option("--zips-dir", help="Read-only folder of <dataset>.zip archives."),
    ] = None,
    cards_dir: Annotated[
        Path | None,
        typer.Option("--cards-dir", help="Dataset cards directory (default: repo datasets/)."),
    ] = None,
    batch: Annotated[
        str | None,
        typer.Option("--batch", help="Override batch size (integer or 'auto')."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", help="Override dataloader workers (<=4 recommended on WSL)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override training device (e.g. '0', 'cpu', 'auto')."),
    ] = None,
    max_hours: Annotated[
        float | None,
        typer.Option("--max-hours", help="Stop starting new runs after this wall-clock budget."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for splits and EDA sampling."),
    ] = 42,
    heartbeat_seconds: Annotated[
        float,
        typer.Option("--heartbeat-seconds", help="Heartbeat interval in seconds."),
    ] = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    run_eda: Annotated[
        bool,
        typer.Option("--eda/--no-eda", help="Run EDA and EDA_SUMMARY when extracting zips."),
    ] = True,
    export_onnx: Annotated[
        bool,
        typer.Option("--export-onnx/--no-export-onnx", help="Export ONNX after training."),
    ] = True,
    register_model: Annotated[
        bool,
        typer.Option("--register/--no-register", help="Register finished models in registry."),
    ] = True,
    retry_failed: Annotated[
        bool,
        typer.Option("--retry-failed", help="Retry runs previously marked failed."),
    ] = False,
    skip_data_prep: Annotated[
        bool,
        typer.Option("--skip-data-prep", help="Reuse existing prepared dataset if present."),
    ] = False,
    checkpoint_sync_dir: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint-sync-dir",
            help="Optional second local folder for atomic checkpoint mirror.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the full summary as JSON."),
    ] = False,
) -> None:
    """Run the Drive-free local training pipeline (data prep, resumable queue, val eval, export)."""
    parsed_batch: int | Literal["auto"] | None = None
    if batch is not None:
        if batch == "auto":
            parsed_batch = "auto"
        else:
            try:
                parsed_batch = int(batch)
            except ValueError as exc:
                typer.echo(f"Invalid --batch value {batch!r}: expected int or 'auto'.", err=True)
                raise typer.Exit(code=2) from exc

    try:
        cfg = LocalTrainConfig(
            sweep_path=sweep,
            artifact_root=artifact_root,
            dataset_version=dataset_version,
            local_data_root=local_data_root,
            zips_dir=zips_dir,
            cards_dir=cards_dir,
            seed=seed,
            max_hours=max_hours,
            batch=parsed_batch,
            workers=workers,
            device=device,
            heartbeat_interval_s=heartbeat_seconds,
            run_eda=run_eda,
            export_onnx=export_onnx,
            register_model=register_model,
            retry_failed=retry_failed,
            skip_data_prep=skip_data_prep,
            checkpoint_sync_dir=checkpoint_sync_dir,
        )
        summary = run_local_pipeline(cfg)
    except Exception as exc:
        typer.echo(f"Local train error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(summary, indent=2, default=str))
        return

    q = summary["queue"]
    typer.echo(
        f"Local train '{q['sweep_name']}' done: total={q['total_runs']}, "
        f"executed={len(q['executed_ids'])}, skipped={len(q['skipped_ids'])}, "
        f"evaluated={len(summary['evaluated'])}, leaderboard={summary['leaderboard_md']}"
    )


@train_app.command(name="worker")
def train_worker_cmd(
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Drive ARTIFACT_ROOT directory."),
    ] = None,
    poll_seconds: Annotated[
        float,
        typer.Option("--poll-seconds", help="Seconds to wait between Drive job polls."),
    ] = 30.0,
    once: Annotated[
        bool,
        typer.Option("--once", help="Run a single poll/claim cycle and exit."),
    ] = False,
    max_jobs: Annotated[
        int | None,
        typer.Option("--max-jobs", help="Optional maximum number of jobs to process."),
    ] = None,
    stop_when_idle: Annotated[
        bool,
        typer.Option("--stop-when-idle", help="Exit once pending queue is empty."),
    ] = False,
) -> None:
    """Poll `<DRIVE>/leafbot/jobs/pending/*.json`, run claimed sweeps, and honor PAUSE/STOP."""
    try:
        store = ArtifactStore(artifact_root)
        enforce_training_gate(store.root)
        runner = DriveJobRunner(store.root, poll_interval_s=poll_seconds)
        if once:
            ev = runner.run_once()
            typer.echo(json.dumps(ev, indent=2, default=str))
            return
        events = runner.run_loop(max_jobs=max_jobs, stop_when_idle=stop_when_idle)
        typer.echo(json.dumps({"events": events}, indent=2, default=str))
    except Exception as exc:
        typer.echo(f"Train worker error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@train_app.command(name="control")
def train_control_cmd(
    signal: Annotated[
        Literal["PAUSE", "STOP"],
        typer.Option("--signal", help="Control signal file under <artifact_root>/control/."),
    ],
    artifact_root: Annotated[
        Path | None,
        typer.Option("--artifact-root", help="Drive ARTIFACT_ROOT directory."),
    ] = None,
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Remove the control file instead of creating it."),
    ] = False,
    note: Annotated[
        str,
        typer.Option("--note", help="Optional human note written inside the control file."),
    ] = "",
) -> None:
    """Create or clear `<DRIVE>/leafbot/control/PAUSE` or `STOP`."""
    try:
        store = ArtifactStore(artifact_root)
        if clear:
            removed = clear_control_signal(store.root, signal)
            typer.echo(f"Control {signal}: {'removed' if removed else 'not present'}")
        else:
            path = write_control_signal(store.root, signal, note=note)
            typer.echo(f"Control {signal} written: {path}")
    except Exception as exc:
        typer.echo(f"Train control error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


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
