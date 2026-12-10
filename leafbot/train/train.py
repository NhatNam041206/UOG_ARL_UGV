"""Unified `train(run_cfg, resume="auto")` entrypoint and pluggable trainer registry (P4.4)."""

from __future__ import annotations

import csv
import inspect
import time
from collections.abc import Callable
from typing import Any, Literal

from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.storage import ArtifactStore, atomic_write_bytes, atomic_write_text
from leafbot.train.checkpoint_sync import CheckpointSyncer, deduplicate_results_csv
from leafbot.train.colab_gate import enforce_training_gate
from leafbot.train.drive_jobs import read_control_signal
from leafbot.train.mmdet_train import train_mmdet
from leafbot.train.rfdetr_train import train_rfdetr
from leafbot.train.run_state import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    HeartbeatThread,
    RunStateStore,
    TrainRunConfig,
    compute_run_id,
)
from leafbot.train.ultralytics_train import train_ultralytics

StopHook = Callable[[], str | bool | None]

TrainerFn = Callable[..., dict[str, Any]]

TRAINERS: dict[str, TrainerFn] = {}


def register_trainer(family: str) -> Callable[[TrainerFn], TrainerFn]:
    """Register a training backend function under `family`."""

    def wrap(fn: TrainerFn) -> TrainerFn:
        TRAINERS[family] = fn
        return fn

    return wrap


register_trainer("ultralytics")(train_ultralytics)
register_trainer("rfdetr")(train_rfdetr)
register_trainer("mmdet")(train_mmdet)


@register_trainer("dummy")
def train_dummy(
    run_cfg: TrainRunConfig,
    *,
    run_id: str,
    store: ArtifactStore,
    state_store: RunStateStore,
    syncer: CheckpointSyncer,
    resume: str = "auto",
    stop_after_epoch: int | None = None,
    should_stop: StopHook | None = None,
) -> dict[str, Any]:
    """Deterministic zero-dependency dummy trainer for queue, resume, and docs verification."""
    _ = (store, state_store)
    start_epoch = 1
    resume_source = "none"
    if resume in ("auto", "force"):
        ckpt, resume_source = syncer.find_resumable_checkpoint(
            validator=lambda p: p.is_file() and p.read_bytes().startswith(b"DUMMY_CKPT:")
        )
        if ckpt is not None:
            payload = ckpt.read_bytes().decode("utf-8")
            start_epoch = int(payload.split(":", 1)[1]) + 1
        elif resume == "force":
            raise FileNotFoundError(f"No valid dummy checkpoint found for {run_id}")

    t0 = time.perf_counter()
    interrupted_early = False
    stop_reason: str | None = None
    completed = start_epoch - 1
    best_map = 0.0

    # Preserve prior CSV rows on resume
    rows: list[list[str]] = []
    if syncer.results_csv.is_file():
        with syncer.results_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = list(csv.reader(fh))
            if len(reader) > 1:
                rows = reader[1:]

    local_dir = syncer.run_dir / "_dummy_local"
    local_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, int(run_cfg.epochs) + 1):
        completed = epoch
        val_map = round(min(0.95, 0.5 + 0.1 * epoch), 4)
        best_map = max(best_map, val_map)

        local_last = local_dir / "last.pt"
        local_best = local_dir / "best.pt"
        local_csv = local_dir / "results.csv"

        atomic_write_bytes(local_last, f"DUMMY_CKPT:{epoch}".encode())
        atomic_write_bytes(local_best, f"DUMMY_CKPT:{epoch}".encode())
        rows.append([str(epoch), f"{val_map:.4f}", "0.01"])
        csv_text = "epoch,metrics/mAP50(B),minutes_per_epoch\n" + "\n".join(
            ",".join(r) for r in rows
        )
        atomic_write_text(local_csv, csv_text + "\n")

        syncer.sync_epoch(
            epoch,
            local_last=local_last,
            local_best=local_best,
            local_results_csv=local_csv,
            best_val_map50=best_map,
            minutes_per_epoch=0.01,
        )

        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            interrupted_early = True
            stop_reason = f"stop_after_epoch:{stop_after_epoch}"
            break

        if should_stop is not None:
            sig = should_stop()
            if sig:
                interrupted_early = True
                stop_reason = sig if isinstance(sig, str) else "stop_hook"
                break

    deduplicate_results_csv(syncer.results_csv)
    for p in local_dir.glob("*"):
        p.unlink(missing_ok=True)
    local_dir.rmdir()

    return {
        "run_id": run_id,
        "resumed": start_epoch > 1,
        "resume_source": resume_source,
        "resumed_from_epoch": start_epoch - 1,
        "completed_epoch": completed,
        "interrupted_early": interrupted_early,
        "stop_reason": stop_reason,
        "best_val_map50": best_map,
        "train_time_s": round(time.perf_counter() - t0, 3),
        "device": "cpu",
        "batch": 1,
    }


def _compose_stop_hook(
    artifact_store: ArtifactStore,
    should_stop: StopHook | None,
    *,
    check_control_files: bool,
) -> StopHook:
    def _check() -> str | bool | None:
        if check_control_files:
            ctrl = read_control_signal(artifact_store.root)
            if ctrl is not None:
                return ctrl
        if should_stop is not None:
            return should_stop()
        return None

    return _check


def train(
    run_cfg: TrainRunConfig,
    *,
    store: ArtifactStore | None = None,
    resume: Literal["auto", "never", "force"] = "auto",
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    stop_after_epoch: int | None = None,
    should_stop: StopHook | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    check_control_files: bool = True,
) -> dict[str, Any]:
    """Unified training wrapper dispatching by `run_cfg.family` with atomic Drive sync & resume."""
    if run_cfg.family not in TRAINERS:
        available = ", ".join(sorted(TRAINERS))
        raise KeyError(
            f"Unknown training family '{run_cfg.family}'. Available families: {available}"
        )

    artifact_store = store if store is not None else ArtifactStore()
    enforce_training_gate(artifact_store.root)

    run_id = compute_run_id(run_cfg)
    run_dir = artifact_store.train_run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    state_store = RunStateStore(run_dir, run_id=run_id, total_epochs=run_cfg.epochs)
    current = state_store.read()
    if current.status == "done" and resume == "auto":
        return {
            "run_id": run_id,
            "status": "done",
            "skipped": True,
            "completed_epoch": current.epoch,
            "best_val_map50": current.best_val_map50,
            "run_dir": str(run_dir),
        }

    stop_hook = _compose_stop_hook(
        artifact_store, should_stop, check_control_files=check_control_files
    )
    pre_stop = stop_hook()
    if pre_stop:
        reason = pre_stop if isinstance(pre_stop, str) else "stop_hook"
        if current.status == "pending":
            state_store.transition("running", total_epochs=run_cfg.epochs)
        interrupted_state = state_store.transition(
            "interrupted",
            epoch=current.epoch,
            best_val_map50=current.best_val_map50,
            stop_reason=reason,
        )
        return {
            "run_id": run_id,
            "status": interrupted_state.status,
            "skipped": False,
            "interrupted_early": True,
            "stop_reason": reason,
            "completed_epoch": interrupted_state.epoch,
            "best_val_map50": interrupted_state.best_val_map50,
            "run_dir": str(run_dir),
        }

    # Write provenance run.json before training begins
    run_record = build_run_record(
        run_cfg,
        weights_hash=str(run_cfg.pretrained or "none"),
        dataset_version=run_cfg.dataset_version,
        run_kind="train",
        extra={
            "run_id": run_id,
            "family": run_cfg.family,
            "model": run_cfg.model,
            "size": run_cfg.size,
            "imgsz": run_cfg.imgsz,
            "epochs": run_cfg.epochs,
            "seed": run_cfg.seed,
        },
    )
    write_run_record(run_dir, run_record)

    syncer = CheckpointSyncer(
        artifact_store,
        run_id,
        state_store,
        snapshot_every=run_cfg.snapshot_every,
        keep_snapshots=run_cfg.keep_snapshots,
    )

    state_store.transition("running", total_epochs=run_cfg.epochs)
    trainer_fn = TRAINERS[run_cfg.family]
    trainer_kwargs: dict[str, Any] = {
        "run_id": run_id,
        "store": artifact_store,
        "state_store": state_store,
        "syncer": syncer,
        "resume": resume,
        "stop_after_epoch": stop_after_epoch,
    }
    sig = inspect.signature(trainer_fn)
    if "should_stop" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        trainer_kwargs["should_stop"] = stop_hook

    try:
        with HeartbeatThread(
            state_store, interval_s=heartbeat_interval_s, on_heartbeat=on_heartbeat
        ):
            outcome = trainer_fn(run_cfg, **trainer_kwargs)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            state_store.transition("interrupted", stop_reason="KeyboardInterrupt")
        else:
            state_store.transition("failed", error=str(exc))
        raise

    if outcome.get("interrupted_early"):
        final_state = state_store.transition(
            "interrupted",
            epoch=outcome.get("completed_epoch"),
            best_val_map50=outcome.get("best_val_map50"),
            stop_reason=outcome.get("stop_reason"),
        )
    else:
        final_state = state_store.transition(
            "done",
            epoch=outcome.get("completed_epoch", run_cfg.epochs),
            best_val_map50=outcome.get("best_val_map50"),
        )

    outcome["status"] = final_state.status
    outcome["skipped"] = False
    outcome["run_dir"] = str(run_dir)
    return outcome
