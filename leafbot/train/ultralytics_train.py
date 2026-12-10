"""Ultralytics training wrapper with Drive checkpoint callbacks and auto-resume (P4.3-P4.4)."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from leafbot.storage import ArtifactStore, atomic_copy
from leafbot.train.checkpoint_sync import CheckpointSyncer, deduplicate_results_csv
from leafbot.train.run_state import RunStateStore, TrainRunConfig

logger = logging.getLogger(__name__)

FLIP_AUGMENTATION: dict[str, dict[str, float]] = {
    "F0": {"fliplr": 0.0, "flipud": 0.0, "degrees": 0.0},
    "F1": {"fliplr": 0.5, "flipud": 0.0, "degrees": 0.0},
    "F2": {"fliplr": 0.5, "flipud": 0.5, "degrees": 0.0},
    "F3": {"fliplr": 0.5, "flipud": 0.5, "degrees": 90.0},
}


def pick_batch_size(device: str | None, imgsz: int) -> int:
    """Automatically choose a safe batch size based on available CUDA GPU VRAM (or CPU)."""
    if device == "cpu":
        return 4
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 32.0:
                return 32 if imgsz <= 640 else 16
            if vram_gb >= 20.0:
                return 16 if imgsz <= 640 else 8
            if vram_gb >= 12.0:
                return 16 if imgsz <= 640 else 8
            return 4
    except ImportError:
        pass
    return 4


def resolve_device(requested: str | None) -> str:
    """Return explicit device or auto-detect `'0'` (CUDA) else `'cpu'`."""
    if requested is not None and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "0"
    except ImportError:
        pass
    return "cpu"


def _resolve_initial_weights(run_cfg: TrainRunConfig) -> str:
    if run_cfg.pretrained:
        return run_cfg.pretrained
    model = run_cfg.model
    if model.endswith((".pt", ".yaml")):
        return model
    return f"{model}.pt"


def _patch_checkpoint_for_resume(
    ckpt_path: Path,
    *,
    data_yaml: str,
    local_project: Path,
    run_id: str,
    epochs: int,
    device: str,
    workers: int,
) -> int:
    """Update transient local paths inside an Ultralytics checkpoint so resume works on new VMs."""
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint object in {ckpt_path}")

    train_args = ckpt.get("train_args")
    if isinstance(train_args, dict):
        train_args["data"] = data_yaml
        train_args["project"] = str(local_project)
        train_args["name"] = run_id
        train_args["save_dir"] = str(local_project / run_id)
        train_args["epochs"] = int(epochs)
        train_args["device"] = device
        train_args["workers"] = int(workers)
        train_args["plots"] = False
        train_args["exist_ok"] = True
        ckpt["train_args"] = train_args

    torch.save(ckpt, str(ckpt_path))
    completed = int(ckpt.get("epoch", -1))
    return completed + 1 if completed >= 0 else int(epochs)


def train_ultralytics(
    run_cfg: TrainRunConfig,
    *,
    run_id: str,
    store: ArtifactStore,
    state_store: RunStateStore,
    syncer: CheckpointSyncer,
    resume: str = "auto",
    stop_after_epoch: int | None = None,
    should_stop: Callable[[], str | bool | None] | None = None,
) -> dict[str, Any]:
    """Train or resume an Ultralytics YOLO model with per-epoch atomic Drive checkpoint syncing."""
    from ultralytics import YOLO

    if not run_cfg.data_yaml:
        raise ValueError("Ultralytics training requires `run_cfg.data_yaml` to be set.")

    device = resolve_device(run_cfg.device)
    batch = (
        pick_batch_size(device, run_cfg.imgsz) if run_cfg.batch == "auto" else int(run_cfg.batch)
    )
    flip_args = FLIP_AUGMENTATION[run_cfg.flip]

    resume_ckpt: Path | None = None
    resume_source = "none"
    if resume in ("auto", "force"):
        resume_ckpt, resume_source = syncer.find_resumable_checkpoint()
        if resume == "force" and resume_ckpt is None:
            raise FileNotFoundError(
                f"resume='force' requested for run '{run_id}', "
                f"but no valid checkpoint found in {syncer.ckpt_dir}"
            )

    resumed_from_epoch = 0
    interrupted_early = False
    stop_reason: str | None = None
    last_completed_epoch = 0
    best_map50: float | None = None
    epochs_this_session = 0
    session_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"leafbot_train_{run_id}_") as tmp_dir:
        local_project = Path(tmp_dir) / "project"
        local_run_dir = local_project / run_id
        local_weights_dir = local_run_dir / "weights"

        def _on_model_save(trainer: Any) -> None:
            nonlocal last_completed_epoch, best_map50, epochs_this_session
            nonlocal interrupted_early, stop_reason
            completed_epoch = int(getattr(trainer, "epoch", 0)) + 1
            epochs_this_session += 1
            last_completed_epoch = completed_epoch

            save_dir = Path(trainer.save_dir)
            local_last = save_dir / "weights" / "last.pt"
            local_best = save_dir / "weights" / "best.pt"
            local_csv = save_dir / "results.csv"

            metrics = getattr(trainer, "metrics", None) or {}
            map_val = metrics.get("metrics/mAP50(B)") or metrics.get("metrics/mAP50(M)")
            if map_val is not None:
                val_f = float(map_val)
                best_map50 = val_f if best_map50 is None else max(best_map50, val_f)

            elapsed_min = (time.perf_counter() - session_start) / 60.0
            min_per_ep = round(elapsed_min / max(1, epochs_this_session), 4)

            syncer.sync_epoch(
                completed_epoch,
                local_last=local_last if local_last.is_file() else None,
                local_best=local_best if local_best.is_file() else None,
                local_results_csv=local_csv if local_csv.is_file() else None,
                best_val_map50=best_map50,
                minutes_per_epoch=min_per_ep,
            )

            if stop_after_epoch is not None and completed_epoch >= stop_after_epoch:
                interrupted_early = True
                stop_reason = f"stop_after_epoch:{stop_after_epoch}"
                trainer.stop = True
                return

            if should_stop is not None:
                sig = should_stop()
                if sig:
                    interrupted_early = True
                    stop_reason = sig if isinstance(sig, str) else "stop_hook"
                    trainer.stop = True

        if resume_ckpt is not None:
            local_weights_dir.mkdir(parents=True, exist_ok=True)
            local_last_copy = local_weights_dir / "last.pt"
            shutil.copy2(resume_ckpt, local_last_copy)
            if syncer.best_pt.is_file():
                shutil.copy2(syncer.best_pt, local_weights_dir / "best.pt")
            if syncer.results_csv.is_file():
                shutil.copy2(syncer.results_csv, local_run_dir / "results.csv")

            resumed_from_epoch = _patch_checkpoint_for_resume(
                local_last_copy,
                data_yaml=str(Path(run_cfg.data_yaml).resolve()),
                local_project=local_project,
                run_id=run_id,
                epochs=run_cfg.epochs,
                device=device,
                workers=run_cfg.workers,
            )
            logger.info(
                "Resuming run '%s' from %s (after epoch %d -> target %d).",
                run_id,
                resume_source,
                resumed_from_epoch,
                run_cfg.epochs,
            )
            model = YOLO(str(local_last_copy))
            model.add_callback("on_model_save", _on_model_save)
            model.train(resume=True)
        else:
            init_weights = _resolve_initial_weights(run_cfg)
            model = YOLO(init_weights)
            model.add_callback("on_model_save", _on_model_save)
            train_kwargs: dict[str, Any] = {
                "data": str(Path(run_cfg.data_yaml).resolve()),
                "epochs": int(run_cfg.epochs),
                "imgsz": int(run_cfg.imgsz),
                "batch": batch,
                "seed": int(run_cfg.seed),
                "device": device,
                "workers": int(run_cfg.workers),
                "project": str(local_project),
                "name": run_id,
                "exist_ok": True,
                "plots": False,
                "verbose": False,
                **flip_args,
                **run_cfg.extra_args,
            }
            model.train(**train_kwargs)

        # Final sync when training completed all epochs cleanly (do not overwrite unstripped last.pt
        # if we stopped early to simulate interruption!)
        if not interrupted_early:
            final_best = local_weights_dir / "best.pt"
            final_last = local_weights_dir / "last.pt"
            final_csv = local_run_dir / "results.csv"
            if final_best.is_file():
                atomic_copy(final_best, syncer.best_pt)
            elif final_last.is_file() and not syncer.best_pt.is_file():
                atomic_copy(final_last, syncer.best_pt)
            if final_csv.is_file():
                atomic_copy(final_csv, syncer.results_csv)
                deduplicate_results_csv(syncer.results_csv)

    return {
        "run_id": run_id,
        "resumed": resume_ckpt is not None,
        "resume_source": resume_source,
        "resumed_from_epoch": resumed_from_epoch,
        "completed_epoch": last_completed_epoch,
        "interrupted_early": interrupted_early,
        "stop_reason": stop_reason,
        "best_val_map50": best_map50,
        "train_time_s": round(time.perf_counter() - session_start, 3),
        "device": device,
        "batch": batch,
    }
