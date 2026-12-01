"""RF-DETR training wrapper with lazy import and Drive checkpoint sync (P4.3-P4.4)."""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from leafbot.storage import ArtifactStore
from leafbot.train.checkpoint_sync import CheckpointSyncer
from leafbot.train.run_state import RunStateStore, TrainRunConfig
from leafbot.train.ultralytics_train import pick_batch_size, resolve_device

logger = logging.getLogger(__name__)

_RFDETR_CLASS_BY_SIZE: dict[str, str] = {
    "n": "RFDETRNano",
    "nano": "RFDETRNano",
    "s": "RFDETRSmall",
    "small": "RFDETRSmall",
    "m": "RFDETRMedium",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
}


def build_rfdetr_train_kwargs(
    run_cfg: TrainRunConfig,
    *,
    output_dir: Path,
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic RF-DETR `train(...)` keyword arguments from `TrainRunConfig`."""
    device = resolve_device(run_cfg.device)
    batch = (
        pick_batch_size(device, run_cfg.imgsz) if run_cfg.batch == "auto" else int(run_cfg.batch)
    )
    kwargs: dict[str, Any] = {
        "dataset_dir": run_cfg.data_yaml,
        "epochs": int(run_cfg.epochs),
        "batch_size": batch,
        "resolution": int(run_cfg.imgsz),
        "output_dir": str(output_dir),
        "seed": int(run_cfg.seed),
        **run_cfg.extra_args,
    }
    if resume_ckpt is not None:
        kwargs["resume"] = str(resume_ckpt)
    return kwargs


def train_rfdetr(
    run_cfg: TrainRunConfig,
    *,
    run_id: str,
    store: ArtifactStore,
    state_store: RunStateStore,
    syncer: CheckpointSyncer,
    resume: str = "auto",
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Train or resume an RF-DETR model with per-epoch Drive checkpoint syncing."""
    _ = (store, state_store, stop_after_epoch)
    try:
        import rfdetr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional package 'rfdetr' is not installed. "
            "Install it on Colab with `pip install rfdetr` before training RF-DETR models."
        ) from exc

    resume_ckpt: Path | None = None
    resume_source = "none"
    if resume in ("auto", "force"):
        resume_ckpt, resume_source = syncer.find_resumable_checkpoint()
        if resume == "force" and resume_ckpt is None:
            raise FileNotFoundError(
                f"resume='force' requested for run '{run_id}', "
                f"but no valid checkpoint found in {syncer.ckpt_dir}"
            )

    cls_name = _RFDETR_CLASS_BY_SIZE.get(run_cfg.size.lower(), "RFDETRNano")
    model_cls = getattr(rfdetr, cls_name, None)
    if model_cls is None:
        raise ValueError(f"Unsupported RF-DETR size '{run_cfg.size}' (class '{cls_name}').")

    session_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"leafbot_rfdetr_{run_id}_") as tmp_dir:
        out_dir = Path(tmp_dir) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        kwargs = build_rfdetr_train_kwargs(run_cfg, output_dir=out_dir, resume_ckpt=resume_ckpt)

        model = model_cls()
        callbacks = getattr(model, "callbacks", None)
        if isinstance(callbacks, dict) and "on_fit_epoch_end" in callbacks:

            def _on_epoch(data: dict[str, Any]) -> None:
                ep = int(data.get("epoch", 0)) + 1
                local_last = out_dir / "checkpoint.pth"
                local_best = out_dir / "checkpoint_best_total.pth"
                syncer.sync_epoch(
                    ep,
                    local_last=local_last if local_last.is_file() else None,
                    local_best=local_best if local_best.is_file() else None,
                )

            callbacks["on_fit_epoch_end"].append(_on_epoch)

        model.train(**kwargs)

        local_last = out_dir / "checkpoint.pth"
        local_best = out_dir / "checkpoint_best_total.pth"
        syncer.sync_epoch(
            int(run_cfg.epochs),
            local_last=local_last if local_last.is_file() else None,
            local_best=local_best if local_best.is_file() else None,
        )

    return {
        "run_id": run_id,
        "resumed": resume_ckpt is not None,
        "resume_source": resume_source,
        "completed_epoch": int(run_cfg.epochs),
        "interrupted_early": False,
        "train_time_s": round(time.perf_counter() - session_start, 3),
    }
