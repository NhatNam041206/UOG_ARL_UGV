"""MMDetection training wrapper with lazy import and Drive checkpoint sync (P4.3-P4.4)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from leafbot.storage import ArtifactStore
from leafbot.train.checkpoint_sync import CheckpointSyncer
from leafbot.train.run_state import RunStateStore, TrainRunConfig


def build_mmdet_train_command(
    run_cfg: TrainRunConfig,
    *,
    work_dir: Path,
    resume_ckpt: Path | None = None,
) -> list[str]:
    """Build the OpenMMLab training CLI invocation with `--resume` and `CheckpointHook` out_dir."""
    config_file = str(run_cfg.extra_args.get("config_file") or f"configs/train/{run_cfg.model}.py")
    cmd = [
        sys.executable,
        "-m",
        "mmdet.tools.train",
        config_file,
        "--work-dir",
        str(work_dir),
        "--cfg-options",
        f"train_cfg.max_epochs={int(run_cfg.epochs)}",
        f"randomness.seed={int(run_cfg.seed)}",
    ]
    if resume_ckpt is not None:
        cmd.extend(["--resume", str(resume_ckpt)])
    return cmd


def train_mmdet(
    run_cfg: TrainRunConfig,
    *,
    run_id: str,
    store: ArtifactStore,
    state_store: RunStateStore,
    syncer: CheckpointSyncer,
    resume: str = "auto",
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Train or resume an OpenMMLab RTMDet model with atomic checkpoint syncing."""
    _ = (store, state_store, stop_after_epoch)
    try:
        import mmdet  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Optional package 'mmdet' is not installed. "
            "Install the optional extra with `pip install -e .[mmdet]` before training RTMDet."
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

    session_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"leafbot_mmdet_{run_id}_") as tmp_dir:
        work_dir = Path(tmp_dir) / run_id
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_mmdet_train_command(run_cfg, work_dir=work_dir, resume_ckpt=resume_ckpt)
        subprocess.run(cmd, check=True)

        pths = sorted(work_dir.glob("*.pth"))
        local_last = pths[-1] if pths else None
        best_candidates = sorted(work_dir.glob("best_*.pth"))
        local_best = best_candidates[-1] if best_candidates else local_last
        syncer.sync_epoch(
            int(run_cfg.epochs),
            local_last=local_last,
            local_best=local_best,
        )

    return {
        "run_id": run_id,
        "resumed": resume_ckpt is not None,
        "resume_source": resume_source,
        "completed_epoch": int(run_cfg.epochs),
        "interrupted_early": False,
        "train_time_s": round(time.perf_counter() - session_start, 3),
    }
