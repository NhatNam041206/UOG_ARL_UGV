"""Local (WSL / Linux / workstation) training driver — Drive-free equivalent of the Colab notebook.

Runs the same package functions as `notebooks/leafbot_colab_train_eda.ipynb` without Google Drive
or Colab dependencies:
1. Optional dataset locate -> convert -> EDA -> EDA_SUMMARY from a read-only zips directory.
2. Group-split training data preparation (`prepare_training_data`, leakage-checked; writes test
   split for the record and never opens it).
3. Resumable training queue (`run_queue`) on a local `ARTIFACT_ROOT` (e.g. WSL ext4) with
   background heartbeat and per-epoch atomic checkpoint sync.
4. Val-only evaluation, leaderboard build (`reports/leaderboard.md`), ONNX export, and registry
   registration.
5. Optional atomic mirror of checkpoints and run metadata to a second local sync folder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from leafbot.data.colab import (
    convert_to_canonical,
    eda_for_dataset,
    list_card_names,
    locate_dataset,
    prepare_training_data,
    resolve_canonical,
    summarize_eda,
)
from leafbot.storage import ArtifactStore, atomic_copy
from leafbot.train.colab_gate import enforce_training_gate
from leafbot.train.notebook_helpers import build_comparison_report, evaluate_pending_done_runs
from leafbot.train.queue import run_queue
from leafbot.train.run_state import DEFAULT_HEARTBEAT_INTERVAL_SECONDS


@dataclass(frozen=True)
class LocalTrainConfig:
    """Configuration for a local Drive-free training run."""

    sweep_path: Path
    artifact_root: Path
    dataset_version: str = "wsl_v1"
    local_data_root: Path | None = None
    zips_dir: Path | None = None
    cards_dir: Path | None = None
    datasets: tuple[str, ...] | None = None
    seed: int = 42
    max_hours: float | None = None
    batch: int | Literal["auto"] | None = None
    workers: int | None = None
    device: str | None = None
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    run_eda: bool = True
    export_onnx: bool = True
    register_model: bool = True
    retry_failed: bool = False
    skip_data_prep: bool = False
    checkpoint_sync_dir: Path | None = None
    stop_after_epoch: int | None = None


def _default_cards_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "datasets"


def sync_run_checkpoints_atomically(
    store: ArtifactStore,
    run_ids: list[str],
    dest_root: str | Path,
) -> dict[str, list[str]]:
    """Atomically mirror checkpoints and run metadata for `run_ids` into `dest_root`."""
    dest_base = Path(dest_root)
    dest_base.mkdir(parents=True, exist_ok=True)
    synced: dict[str, list[str]] = {}
    for run_id in run_ids:
        run_dir = store.train_run_dir(run_id)
        if not run_dir.is_dir():
            continue
        copied: list[str] = []
        for meta_name in ("run.json", "status.json", "results.csv"):
            src = run_dir / meta_name
            if src.is_file():
                atomic_copy(src, dest_base / run_id / meta_name)
                copied.append(meta_name)
        ckpt_dir = store.train_checkpoints_dir(run_id)
        if ckpt_dir.is_dir():
            for ckpt in sorted(ckpt_dir.glob("*.pt")):
                if ckpt.is_file():
                    rel = f"checkpoints/{ckpt.name}"
                    atomic_copy(ckpt, dest_base / run_id / rel)
                    copied.append(rel)
        synced[run_id] = copied
    return synced


def _prepared_paths(
    artifact_root: Path,
    local_data_root: Path,
    dataset_version: str,
) -> tuple[Path, Path, Path]:
    """Return `(data_yaml, coco_val, images_root)` from local staged data (or artifact root)."""
    local_dir = local_data_root / dataset_version
    base = (
        local_dir
        if (local_dir / "yolo" / "dataset.yaml").is_file()
        else (artifact_root / "data" / "training" / dataset_version)
    )
    return (
        base / "yolo" / "dataset.yaml",
        base / "coco_val.json",
        base / "images",
    )


def _discover_canonical_datasets(artifact_root: Path, cards_dir: Path) -> list[str]:
    names: list[str] = []
    for name in list_card_names(cards_dir):
        coco, _ = resolve_canonical(artifact_root, name)
        if coco.is_file():
            names.append(name)
    return names


def run_local_pipeline(cfg: LocalTrainConfig) -> dict[str, Any]:
    """Execute the local data + resumable queue + val-eval pipeline (guarded off Colab)."""
    artifact_root = Path(cfg.artifact_root).expanduser().resolve()
    enforce_training_gate(artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    os.environ["ARTIFACT_ROOT"] = str(artifact_root)

    local_data_root = (
        Path(cfg.local_data_root).expanduser().resolve()
        if cfg.local_data_root is not None
        else artifact_root / "data" / "local_stage"
    )
    cards_dir = (
        Path(cfg.cards_dir).expanduser().resolve()
        if cfg.cards_dir is not None
        else _default_cards_dir()
    )
    sweep_path = Path(cfg.sweep_path).expanduser().resolve()
    if not sweep_path.is_file():
        raise FileNotFoundError(f"Sweep YAML not found: {sweep_path}")

    locate_summary: dict[str, Any] = {}
    convert_summary: dict[str, Any] = {}
    eda_summary: dict[str, Any] = {}
    eda_summary_md: str | None = None

    if cfg.zips_dir is not None and not cfg.skip_data_prep:
        zips_dir = Path(cfg.zips_dir).expanduser().resolve()
        target_names = list(cfg.datasets) if cfg.datasets else list_card_names(cards_dir)
        for name in target_names:
            loc = locate_dataset(
                name,
                upload_dir=zips_dir,
                artifact_root=artifact_root,
                cards_dir=cards_dir,
            )
            locate_summary[name] = loc
            if loc["status"] in {"extracted", "already_present"}:
                conv = convert_to_canonical(name, artifact_root=artifact_root, cards_dir=cards_dir)
                convert_summary[name] = conv
                if cfg.run_eda and conv["status"] in {"converted", "already_canonical"}:
                    eda_summary[name] = eda_for_dataset(
                        name,
                        artifact_root=artifact_root,
                        cards_dir=cards_dir,
                        seed=cfg.seed,
                    )
        if cfg.run_eda and eda_summary:
            eda_summary_md = str(summarize_eda(artifact_root))

    data_yaml, coco_val, images_root = _prepared_paths(
        artifact_root, local_data_root, cfg.dataset_version
    )
    prep_summary: dict[str, Any] | None = None
    already_prepared = data_yaml.is_file() and coco_val.is_file() and images_root.is_dir()
    if not (cfg.skip_data_prep and already_prepared):
        if not already_prepared:
            names = (
                list(cfg.datasets)
                if cfg.datasets
                else _discover_canonical_datasets(artifact_root, cards_dir)
            )
            if not names:
                raise FileNotFoundError(
                    f"No prepared dataset at {data_yaml} and no canonical datasets under "
                    f"{artifact_root / 'data' / 'canonical'}. "
                    "Pass --zips-dir or prepare data first."
                )
            prep_summary = prepare_training_data(
                artifact_root,
                dataset_version=cfg.dataset_version,
                names=names,
                local_root=local_data_root,
                seed=cfg.seed,
            )
            data_yaml = Path(prep_summary["local_data_yaml"])
            coco_val = Path(prep_summary["local_coco_val"])
            images_root = Path(prep_summary["local_images"])

    store = ArtifactStore(artifact_root)
    queue_summary = run_queue(
        sweep_path,
        store=store,
        dataset_version=cfg.dataset_version,
        data_yaml=str(data_yaml),
        batch=cfg.batch,
        workers=cfg.workers,
        device=cfg.device,
        retry_failed=cfg.retry_failed,
        max_hours=cfg.max_hours,
        coco_val_json=coco_val if coco_val.is_file() else None,
        images_root=images_root if images_root.is_dir() else None,
        negatives_dir=None,
        export_onnx=cfg.export_onnx,
        register_model=cfg.register_model,
        stop_after_epoch=cfg.stop_after_epoch,
        heartbeat_interval_s=cfg.heartbeat_interval_s,
    )

    evaluated: list[Path] = []
    if coco_val.is_file() and images_root.is_dir():
        evaluated = evaluate_pending_done_runs(
            sweep_path,
            store,
            dataset_version=cfg.dataset_version,
            coco_val_json=coco_val,
            images_root=images_root,
        )
    leaderboard = build_comparison_report(store)

    synced_checkpoints: dict[str, list[str]] = {}
    if cfg.checkpoint_sync_dir is not None:
        all_run_ids = [r["run_id"] for r in queue_summary.get("runs", [])]
        synced_checkpoints = sync_run_checkpoints_atomically(
            store, all_run_ids, cfg.checkpoint_sync_dir
        )

    return {
        "artifact_root": str(artifact_root),
        "dataset_version": cfg.dataset_version,
        "data_yaml": str(data_yaml),
        "coco_val": str(coco_val),
        "locate": locate_summary,
        "convert": convert_summary,
        "eda_summary_md": eda_summary_md,
        "prepare": prep_summary,
        "queue": queue_summary,
        "evaluated": [str(p) for p in evaluated],
        "leaderboard_md": leaderboard.get("leaderboard_md"),
        "synced_checkpoints": synced_checkpoints,
    }
