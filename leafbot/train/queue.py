"""Resumable sweep expansion and training queue orchestration (P4.6)."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from leafbot.confidence.run_fit import fit_run_calibration
from leafbot.core.config import PipelineConfig
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.export.onnx_export import export_ultralytics_to_onnx
from leafbot.storage import ArtifactStore, atomic_write_json, sha256_file
from leafbot.train.colab_gate import enforce_training_gate
from leafbot.train.drive_jobs import read_control_signal
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.train.run_state import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    RunStateStore,
    TrainRunConfig,
    compute_run_id,
)
from leafbot.train.train import StopHook, train

FAMILY_DEFAULT_LICENSE: dict[str, str] = {
    "ultralytics": "AGPL-3.0",
    "rfdetr": "Apache-2.0",
    "mmdet": "Apache-2.0",
    "dummy": "MIT",
}

FAMILY_TO_DETECTOR_PLUGIN: dict[str, str] = {
    "ultralytics": "yolo_ultralytics",
    "rfdetr": "rfdetr",
    "mmdet": "mmdet",
    "dummy": "dummy",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def expand_sweep(
    sweep_path: str | Path,
    *,
    dataset_version: str | None = None,
    data_yaml: str | None = None,
    batch: int | str | None = None,
    workers: int | None = None,
    device: str | None = None,
) -> tuple[str, list[TrainRunConfig]]:
    """Expand a sweep YAML into an ordered list of validated `TrainRunConfig` items.

    Supports:
    - `base`: base config dict (or `base_config` YAML path merged under `base`).
    - `runs`: explicit list of per-run override dicts.
    - `vary`: mapping of field -> list of values expanded via Cartesian product (applied to each
      entry in `runs`, or to `[{}]` when `runs` is omitted).
    """
    path = Path(sweep_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Sweep YAML must be a mapping: {path}")

    sweep_name = str(raw.get("name") or path.stem)
    base: dict[str, Any] = {}

    if "base_config" in raw and raw["base_config"]:
        base_cfg_path = Path(raw["base_config"])
        if not base_cfg_path.is_absolute():
            candidate = (path.parent / base_cfg_path).resolve()
            if candidate.is_file():
                base_cfg_path = candidate
        if base_cfg_path.is_file():
            loaded_base = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded_base, dict):
                base = _deep_merge(base, loaded_base)

    if isinstance(raw.get("base"), dict):
        base = _deep_merge(base, raw["base"])

    explicit_runs: list[dict[str, Any]] = raw.get("runs") or [{}]
    vary: dict[str, list[Any]] = raw.get("vary") or {}

    if vary:
        vary_keys = list(vary.keys())
        vary_lists = [v if isinstance(v, list) else [v] for v in vary.values()]
        vary_combos = [
            dict(zip(vary_keys, vals, strict=True)) for vals in itertools.product(*vary_lists)
        ]
    else:
        vary_combos = [{}]

    configs: list[TrainRunConfig] = []
    seen_ids: set[str] = set()
    for run_override in explicit_runs:
        for combo in vary_combos:
            merged = _deep_merge(_deep_merge(base, run_override), combo)
            if dataset_version is not None:
                merged["dataset_version"] = dataset_version
            if data_yaml is not None:
                merged["data_yaml"] = data_yaml
            if batch is not None:
                merged["batch"] = batch
            if workers is not None:
                merged["workers"] = workers
            if device is not None:
                merged["device"] = device
            cfg = TrainRunConfig.model_validate(merged)
            rid = compute_run_id(cfg)
            if rid not in seen_ids:
                seen_ids.add(rid)
                configs.append(cfg)

    return sweep_name, configs


def get_queue_status(
    sweep_path: str | Path,
    store: ArtifactStore,
    *,
    dataset_version: str | None = None,
    data_yaml: str | None = None,
) -> list[dict[str, Any]]:
    """Return status rows for every run in `sweep_path` without starting training."""
    _, configs = expand_sweep(sweep_path, dataset_version=dataset_version, data_yaml=data_yaml)
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        run_id = compute_run_id(cfg)
        run_dir = store.train_run_dir(run_id)
        state = RunStateStore(run_dir, run_id=run_id, total_epochs=cfg.epochs).read()
        remaining_epochs = max(0, cfg.epochs - state.epoch)
        est_hours_left = (
            round((remaining_epochs * state.minutes_per_epoch) / 60.0, 3)
            if state.minutes_per_epoch is not None and state.status != "done"
            else None
        )
        rows.append(
            {
                "run_id": run_id,
                "family": cfg.family,
                "model": cfg.model,
                "size": cfg.size,
                "imgsz": cfg.imgsz,
                "status": state.status,
                "epoch": state.epoch,
                "total_epochs": cfg.epochs,
                "best_val_map50": state.best_val_map50,
                "minutes_per_epoch": state.minutes_per_epoch,
                "est_hours_left": est_hours_left,
            }
        )
    return rows


def _write_queue_file(
    store: ArtifactStore,
    sweep_name: str,
    sweep_path: Path,
    entries: list[dict[str, Any]],
) -> Path:
    payload = {
        "sweep_name": sweep_name,
        "sweep_path": str(sweep_path),
        "updated_utc": datetime.now(UTC).isoformat(),
        "runs": entries,
    }
    return atomic_write_json(store.queue_path(sweep_name), payload)


def _post_train_artifacts(
    cfg: TrainRunConfig,
    run_id: str,
    run_outcome: dict[str, Any],
    store: ArtifactStore,
    *,
    coco_val_json: Path | None = None,
    images_root: Path | None = None,
    negatives_dir: Path | None = None,
    export_onnx: bool = True,
    register_model: bool = True,
) -> dict[str, Any]:
    """Run val eval (when COCO val is given), ONNX export, and ModelRegistry registration."""
    run_dir = store.train_run_dir(run_id)
    best_pt = store.train_checkpoints_dir(run_id) / "best.pt"
    if not best_pt.is_file():
        best_pt = store.train_checkpoints_dir(run_id) / "last.pt"

    val_metrics: dict[str, Any] = {}
    if run_outcome.get("best_val_map50") is not None:
        val_metrics["train_best_map50"] = run_outcome["best_val_map50"]

    eval_dir = store.eval_run_dir(f"val_{run_id}")
    calibrator_rel: str | None = None
    if coco_val_json is not None and images_root is not None and coco_val_json.is_file():
        detector_plugin = FAMILY_TO_DETECTOR_PLUGIN.get(cfg.family, "dummy")
        det_cfg: dict[str, Any] = {"type": detector_plugin}
        if detector_plugin == "yolo_ultralytics":
            det_cfg["weights"] = str(best_pt)
            det_cfg["imgsz"] = cfg.imgsz
            det_cfg["device"] = "cpu" if run_outcome.get("device") == "cpu" else None
        elif detector_plugin == "rfdetr":
            det_cfg["weights"] = str(best_pt)
            det_cfg["imgsz"] = cfg.imgsz
        elif detector_plugin == "mmdet":
            det_cfg["weights"] = str(best_pt)
            det_cfg["imgsz"] = cfg.imgsz

        pipe_cfg = PipelineConfig.model_validate({"detector": det_cfg, "sinks": []})
        metrics = evaluate_detector_on_coco(
            pipe_cfg,
            coco_val_json,
            images_root,
            eval_dir,
            split="val",
            negatives_dir=negatives_dir,
            dataset_version=cfg.dataset_version,
            top_n_gallery=5,
        )
        val_metrics.update(
            {
                "map_50": metrics["map_50"],
                "map_50_95": metrics["map_50_95"],
                "precision_at_op": metrics["precision_at_op"],
                "recall_at_op": metrics["recall_at_op"],
            }
        )

        # P6.3/P6.4: fit calibrator + reject threshold on val detections of this run (val only).
        calib_path = run_dir / "calibration" / "calibrator.json"
        calib_summary = fit_run_calibration(eval_dir, coco_val_json, calib_path, split="val")
        if calib_summary is not None:
            calibrator_rel = calib_path.relative_to(store.root).as_posix()
            val_metrics.update(
                {
                    "ece_before": calib_summary["ece_before"],
                    "ece_after": calib_summary["ece_after"],
                    "aurc_after": calib_summary["aurc_after"],
                    "reject_target_met": calib_summary["reject"]["target_met"],
                    "reject_threshold": calib_summary["reject"]["threshold"],
                    "reject_coverage": calib_summary["reject"]["coverage"],
                }
            )

    onnx_rel: str | None = None
    onnx_hash: str | None = None
    if export_onnx and cfg.family == "ultralytics" and best_pt.is_file():
        onnx_dest = run_dir / "export" / "model.onnx"
        export_res = export_ultralytics_to_onnx(best_pt, onnx_dest, imgsz=cfg.imgsz, opset=17)
        onnx_rel = onnx_dest.relative_to(store.root).as_posix()
        onnx_hash = export_res.onnx_sha256

    entry_id: str | None = None
    if register_model and best_pt.is_file():
        registry = ModelRegistry(store.registry_path())
        rel_pt = best_pt.relative_to(store.root).as_posix()
        model_id = f"{cfg.model}_{cfg.size}_{cfg.imgsz}_{run_id.split('_')[-1]}"
        entry = ModelEntry(
            id=model_id,
            family=cfg.family,
            size=cfg.size,
            imgsz=cfg.imgsz,
            run_id=run_id,
            status="done",
            weights_pt=rel_pt,
            weights_onnx=onnx_rel,
            sha256=sha256_file(best_pt),
            onnx_sha256=onnx_hash,
            calibrator=calibrator_rel,
            dataset_version=cfg.dataset_version,
            val_metrics=val_metrics,
            gpu_type=str(run_outcome.get("device", "cpu")),
            train_time_s=float(run_outcome.get("train_time_s", 0.0)),
            license=FAMILY_DEFAULT_LICENSE.get(cfg.family, "unknown"),
        )
        registry.register(entry)
        entry_id = entry.id

    return {
        "val_metrics": val_metrics,
        "onnx_rel": onnx_rel,
        "model_id": entry_id,
    }


def run_queue(
    sweep_path: str | Path,
    *,
    store: ArtifactStore | None = None,
    dataset_version: str | None = None,
    data_yaml: str | None = None,
    batch: int | str | None = None,
    workers: int | None = None,
    device: str | None = None,
    retry_failed: bool = False,
    max_hours: float | None = None,
    coco_val_json: Path | None = None,
    images_root: Path | None = None,
    negatives_dir: Path | None = None,
    export_onnx: bool = True,
    register_model: bool = True,
    stop_after_epoch: int | None = None,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    should_stop: StopHook | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    check_control_files: bool = True,
) -> dict[str, Any]:
    """Expand `sweep_path`, persist `queue/<name>.json`, and process runs resumable in order.

    Rules:
    - Enforces the Colab + Drive + GPU training gate before starting.
    - `done` runs are skipped (zero duplicate work when re-running).
    - `failed` runs are skipped unless `retry_failed=True`.
    - `interrupted`, `running` (stale or active), and `pending` runs are resumed/started.
    - Checks `<artifact_root>/control/{STOP,PAUSE}` and `should_stop` between runs & at epoch end.
    - When `max_hours` is reached, no new runs are started and the queue stops cleanly.
    """
    artifact_store = store if store is not None else ArtifactStore()
    enforce_training_gate(artifact_store.root)

    sweep_file = Path(sweep_path)
    sweep_name, configs = expand_sweep(
        sweep_file,
        dataset_version=dataset_version,
        data_yaml=data_yaml,
        batch=batch,
        workers=workers,
        device=device,
    )

    queue_entries: list[dict[str, Any]] = []
    for cfg in configs:
        rid = compute_run_id(cfg)
        state = RunStateStore(
            artifact_store.train_run_dir(rid), run_id=rid, total_epochs=cfg.epochs
        ).read()
        queue_entries.append(
            {
                "run_id": rid,
                "status": state.status,
                "epoch": state.epoch,
                "total_epochs": cfg.epochs,
                "config": cfg.model_dump(mode="json"),
            }
        )

    queue_file = _write_queue_file(artifact_store, sweep_name, sweep_file, queue_entries)

    def _poll_stop() -> str | bool | None:
        if check_control_files:
            ctrl = read_control_signal(artifact_store.root)
            if ctrl is not None:
                return ctrl
        if should_stop is not None:
            return should_stop()
        return None

    started_at = time.monotonic()
    executed_ids: list[str] = []
    skipped_ids: list[str] = []
    stopped_by_time_budget = False
    stopped_by_control: str | None = None

    for idx, cfg in enumerate(configs):
        run_id = compute_run_id(cfg)
        run_dir = artifact_store.train_run_dir(run_id)
        state_store = RunStateStore(run_dir, run_id=run_id, total_epochs=cfg.epochs)
        state = state_store.read()

        if state.status == "done":
            skipped_ids.append(run_id)
            queue_entries[idx]["status"] = "done"
            queue_entries[idx]["epoch"] = state.epoch
            continue

        if state.status == "failed" and not retry_failed:
            skipped_ids.append(run_id)
            queue_entries[idx]["status"] = "failed"
            continue

        ctrl_sig = _poll_stop()
        if ctrl_sig:
            stopped_by_control = ctrl_sig if isinstance(ctrl_sig, str) else "stop_hook"
            break

        if max_hours is not None:
            elapsed_hours = (time.monotonic() - started_at) / 3600.0
            if elapsed_hours >= max_hours:
                stopped_by_time_budget = True
                break

        outcome = train(
            cfg,
            store=artifact_store,
            resume="auto",
            heartbeat_interval_s=heartbeat_interval_s,
            stop_after_epoch=stop_after_epoch,
            should_stop=_poll_stop,
            on_heartbeat=on_heartbeat,
            check_control_files=check_control_files,
        )
        executed_ids.append(run_id)

        post: dict[str, Any] = {}
        if outcome.get("status") == "done":
            post = _post_train_artifacts(
                cfg,
                run_id,
                outcome,
                artifact_store,
                coco_val_json=coco_val_json,
                images_root=images_root,
                negatives_dir=negatives_dir,
                export_onnx=export_onnx,
                register_model=register_model,
            )

        updated_state = state_store.read()
        queue_entries[idx]["status"] = updated_state.status
        queue_entries[idx]["epoch"] = updated_state.epoch
        if post.get("model_id"):
            queue_entries[idx]["model_id"] = post["model_id"]
        _write_queue_file(artifact_store, sweep_name, sweep_file, queue_entries)

        after_sig = outcome.get("stop_reason") or _poll_stop()
        if outcome.get("status") == "interrupted" and after_sig:
            stopped_by_control = after_sig if isinstance(after_sig, str) else "stop_hook"
            break

    _write_queue_file(artifact_store, sweep_name, sweep_file, queue_entries)
    return {
        "sweep_name": sweep_name,
        "queue_file": str(queue_file),
        "total_runs": len(configs),
        "executed_ids": executed_ids,
        "skipped_ids": skipped_ids,
        "stopped_by_time_budget": stopped_by_time_budget,
        "stopped_by_control": stopped_by_control,
        "runs": queue_entries,
    }
