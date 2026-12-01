"""Thin package helpers invoked by `notebooks/leafbot_train_compare.ipynb` (P4.9)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from leafbot.core.config import PipelineConfig
from leafbot.eval.coco_eval import evaluate_detector_on_coco
from leafbot.eval.compare import compare_runs
from leafbot.export.onnx_export import export_ultralytics_to_onnx
from leafbot.storage import ArtifactStore, sha256_file
from leafbot.train.queue import (
    FAMILY_DEFAULT_LICENSE,
    FAMILY_TO_DETECTOR_PLUGIN,
    expand_sweep,
    get_queue_status,
)
from leafbot.train.registry import ModelEntry, ModelRegistry
from leafbot.train.run_state import RunStateStore, compute_run_id


def print_runtime_hardware() -> dict[str, Any]:
    """Print and return GPU name, VRAM, and PyTorch version for Colab Setup cell."""
    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "free_vram_gb": 0.0,
        "total_vram_gb": 0.0,
    }
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["free_vram_gb"] = round(free_b / (1024**3), 2)
        info["total_vram_gb"] = round(total_b / (1024**3), 2)
    print(json.dumps(info, indent=2))
    return info


def stage_dataset_to_local(
    store: ArtifactStore,
    dataset_version: str,
    local_dir: str | Path = "/content/dataset",
) -> dict[str, Any]:
    """Copy a dataset export from Drive to local SSD, verify SHA256SUMS, and count split images."""
    src_dir = store.data_exports_dir(dataset_version)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset export not found under ARTIFACT_ROOT: {src_dir}")

    verify_ok = store.verify_sha256sums(src_dir)
    dst_dir = Path(local_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)

    split_counts: dict[str, int] = {}
    images_root = dst_dir / "images"
    if images_root.is_dir():
        for split_sub in sorted(p for p in images_root.iterdir() if p.is_dir()):
            count = sum(
                1
                for f in split_sub.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            split_counts[split_sub.name] = count

    summary = {
        "source": str(src_dir),
        "local_dir": str(dst_dir),
        "sha256sums_verified": verify_ok,
        "split_counts": split_counts,
    }
    print(json.dumps(summary, indent=2))
    return summary


def evaluate_pending_done_runs(
    sweep_path: str | Path,
    store: ArtifactStore,
    *,
    dataset_version: str,
    coco_val_json: str | Path,
    images_root: str | Path,
    negatives_dir: str | Path | None = None,
) -> list[Path]:
    """Run P3 val evaluation for every `done` run in `sweep_path` lacking `metrics.json`."""
    _, configs = expand_sweep(sweep_path, dataset_version=dataset_version)
    evaluated: list[Path] = []
    coco_val = Path(coco_val_json)
    img_root = Path(images_root)
    neg_dir = Path(negatives_dir) if negatives_dir is not None else None

    for cfg in configs:
        run_id = compute_run_id(cfg)
        state = RunStateStore(
            store.train_run_dir(run_id), run_id=run_id, total_epochs=cfg.epochs
        ).read()
        if state.status != "done":
            continue
        eval_dir = store.eval_run_dir(f"val_{run_id}")
        if (eval_dir / "metrics.json").is_file():
            evaluated.append(eval_dir / "metrics.json")
            continue

        best_pt = store.train_checkpoints_dir(run_id) / "best.pt"
        if not best_pt.is_file():
            continue
        plugin = FAMILY_TO_DETECTOR_PLUGIN.get(cfg.family, "dummy")
        det_cfg: dict[str, Any] = {"type": plugin}
        if plugin in ("yolo_ultralytics", "rfdetr", "mmdet"):
            det_cfg["weights"] = str(best_pt)
            det_cfg["imgsz"] = cfg.imgsz
        pipe_cfg = PipelineConfig.model_validate({"detector": det_cfg, "sinks": []})
        evaluate_detector_on_coco(
            pipe_cfg,
            coco_val,
            img_root,
            eval_dir,
            split="val",
            negatives_dir=neg_dir,
            dataset_version=dataset_version,
        )
        evaluated.append(eval_dir / "metrics.json")
    return evaluated


def build_comparison_report(store: ArtifactStore) -> dict[str, Any]:
    """Aggregate all eval `metrics.json` files into `reports/leaderboard.md` and return rows."""
    eval_root = store.root / "runs" / "eval"
    metrics_files = sorted(eval_root.glob("*/metrics.json")) if eval_root.is_dir() else []
    if not metrics_files:
        return {"rows": [], "leaderboard_md": None}
    out_md = store.reports_dir() / "leaderboard.md"
    rows = compare_runs(metrics_files, out_md=out_md)
    return {"rows": rows, "leaderboard_md": str(out_md)}


def register_and_export_runs(
    sweep_path: str | Path,
    store: ArtifactStore,
    *,
    dataset_version: str,
    run_ids: list[str] | None = None,
) -> list[ModelEntry]:
    """Export ONNX and update `registry/models.yaml` for selected finished runs."""
    _, configs = expand_sweep(sweep_path, dataset_version=dataset_version)
    reg = ModelRegistry(store.registry_path())
    registered: list[ModelEntry] = []

    for cfg in configs:
        run_id = compute_run_id(cfg)
        if run_ids is not None and run_id not in run_ids:
            continue
        state = RunStateStore(
            store.train_run_dir(run_id), run_id=run_id, total_epochs=cfg.epochs
        ).read()
        if state.status != "done":
            continue
        best_pt = store.train_checkpoints_dir(run_id) / "best.pt"
        if not best_pt.is_file():
            continue

        onnx_rel: str | None = None
        onnx_hash: str | None = None
        if cfg.family == "ultralytics":
            onnx_dest = store.train_run_dir(run_id) / "export" / "model.onnx"
            if not onnx_dest.is_file():
                res = export_ultralytics_to_onnx(best_pt, onnx_dest, imgsz=cfg.imgsz, opset=17)
                onnx_hash = res.onnx_sha256
            else:
                onnx_hash = sha256_file(onnx_dest)
            onnx_rel = onnx_dest.relative_to(store.root).as_posix()

        val_metrics: dict[str, Any] = {}
        eval_metrics_path = store.eval_run_dir(f"val_{run_id}") / "metrics.json"
        if eval_metrics_path.is_file():
            loaded = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
            for key in ("map_50", "map_50_95", "precision_at_op", "recall_at_op"):
                if key in loaded:
                    val_metrics[key] = loaded[key]

        model_id = f"{cfg.model}_{cfg.size}_{cfg.imgsz}_{run_id.split('_')[-1]}"
        entry = ModelEntry(
            id=model_id,
            family=cfg.family,
            size=cfg.size,
            imgsz=cfg.imgsz,
            run_id=run_id,
            status="done",
            weights_pt=best_pt.relative_to(store.root).as_posix(),
            weights_onnx=onnx_rel,
            sha256=sha256_file(best_pt),
            onnx_sha256=onnx_hash,
            calibrator=None,
            dataset_version=dataset_version,
            val_metrics=val_metrics,
            gpu_type="colab",
            train_time_s=0.0,
            license=FAMILY_DEFAULT_LICENSE.get(cfg.family, "unknown"),
        )
        reg.register(entry)
        registered.append(entry)

    return registered


def format_queue_status_table(
    sweep_path: str | Path,
    store: ArtifactStore,
    *,
    dataset_version: str | None = None,
) -> list[dict[str, Any]]:
    """Print and return formatted queue status rows for Colab Section 3."""
    rows = get_queue_status(sweep_path, store, dataset_version=dataset_version)
    print(
        f"{'RUN_ID':<28} {'STATUS':<12} {'EPOCH':<10} {'BEST_MAP50':<12} {'MIN/EP':<8} {'ETA_H':<8}"
    )
    for r in rows:
        ep = f"{r['epoch']}/{r['total_epochs']}"
        bm = f"{r['best_val_map50']:.4f}" if r["best_val_map50"] is not None else "-"
        mpe = f"{r['minutes_per_epoch']:.2f}" if r["minutes_per_epoch"] is not None else "-"
        eta = f"{r['est_hours_left']:.2f}" if r["est_hours_left"] is not None else "-"
        print(f"{r['run_id']:<28} {r['status']:<12} {ep:<10} {bm:<12} {mpe:<8} {eta:<8}")
    return rows
