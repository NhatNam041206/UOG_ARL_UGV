"""Unified COCO mAP and operating-point evaluation via pycocotools (P3.2)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame
from leafbot.eval.gallery import generate_failure_gallery
from leafbot.eval.negatives import evaluate_negatives
from leafbot.eval.run_record import build_run_record, write_run_record
from leafbot.postprocess.merge import compute_iou

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_AREA_RANGES: list[list[float]] = [
    [0.0, 1e10],
    [0.0, 32.0**2],
    [32.0**2, 96.0**2],
    [96.0**2, 1e10],
]
DEFAULT_REFERENCE_HEIGHT_PX: float = 480.0


def _format_area_ranges_dict(area_ranges: list[list[float]]) -> dict[str, list[float]]:
    return {
        "all": [float(area_ranges[0][0]), float(area_ranges[0][1])],
        "small": [float(area_ranges[1][0]), float(area_ranges[1][1])],
        "medium": [float(area_ranges[2][0]), float(area_ranges[2][1])],
        "large": [float(area_ranges[3][0]), float(area_ranges[3][1])],
    }


def derive_area_ranges_from_coco(
    coco_gt_or_path: str | Path | dict[str, Any],
    *,
    reference_height_px: float | None = DEFAULT_REFERENCE_HEIGHT_PX,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Derive small/medium/large COCO area buckets as terciles of leaf area at frame scale.

    When `reference_height_px` is set (default `480.0` for 640x480 camera frames), each GT
    box area is scaled by `(reference_height_px / img_height)^2` (identity `1.0` for 640x480
    frames). Ignores `ignore=1`/`iscrowd=1` boxes.
    """
    if isinstance(coco_gt_or_path, dict):
        gt_coco = coco_gt_or_path
        source_label = "<in-memory>"
    else:
        gt_path = Path(coco_gt_or_path)
        if not gt_path.is_file():
            raise FileNotFoundError(f"COCO ground-truth file not found: {gt_path}")
        gt_coco = json.loads(gt_path.read_text(encoding="utf-8"))
        source_label = str(gt_path)

    img_heights: dict[int, float] = {
        int(img["id"]): float(img.get("height", 0)) for img in gt_coco.get("images", [])
    }

    areas: list[float] = []
    for ann in gt_coco.get("annotations", []):
        if _is_ignored(ann):
            continue
        bbox = ann.get("bbox", [0.0, 0.0, 0.0, 0.0])
        raw_area = float(ann.get("area") or (float(bbox[2]) * float(bbox[3])))
        if raw_area <= 0.0:
            continue
        img_h = img_heights.get(int(ann["image_id"]), 0.0)
        if reference_height_px is not None and img_h > 0.0:
            scale = float(reference_height_px) / img_h
            areas.append(raw_area * (scale**2))
        else:
            areas.append(raw_area)

    if not areas:
        raise ValueError(
            f"Cannot derive tercile area ranges from {source_label}: no active GT boxes found."
        )

    arr = np.asarray(areas, dtype=np.float64)
    t1_raw, t2_raw = np.percentile(arr, [100.0 / 3.0, 200.0 / 3.0])
    t1 = round(float(t1_raw), 2)
    t2 = round(float(t2_raw), 2)
    if t2 <= t1:
        t2 = round(t1 + 1.0, 2)

    ranges: list[list[float]] = [
        [0.0, 1e10],
        [0.0, t1],
        [t1, t2],
        [t2, 1e10],
    ]
    meta: dict[str, Any] = {
        "source": "derived",
        "source_gt": source_label,
        "method": "terciles_at_frame_scale",
        "reference_height_px": reference_height_px,
        "num_gt_boxes": len(areas),
        "thresholds_px2": [t1, t2],
        "ranges": _format_area_ranges_dict(ranges),
    }
    return ranges, meta


def _is_ignored(ann: dict[str, Any]) -> bool:
    if ann.get("ignore", 0) == 1 or ann.get("iscrowd", 0) == 1:
        return True
    attrs = ann.get("attributes")
    if isinstance(attrs, dict) and attrs.get("ignore") is True:
        return True
    return False


def _xywh_to_xyxy(bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return (float(x), float(y), float(x + w), float(y + h))


def compute_operating_point_pr(
    gt_coco: dict[str, Any],
    predictions: list[dict[str, Any]],
    *,
    operating_threshold: float = 0.55,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute TP, FP, FN, precision, recall, and F1 at an operating score threshold.

    Respects `ignore` regions: ignored GT boxes never count as FN, and unmatched predictions
    overlapping an ignored GT box with IoU >= `iou_threshold` are not penalized as FP.
    """
    gt_by_img: dict[int, list[tuple[tuple[float, float, float, float], bool]]] = {}
    for ann in gt_coco.get("annotations", []):
        img_id = int(ann["image_id"])
        gt_by_img.setdefault(img_id, []).append((_xywh_to_xyxy(ann["bbox"]), _is_ignored(ann)))

    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for pred in predictions:
        if float(pred["score"]) >= operating_threshold:
            preds_by_img.setdefault(int(pred["image_id"]), []).append(pred)

    tp = 0
    fp = 0
    total_active_gt = 0

    all_img_ids = {int(img["id"]) for img in gt_coco.get("images", [])}
    for img_id in all_img_ids:
        img_gts = gt_by_img.get(img_id, [])
        active_gts = [box for box, ign in img_gts if not ign]
        ignore_gts = [box for box, ign in img_gts if ign]
        total_active_gt += len(active_gts)
        matched = [False] * len(active_gts)

        img_preds = sorted(
            preds_by_img.get(img_id, []), key=lambda p: float(p["score"]), reverse=True
        )
        for pred in img_preds:
            pbox = _xywh_to_xyxy(pred["bbox"])
            best_iou = 0.0
            best_idx = -1
            for idx, gbox in enumerate(active_gts):
                if matched[idx]:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0 and best_iou >= iou_threshold:
                matched[best_idx] = True
                tp += 1
            else:
                overlaps_ignore = any(
                    compute_iou(pbox, igbox) >= iou_threshold for igbox in ignore_gts
                )
                if not overlaps_ignore:
                    fp += 1

    fn = total_active_gt - tp
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "operating_threshold": float(operating_threshold),
        "iou_threshold": float(iou_threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_at_op": round(precision, 6),
        "recall_at_op": round(recall, 6),
        "f1_at_op": round(f1, 6),
    }


def _normalize_gt_for_pycocotools(gt_coco: dict[str, Any]) -> dict[str, Any]:
    """Ensure `ignore` annotations are marked `ignore=1, iscrowd=1` for pycocotools."""
    gt_copy = copy.deepcopy(gt_coco)
    gt_copy.setdefault("info", {})
    gt_copy.setdefault("licenses", [])
    for ann in gt_copy.get("annotations", []):
        if _is_ignored(ann):
            ann["ignore"] = 1
            ann["iscrowd"] = 1
        else:
            ann.setdefault("ignore", 0)
            ann.setdefault("iscrowd", 0)
    return gt_copy


def _size_bucket_has_gt(
    gt_coco: dict[str, Any], area_ranges: list[list[float]]
) -> tuple[bool, bool, bool]:
    areas = [
        float(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
        for ann in gt_coco.get("annotations", [])
        if not _is_ignored(ann)
    ]
    has_small = any(area_ranges[1][0] <= a < area_ranges[1][1] for a in areas)
    has_medium = any(area_ranges[2][0] <= a < area_ranges[2][1] for a in areas)
    has_large = any(area_ranges[3][0] <= a < area_ranges[3][1] for a in areas)
    return has_small, has_medium, has_large


def evaluate_coco_dicts(
    gt_coco: dict[str, Any],
    predictions: list[dict[str, Any]],
    *,
    operating_threshold: float = 0.55,
    iou_threshold: float = 0.5,
    area_ranges: list[list[float]] | None = None,
    area_ranges_source: str | None = None,
) -> dict[str, Any]:
    """Evaluate COCO-format detections against COCO-format ground truth via pycocotools."""
    is_default = area_ranges is None
    ranges = DEFAULT_AREA_RANGES if is_default else area_ranges
    ranges_source = "coco_default" if is_default else (area_ranges_source or "custom")
    ranges_dict = _format_area_ranges_dict(ranges)
    gt_norm = _normalize_gt_for_pycocotools(gt_coco)
    active_gt_count = sum(1 for a in gt_norm.get("annotations", []) if not _is_ignored(a))
    has_small, has_medium, has_large = _size_bucket_has_gt(gt_norm, ranges)

    op_stats = compute_operating_point_pr(
        gt_norm,
        predictions,
        operating_threshold=operating_threshold,
        iou_threshold=iou_threshold,
    )

    if active_gt_count == 0 or len(predictions) == 0:
        return {
            "num_images": len(gt_norm.get("images", [])),
            "num_gt": active_gt_count,
            "num_predictions": len(predictions),
            "map_50": 0.0,
            "map_50_95": 0.0,
            "recall_small": 0.0 if has_small else None,
            "recall_medium": 0.0 if has_medium else None,
            "recall_large": 0.0 if has_large else None,
            "area_ranges_source": ranges_source,
            "area_ranges": ranges_dict,
            **op_stats,
            "pr_curve": {"recall": [], "precision": []},
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_norm
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(copy.deepcopy(predictions))
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.params.areaRng = ranges
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = evaluator.stats
    map_50_95 = max(0.0, float(stats[0]))
    map_50 = max(0.0, float(stats[1]))
    recall_small = float(stats[9]) if has_small and stats[9] >= 0.0 else None
    recall_medium = float(stats[10]) if has_medium and stats[10] >= 0.0 else None
    recall_large = float(stats[11]) if has_large and stats[11] >= 0.0 else None

    # Extract IoU=0.50 precision-recall curve (iou index 0, all-area index 0, maxDets=100 index 2)
    prec_arr = evaluator.eval["precision"][0, :, 0, 0, 2]
    rec_thrs = evaluator.params.recThrs
    valid_mask = prec_arr >= 0.0
    pr_recall = [round(float(r), 4) for r in rec_thrs[valid_mask]]
    pr_precision = [round(float(p), 4) for p in prec_arr[valid_mask]]

    return {
        "num_images": len(gt_norm.get("images", [])),
        "num_gt": active_gt_count,
        "num_predictions": len(predictions),
        "map_50": round(map_50, 6),
        "map_50_95": round(map_50_95, 6),
        "recall_small": round(recall_small, 6) if recall_small is not None else None,
        "recall_medium": round(recall_medium, 6) if recall_medium is not None else None,
        "recall_large": round(recall_large, 6) if recall_large is not None else None,
        "area_ranges_source": ranges_source,
        "area_ranges": ranges_dict,
        **op_stats,
        "pr_curve": {"recall": pr_recall, "precision": pr_precision},
    }


def _save_pr_curve_plot(pr_curve: dict[str, list[float]], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    rec = pr_curve.get("recall", [])
    prec = pr_curve.get("precision", [])
    if rec and prec:
        ax.plot(rec, prec, linewidth=2.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_detector_on_coco(
    cfg: PipelineConfig,
    coco_gt_path: str | Path,
    images_root: str | Path,
    out_dir: str | Path,
    *,
    split: str = "val",
    allow_test_freeze: bool = False,
    manifest_path: str | Path | None = None,
    negatives_dir: str | Path | None = None,
    dataset_version: str = "synthetic",
    top_n_gallery: int = 10,
    area_ranges: list[list[float]] | None = None,
    area_ranges_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run the unified `Pipeline` over a COCO dataset split and write full eval artifacts.

    Writes `run.json`, `detections.json`, `metrics.json`, `pr_curve.png`, and `failures/`
    into `out_dir`. Refuses `split="test"` unless `allow_test_freeze=True` (phase P9 rule).
    """
    if split == "test" and not allow_test_freeze:
        raise PermissionError(
            "Evaluation on the held-out 'test' split is forbidden before phase P9 freeze. "
            "Use split='val' for all tuning and comparisons."
        )
    if area_ranges is not None and area_ranges_from is not None:
        raise ValueError("Specify at most one of `area_ranges` or `area_ranges_from`.")

    area_ranges_meta: dict[str, Any] | None = None
    resolved_area_ranges = area_ranges
    resolved_area_source: str | None = None
    if area_ranges_from is not None:
        resolved_area_ranges, area_ranges_meta = derive_area_ranges_from_coco(area_ranges_from)
        resolved_area_source = "derived"

    gt_path = Path(coco_gt_path)
    if not gt_path.is_file():
        raise FileNotFoundError(f"COCO ground-truth file not found: {gt_path}")
    gt_coco = json.loads(gt_path.read_text(encoding="utf-8"))

    img_root = Path(images_root)
    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Instantiate unified Pipeline once so detector loads once and uses identical stage configs
    eval_cfg = cfg.model_copy(deep=True)
    eval_cfg.sinks = []
    eval_cfg.mode = "sync"
    pipeline = Pipeline(eval_cfg)

    predictions: list[dict[str, Any]] = []
    try:
        for idx, img_entry in enumerate(gt_coco.get("images", [])):
            img_id = int(img_entry["id"])
            file_name = str(img_entry["file_name"])
            img_path = img_root / file_name
            if not img_path.is_file():
                raise FileNotFoundError(f"Dataset image not found: {img_path}")
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Failed to decode image: {img_path}")

            frame = Frame(
                image=image,
                frame_id=idx,
                timestamp=float(idx),
                session_id=split,
                camera_id="eval",
                meta={"source_path": str(img_path), "coco_image_id": img_id},
            )
            result = pipeline.process_frame(frame)
            for det in result.detections:
                x1, y1, x2, y2 = det.box_xyxy
                score = det.score_cal if det.score_cal is not None else det.score_raw
                predictions.append(
                    {
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [
                            round(float(x1), 2),
                            round(float(y1), 2),
                            round(float(max(0.0, x2 - x1)), 2),
                            round(float(max(0.0, y2 - y1)), 2),
                        ],
                        "score": round(float(score), 6),
                    }
                )
    finally:
        pipeline.close()

    det_info = pipeline.detector.info()
    weights_hash = str(det_info.get("weights_hash") or "none")
    backend_name = str(det_info.get("name") or eval_cfg.detector.type)

    metrics = evaluate_coco_dicts(
        gt_coco,
        predictions,
        operating_threshold=eval_cfg.confidence.accept_threshold,
        area_ranges=resolved_area_ranges,
        area_ranges_source=resolved_area_source,
    )
    if area_ranges_meta is not None:
        metrics["area_ranges_meta"] = area_ranges_meta
    metrics["backend"] = backend_name
    metrics["split"] = split
    metrics["dataset_version"] = dataset_version

    # Optional slice metrics from manifest.csv (P3.3)
    if manifest_path is not None:
        from leafbot.eval.slices import evaluate_slices

        metrics["slices"] = evaluate_slices(
            gt_coco,
            predictions,
            manifest_path=manifest_path,
            operating_threshold=eval_cfg.confidence.accept_threshold,
            area_ranges=resolved_area_ranges,
        )
    else:
        metrics["slices"] = {}

    # Optional negative-set FP/image evaluation (P3.3)
    if negatives_dir is not None:
        metrics["negatives"] = evaluate_negatives(
            eval_cfg,
            negatives_dir,
            operating_threshold=eval_cfg.confidence.accept_threshold,
        )
    else:
        metrics["negatives"] = None

    # Write provenance run.json (P3.6)
    run_record = build_run_record(
        eval_cfg,
        weights_hash=weights_hash,
        dataset_version=dataset_version,
        run_kind="eval",
        extra={"backend": backend_name, "split": split, "coco_gt": str(gt_path)},
    )
    write_run_record(run_dir, run_record)

    # Write detections.json, metrics.json, pr_curve.png, and failures gallery
    (run_dir / "detections.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_pr_curve_plot(
        metrics["pr_curve"],
        run_dir / "pr_curve.png",
        title=f"PR Curve ({backend_name}, mAP@0.5={metrics['map_50']:.3f})",
    )
    if top_n_gallery > 0:
        generate_failure_gallery(
            gt_coco,
            predictions,
            images_root=img_root,
            out_dir=run_dir / "failures",
            operating_threshold=eval_cfg.confidence.accept_threshold,
            top_n=top_n_gallery,
        )

    return metrics
