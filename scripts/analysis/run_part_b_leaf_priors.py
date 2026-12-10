"""Phase R3 Part B analysis runner: TP/FP leaf-ness feature statistics on wsl_v2 train & val.

Strictly NO training, NO model changes, and NO access to the locked test split.
Thresholds are chosen on TRAIN-split detections only and evaluated on VAL.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from leafbot.confidence.calibrate import load_calibrator  # noqa: E402
from leafbot.core.config import PostprocessConfig  # noqa: E402
from leafbot.core.registry import DETECTORS, register_builtin_plugins  # noqa: E402
from leafbot.core.types import Frame  # noqa: E402
from leafbot.postprocess.filters import apply_postprocess  # noqa: E402
from scripts.analysis.leaf_priors_features import (  # noqa: E402
    FEATURE_NAMES,
    _extract_color_features,
    _extract_shape_features,
    _extract_texture_features,
    apply_rule_metrics,
    clip_box_xyxy,
    compute_auroc,
    extract_box_leaf_features,
    fit_simple_rule_on_train,
    match_predictions_to_gt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_ARTIFACT_ROOT = Path(
    os.environ.get("ARTIFACT_ROOT", str(Path.home() / "leafbot-run" / "artifacts"))
)
DEFAULT_DATA_ROOT = _ARTIFACT_ROOT / "data" / "training" / "wsl_v2"
DEFAULT_OV_XML = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "exports" / "yolo26n_512" / "ov_int8" / "model.xml"
)
DEFAULT_OV_CAL = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "eval" / "yolo26n_512_ov_int8" / "calibrator.json"
)
DEFAULT_Y11_ONNX = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "model.onnx"
DEFAULT_Y11_CAL = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "calibrator.json"
DEFAULT_OUT_DIR = _ARTIFACT_ROOT / "runs" / "r3_leaf_priors"
DEFAULT_FIG_DIR = REPO_ROOT / "docs" / "research" / "figures"


def _load_coco_split(coco_path: Path) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], int]:
    """Load COCO train or val split only (refuses test split unconditionally)."""
    if "test" in coco_path.name.lower():
        raise PermissionError(f"Refusing to touch locked test split: {coco_path}")
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    gt_by_img: dict[int, list[list[float]]] = {}
    total_active_gt = 0
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        gt_by_img.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
        total_active_gt += 1

    gt_arrays = {img_id: np.asarray(boxes, dtype=np.float64) for img_id, boxes in gt_by_img.items()}
    return coco["images"], gt_arrays, total_active_gt


def _image_source_tag(file_name: str) -> str:
    if "__" in file_name:
        src = file_name.split("__")[0]
        if src == "bracot":
            if "20190831" in file_name:
                return "bracot_20190831"
            if "20191208" in file_name:
                return "bracot_20191208"
        return src
    return "other"


def _build_detectors(
    y11_onnx: Path,
    y11_cal: Path,
    ov_xml: Path,
    ov_cal: Path,
    *,
    use_cuda_for_onnx: bool = False,
) -> dict[str, tuple[Any, Any]]:
    register_builtin_plugins()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_cuda_for_onnx
        else ["CPUExecutionProvider"]
    )
    y11_det = DETECTORS.create(
        "onnx",
        {
            "type": "onnx",
            "weights": str(y11_onnx),
            "imgsz": 640,
            "conf": 0.25,
            "providers": providers,
            "precision": "fp32",
        },
    )
    y11_det.load({})

    ov_det = DETECTORS.create(
        "openvino",
        {
            "type": "openvino",
            "weights": str(ov_xml),
            "imgsz": 512,
            "conf": 0.25,
            "device": "CPU",
            "performance_hint": "LATENCY",
            "num_threads": 6,
            "precision": "int8",
        },
    )
    ov_det.load({})

    return {
        "yolo11n_640_ort": (y11_det, load_calibrator(y11_cal)),
        "yolo26n_512_ov_int8": (ov_det, load_calibrator(ov_cal)),
    }


def _collect_split_records(
    coco_path: Path,
    images_dir: Path,
    detectors: dict[str, tuple[Any, Any]],
    *,
    split_name: str,
    max_images: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], int, dict[str, int]]:
    images, gt_arrays, total_gt = _load_coco_split(coco_path)
    if max_images is not None and max_images < len(images):
        step = len(images) / float(max_images)
        images = [images[int(i * step)] for i in range(max_images)]
        total_gt = sum(len(gt_arrays.get(int(im["id"]), [])) for im in images)

    post_cfg = PostprocessConfig(min_box_px=24, nms_iou=0.6)
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in detectors}
    gt_by_source: Counter[str] = Counter()

    t0 = time.perf_counter()
    for idx, im in enumerate(images):
        img_id = int(im["id"])
        fn = str(im["file_name"])
        src_tag = _image_source_tag(fn)
        gt_boxes = gt_arrays.get(img_id, np.zeros((0, 4), dtype=np.float64))
        gt_by_source[src_tag] += len(gt_boxes)

        img = cv2.imread(str(images_dir / fn), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode image: {images_dir / fn}")
        frame = Frame(
            image=img,
            frame_id=idx,
            timestamp=float(idx),
            session_id=split_name,
            camera_id=src_tag,
        )

        for model_name, (det, cal) in detectors.items():
            dets = det.detect([frame])[0]
            dets = apply_postprocess(dets, frame, post_cfg)
            if not dets:
                continue
            pred_boxes = np.asarray([d.box_xyxy for d in dets], dtype=np.float64)
            raw_scores = np.asarray([d.score_raw for d in dets], dtype=np.float64)
            cal_scores = np.asarray(
                [float(cal.predict_one(float(s))) for s in raw_scores], dtype=np.float64
            )
            matches = match_predictions_to_gt(pred_boxes, cal_scores, gt_boxes, iou_threshold=0.5)
            for d, raw_s, cal_s, m in zip(dets, raw_scores, cal_scores, matches, strict=True):
                feats = extract_box_leaf_features(img, d.box_xyxy)
                records[model_name].append(
                    {
                        "image_id": img_id,
                        "source": src_tag,
                        "score_raw": round(float(raw_s), 5),
                        "score_cal": round(float(cal_s), 5),
                        "is_tp": m.is_tp,
                        "fp_type": m.fp_type,
                        "max_iou": m.max_iou,
                        **feats,
                    }
                )

        if (idx + 1) % 250 == 0 or (idx + 1) == len(images):
            elapsed = time.perf_counter() - t0
            print(f"[{split_name}] {idx + 1}/{len(images)} images ({elapsed:.1f}s)", flush=True)

    return records, total_gt, dict(gt_by_source)


def _benchmark_feature_cpu_cost(
    coco_val_path: Path,
    images_dir: Path,
    val_records: list[dict[str, Any]],
    *,
    n_crops: int = 200,
) -> dict[str, float]:
    """Measure per-box CPU latency (ms) by feature group on real val leaf boxes."""
    coco = json.loads(coco_val_path.read_text(encoding="utf-8"))
    id_to_fn = {int(im["id"]): str(im["file_name"]) for im in coco["images"]}
    crops: list[tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int]]] = []
    seen_imgs: dict[int, np.ndarray] = {}

    for rec in val_records:
        if len(crops) >= n_crops:
            break
        img_id = int(rec["image_id"])
        if img_id not in seen_imgs:
            img = cv2.imread(str(images_dir / id_to_fn[img_id]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            seen_imgs[img_id] = img
        img = seen_imgs[img_id]
        h, w = img.shape[:2]
        # Synthetic realistic box around center scaled by box_area_ratio if coords not stored
        side = max(
            32, min(min(h, w), int(round(np.sqrt(max(0.01, rec["box_area_ratio"]) * h * w))))
        )
        x1 = max(0, (w - side) // 2)
        y1 = max(0, (h - side) // 2)
        clipped = clip_box_xyxy((float(x1), float(y1), float(x1 + side), float(y1 + side)), (h, w))
        crops.append((img[clipped[1] : clipped[3], clipped[0] : clipped[2]], clipped, (h, w)))

    def _time_fn(fn: Any) -> float:
        for c, cl, hw in crops[:20]:
            fn(c, cl, hw)
        t0 = time.perf_counter()
        for c, cl, hw in crops:
            fn(c, cl, hw)
        return round((time.perf_counter() - t0) * 1000.0 / max(1, len(crops)), 4)

    color_ms = _time_fn(lambda c, _cl, _hw: _extract_color_features(c))
    texture_ms = _time_fn(lambda c, _cl, _hw: _extract_texture_features(c))
    shape_ms = _time_fn(lambda c, cl, hw: _extract_shape_features(c, cl, hw))
    total_ms = round(color_ms + texture_ms + shape_ms, 4)
    return {
        "n_crops": len(crops),
        "color_ms_per_box": color_ms,
        "texture_ms_per_box": texture_ms,
        "shape_ms_per_box": shape_ms,
        "all_23_ms_per_box": total_ms,
        "all_23_ms_for_5_boxes": round(total_ms * 5.0, 4),
    }


def _summarize_regime(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    *,
    total_val_gt: int,
    score_floor: float | None,
) -> dict[str, Any]:
    if score_floor is not None:
        tr = [r for r in train_recs if r["score_cal"] >= score_floor]
        va = [r for r in val_recs if r["score_cal"] >= score_floor]
    else:
        tr = train_recs
        va = val_recs

    tr_labels = np.asarray([1 if r["is_tp"] else 0 for r in tr], dtype=np.int32)
    va_labels = np.asarray([1 if r["is_tp"] else 0 for r in va], dtype=np.int32)
    va_types = Counter(r["fp_type"] for r in va)
    tr_types = Counter(r["fp_type"] for r in tr)

    bg_mask = np.asarray(
        [r["is_tp"] or r["fp_type"] == "background_non_gt" for r in va], dtype=bool
    )
    bg_labels = va_labels[bg_mask]
    coffee_tp_mask = np.asarray(
        [
            r["is_tp"] and (r["source"].startswith("rocole") or r["source"].startswith("bracot"))
            for r in va
        ],
        dtype=bool,
    )

    feature_stats: dict[str, Any] = {}
    for feat in (*FEATURE_NAMES, "score_cal"):
        tr_vals = np.asarray([float(r[feat]) for r in tr], dtype=np.float64)
        va_vals = np.asarray([float(r[feat]) for r in va], dtype=np.float64)

        tp_va = va_vals[va_labels == 1]
        fp_va = va_vals[va_labels == 0]
        bg_va = va_vals[np.asarray([r["fp_type"] == "background_non_gt" for r in va], dtype=bool)]

        val_auroc = compute_auroc(va_vals, va_labels)
        val_auroc_bg = compute_auroc(va_vals[bg_mask], bg_labels) if np.any(bg_labels == 0) else 0.5

        rule98 = fit_simple_rule_on_train(tr_vals, tr_labels, min_tp_retention=0.98)
        eval98 = apply_rule_metrics(
            va_vals,
            va_labels,
            direction=rule98["direction"],
            threshold=rule98["threshold"],
            total_gt=total_val_gt,
        )
        rule95 = fit_simple_rule_on_train(tr_vals, tr_labels, min_tp_retention=0.95)
        eval95 = apply_rule_metrics(
            va_vals,
            va_labels,
            direction=rule95["direction"],
            threshold=rule95["threshold"],
            total_gt=total_val_gt,
        )
        # Check coffee-field TP retention under the 98% train rule
        if np.any(coffee_tp_mask):
            c_vals = va_vals[coffee_tp_mask]
            c_keep = (
                (c_vals >= rule98["threshold"])
                if rule98["direction"] == ">="
                else (c_vals <= rule98["threshold"])
            )
            coffee_ret98 = round(float(np.mean(c_keep) * 100.0), 2)
        else:
            coffee_ret98 = 100.0

        def _dist(arr: np.ndarray) -> dict[str, float]:
            if arr.size == 0:
                return {"median": 0.0, "p25": 0.0, "p75": 0.0, "mean": 0.0}
            return {
                "median": round(float(np.median(arr)), 4),
                "p25": round(float(np.percentile(arr, 25)), 4),
                "p75": round(float(np.percentile(arr, 75)), 4),
                "mean": round(float(np.mean(arr)), 4),
            }

        feature_stats[feat] = {
            "val_tp_dist": _dist(tp_va),
            "val_fp_dist": _dist(fp_va),
            "val_bg_fp_dist": _dist(bg_va),
            "val_auroc_all_fp": round(val_auroc, 4),
            "val_auroc_abs_effect": round(abs(val_auroc - 0.5), 4),
            "val_auroc_bg_fp": round(val_auroc_bg, 4),
            "val_auroc_bg_abs_effect": round(abs(val_auroc_bg - 0.5), 4),
            "rule_98_train": rule98,
            "rule_98_val": {**eval98, "coffee_field_tp_retention_pct": coffee_ret98},
            "rule_95_train": rule95,
            "rule_95_val": eval95,
        }

    # BRACOT val slice counts
    bracot_val = [r for r in va if r["source"].startswith("bracot")]
    bracot_0831 = [r for r in va if r["source"] == "bracot_20190831"]

    return {
        "score_floor": score_floor,
        "train_counts": dict(tr_types),
        "val_counts": dict(va_types),
        "val_total_gt": total_val_gt,
        "bracot_val_counts": dict(Counter(r["fp_type"] for r in bracot_val)),
        "bracot_20190831_val_counts": dict(Counter(r["fp_type"] for r in bracot_0831)),
        "features": feature_stats,
    }


def _make_figures(
    summary: dict[str, Any],
    val_records_by_model: dict[str, list[dict[str, Any]]],
    fig_dir: Path,
) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # Figure 1: Feature AUROC comparison (TP vs All FP and TP vs Background-Only FP, conf >= 0.25)
    f_list = list(FEATURE_NAMES)
    m_ov = summary["models"]["yolo26n_512_ov_int8"]["conf_0.25"]["features"]
    m_11 = summary["models"]["yolo11n_640_ort"]["conf_0.25"]["features"]

    # Sort by YOLO26n max(|AUROC-0.5| on bg FP, |AUROC-0.5| on all FP)
    f_sorted = sorted(
        f_list,
        key=lambda f: max(m_ov[f]["val_auroc_bg_abs_effect"], m_ov[f]["val_auroc_abs_effect"]),
    )
    y = np.arange(len(f_sorted))
    h = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
    for ax, key, title in (
        (axes[0], "val_auroc_all_fp", "TP vs All Val FPs (mostly duplicate/partial)"),
        (axes[1], "val_auroc_bg_fp", "TP vs Background-Only Val FPs (IoU < 0.1)"),
    ):
        v_ov = [max(m_ov[f][key], 1.0 - m_ov[f][key]) for f in f_sorted]
        v_11 = [max(m_11[f][key], 1.0 - m_11[f][key]) for f in f_sorted]
        ax.barh(y + h / 2, v_ov, height=h, label="YOLO26n 512 OV INT8", color="#2a7f62")
        ax.barh(y - h / 2, v_11, height=h, label="YOLO11n 640 ORT FP32", color="#4c78a8")
        ax.axvline(0.5, color="#888", linestyle="--", linewidth=1)
        ax.axvline(0.65, color="#d62728", linestyle=":", linewidth=1, label="0.65 weak-signal ref")
        ax.set_xlim(0.45, 0.85)
        ax.set_xlabel("Directional AUROC (folded >= 0.5)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(f_sorted)
    fig.suptitle(
        "Phase R3 Part B: Per-Box Handcrafted Prior Separation on wsl_v2 Val (conf >= 0.25)",
        y=0.995,
    )
    fig.tight_layout()
    p1 = fig_dir / "r3_feature_auroc_comparison.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    paths.append(p1)

    # Figure 2: TP vs Partial/Dup FP vs Background FP distributions (YOLO26n 512 OV INT8)
    top_feats = [
        ("exg_frac", "ExG > 20 Fraction"),
        ("lab_a_mean", "CIE Lab a* Mean (<0 = green)"),
        ("hsv_foliage_frac", "HSV Foliage Fraction (green+yellow)"),
        ("orient_coherence", "Structure-Tensor Coherence"),
        ("green_fill_ratio", "Cleaned ExG Fill Ratio"),
        ("blob_solidity", "Largest Green Blob Solidity"),
    ]
    recs = val_records_by_model["yolo26n_512_ov_int8"]
    tp_r = [r for r in recs if r["fp_type"] == "tp"]
    dp_r = [r for r in recs if r["fp_type"] in ("duplicate", "partial_or_mislocalized")]
    bg_r = [r for r in recs if r["fp_type"] == "background_non_gt"]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for ax, (fname, label) in zip(axes.flat, top_feats, strict=True):
        a_tp = [r[fname] for r in tp_r]
        a_dp = [r[fname] for r in dp_r]
        a_bg = [r[fname] for r in bg_r]
        bins = np.linspace(
            float(np.percentile(a_tp + a_dp + a_bg, 1)),
            float(np.percentile(a_tp + a_dp + a_bg, 99)),
            24,
        )
        ax.hist(
            a_tp, bins=bins, density=True, alpha=0.55, label=f"TP (n={len(tp_r)})", color="#2a7f62"
        )
        ax.hist(
            a_dp,
            bins=bins,
            density=True,
            alpha=0.45,
            label=f"Dup/Partial FP (n={len(dp_r)})",
            color="#f58518",
        )
        ax.hist(
            a_bg,
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"Bg-Only FP (n={len(bg_r)})",
            color="#e45756",
        )
        ax.set_title(label)
        ax.set_ylabel("Density")
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle(
        "YOLO26n 512 OV INT8 on wsl_v2 Val: TP vs FP Subtype Feature Distributions", y=0.99
    )
    fig.tight_layout()
    p2 = fig_dir / "r3_tp_fp_distributions.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    paths.append(p2)

    # Figure 3: FP Subtype Breakdown + Train-Chosen Rule P/R Trade-off on Val
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bar_labels = [
        "Y26n\nconf>=0.25",
        "Y26n\ncal>=0.55",
        "Y11n\nconf>=0.25",
        "Y11n\ncal>=0.55",
    ]
    sub_keys = [
        ("yolo26n_512_ov_int8", "conf_0.25"),
        ("yolo26n_512_ov_int8", "cal_0.55"),
        ("yolo11n_640_ort", "conf_0.25"),
        ("yolo11n_640_ort", "cal_0.55"),
    ]
    dup_vals, par_vals, bg_vals = [], [], []
    for mn, rk in sub_keys:
        c = summary["models"][mn][rk]["val_counts"]
        tot_fp = max(
            1,
            c.get("duplicate", 0)
            + c.get("partial_or_mislocalized", 0)
            + c.get("background_non_gt", 0),
        )
        dup_vals.append(c.get("duplicate", 0) / tot_fp * 100.0)
        par_vals.append(c.get("partial_or_mislocalized", 0) / tot_fp * 100.0)
        bg_vals.append(c.get("background_non_gt", 0) / tot_fp * 100.0)

    x = np.arange(len(bar_labels))
    ax_l.bar(x, dup_vals, label="Duplicate (IoU>=0.5)", color="#4c78a8")
    ax_l.bar(
        x, par_vals, bottom=dup_vals, label="Partial / Mislocalized (0.1..0.5)", color="#f58518"
    )
    ax_l.bar(
        x,
        bg_vals,
        bottom=np.array(dup_vals) + np.array(par_vals),
        label="Background / Unlabeled (IoU<0.1)",
        color="#e45756",
    )
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(bar_labels)
    ax_l.set_ylabel("Share of Val FPs (%)")
    ax_l.set_title("Val FP Taxonomy (Mostly Partial/Duplicate Boxes)")
    ax_l.legend(fontsize=7.5, loc="lower right")

    # Right panel: Val FP reduction vs TP recall drop for top features (98% -> 95% rules)
    show_feats = [
        "score_cal",
        "box_area_ratio",
        "exg_frac",
        "lab_a_mean",
        "hsv_foliage_frac",
        "green_fill_ratio",
        "blob_solidity",
        "orient_coherence",
        "vein_response",
    ]
    for f in show_feats:
        r98 = m_ov[f]["rule_98_val"]
        r95 = m_ov[f]["rule_95_val"]
        color = "#d62728" if f == "score_cal" else "#2a7f62"
        ax_r.plot(
            [-r98["delta_recall"] * 100.0, -r95["delta_recall"] * 100.0],
            [r98["fp_reduction_pct"], r95["fp_reduction_pct"]],
            marker="o",
            linewidth=1.4,
            color=color,
            alpha=0.85,
        )
        ax_r.annotate(
            f,
            (-r95["delta_recall"] * 100.0 + 0.08, r95["fp_reduction_pct"] + 0.4),
            fontsize=7.5,
        )
    ax_r.set_xlabel("Val Recall Drop (percentage points, lower is safer)")
    ax_r.set_ylabel("Val FP Reduction (%)")
    ax_r.set_title("YOLO26n 512 OV INT8: Train-Fitted Rules on Val (98% -> 95% TP targets)")
    fig.tight_layout()
    p3 = fig_dir / "r3_fp_breakdown_and_tradeoff.png"
    fig.savefig(p3, dpi=130)
    plt.close(fig)
    paths.append(p3)

    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase R3 Part B train/val leaf-prior analysis."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--y11-onnx", type=Path, default=DEFAULT_Y11_ONNX)
    parser.add_argument("--y11-cal", type=Path, default=DEFAULT_Y11_CAL)
    parser.add_argument("--ov-xml", type=Path, default=DEFAULT_OV_XML)
    parser.add_argument("--ov-cal", type=Path, default=DEFAULT_OV_CAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--use-cuda-onnx", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = args.data_root / "images"
    coco_train = args.data_root / "coco_train.json"
    coco_val = args.data_root / "coco_val.json"

    print("Loading detectors for TRAIN split...", flush=True)
    tr_dets = _build_detectors(
        args.y11_onnx, args.y11_cal, args.ov_xml, args.ov_cal, use_cuda_for_onnx=args.use_cuda_onnx
    )
    train_records, train_gt, train_gt_by_src = _collect_split_records(
        coco_train, images_dir, tr_dets, split_name="train", max_images=args.max_train
    )

    print("Loading CPU detectors for VAL split...", flush=True)
    va_dets = _build_detectors(
        args.y11_onnx, args.y11_cal, args.ov_xml, args.ov_cal, use_cuda_for_onnx=False
    )
    val_records, val_gt, val_gt_by_src = _collect_split_records(
        coco_val, images_dir, va_dets, split_name="val"
    )

    cpu_cost = _benchmark_feature_cpu_cost(
        coco_val, images_dir, val_records["yolo26n_512_ov_int8"], n_crops=200
    )

    summary: dict[str, Any] = {
        "data_root": str(args.data_root),
        "train_total_gt": train_gt,
        "val_total_gt": val_gt,
        "train_gt_by_source": train_gt_by_src,
        "val_gt_by_source": val_gt_by_src,
        "feature_cpu_cost": cpu_cost,
        "models": {},
    }
    for model_name in ("yolo11n_640_ort", "yolo26n_512_ov_int8"):
        summary["models"][model_name] = {
            "conf_0.25": _summarize_regime(
                train_records[model_name],
                val_records[model_name],
                total_val_gt=val_gt,
                score_floor=None,
            ),
            "cal_0.55": _summarize_regime(
                train_records[model_name],
                val_records[model_name],
                total_val_gt=val_gt,
                score_floor=0.55,
            ),
        }

    out_json = args.out_dir / "part_b_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figs = _make_figures(summary, val_records, args.fig_dir)
    print(f"Wrote {out_json}", flush=True)
    print("Generated figures:", [str(p) for p in figs], flush=True)
    print("Feature CPU cost:", json.dumps(cpu_cost), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
