"""Fit and evaluate training-free LeafnessGuard weights & thresholds (Phase GUARD).

Strict zero-leakage protocol (AC-GUARD-05):
  - `--fit`: fits logistic combination weights & `(tau_reject, tau_accept)` strictly on
    `wsl_v2` TRAIN detections (TP vs FP at operating threshold 0.55) + Part C negatives
    DEV half (`split == "dev"`, groups `easy` + `hard`). Refuses `val` or `test`.
  - `--eval-dev-val`: measures before/after FPPI on negatives DEV (`easy`, `hard`,
    `other_plant`) and full detection/coffee-retention metrics on `wsl_v2` VAL.
  - `--bench-cpu`: measures guard CPU latency for 5 boxes/frame at 640x480.
  - `--eval-test-once`: ONE-SHOT locked evaluation on negatives TEST half (`split == "test"`)
    protected by a lock file so it can only run once on the single chosen config.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from leafbot.confidence.calibrate import load_calibrator
from leafbot.confidence.leafness_guard import LeafnessGuard, LeafnessGuardConfig
from leafbot.core.config import PostprocessConfig
from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Detection, Frame
from leafbot.eval.coco_eval import evaluate_coco_dicts
from leafbot.postprocess.filters import apply_postprocess
from scripts.analysis.leaf_priors_features import match_predictions_to_gt

REPO_ROOT = Path(__file__).resolve().parents[1]
_ARTIFACT_ROOT = Path(
    os.environ.get("ARTIFACT_ROOT", str(Path.home() / "leafbot-run" / "artifacts"))
)
DEFAULT_DATA_ROOT = _ARTIFACT_ROOT / "data" / "training" / "wsl_v2"
DEFAULT_NEG_ROOT = Path(
    os.environ.get("LEAFBOT_NEGATIVES_ROOT", str(REPO_ROOT.parent / "datasets_v2" / "negatives"))
)
DEFAULT_MANIFEST = REPO_ROOT / "datasets" / "negatives_manifest.csv"
DEFAULT_OV_XML = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "exports" / "yolo26n_512" / "ov_int8" / "model.xml"
)
DEFAULT_OV_CAL = (
    _ARTIFACT_ROOT / "runs" / "bench_i1" / "eval" / "yolo26n_512_ov_int8" / "calibrator.json"
)
DEFAULT_Y11_ONNX = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "model.onnx"
DEFAULT_Y11_CAL = REPO_ROOT / "models" / "yolo11n_wsl_v2" / "calibrator.json"
DEFAULT_OUT_DIR = _ARTIFACT_ROOT / "runs" / "guard_eval"


def wilson_ci_95(successes: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def garwood_fppi_ci_95(total_fp: int, n_images: int) -> list[float]:
    if n_images <= 0:
        return [0.0, 0.0]
    lo = 0.0 if total_fp == 0 else float(0.5 * chi2.ppf(0.025, 2 * total_fp) / n_images)
    hi = float(0.5 * chi2.ppf(0.975, 2 * (total_fp + 1)) / n_images)
    return [round(lo, 4), round(hi, 4)]


def summarize_fppi(counts: list[int]) -> dict[str, Any]:
    n = len(counts)
    tot = int(sum(counts))
    zeros = int(sum(1 for c in counts if c == 0))
    tnr = zeros / max(1, n)
    return {
        "n_images": n,
        "total_fp_boxes": tot,
        "fppi": round(tot / max(1, n), 4),
        "fppi_ci95": garwood_fppi_ci_95(tot, n),
        "empty_tnr": round(tnr, 4),
        "empty_tnr_ci95": wilson_ci_95(zeros, n),
        "image_fpr": round(1.0 - tnr, 4),
        "max_boxes_single_image": int(max(counts)) if counts else 0,
    }


def _load_coco_split(coco_path: Path) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    if "test" in coco_path.name.lower():
        raise PermissionError(f"Refusing to read locked wsl_v2 test split: {coco_path}")
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    gt_by_img: dict[int, list[list[float]]] = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w > 0 and h > 0:
            gt_by_img.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
    return coco, {k: np.asarray(v, dtype=np.float64) for k, v in gt_by_img.items()}


def _build_detectors(
    y11_onnx: Path,
    y11_cal: Path,
    ov_xml: Path,
    ov_cal: Path,
    *,
    use_cuda_onnx: bool = False,
) -> dict[str, tuple[Any, Any]]:
    register_builtin_plugins()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_cuda_onnx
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


def _collect_fit_samples(
    data_root: Path,
    neg_root: Path,
    manifest_path: Path,
    detectors: dict[str, tuple[Any, Any]],
    *,
    accept_threshold: float = 0.55,
    max_train_images: int | None = None,
) -> list[dict[str, Any]]:
    """Extract guard feature rows strictly from wsl_v2 TRAIN + negatives DEV (non-leaf)."""
    coco_train_path = data_root / "coco_train.json"
    images_dir = data_root / "images"
    coco_train, gt_by_img = _load_coco_split(coco_train_path)
    images = coco_train["images"]
    if max_train_images is not None and max_train_images < len(images):
        step = len(images) / float(max_train_images)
        images = [images[int(i * step)] for i in range(max_train_images)]

    post_cfg = PostprocessConfig(min_box_px=24, nms_iou=0.6)
    extractor = LeafnessGuard(LeafnessGuardConfig(enabled=True, use_temporal=False))
    rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for idx, im in enumerate(images):
        img_id = int(im["id"])
        fn = str(im["file_name"])
        src = fn.split("__")[0] if "__" in fn else "other"
        is_coffee_field = src in ("rocole", "bracot")
        gt_boxes = gt_by_img.get(img_id, np.zeros((0, 4), dtype=np.float64))

        img = cv2.imread(str(images_dir / fn), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frame = Frame(
            image=img, frame_id=idx, timestamp=float(idx), session_id="train", camera_id=src
        )

        for mn, (det, cal) in detectors.items():
            dets = apply_postprocess(det.detect([frame])[0], frame, post_cfg)
            op_dets: list[Detection] = []
            for d in dets:
                d.score_cal = float(cal.predict_one(d.score_raw))
                if d.score_cal >= accept_threshold:
                    op_dets.append(d)
            if not op_dets:
                continue
            p_boxes = np.asarray([d.box_xyxy for d in op_dets], dtype=np.float64)
            p_scores = np.asarray([float(d.score_cal) for d in op_dets], dtype=np.float64)
            matches = match_predictions_to_gt(p_boxes, p_scores, gt_boxes, iou_threshold=0.5)
            for d, m in zip(op_dets, matches, strict=True):
                f = extractor.extract_features(d, frame)
                rows.append(
                    {
                        "model": mn,
                        "origin": "wsl_train",
                        "is_coffee_field": is_coffee_field,
                        "label": 1 if m.is_tp else 0,
                        "det_score": f.det_score,
                        "box_score": f.box_score,
                        "color_score": f.color_score,
                        "texture_score": f.texture_score,
                    }
                )
        if (idx + 1) % 300 == 0 or (idx + 1) == len(images):
            print(
                f"[fit/train] {idx + 1}/{len(images)} ({time.perf_counter() - t0:.1f}s)", flush=True
            )

    # Negatives DEV half (strictly easy + hard non-leaf; never other_plant, never test!)
    dev_rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "dev" and r["group"] in ("easy", "hard"):
                dev_rows.append(r)

    t1 = time.perf_counter()
    for idx, r in enumerate(dev_rows):
        if r["split"] != "dev":
            raise PermissionError("Refusing non-dev negative split during fitting.")
        img = cv2.imread(str(neg_root / r["rel_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frame = Frame(
            image=img,
            frame_id=idx,
            timestamp=float(idx),
            session_id="neg_dev",
            camera_id=r["group"],
        )
        for mn, (det, cal) in detectors.items():
            dets = apply_postprocess(det.detect([frame])[0], frame, post_cfg)
            for d in dets:
                d.score_cal = float(cal.predict_one(d.score_raw))
                if d.score_cal < accept_threshold:
                    continue
                f = extractor.extract_features(d, frame)
                rows.append(
                    {
                        "model": mn,
                        "origin": f"neg_dev_{r['group']}",
                        "is_coffee_field": False,
                        "label": 0,
                        "det_score": f.det_score,
                        "box_score": f.box_score,
                        "color_score": f.color_score,
                        "texture_score": f.texture_score,
                    }
                )
        if (idx + 1) % 250 == 0 or (idx + 1) == len(dev_rows):
            print(
                f"[fit/neg_dev] {idx + 1}/{len(dev_rows)} ({time.perf_counter() - t1:.1f}s)",
                flush=True,
            )

    return rows


def fit_logistic_guard_params(
    rows: list[dict[str, Any]],
    *,
    coffee_tp_target_accept: float = 0.985,
    all_tp_target_accept: float = 0.980,
    coffee_tp_target_reject: float = 0.995,
) -> dict[str, Any]:
    """Fit non-negative logistic weights + `(tau_reject, tau_accept)` on train + neg_dev only."""
    X = np.asarray(
        [[r["det_score"], r["box_score"], r["color_score"], r["texture_score"]] for r in rows],
        dtype=np.float64,
    )
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.float64)
    # Emphasize non-leaf DEV negatives (weight 6x) vs in-domain FPs (weight 1x) & TPs (weight 1x)
    sw = np.asarray(
        [6.0 if str(r["origin"]).startswith("neg_dev") else 1.0 for r in rows],
        dtype=np.float64,
    )
    # Normalize class balance so positives and weighted negatives contribute equally
    pos_sum = float(np.sum(sw[y == 1]))
    neg_sum = float(np.sum(sw[y == 0]))
    sw = np.where(y == 1, sw / max(1.0, pos_sum), sw / max(1.0, neg_sum))

    l2_reg = 1e-3

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b = params[0]
        w = params[1:]
        z = np.clip(b + X @ w, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Weighted BCE + L2 on weights
        eps = 1e-12
        loss = -float(np.sum(sw * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))))
        loss += 0.5 * l2_reg * float(np.sum(w * w))
        diff = sw * (p - y)
        gb = float(np.sum(diff))
        gw = X.T @ diff + l2_reg * w
        return loss, np.concatenate(([gb], gw))

    # Constrain component weights >= 0 so stronger leaf evidence never lowers leafness
    bounds = [(-20.0, 20.0), (0.0, 15.0), (0.0, 15.0), (0.0, 15.0), (0.0, 15.0)]
    x0 = np.array([-3.0, 3.0, 1.0, 3.0, 1.0], dtype=np.float64)
    opt = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    b, w_det, w_box, w_col, w_tex = [float(v) for v in opt.x]

    logits = b + X @ np.array([w_det, w_box, w_col, w_tex], dtype=np.float64)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    tp_all = scores[y == 1]
    tp_coffee = scores[(y == 1) & np.asarray([bool(r["is_coffee_field"]) for r in rows])]
    neg_dev_easy = scores[np.asarray([r["origin"] == "neg_dev_easy" for r in rows])]
    neg_dev_hard = scores[np.asarray([r["origin"] == "neg_dev_hard" for r in rows])]

    # Choose tau_accept to retain BOTH >= coffee_tp_target_accept and
    # >= all_tp_target_accept strictly on TRAIN.
    t_cof = float(np.quantile(tp_coffee, 1.0 - coffee_tp_target_accept))
    t_all = float(np.quantile(tp_all, 1.0 - all_tp_target_accept))
    tau_accept = round(min(t_cof, t_all), 4)
    tau_reject = round(
        min(tau_accept, float(np.quantile(tp_coffee, 1.0 - coffee_tp_target_reject))), 4
    )

    return {
        "bias": round(b, 4),
        "weight_detector": round(w_det, 4),
        "weight_box": round(w_box, 4),
        "weight_color": round(w_col, 4),
        "weight_texture": round(w_tex, 4),
        "tau_reject": tau_reject,
        "tau_accept": tau_accept,
        "fit_diagnostics": {
            "n_train_tp": int(np.sum(y == 1)),
            "n_train_coffee_tp": int(tp_coffee.size),
            "n_train_fp": int(
                np.sum((y == 0) & np.asarray([r["origin"] == "wsl_train" for r in rows]))
            ),
            "n_neg_dev_easy_fp": int(neg_dev_easy.size),
            "n_neg_dev_hard_fp": int(neg_dev_hard.size),
            "train_all_tp_retention_at_accept": round(float(np.mean(tp_all >= tau_accept)), 4),
            "train_coffee_tp_retention_at_accept": round(
                float(np.mean(tp_coffee >= tau_accept)), 4
            ),
            "neg_dev_easy_fp_dropped_at_accept": round(
                float(np.mean(neg_dev_easy < tau_accept)), 4
            ),
            "neg_dev_hard_fp_dropped_at_accept": round(
                float(np.mean(neg_dev_hard < tau_accept)), 4
            ),
        },
    }


def eval_negatives_split(
    neg_root: Path,
    manifest_path: Path,
    detectors: dict[str, tuple[Any, Any]],
    guard_cfg: LeafnessGuardConfig,
    *,
    split: str,
    accept_threshold: float = 0.55,
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == split:
                rows.append(r)

    post_cfg = PostprocessConfig(min_box_px=24, nms_iou=0.6)
    guard = LeafnessGuard(guard_cfg)
    before: dict[str, dict[str, list[int]]] = {mn: defaultdict(list) for mn in detectors}
    after_acc: dict[str, dict[str, list[int]]] = {mn: defaultdict(list) for mn in detectors}
    status_counts: dict[str, dict[str, dict[str, int]]] = {
        mn: {
            g: {"accepted": 0, "uncertain": 0, "rejected": 0}
            for g in ("easy", "hard", "other_plant")
        }
        for mn in detectors
    }

    t0 = time.perf_counter()
    for idx, r in enumerate(rows):
        img = cv2.imread(str(neg_root / r["rel_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        grp = r["group"]
        frame = Frame(
            image=img, frame_id=idx, timestamp=float(idx), session_id=split, camera_id=grp
        )
        for mn, (det, cal) in detectors.items():
            dets = apply_postprocess(det.detect([frame])[0], frame, post_cfg)
            op_dets: list[Detection] = []
            for d in dets:
                d.score_cal = float(cal.predict_one(d.score_raw))
                if d.score_cal >= accept_threshold:
                    d.status = "accepted"
                    d.reject_reason = None
                    op_dets.append(d)
            before[mn][grp].append(len(op_dets))
            guard.evaluate(op_dets, frame)
            n_acc = 0
            for d in op_dets:
                status_counts[mn][grp][d.status] = status_counts[mn][grp].get(d.status, 0) + 1
                if d.status == "accepted":
                    n_acc += 1
            after_acc[mn][grp].append(n_acc)

        if (idx + 1) % 300 == 0 or (idx + 1) == len(rows):
            print(
                f"[eval_neg/{split}] {idx + 1}/{len(rows)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    out: dict[str, Any] = {"split": split, "n_images_total": len(rows), "models": {}}
    for mn in detectors:
        b_comb = before[mn]["easy"] + before[mn]["hard"]
        a_comb = after_acc[mn]["easy"] + after_acc[mn]["hard"]
        b_sum = {
            **{g: summarize_fppi(before[mn][g]) for g in ("easy", "hard", "other_plant")},
            "non_leaf_all": summarize_fppi(b_comb),
        }
        a_sum = {
            **{g: summarize_fppi(after_acc[mn][g]) for g in ("easy", "hard", "other_plant")},
            "non_leaf_all": summarize_fppi(a_comb),
        }
        rel_red = {}
        for g in ("easy", "hard", "other_plant", "non_leaf_all"):
            bf = b_sum[g]["fppi"]
            af = a_sum[g]["fppi"]
            rel_red[g] = round(((bf - af) / bf * 100.0) if bf > 0 else 0.0, 2)
        out["models"][mn] = {
            "before_guard": b_sum,
            "after_guard_accepted": a_sum,
            "relative_fppi_reduction_pct": rel_red,
            "box_status_counts_after_guard": status_counts[mn],
        }
    return out


def eval_wsl_val(
    data_root: Path,
    detectors: dict[str, tuple[Any, Any]],
    guard_cfg: LeafnessGuardConfig,
    *,
    accept_threshold: float = 0.55,
) -> dict[str, Any]:
    coco_val_path = data_root / "coco_val.json"
    images_dir = data_root / "images"
    gt_coco, gt_by_img = _load_coco_split(coco_val_path)
    post_cfg = PostprocessConfig(min_box_px=24, nms_iou=0.6)
    guard = LeafnessGuard(guard_cfg)

    preds_before: dict[str, list[dict[str, Any]]] = {mn: [] for mn in detectors}
    preds_after: dict[str, list[dict[str, Any]]] = {mn: [] for mn in detectors}
    op_stats: dict[str, dict[str, int]] = {
        mn: {
            "tp_before": 0,
            "fp_before": 0,
            "tp_after": 0,
            "fp_after": 0,
            "coffee_tp_before": 0,
            "coffee_tp_after": 0,
            "small_gt": 0,
            "small_tp_before": 0,
            "small_tp_after": 0,
            "guard_uncertain_tp": 0,
            "guard_rejected_tp": 0,
        }
        for mn in detectors
    }

    total_gt = sum(len(v) for v in gt_by_img.values())
    total_small_gt = sum(
        int(np.sum(((v[:, 2] - v[:, 0]) * (v[:, 3] - v[:, 1])) < (32.0 * 32.0)))
        for v in gt_by_img.values()
        if len(v) > 0
    )

    for idx, im in enumerate(gt_coco["images"]):
        img_id = int(im["id"])
        fn = str(im["file_name"])
        src = fn.split("__")[0] if "__" in fn else "other"
        is_coffee = src in ("rocole", "bracot")
        gt_boxes = gt_by_img.get(img_id, np.zeros((0, 4), dtype=np.float64))
        gt_areas = (
            (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
            if len(gt_boxes) > 0
            else np.zeros(0)
        )

        img = cv2.imread(str(images_dir / fn), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frame = Frame(
            image=img, frame_id=idx, timestamp=float(idx), session_id="val", camera_id=src
        )

        for mn, (det, cal) in detectors.items():
            dets = apply_postprocess(det.detect([frame])[0], frame, post_cfg)
            op_dets: list[Detection] = []
            for d in dets:
                cal_s = float(cal.predict_one(d.score_raw))
                d.score_cal = cal_s
                x1, y1, x2, y2 = d.box_xyxy
                bbox = [
                    round(x1, 2),
                    round(y1, 2),
                    round(max(0.0, x2 - x1), 2),
                    round(max(0.0, y2 - y1), 2),
                ]
                preds_before[mn].append(
                    {"image_id": img_id, "category_id": 1, "bbox": bbox, "score": round(cal_s, 6)}
                )
                if cal_s >= accept_threshold:
                    d.status = "accepted"
                    d.reject_reason = None
                    op_dets.append(d)
                else:
                    # Below operating threshold: keep raw cal score for COCO PR curve
                    preds_after[mn].append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": bbox,
                            "score": round(cal_s, 6),
                        }
                    )

            if not op_dets:
                continue

            p_boxes = np.asarray([d.box_xyxy for d in op_dets], dtype=np.float64)
            p_scores = np.asarray([float(d.score_cal) for d in op_dets], dtype=np.float64)
            matches = match_predictions_to_gt(p_boxes, p_scores, gt_boxes, iou_threshold=0.5)
            guard.evaluate(op_dets, frame)

            st = op_stats[mn]
            for d, m in zip(op_dets, matches, strict=True):
                x1, y1, x2, y2 = d.box_xyxy
                bbox = [
                    round(x1, 2),
                    round(y1, 2),
                    round(max(0.0, x2 - x1), 2),
                    round(max(0.0, y2 - y1), 2),
                ]
                if d.status == "accepted":
                    preds_after[mn].append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": bbox,
                            "score": round(float(d.score_cal), 6),
                        }
                    )
                is_small_tp = (
                    m.is_tp
                    and m.matched_gt_idx is not None
                    and float(gt_areas[m.matched_gt_idx]) < (32.0 * 32.0)
                )
                if m.is_tp:
                    st["tp_before"] += 1
                    if is_coffee:
                        st["coffee_tp_before"] += 1
                    if is_small_tp:
                        st["small_tp_before"] += 1
                    if d.status == "accepted":
                        st["tp_after"] += 1
                        if is_coffee:
                            st["coffee_tp_after"] += 1
                        if is_small_tp:
                            st["small_tp_after"] += 1
                    elif d.status == "uncertain":
                        st["guard_uncertain_tp"] += 1
                    else:
                        st["guard_rejected_tp"] += 1
                else:
                    st["fp_before"] += 1
                    if d.status == "accepted":
                        st["fp_after"] += 1

    out: dict[str, Any] = {"val_total_gt": total_gt, "val_small_gt": total_small_gt, "models": {}}
    for mn in detectors:
        cb = evaluate_coco_dicts(gt_coco, preds_before[mn], operating_threshold=accept_threshold)
        ca = evaluate_coco_dicts(gt_coco, preds_after[mn], operating_threshold=accept_threshold)
        st = op_stats[mn]
        p_bef = st["tp_before"] / max(1, st["tp_before"] + st["fp_before"])
        p_aft = st["tp_after"] / max(1, st["tp_after"] + st["fp_after"])
        r_bef = st["tp_before"] / max(1, total_gt)
        r_aft = st["tp_after"] / max(1, total_gt)
        sr_bef = st["small_tp_before"] / max(1, total_small_gt)
        sr_aft = st["small_tp_after"] / max(1, total_small_gt)
        cof_ret = st["coffee_tp_after"] / max(1, st["coffee_tp_before"]) * 100.0
        out["models"][mn] = {
            "before": {
                "map_50": round(float(cb["map_50"]), 4),
                "map_50_95": round(float(cb["map_50_95"]), 4),
                "coco_recall_small": round(float(cb["recall_small"]), 4),
                "op_precision": round(p_bef, 4),
                "op_recall": round(r_bef, 4),
                "op_small_recall": round(sr_bef, 4),
                "op_tp": st["tp_before"],
                "op_fp": st["fp_before"],
            },
            "after": {
                "map_50": round(float(ca["map_50"]), 4),
                "map_50_95": round(float(ca["map_50_95"]), 4),
                "coco_recall_small": round(float(ca["recall_small"]), 4),
                "op_precision": round(p_aft, 4),
                "op_recall": round(r_aft, 4),
                "op_small_recall": round(sr_aft, 4),
                "op_tp": st["tp_after"],
                "op_fp": st["fp_after"],
            },
            "delta": {
                "map_50": round(float(ca["map_50"]) - float(cb["map_50"]), 4),
                "map_50_95": round(float(ca["map_50_95"]) - float(cb["map_50_95"]), 4),
                "op_precision": round(p_aft - p_bef, 4),
                "op_recall_pp": round((r_aft - r_bef) * 100.0, 2),
                "op_small_recall_pp": round((sr_aft - sr_bef) * 100.0, 2),
                "coffee_field_tp_retention_pct": round(cof_ret, 2),
                "coffee_tp_before": st["coffee_tp_before"],
                "coffee_tp_after": st["coffee_tp_after"],
                "guard_uncertain_tp": st["guard_uncertain_tp"],
                "guard_rejected_tp": st["guard_rejected_tp"],
            },
        }
    return out


def bench_guard_cpu_5boxes(
    data_root: Path,
    guard_cfg: LeafnessGuardConfig,
    *,
    n_frames: int = 200,
) -> dict[str, float]:
    """Measure LeafnessGuard CPU latency for 5 boxes/frame at 640x480."""
    coco_val, _ = _load_coco_split(data_root / "coco_val.json")
    images_dir = data_root / "images"
    frames: list[Frame] = []
    for idx, im in enumerate(coco_val["images"][:n_frames]):
        img = cv2.imread(str(images_dir / im["file_name"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        resized = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        frames.append(
            Frame(
                image=resized,
                frame_id=idx,
                timestamp=float(idx),
                session_id="bench",
                camera_id="bench",
                meta={"tracks": {i + 1: {"hits": 3, "misses": 0} for i in range(5)}},
            )
        )

    boxes = [
        (40.0, 40.0, 220.0, 200.0),
        (240.0, 60.0, 420.0, 220.0),
        (430.0, 80.0, 600.0, 240.0),
        (80.0, 250.0, 280.0, 440.0),
        (320.0, 260.0, 540.0, 450.0),
    ]
    guard = LeafnessGuard(guard_cfg)

    def _make_dets() -> list[Detection]:
        return [
            Detection(box_xyxy=b, score_raw=0.78, score_cal=0.78, track_id=i + 1)
            for i, b in enumerate(boxes)
        ]

    # Warmup
    for fr in frames[:20]:
        guard.evaluate(_make_dets(), fr)

    lats_ms: list[float] = []
    for fr in frames:
        dets = _make_dets()
        t0 = time.perf_counter()
        guard.evaluate(dets, fr)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lats_ms, dtype=np.float64)
    return {
        "n_frames": len(frames),
        "boxes_per_frame": 5,
        "input_hw": [480, 640],
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "per_box_mean_ms": round(float(np.mean(arr) / 5.0), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and evaluate LeafnessGuard (Phase GUARD).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--neg-root", type=Path, default=DEFAULT_NEG_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--y11-onnx", type=Path, default=DEFAULT_Y11_ONNX)
    parser.add_argument("--y11-cal", type=Path, default=DEFAULT_Y11_CAL)
    parser.add_argument("--ov-xml", type=Path, default=DEFAULT_OV_XML)
    parser.add_argument("--ov-cal", type=Path, default=DEFAULT_OV_CAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--use-cuda-onnx", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--eval-dev-val", action="store_true")
    parser.add_argument("--bench-cpu", action="store_true")
    parser.add_argument("--eval-test-once", action="store_true")
    parser.add_argument("--params-json", type=Path, default=None)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    params_path = args.params_json or (args.out_dir / "fitted_guard_params.json")

    if args.fit:
        dets = _build_detectors(
            args.y11_onnx, args.y11_cal, args.ov_xml, args.ov_cal, use_cuda_onnx=args.use_cuda_onnx
        )
        fit_rows = _collect_fit_samples(args.data_root, args.neg_root, args.manifest, dets)
        fitted = fit_logistic_guard_params(fit_rows)
        params_path.write_text(json.dumps(fitted, indent=2) + "\n", encoding="utf-8")
        print("FITTED_GUARD_PARAMS:", json.dumps(fitted, indent=2), flush=True)

    fitted_data = json.loads(params_path.read_text(encoding="utf-8"))
    guard_cfg_still = LeafnessGuardConfig(
        enabled=True,
        use_temporal=False,
        bias=fitted_data["bias"],
        weight_detector=fitted_data["weight_detector"],
        weight_box=fitted_data["weight_box"],
        weight_color=fitted_data["weight_color"],
        weight_texture=fitted_data["weight_texture"],
        tau_reject=fitted_data["tau_reject"],
        tau_accept=fitted_data["tau_accept"],
    )

    if args.bench_cpu:
        guard_cfg_full = guard_cfg_still.model_copy(update={"use_temporal": True})
        cpu_res = bench_guard_cpu_5boxes(args.data_root, guard_cfg_full, n_frames=200)
        (args.out_dir / "guard_cpu_cost.json").write_text(
            json.dumps(cpu_res, indent=2) + "\n", encoding="utf-8"
        )
        print("GUARD_CPU_COST:", json.dumps(cpu_res, indent=2), flush=True)

    if args.eval_dev_val:
        dets_cpu = _build_detectors(
            args.y11_onnx, args.y11_cal, args.ov_xml, args.ov_cal, use_cuda_onnx=False
        )
        dev_res = eval_negatives_split(
            args.neg_root, args.manifest, dets_cpu, guard_cfg_still, split="dev"
        )
        val_res = eval_wsl_val(args.data_root, dets_cpu, guard_cfg_still)
        payload = {"guard_params": fitted_data, "negatives_dev": dev_res, "wsl_v2_val": val_res}
        (args.out_dir / "guard_dev_val_eval.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("EVAL_DEV_VAL_COMPLETE", flush=True)

    if args.eval_test_once:
        lock_file = args.out_dir / "negatives_test_once.lock"
        if lock_file.exists():
            raise PermissionError(
                f"Negatives TEST half was already evaluated once ({lock_file}). Refusing re-run."
            )
        lock_file.write_text(
            json.dumps(
                {
                    "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
                    "params_path": str(params_path),
                    "guard_params": fitted_data,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        dets_cpu = _build_detectors(
            args.y11_onnx, args.y11_cal, args.ov_xml, args.ov_cal, use_cuda_onnx=False
        )
        test_res = eval_negatives_split(
            args.neg_root, args.manifest, dets_cpu, guard_cfg_still, split="test"
        )
        test_res["timestamp_utc"] = dt.datetime.now(dt.UTC).isoformat()
        test_res["guard_params"] = fitted_data
        (args.out_dir / "guard_test_once_eval.json").write_text(
            json.dumps(test_res, indent=2) + "\n", encoding="utf-8"
        )
        print("EVAL_TEST_ONCE_COMPLETE", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
