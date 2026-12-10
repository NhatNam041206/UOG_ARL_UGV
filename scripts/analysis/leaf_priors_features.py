"""Reusable mask-free per-box leaf-ness prior features and TP/FP matching helpers (Phase R3).

Pure analysis & feature-extraction utilities (no training, no model modification).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "exg_mean",
    "exg_frac",
    "exgr_mean",
    "lab_a_mean",
    "lab_green_frac",
    "lab_foliage_frac",
    "hsv_green_frac",
    "hsv_foliage_frac",
    "hsv_sat_mean",
    "hsv_hue_entropy",
    "edge_density",
    "laplacian_var",
    "grad_energy_mean",
    "orient_coherence",
    "vein_response",
    "box_aspect_ratio",
    "box_area_ratio",
    "green_fill_ratio",
    "largest_blob_ratio",
    "blob_solidity",
    "blob_ellipse_eccentricity",
    "blob_ellipse_iou",
    "border_touch_count",
)


def _build_gabor_bank() -> list[np.ndarray]:
    """Build a small 4-orientation Gabor kernel bank tuned for fine venation ridges."""
    kernels: list[np.ndarray] = []
    for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
        k = cv2.getGaborKernel((9, 9), sigma=2.0, theta=theta, lambd=5.0, gamma=0.5, psi=0.0)
        k = k - float(np.mean(k))
        norm = float(np.linalg.norm(k))
        if norm > 1e-8:
            k = k / norm
        kernels.append(k.astype(np.float32))
    return kernels


_GABOR_BANK: list[np.ndarray] = _build_gabor_bank()


def clip_box_xyxy(
    box_xyxy: tuple[float, float, float, float],
    image_hw: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Clip floating-point `(x1, y1, x2, y2)` box to valid integer pixel bounds."""
    h, w = int(image_hw[0]), int(image_hw[1])
    x1 = max(0, min(w - 1, int(math.floor(box_xyxy[0]))))
    y1 = max(0, min(h - 1, int(math.floor(box_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(math.ceil(box_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box_xyxy[3]))))
    return x1, y1, x2, y2


def compute_box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix `(N, M)` between two `(K, 4)` xyxy float arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


@dataclass(frozen=True)
class MatchResult:
    """Outcome of matching one predicted box against an image's ground-truth boxes."""

    is_tp: bool
    fp_type: str  # "tp" | "duplicate" | "partial_or_mislocalized" | "background_non_gt"
    max_iou: float
    matched_gt_idx: int | None


def match_predictions_to_gt(
    pred_boxes_xyxy: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
    *,
    iou_threshold: float = 0.5,
    partial_iou_floor: float = 0.1,
) -> list[MatchResult]:
    """Greedy 1-to-1 matching (score descending) with explicit FP subtype classification.

    Returns results in the **original** order of `pred_boxes_xyxy`.
    """
    n_pred = len(pred_boxes_xyxy)
    if n_pred == 0:
        return []

    order = np.argsort(-pred_scores, kind="mergesort")
    iou_mat = compute_box_iou_matrix(pred_boxes_xyxy, gt_boxes_xyxy)
    gt_matched = np.zeros(len(gt_boxes_xyxy), dtype=bool)
    results: list[MatchResult | None] = [None] * n_pred

    for pred_idx in order:
        if len(gt_boxes_xyxy) == 0:
            results[int(pred_idx)] = MatchResult(
                is_tp=False, fp_type="background_non_gt", max_iou=0.0, matched_gt_idx=None
            )
            continue

        ious = iou_mat[int(pred_idx)]
        max_iou = float(np.max(ious))
        best_any_gt = int(np.argmax(ious))

        # Best unmatched GT above IoU threshold
        unmatched_ious = np.where(~gt_matched, ious, -1.0)
        best_unmatched_gt = int(np.argmax(unmatched_ious))
        best_unmatched_iou = float(unmatched_ious[best_unmatched_gt])

        if best_unmatched_iou >= iou_threshold:
            gt_matched[best_unmatched_gt] = True
            results[int(pred_idx)] = MatchResult(
                is_tp=True,
                fp_type="tp",
                max_iou=round(best_unmatched_iou, 6),
                matched_gt_idx=best_unmatched_gt,
            )
        elif max_iou >= iou_threshold:
            results[int(pred_idx)] = MatchResult(
                is_tp=False,
                fp_type="duplicate",
                max_iou=round(max_iou, 6),
                matched_gt_idx=best_any_gt,
            )
        elif max_iou >= partial_iou_floor:
            results[int(pred_idx)] = MatchResult(
                is_tp=False,
                fp_type="partial_or_mislocalized",
                max_iou=round(max_iou, 6),
                matched_gt_idx=best_any_gt,
            )
        else:
            results[int(pred_idx)] = MatchResult(
                is_tp=False,
                fp_type="background_non_gt",
                max_iou=round(max_iou, 6),
                matched_gt_idx=None,
            )

    return [r for r in results if r is not None]


def _extract_color_features(crop_bgr: np.ndarray) -> dict[str, float]:
    h, w = crop_bgr.shape[:2]
    max_side = max(h, w)
    if max_side > 128:
        scale = 128.0 / float(max_side)
        crop_bgr = cv2.resize(
            crop_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    b = crop_bgr[:, :, 0].astype(np.float32)
    g = crop_bgr[:, :, 1].astype(np.float32)
    r = crop_bgr[:, :, 2].astype(np.float32)

    exg = 2.0 * g - r - b
    exgr = 3.0 * g - 2.4 * r - b
    exg_mean = float(np.mean(exg))
    exg_frac = float(np.mean(exg > 20.0))
    exgr_mean = float(np.mean(exgr))

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    a_chan = lab[:, :, 1].astype(np.float32) - 128.0
    b_chan = lab[:, :, 2].astype(np.float32) - 128.0
    lab_a_mean = float(np.mean(a_chan))
    lab_green_frac = float(np.mean((a_chan < -5.0) & (b_chan > 0.0)))
    # Broad foliage zone: green + chlorotic yellow + rust/brown necrotic foliage
    lab_foliage_frac = float(
        np.mean(
            ((a_chan < -4.0) & (b_chan > -2.0))
            | ((a_chan >= -4.0) & (a_chan <= 15.0) & (b_chan > 12.0))
        )
    )

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_chan = hsv[:, :, 0]
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]
    sat_mask = (s_chan >= 30) & (v_chan >= 25)
    hsv_green_frac = float(np.mean(sat_mask & (h_chan >= 25) & (h_chan <= 95)))
    hsv_foliage_frac = float(np.mean(sat_mask & (h_chan >= 10) & (h_chan <= 95)))
    hsv_sat_mean = float(np.mean(s_chan.astype(np.float32) / 255.0))

    sat_hues = h_chan[sat_mask]
    if sat_hues.size >= 8:
        hist, _ = np.histogram(sat_hues, bins=18, range=(0, 180))
        probs = hist.astype(np.float64) / float(sat_hues.size)
        nz = probs[probs > 0]
        hsv_hue_entropy = float(-np.sum(nz * np.log2(nz)))
    else:
        hsv_hue_entropy = 0.0

    return {
        "exg_mean": round(exg_mean, 4),
        "exg_frac": round(exg_frac, 4),
        "exgr_mean": round(exgr_mean, 4),
        "lab_a_mean": round(lab_a_mean, 4),
        "lab_green_frac": round(lab_green_frac, 4),
        "lab_foliage_frac": round(lab_foliage_frac, 4),
        "hsv_green_frac": round(hsv_green_frac, 4),
        "hsv_foliage_frac": round(hsv_foliage_frac, 4),
        "hsv_sat_mean": round(hsv_sat_mean, 4),
        "hsv_hue_entropy": round(hsv_hue_entropy, 4),
    }


def _extract_texture_features(crop_bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    norm_gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    edges = cv2.Canny(norm_gray, 50, 150)
    edge_density = float(np.mean(edges > 0))
    laplacian_var = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())

    gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    grad_energy_mean = float(np.mean(mag))

    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    denom = jxx + jyy + 1e-6
    orient_coherence = float(math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / denom)

    f32 = norm_gray.astype(np.float32) / 255.0
    responses = [np.abs(cv2.filter2D(f32, cv2.CV_32F, k)) for k in _GABOR_BANK]
    vein_response = float(np.mean(np.max(np.stack(responses, axis=0), axis=0)))

    return {
        "edge_density": round(edge_density, 4),
        "laplacian_var": round(laplacian_var, 4),
        "grad_energy_mean": round(grad_energy_mean, 4),
        "orient_coherence": round(orient_coherence, 4),
        "vein_response": round(vein_response, 4),
    }


def _extract_shape_features(
    crop_bgr: np.ndarray,
    clipped_xyxy: tuple[int, int, int, int],
    image_hw: tuple[int, int],
) -> dict[str, float]:
    x1, y1, x2, y2 = clipped_xyxy
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    box_aspect_ratio = float(max(bw / bh, bh / bw))
    box_area_ratio = float((bw * bh) / max(1, img_h * img_w))
    border_touch_count = float(
        int(x1 <= 1) + int(y1 <= 1) + int(x2 >= img_w - 1) + int(y2 >= img_h - 1)
    )

    # Compute green blob shape proxies on a capped 96x96 working crop for speed & scale stability
    work = cv2.resize(crop_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    b = work[:, :, 0].astype(np.int16)
    g = work[:, :, 1].astype(np.int16)
    r = work[:, :, 2].astype(np.int16)
    exg_mask = (((g << 1) - r - b) > 20).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    exg_mask = cv2.morphologyEx(exg_mask, cv2.MORPH_OPEN, kernel)
    exg_mask = cv2.morphologyEx(exg_mask, cv2.MORPH_CLOSE, kernel)

    total_px = float(work.shape[0] * work.shape[1])
    green_fill_ratio = float(np.count_nonzero(exg_mask) / total_px)

    contours, _ = cv2.findContours(exg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            "box_aspect_ratio": round(box_aspect_ratio, 4),
            "box_area_ratio": round(box_area_ratio, 6),
            "green_fill_ratio": round(green_fill_ratio, 4),
            "largest_blob_ratio": 0.0,
            "blob_solidity": 0.0,
            "blob_ellipse_eccentricity": 0.0,
            "blob_ellipse_iou": 0.0,
            "border_touch_count": border_touch_count,
        }

    largest = max(contours, key=cv2.contourArea)
    blob_area = float(cv2.contourArea(largest))
    largest_blob_ratio = float(blob_area / total_px)
    hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
    blob_solidity = float(blob_area / hull_area) if hull_area > 0.0 else 0.0

    eccentricity = 0.0
    ellipse_iou = 0.0
    if len(largest) >= 5 and blob_area >= 16.0:
        try:
            ellipse = cv2.fitEllipse(largest)
            (_, (axis_a, axis_b), _) = ellipse
            major = max(float(axis_a), float(axis_b))
            minor = min(float(axis_a), float(axis_b))
            if major > 1e-4 and minor >= 0.0:
                ratio_sq = min(1.0, (minor / major) ** 2)
                eccentricity = float(math.sqrt(max(0.0, 1.0 - ratio_sq)))
                blob_canvas = np.zeros((96, 96), dtype=np.uint8)
                ell_canvas = np.zeros((96, 96), dtype=np.uint8)
                cv2.drawContours(blob_canvas, [largest], -1, 255, thickness=-1)
                cv2.ellipse(ell_canvas, ellipse, 255, thickness=-1)
                inter = int(np.count_nonzero((blob_canvas > 0) & (ell_canvas > 0)))
                union = int(np.count_nonzero((blob_canvas > 0) | (ell_canvas > 0)))
                ellipse_iou = float(inter / union) if union > 0 else 0.0
        except cv2.error:
            pass

    return {
        "box_aspect_ratio": round(box_aspect_ratio, 4),
        "box_area_ratio": round(box_area_ratio, 6),
        "green_fill_ratio": round(green_fill_ratio, 4),
        "largest_blob_ratio": round(largest_blob_ratio, 4),
        "blob_solidity": round(blob_solidity, 4),
        "blob_ellipse_eccentricity": round(eccentricity, 4),
        "blob_ellipse_iou": round(ellipse_iou, 4),
        "border_touch_count": border_touch_count,
    }


def extract_box_leaf_features(
    image_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
) -> dict[str, float]:
    """Compute all 23 mask-free colour, texture, and shape prior features for one box."""
    if image_bgr.size == 0 or image_bgr.ndim != 3:
        return {k: 0.0 for k in FEATURE_NAMES}
    h, w = image_bgr.shape[:2]
    clipped = clip_box_xyxy(box_xyxy, (h, w))
    x1, y1, x2, y2 = clipped
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return {k: 0.0 for k in FEATURE_NAMES}

    feats: dict[str, float] = {}
    feats.update(_extract_color_features(crop))
    feats.update(_extract_texture_features(crop))
    feats.update(_extract_shape_features(crop, clipped, (h, w)))
    return feats


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact Mann-Whitney U AUROC (1 = TP, 0 = FP); returns 0.5 if degenerate."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    n = scores.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty(n, dtype=np.float64)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(np.sum(inv_ranks[labels == 1]))
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    u = sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def fit_simple_rule_on_train(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    min_tp_retention: float = 0.98,
) -> dict[str, Any]:
    """Fit a single-threshold accept rule strictly on TRAIN detections.

    Automatically chooses direction (`>=` if higher values favor TP, else `<=`) from train
    AUROC, then picks the tightest threshold preserving at least `min_tp_retention` of
    train TPs (so val is NEVER touched for threshold selection).
    """
    auroc = compute_auroc(values, labels)
    direction = ">=" if auroc >= 0.5 else "<="
    tp_vals = values[labels == 1]
    fp_vals = values[labels == 0]
    if tp_vals.size == 0 or fp_vals.size == 0:
        return {
            "direction": direction,
            "threshold": 0.0,
            "train_auroc": round(auroc, 4),
            "train_tp_retention": 1.0,
            "train_fp_reduction": 0.0,
        }

    q = max(0.0, min(1.0, 1.0 - float(min_tp_retention)))
    if direction == ">=":
        threshold = float(np.quantile(tp_vals, q))
        tp_keep = float(np.mean(tp_vals >= threshold))
        fp_drop = float(np.mean(fp_vals < threshold))
    else:
        threshold = float(np.quantile(tp_vals, 1.0 - q))
        tp_keep = float(np.mean(tp_vals <= threshold))
        fp_drop = float(np.mean(fp_vals > threshold))

    return {
        "direction": direction,
        "threshold": round(threshold, 4),
        "train_auroc": round(auroc, 4),
        "train_tp_retention": round(tp_keep, 4),
        "train_fp_reduction": round(fp_drop, 4),
    }


def apply_rule_metrics(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    direction: str,
    threshold: float,
    total_gt: int,
) -> dict[str, float]:
    """Apply a frozen train-fitted threshold rule on a held-out split and report P/R/FP drop."""
    if values.size == 0 or total_gt <= 0:
        return {
            "precision_before": 0.0,
            "precision_after": 0.0,
            "recall_before": 0.0,
            "recall_after": 0.0,
            "delta_precision": 0.0,
            "delta_recall": 0.0,
            "fp_reduction_pct": 0.0,
            "tp_retention_pct": 0.0,
        }
    keep = (values >= threshold) if direction == ">=" else (values <= threshold)
    tp_before = int(np.sum(labels == 1))
    fp_before = int(np.sum(labels == 0))
    tp_after = int(np.sum((labels == 1) & keep))
    fp_after = int(np.sum((labels == 0) & keep))

    p_before = tp_before / max(1, tp_before + fp_before)
    p_after = tp_after / max(1, tp_after + fp_after)
    r_before = tp_before / total_gt
    r_after = tp_after / total_gt
    fp_red = ((fp_before - fp_after) / fp_before * 100.0) if fp_before > 0 else 0.0
    tp_ret = (tp_after / tp_before * 100.0) if tp_before > 0 else 100.0

    return {
        "precision_before": round(p_before, 4),
        "precision_after": round(p_after, 4),
        "recall_before": round(r_before, 4),
        "recall_after": round(r_after, 4),
        "delta_precision": round(p_after - p_before, 4),
        "delta_recall": round(r_after - r_before, 4),
        "fp_reduction_pct": round(fp_red, 2),
        "tp_retention_pct": round(tp_ret, 2),
    }
