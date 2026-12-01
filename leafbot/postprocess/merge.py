"""Class-agnostic NMS and Weighted Boxes Fusion (WBF) box-merging utilities."""

from __future__ import annotations

import numpy as np

from leafbot.core.types import Detection


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two `(x1, y1, x2, y2)` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def nms_detections(detections: list[Detection], iou_threshold: float = 0.6) -> list[Detection]:
    """Apply class-agnostic greedy Non-Maximum Suppression to `detections`."""
    if len(detections) <= 1:
        return list(detections)

    boxes = np.array([d.box_xyxy for d in detections], dtype=np.float32)
    scores = np.array(
        [d.score_cal if d.score_cal is not None else d.score_raw for d in detections],
        dtype=np.float32,
    )
    order = np.argsort(-scores)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return [detections[idx] for idx in keep]


def wbf_detections(
    detections: list[Detection],
    iou_threshold: float = 0.55,
    num_models: int = 1,
) -> list[Detection]:
    """Merge overlapping detections using Weighted Boxes Fusion (WBF)."""
    if not detections:
        return []

    sorted_dets = sorted(
        detections,
        key=lambda d: d.score_cal if d.score_cal is not None else d.score_raw,
        reverse=True,
    )
    clusters: list[list[Detection]] = []
    fused_boxes: list[tuple[float, float, float, float]] = []

    for det in sorted_dets:
        best_idx = -1
        best_iou = iou_threshold
        for idx, fbox in enumerate(fused_boxes):
            iou = compute_iou(det.box_xyxy, fbox)
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx == -1:
            clusters.append([det])
            fused_boxes.append(det.box_xyxy)
        else:
            cluster = clusters[best_idx]
            cluster.append(det)
            weights = np.array(
                [d.score_cal if d.score_cal is not None else d.score_raw for d in cluster],
                dtype=np.float64,
            )
            w_sum = float(np.sum(weights))
            if w_sum > 0.0:
                coords = np.array([d.box_xyxy for d in cluster], dtype=np.float64)
                avg = np.sum(coords * weights[:, None], axis=0) / w_sum
                fused_boxes[best_idx] = (float(avg[0]), float(avg[1]), float(avg[2]), float(avg[3]))

    divisor = max(1, num_models)
    merged: list[Detection] = []
    for cluster, fbox in zip(clusters, fused_boxes, strict=True):
        raw_scores = [d.score_raw for d in cluster]
        cal_scores = [d.score_cal for d in cluster if d.score_cal is not None]
        score_raw = min(1.0, float(sum(raw_scores) / max(divisor, len(cluster))))
        score_cal = (
            min(1.0, float(sum(cal_scores) / max(divisor, len(cal_scores)))) if cal_scores else None
        )
        merged.append(Detection(box_xyxy=fbox, score_raw=score_raw, score_cal=score_cal))

    merged.sort(key=lambda d: d.score_raw, reverse=True)
    return merged


def merge_detections(
    detections: list[Detection],
    *,
    method: str = "wbf",
    iou_threshold: float = 0.55,
    num_models: int = 1,
) -> list[Detection]:
    """Merge overlapping detections with either `wbf` or `nms`."""
    key = method.strip().lower()
    if key == "wbf":
        return wbf_detections(detections, iou_threshold=iou_threshold, num_models=num_models)
    if key == "nms":
        return nms_detections(detections, iou_threshold=iou_threshold)
    raise ValueError(f"Unsupported merge method {method!r}; expected 'wbf' or 'nms'.")


def remap_detection_from_crop(
    det: Detection,
    offset_xy: tuple[float, float],
    full_width: int,
    full_height: int,
) -> Detection | None:
    """Translate a crop-local `Detection` (box + optional mask) to full-frame pixel coordinates."""
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    x1 = max(0.0, min(float(full_width), det.box_xyxy[0] + ox))
    y1 = max(0.0, min(float(full_height), det.box_xyxy[1] + oy))
    x2 = max(0.0, min(float(full_width), det.box_xyxy[2] + ox))
    y2 = max(0.0, min(float(full_height), det.box_xyxy[3] + oy))
    if x2 <= x1 or y2 <= y1:
        return None

    full_mask: np.ndarray | None = None
    if det.mask is not None:
        full_mask = np.zeros((full_height, full_width), dtype=bool)
        mh, mw = det.mask.shape[:2]
        ix = max(0, int(round(ox)))
        iy = max(0, int(round(oy)))
        dst_x2 = min(full_width, ix + mw)
        dst_y2 = min(full_height, iy + mh)
        if dst_x2 > ix and dst_y2 > iy:
            full_mask[iy:dst_y2, ix:dst_x2] = det.mask[: dst_y2 - iy, : dst_x2 - ix].astype(bool)

    return Detection(
        box_xyxy=(x1, y1, x2, y2),
        score_raw=det.score_raw,
        score_cal=det.score_cal,
        mask=full_mask,
        track_id=det.track_id,
        truncated=det.truncated,
        status=det.status,
        reject_reason=det.reject_reason,
    )
