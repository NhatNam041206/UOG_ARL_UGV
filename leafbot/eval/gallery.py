"""Failure gallery renderer exporting top-N FP and FN overlay images (P3.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from leafbot.postprocess.merge import compute_iou


def _is_ignored(ann: dict[str, Any]) -> bool:
    if ann.get("ignore", 0) == 1 or ann.get("iscrowd", 0) == 1:
        return True
    attrs = ann.get("attributes")
    return isinstance(attrs, dict) and attrs.get("ignore") is True


def _xywh_to_xyxy(bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return (float(x), float(y), float(x + w), float(y + h))


def _draw_box(
    canvas: Any,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
    label: str,
) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        canvas,
        label,
        (max(2, x1), max(16, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


def generate_failure_gallery(
    gt_coco: dict[str, Any],
    predictions: list[dict[str, Any]],
    *,
    images_root: str | Path,
    out_dir: str | Path,
    operating_threshold: float = 0.55,
    iou_threshold: float = 0.5,
    top_n: int = 10,
) -> dict[str, Any]:
    """Render top-N False Positive and top-N False Negative overlay images to `out_dir`."""
    img_root = Path(images_root)
    gallery_dir = Path(out_dir)
    gallery_dir.mkdir(parents=True, exist_ok=True)

    img_by_id = {int(img["id"]): img for img in gt_coco.get("images", [])}
    gt_by_img: dict[int, list[tuple[tuple[float, float, float, float], bool]]] = {}
    for ann in gt_coco.get("annotations", []):
        gt_by_img.setdefault(int(ann["image_id"]), []).append(
            (_xywh_to_xyxy(ann["bbox"]), _is_ignored(ann))
        )

    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for pred in predictions:
        if float(pred["score"]) >= operating_threshold:
            preds_by_img.setdefault(int(pred["image_id"]), []).append(pred)

    fp_candidates: list[dict[str, Any]] = []
    fn_candidates: list[dict[str, Any]] = []

    for img_id, img_meta in img_by_id.items():
        img_gts = gt_by_img.get(img_id, [])
        active_gts = [box for box, ign in img_gts if not ign]
        ignore_gts = [box for box, ign in img_gts if ign]
        matched = [False] * len(active_gts)

        img_preds = sorted(
            preds_by_img.get(img_id, []), key=lambda p: float(p["score"]), reverse=True
        )
        tps: list[tuple[tuple[float, float, float, float], float]] = []
        fps: list[tuple[tuple[float, float, float, float], float]] = []

        for pred in img_preds:
            pbox = _xywh_to_xyxy(pred["bbox"])
            score = float(pred["score"])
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
                tps.append((pbox, score))
            else:
                if not any(compute_iou(pbox, ig) >= iou_threshold for ig in ignore_gts):
                    fps.append((pbox, score))

        fns = [gbox for idx, gbox in enumerate(active_gts) if not matched[idx]]

        if fps:
            max_fp_score = max(score for _, score in fps)
            fp_candidates.append(
                {
                    "image_id": img_id,
                    "file_name": img_meta["file_name"],
                    "score": max_fp_score,
                    "active_gts": active_gts,
                    "tps": tps,
                    "fps": fps,
                    "fns": fns,
                }
            )
        if fns:
            max_fn_area = max((b[2] - b[0]) * (b[3] - b[1]) for b in fns)
            fn_candidates.append(
                {
                    "image_id": img_id,
                    "file_name": img_meta["file_name"],
                    "missed_count": len(fns),
                    "max_area": max_fn_area,
                    "active_gts": active_gts,
                    "tps": tps,
                    "fps": fps,
                    "fns": fns,
                }
            )

    fp_candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    fn_candidates.sort(
        key=lambda item: (int(item["missed_count"]), float(item["max_area"])),
        reverse=True,
    )

    def _render_entries(entries: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        saved: list[dict[str, Any]] = []
        for rank, entry in enumerate(entries[:top_n], start=1):
            src_path = img_root / str(entry["file_name"])
            if not src_path.is_file():
                continue
            canvas = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if canvas is None:
                continue

            for gbox in entry["active_gts"]:
                _draw_box(canvas, gbox, (0, 200, 0), "GT")
            for pbox, score in entry["tps"]:
                _draw_box(canvas, pbox, (255, 220, 0), f"TP {score:.2f}")
            for pbox, score in entry["fps"]:
                _draw_box(canvas, pbox, (0, 0, 255), f"FP {score:.2f}")
            for fbox in entry["fns"]:
                _draw_box(canvas, fbox, (0, 215, 255), "FN")

            out_name = f"{prefix}_{rank:03d}_img{entry['image_id']}.jpg"
            out_path = gallery_dir / out_name
            cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved.append(
                {
                    "file": out_name,
                    "image_id": entry["image_id"],
                    "source": entry["file_name"],
                    "fp_count": len(entry["fps"]),
                    "fn_count": len(entry["fns"]),
                }
            )
        return saved

    saved_fp = _render_entries(fp_candidates, "fp")
    saved_fn = _render_entries(fn_candidates, "fn")
    index = {"top_n": top_n, "false_positives": saved_fp, "false_negatives": saved_fn}
    (gallery_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index
