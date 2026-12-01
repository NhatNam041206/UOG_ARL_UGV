"""Canonical COCO JSON schema helpers for single-class `leaf` datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data._io import atomic_write_text

LEAF_CATEGORY_ID = 1
LEAF_CATEGORIES: list[dict[str, Any]] = [
    {"id": LEAF_CATEGORY_ID, "name": "leaf", "supercategory": "plant"}
]


def empty_coco(description: str = "Leafbot canonical single-class leaf dataset") -> dict[str, Any]:
    """Return an empty canonical COCO dictionary with single category `leaf`."""
    return {
        "info": {"description": description, "version": "1.0"},
        "images": [],
        "annotations": [],
        "categories": [dict(cat) for cat in LEAF_CATEGORIES],
    }


def load_coco(path: str | Path) -> dict[str, Any]:
    """Load a COCO JSON file from disk."""
    coco_path = Path(path)
    if not coco_path.is_file():
        raise FileNotFoundError(f"COCO JSON not found: {coco_path}")
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"COCO JSON root must be an object: {coco_path}")
    return data


def save_coco(coco: dict[str, Any], path: str | Path) -> Path:
    """Atomically save a COCO dictionary as pretty-printed JSON."""
    return atomic_write_text(path, json.dumps(coco, indent=2, ensure_ascii=False) + "\n")


def clip_bbox_xywh(
    x: float,
    y: float,
    w: float,
    h: float,
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float] | None:
    """Clip a `[x, y, w, h]` box to image bounds; return `None` if degenerate."""
    x1 = max(0.0, min(float(img_width), float(x)))
    y1 = max(0.0, min(float(img_height), float(y)))
    x2 = max(0.0, min(float(img_width), float(x) + float(w)))
    y2 = max(0.0, min(float(img_height), float(y) + float(h)))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None
    return (round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2))


def polygon_to_bbox_and_area(
    polygons: list[list[float]],
    img_width: int,
    img_height: int,
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Compute a clipped `[x, y, w, h]` bounding box and shoelace area from COCO polygons."""
    xs: list[float] = []
    ys: list[float] = []
    total_area = 0.0
    for poly in polygons:
        if len(poly) < 6 or len(poly) % 2 != 0:
            continue
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        xs.extend(pts[:, 0].tolist())
        ys.extend(pts[:, 1].tolist())
        x_coords = pts[:, 0]
        y_coords = pts[:, 1]
        area = 0.5 * abs(
            float(np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1)))
        )
        total_area += area

    if not xs or not ys:
        return None, 0.0
    bbox = clip_bbox_xywh(
        min(xs),
        min(ys),
        max(xs) - min(xs),
        max(ys) - min(ys),
        img_width,
        img_height,
    )
    return bbox, round(total_area, 2)


def mask_to_polygons_and_bbox(
    binary_mask: np.ndarray,
    *,
    min_contour_points: int = 3,
) -> tuple[list[list[float]], tuple[float, float, float, float] | None, float]:
    """Convert a 2D binary instance mask to COCO polygons, tight `[x, y, w, h]`, and pixel area."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    pixel_area = float(np.count_nonzero(mask_u8))
    if pixel_area <= 0.0:
        return [], None, 0.0

    ys, xs = np.nonzero(mask_u8)
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    bbox = (round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2))

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        pts = contour.reshape(-1, 2)
        if pts.shape[0] < min_contour_points:
            continue
        flat = [float(coord) for coord in pts.reshape(-1).tolist()]
        if len(flat) >= 6:
            polygons.append(flat)

    # Fallback rectangle polygon for tiny thin regions where contour collapsed to < 3 pts
    if not polygons:
        polygons.append([x1, y1, x2, y1, x2, y2, x1, y2])

    return polygons, bbox, round(pixel_area, 2)


def is_border_truncated(
    bbox_xywh: tuple[float, float, float, float],
    img_width: int,
    img_height: int,
    *,
    margin_px: float = 2.0,
) -> bool:
    """Return True if a box touches any image border within `margin_px`."""
    x, y, w, h = bbox_xywh
    return (
        x <= margin_px
        or y <= margin_px
        or (x + w) >= (img_width - margin_px)
        or (y + h) >= (img_height - margin_px)
    )


def get_image_size(image_path: str | Path) -> tuple[int, int]:
    """Return `(width, height)` for an image file using OpenCV."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    height, width = img.shape[:2]
    return int(width), int(height)


def validate_canonical_coco(coco: dict[str, Any]) -> list[str]:
    """Return a list of schema violation strings for a canonical single-class COCO dict."""
    errors: list[str] = []
    for key in ("images", "annotations", "categories"):
        if key not in coco or not isinstance(coco[key], list):
            errors.append(f"Missing or invalid top-level list: {key!r}")
    if errors:
        return errors

    cats = coco["categories"]
    if len(cats) != 1 or cats[0].get("id") != LEAF_CATEGORY_ID or cats[0].get("name") != "leaf":
        errors.append("Canonical COCO must contain exactly one category: id=1, name='leaf'.")

    image_ids: set[int] = set()
    for img in coco["images"]:
        img_id = img.get("id")
        if not isinstance(img_id, int):
            errors.append(f"Image missing integer id: {img!r}")
            continue
        if img_id in image_ids:
            errors.append(f"Duplicate image id: {img_id}")
        image_ids.add(img_id)
        if not img.get("file_name"):
            errors.append(f"Image {img_id} missing file_name")
        if int(img.get("width", 0)) <= 0 or int(img.get("height", 0)) <= 0:
            errors.append(f"Image {img_id} has invalid dimensions")

    ann_ids: set[int] = set()
    for ann in coco["annotations"]:
        ann_id = ann.get("id")
        if not isinstance(ann_id, int):
            errors.append(f"Annotation missing integer id: {ann!r}")
            continue
        if ann_id in ann_ids:
            errors.append(f"Duplicate annotation id: {ann_id}")
        ann_ids.add(ann_id)
        if ann.get("image_id") not in image_ids:
            errors.append(f"Annotation {ann_id} references unknown image_id {ann.get('image_id')}")
        if ann.get("category_id") != LEAF_CATEGORY_ID:
            errors.append(f"Annotation {ann_id} must have category_id={LEAF_CATEGORY_ID}")
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            errors.append(f"Annotation {ann_id} has invalid bbox: {bbox!r}")
    return errors
