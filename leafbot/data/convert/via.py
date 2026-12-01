"""VGG Image Annotator (VIA) JSON converter (BRACOT) -> canonical single-class COCO JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    clip_bbox_xywh,
    empty_coco,
    get_image_size,
    is_border_truncated,
    polygon_to_bbox_and_area,
    save_coco,
)


def _ellipse_polygon(cx: float, cy: float, rx: float, ry: float, num_pts: int = 24) -> list[float]:
    coords: list[float] = []
    for idx in range(num_pts):
        theta = 2.0 * math.pi * idx / num_pts
        coords.extend([round(cx + rx * math.cos(theta), 2), round(cy + ry * math.sin(theta), 2)])
    return coords


def _extract_via_entries(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Support both VIA v2 direct mapping and VIA project wrapper (`_via_img_metadata`)."""
    meta = raw.get("_via_img_metadata", raw)
    if not isinstance(meta, dict):
        raise ValueError("VIA JSON must contain a dictionary of image metadata entries.")
    return [entry for entry in meta.values() if isinstance(entry, dict) and "filename" in entry]


def _resolve_via_image(images_dir: Path, filename: str) -> Path | None:
    direct = images_dir / filename
    if direct.is_file():
        return direct
    for candidate in images_dir.rglob(Path(filename).name):
        if candidate.is_file():
            return candidate
    return None


def convert_via_to_coco(
    via_json: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert VIA JSON annotations (BRACOT) to canonical single-class `leaf` COCO JSON."""
    src_path = Path(via_json)
    img_root = Path(images_dir)
    if not src_path.is_file():
        raise FileNotFoundError(f"VIA JSON not found: {src_path}")

    raw = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"VIA JSON root must be an object: {src_path}")

    entries = _extract_via_entries(raw)
    coco = empty_coco("Converted from VIA JSON to canonical leaf COCO")
    image_id = 1
    ann_id = 1

    for entry in sorted(entries, key=lambda e: str(e.get("filename", ""))):
        filename = str(entry["filename"]).strip()
        resolved_img = _resolve_via_image(img_root, filename)

        width = int(entry.get("width") or 0)
        height = int(entry.get("height") or 0)
        if (width <= 0 or height <= 0) and resolved_img is not None:
            width, height = get_image_size(resolved_img)
        if width <= 0 or height <= 0:
            raise ValueError(f"Cannot determine image size for VIA entry {filename!r}")

        if resolved_img is not None:
            try:
                rel_name = resolved_img.resolve().relative_to(img_root.resolve()).as_posix()
            except ValueError:
                rel_name = resolved_img.name
        else:
            rel_name = Path(filename).as_posix()

        coco["images"].append(
            {
                "id": image_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
            }
        )

        raw_regions = entry.get("regions") or []
        regions_iter = raw_regions.values() if isinstance(raw_regions, dict) else raw_regions

        for region in regions_iter:
            if not isinstance(region, dict):
                continue
            shape = region.get("shape_attributes") or {}
            reg_attrs = region.get("region_attributes") or {}
            shape_name = str(shape.get("name") or "").lower()

            segmentation: list[list[float]] | None = None
            bbox: tuple[float, float, float, float] | None = None
            area = 0.0

            if shape_name in {"polygon", "polyline"}:
                xs = shape.get("all_points_x") or []
                ys = shape.get("all_points_y") or []
                if len(xs) >= 3 and len(xs) == len(ys):
                    poly: list[float] = []
                    for px, py in zip(xs, ys, strict=True):
                        poly.extend([float(px), float(py)])
                    segmentation = [poly]
                    bbox, area = polygon_to_bbox_and_area(segmentation, width, height)
            elif shape_name == "rect":
                bbox = clip_bbox_xywh(
                    float(shape.get("x", 0.0)),
                    float(shape.get("y", 0.0)),
                    float(shape.get("width", 0.0)),
                    float(shape.get("height", 0.0)),
                    width,
                    height,
                )
                if bbox is not None:
                    area = round(bbox[2] * bbox[3], 2)
            elif shape_name in {"ellipse", "circle"}:
                cx = float(shape.get("cx", 0.0))
                cy = float(shape.get("cy", 0.0))
                rx = float(shape.get("rx", shape.get("r", 0.0)))
                ry = float(shape.get("ry", shape.get("r", 0.0)))
                if rx > 0 and ry > 0:
                    poly = _ellipse_polygon(cx, cy, rx, ry)
                    segmentation = [poly]
                    bbox, area = polygon_to_bbox_and_area(segmentation, width, height)

            if bbox is None:
                continue

            orig_class = str(
                reg_attrs.get("class")
                or reg_attrs.get("label")
                or reg_attrs.get("name")
                or reg_attrs.get("type")
                or "leaf"
            ).strip()
            attrs: dict[str, Any] = {"original_class": orig_class}
            for k, v in reg_attrs.items():
                if k not in attrs:
                    attrs[k] = v

            ann_entry: dict[str, Any] = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": LEAF_CATEGORY_ID,
                "bbox": list(bbox),
                "area": area if area > 0 else round(bbox[2] * bbox[3], 2),
                "iscrowd": 0,
                "ignore": 0,
                "truncated": is_border_truncated(bbox, width, height),
                "attributes": attrs,
            }
            if segmentation is not None:
                ann_entry["segmentation"] = segmentation
            coco["annotations"].append(ann_entry)
            ann_id += 1

        image_id += 1

    if output_path is not None:
        save_coco(coco, output_path)
    return coco
