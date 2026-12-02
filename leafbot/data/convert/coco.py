"""COCO JSON normalizer -> canonical single-class `leaf` COCO JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    clip_bbox_xywh,
    empty_coco,
    get_image_size,
    is_border_truncated,
    load_coco,
    save_coco,
)
from leafbot.data.convert.rle import is_rle, rle_to_polygons
from leafbot.data.names import resolve_reference


def convert_coco_to_canonical(
    coco_json: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    ignore_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Remap an arbitrary multi-class COCO JSON into canonical single-class `leaf` COCO JSON.

    Keeps polygon segmentations and saves original category names in
    `annotation["attributes"]["original_class"]`. Run-length (RLE) masks are decoded and written as
    polygons, so the canonical file holds polygons only. An image file name is resolved under
    `images_dir` (directly, then by base name) and stored relative to `images_dir`.
    """
    src = load_coco(coco_json)
    img_root = Path(images_dir)
    excluded = {c.strip().lower() for c in (ignore_classes or {"background", "soil", "weed"})}

    cat_names: dict[int, str] = {
        int(cat["id"]): str(cat.get("name", "leaf")) for cat in src.get("categories", [])
    }

    coco = empty_coco("Normalized from COCO JSON to canonical single-class leaf COCO")
    img_id_map: dict[int, int] = {}
    img_dims: dict[int, tuple[int, int]] = {}

    next_img_id = 1
    for img in src.get("images", []):
        old_id = int(img["id"])
        file_name = Path(str(img["file_name"])).as_posix()
        width = int(img.get("width") or 0)
        height = int(img.get("height") or 0)
        resolved = resolve_reference(img_root, img_root, file_name)
        if resolved is not None:
            try:
                file_name = resolved.resolve().relative_to(img_root.resolve()).as_posix()
            except ValueError:
                file_name = resolved.name
        if (width <= 0 or height <= 0) and resolved is not None:
            width, height = get_image_size(resolved)
        if width <= 0 or height <= 0:
            raise ValueError(f"Cannot determine dimensions for COCO image {file_name!r}")

        img_id_map[old_id] = next_img_id
        img_dims[next_img_id] = (width, height)
        new_img = {
            "id": next_img_id,
            "file_name": file_name,
            "width": width,
            "height": height,
        }
        if "attributes" in img and isinstance(img["attributes"], dict):
            new_img["attributes"] = dict(img["attributes"])
        coco["images"].append(new_img)
        next_img_id += 1

    next_ann_id = 1
    for ann in src.get("annotations", []):
        old_img_id = int(ann["image_id"])
        if old_img_id not in img_id_map:
            continue
        orig_class = cat_names.get(int(ann.get("category_id", 1)), "leaf")
        if orig_class.strip().lower() in excluded:
            continue

        new_img_id = img_id_map[old_img_id]
        width, height = img_dims[new_img_id]
        seg = ann.get("segmentation")
        polygons: list[list[float]] = []
        mask_box: tuple[float, float, float, float] | None = None
        mask_area = 0.0
        if is_rle(seg):
            polygons, mask_box, mask_area = rle_to_polygons(seg)
        raw_bbox = ann.get("bbox")
        if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
            source_box: list[float] | None = [float(v) for v in raw_bbox]
        elif mask_box is not None:
            source_box = list(mask_box)
        else:
            continue
        bbox = clip_bbox_xywh(
            source_box[0],
            source_box[1],
            source_box[2],
            source_box[3],
            width,
            height,
        )
        if bbox is None:
            continue

        attrs = dict(ann.get("attributes") or {})
        attrs.setdefault("original_class", orig_class)

        area = float(ann.get("area") or mask_area or (bbox[2] * bbox[3]))
        new_ann: dict[str, Any] = {
            "id": next_ann_id,
            "image_id": new_img_id,
            "category_id": LEAF_CATEGORY_ID,
            "bbox": list(bbox),
            "area": round(area, 2),
            "iscrowd": int(ann.get("iscrowd", 0)),
            "ignore": int(ann.get("ignore", 0)),
            "truncated": bool(ann.get("truncated", is_border_truncated(bbox, width, height))),
            "attributes": attrs,
        }
        if is_rle(seg):
            attrs["segmentation_source"] = "rle"
            if polygons:
                new_ann["segmentation"] = polygons
        elif seg:
            new_ann["segmentation"] = seg
        coco["annotations"].append(new_ann)
        next_ann_id += 1

    if output_path is not None:
        save_coco(coco, output_path)
    return coco
