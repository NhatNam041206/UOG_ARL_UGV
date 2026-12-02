"""Labelbox JSON converter (RoCoLe) -> canonical single-class COCO JSON."""

from __future__ import annotations

import json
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
from leafbot.data.names import resolve_reference


def _extract_labelbox_records(raw: Any) -> list[dict[str, Any]]:
    """Normalize Labelbox JSON (list of rows, NDJSON, or single dict) into a list."""
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        return [raw]
    raise ValueError("Labelbox JSON must be a JSON object or list of objects.")


def _load_json_or_ndjson(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _extract_objects_and_classifications(
    row: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Support both legacy Labelbox v1 (`Label.objects`) and v2 (`projects.*.labels`) schemas."""
    # Legacy v1 format (used by RoCoLe)
    if "External ID" in row or "Label" in row:
        external_id = str(row.get("External ID") or row.get("ID") or "").strip()
        label = row.get("Label")
        objects: list[dict[str, Any]] = []
        classifications: dict[str, Any] = {}
        if isinstance(label, dict):
            raw_objects = label.get("objects")
            if isinstance(raw_objects, list):
                objects.extend(o for o in raw_objects if isinstance(o, dict))
            else:
                # RoCoLe (Labelbox v1 export): {"Leaf": [{"state": "healthy", "geometry": [...]}],
                # "classification": "healthy"}. The polygon and its state are kept; the plain
                # "classification" string is read below.
                for item in label.get("Leaf") or []:
                    if isinstance(item, dict) and isinstance(item.get("geometry"), list):
                        objects.append(
                            {
                                "value": "leaf",
                                "polygon": item["geometry"],
                                "state": item.get("state"),
                            }
                        )
                # Very old Labelbox format: {"Label": {"leaf_class": [{"geometry": [...]}]}}
                for cls_name, geom_list in label.items():
                    if cls_name in {"classifications", "classification", "Leaf"}:
                        continue
                    if not isinstance(geom_list, list):
                        continue
                    for item in geom_list:
                        if isinstance(item, dict) and "geometry" in item:
                            objects.append({"value": cls_name, "polygon": item["geometry"]})
            raw_cls = label.get("classifications")
            if isinstance(raw_cls, list):
                for entry in raw_cls:
                    if isinstance(entry, dict):
                        key = str(entry.get("value") or entry.get("title") or "classification")
                        ans = entry.get("answer")
                        if isinstance(ans, dict):
                            classifications[key] = ans.get("value") or ans.get("title")
                        else:
                            classifications[key] = ans
        plain = label.get("classification") if isinstance(label, dict) else None
        if isinstance(plain, str) and plain.strip():
            classifications["classification"] = plain.strip()
        return external_id, objects, classifications

    # Labelbox v2 format
    data_row = row.get("data_row") or {}
    external_id = str(data_row.get("external_id") or data_row.get("id") or "").strip()
    objects_v2: list[dict[str, Any]] = []
    classifications_v2: dict[str, Any] = {}
    projects = row.get("projects") or {}
    if isinstance(projects, dict):
        for proj in projects.values():
            if not isinstance(proj, dict):
                continue
            for lbl in proj.get("labels", []):
                if not isinstance(lbl, dict):
                    continue
                anns = lbl.get("annotations") or {}
                for obj in anns.get("objects", []):
                    if isinstance(obj, dict):
                        objects_v2.append(obj)
                for cls_item in anns.get("classifications", []):
                    if isinstance(cls_item, dict):
                        key = str(cls_item.get("name") or cls_item.get("value") or "classification")
                        radio = cls_item.get("radio_answer")
                        if isinstance(radio, dict):
                            classifications_v2[key] = radio.get("name") or radio.get("value")
    return external_id, objects_v2, classifications_v2


def _resolve_image_path(images_dir: Path, external_id: str) -> Path | None:
    return resolve_reference(images_dir, images_dir, external_id)


def convert_labelbox_to_coco(
    labelbox_json: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert Labelbox JSON/NDJSON (RoCoLe) to canonical single-class `leaf` COCO JSON.

    Keeps polygon masks when present and preserves original class and leaf-side metadata
    in `annotation["attributes"]`.
    """
    src_path = Path(labelbox_json)
    img_root = Path(images_dir)
    if not src_path.is_file():
        raise FileNotFoundError(f"Labelbox JSON not found: {src_path}")

    rows = _extract_labelbox_records(_load_json_or_ndjson(src_path))
    coco = empty_coco("Converted from Labelbox JSON to canonical leaf COCO")

    image_id = 1
    ann_id = 1

    for row in rows:
        external_id, objects, row_classifications = _extract_objects_and_classifications(row)
        if not external_id:
            continue

        resolved_img = _resolve_image_path(img_root, external_id)
        width = int(row.get("width") or (row.get("media_attributes") or {}).get("width") or 0)
        height = int(row.get("height") or (row.get("media_attributes") or {}).get("height") or 0)
        if (width <= 0 or height <= 0) and resolved_img is not None:
            width, height = get_image_size(resolved_img)
        if width <= 0 or height <= 0:
            raise ValueError(f"Cannot determine image size for Labelbox row {external_id!r}")

        if resolved_img is not None:
            try:
                rel_name = resolved_img.resolve().relative_to(img_root.resolve()).as_posix()
            except ValueError:
                rel_name = resolved_img.name
        else:
            rel_name = Path(external_id).as_posix()

        img_entry: dict[str, Any] = {
            "id": image_id,
            "file_name": rel_name,
            "width": width,
            "height": height,
        }
        if row_classifications:
            img_entry["attributes"] = dict(row_classifications)
        coco["images"].append(img_entry)

        for obj in objects:
            orig_class = str(
                row_classifications.get("classification")
                or obj.get("title")
                or obj.get("name")
                or obj.get("value")
                or "leaf"
            ).strip()
            segmentation: list[list[float]] | None = None
            bbox: tuple[float, float, float, float] | None = None
            area = 0.0

            if isinstance(obj.get("polygon"), list) and obj["polygon"]:
                pts: list[float] = []
                for pt in obj["polygon"]:
                    if isinstance(pt, dict) and "x" in pt and "y" in pt:
                        pts.extend([float(pt["x"]), float(pt["y"])])
                if len(pts) >= 6:
                    segmentation = [pts]
                    bbox, area = polygon_to_bbox_and_area(segmentation, width, height)
            elif isinstance(obj.get("bbox"), dict):
                b = obj["bbox"]
                bbox = clip_bbox_xywh(
                    float(b.get("left", 0.0)),
                    float(b.get("top", 0.0)),
                    float(b.get("width", 0.0)),
                    float(b.get("height", 0.0)),
                    width,
                    height,
                )
                if bbox is not None:
                    area = round(bbox[2] * bbox[3], 2)
            elif isinstance(obj.get("bounding_box"), dict):
                b = obj["bounding_box"]
                bbox = clip_bbox_xywh(
                    float(b.get("left", 0.0)),
                    float(b.get("top", 0.0)),
                    float(b.get("width", 0.0)),
                    float(b.get("height", 0.0)),
                    width,
                    height,
                )
                if bbox is not None:
                    area = round(bbox[2] * bbox[3], 2)

            if bbox is None:
                continue

            attrs: dict[str, Any] = {"original_class": orig_class}
            if row_classifications:
                attrs.update(row_classifications)
            if obj.get("state") is not None:
                attrs["state"] = obj["state"]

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
