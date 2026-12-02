"""Pascal VOC XML converter (FieldPlant, PlantDoc) -> canonical single-class COCO JSON."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    clip_bbox_xywh,
    empty_coco,
    get_image_size,
    is_border_truncated,
    save_coco,
)
from leafbot.data.names import resolve_reference


def _find_image_file(
    images_dir: Path, filename: str, xml_stem: str, search_dir: Path | None = None
) -> Path | None:
    """Resolve an image named by a VOC XML: next to the XML first, then the images root."""
    folder = search_dir or images_dir
    found = resolve_reference(images_dir, folder, filename)
    if found is not None:
        return found
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        alt = folder / f"{xml_stem}{ext}"
        if alt.is_file():
            return alt
    return None


IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


def _find_image_by_stem(images_dir: Path, stem: str, search_dir: Path) -> Path | None:
    """The image whose file name (without extension) is `stem`: next to the XML, then anywhere."""
    for folder in (search_dir, images_dir):
        for suffix in sorted(IMAGE_SUFFIXES):
            candidate = folder / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    matches = sorted(
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.stem == stem and p.suffix.lower() in IMAGE_SUFFIXES
    )
    return matches[0] if matches else None


def convert_voc_to_coco(
    annotations_dir: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    ignore_classes: set[str] | None = None,
    bind_by_stem: bool = False,
) -> dict[str, Any]:
    """Convert a directory of Pascal VOC XML files to canonical single-class `leaf` COCO JSON.

    Preserves the original XML `<name>` in `annotation["attributes"]["original_class"]`.

    By default the image is the one named by the XML `<filename>`. With `bind_by_stem=True`, an XML
    whose `<filename>` names a different file is bound to the image that has the XML's own file
    name; the stale `<filename>` is kept in the image attributes as `xml_filename`.
    """
    ann_root = Path(annotations_dir)
    img_root = Path(images_dir)
    if not ann_root.exists():
        raise FileNotFoundError(f"VOC annotations path not found: {ann_root}")

    xml_files = [ann_root] if ann_root.is_file() else sorted(ann_root.rglob("*.xml"))
    excluded = {c.strip().lower() for c in (ignore_classes or set())}

    coco = empty_coco("Converted from Pascal VOC XML to canonical leaf COCO")
    image_id = 1
    ann_id = 1

    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        raw_filename = (root.findtext("filename") or "").strip()
        resolved_img: Path | None = None
        if bind_by_stem and raw_filename and Path(raw_filename).stem != xml_path.stem:
            resolved_img = _find_image_by_stem(img_root, xml_path.stem, xml_path.parent)
        stale_filename = resolved_img is not None
        if resolved_img is None:
            resolved_img = _find_image_file(
                img_root, raw_filename or xml_path.stem, xml_path.stem, xml_path.parent
            )

        size_el = root.find("size")
        width = int(float(size_el.findtext("width") or 0)) if size_el is not None else 0
        height = int(float(size_el.findtext("height") or 0)) if size_el is not None else 0
        size_from_xml = width > 0 and height > 0
        if (width <= 0 or height <= 0) and resolved_img is not None:
            width, height = get_image_size(resolved_img)
        if width <= 0 or height <= 0:
            raise ValueError(f"Cannot determine image size for VOC file: {xml_path}")

        if resolved_img is not None:
            try:
                rel_name = resolved_img.resolve().relative_to(img_root.resolve()).as_posix()
            except ValueError:
                rel_name = resolved_img.name
        else:
            rel_name = Path(raw_filename).as_posix() if raw_filename else f"{xml_path.stem}.jpg"

        image_attrs: dict[str, Any] = {
            # "xml": the annotation declares this size (orientation check uses it).
            "size_source": "xml" if size_from_xml else "image",
        }
        if stale_filename:
            image_attrs["xml_filename"] = raw_filename
        coco["images"].append(
            {
                "id": image_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
                "attributes": image_attrs,
            }
        )

        for obj in root.findall("object"):
            orig_class = (obj.findtext("name") or "leaf").strip()
            if orig_class.lower() in excluded:
                continue
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.findtext("xmin") or 0.0)
            ymin = float(bndbox.findtext("ymin") or 0.0)
            xmax = float(bndbox.findtext("xmax") or 0.0)
            ymax = float(bndbox.findtext("ymax") or 0.0)

            bbox = clip_bbox_xywh(xmin, ymin, xmax - xmin, ymax - ymin, width, height)
            if bbox is None:
                continue

            truncated_flag = (obj.findtext("truncated") or "0").strip() == "1"
            difficult_flag = (obj.findtext("difficult") or "0").strip() == "1"
            truncated = truncated_flag or is_border_truncated(bbox, width, height)

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": LEAF_CATEGORY_ID,
                    "bbox": list(bbox),
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "ignore": 1 if difficult_flag else 0,
                    "truncated": truncated,
                    "attributes": {
                        "original_class": orig_class,
                        "difficult": difficult_flag,
                    },
                }
            )
            ann_id += 1

        image_id += 1

    if output_path is not None:
        save_coco(coco, output_path)
    return coco
