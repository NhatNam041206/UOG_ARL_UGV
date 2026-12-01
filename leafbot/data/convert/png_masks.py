"""PNG instance mask converter (PhenoBench, GrowliFlower, ReLeaf, CVPPP LSC, KOMATSUNA)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data._io import iter_images
from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    empty_coco,
    get_image_size,
    is_border_truncated,
    mask_to_polygons_and_bbox,
    save_coco,
)


def _find_matching_mask(masks_dir: Path, img_path: Path, img_root: Path) -> Path | None:
    """Match an RGB image to its PNG instance mask by relative stem or common suffixes."""
    rel = img_path.relative_to(img_root)
    stems = [
        rel.with_suffix(".png"),
        rel.with_name(f"{rel.stem}_label.png"),
        rel.with_name(f"{rel.stem}_mask.png"),
        rel.with_name(f"{rel.stem.replace('_rgb', '_label')}.png"),
    ]
    for candidate_rel in stems:
        candidate = masks_dir / candidate_rel
        if candidate.is_file():
            return candidate
    for suffix in ("", "_label", "_mask"):
        alt = masks_dir / f"{img_path.stem}{suffix}.png"
        if alt.is_file():
            return alt
    return None


def _extract_instance_masks(mask_img: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Extract `(instance_id, binary_mask)` pairs from 1-channel integer or 3-channel RGB masks."""
    if mask_img.ndim == 2:
        unique_ids = np.unique(mask_img)
        instances: list[tuple[int, np.ndarray]] = []
        for inst_id in unique_ids:
            if int(inst_id) == 0:
                continue
            instances.append((int(inst_id), mask_img == inst_id))
        return instances

    if mask_img.ndim == 3:
        # Pack RGB/BGR channels into a single 24-bit integer per pixel (black=0 is background)
        rgb = mask_img[:, :, :3].astype(np.int32)
        packed = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
        unique_colors = np.unique(packed)
        instances_rgb: list[tuple[int, np.ndarray]] = []
        for idx, color_val in enumerate(unique_colors, start=1):
            if int(color_val) == 0:
                continue
            instances_rgb.append((idx, packed == color_val))
        return instances_rgb

    raise ValueError(f"Unsupported mask image shape: {mask_img.shape}")


def convert_png_masks_to_coco(
    masks_dir: str | Path,
    images_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    min_area_px: float = 16.0,
    original_class: str = "leaf_instance",
) -> dict[str, Any]:
    """Convert PNG instance masks (16-bit/8-bit ID or RGB color-coded) to canonical COCO JSON.

    Every non-zero instance ID becomes one `leaf` annotation with polygon segmentation and
    tight bounding box.
    """
    mask_root = Path(masks_dir)
    img_root = Path(images_dir)
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {mask_root}")

    images = iter_images(img_root, recursive=True)
    coco = empty_coco("Converted from PNG instance masks to canonical leaf COCO")
    image_id = 1
    ann_id = 1

    for img_path in images:
        width, height = get_image_size(img_path)
        rel_name = img_path.resolve().relative_to(img_root.resolve()).as_posix()
        coco["images"].append(
            {
                "id": image_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
            }
        )

        mask_path = _find_matching_mask(mask_root, img_path, img_root)
        if mask_path is not None:
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask_img is None:
                raise ValueError(f"Failed to read PNG instance mask: {mask_path}")
            if mask_img.shape[0] != height or mask_img.shape[1] != width:
                mask_img = cv2.resize(
                    mask_img,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            for inst_id, binary_mask in _extract_instance_masks(mask_img):
                polygons, bbox, area = mask_to_polygons_and_bbox(binary_mask)
                if bbox is None or area < min_area_px:
                    continue
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": LEAF_CATEGORY_ID,
                        "bbox": list(bbox),
                        "area": area,
                        "segmentation": polygons,
                        "iscrowd": 0,
                        "ignore": 0,
                        "truncated": is_border_truncated(bbox, width, height),
                        "attributes": {
                            "original_class": original_class,
                            "instance_id": inst_id,
                        },
                    }
                )
                ann_id += 1

        image_id += 1

    if output_path is not None:
        save_coco(coco, output_path)
    return coco
