"""COCO -> Ultralytics YOLO txt exporter and round-trip importer (P2.6)."""

from __future__ import annotations

import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from leafbot.data._io import atomic_write_text, iter_images
from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    empty_coco,
    get_image_size,
    load_coco,
)


@dataclass(frozen=True)
class YoloExportResult:
    """Summary of a YOLO export split."""

    out_dir: Path
    split_name: str
    dataset_yaml: Path
    num_images: int
    num_negatives: int
    num_boxes: int


def _copy_or_resize_image(
    src_path: Path,
    dst_path: Path,
    *,
    max_long_side: int | None,
) -> tuple[int, int, float]:
    """Copy or resize an image so its long side <= `max_long_side`; return `(w, h, scale)`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image during export: {src_path}")
    orig_h, orig_w = img.shape[:2]
    long_side = max(orig_w, orig_h)
    if max_long_side is None or long_side <= max_long_side:
        shutil.copy2(src_path, dst_path)
        return int(orig_w), int(orig_h), 1.0

    scale = float(max_long_side) / float(long_side)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(dst_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise RuntimeError(f"Failed to write resized image: {dst_path}")
    return new_w, new_h, scale


def _unique_flat_name(file_name: str) -> str:
    """Flatten nested POSIX paths deterministically to avoid stem collisions."""
    parts = [p for p in Path(file_name).parts if p not in {".", "..", "/", "\\"}]
    return "__".join(parts)


def export_coco_to_yolo(
    coco_or_path: str | Path | dict[str, Any],
    images_dir: str | Path,
    out_dir: str | Path,
    *,
    split_name: str = "train",
    negative_images: Sequence[str | Path] | None = None,
    include_masks: bool = False,
    max_long_side: int | None = None,
) -> YoloExportResult:
    """Export canonical COCO JSON to Ultralytics YOLO format (`images/<split>`, `labels/<split>`).

    Negatives are copied with empty 0-byte `.txt` label files. `ignore=1` annotations are
    omitted from positive training labels.
    """
    coco = load_coco(coco_or_path) if not isinstance(coco_or_path, dict) else coco_or_path
    img_root = Path(images_dir)
    dest = Path(out_dir)
    img_out_dir = dest / "images" / split_name
    lbl_out_dir = dest / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if int(ann.get("ignore", 0)) != 0:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    num_images = 0
    num_boxes = 0
    written_names: set[str] = set()

    for img_meta in coco.get("images", []):
        rel_name = str(img_meta["file_name"])
        src_img = img_root / rel_name
        if not src_img.is_file():
            alt = img_root / Path(rel_name).name
            if alt.is_file():
                src_img = alt
            else:
                raise FileNotFoundError(f"COCO image not found: {src_img}")

        flat_name = _unique_flat_name(rel_name)
        dst_img = img_out_dir / flat_name
        out_w, out_h, scale = _copy_or_resize_image(src_img, dst_img, max_long_side=max_long_side)
        written_names.add(flat_name)
        num_images += 1

        orig_w = float(img_meta.get("width") or out_w)
        orig_h = float(img_meta.get("height") or out_h)
        sx = out_w / orig_w if orig_w > 0 else scale
        sy = out_h / orig_h if orig_h > 0 else scale

        lines: list[str] = []
        for ann in anns_by_img.get(int(img_meta["id"]), []):
            seg = ann.get("segmentation")
            if include_masks and isinstance(seg, list) and seg and isinstance(seg[0], list):
                poly = seg[0]
                if len(poly) >= 6 and len(poly) % 2 == 0:
                    coords: list[str] = []
                    for idx in range(0, len(poly), 2):
                        nx = max(0.0, min(1.0, (float(poly[idx]) * sx) / out_w))
                        ny = max(0.0, min(1.0, (float(poly[idx + 1]) * sy) / out_h))
                        coords.append(f"{nx:.6f} {ny:.6f}")
                    lines.append("0 " + " ".join(coords))
                    num_boxes += 1
                    continue

            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            x1 = bx * sx
            y1 = by * sy
            w = bw * sx
            h = bh * sy
            xc = max(0.0, min(1.0, (x1 + w / 2.0) / out_w))
            yc = max(0.0, min(1.0, (y1 + h / 2.0) / out_h))
            nw = max(0.0, min(1.0, w / out_w))
            nh = max(0.0, min(1.0, h / out_h))
            if nw <= 0.0 or nh <= 0.0:
                continue
            lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            num_boxes += 1

        lbl_path = lbl_out_dir / f"{Path(flat_name).stem}.txt"
        content = "\n".join(lines) + ("\n" if lines else "")
        atomic_write_text(lbl_path, content)

    num_negatives = 0
    for neg_item in negative_images or []:
        neg_path = Path(neg_item)
        if not neg_path.is_file():
            raise FileNotFoundError(f"Negative image not found: {neg_path}")
        flat_name = f"neg__{neg_path.name}"
        if flat_name in written_names:
            flat_name = f"neg_{num_negatives:04d}__{neg_path.name}"
        dst_img = img_out_dir / flat_name
        _copy_or_resize_image(neg_path, dst_img, max_long_side=max_long_side)
        # Empty 0-byte label file for negative image
        atomic_write_text(lbl_out_dir / f"{Path(flat_name).stem}.txt", "")
        written_names.add(flat_name)
        num_negatives += 1

    yaml_path = dest / "dataset.yaml"
    if yaml_path.is_file():
        yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    else:
        yaml_data = {}
    yaml_data["path"] = str(dest.resolve())
    yaml_data[split_name] = f"images/{split_name}"
    yaml_data["names"] = {0: "leaf"}
    atomic_write_text(yaml_path, yaml.safe_dump(yaml_data, sort_keys=False))

    return YoloExportResult(
        out_dir=dest,
        split_name=split_name,
        dataset_yaml=yaml_path,
        num_images=num_images,
        num_negatives=num_negatives,
        num_boxes=num_boxes,
    )


def import_yolo_to_coco(
    yolo_dir: str | Path,
    *,
    split_name: str = "train",
) -> dict[str, Any]:
    """Re-import an Ultralytics YOLO split back into canonical COCO JSON (for round-trip tests)."""
    root = Path(yolo_dir)
    img_dir = root / "images" / split_name
    lbl_dir = root / "labels" / split_name
    if not img_dir.is_dir():
        raise FileNotFoundError(f"YOLO images split directory not found: {img_dir}")

    coco = empty_coco(f"Re-imported from YOLO split '{split_name}'")
    image_id = 1
    ann_id = 1

    for img_path in iter_images(img_dir, recursive=True):
        width, height = get_image_size(img_path)
        rel_name = img_path.relative_to(img_dir).as_posix()
        coco["images"].append(
            {
                "id": image_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
            }
        )

        lbl_path = lbl_dir / img_path.relative_to(img_dir).with_suffix(".txt")
        if lbl_path.is_file():
            for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                if len(parts) == 5:
                    _, xc_s, yc_s, bw_s, bh_s = parts
                    bw = float(bw_s) * width
                    bh = float(bh_s) * height
                    x = float(xc_s) * width - bw / 2.0
                    y = float(yc_s) * height - bh / 2.0
                    coco["annotations"].append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": LEAF_CATEGORY_ID,
                            "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                            "area": round(bw * bh, 2),
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1
                else:
                    # YOLO-seg polygon: class x1 y1 x2 y2 ...
                    vals = [float(v) for v in parts[1:]]
                    if len(vals) >= 6 and len(vals) % 2 == 0:
                        poly: list[float] = []
                        xs: list[float] = []
                        ys: list[float] = []
                        for idx in range(0, len(vals), 2):
                            px = vals[idx] * width
                            py = vals[idx + 1] * height
                            poly.extend([round(px, 2), round(py, 2)])
                            xs.append(px)
                            ys.append(py)
                        x = min(xs)
                        y = min(ys)
                        bw = max(xs) - x
                        bh = max(ys) - y
                        coco["annotations"].append(
                            {
                                "id": ann_id,
                                "image_id": image_id,
                                "category_id": LEAF_CATEGORY_ID,
                                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                                "area": round(bw * bh, 2),
                                "segmentation": [poly],
                                "iscrowd": 0,
                            }
                        )
                        ann_id += 1
        image_id += 1

    return coco
