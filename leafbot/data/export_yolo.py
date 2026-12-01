"""COCO -> Ultralytics YOLO txt exporter and round-trip importer (P2.6 + P2b-scale)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from leafbot.data._io import atomic_write_text, iter_images
from leafbot.data.coco_utils import (
    LEAF_CATEGORY_ID,
    empty_coco,
    get_image_size,
    load_coco,
)
from leafbot.data.export_scale import (
    compute_dataset_scale_plan,
    copy_or_scale_image,
    write_scale_factors_json,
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
    scale_factor: float = 1.0
    scale_factors_json: Path | None = None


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
    scale_to_median_leaf_px: float | None = None,
    dataset_name: str | None = None,
) -> YoloExportResult:
    """Export canonical COCO JSON to Ultralytics YOLO format (`images/<split>`, `labels/<split>`).

    Negatives are copied with empty 0-byte `.txt` label files. `ignore=1` annotations are
    omitted from positive training labels. When `scale_to_median_leaf_px` is set, computes a
    per-dataset factor clamped to `[0.25, 2.0]` (never exceeding `max_long_side`) and writes
    `scale_factors.json` next to the export.
    """
    coco = load_coco(coco_or_path) if not isinstance(coco_or_path, dict) else coco_or_path
    ds_label = dataset_name or (
        Path(coco_or_path).stem if not isinstance(coco_or_path, dict) else split_name
    )
    img_root = Path(images_dir)
    dest = Path(out_dir)
    img_out_dir = dest / "images" / split_name
    lbl_out_dir = dest / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    plan = compute_dataset_scale_plan(coco, scale_to_median_leaf_px=scale_to_median_leaf_px)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if int(ann.get("ignore", 0)) != 0:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    num_images = 0
    num_boxes = 0
    written_names: set[str] = set()
    source_res: Counter[str] = Counter()
    output_res: Counter[str] = Counter()
    resulting_short_sides: list[float] = []
    capped_images = 0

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
        orig_w, orig_h, out_w, out_h, capped = copy_or_scale_image(
            src_img,
            dst_img,
            scale_factor=plan.factor,
            max_long_side=max_long_side,
        )
        source_res[f"{orig_w}x{orig_h}"] += 1
        output_res[f"{out_w}x{out_h}"] += 1
        if capped:
            capped_images += 1
        written_names.add(flat_name)
        num_images += 1

        meta_w = float(img_meta.get("width") or orig_w)
        meta_h = float(img_meta.get("height") or orig_h)
        sx = out_w / meta_w if meta_w > 0 else 1.0
        sy = out_h / meta_h if meta_h > 0 else 1.0

        lines: list[str] = []
        for ann in anns_by_img.get(int(img_meta["id"]), []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            w_scaled = bw * sx
            h_scaled = bh * sy
            if w_scaled > 0.0 and h_scaled > 0.0:
                resulting_short_sides.append(min(w_scaled, h_scaled))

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

            x1 = bx * sx
            y1 = by * sy
            xc = max(0.0, min(1.0, (x1 + w_scaled / 2.0) / out_w))
            yc = max(0.0, min(1.0, (y1 + h_scaled / 2.0) / out_h))
            nw = max(0.0, min(1.0, w_scaled / out_w))
            nh = max(0.0, min(1.0, h_scaled / out_h))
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
        copy_or_scale_image(
            neg_path,
            dst_img,
            scale_factor=plan.factor,
            max_long_side=max_long_side,
        )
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

    scale_json: Path | None = None
    if scale_to_median_leaf_px is not None:
        scale_json = write_scale_factors_json(
            dest / "scale_factors.json",
            dataset_name=ds_label,
            split_name=split_name,
            plan=plan,
            source_resolutions=source_res,
            output_resolutions=output_res,
            resulting_short_sides=resulting_short_sides,
            max_long_side=max_long_side,
            capped_images=capped_images,
        )

    return YoloExportResult(
        out_dir=dest,
        split_name=split_name,
        dataset_yaml=yaml_path,
        num_images=num_images,
        num_negatives=num_negatives,
        num_boxes=num_boxes,
        scale_factor=plan.factor,
        scale_factors_json=scale_json,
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
