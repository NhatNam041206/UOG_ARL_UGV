"""Per-tag slice evaluation (lighting, occlusion, background, session) (P3.3)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

DEFAULT_SLICE_TAGS: tuple[str, ...] = ("lighting", "occlusion", "background", "session_id")


def write_synthetic_manifest(
    images_dir: str | Path,
    manifest_path: str | Path,
    *,
    split_prefix: str = "val",
) -> Path:
    """Write a deterministic synthetic `manifest.csv` for slice-evaluation demos and tests."""
    img_dir = Path(images_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_dir}")
    img_paths = sorted(
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    out_path = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image", "plant_id", "session_id", "lighting", "occlusion", "background"],
        )
        writer.writeheader()
        for idx, img_path in enumerate(img_paths):
            rel = f"{split_prefix}/{img_path.name}" if split_prefix else img_path.name
            writer.writerow(
                {
                    "image": rel,
                    "plant_id": f"p{idx}",
                    "session_id": "s01" if idx % 2 == 0 else "s02",
                    "lighting": "sun" if idx % 2 == 0 else "shade",
                    "occlusion": "low",
                    "background": "soil",
                }
            )
    return out_path


def load_manifest_tags(manifest_path: str | Path) -> dict[str, dict[str, str]]:
    """Read `manifest.csv` into a lookup keyed by both full image path and basename."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    lookup: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            image_key = (row.get("image") or "").strip().replace("\\", "/")
            if not image_key:
                continue
            cleaned = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
            lookup[image_key] = cleaned
            lookup[Path(image_key).name] = cleaned
    return lookup


def evaluate_slices(
    gt_coco: dict[str, Any],
    predictions: list[dict[str, Any]],
    *,
    manifest_path: str | Path | None = None,
    image_tags: dict[str, dict[str, str]] | None = None,
    tag_columns: tuple[str, ...] = DEFAULT_SLICE_TAGS,
    operating_threshold: float = 0.55,
    area_ranges: list[list[float]] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute COCO metrics per manifest tag value (e.g. lighting=sun/shade)."""
    from leafbot.eval.coco_eval import evaluate_coco_dicts

    if image_tags is None:
        if manifest_path is None:
            raise ValueError("Either `manifest_path` or `image_tags` must be provided.")
        tags_lookup = load_manifest_tags(manifest_path)
    else:
        tags_lookup = image_tags

    images = gt_coco.get("images", [])
    annotations = gt_coco.get("annotations", [])
    categories = gt_coco.get("categories", [{"id": 1, "name": "leaf"}])

    slices_out: dict[str, dict[str, dict[str, Any]]] = {}
    for col in tag_columns:
        grouped_imgs: dict[str, list[dict[str, Any]]] = {}
        for img in images:
            fname = str(img["file_name"]).replace("\\", "/")
            row = tags_lookup.get(fname) or tags_lookup.get(Path(fname).name)
            if not row:
                continue
            tag_val = row.get(col) or (row.get("session") if col == "session_id" else "")
            if not tag_val:
                continue
            grouped_imgs.setdefault(tag_val, []).append(img)

        if not grouped_imgs:
            continue

        col_results: dict[str, dict[str, Any]] = {}
        for tag_val in sorted(grouped_imgs):
            subset_imgs = grouped_imgs[tag_val]
            subset_ids = {int(img["id"]) for img in subset_imgs}
            sub_gt = {
                "images": subset_imgs,
                "annotations": [a for a in annotations if int(a["image_id"]) in subset_ids],
                "categories": categories,
            }
            sub_preds = [p for p in predictions if int(p["image_id"]) in subset_ids]
            sub_metrics = evaluate_coco_dicts(
                sub_gt,
                sub_preds,
                operating_threshold=operating_threshold,
                area_ranges=area_ranges,
            )
            sub_metrics.pop("pr_curve", None)
            col_results[tag_val] = sub_metrics

        slices_out[col] = col_results

    return slices_out
