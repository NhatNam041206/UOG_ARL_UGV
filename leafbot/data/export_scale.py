"""Object-scale normalization helpers for dataset exporters (P2b-scale)."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data._io import atomic_write_text

SCALE_CLAMP_MIN: float = 0.25
SCALE_CLAMP_MAX: float = 2.0


@dataclass(frozen=True)
class ScalePlan:
    """Computed per-dataset object-scale normalization parameters."""

    target_median_leaf_px: float | None
    source_median_short_side_px: float
    raw_factor: float
    factor: float
    clamped: bool
    clamp_range: tuple[float, float] = (SCALE_CLAMP_MIN, SCALE_CLAMP_MAX)


def compute_dataset_scale_plan(
    coco: dict[str, Any],
    *,
    scale_to_median_leaf_px: float | None,
) -> ScalePlan:
    """Compute clamped per-dataset scale factor `N / median(leaf short side)` in `[0.25, 2.0]`."""
    short_sides = [
        min(float(ann["bbox"][2]), float(ann["bbox"][3]))
        for ann in coco.get("annotations", [])
        if int(ann.get("ignore", 0)) == 0
        and len(ann.get("bbox", [])) == 4
        and float(ann["bbox"][2]) > 0.0
        and float(ann["bbox"][3]) > 0.0
    ]
    source_med = float(np.median(short_sides)) if short_sides else 0.0

    if scale_to_median_leaf_px is None:
        return ScalePlan(
            target_median_leaf_px=None,
            source_median_short_side_px=round(source_med, 4),
            raw_factor=1.0,
            factor=1.0,
            clamped=False,
        )

    if scale_to_median_leaf_px <= 0.0:
        raise ValueError(f"scale_to_median_leaf_px must be positive, got {scale_to_median_leaf_px}")

    if source_med <= 0.0:
        return ScalePlan(
            target_median_leaf_px=float(scale_to_median_leaf_px),
            source_median_short_side_px=0.0,
            raw_factor=1.0,
            factor=1.0,
            clamped=False,
        )

    raw_factor = float(scale_to_median_leaf_px) / source_med
    clamped_factor = min(SCALE_CLAMP_MAX, max(SCALE_CLAMP_MIN, raw_factor))
    clamped = abs(clamped_factor - raw_factor) > 1e-9
    return ScalePlan(
        target_median_leaf_px=float(scale_to_median_leaf_px),
        source_median_short_side_px=round(source_med, 4),
        raw_factor=round(raw_factor, 6),
        factor=round(clamped_factor, 6),
        clamped=clamped,
    )


def copy_or_scale_image(
    src_path: Path,
    dst_path: Path,
    *,
    scale_factor: float = 1.0,
    max_long_side: int | None = None,
) -> tuple[int, int, int, int, bool]:
    """Copy or resize an image by `scale_factor`, never exceeding `max_long_side`.

    Returns `(orig_w, orig_h, out_w, out_h, capped_by_max_long_side)`.
    When `scale_factor == 1.0`, behaves identically to the original `max_long_side`-only resize.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image during export: {src_path}")
    orig_h, orig_w = img.shape[:2]
    long_side = max(orig_w, orig_h)

    eff_scale = float(scale_factor)
    capped = False
    if max_long_side is not None and long_side * eff_scale > float(max_long_side):
        eff_scale = float(max_long_side) / float(long_side)
        capped = True

    if abs(eff_scale - 1.0) < 1e-9:
        shutil.copy2(src_path, dst_path)
        return int(orig_w), int(orig_h), int(orig_w), int(orig_h), capped

    out_w = max(1, int(round(orig_w * eff_scale)))
    out_h = max(1, int(round(orig_h * eff_scale)))
    if max_long_side is not None:
        if out_w > max_long_side:
            out_w = int(max_long_side)
        if out_h > max_long_side:
            out_h = int(max_long_side)

    interp = cv2.INTER_AREA if eff_scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (out_w, out_h), interpolation=interp)
    ext = dst_path.suffix.lower()
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if ext in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(dst_path), resized, params):
        raise RuntimeError(f"Failed to write resized image: {dst_path}")
    return int(orig_w), int(orig_h), out_w, out_h, capped


def scale_coco_segmentation(
    seg: Any,
    sx: float,
    sy: float,
    out_w: int,
    out_h: int,
) -> Any:
    """Scale COCO polygon lists or RLE dict masks consistently to `(out_w, out_h)`."""
    if isinstance(seg, list):
        scaled: list[list[float]] = []
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts: list[float] = []
            for idx in range(0, len(poly), 2):
                nx = max(0.0, min(float(out_w), float(poly[idx]) * sx))
                ny = max(0.0, min(float(out_h), float(poly[idx + 1]) * sy))
                pts.append(round(nx, 2))
                pts.append(round(ny, 2))
            scaled.append(pts)
        return scaled

    if isinstance(seg, dict) and "counts" in seg and "size" in seg:
        from pycocotools import mask as mask_utils

        counts = seg["counts"]
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(seg, seg["size"][0], seg["size"][1])
        else:
            rle = {
                "size": list(seg["size"]),
                "counts": counts.encode("utf-8") if isinstance(counts, str) else counts,
            }
        binary = mask_utils.decode(rle)
        if binary.ndim == 3:
            binary = binary[:, :, 0]
        resized_mask = cv2.resize(
            binary.astype(np.uint8),
            (int(out_w), int(out_h)),
            interpolation=cv2.INTER_NEAREST,
        )
        encoded = mask_utils.encode(np.asfortranarray(resized_mask.astype(np.uint8)))
        encoded_counts = encoded["counts"]
        if isinstance(encoded_counts, bytes):
            encoded_counts = encoded_counts.decode("utf-8")
        return {"size": [int(out_h), int(out_w)], "counts": encoded_counts}

    return seg


def write_scale_factors_json(
    out_path: str | Path,
    *,
    dataset_name: str,
    split_name: str,
    plan: ScalePlan,
    source_resolutions: Counter[str],
    output_resolutions: Counter[str],
    resulting_short_sides: list[float],
    max_long_side: int | None,
    capped_images: int,
) -> Path:
    """Write or merge per-dataset scaling provenance into `scale_factors.json`."""
    target = Path(out_path)
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    else:
        existing = {}

    datasets_map = dict(existing.get("datasets") or {})
    resulting_med = (
        round(float(np.median(resulting_short_sides)), 4) if resulting_short_sides else 0.0
    )
    entry_key = f"{dataset_name}:{split_name}" if dataset_name in datasets_map else dataset_name
    datasets_map[entry_key] = {
        "dataset": dataset_name,
        "split": split_name,
        "source_resolutions": dict(sorted(source_resolutions.items())),
        "output_resolutions": dict(sorted(output_resolutions.items())),
        "source_median_leaf_short_side_px": plan.source_median_short_side_px,
        "raw_scale_factor": plan.raw_factor,
        "scale_factor": plan.factor,
        "clamped": plan.clamped,
        "clamp_range": list(plan.clamp_range),
        "max_long_side": max_long_side,
        "max_long_side_capped_images": capped_images,
        "resulting_median_leaf_short_side_px": resulting_med,
    }
    payload = {
        "target_median_leaf_px": plan.target_median_leaf_px,
        "clamp_range": list(plan.clamp_range),
        "max_long_side": max_long_side,
        "datasets": datasets_map,
    }
    return atomic_write_text(target, json.dumps(payload, indent=2) + "\n")
