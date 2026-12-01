"""Dataset inventory recount (`leafbot data stats`, P2.3 + P2b-scale) and QA agreement."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from leafbot.data._io import atomic_write_text, resolve_artifact_root
from leafbot.data.coco_utils import load_coco

REFERENCE_FRAME_HEIGHT_PX: float = 480.0
SCALE_QUANTILES: tuple[tuple[str, float], ...] = (
    ("p5", 5.0),
    ("p25", 25.0),
    ("p50", 50.0),
    ("p75", 75.0),
    ("p95", 95.0),
)


def _compute_quantiles(values: Sequence[float], *, decimals: int = 4) -> dict[str, float]:
    if not values:
        return {label: 0.0 for label, _ in SCALE_QUANTILES}
    arr = np.asarray(values, dtype=np.float64)
    return {
        label: round(float(np.percentile(arr, pct)), decimals) for label, pct in SCALE_QUANTILES
    }


@dataclass(frozen=True)
class DatasetStats:
    """Recounted statistics (including resolution and object-scale distributions) for a dataset."""

    name: str
    coco_path: str
    num_images: int
    num_annotated_images: int
    num_empty_images: int
    num_boxes: int
    num_masks: int
    num_ignore: int
    num_truncated: int
    resolutions: dict[str, int]
    size_buckets: dict[str, int]
    short_side_buckets: dict[str, int]
    area_min: float
    area_median: float
    area_mean: float
    area_p90: float
    area_max: float
    original_classes: dict[str, int]
    short_side_raw_px_median: float
    short_side_rel_h_quantiles: dict[str, float]
    box_height_rel_h_quantiles: dict[str, float]
    short_side_640x480_px_quantiles: dict[str, float]


def compute_dataset_stats(name: str, coco_path: str | Path) -> DatasetStats:
    """Compute image, box, mask, resolution histogram, and object-scale stats from COCO JSON."""
    path = Path(coco_path)
    coco = load_coco(path)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    resolutions: Counter[str] = Counter()
    img_heights: dict[int, float] = {}
    for img in images:
        w = int(img.get("width", 0))
        h = int(img.get("height", 0))
        resolutions[f"{w}x{h}"] += 1
        img_heights[int(img["id"])] = float(h)

    annotated_image_ids: set[int] = set()
    num_masks = 0
    num_ignore = 0
    num_truncated = 0
    areas: list[float] = []
    size_buckets: Counter[str] = Counter({"small": 0, "medium": 0, "large": 0})
    short_side_buckets: Counter[str] = Counter(
        {"<16px": 0, "16-32px": 0, "32-64px": 0, ">=64px": 0}
    )
    orig_classes: Counter[str] = Counter()

    active_short_sides_raw: list[float] = []
    active_short_rel_h: list[float] = []
    active_height_rel_h: list[float] = []
    active_short_eq480: list[float] = []
    all_short_sides_raw: list[float] = []
    all_short_rel_h: list[float] = []
    all_height_rel_h: list[float] = []
    all_short_eq480: list[float] = []

    for ann in annotations:
        img_id = int(ann["image_id"])
        annotated_image_ids.add(img_id)
        bbox = ann.get("bbox", [0.0, 0.0, 0.0, 0.0])
        bw = float(bbox[2])
        bh = float(bbox[3])
        area = float(ann.get("area") or (bw * bh))
        areas.append(area)

        if area < 32.0 * 32.0:
            size_buckets["small"] += 1
        elif area < 96.0 * 96.0:
            size_buckets["medium"] += 1
        else:
            size_buckets["large"] += 1

        short_side = min(bw, bh)
        if short_side < 16.0:
            short_side_buckets["<16px"] += 1
        elif short_side < 32.0:
            short_side_buckets["16-32px"] += 1
        elif short_side < 64.0:
            short_side_buckets["32-64px"] += 1
        else:
            short_side_buckets[">=64px"] += 1

        seg = ann.get("segmentation")
        if seg:
            num_masks += 1
        is_ignored = int(ann.get("ignore", 0)) != 0
        if is_ignored:
            num_ignore += 1
        if bool(ann.get("truncated", False)):
            num_truncated += 1

        orig_cls = str((ann.get("attributes") or {}).get("original_class", "leaf"))
        orig_classes[orig_cls] += 1

        img_h = img_heights.get(img_id, 0.0)
        if img_h > 0.0 and bw > 0.0 and bh > 0.0:
            scale_480 = REFERENCE_FRAME_HEIGHT_PX / img_h
            s_rel = short_side / img_h
            h_rel = bh / img_h
            s_eq = short_side * scale_480
            all_short_sides_raw.append(short_side)
            all_short_rel_h.append(s_rel)
            all_height_rel_h.append(h_rel)
            all_short_eq480.append(s_eq)
            if not is_ignored:
                active_short_sides_raw.append(short_side)
                active_short_rel_h.append(s_rel)
                active_height_rel_h.append(h_rel)
                active_short_eq480.append(s_eq)

    use_raw = active_short_sides_raw if active_short_sides_raw else all_short_sides_raw
    use_s_rel = active_short_rel_h if active_short_rel_h else all_short_rel_h
    use_h_rel = active_height_rel_h if active_height_rel_h else all_height_rel_h
    use_s_eq = active_short_eq480 if active_short_eq480 else all_short_eq480

    short_side_raw_median = round(float(np.median(use_raw)), 2) if use_raw else 0.0
    short_side_rel_q = _compute_quantiles(use_s_rel, decimals=4)
    box_height_rel_q = _compute_quantiles(use_h_rel, decimals=4)
    short_side_eq480_q = _compute_quantiles(use_s_eq, decimals=2)

    if areas:
        arr = np.asarray(areas, dtype=np.float64)
        area_min = round(float(np.min(arr)), 2)
        area_median = round(float(np.median(arr)), 2)
        area_mean = round(float(np.mean(arr)), 2)
        area_p90 = round(float(np.percentile(arr, 90)), 2)
        area_max = round(float(np.max(arr)), 2)
    else:
        area_min = area_median = area_mean = area_p90 = area_max = 0.0

    num_images = len(images)
    num_annotated = len(annotated_image_ids)
    return DatasetStats(
        name=name,
        coco_path=str(path),
        num_images=num_images,
        num_annotated_images=num_annotated,
        num_empty_images=max(0, num_images - num_annotated),
        num_boxes=len(annotations),
        num_masks=num_masks,
        num_ignore=num_ignore,
        num_truncated=num_truncated,
        resolutions=dict(sorted(resolutions.items())),
        size_buckets=dict(size_buckets),
        short_side_buckets=dict(short_side_buckets),
        area_min=area_min,
        area_median=area_median,
        area_mean=area_mean,
        area_p90=area_p90,
        area_max=area_max,
        original_classes=dict(orig_classes.most_common(20)),
        short_side_raw_px_median=short_side_raw_median,
        short_side_rel_h_quantiles=short_side_rel_q,
        box_height_rel_h_quantiles=box_height_rel_q,
        short_side_640x480_px_quantiles=short_side_eq480_q,
    )


def compute_scale_mismatch_warnings(
    stats_list: Sequence[DatasetStats],
    *,
    ratio_threshold: float = 2.0,
) -> list[str]:
    """Emit one-line warnings when two datasets differ >`ratio_threshold`x in 640x480 median."""
    warnings: list[str] = []
    valid = [
        st for st in stats_list if float(st.short_side_640x480_px_quantiles.get("p50", 0.0)) > 0.0
    ]
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a = valid[i]
            b = valid[j]
            ma = float(a.short_side_640x480_px_quantiles["p50"])
            mb = float(b.short_side_640x480_px_quantiles["p50"])
            hi, hi_m, lo, lo_m = (a, ma, b, mb) if ma >= mb else (b, mb, a, ma)
            ratio = hi_m / lo_m
            if ratio > ratio_threshold:
                warnings.append(
                    f"WARNING: Scale mismatch (>{ratio_threshold:.1f}x) between '{hi.name}' "
                    f"(median {hi_m:.1f} px @ 640x480-eq) and '{lo.name}' "
                    f"(median {lo_m:.1f} px @ 640x480-eq): ratio={ratio:.2f}x."
                )
    return warnings


def discover_coco_datasets(data_dir: str | Path) -> dict[str, Path]:
    """Discover converted COCO JSON files under `data_dir`."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    found: dict[str, Path] = {}
    for candidate in sorted(root.rglob("*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and {"images", "annotations", "categories"} <= data.keys():
            rel_parts = candidate.relative_to(root).parts
            if len(rel_parts) >= 2 and rel_parts[-2] == "annotations" and len(rel_parts) >= 3:
                ds_name = rel_parts[-3]
            elif len(rel_parts) >= 2:
                ds_name = rel_parts[0]
            else:
                ds_name = candidate.stem
            if ds_name in found:
                ds_name = f"{ds_name}_{candidate.stem}"
            found[ds_name] = candidate
    return found


def _fmt_quantiles(q: Mapping[str, float], *, fmt: str) -> str:
    return " / ".join(format(float(q.get(k, 0.0)), fmt) for k, _ in SCALE_QUANTILES)


def render_inventory_markdown(stats_list: list[DatasetStats]) -> str:
    """Format `INVENTORY.md` with counts, resolution histograms, scale quantiles, and warnings."""
    utc_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    warnings = compute_scale_mismatch_warnings(stats_list)
    lines = [
        "# Leafbot Dataset Inventory",
        "",
        f"> Generated automatically by `leafbot data stats` at {utc_iso}.",
        "",
    ]

    if warnings:
        lines.extend(["## Scale Mismatch Warnings", ""])
        for msg in warnings:
            lines.append(f"- {msg}")
        lines.append("")

    lines.extend(
        [
            "## Summary",
            "",
            (
                "| Dataset | Images | Annotated | Empty/Neg | Boxes | Masks | Ignore | Truncated | "
                "Small (<32^2) | Medium | Large (>=96^2) | Top Resolution |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    total_imgs = total_ann_imgs = total_empty = total_boxes = total_masks = 0
    total_ignore = total_trunc = total_small = total_med = total_large = 0

    for st in stats_list:
        top_res = max(st.resolutions.items(), key=lambda kv: kv[1])[0] if st.resolutions else "n/a"
        small = st.size_buckets.get("small", 0)
        med = st.size_buckets.get("medium", 0)
        large = st.size_buckets.get("large", 0)
        lines.append(
            f"| {st.name} | {st.num_images} | {st.num_annotated_images} | {st.num_empty_images} | "
            f"{st.num_boxes} | {st.num_masks} | {st.num_ignore} | {st.num_truncated} | "
            f"{small} | {med} | {large} | `{top_res}` |"
        )
        total_imgs += st.num_images
        total_ann_imgs += st.num_annotated_images
        total_empty += st.num_empty_images
        total_boxes += st.num_boxes
        total_masks += st.num_masks
        total_ignore += st.num_ignore
        total_trunc += st.num_truncated
        total_small += small
        total_med += med
        total_large += large

    lines.append(
        f"| **Total** | **{total_imgs}** | **{total_ann_imgs}** | **{total_empty}** | "
        f"**{total_boxes}** | **{total_masks}** | **{total_ignore}** | **{total_trunc}** | "
        f"**{total_small}** | **{total_med}** | **{total_large}** | - |"
    )

    lines.extend(
        [
            "",
            "## Image Resolution & Object Scale (640x480-Equivalent)",
            "",
            (
                "| Dataset | Raw Median Short Side (px) | Short Side / H (p5/p25/p50/p75/p95) | "
                "Box Height / H (p5/p25/p50/p75/p95) | "
                "Short Side @ 640x480-eq px (p5/p25/p50/p75/p95) |"
            ),
            "|---|---:|---|---|---|",
        ]
    )
    for st in stats_list:
        lines.append(
            f"| {st.name} | {st.short_side_raw_px_median:.2f} | "
            f"`{_fmt_quantiles(st.short_side_rel_h_quantiles, fmt='.3f')}` | "
            f"`{_fmt_quantiles(st.box_height_rel_h_quantiles, fmt='.3f')}` | "
            f"`{_fmt_quantiles(st.short_side_640x480_px_quantiles, fmt='.1f')}` |"
        )

    lines.extend(["", "## Box Area & Resolution Histogram Breakdown", ""])
    for st in stats_list:
        res_hist = sorted(st.resolutions.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.extend(
            [
                f"### {st.name}",
                "",
                (
                    f"- Box area (px^2): min={st.area_min}, median={st.area_median}, "
                    f"mean={st.area_mean}, p90={st.area_p90}, max={st.area_max}"
                ),
                (
                    "- Short-side buckets (raw px): "
                    + ", ".join(f"`{k}`: {v}" for k, v in st.short_side_buckets.items())
                ),
                (
                    "- Resolution histogram (`WxH`: count): "
                    + (", ".join(f"`{res}` ({cnt})" for res, cnt in res_hist) or "none")
                ),
                (
                    "- Short side @ 640x480-eq (px, scale=480/H): "
                    + ", ".join(
                        f"{k}={st.short_side_640x480_px_quantiles.get(k, 0.0):.2f}"
                        for k, _ in SCALE_QUANTILES
                    )
                ),
                "",
            ]
        )
    return "\n".join(lines)


def write_inventory(
    datasets: Mapping[str, str | Path],
    *,
    artifact_root: str | Path | None = None,
    out_path: str | Path | None = None,
    doc_copy_path: str | Path | None = None,
    json_out_path: str | Path | None = None,
) -> tuple[list[DatasetStats], Path]:
    """Recount every dataset and write `$ARTIFACT_ROOT/data/INVENTORY.md` (+ optional doc copy)."""
    stats_list = [compute_dataset_stats(name, path) for name, path in sorted(datasets.items())]
    warnings = compute_scale_mismatch_warnings(stats_list)
    markdown = render_inventory_markdown(stats_list)

    if out_path is not None:
        primary_out = Path(out_path)
    else:
        primary_out = resolve_artifact_root(artifact_root) / "data" / "INVENTORY.md"

    atomic_write_text(primary_out, markdown)
    if doc_copy_path is not None:
        atomic_write_text(doc_copy_path, markdown)
    if json_out_path is not None:
        payload = {
            "reference_height_px": int(REFERENCE_FRAME_HEIGHT_PX),
            "datasets": [asdict(st) for st in stats_list],
            "scale_warnings": warnings,
        }
        atomic_write_text(json_out_path, json.dumps(payload, indent=2) + "\n")
    return stats_list, primary_out


def _box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def compute_inter_annotator_f1(
    coco_a: str | Path | dict[str, Any],
    coco_b: str | Path | dict[str, Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute box-level F1 agreement at IoU >= `iou_threshold` between two labelers."""
    da = load_coco(coco_a) if not isinstance(coco_a, dict) else coco_a
    db = load_coco(coco_b) if not isinstance(coco_b, dict) else coco_b

    def _boxes_by_filename(coco: dict[str, Any]) -> dict[str, list[list[float]]]:
        id_to_name = {int(im["id"]): str(im["file_name"]) for im in coco.get("images", [])}
        grouped: dict[str, list[list[float]]] = {name: [] for name in id_to_name.values()}
        for ann in coco.get("annotations", []):
            if int(ann.get("ignore", 0)) != 0:
                continue
            fname = id_to_name.get(int(ann["image_id"]))
            if fname is not None:
                grouped[fname].append([float(v) for v in ann["bbox"]])
        return grouped

    boxes_a = _boxes_by_filename(da)
    boxes_b = _boxes_by_filename(db)
    shared_files = sorted(set(boxes_a) & set(boxes_b))

    tp = 0
    total_a = 0
    total_b = 0
    for fname in shared_files:
        list_a = boxes_a[fname]
        list_b = boxes_b[fname]
        total_a += len(list_a)
        total_b += len(list_b)
        matched_b: set[int] = set()
        for ba in list_a:
            best_iou = 0.0
            best_idx = -1
            for idx_b, bb in enumerate(list_b):
                if idx_b in matched_b:
                    continue
                iou = _box_iou_xywh(ba, bb)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx_b
            if best_idx >= 0:
                matched_b.add(best_idx)
                tp += 1

    precision = tp / total_a if total_a > 0 else (1.0 if total_b == 0 else 0.0)
    recall = tp / total_b if total_b > 0 else (1.0 if total_a == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "shared_images": float(len(shared_files)),
        "matched_boxes": float(tp),
        "boxes_a": float(total_a),
        "boxes_b": float(total_b),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
