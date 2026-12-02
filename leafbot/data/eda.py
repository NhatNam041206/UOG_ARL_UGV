"""Per-dataset exploratory data analysis (EDA) for canonical single-class `leaf` COCO files.

For one dataset it writes `eda/<name>/`:
- `eda.json`: every number, machine readable (schema 1);
- `EDA.md`: the same numbers as a readable report with "not available" notes where data is missing;
- `plots/*.png`: resolution, box size (pixels and 640x480 equivalent), aspect ratio,
  boxes per image, area, side and class bars when present;
- `plots/sample_grid.png`: a seeded random sample of images with their boxes drawn.

Size statistics reuse `leafbot.data.stats` (P2b): `compute_dataset_stats` for counts, resolution
histograms, short-side and height quantiles at 640x480 equivalent scale, and original classes.
Near-duplicates reuse `leafbot.data.dedup`, and the group-leakage check reuses
`leafbot.data.splits` (`check_split_leakage`). Missing fields never crash: each missing piece is
reported in `notes` and in the report.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.data.coco_utils import load_coco
from leafbot.data.dedup import group_near_duplicates
from leafbot.data.manifest import load_manifest
from leafbot.data.orientation import read_in_frame
from leafbot.data.splits import check_split_leakage, load_splits_dir
from leafbot.data.stats import (
    REFERENCE_FRAME_HEIGHT_PX,
    DatasetStats,
    _box_iou_xywh,
    _compute_quantiles,
    compute_dataset_stats,
    compute_scale_mismatch_warnings,
)

EDA_SCHEMA = 1
BOX_TOLERANCE_PX = 1.0  # boxes may exceed the image by this much before they count as outside
DUPLICATE_IOU = 0.9  # two boxes in one image with IoU >= this are reported as duplicates
ASPECT_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<0.5 (tall)", 0.0, 0.5),
    ("0.5-0.75", 0.5, 0.75),
    ("0.75-1.0", 0.75, 1.0),
    ("1.0-1.5", 1.0, 1.5),
    ("1.5-2.0", 1.5, 2.0),
    (">=2.0 (wide)", 2.0, math.inf),
)
SPLIT_FILES: tuple[str, ...] = ("train", "val", "test", "negatives")


class EdaError(ValueError):
    """Raised only for inputs that make EDA meaningless (the COCO file itself is missing or bad)."""


@dataclass
class EdaResult:
    name: str
    out_dir: Path
    eda_json: Path
    eda_md: Path
    plots: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _hist(values: Sequence[float], bins: Sequence[float]) -> dict[str, int]:
    counts, _ = np.histogram(np.asarray(values, dtype=np.float64), bins=bins)
    return {f"{bins[i]:g}-{bins[i + 1]:g}": int(c) for i, c in enumerate(counts)}


def _quantiles(values: Sequence[float], decimals: int = 4) -> dict[str, float]:
    return _compute_quantiles(list(values), decimals=decimals)


def _plot_bar(counts: Mapping[str, int], title: str, xlabel: str, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=100)
    keys = list(counts.keys())
    ax.bar(range(len(keys)), [counts[k] for k in keys])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_hist(
    values: Sequence[float], title: str, xlabel: str, path: Path, bins: int = 30
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=100)
    if len(values):
        ax.hist(np.asarray(values, dtype=np.float64), bins=bins)
    else:
        ax.text(0.5, 0.5, "no values", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _label_frame(img: Mapping[str, Any]) -> str:
    """The frame the image's labels use (leafbot/data/orientation.py). Ambiguous reads stored."""
    frame = str((img.get("attributes") or {}).get("label_frame", "none"))
    return frame if frame in {"stored", "displayed", "none"} else "stored"


def _sample_grid(
    items: Sequence[tuple[str, np.ndarray, list[list[float]]]],
    path: Path,
    *,
    tile_w: int = 320,
    tile_h: int = 240,
    cols: int = 4,
) -> Path:
    """Letterbox each (caption, BGR image, COCO boxes) into a tile and save one grid PNG."""
    rows = max(1, math.ceil(len(items) / cols))
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for k, (caption, image, boxes) in enumerate(items):
        h, w = image.shape[:2]
        scale = min(tile_w / w, tile_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        ox, oy = (tile_w - nw) // 2, (tile_h - nh) // 2
        tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        tile[oy : oy + nh, ox : ox + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        for bx, by, bw, bh in boxes:
            x1, y1 = int(bx * scale) + ox, int(by * scale) + oy
            x2, y2 = int((bx + bw) * scale) + ox, int((by + bh) * scale) + oy
            cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(tile, caption[:44], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        r, c = divmod(k, cols)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
    cv2.imwrite(str(path), canvas)
    return path


def run_eda(
    name: str,
    coco_path: str | Path,
    images_dir: str | Path | None,
    out_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    splits_dir: str | Path | None = None,
    grid_samples: int = 12,
    seed: int = 0,
    max_hamming: int = 6,
) -> EdaResult:
    """Run EDA on one canonical COCO dataset and write `eda.json`, `EDA.md`, and plots."""
    coco_file = Path(coco_path)
    if not coco_file.is_file():
        raise EdaError(f"[{name}] canonical COCO file not found: {coco_file}")
    try:
        coco = load_coco(coco_file)
    except (ValueError, json.JSONDecodeError) as exc:
        raise EdaError(f"[{name}] canonical COCO file is not readable JSON: {exc}") from exc

    out = Path(out_dir)
    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    plots: list[Path] = []

    images = [img for img in coco.get("images") or [] if isinstance(img, dict)]
    anns = [ann for ann in coco.get("annotations") or [] if isinstance(ann, dict)]
    if not images:
        notes.append(
            "No images listed in the COCO file: image checks and statistics not available."
        )
    if not anns:
        notes.append("No annotations in the COCO file: box statistics not available.")
    if "categories" not in coco:
        notes.append("COCO file has no 'categories' field (single class `leaf` assumed).")

    stats: DatasetStats | None = None
    try:
        stats = compute_dataset_stats(name, coco_file)
    except (KeyError, TypeError, ValueError) as exc:
        notes.append(f"Dataset statistics (P2b stats) not available: {exc}")

    img_root = Path(images_dir) if images_dir is not None else None
    have_images = img_root is not None and img_root.is_dir()
    if not have_images:
        notes.append(
            "Images directory missing: file checks (missing, corrupt, size mismatch), duplicate "
            "images, and the sample grid are skipped."
        )

    by_id: dict[int, dict[str, Any]] = {}
    for img in images:
        if "id" in img:
            by_id[int(img["id"])] = img

    # --- image files: missing, corrupt, size mismatch -----------------------------------
    missing_files: list[str] = []
    corrupt_files: list[str] = []
    size_mismatch: list[str] = []
    decoded: dict[int, tuple[int, int]] = {}  # image id -> (height, width), in the label frame
    frame_by_id: dict[int, str] = {}
    paths: dict[int, Path] = {}
    if have_images:
        for img in images:
            if "id" not in img or "file_name" not in img:
                continue
            iid = int(img["id"])
            path = img_root / str(img["file_name"])  # type: ignore[operator]
            paths[iid] = path
            if not path.is_file():
                missing_files.append(str(img["file_name"]))
                continue
            frame = _label_frame(img)
            frame_by_id[iid] = frame
            pixels = read_in_frame(path, frame)
            if pixels is None:
                corrupt_files.append(str(img["file_name"]))
                continue
            h, w = pixels.shape[:2]
            decoded[iid] = (h, w)
            declared = (int(img.get("height", h)), int(img.get("width", w)))
            if declared != (h, w):
                size_mismatch.append(
                    f"{img['file_name']}: declared {declared[1]}x{declared[0]}, decoded {w}x{h}"
                )

    # --- boxes: geometry, sanity, sizes ---------------------------------------------------
    per_image: Counter[int] = Counter()
    zero_area: list[str] = []
    outside: list[str] = []
    orphan = 0
    boxes_by_image: dict[int, list[list[float]]] = {}
    rec_short_eq: list[float] = []
    rec_area_raw: list[float] = []
    rec_area_eq: list[float] = []
    rec_aspect: list[float] = []
    rec_height_rel: list[float] = []
    side_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    for ann in anns:
        if "image_id" not in ann:
            orphan += 1
            continue
        iid = int(ann["image_id"])
        if iid not in by_id:
            orphan += 1
            continue
        per_image[iid] += 1
        bbox = ann.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        x, y, bw, bh = (float(v) for v in (list(bbox) + [0.0] * 4)[:4])
        ann_label = str(ann.get("id", f"image {iid}"))
        if bw <= 0.0 or bh <= 0.0:
            zero_area.append(f"ann {ann_label} on image {iid}: w={bw:g}, h={bh:g}")
            continue
        boxes_by_image.setdefault(iid, []).append([x, y, bw, bh])
        attrs = ann.get("attributes") or {}
        if "side" in attrs:
            side_counts[str(attrs["side"])] += 1
        class_counts[str(attrs.get("original_class", "leaf"))] += 1

        dims = decoded.get(iid) or (
            int(by_id[iid].get("height", 0) or 0),
            int(by_id[iid].get("width", 0) or 0),
        )
        img_h, img_w = dims
        if img_h > 0 and img_w > 0:
            if (
                x < -BOX_TOLERANCE_PX
                or y < -BOX_TOLERANCE_PX
                or x + bw > img_w + BOX_TOLERANCE_PX
                or y + bh > img_h + BOX_TOLERANCE_PX
            ):
                outside.append(
                    f"ann {ann_label} on image {iid}: box {[x, y, bw, bh]} vs {img_w}x{img_h}"
                )
            scale = REFERENCE_FRAME_HEIGHT_PX / img_h
            rec_short_eq.append(min(bw, bh) * scale)
            rec_area_raw.append(bw * bh)
            rec_area_eq.append(bw * bh * scale * scale)
            rec_height_rel.append(bh / img_h)
        rec_aspect.append(bw / bh)

    images_without = [int(i) for i in by_id if per_image.get(int(i), 0) == 0]
    boxes_per_image_counts = [per_image.get(int(i), 0) for i in by_id]

    # --- duplicate boxes (same image, IoU >= DUPLICATE_IOU) -------------------------------
    duplicate_boxes: list[str] = []
    for iid, boxes in boxes_by_image.items():
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                if _box_iou_xywh(boxes[a], boxes[b]) >= DUPLICATE_IOU:
                    duplicate_boxes.append(
                        f"image {iid}: boxes {a} and {b} overlap (IoU >= {DUPLICATE_IOU})"
                    )

    # --- near-duplicate images --------------------------------------------------------------
    dup_report: dict[str, Any] = {"checked": False, "reason": "images not available"}
    dedup_map: dict[str, str] = {}
    if have_images and paths:
        existing = [p for iid, p in sorted(paths.items()) if p.is_file() and iid in decoded]
        if len(existing) >= 2:
            result = group_near_duplicates(existing, max_hamming=max_hamming, keep="first")
            multi = {gid: members for gid, members in result.groups.items() if len(members) > 1}
            dedup_map = {item.image: item.dedup_group for item in result.items}
            dup_report = {
                "checked": True,
                "max_hamming": max_hamming,
                "groups": len(multi),
                "images_in_groups": sum(len(m) for m in multi.values()),
                "redundant_images": sum(len(m) - 1 for m in multi.values()),
                "examples": [m for m in list(multi.values())[:10]],
            }
        else:
            dup_report = {"checked": False, "reason": "fewer than two readable images"}

    # --- group leakage (manifest + split files) --------------------------------------------
    leakage: dict[str, Any] = {"checked": False, "reason": "no manifest given"}
    if manifest_path is not None and Path(manifest_path).is_file():
        rows = load_manifest(manifest_path)
        leakage = {
            "checked": False,
            "reason": (
                "manifest found but no split files: leakage is checked in the training data step"
            ),
            "manifest_rows": len(rows),
            "plants": len({r.plant_id for r in rows}),
            "sessions": len({r.session_id for r in rows}),
            "violations": [],
        }
        if splits_dir is not None and all(
            (Path(splits_dir) / f"{s}.txt").is_file() for s in ("train", "val", "test")
        ):
            splits = load_splits_dir(splits_dir)
            violations = check_split_leakage(splits, rows, dedup_groups=dedup_map or None)
            leakage.update(
                {
                    "checked": True,
                    "reason": "compared against split files",
                    "violations": violations,
                }
            )

    # --- sample grid ----------------------------------------------------------------------
    grid_info: dict[str, Any] = {"written": False, "reason": "images not available"}
    if have_images and paths:
        candidates = [iid for iid in sorted(paths) if iid in decoded and per_image.get(iid, 0) > 0]
        if not candidates:
            candidates = [iid for iid in sorted(paths) if iid in decoded]
        if candidates:
            rng = np.random.default_rng(seed)
            take = min(grid_samples, len(candidates))
            chosen = sorted(rng.choice(len(candidates), size=take, replace=False))
            items = []
            for pos in chosen:
                iid = candidates[int(pos)]
                pixels = read_in_frame(paths[iid], frame_by_id.get(iid, "stored"))
                if pixels is None:
                    continue
                boxes = boxes_by_image.get(iid, [])
                items.append((f"{by_id[iid].get('file_name', iid)}", pixels, boxes))
            if items:
                grid_path = _sample_grid(items, plots_dir / "sample_grid.png")
                plots.append(grid_path)
                grid_info = {
                    "written": True,
                    "path": str(grid_path.relative_to(out)).replace("\\", "/"),
                    "samples": len(items),
                    "seed": seed,
                }
            else:
                grid_info = {"written": False, "reason": "no decodable images"}

    # --- plots ----------------------------------------------------------------------------
    try:
        if stats is not None and stats.resolutions:
            top = dict(sorted(stats.resolutions.items(), key=lambda kv: -kv[1])[:12])
            plots.append(
                _plot_bar(top, "Image resolutions (top 12)", "WxH", plots_dir / "resolutions.png")
            )
        if stats is not None and stats.short_side_640x480_px_quantiles:
            plots.append(
                _plot_hist(
                    rec_short_eq,
                    "Short side at 640x480-equivalent scale",
                    "px",
                    plots_dir / "short_side_eq480.png",
                )
            )
        plots.append(
            _plot_hist(
                [r for r in rec_area_raw],
                "Box area, original pixels",
                "px^2",
                plots_dir / "area_raw.png",
            )
        )
        plots.append(
            _plot_hist(
                rec_area_eq,
                "Box area, 640x480-equivalent",
                "px^2",
                plots_dir / "area_eq480.png",
            )
        )
        plots.append(
            _plot_hist(rec_aspect, "Box aspect ratio (w/h)", "w/h", plots_dir / "aspect.png")
        )
        plots.append(
            _plot_hist(
                boxes_per_image_counts,
                "Boxes per image (including empty images)",
                "boxes",
                plots_dir / "boxes_per_image.png",
                bins=max(5, min(30, max(boxes_per_image_counts, default=1) + 1)),
            )
        )
        if side_counts:
            plots.append(
                _plot_bar(dict(side_counts), "Side labels", "side", plots_dir / "sides.png")
            )
        if (
            stats is not None
            and stats.original_classes
            and any(k != "leaf" for k in stats.original_classes)
        ):
            plots.append(
                _plot_bar(
                    dict(stats.original_classes),
                    "Original classes",
                    "original_class",
                    plots_dir / "original_classes.png",
                )
            )
    except ImportError as exc:
        notes.append(f"Plots skipped (matplotlib not available): {exc}")

    # --- assemble eda.json ----------------------------------------------------------------
    aspect_hist = {}
    for label, lo, hi in ASPECT_BUCKETS:
        aspect_hist[label] = int(sum(1 for a in rec_aspect if lo <= a < hi))

    payload: dict[str, Any] = {
        "schema": EDA_SCHEMA,
        "name": name,
        "coco_path": str(coco_file),
        "images_dir": str(img_root) if img_root is not None else None,
        "counts": {
            "images": len(images),
            "annotated_images": len([i for i in by_id if per_image.get(i, 0) > 0]),
            "empty_images": len(images_without),
            "boxes": len(anns),
            "valid_boxes": len(rec_aspect),
            "ignore_boxes": int(sum(1 for a in anns if int(a.get("ignore", 0) or 0) != 0)),
            "truncated_boxes": int(sum(1 for a in anns if bool(a.get("truncated", False)))),
            "mask_boxes": int(sum(1 for a in anns if a.get("segmentation"))),
            "orphan_annotations": orphan,
            "missing_image_files": len(missing_files),
            "corrupt_image_files": len(corrupt_files),
            "size_mismatch_images": len(size_mismatch),
        },
        "resolutions": dict(stats.resolutions) if stats is not None else {},
        "boxes_per_image": {
            "histogram": {str(k): v for k, v in sorted(Counter(boxes_per_image_counts).items())},
            "quantiles": _quantiles(boxes_per_image_counts, decimals=2),
        },
        "box_size": {
            "short_side_raw_px_median": stats.short_side_raw_px_median if stats else None,
            "short_side_640x480_px_quantiles": (
                stats.short_side_640x480_px_quantiles if stats else {}
            ),
            "height_rel_to_image_quantiles": _quantiles(rec_height_rel),
            "area_raw_px2_quantiles": _quantiles(rec_area_raw, decimals=2),
            "area_640x480_px2_quantiles": _quantiles(rec_area_eq, decimals=2),
            "size_buckets_coco_default": stats.size_buckets if stats else {},
        },
        "aspect": {"quantiles": _quantiles(rec_aspect), "histogram": aspect_hist},
        "original_classes": dict(stats.original_classes) if stats else {},
        "side_labels": dict(side_counts),
        "sanity": {
            "outside_image": {"count": len(outside), "examples": outside[:10]},
            "zero_or_negative_area": {"count": len(zero_area), "examples": zero_area[:10]},
            "duplicate_boxes": {"count": len(duplicate_boxes), "examples": duplicate_boxes[:10]},
            "images_without_annotations": {
                "count": len(images_without),
                "examples": [str(by_id[i].get("file_name", i)) for i in images_without[:10]],
            },
            "missing_image_files": {"count": len(missing_files), "examples": missing_files[:10]},
            "corrupt_image_files": {"count": len(corrupt_files), "examples": corrupt_files[:10]},
            "size_mismatch": {"count": len(size_mismatch), "examples": size_mismatch[:10]},
        },
        "duplicates": dup_report,
        "leakage": leakage,
        "sample_grid": grid_info,
        "plots": [str(p.relative_to(out)).replace("\\", "/") for p in plots],
        "stats": asdict(stats) if stats is not None else None,
        "notes": notes,
    }
    eda_json = out / "eda.json"
    eda_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    eda_md = out / "EDA.md"
    eda_md.write_text(render_eda_markdown(payload), encoding="utf-8")
    return EdaResult(
        name=name,
        out_dir=out,
        eda_json=eda_json,
        eda_md=eda_md,
        plots=plots,
        notes=notes,
        summary=payload,
    )


def _md_table(rows: Sequence[tuple[str, Any]]) -> str:
    lines = ["| Item | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def _md_quantiles(q: Mapping[str, float], unit: str) -> str:
    if not q:
        return "not available"
    return " / ".join(f"{k} {v:g}{unit}" for k, v in q.items())


def render_eda_markdown(p: Mapping[str, Any]) -> str:
    """Format `EDA.md` from the `eda.json` payload (numbers only come from `p`)."""
    c = p["counts"]
    lines = [
        f"# EDA: {p['name']}",
        "",
        f"- Canonical COCO: `{p['coco_path']}`",
        f"- Images directory: `{p['images_dir'] or 'not given'}`",
        "",
        "## Counts",
        "",
        _md_table(
            [
                ("Images", c["images"]),
                ("Annotated images", c["annotated_images"]),
                ("Empty images (no boxes)", c["empty_images"]),
                ("Boxes (all)", c["boxes"]),
                ("Valid boxes (positive area)", c["valid_boxes"]),
                ("Ignore boxes", c["ignore_boxes"]),
                ("Truncated boxes", c["truncated_boxes"]),
                ("Boxes with masks", c["mask_boxes"]),
                ("Annotations with unknown image id", c["orphan_annotations"]),
            ]
        ),
        "",
        "## Image files",
        "",
        _md_table(
            [
                ("Missing files", c["missing_image_files"]),
                ("Corrupt or unreadable files", c["corrupt_image_files"]),
                ("Declared size differs from decoded size", c["size_mismatch_images"]),
            ]
        ),
        "",
        "## Resolutions (WxH: images)",
        "",
        "not available"
        if not p["resolutions"]
        else ", ".join(f"{k}: {v}" for k, v in p["resolutions"].items()),
        "",
        "## Box size",
        "",
        f"- Short side, 640x480-equivalent (px), quantiles: "
        f"{_md_quantiles(p['box_size']['short_side_640x480_px_quantiles'], ' px')}",
        f"- Median short side in original pixels: {p['box_size']['short_side_raw_px_median']}",
        f"- Box height relative to image height, quantiles: "
        f"{_md_quantiles(p['box_size']['height_rel_to_image_quantiles'], '')}",
        f"- Area in original pixels^2, quantiles: "
        f"{_md_quantiles(p['box_size']['area_raw_px2_quantiles'], '')}",
        f"- Area at 640x480-equivalent, quantiles: "
        f"{_md_quantiles(p['box_size']['area_640x480_px2_quantiles'], '')}",
        "- COCO size buckets (small/medium/large): "
        f"{p['box_size']['size_buckets_coco_default'] or 'not available'}",
        "",
        "## Aspect ratio (w/h)",
        "",
        f"- Quantiles: {_md_quantiles(p['aspect']['quantiles'], '')}",
        "- Histogram: " + (", ".join(f"{k}: {v}" for k, v in p["aspect"]["histogram"].items())),
        "",
        "## Boxes per image",
        "",
        f"- Quantiles: {_md_quantiles(p['boxes_per_image']['quantiles'], '')}",
        f"- Histogram (boxes: images): {p['boxes_per_image']['histogram'] or 'not available'}",
        "",
        "## Labels",
        "",
        f"- Original classes: {p['original_classes'] or 'not available'}",
        f"- Side labels (adaxial/abaxial): {p['side_labels'] or 'not available'}",
        "",
        "## Annotation sanity",
        "",
    ]
    sanity_rows = [
        (
            name.replace("_", " "),
            f"{info['count']}" + (f" (e.g. {info['examples'][0]})" if info["examples"] else ""),
        )
        for name, info in p["sanity"].items()
    ]
    lines += [_md_table(sanity_rows), ""]
    d = p["duplicates"]
    lines += ["## Near-duplicate images (pHash)", ""]
    if d.get("checked"):
        lines.append(
            f"- Groups with 2+ images: {d['groups']}; redundant images: {d['redundant_images']} "
            f"(Hamming <= {d['max_hamming']})."
        )
    else:
        lines.append(f"- Not checked: {d.get('reason')}.")
    lines += ["", "## Group leakage", ""]
    lk = p["leakage"]
    if lk.get("checked"):
        lines.append(
            f"- Violations between split files: {len(lk['violations'])}"
            + (f" (first: {lk['violations'][0]})" if lk["violations"] else "")
        )
    else:
        lines.append(f"- Not checked: {lk.get('reason')}.")
    if "plants" in lk:
        lines.append(
            f"- Manifest: {lk['manifest_rows']} rows, {lk['plants']} plants, "
            f"{lk['sessions']} sessions."
        )
    lines += ["", "## Sample grid and plots", ""]
    grid = p["sample_grid"]
    lines.append(
        f"- Sample grid: `{grid['path']}` ({grid['samples']} images, seed {grid['seed']})."
        if grid.get("written")
        else f"- Sample grid: not written ({grid.get('reason')})."
    )
    lines += [f"- `{pl}`" for pl in p["plots"] if not pl.endswith("sample_grid.png")]
    lines += ["", "## Notes", ""]
    lines += [f"- {n}" for n in p["notes"]] or ["- none"]
    lines.append("")
    return "\n".join(lines)


def write_eda_summary(eda_root: str | Path, out_md: str | Path | None = None) -> Path:
    """Write `EDA_SUMMARY.md` comparing every `eda/<name>/eda.json` under `eda_root`."""
    root = Path(eda_root)
    payloads = []
    for path in sorted(root.glob("*/eda.json")):
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    target = Path(out_md) if out_md is not None else root / "EDA_SUMMARY.md"
    lines = [
        "# Cross-dataset EDA summary",
        "",
        "Sizes at 640x480-equivalent scale are the short side of each box after scaling the "
        "image to 480 px height (P2b convention). Numbers come from each dataset's `eda.json`.",
        "",
        "| Dataset | Images | Boxes | Boxes/image (median) | Dominant resolution | "
        "Short side median @640x480-eq (px) | Area median @640x480-eq (px^2) | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    stats_list: list[DatasetStats] = []
    for p in payloads:
        c = p["counts"]
        res = p["resolutions"]
        dominant = max(res.items(), key=lambda kv: kv[1])[0] if res else "n/a"
        short_p50 = (p["box_size"]["short_side_640x480_px_quantiles"] or {}).get("p50")
        area_p50 = (p["box_size"]["area_640x480_px2_quantiles"] or {}).get("p50")
        bpi = (p["boxes_per_image"]["quantiles"] or {}).get("p50")
        notes = "; ".join(p["notes"][:2]) if p["notes"] else ""
        lines.append(
            f"| {p['name']} | {c['images']} | {c['boxes']} | {bpi if bpi is not None else 'n/a'} | "
            f"{dominant} | {short_p50 if short_p50 is not None else 'n/a'} | "
            f"{area_p50 if area_p50 is not None else 'n/a'} | {notes or '-'} |"
        )
        if p.get("stats"):
            stats_list.append(DatasetStats(**p["stats"]))
    lines += ["", "## Scale-mismatch warnings (P2b rule: median differs by more than 2x)", ""]
    warnings = compute_scale_mismatch_warnings(stats_list) if len(stats_list) >= 2 else []
    if warnings:
        lines += [f"- {w}" for w in warnings]
    elif len(stats_list) < 2:
        lines.append("- Not computed: fewer than two datasets with box statistics.")
    else:
        lines.append("- No pair of datasets differs by more than 2x in median size.")
    lines += [
        "",
        "## How to read this",
        "",
        "- A large difference in the 640x480-equivalent median means the same leaf looks a "
        "different size in each dataset. Training on them together without correction teaches "
        "the detector a wider size range than the robot camera produces.",
        "- Decide whether to rescale each dataset to the median leaf size of the robot camera "
        "(`--scale-to-median-leaf-px` in `leafbot data export`), or to keep the originals and "
        "accept the spread. Record the decision in the training configuration.",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


__all__ = [
    "EDA_SCHEMA",
    "EdaError",
    "EdaResult",
    "render_eda_markdown",
    "run_eda",
    "write_eda_summary",
]
