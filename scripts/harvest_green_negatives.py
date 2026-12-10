"""Reusable green-content negative harvester for COCO 2017 & image folders (Phase R3 Part C).

Computes per-image green-dominance metrics on a downscaled (<= 256 px) copy in bounded
batches (<= 2 worker threads, RAM-guarded) and splits non-plant vs plant images into:
  - `green_hard_negative`: high green score, zero plant/food classes (green walls, clothes,
    signs, vehicles, screens, sports fields, indoor green objects)
  - `other_plant`: plant classes present (negatives for coffee only, NOT for `leaf`)
  - `easy`: low green score, indoor & people scenes (webcam-like negatives)

Also writes:
  - Contact sheet PNG (24 random thumbnails per group, labeled by filename for visual audit)
  - Score distribution histogram PNG (colour-prior failure evidence: how many non-plant
    scenes pass plain green thresholds)
  - 50/50 pHash-group-safe stratified `dev` / locked-`test` manifest CSV
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from leafbot.data.audit import audit_dataset  # noqa: E402

# COCO category IDs
COCO_PLANT_CAT_IDS = frozenset({64})  # potted plant
COCO_PLANT_FOOD_EXCLUDE_IDS = frozenset(
    {
        52,  # banana
        53,  # apple
        55,  # orange
        56,  # broccoli
        57,  # carrot
        64,  # potted plant
        86,  # vase (frequently holds flowers/stems)
    }
)
# Outdoor wildlife, park, and bush-correlated scenes heavily confounded by unannotated trees/hedges
COCO_FOLIAGE_WILDLIFE_EXCLUDE_IDS = frozenset(
    {
        2,  # bicycle (often parked under trees/hedges)
        11,  # fire hydrant (frequently next to leafy bushes)
        15,  # bench (park foliage)
        16,  # bird
        18,  # dog (lawns/parks/bushes)
        19,  # horse
        20,  # sheep
        21,  # cow
        22,  # elephant
        23,  # bear
        24,  # zebra
        25,  # giraffe
        34,  # frisbee (park lawns/trees)
        38,  # kite (park trees)
        41,  # skateboard (outdoor street trees)
    }
)
COCO_INDOOR_PEOPLE_IDS = frozenset(
    {
        1,  # person
        44,  # bottle
        46,  # wine glass
        47,  # cup
        48,  # fork
        49,  # knife
        50,  # spoon
        51,  # bowl
        62,  # chair
        63,  # couch
        65,  # bed
        67,  # dining table
        70,  # toilet
        72,  # tv
        73,  # laptop
        74,  # mouse
        75,  # remote
        76,  # keyboard
        77,  # cell phone
        78,  # microwave
        79,  # oven
        80,  # toaster
        81,  # sink
        82,  # refrigerator
        84,  # book
        85,  # clock
        87,  # scissors
        88,  # teddy bear
        89,  # hair drier
        90,  # toothbrush
    }
)
COCO_LICENSE_NAMES = {
    1: "CC BY-NC-SA 2.0",
    2: "CC BY-NC 2.0",
    3: "CC BY-NC-ND 2.0",
    4: "CC BY 2.0",
    5: "CC BY-SA 2.0",
    6: "CC BY-ND 2.0",
    7: "No known copyright restrictions",
    8: "United States Government Work",
}


@dataclass(frozen=True)
class GreenScore:
    """Per-image green-content statistics computed on a downscaled copy."""

    ok: bool
    width: int
    height: int
    hsv_green_frac: float
    exg_otsu_frac: float
    largest_green_blob_frac: float


def compute_green_score(
    image_bgr: np.ndarray,
    *,
    max_side: int = 256,
    hsv_h_min: int = 35,
    hsv_h_max: int = 85,
    hsv_s_min: int = 45,
    hsv_v_min: int = 35,
    exg_floor: int = 20,
) -> GreenScore:
    """Compute green pixel fraction (HSV + floored-Otsu ExG) and largest green blob ratio.

    Note on OpenCV 8-bit HSV: hue `H in [0, 179]` maps to `[0°, 358°]`, so `H in [35, 85]`
    spans `70°–170°` (yellow-green through pure green `120°` to teal-green), matching
    `leafbot/detectors/classical_exg.py`.
    """
    if image_bgr.size == 0 or image_bgr.ndim != 3:
        return GreenScore(False, 0, 0, 0.0, 0.0, 0.0)

    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(orig_h, orig_w)))
    if scale < 1.0:
        small = cv2.resize(
            image_bgr,
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image_bgr

    total_px = float(small.shape[0] * small.shape[1])

    # 1. HSV green band with saturation & value floors
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hsv_mask = (
        (hsv[:, :, 0] >= hsv_h_min)
        & (hsv[:, :, 0] <= hsv_h_max)
        & (hsv[:, :, 1] >= hsv_s_min)
        & (hsv[:, :, 2] >= hsv_v_min)
    )
    hsv_green_frac = float(np.count_nonzero(hsv_mask) / total_px)

    # 2. ExG (2G - R - B) above floored Otsu threshold
    b = small[:, :, 0].astype(np.int16)
    g = small[:, :, 1].astype(np.int16)
    r = small[:, :, 2].astype(np.int16)
    exg_u8 = np.clip((g << 1) - r - b, 0, 255).astype(np.uint8)
    otsu_val, exg_mask = cv2.threshold(exg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < exg_floor:
        _, exg_mask = cv2.threshold(exg_u8, exg_floor, 255, cv2.THRESH_BINARY)
    exg_otsu_frac = float(np.count_nonzero(exg_mask) / total_px)

    # 3. Largest connected green blob (HSV green & ExG > floor, morphologically cleaned)
    comb = (hsv_mask & (exg_u8 >= exg_floor)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    comb = cv2.morphologyEx(comb, cv2.MORPH_OPEN, kernel)
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(comb, connectivity=8)
    if num_labels > 1:
        max_blob_px = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
        largest_blob_frac = float(max_blob_px / total_px)
    else:
        largest_blob_frac = 0.0

    return GreenScore(
        ok=True,
        width=int(orig_w),
        height=int(orig_h),
        hsv_green_frac=round(hsv_green_frac, 5),
        exg_otsu_frac=round(exg_otsu_frac, 5),
        largest_green_blob_frac=round(largest_blob_frac, 5),
    )


def score_jpeg_bytes(raw: bytes, *, max_side: int = 256) -> GreenScore:
    """Decode raw JPEG bytes and compute green-content metrics."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return GreenScore(False, 0, 0, 0.0, 0.0, 0.0)
    return compute_green_score(img, max_side=max_side)


def calibrate_green_hard_thresholds(
    non_plant_scores: list[dict[str, Any]],
    *,
    target_min: int = 400,
    target_max: int = 600,
    min_blob_frac: float = 0.015,
) -> tuple[float, float]:
    """Choose `(hsv_green_threshold, blob_threshold)` so `target_min..target_max` images qualify."""
    eligible = [
        s["hsv_green_frac"]
        for s in non_plant_scores
        if s["largest_green_blob_frac"] >= min_blob_frac
    ]
    if not eligible:
        return 0.10, min_blob_frac
    eligible_sorted = sorted(eligible, reverse=True)
    target_mid = (target_min + target_max) // 2
    idx = min(len(eligible_sorted) - 1, max(0, target_mid - 1))
    thr_hsv = round(float(eligible_sorted[idx]), 4)
    return max(0.05, thr_hsv), min_blob_frac


def build_contact_sheet(
    group_to_paths: dict[str, list[Path]],
    out_path: Path,
    *,
    samples_per_group: int = 24,
    thumb_hw: tuple[int, int] = (96, 128),
    seed: int = 42,
) -> Path:
    """Create a labeled contact sheet PNG with `samples_per_group` random thumbnails per group."""
    rng = random.Random(seed)
    th, tw = thumb_hw
    cols = 8
    rows_per_grp = (samples_per_group + cols - 1) // cols
    header_h = 28
    pad = 4

    ordered_groups = [
        g for g in ("green_hard_negative", "other_plant", "easy") if g in group_to_paths
    ]
    total_h = sum(header_h + rows_per_grp * (th + pad) + 8 for _ in ordered_groups)
    total_w = cols * (tw + pad) + pad
    canvas = np.full((total_h, total_w, 3), 245, dtype=np.uint8)

    y_cursor = 0
    for grp in ordered_groups:
        paths = sorted(group_to_paths[grp])
        picked = rng.sample(paths, min(samples_per_group, len(paths)))
        title = f"{grp} (showing {len(picked)} / {len(paths)} images)"
        cv2.putText(
            canvas,
            title,
            (8, y_cursor + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        y_cursor += header_h

        for idx, p in enumerate(picked):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (tw + pad)
            y0 = y_cursor + r * (th + pad)
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                thumb = np.zeros((th, tw, 3), dtype=np.uint8)
            else:
                thumb = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            # Small dark strip with filename stem so visual inspection can flag exact IDs
            cv2.rectangle(thumb, (0, th - 16), (tw, th), (0, 0, 0), thickness=-1)
            cv2.putText(
                thumb,
                p.stem[-12:],
                (2, th - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            canvas[y0 : y0 + th, x0 : x0 + tw] = thumb

        y_cursor += rows_per_grp * (th + pad) + 8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def plot_harvest_score_histograms(
    all_non_plant: list[dict[str, Any]],
    all_other_plant: list[dict[str, Any]],
    *,
    hsv_thr: float,
    blob_thr: float,
    out_path: Path,
) -> Path:
    """Plot score distributions across COCO non-plant vs plant scenes with chosen thresholds."""
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    specs = [
        ("hsv_green_frac", "HSV Green Fraction (H 35..85)", hsv_thr),
        ("exg_otsu_frac", "ExG > Floored-Otsu Fraction", 0.10),
        ("largest_green_blob_frac", "Largest Green Blob Fraction", blob_thr),
    ]
    for ax, (key, title, thr) in zip(axes, specs, strict=True):
        np_vals = [x[key] for x in all_non_plant]
        pl_vals = [x[key] for x in all_other_plant]
        bins = np.linspace(0.0, 0.60, 31)
        ax.hist(
            np_vals,
            bins=bins,
            density=True,
            alpha=0.6,
            label=f"Non-plant (n={len(np_vals)})",
            color="#4c78a8",
        )
        if pl_vals:
            ax.hist(
                pl_vals,
                bins=bins,
                density=True,
                alpha=0.5,
                label=f"Plant-annotated (n={len(pl_vals)})",
                color="#2a7f62",
            )
        ax.axvline(thr, color="#d62728", linestyle="--", linewidth=1.4, label=f"thr={thr:.3f}")
        pass_pct = 100.0 * sum(v >= thr for v in np_vals) / max(1, len(np_vals))
        ax.set_title(f"{title}\n({pass_pct:.1f}% non-plant >= {thr:.3f})")
        ax.set_xlabel("Fraction of 256px image")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7.5)
    fig.suptitle(
        "COCO 2017 Val Green-Harvest Score Distributions (Why Plain Green Fails as a Guard)", y=1.01
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def assign_stratified_50_50_split(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically assign 50/50 `dev` / `test` split stratified by `(source, group)`."""
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_stratum[(r["source"], r["group"])].append(r)
    out: list[dict[str, Any]] = []
    for (_, _), items in sorted(by_stratum.items()):
        ordered = sorted(
            items,
            key=lambda it: hashlib.sha256(it["rel_path"].encode("utf-8")).hexdigest(),
        )
        for idx, it in enumerate(ordered):
            copy = dict(it)
            copy["split"] = "dev" if (idx % 2 == 0) else "test"
            out.append(copy)
    return out


def harvest_coco_val(
    coco_dir: Path,
    neg_root: Path,
    *,
    target_easy: int = 2000,
    target_hard_min: int = 400,
    target_hard_max: int = 600,
    max_workers: int = 2,
    exclude_stems: set[str] | None = None,
) -> dict[str, Any]:
    """Stream-scan COCO val2017.zip with <=2 threads and harvest easy / green_hard / other_plant."""
    ann_zip = coco_dir / "annotations_trainval2017.zip"
    val_zip = coco_dir / "val2017.zip"
    if not ann_zip.is_file() or not val_zip.is_file():
        raise FileNotFoundError(f"Expected COCO zips in {coco_dir}")

    with zipfile.ZipFile(ann_zip, "r") as zf:
        inst = json.loads(zf.read("annotations/instances_val2017.json").decode("utf-8"))

    cats_by_img: dict[int, set[int]] = defaultdict(set)
    for ann in inst.get("annotations", []):
        cats_by_img[int(ann["image_id"])].add(int(ann["category_id"]))

    images = sorted(inst["images"], key=lambda x: int(x["id"]))
    excluded = exclude_stems or set()
    scored_all: list[dict[str, Any]] = []

    batch_size = 64
    with (
        zipfile.ZipFile(val_zip, "r") as zf,
        ThreadPoolExecutor(max_workers=min(2, max_workers)) as pool,
    ):
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            raw_list = [zf.read(f"val2017/{im['file_name']}") for im in batch]
            scores = list(pool.map(score_jpeg_bytes, raw_list))
            for im, raw, sc in zip(batch, raw_list, scores, strict=True):
                if not sc.ok:
                    continue
                img_id = int(im["id"])
                fn = str(im["file_name"])
                cats = cats_by_img.get(img_id, set())
                lic_id = int(im.get("license", 0))
                scored_all.append(
                    {
                        "id": img_id,
                        "file_name": fn,
                        "stem": Path(fn).stem,
                        "license": COCO_LICENSE_NAMES.get(lic_id, f"coco_lic_{lic_id}"),
                        "coco_url": str(im.get("coco_url", "")),
                        "has_potted_plant": bool(cats & COCO_PLANT_CAT_IDS),
                        "has_plant_or_food": bool(cats & COCO_PLANT_FOOD_EXCLUDE_IDS),
                        "has_foliage_wildlife": bool(cats & COCO_FOLIAGE_WILDLIFE_EXCLUDE_IDS),
                        "has_indoor_people": bool(cats & COCO_INDOOR_PEOPLE_IDS),
                        "width": sc.width,
                        "height": sc.height,
                        "hsv_green_frac": sc.hsv_green_frac,
                        "exg_otsu_frac": sc.exg_otsu_frac,
                        "largest_green_blob_frac": sc.largest_green_blob_frac,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            if (start + len(batch)) % 1000 < batch_size or (start + len(batch)) == len(images):
                print(
                    f"[harvest] scored {start + len(batch)}/{len(images)} COCO val2017 images",
                    flush=True,
                )

    # Separate pools strictly by COCO annotations (no licence exclusions per Boss Decision 1)
    non_plant_clean = [
        x
        for x in scored_all
        if (not x["has_plant_or_food"])
        and (not x["has_foliage_wildlife"])
        and (x["stem"] not in excluded)
    ]
    other_plant_all = [x for x in scored_all if x["has_potted_plant"]]

    hsv_thr, blob_thr = calibrate_green_hard_thresholds(
        non_plant_clean,
        target_min=target_hard_min,
        target_max=target_hard_max,
        min_blob_frac=0.015,
    )

    hard_selected = [
        x
        for x in non_plant_clean
        if x["hsv_green_frac"] >= hsv_thr and x["largest_green_blob_frac"] >= blob_thr
    ]
    # Keep within [target_hard_min, target_hard_max] deterministically by highest green score
    hard_selected.sort(key=lambda x: (-x["hsv_green_frac"], -x["largest_green_blob_frac"], x["id"]))
    hard_selected = hard_selected[:target_hard_max]
    hard_ids = {x["id"] for x in hard_selected}

    # Group (b): other_plant (potted plant present; keep all or high-green first)
    other_plant_selected = sorted(other_plant_all, key=lambda x: (-x["hsv_green_frac"], x["id"]))

    # Group (c): easy negatives (low green score, indoor & people scenes, zero plant/food)
    low_green_thr = 0.04
    easy_pool = [
        x
        for x in non_plant_clean
        if x["id"] not in hard_ids
        and x["has_indoor_people"]
        and x["hsv_green_frac"] < low_green_thr
        and x["exg_otsu_frac"] < 0.05
    ]
    # Widen to any low-green non-plant scene if indoor+people strict count < target_easy
    if len(easy_pool) < target_easy:
        easy_ids = {x["id"] for x in easy_pool}
        extra = [
            x
            for x in non_plant_clean
            if x["id"] not in hard_ids
            and x["id"] not in easy_ids
            and x["hsv_green_frac"] < low_green_thr
        ]
        easy_pool.extend(extra)
    easy_selected = sorted(easy_pool, key=lambda x: (x["hsv_green_frac"], x["id"]))[:target_easy]

    # Write selected raw untouched JPEG bytes into harvest/{easy,green_hard_negative,other_plant}/
    harvest_root = coco_dir / "harvest"
    group_map = {
        "green_hard_negative": hard_selected,
        "other_plant": other_plant_selected,
        "easy": easy_selected,
    }
    group_paths: dict[str, list[Path]] = {k: [] for k in group_map}
    manifest_rows: list[dict[str, Any]] = []

    # Clean stale excluded files if any
    for grp in group_map:
        gdir = harvest_root / grp
        gdir.mkdir(parents=True, exist_ok=True)
        want_names = {x["file_name"] for x in group_map[grp]}
        for existing in gdir.glob("*.jpg"):
            if existing.name not in want_names:
                existing.unlink()

    with zipfile.ZipFile(val_zip, "r") as zf:
        for grp, items in group_map.items():
            gdir = harvest_root / grp
            for x in items:
                dest = gdir / x["file_name"]
                if not dest.is_file():
                    dest.write_bytes(zf.read(f"val2017/{x['file_name']}"))
                group_paths[grp].append(dest)
                manifest_rows.append(
                    {
                        "rel_path": dest.relative_to(neg_root).as_posix(),
                        "source": "coco2017_val",
                        "group": "hard" if grp == "green_hard_negative" else grp,
                        "harvest_group": grp,
                        "license": x["license"],
                        "flag": grp,
                        "sha256": x["sha256"],
                        "width": x["width"],
                        "height": x["height"],
                        "hsv_green_frac": x["hsv_green_frac"],
                        "exg_otsu_frac": x["exg_otsu_frac"],
                        "largest_green_blob_frac": x["largest_green_blob_frac"],
                    }
                )

    # Colour-prior failure evidence across ALL non-plant COCO val2017 images
    n_np = len(non_plant_clean)
    color_pass_rates = {
        "non_plant_scanned": n_np,
        "pass_hsv_ge_0.05": sum(x["hsv_green_frac"] >= 0.05 for x in non_plant_clean),
        "pass_hsv_ge_0.10": sum(x["hsv_green_frac"] >= 0.10 for x in non_plant_clean),
        "pass_hsv_ge_0.15": sum(x["hsv_green_frac"] >= 0.15 for x in non_plant_clean),
        "pass_exg_otsu_ge_0.10": sum(x["exg_otsu_frac"] >= 0.10 for x in non_plant_clean),
        "pass_chosen_hard_rule": len(hard_selected),
    }

    return {
        "scored_total": len(scored_all),
        "non_plant_clean": non_plant_clean,
        "other_plant_all": other_plant_all,
        "thresholds": {
            "hsv_green_frac_hard": hsv_thr,
            "largest_green_blob_frac_hard": blob_thr,
            "hsv_green_frac_easy_max": low_green_thr,
            "exg_otsu_frac_easy_max": 0.05,
        },
        "color_pass_rates": color_pass_rates,
        "license_counts_selected": dict(Counter(r["license"] for r in manifest_rows)),
        "group_counts": {k: len(v) for k, v in group_map.items()},
        "group_paths": group_paths,
        "manifest_rows": manifest_rows,
        "excluded_hand_stems": sorted(excluded),
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    artifact_root = Path(
        os.environ.get("ARTIFACT_ROOT", str(Path.home() / "leafbot-run" / "artifacts"))
    )
    parser = argparse.ArgumentParser(description="Harvest green hard negatives from COCO 2017 val.")
    parser.add_argument(
        "--neg-root",
        type=Path,
        default=Path(
            os.environ.get(
                "LEAFBOT_NEGATIVES_ROOT", str(repo_root.parent / "datasets_v2" / "negatives")
            )
        ),
    )
    parser.add_argument(
        "--repo-manifest",
        type=Path,
        default=repo_root / "datasets" / "negatives_manifest.csv",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=repo_root / "docs" / "research" / "figures",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=artifact_root / "runs" / "r3_leaf_priors",
    )
    parser.add_argument("--target-easy", type=int, default=2000)
    parser.add_argument("--target-hard-min", type=int, default=400)
    parser.add_argument("--target-hard-max", type=int, default=600)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--exclude-file", type=Path, default=None)
    args = parser.parse_args(argv)

    exclude_stems: set[str] = set()
    if args.exclude_file is not None and args.exclude_file.is_file():
        exclude_stems = {
            line.strip()
            for line in args.exclude_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }

    coco_dir = args.neg_root / "coco2017_val"
    res = harvest_coco_val(
        coco_dir,
        args.neg_root,
        target_easy=args.target_easy,
        target_hard_min=args.target_hard_min,
        target_hard_max=args.target_hard_max,
        max_workers=min(2, args.max_workers),
        exclude_stems=exclude_stems,
    )

    contact_png = build_contact_sheet(
        res["group_paths"],
        args.fig_dir / "r3_harvest_contact_sheet.png",
        samples_per_group=24,
    )
    hist_png = plot_harvest_score_histograms(
        res["non_plant_clean"],
        res["other_plant_all"],
        hsv_thr=res["thresholds"]["hsv_green_frac_hard"],
        blob_thr=res["thresholds"]["largest_green_blob_frac_hard"],
        out_path=args.fig_dir / "r3_green_harvest_scores.png",
    )

    # Audit harvested set via leafbot.data.audit (pHash near-dups, corrupt check, resolutions)
    audit = audit_dataset(
        [coco_dir / "harvest"],
        dataset_name="negatives_coco2017_val",
        max_hamming=6,
        class_mode="parent",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audit_negatives_coco2017_val.json").write_text(
        audit.to_json(), encoding="utf-8"
    )

    # Assign 50/50 dev / locked-test stratified split and write manifest CSV
    split_rows = assign_stratified_50_50_split(res["manifest_rows"])
    fieldnames = [
        "rel_path",
        "source",
        "group",
        "split",
        "license",
        "flag",
        "sha256",
        "width",
        "height",
        "hsv_green_frac",
        "exg_otsu_frac",
        "largest_green_blob_frac",
    ]
    for csv_path in (args.neg_root / "manifest.csv", args.repo_manifest):
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in split_rows:
                writer.writerow({k: r[k] for k in fieldnames})

    summary = {
        "scored_total": res["scored_total"],
        "thresholds": res["thresholds"],
        "color_pass_rates": res["color_pass_rates"],
        "group_counts": res["group_counts"],
        "split_counts": {
            f"{k[0]}|{k[1]}": v
            for k, v in Counter((r["group"], r["split"]) for r in split_rows).items()
        },
        "license_counts_selected": res["license_counts_selected"],
        "excluded_hand_stems": res["excluded_hand_stems"],
        "contact_sheet": str(contact_png),
        "hist_plot": str(hist_png),
        "audit": json.loads(audit.to_json()),
    }
    out_json = args.out_dir / "green_harvest_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "audit"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
