"""Cache detector outputs once per image (guard v2). No guard, no tuning.

`collect` (CLI) only accepts the sets allowed for development: `wsl_train`, `wsl_val` (wsl_v2
splits), `neg_dev` (COCO negatives dev half, easy+hard+other_plant) and `draw_dev` (drawings dev
half). The held-out sets (`neg_test`, `draw_test`, `wsl_test`) are only reachable through
`collect_items`, which is called by `guard2_final_lock.py` after it has taken its lock file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.guard2_common import (
    COCO_MANIFEST,
    DEFAULT_DATA_ROOT,
    DEFAULT_NEG_ROOT,
    DEFAULT_OUT,
    DRAW_MANIFEST,
    build_detectors,
    detect_rows,
    load_manifest_rows,
    read_image,
    save_pickle,
)

DEV_SETS = ("wsl_train", "wsl_val", "neg_dev", "draw_dev")
LOCKED_SETS = ("neg_test", "draw_test", "wsl_test")


def _wsl_items(split: str) -> list[dict]:
    coco = json.loads((DEFAULT_DATA_ROOT / f"coco_{split}.json").read_text(encoding="utf-8"))
    gt_by: dict[int, list[list[float]]] = {}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w > 0 and h > 0:
            gt_by.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
    items = []
    for im in coco["images"]:
        fn = str(im["file_name"])
        src = fn.split("__")[0] if "__" in fn else "other"
        gt = gt_by.get(int(im["id"]))
        items.append(
            {
                "key": fn,
                "path": str(DEFAULT_DATA_ROOT / "images" / fn),
                "group": src,
                "img_id": int(im["id"]),
                "gt": np.asarray(gt, dtype=np.float64) if gt else None,
            }
        )
    return items


def _manifest_items(manifest: Path, split: str) -> list[dict]:
    return [
        {"key": r["rel_path"], "path": str(DEFAULT_NEG_ROOT / r["rel_path"]), "group": r["group"]}
        for r in load_manifest_rows(manifest, split)
    ]


def _items_for(name: str) -> list[dict]:
    if name in ("wsl_train", "wsl_val", "wsl_test"):
        return _wsl_items(name.split("_")[1])
    if name in ("neg_dev", "neg_test"):
        return _manifest_items(COCO_MANIFEST, name.split("_")[1])
    if name in ("draw_dev", "draw_test"):
        return _manifest_items(DRAW_MANIFEST, name.split("_")[1])
    raise ValueError(f"Unknown set: {name}")


def collect_items(sets: list[str], max_images: int | None = None) -> dict[str, list[dict]]:
    detectors = build_detectors()
    cache: dict[str, list[dict]] = {}
    for name in sets:
        items = _items_for(name)
        if max_images is not None:
            items = items[:: max(1, len(items) // max_images)][:max_images]
        t0 = time.perf_counter()
        for i, it in enumerate(items):
            img = read_image(Path(it["path"]))
            if img is None:
                it["dets"] = None
                continue
            it["hw"] = img.shape[:2]
            it["dets"] = detect_rows(detectors, img, i)
            if (i + 1) % 250 == 0 or i + 1 == len(items):
                print(
                    f"[collect/{name}] {i + 1}/{len(items)} {time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
        cache[name] = [it for it in items if it.get("dets") is not None]
    return cache


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="draw_dev,neg_dev,wsl_val,wsl_train")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()
    sets = args.sets.split(",")
    bad = [s for s in sets if s not in DEV_SETS]
    if bad:
        raise PermissionError(f"Refusing locked or unknown sets from the CLI: {bad}")
    cache = collect_items(sets, args.max_images)
    save_pickle(cache, args.out / "det_cache.pkl")
    print("saved", args.out / "det_cache.pkl", {k: len(v) for k, v in cache.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
