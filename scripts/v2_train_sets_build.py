"""Build / verify / lock stages for the derived training sets (see v2_train_sets.py)."""

from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from v2_train_sets import (
    DISEASES,
    HAMMING,
    OUT,
    POOL,
    RAW,
    SEED,
    SPLITS,
    WSLV2,
    cross_split_matches,
    decode_rgb,
    expand_box,
    fit_max_side,
    hash_hex,
    load_field_image,
    log,
    near_duplicate_pairs,
    read_csv,
    sha256_path,
    write_csv,
    write_json,
    zread,
)

COFFEE_SRC = ["bracol", "jmuben", "jmuben2", "coleaf", "rocole", "bracot"]
OTHER_SRC = ["citrus_lemon", "cocoa_swolset", "deepweeds", "coco_neg_dev"]
DEEPWEEDS_CAP = {"train": 2100, "val": 450, "test": 450}
DEEPWEEDS_NEGATIVE_SHARE = 0.20
PLAIN_BORDER_THRESHOLD = 0.50
BRACOL_ZIP = str(RAW / "bracol" / "bracol_gdrive_lara2018.zip")
SETS = ["i2_species", "i3_leafmask", "i4_disease"]


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------


def load_master() -> dict[str, dict[str, Any]]:
    pool = {r["uid"]: dict(r) for r in read_csv(POOL / "pool.csv")}
    out: dict[str, dict[str, Any]] = {}
    for m in read_csv(POOL / "master_split.csv"):
        if m["split"] in SPLITS:
            rec: dict[str, Any] = pool[m["uid"]]
            rec["split"] = m["split"]
            rec["group"] = m["group"]
            rec["extra"] = json.loads(rec["extra_json"] or "{}")
            rec["w"], rec["h"] = int(rec["w"]), int(rec["h"])
            out[m["uid"]] = rec
    return out


@functools.cache
def plain_border_frac(rel_path: str) -> float:
    """Share of the outer 3 percent frame that is bright and neutral (plain paper / cut-out).

    A pixel counts when min(R,G,B) >= 150 and max - min <= 30. Measured medians per source are in
    the report: lab white sets are about 1.0, field sets 0.0 to 0.14.
    """
    arr = np.asarray(Image.open(POOL / rel_path).convert("RGB")).astype(np.int16)
    h, w = arr.shape[:2]
    t = max(2, round(0.03 * min(h, w)))
    mask = np.ones((h, w), bool)
    if 2 * t < min(h, w):
        mask[t:-t, t:-t] = False
    px = arr[mask]
    mn, mx = px.min(axis=1), px.max(axis=1)
    return round(float(((mn >= 150) & (mx - mn <= 30)).mean()), 4)


def copy_image(rec: dict[str, Any], dest_dir: Path) -> str:
    dest = dest_dir / "images" / f"{rec['uid']}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = POOL / rec["path"]
    if not (dest.exists() and dest.stat().st_size == src.stat().st_size):
        shutil.copyfile(src, dest)
    return f"images/{rec['uid']}.jpg"


def count_table(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, int]:
    return {"|".join(str(r[k]) for k in keys): v for r, v in _counter(rows, keys)}


def _counter(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[tuple[dict[str, Any], int]]:
    c: Counter[tuple[Any, ...]] = Counter(tuple(r[k] for k in keys) for r in rows)
    return [(dict(zip(keys, k, strict=True)), v) for k, v in sorted(c.items())]


def table(rows: list[dict[str, Any]], *keys: str) -> dict[str, int]:
    c = Counter("|".join(str(r[k]) for k in keys) for r in rows)
    return dict(sorted(c.items()))


def prune_images(set_dir: Path, rows: list[dict[str, Any]]) -> int:
    """Delete image files in the set that no manifest row references (stale from a rebuild)."""
    keep = {Path(r["path"]).name for r in rows}
    removed = 0
    for p in (set_dir / "images").iterdir():
        if p.name not in keep:
            p.unlink()
            removed += 1
    return removed


def check_unlocked(set_dir: Path, force: bool) -> None:
    if (set_dir / "TEST_LOCK.json").exists() and not force:
        raise SystemExit(f"{set_dir} has a test lock; refusing to rebuild (boss may pass --force)")
    if set_dir.exists():
        for child in set_dir.iterdir():
            if child.name == "images":
                continue  # copy_image skips identical files; stale files are removed below
            shutil.rmtree(child) if child.is_dir() else child.unlink()


# --------------------------------------------------------------------------------------------
# i2_species
# --------------------------------------------------------------------------------------------


def build_i2(master: dict[str, dict[str, Any]], force: bool) -> dict[str, Any]:
    d = OUT / "i2_species"
    check_unlocked(d, force)
    rng = random.Random(SEED)
    pick: list[dict[str, Any]] = []
    deep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for uid in sorted(master):
        r = master[uid]
        if r["source"] in COFFEE_SRC or r["source"] in (
            "citrus_lemon",
            "cocoa_swolset",
            "coco_neg_dev",
        ):
            pick.append(r)
        elif r["source"] == "deepweeds":
            deep[r["split"]].append(r)
    deep_stats = {}
    for sp in SPLITS:
        items = deep[sp]
        neg = [r for r in items if r["label_raw"] == "Negative"]
        weeds = [r for r in items if r["label_raw"] != "Negative"]
        n_neg = min(len(neg), int(DEEPWEEDS_CAP[sp] * DEEPWEEDS_NEGATIVE_SHARE))
        n_weed = min(len(weeds), DEEPWEEDS_CAP[sp] - n_neg)
        by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in weeds:
            by_sp[r["label_raw"]].append(r)
        # round-robin over species so the 8 weeds stay balanced
        chosen: list[dict[str, Any]] = []
        for lst in by_sp.values():
            rng.shuffle(lst)
        i = 0
        order = sorted(by_sp)
        while len(chosen) < n_weed and any(by_sp[k] for k in order):
            k = order[i % len(order)]
            if by_sp[k]:
                chosen.append(by_sp[k].pop())
            i += 1
        rng.shuffle(neg)
        chosen += neg[:n_neg]
        pick += chosen
        deep_stats[sp] = {
            "available": len(items),
            "selected": len(chosen),
            "negative_selected": n_neg,
        }
    rows: list[dict[str, Any]] = []
    for r in pick:
        rel = copy_image(r, d)
        rows.append(
            {
                "uid": r["uid"],
                "path": rel,
                "split": r["split"],
                "label": "coffee" if r["species"] == "coffee" else "other",
                "source": r["source"],
                "label_raw": r["label_raw"],
                "bg_declared": r["bg_declared"],
                "plain_border_frac": plain_border_frac(r["path"]),
                "plain_border": int(plain_border_frac(r["path"]) >= PLAIN_BORDER_THRESHOLD),
                "group": r["group"],
                "w": r["w"],
                "h": r["h"],
                "file_sha256": r["file_sha256"],
                "orig_sha256": r["orig_sha256"],
            }
        )
    # sampler weights (train only): class mass 0.5; coffee: rocole 0.25, bracot 0.25, remaining 0.5
    # split equally over bracol / coleaf / jmuben+jmuben2; other: equal over its four sources.
    mass = {
        "rocole": 0.25,
        "bracot": 0.25,
        "bracol": 1 / 6,
        "coleaf": 1 / 6,
        "jmuben": 1 / 12,
        "jmuben2": 1 / 12,
    }
    mass.update({s: 0.25 for s in OTHER_SRC})
    train_n = Counter(r["source"] for r in rows if r["split"] == "train")
    group_n = Counter()
    for s, c in train_n.items():
        group_n["jmuben*" if s in ("jmuben", "jmuben2") else s] += c
    for r in rows:
        if r["split"] != "train":
            r["sample_weight_train"] = ""
            continue
        key = "jmuben*" if r["source"] in ("jmuben", "jmuben2") else r["source"]
        m_src = (1 / 6) if key == "jmuben*" else mass[r["source"]]
        r["sample_weight_train"] = round(0.5 * m_src / group_n[key], 8)
    tot = sum(float(r["sample_weight_train"]) for r in rows if r["split"] == "train")
    for r in rows:
        if r["split"] == "train":
            r["sample_weight_train"] = round(
                float(r["sample_weight_train"]) / tot * train_n_total(rows), 6
            )
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["uid"]))
    write_csv(d / "manifest.csv", rows)
    prune_images(d, rows)
    field_only = [
        r
        for r in rows
        if r["split"] in ("val", "test")
        and not r["plain_border"]
        and r["bg_declared"] not in ("lab_white_paper", "lab_white_lightbox", "lab_white_cutout")
    ]
    write_csv(d / "eval_field_only.csv", field_only or [dict.fromkeys(rows[0], "")])
    summary = {
        "images": len(rows),
        "per_split_label": table(rows, "split", "label"),
        "per_split_source": table(rows, "split", "source"),
        "per_label_source": table(rows, "label", "source"),
        "per_label_plain_border": table(rows, "label", "plain_border"),
        "per_label_split_plain_border": table(rows, "split", "label", "plain_border"),
        "per_label_bg_declared": table(rows, "label", "bg_declared"),
        "field_only_eval": table(field_only, "split", "label"),
        "deepweeds_selection": deep_stats,
        "plain_border_threshold": PLAIN_BORDER_THRESHOLD,
        "sampler_weight_rule": (
            "train only; class mass 0.5 each; coffee: rocole .25 bracot .25 bracol 1/6 coleaf 1/6 "
            "jmuben+jmuben2 1/6 (of class); other: 0.25 per source; weights rescaled to mean 1"
        ),
    }
    write_json(d / "set_summary.json", summary)
    return summary


def train_n_total(rows: list[dict[str, Any]]) -> int:
    return sum(1 for r in rows if r["split"] == "train")


def enforce_no_cross_split(rows: list[dict[str, Any]], d: Path) -> dict[str, int]:
    """Merge near-duplicate (D4 pHash <= HAMMING) clusters of stored i3 images into one split.

    The i3 instance crops are new images, so they were not part of the pool clustering. A cluster
    spanning several splits goes to its strictest split (test > val > train); pseudo-mask items
    that would leave train are dropped (pseudo masks live in train only).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    var = []
    for r in rows:
        im, _ = decode_rgb((d / r["path"]).read_bytes())
        var.append([int(h, 16) for h in hash_hex(np.asarray(im)).split(",")])
    arr = np.array(var, dtype=np.uint64)
    pairs = near_duplicate_pairs(arr, HAMMING)
    n = len(rows)
    if len(pairs) == 0:
        return {"clusters_spanning_splits": 0, "items_moved": 0, "pseudo_dropped": 0, "pairs": 0}
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), (n, n))
    comp = connected_components(g, directed=False)[1]
    rank = {"train": 0, "val": 1, "test": 2}
    members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(comp):
        members[int(c)].append(i)
    stats = {
        "clusters_spanning_splits": 0,
        "items_moved": 0,
        "pseudo_dropped": 0,
        "pairs": len(pairs),
    }
    drop: set[int] = set()
    for idxs in members.values():
        splits = {rows[i]["split"] for i in idxs}
        if len(splits) < 2:
            continue
        stats["clusters_spanning_splits"] += 1
        target = max(splits, key=lambda x: rank[x])
        for i in idxs:
            if rows[i]["split"] == target:
                continue
            if rows[i]["mask_kind"].startswith("pseudo"):
                drop.add(i)
                stats["pseudo_dropped"] += 1
            else:
                rows[i]["split"] = target
                stats["items_moved"] += 1
    for i in sorted(drop, reverse=True):
        (d / rows[i]["path"]).unlink(missing_ok=True)
        (d / rows[i]["mask_path"]).unlink(missing_ok=True)
        del rows[i]
    return stats


# --------------------------------------------------------------------------------------------
# i3_leafmask
# --------------------------------------------------------------------------------------------


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out.astype(bool)


def pseudo_otsu(arr: np.ndarray) -> np.ndarray | None:
    """Leaf mask on a white / light background: Otsu on the darkest colour channel."""
    score = cv2.GaussianBlur(255 - arr.min(axis=2), (5, 5), 0)
    thr, _ = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (score > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return _fill_holes(lab == k)


def pseudo_grabcut(arr: np.ndarray) -> np.ndarray | None:
    """Otsu mask refined with GrabCut (probable-foreground band around the Otsu boundary)."""
    base = pseudo_otsu(arr)
    if base is None:
        return None
    k = np.ones((9, 9), np.uint8)
    sure_fg = cv2.erode(base.astype(np.uint8), k)
    prob = cv2.dilate(base.astype(np.uint8), k)
    gc = np.full(base.shape, cv2.GC_BGD, np.uint8)
    gc[prob > 0] = cv2.GC_PR_FGD
    gc[base] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            np.ascontiguousarray(arr[:, :, ::-1]), gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return base
    m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return base
    k2 = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return _fill_holes(lab == k2)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def bracol_masks(master: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """uid -> {mask3 (stored size, values 0/1/2), leaf_px, lesion_px} for the 500 BRACOL masks."""
    out: dict[str, dict[str, Any]] = {}
    odd = 0
    for uid, r in master.items():
        if r["source"] != "bracol" or "seg_mask_member" not in r["extra"]:
            continue
        png = Image.open(io.BytesIO(zread(BRACOL_ZIP, r["extra"]["seg_mask_member"]))).convert(
            "RGB"
        )
        a = np.asarray(png)
        symptom = (a[:, :, 0] > 200) & (a[:, :, 1] < 80) & (a[:, :, 2] < 80)
        leaf = (a[:, :, 1] > 100) & (a[:, :, 0] < 80) & (a[:, :, 2] < 80)
        bg = a.sum(axis=2) == 0
        odd += int((~(symptom | leaf | bg)).sum())
        m3 = np.zeros(a.shape[:2], np.uint8)
        m3[leaf] = 1
        m3[symptom] = 2
        small = np.asarray(Image.fromarray(m3).resize((r["w"], r["h"]), Image.NEAREST))
        out[uid] = {
            "mask3": small,
            "leaf_px": int(leaf.sum() + symptom.sum()),
            "lesion_px": int(symptom.sum()),
            "full_size": png.size,
        }
    out["_unexpected_pixels"] = {"count": odd}  # type: ignore[assignment]
    return out


def jitter_box(
    box: tuple[int, int, int, int], uid: str, w: int, h: int
) -> tuple[int, int, int, int]:
    rng = random.Random(f"{SEED}-jit-{uid}")
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    j = [rng.uniform(-0.08, 0.08) for _ in range(4)]
    nb = (
        max(0, round(x0 + j[0] * bw)),
        max(0, round(y0 + j[1] * bh)),
        min(w, round(x1 + j[2] * bw)),
        min(h, round(y1 + j[3] * bh)),
    )
    return nb if nb[2] - nb[0] > 4 and nb[3] - nb[1] > 4 else box


def mask_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def build_i3(
    master: dict[str, dict[str, Any]], bmasks: dict[str, dict[str, Any]], force: bool
) -> dict[str, Any]:
    d = OUT / "i3_leafmask"
    check_unlocked(d, force)
    rows: list[dict[str, Any]] = []
    mdir = d / "masks"
    mdir.mkdir(parents=True, exist_ok=True)

    def add(
        uid: str,
        split: str,
        source: str,
        kind: str,
        img_rel: str,
        mask: np.ndarray,
        w: int,
        h: int,
        parent: str,
        bg: str,
        file_sha: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        leaf = mask > 0
        box = mask_box(leaf)
        jb = jitter_box(box, uid, w, h)
        mp = mdir / f"{uid}.png"
        Image.fromarray(mask.astype(np.uint8)).save(mp)
        rows.append(
            {
                "uid": uid,
                "split": split,
                "source": source,
                "mask_kind": kind,
                "path": img_rel,
                "mask_path": f"masks/{uid}.png",
                "w": w,
                "h": h,
                "box_gt": json.dumps(box),
                "box_jittered": json.dumps(jb),
                "leaf_area_frac": round(float(leaf.mean()), 4),
                "parent": parent,
                "bg_declared": bg,
                "image_sha256": file_sha,
                "mask_sha256": sha256_path(mp),
                **(extra or {}),
            }
        )

    # A. BRACOL real masks
    bg_stats: dict[str, Any] = {"bracol_real": 0}
    for uid, bm in sorted((k, v) for k, v in bmasks.items() if not k.startswith("_")):
        r = master[uid]
        rel = copy_image(r, d)
        add(
            uid,
            r["split"],
            "bracol",
            "real_3class",
            rel,
            bm["mask3"],
            r["w"],
            r["h"],
            uid,
            r["bg_declared"],
            r["file_sha256"],
        )
        bg_stats["bracol_real"] += 1

    # B/C. pseudo masks (white background): BRACOL without masks and CoLeaf; train split only
    cand = [
        r for r in master.values() if r["source"] in ("bracol", "coleaf") and r["uid"] not in bmasks
    ]
    # method choice: measured IoU against the real BRACOL masks of the TRAIN split only
    real_train = [
        (uid, bm)
        for uid, bm in bmasks.items()
        if not uid.startswith("_") and master[uid]["split"] == "train"
    ]
    real_all = [(uid, bm) for uid, bm in bmasks.items() if not uid.startswith("_")]

    def eval_method(fn: Any, items: list[tuple[str, dict[str, Any]]]) -> dict[str, float]:
        ious = []
        for uid, bm in items:
            arr = np.asarray(Image.open(POOL / master[uid]["path"]).convert("RGB"))
            pm = fn(arr)
            ious.append(iou(pm, bm["mask3"] > 0) if pm is not None else 0.0)
        a = np.array(ious)
        return {
            "n": len(a),
            "mean_iou": round(float(a.mean()), 4),
            "median_iou": round(float(np.median(a)), 4),
            "p10_iou": round(float(np.percentile(a, 10)), 4),
            "frac_below_0.8": round(float((a < 0.8).mean()), 4),
        }

    meth = {"otsu_mincolour": pseudo_otsu, "otsu_grabcut": pseudo_grabcut}
    method_eval_train = {k: eval_method(f, real_train) for k, f in meth.items()}
    chosen = max(method_eval_train, key=lambda k: method_eval_train[k]["mean_iou"])
    log(f"pseudo-mask method on BRACOL train masks: {method_eval_train} -> {chosen}")
    fn = meth[chosen]
    heldout = [(u, b) for u, b in real_all if master[u]["split"] != "train"]
    method_eval_heldout = {chosen: eval_method(fn, heldout)}
    pseudo_rejected: Counter[str] = Counter()
    n_pseudo = Counter()
    for r in sorted(cand, key=lambda x: x["uid"]):
        if r["split"] != "train":
            pseudo_rejected["not_train_split(excluded)"] += 1
            continue
        arr = np.asarray(Image.open(POOL / r["path"]).convert("RGB"))
        pm = fn(arr)
        if pm is None:
            pseudo_rejected["no_foreground"] += 1
            continue
        frac = float(pm.mean())
        if not 0.05 <= frac <= 0.90:
            pseudo_rejected["area_frac_outside_0.05_0.90"] += 1
            continue
        rel = copy_image(r, d)
        add(
            r["uid"],
            "train",
            r["source"],
            f"pseudo_{chosen}",
            rel,
            pm.astype(np.uint8),
            r["w"],
            r["h"],
            r["uid"],
            r["bg_declared"],
            r["file_sha256"],
        )
        n_pseudo[r["source"]] += 1

    # D. field real polygons (rocole, bracot): instance crops with 15 percent context
    parent_split = {
        r["parent"]: r["split"] for r in master.values() if r["source"] in ("rocole", "bracot")
    }
    wsl_split = {}
    for sp in SPLITS:
        for line in (WSLV2 / "splits" / f"{sp}.txt").read_text().split():
            wsl_split[line] = sp
    field_skip: Counter[str] = Counter()
    for sp in SPLITS:
        coco = json.loads((WSLV2 / f"coco_{sp}.json").read_text())
        imgs = {im["id"]: im for im in coco["images"]}
        per_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in coco["annotations"]:
            per_img[a["image_id"]].append(a)
        for iid, anns in sorted(per_img.items()):
            meta = imgs[iid]
            source = meta["file_name"].split("__")[0]
            if source not in ("rocole", "bracot"):
                continue
            stem = Path(meta["file_name"]).stem
            split = parent_split.get(stem, wsl_split[meta["file_name"]])
            im = load_field_image(
                {
                    "file": str(WSLV2 / "images" / meta["file_name"]),
                    "width": meta["width"],
                    "height": meta["height"],
                }
            )
            if im is None:
                field_skip["size_mismatch"] += 1
                continue
            for a in anns:
                segs = a.get("segmentation")
                if not segs or not isinstance(segs, list):
                    field_skip["no_polygon"] += 1
                    continue
                x, y, w, h = a["bbox"]
                if min(w, h) < 48:
                    field_skip["small_box<48px"] += 1
                    continue
                box = expand_box(x, y, w, h, 0.15, im.width, im.height)
                full = np.zeros((im.height, im.width), np.uint8)
                for poly in segs:
                    pts = np.array(poly, dtype=np.float64).reshape(-1, 2)
                    cv2.fillPoly(full, [np.round(pts).astype(np.int32)], 1)
                m_crop = full[box[1] : box[3], box[0] : box[2]]
                if m_crop.sum() < 0.02 * m_crop.size:
                    field_skip["mask_area<2pct_of_crop"] += 1
                    continue
                crop = fit_max_side(im.crop(box))
                mres = np.asarray(Image.fromarray(m_crop).resize(crop.size, Image.NEAREST))
                uid = f"{source}-{hashlib.sha1(stem.encode()).hexdigest()[:8]}-a{a['id']}-m"
                rel = f"images/{uid}.jpg"
                (d / "images").mkdir(parents=True, exist_ok=True)
                crop.save(d / rel, "JPEG", quality=95)
                add(
                    uid,
                    split,
                    source,
                    "real_polygon",
                    rel,
                    mres,
                    crop.width,
                    crop.height,
                    stem,
                    "field_coffee",
                    sha256_path(d / rel),
                )
    cluster_fix = enforce_no_cross_split(rows, d)
    log(f"i3 cross-split near-duplicate fix: {cluster_fix}")
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["uid"]))
    write_csv(d / "manifest.csv", rows)
    real_rows = [r for r in rows if not r["mask_kind"].startswith("pseudo")]
    write_csv(d / "eval_real_only.csv", [r for r in real_rows if r["split"] in ("val", "test")])
    summary = {
        "items": len(rows),
        "per_split_kind": table(rows, "split", "mask_kind"),
        "per_split_source": table(rows, "split", "source"),
        "pseudo_method_eval_on_real_bracol_train": method_eval_train,
        "pseudo_method_chosen": chosen,
        "pseudo_method_eval_on_real_bracol_heldout": method_eval_heldout,
        "pseudo_added": dict(n_pseudo),
        "crop_level_near_duplicate_fix": cluster_fix,
        "pseudo_rejected": dict(pseudo_rejected),
        "field_skipped": dict(field_skip),
        "bracol_unexpected_mask_pixels": bmasks["_unexpected_pixels"]["count"],
        "box_jitter": "each side shifted uniformly by +-8 percent of box size, seeded per uid",
        "note": "pseudo masks exist only in train; val/test contain real masks only",
    }
    write_json(d / "set_summary.json", summary)
    return summary


# --------------------------------------------------------------------------------------------
# i4_disease
# --------------------------------------------------------------------------------------------

I4_SOURCES = ["bracol", "jmuben", "jmuben2", "coleaf", "rocole"]
MIN_TOTAL, MIN_EVAL = 50, 5


def labels_for(r: dict[str, Any]) -> dict[str, Any] | None:
    """Return y/m dicts, severity info; None when the row is ambiguous and excluded."""
    y = dict.fromkeys(DISEASES, 0)
    m = dict.fromkeys(DISEASES, 1)
    sev: Any = ""
    scheme = ""
    src, lab, ex = r["source"], r["label_raw"], r["extra"]
    if src == "bracol":
        flags = {
            "leaf_miner": ex["miner"],
            "rust": ex["rust"],
            "phoma": ex["phoma"],
            "cercospora": ex["cercospora"],
        }
        for k, v in flags.items():
            y[k] = int(v)
        pred = ex["predominant_stress"]
        if pred == "0":
            y["healthy"] = 1
        elif sum(y.values()) == 0:
            return None  # undetermined with no positive flag
        m["red_spider_mite"] = 0
        sev, scheme = int(ex["severity"]), "bracol_native_0_4"
    elif src in ("jmuben", "jmuben2"):
        y[lab] = 1
        m["red_spider_mite"] = 0
    elif src == "coleaf":
        if lab == "healthy":
            y["healthy"] = 1
        else:
            m["healthy"] = 0  # nutrient-deficient leaf: not infectious, not "healthy"
    elif src == "rocole":
        cls = ex["rocole_classification"]
        for k in ("leaf_miner", "phoma", "cercospora"):
            m[k] = 0
        if cls == "healthy":
            y["healthy"] = 1
            sev, scheme = 0, "rocole_rust_level_0_4"
        elif cls.startswith("rust_level_"):
            y["rust"] = 1
            sev, scheme = int(cls[-1]), "rocole_rust_level_0_4"
        elif cls == "red_spider_mite":
            y["red_spider_mite"] = 1
        else:
            return None
    return {"y": y, "m": m, "sev": sev, "scheme": scheme}


def build_i4(
    master: dict[str, dict[str, Any]], bmasks: dict[str, dict[str, Any]], force: bool
) -> dict[str, Any]:
    d = OUT / "i4_disease"
    check_unlocked(d, force)
    rows: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for uid in sorted(master):
        r = master[uid]
        if r["source"] not in I4_SOURCES:
            continue
        lab = labels_for(r)
        if lab is None:
            excluded[f"{r['source']}:ambiguous_label"] += 1
            continue
        rows.append({"rec": r, "lab": lab})
    # class support after dedupe (positives per class, per split)
    support: dict[str, dict[str, int]] = {c: Counter() for c in DISEASES}  # type: ignore[misc]
    for x in rows:
        for c in DISEASES:
            if x["lab"]["y"][c]:
                support[c][x["rec"]["split"]] += 1
    dropped = [
        c
        for c in DISEASES
        if sum(support[c].values()) < MIN_TOTAL
        or support[c]["val"] < MIN_EVAL
        or support[c]["test"] < MIN_EVAL
    ]
    keep_classes = [c for c in DISEASES if c not in dropped]
    out_rows: list[dict[str, Any]] = []
    sev_rows: list[dict[str, Any]] = []
    (d / "severity_masks").mkdir(parents=True, exist_ok=True)
    for x in rows:
        r, lab = x["rec"], x["lab"]
        if any(lab["y"][c] for c in dropped) and not any(lab["y"][c] for c in keep_classes):
            excluded[f"{r['source']}:only_dropped_class"] += 1
            continue
        rel = copy_image(r, d)
        row = {
            "uid": r["uid"],
            "path": rel,
            "split": r["split"],
            "source": r["source"],
            "label_raw": r["label_raw"],
            "bg_declared": r["bg_declared"],
            "plain_border_frac": plain_border_frac(r["path"]),
            "group": r["group"],
            "w": r["w"],
            "h": r["h"],
            "file_sha256": r["file_sha256"],
            "severity_native": lab["sev"],
            "severity_scheme": lab["scheme"],
            "lesion_px": "",
            "leaf_px": "",
            "lesion_pct": "",
            "mask_path": "",
        }
        for c in keep_classes:
            row[f"y_{c}"] = lab["y"][c]
            row[f"m_{c}"] = lab["m"][c]
        if r["uid"] in bmasks:
            bm = bmasks[r["uid"]]
            row["lesion_px"], row["leaf_px"] = bm["lesion_px"], bm["leaf_px"]
            row["lesion_pct"] = round(100.0 * bm["lesion_px"] / bm["leaf_px"], 4)
            mp = d / "severity_masks" / f"{r['uid']}.png"
            Image.fromarray(bm["mask3"]).save(mp)
            row["mask_path"] = f"severity_masks/{r['uid']}.png"
            sev_rows.append(row)
        out_rows.append(row)
    out_rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["uid"]))
    write_csv(d / "manifest.csv", out_rows)
    prune_images(d, out_rows)
    write_csv(d / "severity_masks.csv", sorted(sev_rows, key=lambda r: r["uid"]))
    # measured severity table: BRACOL native grade vs lesion percent from the 500 masks
    sev_table: dict[str, Any] = {}
    for g in sorted({r["severity_native"] for r in sev_rows}):
        v = np.array([float(r["lesion_pct"]) for r in sev_rows if r["severity_native"] == g])
        sev_table[str(g)] = {
            "n": len(v),
            "min_pct": round(float(v.min()), 3),
            "median_pct": round(float(np.median(v)), 3),
            "max_pct": round(float(v.max()), 3),
        }
    pos: dict[str, Any] = {}
    for c in keep_classes:
        pos[c] = {
            "total": sum(r[f"y_{c}"] for r in out_rows),
            "per_split": {
                sp: sum(r[f"y_{c}"] for r in out_rows if r["split"] == sp) for sp in SPLITS
            },
            "per_source": {
                s: sum(r[f"y_{c}"] for r in out_rows if r["source"] == s) for s in I4_SOURCES
            },
        }
    summary = {
        "items": len(out_rows),
        "per_split_source": table(out_rows, "split", "source"),
        "classes_kept": keep_classes,
        "classes_dropped": dropped,
        "drop_rule": (
            f"drop a class when positives < {MIN_TOTAL} in total or < {MIN_EVAL} in val or test"
        ),
        "class_support_before_drop": {c: dict(v) for c, v in support.items()},
        "positives": pos,
        "excluded": dict(excluded),
        "per_source_plain_border": table(
            [dict(r, wb=int(r["plain_border_frac"] >= PLAIN_BORDER_THRESHOLD)) for r in out_rows],
            "source",
            "wb",
        ),
        "severity_masks": len(sev_rows),
        "bracol_native_severity_vs_mask_lesion_pct": sev_table,
        "max_mask_lesion_pct": round(max(float(r["lesion_pct"]) for r in sev_rows), 3)
        if sev_rows
        else None,
        "lesion_definition": (
            "lesion_px = symptom pixels; leaf_px = leaf + symptom pixels (full-resolution masks)"
        ),
    }
    write_json(d / "set_summary.json", summary)
    return summary


# --------------------------------------------------------------------------------------------
# verify and lock
# --------------------------------------------------------------------------------------------


def verify_set(name: str) -> dict[str, Any]:
    d = OUT / name
    rows = read_csv(d / "manifest.csv")
    var = []
    bad_sha = 0
    for r in rows:
        p = d / r["path"] if "path" in r else d / r["image"]
        im, _ = decode_rgb(p.read_bytes())
        arr = np.asarray(im)
        var.append([int(h, 16) for h in hash_hex(arr).split(",")])
        if sha256_path(p) != (r.get("file_sha256") or r.get("image_sha256")):
            bad_sha += 1
    var_a = np.array(var, dtype=np.uint64)
    splits = [r["split"] for r in rows]
    cross = cross_split_matches(var_a, splits, HAMMING)
    exact: dict[str, int] = {}
    by_sha: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_sha[r.get("file_sha256") or r["image_sha256"]].add(r["split"])
    exact["identical_file_sha_across_splits"] = sum(1 for v in by_sha.values() if len(v) > 1)
    res = {
        "set": name,
        "images": len(rows),
        "hamming_threshold": HAMMING,
        "method": "dense, D4 variants, from stored files",
        "cross_split_pairs": cross,
        "total_cross_split_pairs": sum(cross.values()),
        "file_sha_mismatches": bad_sha,
        **exact,
    }
    write_json(d / "leakage_check.json", res)
    return res


def write_sha_manifest(name: str) -> None:
    d = OUT / name
    lines = []
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS",):
            lines.append(f"{sha256_path(p)}  {p.relative_to(d).as_posix()}")
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def lock_set(name: str, force: bool) -> dict[str, Any]:
    d = OUT / name
    lock = d / "TEST_LOCK.json"
    if lock.exists() and not force:
        raise SystemExit(f"{lock} exists: test split already locked")
    rows = [r for r in read_csv(d / "manifest.csv") if r["split"] == "test"]
    digest = hashlib.sha256(
        "\n".join(
            sorted(f"{r['uid']}:{r.get('file_sha256') or r.get('image_sha256')}" for r in rows)
        ).encode()
    ).hexdigest()
    info = {
        "locked_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "test_items": len(rows),
        "test_list_sha256": digest,
        "rule": "test split is final; nobody tunes anything on it",
    }
    write_json(lock, info)
    write_sha_manifest(name)
    return info


# --------------------------------------------------------------------------------------------


def run(stage: str, args: argparse.Namespace) -> None:
    t0 = time.time()
    if stage == "build":
        master = load_master()
        log(f"master items: {len(master)}")
        bm = bracol_masks(master)
        log("BRACOL masks decoded")
        only = set(args.only.split(",")) if args.only else set(SETS)
        res: dict[str, Any] = {}
        if "i2_species" in only:
            res["i2_species"] = build_i2(master, args.force)
            log("i2 done")
        if "i3_leafmask" in only:
            res["i3_leafmask"] = build_i3(master, bm, args.force)
            log("i3 done")
        if "i4_disease" in only:
            res["i4_disease"] = build_i4(master, bm, args.force)
            log("i4 done")
        print(json.dumps(res, indent=2))
    elif stage == "verify":
        res = {n: verify_set(n) for n in SETS}
        print(json.dumps(res, indent=2))
    elif stage == "lock":
        print(json.dumps({n: lock_set(n, args.force) for n in SETS}, indent=2))
    log(f"{stage} finished in {time.time() - t0:.0f}s")
