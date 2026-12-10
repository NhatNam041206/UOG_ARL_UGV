#!/usr/bin/env python
"""Build the derived training sets i2_species, i3_leafmask and i4_disease (train-data phase).

Stages (run in order, each writes under OUT/<stage dir> and prints a JSON summary):

  pool   read raw zips / folders (read only), drop exact duplicates, resize to <= 384 px,
         write OUT/_pool/images/** and OUT/_pool/pool.csv with D4 pHash variants.
  split  D4-aware near-duplicate clusters (Hamming <= 4) + group hints -> one master
         train/val/test assignment (seed 42, 70/15/15) shared by all three sets.
  build  materialise i2_species, i3_leafmask, i4_disease (images, manifests, sha256 per file).
  verify independent leakage check (dense, from the stored files) for every set.
  lock   write the test-split lock file of each set (refuses if already locked).

Raw data is never modified. Run inside the WSL venv:  python scripts/v2_train_sets.py <stage>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from leafbot.data.v2_splits import (  # noqa: E402
    SPLITS,
    assign_group_splits,
    cross_split_matches,
    near_duplicate_pairs,
    phash_d4_variants,
)

Image.MAX_IMAGE_PIXELS = None
UGV = Path(os.environ.get("UGV_ROOT", str(REPO.parent)))
RAW = UGV / "datasets_v2"
COLAB = UGV / "colab_datasets"
OUT = Path(os.environ.get("TRAIN_SETS_OUT", str(RAW / "derived")))
WSLV2 = Path(os.environ.get("WSL_V2_DIR", str(Path.home() / "leafbot-run/data_local/wsl_v2")))
MAX_SIDE = 384
SEED = 42
HAMMING = 4
IMG_EXT = (".jpg", ".jpeg", ".png")
POOL = OUT / "_pool"

DISEASES = ["healthy", "rust", "leaf_miner", "cercospora", "phoma", "red_spider_mite"]
FIELD_SOURCES = {"rocole", "bracot"}

# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------

_ZC: dict[tuple[int, str], zipfile.ZipFile] = {}


def zread(zpath: str, member: str) -> bytes:
    key = (os.getpid(), zpath)
    zf = _ZC.get(key)
    if zf is None:
        zf = _ZC[key] = zipfile.ZipFile(zpath)
    return zf.read(member)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def short(text: str, n: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def decode_rgb(data: bytes, *, draft: int | None = None) -> tuple[Image.Image, tuple[int, int]]:
    im = Image.open(io.BytesIO(data))
    orig = im.size
    if draft and im.format == "JPEG":
        im.draft("RGB", (draft * 2, draft * 2))
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB"), orig


def fit_max_side(im: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    scale = max_side / max(im.size)
    if scale >= 1.0:
        return im
    size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
    return im.resize(size, Image.LANCZOS)


def border_white_frac(arr: np.ndarray) -> float:
    h, w = arr.shape[:2]
    t = max(2, round(0.03 * min(h, w)))
    mask = np.ones((h, w), bool)
    if 2 * t < min(h, w):
        mask[t:-t, t:-t] = False
    return float((arr[mask].min(axis=1) >= 215).mean())


def hash_hex(arr_rgb: np.ndarray) -> str:
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
    return ",".join(f"{v:016x}" for v in phash_d4_variants(gray))


def save_jpeg(im: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", quality=95)
    return sha256_path(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# pool stage: enumerate sources
# --------------------------------------------------------------------------------------------

JM_LABEL = {
    "Cerscospora": "cercospora",
    "Leaf rust": "rust",
    "Phoma": "phoma",
    "Miner": "leaf_miner",
    "Healthy": "healthy",
}


def _task(source: str, zpath: Path, info: zipfile.ZipInfo, **kw: Any) -> dict[str, Any]:
    t = {
        "kind": "whole",
        "source": source,
        "zip": str(zpath),
        "member": info.filename,
        "crc": info.CRC,
        "size": info.file_size,
        "uid": f"{source}-{short(info.filename)}",
        "group_hints": "",
        "extra": {},
    }
    t.update(kw)
    return t


def enumerate_zip_sources() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # BRACOL (leaf images, labels from dataset.csv, 500 of them also have 3-class masks)
    bz = RAW / "bracol" / "bracol_gdrive_lara2018.zip"
    zf = zipfile.ZipFile(bz)
    rows = {
        r["id"]: r
        for r in csv.DictReader(io.StringIO(zf.read("coffee-datasets/leaf/dataset.csv").decode()))
    }
    seg: dict[str, tuple[str, str]] = {}
    for n in zf.namelist():
        m = re.match(r"coffee-datasets/segmentation/images/(train|val|test)/(\d+)\.jpg$", n)
        if m:
            seg[m.group(2)] = (
                m.group(1),
                f"coffee-datasets/segmentation/annotations/{m.group(1)}/{m.group(2)}_mask.png",
            )
    for info in zf.infolist():
        m = re.match(r"coffee-datasets/leaf/images/(\d+)\.jpg$", info.filename)
        if not m:
            continue
        rid = m.group(1)
        row = rows[rid]
        extra = {
            k: row[k]
            for k in ("predominant_stress", "miner", "rust", "phoma", "cercospora", "severity")
        }
        if rid in seg:
            extra["seg_official_split"], extra["seg_mask_member"] = seg[rid]
        tasks.append(
            _task(
                "bracol",
                bz,
                info,
                label_raw=f"predominant_{row['predominant_stress']}",
                species="coffee",
                bg_declared="lab_white_paper",
                extra=extra,
                bracol_id=rid,
            )
        )
    # JMuBEN / JMuBEN2
    for src, folder in (("jmuben", "jmuben"), ("jmuben2", "jmuben2")):
        for zp in sorted((RAW / folder).glob("*.zip")):
            zz = zipfile.ZipFile(zp)
            for info in zz.infolist():
                if info.is_dir() or not info.filename.lower().endswith(IMG_EXT):
                    continue
                cls = info.filename.split("/")[0]
                tasks.append(
                    _task(
                        src,
                        zp,
                        info,
                        label_raw=JM_LABEL[cls],
                        species="coffee",
                        bg_declared="field_leaf_patch",
                    )
                )
    # CoLeaf
    for zp in sorted((RAW / "coleaf").glob("*.zip")):
        zz = zipfile.ZipFile(zp)
        for info in zz.infolist():
            if info.is_dir() or not info.filename.lower().endswith(IMG_EXT):
                continue
            tasks.append(
                _task(
                    "coleaf",
                    zp,
                    info,
                    label_raw=zp.stem,
                    species="coffee",
                    bg_declared="lab_white_lightbox",
                )
            )
    # citrus (other)
    zp = RAW / "citrus_lemon" / "Lemon_Leaf_Dataset.zip"
    for info in zipfile.ZipFile(zp).infolist():
        if not info.is_dir() and info.filename.lower().endswith(IMG_EXT):
            tasks.append(
                _task(
                    "citrus_lemon",
                    zp,
                    info,
                    label_raw=info.filename.split("/")[1],
                    species="other",
                    bg_declared="lab_white_cutout",
                )
            )
    # cocoa (other): jpg / jpeg under Leaves/ only
    zp = RAW / "cocoa_swolset" / "CocoaSwolSet.zip"
    for info in zipfile.ZipFile(zp).infolist():
        low = info.filename.lower()
        if "/leaves/" not in low or not low.endswith((".jpg", ".jpeg")):
            continue
        parts = info.filename.split("/Leaves/")[1].split("/")
        date = re.search(r"(20\d{6})", parts[-1])
        hint = f"cocoa:{parts[0]}/{parts[1]}:{date.group(1)}" if date and len(parts) > 2 else ""
        tasks.append(
            _task(
                "cocoa_swolset",
                zp,
                info,
                label_raw="/".join(parts[:2]),
                species="other",
                bg_declared="field_cocoa",
                group_hints=hint,
            )
        )
    # DeepWeeds (other)
    zp = RAW / "deepweeds" / "images.zip"
    lab = {r["Filename"]: r for r in csv.DictReader((RAW / "deepweeds" / "labels.csv").open())}
    for info in zipfile.ZipFile(zp).infolist():
        if info.is_dir() or not info.filename.lower().endswith(".jpg"):
            continue
        base = os.path.basename(info.filename)
        row = lab[base]
        tasks.append(
            _task(
                "deepweeds",
                zp,
                info,
                label_raw=row["Species"],
                species="other",
                bg_declared="field_rangeland",
                group_hints=f"deepweeds:{base[:8]}",
            )
        )
    return tasks


def enumerate_field_and_coco() -> list[dict[str, Any]]:
    """Field coffee crops (rocole, bracot) from the detector data and COCO dev negatives."""
    tasks: list[dict[str, Any]] = []
    split_of: dict[str, str] = {}
    for sp in SPLITS:
        for line in (WSLV2 / "splits" / f"{sp}.txt").read_text().split():
            split_of[os.path.basename(line)] = sp
    # rocole classification per file name
    rz = zipfile.ZipFile(COLAB / "rocole.zip")
    ann = json.loads(
        rz.read("RoCoLe A robusta coffee leaf images dataset/Annotations/RoCoLE-json.json")
    )
    rocole_cls = {r["External ID"]: r["Label"]["classification"] for r in ann}
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta: dict[str, dict[str, Any]] = {}
    for sp in SPLITS:
        coco = json.loads((WSLV2 / f"coco_{sp}.json").read_text())
        for im in coco["images"]:
            meta[im["file_name"]] = im
        for a in coco["annotations"]:
            by_img[coco_name(coco, a["image_id"])].append(a)
    for fname, anns in sorted(by_img.items()):
        source = fname.split("__")[0]
        if source not in FIELD_SOURCES:
            continue
        stem = Path(fname).stem
        orig = fname.split("__")[-1]
        hints = [f"{source}:img:{stem}"]
        extra: dict[str, Any] = {}
        if source == "rocole":
            mm = re.match(r"(C\d+P\d+)", orig)
            if mm:
                hints.append(f"rocole:plant:{mm.group(1)}")
            extra["rocole_classification"] = rocole_cls[orig]
        tasks.append(
            {
                "kind": "field",
                "source": source,
                "file": str(WSLV2 / "images" / fname),
                "fname": fname,
                "stem": stem,
                "width": meta[fname]["width"],
                "height": meta[fname]["height"],
                "anns": [{"id": a["id"], "bbox": a["bbox"]} for a in anns],
                "pinned": split_of[fname],
                "species": "coffee",
                "label_raw": extra.get("rocole_classification", "leaf"),
                "bg_declared": "field_coffee",
                "group_hints": "|".join(hints),
                "extra": extra,
            }
        )
    # COCO dev negatives: one seeded random crop per dev image
    neg_root = RAW / "negatives"
    for row in read_csv(neg_root / "manifest.csv"):
        if row["split"] != "dev":
            continue
        tasks.append(
            {
                "kind": "coco",
                "source": "coco_neg_dev",
                "file": str(neg_root / row["rel_path"]),
                "uid": f"coco_neg_dev-{short(row['rel_path'])}",
                "species": "other",
                "label_raw": row["flag"],
                "bg_declared": "coco_scene",
                "group_hints": f"coco:img:{short(row['rel_path'])}",
                "extra": {
                    "coco_license": row["license"],
                    "coco_flag": row["flag"],
                    "rel_path": row["rel_path"],
                },
            }
        )
    return tasks


def coco_name(coco: dict[str, Any], image_id: int) -> str:
    cache = coco.setdefault("_idx", {im["id"]: im["file_name"] for im in coco["images"]})
    return cache[image_id]


# --------------------------------------------------------------------------------------------
# pool stage: workers
# --------------------------------------------------------------------------------------------


def _record(
    t: dict[str, Any],
    uid: str,
    rel: str,
    im: Image.Image,
    orig_sha: str,
    orig_size: tuple[int, int],
    file_sha: str,
    **extra_fields: Any,
) -> dict[str, Any]:
    arr = np.asarray(im)
    rec = {
        "uid": uid,
        "source": t["source"],
        "kind": t["kind"],
        "path": rel,
        "species": t["species"],
        "label_raw": t["label_raw"],
        "bg_declared": t["bg_declared"],
        "group_hints": t.get("group_hints", ""),
        "extra_json": json.dumps(t.get("extra", {}), sort_keys=True),
        "orig_sha256": orig_sha,
        "orig_w": orig_size[0],
        "orig_h": orig_size[1],
        "w": im.width,
        "h": im.height,
        "file_sha256": file_sha,
        "border_white_frac": round(border_white_frac(arr), 4),
        "hashes": hash_hex(arr),
        "pinned": t.get("pinned", ""),
        "parent": t.get("parent", ""),
        "error": "",
    }
    rec.update(extra_fields)
    return rec


def work_whole(t: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        data = zread(t["zip"], t["member"])
        im, orig = decode_rgb(data, draft=MAX_SIDE)
        im = fit_max_side(im)
        rel = f"images/{t['source']}/{t['uid']}.jpg"
        fsha = save_jpeg(im, POOL / rel)
        return [_record(t, t["uid"], rel, im, sha256_bytes(data), orig, fsha, parent=t["uid"])]
    except Exception as exc:  # noqa: BLE001 - reported in the pool summary
        return [{"uid": t["uid"], "source": t["source"], "error": f"{type(exc).__name__}: {exc}"}]


def expand_box(
    x: float, y: float, w: float, h: float, frac: float, W: int, H: int
) -> tuple[int, int, int, int]:
    return (
        max(0, int(x - frac * w)),
        max(0, int(y - frac * h)),
        min(W, int(round(x + w + frac * w))),
        min(H, int(round(y + h + frac * h))),
    )


def load_field_image(t: dict[str, Any]) -> Image.Image | None:
    im = Image.open(t["file"])
    if im.size != (t["width"], t["height"]):
        im = ImageOps.exif_transpose(im)
    if im.size != (t["width"], t["height"]):
        return None
    return im.convert("RGB")


def work_field(t: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        im = load_field_image(t)
        if im is None:
            return [{"uid": t["stem"], "source": t["source"], "error": "size mismatch vs coco"}]
        out: list[dict[str, Any]] = []
        osha = sha256_path(Path(t["file"]))
        for a in t["anns"]:
            x, y, w, h = a["bbox"]
            box = expand_box(x, y, w, h, 0.05, im.width, im.height)
            if min(box[2] - box[0], box[3] - box[1]) < 48:
                out.append(
                    {
                        "uid": f"{t['stem']}-a{a['id']}",
                        "source": t["source"],
                        "error": "small_box<48px",
                    }
                )
                continue
            crop = fit_max_side(im.crop(box))
            uid = f"{t['source']}-{short(t['stem'], 8)}-a{a['id']}"
            rel = f"images/{t['source']}/{uid}.jpg"
            fsha = save_jpeg(crop, POOL / rel)
            tt = dict(t, kind="crop")
            out.append(
                _record(
                    tt,
                    uid,
                    rel,
                    crop,
                    osha,
                    im.size,
                    fsha,
                    parent=t["stem"],
                    box_json=json.dumps(box),
                )
            )
        return out
    except Exception as exc:  # noqa: BLE001
        return [{"uid": t["stem"], "source": t["source"], "error": f"{type(exc).__name__}: {exc}"}]


def work_coco(t: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        data = Path(t["file"]).read_bytes()
        im, orig = decode_rgb(data)
        rng = random.Random(f"{SEED}-{t['uid']}")
        area = rng.uniform(0.15, 0.65)
        aspect = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))
        cw = min(im.width, int(round((area * im.width * im.height * aspect) ** 0.5)))
        ch = min(im.height, int(round(cw / aspect)))
        x0 = rng.randint(0, im.width - cw)
        y0 = rng.randint(0, im.height - ch)
        crop = fit_max_side(im.crop((x0, y0, x0 + cw, y0 + ch)))
        rel = f"images/{t['source']}/{t['uid']}.jpg"
        fsha = save_jpeg(crop, POOL / rel)
        tt = dict(t, kind="crop")
        return [
            _record(
                tt,
                t["uid"],
                rel,
                crop,
                sha256_bytes(data),
                orig,
                fsha,
                parent=t["uid"],
                box_json=json.dumps([x0, y0, x0 + cw, y0 + ch]),
            )
        ]
    except Exception as exc:  # noqa: BLE001
        return [{"uid": t["uid"], "source": t["source"], "error": f"{type(exc).__name__}: {exc}"}]


def work_any(t: dict[str, Any]) -> list[dict[str, Any]]:
    return {"whole": work_whole, "field": work_field, "coco": work_coco}[t["kind"]](t)


def work_sha(t: dict[str, Any]) -> tuple[str, str]:
    return t["uid"], sha256_bytes(zread(t["zip"], t["member"]))


# --------------------------------------------------------------------------------------------
# pool stage: driver
# --------------------------------------------------------------------------------------------

POOL_FIELDS = [
    "uid",
    "source",
    "kind",
    "path",
    "species",
    "label_raw",
    "bg_declared",
    "group_hints",
    "extra_json",
    "orig_sha256",
    "orig_w",
    "orig_h",
    "w",
    "h",
    "file_sha256",
    "border_white_frac",
    "hashes",
    "pinned",
    "parent",
    "box_json",
    "dup_count",
]


def stage_pool(args: argparse.Namespace) -> None:
    t0 = time.time()
    POOL.mkdir(parents=True, exist_ok=True)
    zip_tasks = enumerate_zip_sources()
    log(f"enumerated {len(zip_tasks)} zip members")
    # exact-duplicate removal: group by (size, crc32), confirm with sha256
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for t in zip_tasks:
        groups[(t["size"], t["crc"])].append(t)
    cand = [t for g in groups.values() if len(g) > 1 for t in g]
    log(f"sha256-confirming {len(cand)} members that share (size, crc32) with another member")
    sha: dict[str, str] = {}
    with mp.Pool(args.workers) as pool:
        for uid, digest in pool.imap_unordered(work_sha, cand, chunksize=64):
            sha[uid] = digest
    by_sha: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for t in zip_tasks:
        by_sha[(sha.get(t["uid"], t["uid"]), t["size"], t["crc"])].append(t)
    kept: list[dict[str, Any]] = []
    dup_rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for members in by_sha.values():
        members.sort(key=lambda t: (t["source"], t["member"]))
        if len(members) > 1 and len({(m["species"], m["label_raw"]) for m in members}) > 1:
            for m in members:
                conflicts.append(
                    {
                        "uid": m["uid"],
                        "source": m["source"],
                        "member": m["member"],
                        "label_raw": m["label_raw"],
                    }
                )
            continue
        first = dict(members[0])
        first["dup_count"] = len(members) - 1
        kept.append(first)
        for m in members[1:]:
            dup_rows.append(
                {
                    "kept_uid": first["uid"],
                    "dropped_uid": m["uid"],
                    "source": m["source"],
                    "dropped_member": m["member"],
                    "label_raw": m["label_raw"],
                }
            )
    log(
        f"exact dedupe: kept {len(kept)}, duplicates dropped {len(dup_rows)}, "
        f"label-conflict members dropped {len(conflicts)}"
    )
    other_tasks = enumerate_field_and_coco()
    all_tasks = kept + other_tasks
    log(f"decoding {len(all_tasks)} tasks with {args.workers} workers")
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with mp.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(work_any, all_tasks, chunksize=8), 1):
            for r in res:
                (errors if r.get("error") else records).append(r)
            if i % 2000 == 0:
                log(f"  {i}/{len(all_tasks)}")
    dup_by_uid = {t["uid"]: t.get("dup_count", 0) for t in kept}
    for r in records:
        r["dup_count"] = dup_by_uid.get(r["uid"], 0)
    records.sort(key=lambda r: r["uid"])
    write_csv(POOL / "pool.csv", records, POOL_FIELDS)
    write_csv(
        POOL / "exact_duplicates_dropped.csv",
        dup_rows
        or [
            {"kept_uid": "", "dropped_uid": "", "source": "", "dropped_member": "", "label_raw": ""}
        ],
    )
    write_csv(
        POOL / "exact_duplicate_label_conflicts.csv",
        conflicts or [{"uid": "", "source": "", "member": "", "label_raw": ""}],
    )
    err_summary = Counter((e["source"], e["error"].split(":")[0][:40]) for e in errors)
    summary = {
        "members_enumerated_zip": len(zip_tasks),
        "zip_members_per_source": dict(Counter(t["source"] for t in zip_tasks)),
        "exact_duplicates_dropped_per_source": dict(Counter(d["source"] for d in dup_rows)),
        "label_conflict_members_dropped": dict(Counter(c["source"] for c in conflicts)),
        "pool_records_per_source": dict(Counter(r["source"] for r in records)),
        "errors": {f"{k[0]}|{k[1]}": v for k, v in err_summary.items()},
        "seconds": round(time.time() - t0, 1),
    }
    write_json(POOL / "pool_summary.json", summary)
    write_json(POOL / "pool_errors.json", errors)
    print(json.dumps(summary, indent=2))


def _rehash_one(row: dict[str, str]) -> tuple[str, str]:
    im, _ = decode_rgb((POOL / row["path"]).read_bytes())
    return row["uid"], hash_hex(np.asarray(im))


def stage_rehash(args: argparse.Namespace) -> None:
    """Recompute the D4 pHash variants from the stored JPEG files.

    The pool stage hashed the in-memory image before JPEG encoding; the leakage check hashes the
    stored files, and JPEG re-encoding can move a hash by a few bits. Splitting on the stored-file
    hashes makes the two agree. The pre-encoding hashes are kept in column `hashes_prejpeg`.
    """
    rows = read_csv(POOL / "pool.csv")
    with mp.Pool(args.workers) as pool:
        new = dict(pool.imap_unordered(_rehash_one, rows, chunksize=32))
    changed = 0
    for r in rows:
        r.setdefault("hashes_prejpeg", r["hashes"])
        if new[r["uid"]] != r["hashes"]:
            changed += 1
        r["hashes"] = new[r["uid"]]
    write_csv(POOL / "pool.csv", rows, [*POOL_FIELDS, "hashes_prejpeg"])
    summary = {"rows": len(rows), "rows_whose_hash_changed_after_jpeg": changed}
    write_json(POOL / "rehash_summary.json", summary)
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------------------------
# split stage
# --------------------------------------------------------------------------------------------


def load_pool() -> list[dict[str, str]]:
    return read_csv(POOL / "pool.csv")


def hashes_of(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array([[int(h, 16) for h in r["hashes"].split(",")] for r in rows], dtype=np.uint64)


def stratum_of(r: dict[str, str]) -> str:
    return f"{r['source']}|{r['label_raw']}"


def extra_hints(r: dict[str, str]) -> list[str]:
    """Group hints derived at split time (kept out of pool.csv so the pool stays a pure ingest).

    bracot has no tree id: frames taken within the same minute are treated as one group
    (time proxy, a heuristic and not a measured tree identity).
    """
    if r["source"] == "bracot":
        m = re.search(r"(\d{8})_(\d{4})\d{2}", r["parent"])
        if m:
            return [f"bracot:minute:{m.group(1)}_{m.group(2)}"]
    return []


def stage_split(args: argparse.Namespace) -> None:
    rows = load_pool()
    n = len(rows)
    log(f"clustering {n} pool items (D4 pHash, Hamming <= {HAMMING})")
    var = hashes_of(rows)
    t0 = time.time()
    pairs = near_duplicate_pairs(var, HAMMING)
    log(f"near-duplicate pairs: {len(pairs)} in {time.time() - t0:.1f}s")
    # JMuBEN / JMuBEN2 thinning: one representative per (D4 cluster, label)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def components(edges: np.ndarray, size: int) -> np.ndarray:
        if len(edges) == 0:
            return np.arange(size)
        g = coo_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), (size, size)
        )
        return connected_components(g, directed=False)[1]

    comp0 = components(pairs, n)
    keep = [True] * n
    reason = [""] * n
    thin_sources = {"jmuben", "jmuben2"}
    seen: dict[tuple[int, str], int] = {}
    for i, r in enumerate(rows):
        if r["source"] in thin_sources:
            key = (int(comp0[i]), r["label_raw"])
            if key in seen:
                keep[i] = False
                reason[i] = "d4_cluster_duplicate"
            else:
                seen[key] = i
    cluster_sizes = Counter(
        int(c) for i, c in enumerate(comp0) if rows[i]["source"] in thin_sources
    )
    # drop JMuBEN clusters whose members carry conflicting labels? keep one per label, report them
    label_conflict_clusters = 0
    cl_labels: dict[int, set[str]] = defaultdict(set)
    for i, r in enumerate(rows):
        if r["source"] in thin_sources:
            cl_labels[int(comp0[i])].add(r["label_raw"])
    label_conflict_clusters = sum(1 for v in cl_labels.values() if len(v) > 1)
    kept_idx = [i for i in range(n) if keep[i]]
    remap = {old: new for new, old in enumerate(kept_idx)}
    # final groups: near-duplicate edges among kept items + group hints
    edges = [(remap[a], remap[b]) for a, b in pairs.tolist() if keep[a] and keep[b]]
    m = len(kept_idx)
    hint_id: dict[str, int] = {}
    for new, old in enumerate(kept_idx):
        for h in filter(None, [*rows[old]["group_hints"].split("|"), *extra_hints(rows[old])]):
            node = hint_id.setdefault(h, m + len(hint_id))
            edges.append((new, node))
    total_nodes = m + len(hint_id)
    comp = components(np.array(edges, dtype=np.int64).reshape(-1, 2), total_nodes)[:m]
    groups = [f"g{int(c)}" for c in comp]
    strata = [stratum_of(rows[i]) for i in kept_idx]
    # the detector split (column `pinned` in pool.csv) is recorded but NOT enforced: it is
    # image-level, whereas plant-level groups (RoCoLe) must stay together.
    splits, report = assign_group_splits(groups, strata, seed=SEED, pinned=None)
    out_rows = []
    for new, old in enumerate(kept_idx):
        r = rows[old]
        out_rows.append(
            {
                "uid": r["uid"],
                "source": r["source"],
                "label_raw": r["label_raw"],
                "group": groups[new],
                "split": splits[new],
                "detector_split": r["pinned"],
                "stratum": strata[new],
            }
        )
    for i in range(n):
        if not keep[i]:
            out_rows.append(
                {
                    "uid": rows[i]["uid"],
                    "source": rows[i]["source"],
                    "label_raw": rows[i]["label_raw"],
                    "group": "",
                    "split": "dropped",
                    "detector_split": "",
                    "stratum": reason[i],
                }
            )
    out_rows.sort(key=lambda r: r["uid"])
    write_csv(POOL / "master_split.csv", out_rows)
    gsize = Counter(groups)
    cross = cross_split_matches(var[kept_idx], splits, HAMMING)
    per = Counter((r["source"], r["split"]) for r in out_rows if r["split"] != "dropped")
    summary = {
        "pool_items": n,
        "kept_items": m,
        "dropped_d4_cluster_duplicates": n - m,
        "near_duplicate_pairs_total": int(len(pairs)),
        "jmuben_clusters": len(cluster_sizes),
        "jmuben_largest_cluster": max(cluster_sizes.values(), default=0),
        "jmuben_label_conflict_clusters": label_conflict_clusters,
        "groups": len(gsize),
        "largest_group": max(gsize.values()),
        "assign_report": report,
        "cross_split_pairs_dense": cross,
        "items_per_source_split": {f"{k[0]}|{k[1]}": v for k, v in sorted(per.items())},
        "split_totals": dict(Counter(splits)),
        "field_master_split_vs_detector_split": {
            f"{src}|master={sp}|detector={det}": c
            for (src, sp, det), c in sorted(
                Counter(
                    (r["source"], r["split"], r["detector_split"])
                    for r in out_rows
                    if r["source"] in FIELD_SOURCES and r["split"] != "dropped"
                ).items()
            )
        },
        "largest_groups": {
            g: dict(Counter(rows[kept_idx[i]]["source"] for i, gg in enumerate(groups) if gg == g))
            for g, _ in gsize.most_common(6)
        },
    }
    write_json(POOL / "split_summary.json", summary)
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------------------------

STAGES: dict[str, Any] = {"pool": stage_pool, "rehash": stage_rehash, "split": stage_split}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=[*STAGES, "build", "verify", "lock"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="build: comma list of set names (default all)")
    ap.add_argument(
        "--force", action="store_true", help="rebuild even when a test lock exists (boss only)"
    )
    args = ap.parse_args()
    if args.stage in ("build", "verify", "lock"):
        import v2_train_sets_build as b  # noqa: PLC0415

        b.run(args.stage, args)
    else:
        STAGES[args.stage](args)


if __name__ == "__main__":
    main()
