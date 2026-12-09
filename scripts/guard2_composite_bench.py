"""SYNTHETIC composite benchmark: leaf crops pasted next to COCO persons (guard v2 section 2).

Backgrounds: COCO val images from the negatives manifest (`dev` half for tuning, `test` half only
with `--final`, once, behind a lock file). Leaf crops: `wsl_v2` TRAIN ground-truth boxes (tight
by construction: the pasted rectangle is the ground-truth box). The detectors run on the
composites, then the chain variants are applied on the cached detections:

  L1                  accepted boxes (score_cal >= 0.55)
  guard_v1            + shipped guard v1
  person              + PersonSuppressor rules
  refine              + BoxRefiner
  person+refine       both
  full_v2             person + refine + guard v2 (params from `fit_eval.json`)

Metrics (all SYNTHETIC): leaf recall at IoU 0.5, mean IoU with the tight GT, share of leaf boxes
that include the person (box covers >= `--include-frac` of a person box).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.confidence.box_refiner import BoxRefiner
from leafbot.confidence.leafness_guard import LeafnessGuard
from leafbot.confidence.person_suppressor import PersonSuppressor
from leafbot.core.config import BoxRefinerConfig, PersonSuppressorConfig
from leafbot.core.types import Detection, Frame
from scripts.guard2_common import (
    COCO_MANIFEST,
    DEFAULT_DATA_ROOT,
    DEFAULT_NEG_ROOT,
    DEFAULT_OUT,
    MODELS,
    build_detectors,
    detect_rows,
    dets_from_rows,
    load_coco_split,
    load_manifest_rows,
    load_pickle,
    save_pickle,
    take_lock,
)
from scripts.guard2_fit import guard_cfg_from, v1_params

ANN_ZIP = DEFAULT_NEG_ROOT / "coco2017_val" / "annotations_trainval2017.zip"
PERSON_ONNX = DEFAULT_NEG_ROOT / "drawings" / "raw" / "weights" / "yolo11n_coco_320.onnx"
SEED = 4242


def _iou(a: tuple, b: tuple) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_person_boxes() -> dict[int, list[list[float]]]:
    with zipfile.ZipFile(ANN_ZIP) as zf:
        name = next(n for n in zf.namelist() if n.endswith("instances_val2017.json"))
        data = json.loads(zf.read(name))
    out: dict[int, list[list[float]]] = {}
    for a in data["annotations"]:
        if a["category_id"] == 1 and not a.get("iscrowd", 0):
            x, y, w, h = a["bbox"]
            out.setdefault(int(a["image_id"]), []).append([x, y, x + w, y + h])
    return out


def leaf_crops(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    coco, gt = load_coco_split(DEFAULT_DATA_ROOT / "coco_train.json")
    imgs = {int(i["id"]): i for i in coco["images"]}
    cands = []
    for iid, boxes in gt.items():
        for b in boxes:
            if b[2] - b[0] >= 70 and b[3] - b[1] >= 70:
                cands.append((iid, b))
    crops: list[np.ndarray] = []
    order = rng.permutation(len(cands))
    for k in order:
        iid, b = cands[int(k)]
        img = cv2.imread(str(DEFAULT_DATA_ROOT / "images" / imgs[iid]["file_name"]))
        if img is None:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        crop = img[max(0, y1) : y2, max(0, x1) : x2]
        if crop.size:
            crops.append(crop)
        if len(crops) >= n:
            break
    return crops


def make_composites(split: str, n: int, out_dir: Path) -> list[dict[str, Any]]:
    rng = np.random.default_rng(SEED + (0 if split == "dev" else 1))
    persons_by_id = load_person_boxes()
    rows = load_manifest_rows(COCO_MANIFEST, split, ("easy", "hard", "other_plant"))
    usable = []
    for r in rows:
        iid = int(Path(r["rel_path"]).stem)
        big = [
            p for p in persons_by_id.get(iid, []) if (p[2] - p[0]) >= 90 and (p[3] - p[1]) >= 150
        ]
        if big:
            usable.append((r, iid, big))
    rng.shuffle(usable)  # type: ignore[arg-type]
    crops = leaf_crops(max(n, 200), rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    comps: list[dict[str, Any]] = []
    for r, iid, big in usable:
        if len(comps) >= n:
            break
        img = cv2.imread(str(DEFAULT_NEG_ROOT / r["rel_path"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        person = max(big, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
        pw, ph = person[2] - person[0], person[3] - person[1]
        crop = crops[int(rng.integers(len(crops)))]
        long_side = float(rng.uniform(0.25, 0.5)) * ph
        sc = long_side / max(crop.shape[:2])
        cw, ch = max(24, int(crop.shape[1] * sc)), max(24, int(crop.shape[0] * sc))
        patch = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        side = "right" if rng.random() < 0.5 else "left"
        mode = "adjacent" if rng.random() < 0.5 else "overlap"
        cy = person[1] + float(rng.uniform(0.3, 0.8)) * ph
        if mode == "adjacent":
            gap = float(rng.uniform(-0.05, 0.1)) * pw
            x1 = person[2] + gap if side == "right" else person[0] - gap - cw
        else:  # leaf overlaps the person's edge by 30-70 percent of its own width
            ov = float(rng.uniform(0.3, 0.7))
            x1 = person[2] - ov * cw if side == "right" else person[0] - (1.0 - ov) * cw
        y1 = cy - ch / 2
        x1i, y1i = int(round(x1)), int(round(y1))
        if x1i < 0 or y1i < 0 or x1i + cw > iw or y1i + ch > ih:
            continue
        comp = img.copy()
        alpha = np.ones((ch, cw), np.float32)
        ramp = 3
        for k in range(ramp):
            f = (k + 1) / (ramp + 1)
            alpha[k, :] = np.minimum(alpha[k, :], f)
            alpha[-1 - k, :] = np.minimum(alpha[-1 - k, :], f)
            alpha[:, k] = np.minimum(alpha[:, k], f)
            alpha[:, -1 - k] = np.minimum(alpha[:, -1 - k], f)
        roi = comp[y1i : y1i + ch, x1i : x1i + cw].astype(np.float32)
        comp[y1i : y1i + ch, x1i : x1i + cw] = (
            alpha[:, :, None] * patch + (1 - alpha[:, :, None]) * roi
        ).astype(np.uint8)
        path = out_dir / f"comp_{split}_{len(comps):04d}.jpg"
        cv2.imwrite(str(path), comp, [cv2.IMWRITE_JPEG_QUALITY, 92])
        comps.append(
            {
                "key": path.name,
                "path": str(path),
                "group": "composite",
                "gt_leaf": [float(x1i), float(y1i), float(x1i + cw), float(y1i + ch)],
                "persons": [p for p in big],
                "coco_id": iid,
                "side": side,
                "mode": mode,
            }
        )
    return comps


def apply_chain(
    name: str,
    rows: list[list[float]],
    image: np.ndarray,
    persons: list[tuple],
    sup: PersonSuppressor,
    refiner: BoxRefiner,
    guard_v1: LeafnessGuard,
    guard_v2: LeafnessGuard | None,
) -> list[Detection]:
    dets = dets_from_rows(rows)
    frame = Frame(image=image, frame_id=0, timestamp=0.0, session_id="c", camera_id="c")
    if name in ("person", "person+refine", "full_v2"):
        sup.apply_rules(dets, image, [p[:4] for p in persons])
    if name in ("refine", "person+refine", "full_v2"):
        dets = refiner.evaluate(dets, frame)
    if name == "guard_v1":
        guard_v1.evaluate(dets, frame)
    if name == "full_v2" and guard_v2 is not None:
        guard_v2.evaluate(dets, frame)
    return [d for d in dets if d.status == "accepted"]


CHAINS = ("L1", "guard_v1", "person", "refine", "person+refine", "full_v2")


def score(
    comps: list[dict[str, Any]],
    dets_cache: dict[str, dict[str, list[list[float]]]],
    fit_report: dict[str, Any] | None,
    include_frac: float,
) -> dict[str, Any]:
    sup = PersonSuppressor(PersonSuppressorConfig(enabled=False))
    refiner = BoxRefiner(BoxRefinerConfig(enabled=True))
    guard_v1 = LeafnessGuard(guard_cfg_from(v1_params()))
    guard_v2 = (
        LeafnessGuard(guard_cfg_from(fit_report["params"]["v2_flatness"])) if fit_report else None
    )
    result: dict[str, Any] = {}
    for model in MODELS:
        stats = {
            c: {"recall": 0, "iou_sum": 0.0, "inc": 0, "matched": 0, "n_boxes": 0, "over": 0}
            for c in CHAINS
        }
        base_matched: list[bool] = []
        per_chain_iou: dict[str, list[float]] = {c: [] for c in CHAINS}
        for comp in comps:
            img = cv2.imread(comp["path"])
            rows = dets_cache[comp["key"]][model]
            gt = tuple(comp["gt_leaf"])
            persons = [tuple(p) for p in comp["persons"]]
            person_dets = comp.get("person_dets", [])
            for chain in CHAINS:
                boxes = [
                    d.box_xyxy
                    for d in apply_chain(
                        chain, rows, img, person_dets, sup, refiner, guard_v1, guard_v2
                    )
                ]
                ious = [_iou(b, gt) for b in boxes]
                best = max(ious) if ious else 0.0
                s = stats[chain]
                s["n_boxes"] += len(boxes)
                per_chain_iou[chain].append(best)
                if best >= 0.5:
                    s["recall"] += 1
                if ious and best >= 0.3:
                    s["matched"] += 1
                    b = boxes[int(np.argmax(ious))]
                    iw = max(0.0, min(b[2], gt[2]) - max(b[0], gt[0]))
                    ih = max(0.0, min(b[3], gt[3]) - max(b[1], gt[1]))
                    gt_area = (gt[2] - gt[0]) * (gt[3] - gt[1])
                    box_area = (b[2] - b[0]) * (b[3] - b[1])
                    if iw * ih >= 0.9 * gt_area and box_area >= 1.5 * gt_area:
                        s["over"] += 1
                    inc = False
                    for p in persons:
                        iw = max(0.0, min(b[2], p[2]) - max(b[0], p[0]))
                        ih = max(0.0, min(b[3], p[3]) - max(b[1], p[1]))
                        if iw * ih >= include_frac * (p[2] - p[0]) * (p[3] - p[1]):
                            inc = True
                    s["inc"] += int(inc)
            base_matched.append(per_chain_iou["L1"][-1] >= 0.3)
        n = len(comps)
        res: dict[str, Any] = {}
        base_idx = [i for i, m in enumerate(base_matched) if m]
        for chain in CHAINS:
            s = stats[chain]
            res[chain] = {
                "n_composites": n,
                "leaf_recall_iou50": round(s["recall"] / max(1, n), 4),
                "boxes_matched_iou30": s["matched"],
                "share_boxes_overgrown_1p5x": round(s["over"] / max(1, s["matched"]), 4),
                "share_boxes_including_person": round(s["inc"] / max(1, s["matched"]), 4),
                "mean_iou_all": round(float(np.mean(per_chain_iou[chain])), 4),
                "mean_iou_on_L1_matched": round(
                    float(np.mean([per_chain_iou[chain][i] for i in base_idx]))
                    if base_idx
                    else 0.0,
                    4,
                ),
                "n_L1_matched": len(base_idx),
                "boxes_per_image": round(s["n_boxes"] / max(1, n), 3),
            }
        result[model] = res
    return result


def score_injected(comps: list[dict[str, Any]], include_frac: float) -> dict[str, Any]:
    """Isolation test: inject the failure (one box = union of the leaf GT and the person GT box).

    No detector is involved: the box is handed to the chain as an accepted detection (score 0.8),
    so this measures only `PersonSuppressor` + `BoxRefiner` against a known merged box.
    """
    sup = PersonSuppressor(PersonSuppressorConfig(enabled=False))
    refiner = BoxRefiner(BoxRefinerConfig(enabled=True))
    out: dict[str, Any] = {}
    chains = ("L1", "person", "refine", "person+refine")
    for mode in ("all", "adjacent", "overlap"):
        sel = [c for c in comps if mode == "all" or c["mode"] == mode]
        res: dict[str, Any] = {}
        for chain in chains:
            ious, inc, kept50, rejected = [], 0, 0, 0
            for comp in sel:
                img = cv2.imread(comp["path"])
                gt = comp["gt_leaf"]
                person = max(comp["persons"], key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
                box = (
                    min(gt[0], person[0]),
                    min(gt[1], person[1]),
                    max(gt[2], person[2]),
                    max(gt[3], person[3]),
                )
                det = Detection(box_xyxy=box, score_raw=0.8, score_cal=0.8)
                dets = [det]
                frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="i", camera_id="i")
                if "person" in chain:
                    sup.apply_rules(dets, img, [p[:4] for p in comp.get("person_dets", [])])
                if "refine" in chain:
                    dets = refiner.evaluate(dets, frame)
                acc = [d for d in dets if d.status == "accepted"]
                if not acc:
                    rejected += 1
                    ious.append(0.0)
                    continue
                best = max(acc, key=lambda d: _iou(d.box_xyxy, tuple(gt)))
                iou = _iou(best.box_xyxy, tuple(gt))
                ious.append(iou)
                kept50 += int(iou >= 0.5)
                b = best.box_xyxy
                iw = max(0.0, min(b[2], person[2]) - max(b[0], person[0]))
                ih = max(0.0, min(b[3], person[3]) - max(b[1], person[1]))
                area_p = (person[2] - person[0]) * (person[3] - person[1])
                inc += int(iw * ih >= include_frac * area_p)
            n = max(1, len(sel))
            res[chain] = {
                "n": len(sel),
                "mean_iou": round(float(np.mean(ious)), 4),
                "leaf_iou50_share": round(kept50 / n, 4),
                "share_including_person": round(inc / n, 4),
                "removed_share": round(rejected / n, 4),
            }
        out[mode] = res
    return out


def run(
    split: str,
    n: int,
    include_frac: float,
    out: Path,
    fit_json: Path | None,
    rescore: bool = False,
) -> dict[str, Any]:
    comp_dir = out / f"composites_{split}"
    if rescore:
        saved = load_pickle(out / f"composites_{split}.pkl")
        fit_report = json.loads(fit_json.read_text()) if fit_json and fit_json.exists() else None
        comps, cache = saved["comps"], saved["dets"]
        by_mode = {
            m: score([c for c in comps if c["mode"] == m], cache, fit_report, include_frac)
            for m in ("adjacent", "overlap")
        }
        return {
            "split": split,
            "injected_merged_box": score_injected(comps, include_frac),
            "n": len(comps),
            "include_frac": include_frac,
            "models": score(comps, cache, fit_report, include_frac),
            "by_mode": by_mode,
        }
    comps = make_composites(split, n, comp_dir)
    detectors = build_detectors()
    sup = PersonSuppressor(
        PersonSuppressorConfig(enabled=True, weights=str(PERSON_ONNX), trigger="always")
    )
    cache: dict[str, dict] = {}
    import time

    t0 = time.perf_counter()
    for i, comp in enumerate(comps):
        img = cv2.imread(comp["path"])
        cache[comp["key"]] = detect_rows(detectors, img, i)
        comp["person_dets"] = sup.detect_persons(img)
    print(
        f"[composites/{split}] detected {len(comps)} in {time.perf_counter() - t0:.0f}s", flush=True
    )
    fit_report = json.loads(fit_json.read_text()) if fit_json and fit_json.exists() else None
    res = score(comps, cache, fit_report, include_frac)
    by_mode = {
        m: score([c for c in comps if c["mode"] == m], cache, fit_report, include_frac)
        for m in ("adjacent", "overlap")
    }
    save_pickle({"comps": comps, "dets": cache}, out / f"composites_{split}.pkl")
    injected = score_injected(comps, include_frac)
    return {
        "split": split,
        "injected_merged_box": injected,
        "n": len(comps),
        "include_frac": include_frac,
        "models": res,
        "by_mode": by_mode,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--include-frac", type=float, default=0.3)
    ap.add_argument("--fit-json", type=Path, default=DEFAULT_OUT / "fit_eval.json")
    ap.add_argument("--rescore", action="store_true", help="rescore the saved dev composites")
    ap.add_argument("--final", action="store_true", help="open the TEST half once (lock file)")
    args = ap.parse_args()
    split = "dev"
    if args.final:
        take_lock(args.out / "locks" / "composites_test.lock", "composites test half")
        split = "test"
    res = run(split, args.n, args.include_frac, args.out, args.fit_json, args.rescore)
    (args.out / f"composite_bench_{split}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
