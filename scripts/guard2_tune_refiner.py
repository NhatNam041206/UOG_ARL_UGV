"""Tune the BoxRefiner scalars on development data only (guard v2 section 2).

Objective: recover the leaf from an injected merged box (leaf GT union person GT) on the
composites DEV half, subject to not harming real leaf boxes: true-positive boxes of the
`wsl_v2` TRAIN split must keep IoU >= 0.5 with their ground truth (retention) and the mean IoU of
those boxes must not drop. `wsl_v2` val and every test half are not read.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from leafbot.confidence.box_refiner import BoxRefiner
from leafbot.core.config import BoxRefinerConfig
from scripts.analysis.leaf_priors_features import match_predictions_to_gt
from scripts.guard2_common import ACCEPT, DEFAULT_OUT, MODELS, load_pickle, read_image


def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-train-images", type=int, default=700)
    args = ap.parse_args()
    cache = load_pickle(args.out / "det_cache.pkl")
    items = cache["wsl_train"]
    items = items[:: max(1, len(items) // args.n_train_images)][: args.n_train_images]
    train_boxes: list[tuple[np.ndarray, tuple, tuple]] = []  # image, det box, gt box
    for it in items:
        if it.get("gt") is None:
            continue
        img = None
        for model in MODELS:
            op = [r for r in it["dets"][model] if r[5] >= ACCEPT]
            if not op:
                continue
            pb = np.asarray([r[:4] for r in op], dtype=np.float64)
            ps = np.asarray([r[5] for r in op], dtype=np.float64)
            for r, m in zip(
                op, match_predictions_to_gt(pb, ps, it["gt"], iou_threshold=0.5), strict=True
            ):
                if m.is_tp and m.matched_gt_idx is not None:
                    if img is None:
                        img = read_image(Path(it["path"]))
                    if img is not None:
                        train_boxes.append(
                            (img, tuple(r[:4]), tuple(it["gt"][m.matched_gt_idx].tolist()))
                        )
    comps = load_pickle(args.out / "composites_dev.pkl")["comps"]
    comp_imgs = []
    for c in comps:
        gt = c["gt_leaf"]
        p = max(c["persons"], key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
        box = (min(gt[0], p[0]), min(gt[1], p[1]), max(gt[2], p[2]), max(gt[3], p[3]))
        comp_imgs.append((cv2.imread(c["path"]), box, tuple(gt)))
    base_iou = float(np.mean([_iou(b, g) for _, b, g in train_boxes]))
    results = []
    grid = itertools.product(
        (0.05, 0.1, 0.2), (0.005, 0.01, 0.02), (0.03, 0.05, 0.08, 0.12), (0.5, 0.6, 0.7)
    )
    for grow, core, area, purity in grid:
        ref = BoxRefiner(
            BoxRefinerConfig(
                enabled=True,
                grow_frac=grow,
                min_core_frac=core,
                min_refined_area_frac=area,
                purity_ok=purity,
            )
        )
        ret = []
        ious = []
        for img, box, gt in train_boxes:
            b = ref.refine_box(img, box)[0]
            best = max(b, key=lambda x: _iou(x, gt))
            v = _iou(best, gt)
            ious.append(v)
            ret.append(v >= 0.5)
        inj = []
        for img, box, gt in comp_imgs:
            b = ref.refine_box(img, box)[0]
            inj.append(max(_iou(x, gt) for x in b))
        results.append(
            {
                "grow_frac": grow,
                "min_core_frac": core,
                "min_refined_area_frac": area,
                "purity_ok": purity,
                "train_tp_retention": round(float(np.mean(ret)), 4),
                "train_mean_iou": round(float(np.mean(ious)), 4),
                "train_mean_iou_unrefined": round(base_iou, 4),
                "injected_leaf_iou50": round(float(np.mean([v >= 0.5 for v in inj])), 4),
                "injected_mean_iou": round(float(np.mean(inj)), 4),
            }
        )
    ok = [
        r
        for r in results
        if r["train_tp_retention"] >= 0.99 and r["train_mean_iou"] >= base_iou - 0.01
    ]
    ok.sort(key=lambda r: -r["injected_leaf_iou50"])
    (args.out / "refiner_tuning.json").write_text(
        json.dumps(
            {
                "n_train_boxes": len(train_boxes),
                "n_comps": len(comp_imgs),
                "feasible_top": ok[:10],
                "all": results,
            },
            indent=1,
        )
    )
    print("n_train_boxes", len(train_boxes), "base_iou", round(base_iou, 4))
    for r in ok[:10]:
        print(r)
    if not ok:
        print("no feasible setting; best by retention:")
        for r in sorted(results, key=lambda r: -r["train_tp_retention"])[:5]:
            print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
