"""`wsl_v2` val effect of the guard v2 chain with the refiner and person suppressor (AC-GUARD2-05).

Reads the detector cache and features from `guard2_collect.py` / `guard2_fit.py`. Val is used
for measurement only; nothing is tuned on it. Variants (per detector):

  L1                       all boxes, no guard
  guard_v2                 guard v2 (from fit_eval.json)
  guard_v2+refine          + BoxRefiner on accepted boxes
  guard_v2+person          + PersonSuppressor rules (person detector on every val image)
  guard_v2+person+refine   both
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scripts.analysis.leaf_priors_features import match_predictions_to_gt

from leafbot.confidence.box_refiner import BoxRefiner
from leafbot.confidence.leafness_guard import LeafnessGuard
from leafbot.confidence.person_suppressor import PersonSuppressor
from leafbot.core.config import BoxRefinerConfig, PersonSuppressorConfig
from leafbot.core.types import Frame
from leafbot.eval.coco_eval import evaluate_coco_dicts
from scripts.guard2_common import (
    ACCEPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT,
    MODELS,
    dets_from_rows,
    load_coco_split,
    load_pickle,
    read_image,
)
from scripts.guard2_composite_bench import PERSON_ONNX
from scripts.guard2_fit import accepted, guard_cfg_from

VARIANTS = ("L1", "guard_v2", "guard_v2+refine", "guard_v2+person", "guard_v2+person+refine")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fit-json", type=Path, default=DEFAULT_OUT / "fit_eval.json")
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()
    cache = load_pickle(args.out / "det_cache.pkl")
    rows = load_pickle(args.out / "features.pkl")
    fit = json.loads(args.fit_json.read_text())
    coco, gt = load_coco_split(DEFAULT_DATA_ROOT / "coco_val.json")
    gt_coco = json.loads((DEFAULT_DATA_ROOT / "coco_val.json").read_text())
    total_gt = int(sum(len(v) for v in gt.values()))
    guard = LeafnessGuard(guard_cfg_from(fit["params"]["v2_flatness"]))
    refiner = BoxRefiner(BoxRefinerConfig(enabled=True))
    sup = PersonSuppressor(
        PersonSuppressorConfig(enabled=True, weights=str(PERSON_ONNX), trigger="always")
    )
    items = cache["wsl_val"]
    if args.max_images:
        items = items[:: max(1, len(items) // args.max_images)][: args.max_images]
    persons_by_key: dict[str, list] = {}
    for it in items:
        img = read_image(Path(it["path"]))
        persons_by_key[it["key"]] = (
            [p[:4] for p in sup.detect_persons(img)] if img is not None else []
        )
    report: dict[str, Any] = {
        "n_images": len(items),
        "person_detector_runs": sup.runs,
        "models": {},
    }
    for model in MODELS:
        feat = {
            (r["key"], r["row"]): r for r in rows if r["set"] == "wsl_val" and r["model"] == model
        }
        acc: dict[str, dict[str, Any]] = {
            v: {"preds": [], "tp": 0, "fp": 0, "coffee_tp": 0, "persons_rejected": 0}
            for v in VARIANTS
        }
        for it in items:
            img = read_image(Path(it["path"]))
            frame = Frame(image=img, frame_id=0, timestamp=0.0, session_id="v", camera_id="v")
            gt_boxes = it["gt"] if it["gt"] is not None else np.zeros((0, 4))
            coffee = it["group"] in ("rocole", "bracot")
            persons = persons_by_key[it["key"]]
            for v in VARIANTS:
                dets = dets_from_rows(it["dets"][model])
                preds: list[tuple[tuple, float]] = []
                for ridx, d in enumerate(dets):
                    if d.status != "accepted":
                        preds.append((d.box_xyxy, float(d.score_cal)))
                        continue
                    if v != "L1":
                        r = feat.get((it["key"], ridx))
                        if r is not None and not accepted(guard, r):
                            d.status = "rejected"
                if "person" in v:
                    n0 = sum(d.status == "accepted" for d in dets)
                    sup.apply_rules(dets, img, persons)
                    acc[v]["persons_rejected"] += n0 - sum(d.status == "accepted" for d in dets)
                if "refine" in v:
                    dets = refiner.evaluate(dets, frame)
                keep = [d for d in dets if d.status == "accepted"]
                for d in keep:
                    preds.append((d.box_xyxy, float(d.score_cal)))
                if keep:
                    pb = np.asarray([d.box_xyxy for d in keep], dtype=np.float64)
                    ps = np.asarray([d.score_cal for d in keep], dtype=np.float64)
                    for m in match_predictions_to_gt(pb, ps, gt_boxes, iou_threshold=0.5):
                        acc[v]["tp"] += int(m.is_tp)
                        acc[v]["fp"] += int(not m.is_tp)
                        acc[v]["coffee_tp"] += int(m.is_tp and coffee)
                for box, sc in preds:
                    acc[v]["preds"].append(
                        {
                            "image_id": it["img_id"],
                            "category_id": 1,
                            "bbox": [
                                round(box[0], 2),
                                round(box[1], 2),
                                round(box[2] - box[0], 2),
                                round(box[3] - box[1], 2),
                            ],
                            "score": round(sc, 6),
                        }
                    )
        res: dict[str, Any] = {}
        for v in VARIANTS:
            ev = evaluate_coco_dicts(gt_coco, acc[v]["preds"], operating_threshold=ACCEPT)
            res[v] = {
                "ap_50_95": round(float(ev["map_50_95"]), 4),
                "ap_50": round(float(ev["map_50"]), 4),
                "op_tp": acc[v]["tp"],
                "op_fp": acc[v]["fp"],
                "op_recall": round(acc[v]["tp"] / max(1, total_gt), 4),
                "coffee_tp": acc[v]["coffee_tp"],
                "persons_rejected_boxes": acc[v]["persons_rejected"],
            }
        for v in VARIANTS:
            for ref in ("L1", "guard_v2"):
                res[v][f"coffee_retention_vs_{ref}_pct"] = round(
                    res[v]["coffee_tp"] / max(1, res[ref]["coffee_tp"]) * 100, 2
                )
                res[v][f"ap_50_95_delta_vs_{ref}"] = round(
                    res[v]["ap_50_95"] - res[ref]["ap_50_95"], 4
                )
        report["models"][model] = res
    (args.out / "val_refine_person.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
