"""Guard v2 feature extraction, flatness-cue AUROC analysis, scalar fit and dev/val evaluation.

Leakage rules (AC-GUARD2-08): fitting uses `wsl_v2` TRAIN + negatives/drawings DEV only. `wsl_v2`
val is used for evaluation only (never for tuning). Test halves and `wsl_v2` test are never read
here (the final one-shot lives in `guard2_final_lock.py`).

Sub-commands (run in this order, all read the detector cache from `guard2_collect.py`):
  --features   read images for every operating-point box and store guard features
  --analyse    AUROC of every flatness candidate (before any is adopted)
  --fit-eval   fit guard v1-refit and guard v2 scalars on TRAIN + DEV, report dev FPPI and val
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from leafbot.confidence.leafness_guard import LeafnessGuard, LeafnessGuardConfig
from leafbot.confidence.photographic_cues import CUE_NAMES, normalise_cue
from leafbot.core.types import Detection, Frame
from leafbot.eval.coco_eval import evaluate_coco_dicts
from scripts.analysis.leaf_priors_features import match_predictions_to_gt
from scripts.fit_leafness_guard import summarize_fppi
from scripts.guard2_common import (
    ACCEPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT,
    MODELS,
    load_pickle,
    read_image,
    save_pickle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_YAML = REPO_ROOT / "configs" / "pipeline" / "webcam_openvino_guard.yaml"
NEG_GROUPS_FIT = ("easy", "hard")


def _extractor() -> LeafnessGuard:
    return LeafnessGuard(
        LeafnessGuardConfig(enabled=True, use_temporal=False, use_flatness_cue=True)
    )


def build_features(cache: dict[str, list[dict]]) -> list[dict[str, Any]]:
    """One row per operating-point box (score_cal >= ACCEPT) with guard features."""
    ext = _extractor()
    rows: list[dict[str, Any]] = []
    for set_name, items in cache.items():
        t0 = time.perf_counter()
        for n, it in enumerate(items):
            img = read_image(Path(it["path"]))
            if img is None:
                continue
            frame = Frame(image=img, frame_id=n, timestamp=0.0, session_id="f", camera_id="f")
            gt = it.get("gt")
            if gt is None:
                gt = np.zeros((0, 4))
            for model in MODELS:
                drows = it["dets"][model]
                op = [(i, r) for i, r in enumerate(drows) if r[5] >= ACCEPT]
                if not op:
                    continue
                labels = [0] * len(op)
                if set_name.startswith("wsl"):
                    pb = np.asarray([r[:4] for _, r in op], dtype=np.float64)
                    ps = np.asarray([r[5] for _, r in op], dtype=np.float64)
                    ms = match_predictions_to_gt(pb, ps, gt, iou_threshold=0.5)
                    labels = [1 if m.is_tp else 0 for m in ms]
                for (ridx, r), lab in zip(op, labels, strict=True):
                    det = Detection(box_xyxy=tuple(r[:4]), score_raw=r[4], score_cal=r[5])
                    feats = ext.extract_features(det, frame)
                    rows.append(
                        {
                            "set": set_name,
                            "model": model,
                            "group": it["group"],
                            "key": it["key"],
                            "row": ridx,
                            "label": lab,
                            "coffee": it["group"] in ("rocole", "bracot"),
                            "feats": feats,
                        }
                    )
            if (n + 1) % 500 == 0 or n + 1 == len(items):
                print(
                    f"[features/{set_name}] {n + 1}/{len(items)} {time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    return rows


def _sel(rows: list[dict], **kw: Any) -> list[dict]:
    out = rows
    for k, v in kw.items():
        if isinstance(v, tuple):
            out = [r for r in out if r[k] in v]
        else:
            out = [r for r in out if r[k] == v]
    return out


def analyse_cues(rows: list[dict]) -> dict[str, Any]:
    """AUROC (positive = photographic) of each raw cue; positives are TRAIN true positives."""
    pos = _sel(rows, set="wsl_train", label=1)
    coffee_pos = [r for r in pos if r["coffee"]]
    neg_sets = {
        "train_fp_background": _sel(rows, set="wsl_train", label=0),
        "coco_neg_dev_easy": _sel(rows, set="neg_dev", group="easy"),
        "coco_neg_dev_hard": _sel(rows, set="neg_dev", group="hard"),
        "drawings_dtd": _sel(rows, set="draw_dev", group="drawings_dtd"),
        "drawings_quickdraw": _sel(rows, set="draw_dev", group="drawings_quickdraw"),
        "drawings_procedural": _sel(rows, set="draw_dev", group="drawings_procedural"),
        "drawings_all": _sel(rows, set="draw_dev"),
    }
    out: dict[str, Any] = {"n_pos": len(pos), "n_coffee_pos": len(coffee_pos), "cues": {}}
    for ci, name in enumerate(CUE_NAMES):
        pv = np.array([r["feats"].raw_flat_cues[ci] for r in pos])
        cv = np.array([r["feats"].raw_flat_cues[ci] for r in coffee_pos])
        entry: dict[str, Any] = {
            "pos_median": round(float(np.median(pv)), 4),
            "coffee_pos_median": round(float(np.median(cv)), 4) if cv.size else None,
            "pos_p10": round(float(np.quantile(pv, 0.10)), 4),
            "auroc": {},
            "neg_median": {},
        }
        for gname, grp in neg_sets.items():
            if len(grp) < 5:
                entry["auroc"][gname] = None
                continue
            nv = np.array([r["feats"].raw_flat_cues[ci] for r in grp])
            y = np.concatenate([np.ones(pv.size), np.zeros(nv.size)])
            s = np.concatenate([pv, nv])
            entry["auroc"][gname] = round(float(roc_auc_score(y, s)), 4)
            entry["neg_median"][gname] = round(float(np.median(nv)), 4)
            entry.setdefault("n_neg", {})[gname] = int(nv.size)
        out["cues"][name] = entry
    return out


def _design(rows: list[dict], cues: tuple[str, ...]) -> np.ndarray:
    cols = []
    for r in rows:
        f = r["feats"]
        base = [f.det_score, f.box_score, f.color_score, f.texture_score]
        flat = [normalise_cue(n, f.raw_flat_cues[CUE_NAMES.index(n)]) for n in cues]
        cols.append(base + flat)
    return np.asarray(cols, dtype=np.float64)


def fit_params(rows: list[dict], cues: tuple[str, ...], *, w_neg: float = 6.0) -> dict[str, Any]:
    """Weighted logistic on TRAIN (TP vs FP) + coco neg dev + drawings dev; same recipe as v1."""
    fit_rows = _sel(rows, set="wsl_train") + _sel(rows, set="neg_dev", group=NEG_GROUPS_FIT)
    fit_rows += _sel(rows, set="draw_dev")
    X = _design(fit_rows, cues)
    y = np.array([r["label"] for r in fit_rows], dtype=np.float64)
    is_dev_neg = np.array([r["set"] in ("neg_dev", "draw_dev") for r in fit_rows])
    sw = np.where(is_dev_neg, w_neg, 1.0)
    pos_sum, neg_sum = float(sw[y == 1].sum()), float(sw[y == 0].sum())
    sw = np.where(y == 1, sw / max(1.0, pos_sum), sw / max(1.0, neg_sum))
    reg = 1e-3

    def loss(p: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(p[0] + X @ p[1:], -40, 40)
        pr = 1 / (1 + np.exp(-z))
        eps = 1e-12
        val = -float(np.sum(sw * (y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))))
        val += 0.5 * reg * float(np.sum(p[1:] ** 2))
        d = sw * (pr - y)
        return val, np.concatenate(([d.sum()], X.T @ d + reg * p[1:]))

    k = X.shape[1]
    x0 = np.array([-3.0, 3.0, 1.0, 3.0, 1.0] + [0.5] * (k - 4))
    bounds = [(-25.0, 25.0)] + [(0.0, 15.0)] * k
    opt = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    p = opt.x
    scores = 1 / (1 + np.exp(-np.clip(p[0] + X @ p[1:], -40, 40)))
    tp = scores[y == 1]
    coffee_mask = np.array([r["coffee"] for r in fit_rows]) & (y == 1)
    t_cof = float(np.quantile(scores[coffee_mask], 1 - 0.985))
    t_all = float(np.quantile(tp, 1 - 0.980))
    tau = round(min(t_cof, t_all), 4)
    out: dict[str, Any] = {
        "bias": round(float(p[0]), 4),
        "weight_detector": round(float(p[1]), 4),
        "weight_box": round(float(p[2]), 4),
        "weight_color": round(float(p[3]), 4),
        "weight_texture": round(float(p[4]), 4),
        "tau_reject": tau,
        "tau_accept": tau,
        "cues": list(cues),
        "n_fit_rows": len(fit_rows),
    }
    for i, n in enumerate(cues):
        out[f"weight_flat_{n}"] = round(float(p[5 + i]), 4)
    return out


def guard_cfg_from(params: dict[str, Any]) -> LeafnessGuardConfig:
    kw = {
        k: v
        for k, v in params.items()
        if k.startswith("weight_") or k in ("bias", "tau_reject", "tau_accept")
    }
    return LeafnessGuardConfig(
        enabled=True,
        use_temporal=False,
        use_flatness_cue=bool(params.get("cues")),
        **kw,
    )


def v1_params() -> dict[str, Any]:
    g = yaml.safe_load(V1_YAML.read_text(encoding="utf-8"))["guard"]
    keys = ("bias", "weight_detector", "weight_box", "weight_color", "weight_texture")
    out = {k: g[k] for k in keys}
    out.update(tau_reject=g["tau_reject"], tau_accept=g["tau_accept"], cues=[])
    return out


def accepted(guard: LeafnessGuard, r: dict) -> bool:
    score = guard.combine_score(r["feats"])
    return score >= guard.cfg.tau_accept


def dev_fppi(
    rows: list[dict],
    cache: dict,
    guard: LeafnessGuard | None,
    set_names: tuple[str, str] = ("neg_dev", "draw_dev"),
) -> dict[str, Any]:
    """FP boxes per image after the guard on neg dev (coco) and drawings dev, per model/group."""
    out: dict[str, Any] = {}
    for model in MODELS:
        out[model] = {}
        for set_name, groups in (
            (set_names[0], ("easy", "hard", "other_plant")),
            (set_names[1], ("drawings_dtd", "drawings_quickdraw", "drawings_procedural")),
        ):
            per_group: dict[str, list[int]] = {g: [] for g in groups}
            counts: dict[tuple[str, str], int] = {}
            for r in _sel(rows, set=set_name, model=model):
                if guard is None or accepted(guard, r):
                    key = (r["group"], r["key"])
                    counts[key] = counts.get(key, 0) + 1
            for it in cache[set_name]:
                if it["group"] in per_group:
                    per_group[it["group"]].append(counts.get((it["group"], it["key"]), 0))
            for g, c in per_group.items():
                out[model][g] = summarize_fppi(c)
            for combo, gs in (
                ("coco_non_leaf", ("easy", "hard")),
                ("drawings_all", ("drawings_dtd", "drawings_quickdraw", "drawings_procedural")),
            ):
                allc = [c for g in gs for c in per_group.get(g, [])]
                if allc:
                    out[model][combo] = summarize_fppi(allc)
    return out


def val_metrics(
    rows: list[dict],
    cache: dict,
    guard: LeafnessGuard | None,
    set_name: str = "wsl_val",
    coco_name: str = "coco_val.json",
) -> dict[str, Any]:
    """`wsl_v2` val: operating recall/precision, coffee TP retention, COCO AP before/after."""
    coco = _load_gt_json(coco_name)
    out: dict[str, Any] = {}
    total_gt = sum(1 for a in coco["annotations"] if not a.get("iscrowd", 0))
    for model in MODELS:
        vrows = {(r["key"], r["row"]): r for r in _sel(rows, set=set_name, model=model)}
        preds_before: list[dict] = []
        preds_after: list[dict] = []
        tp_b = fp_b = tp_a = fp_a = cof_b = cof_a = 0
        for it in cache[set_name]:
            for ridx, r in enumerate(it["dets"][model]):
                x1, y1, x2, y2 = r[:4]
                pred = {
                    "image_id": it["img_id"],
                    "category_id": 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(r[5], 6),
                }
                preds_before.append(pred)
                row = vrows.get((it["key"], ridx))
                if row is None:
                    preds_after.append(pred)
                    continue
                keep = guard is None or accepted(guard, row)
                if keep:
                    preds_after.append(pred)
                lab = row["label"]
                tp_b += lab
                fp_b += 1 - lab
                cof_b += lab * int(row["coffee"])
                if keep:
                    tp_a += lab
                    fp_a += 1 - lab
                    cof_a += lab * int(row["coffee"])
        cb = evaluate_coco_dicts(coco, preds_before, operating_threshold=ACCEPT)
        ca = evaluate_coco_dicts(coco, preds_after, operating_threshold=ACCEPT)
        out[model] = {
            "ap_50_95_before": round(float(cb["map_50_95"]), 4),
            "ap_50_95_after": round(float(ca["map_50_95"]), 4),
            "ap_50_before": round(float(cb["map_50"]), 4),
            "ap_50_after": round(float(ca["map_50"]), 4),
            "op_recall_before": round(tp_b / max(1, total_gt), 4),
            "op_recall_after": round(tp_a / max(1, total_gt), 4),
            "op_recall_drop_pp": round((tp_b - tp_a) / max(1, total_gt) * 100, 2),
            "op_precision_before": round(tp_b / max(1, tp_b + fp_b), 4),
            "op_precision_after": round(tp_a / max(1, tp_a + fp_a), 4),
            "coffee_tp_retention_pct": round(cof_a / max(1, cof_b) * 100, 2),
            "coffee_tp_before": int(cof_b),
        }
    return out


def _load_gt_json(name: str) -> dict:
    return json.loads((DEFAULT_DATA_ROOT / name).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--fit-eval", action="store_true")
    ap.add_argument("--cues", default="", help="comma list of adopted cues for the v2 fit")
    args = ap.parse_args()
    cache = load_pickle(args.out / "det_cache.pkl")
    if "wsl_test" in cache:
        raise PermissionError("wsl_v2 test must never be in the cache")
    if args.features:
        rows = build_features(cache)
        save_pickle(rows, args.out / "features.pkl")
        print("rows", len(rows))
        return 0
    rows = load_pickle(args.out / "features.pkl")
    if args.analyse:
        res = analyse_cues(rows)
        (args.out / "cue_auroc.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0
    if args.fit_eval:
        cues = tuple(c for c in args.cues.split(",") if c)
        report: dict[str, Any] = {"adopted_cues": list(cues)}
        variants: dict[str, dict[str, Any]] = {"v1_shipped": v1_params()}
        variants["v1_refit_same_data"] = fit_params(rows, ())
        variants["v2_flatness"] = fit_params(rows, cues)
        report["params"] = variants
        report["dev_fppi"] = {"no_guard": dev_fppi(rows, cache, None)}
        report["val"] = {"no_guard": val_metrics(rows, cache, None)}
        for name, p in variants.items():
            g = LeafnessGuard(guard_cfg_from(p))
            report["dev_fppi"][name] = dev_fppi(rows, cache, g)
            report["val"][name] = val_metrics(rows, cache, g)
        (args.out / "fit_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["params"], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
