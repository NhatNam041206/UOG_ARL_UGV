#!/usr/bin/env python
"""I4 multi-label disease training (+ severity table from BRACOL masks) / one-shot test eval.

python scripts/v2_train_i4.py train --run-id r1
python scripts/v2_train_i4.py test  --run-id r1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import v2_train_common as C  # noqa: E402
from v2_train_sets import OUT, read_csv  # noqa: E402

D = OUT / "i4_disease"
SIZE_STORE = 256


def load_split(
    split: str,
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rows = [r for r in read_csv(D / "manifest.csv") if r["split"] == split]
    classes = [k[2:] for k in rows[0] if k.startswith("y_")]
    imgs = C.cached_square_images([D / r["path"] for r in rows], SIZE_STORE, f"i4_{split}")
    y = np.array([[float(r[f"y_{c}"]) for c in classes] for r in rows], np.float32)
    m = np.array([[float(r[f"m_{c}"]) for c in classes] for r in rows], np.float32)
    return rows, imgs, y, m, classes


def class_metrics(
    y: np.ndarray, m: np.ndarray, p: np.ndarray, classes: list[str], thr: dict[str, float] | None
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for j, c in enumerate(classes):
        k = m[:, j] > 0
        yy, pp = y[k, j], p[k, j]
        ap = float(average_precision_score(yy, pp)) if yy.sum() > 0 else float("nan")
        if thr is None:
            cands = np.unique(np.round(pp, 3))
            f1s = [_f1(yy, pp >= t) for t in cands]
            t = float(cands[int(np.argmax(f1s))])
        else:
            t = thr[c]
        out[c] = {
            "ap": ap,
            "f1": _f1(yy, pp >= t),
            "threshold": t,
            "n_eval": int(k.sum()),
            "n_pos": int(yy.sum()),
        }
    out["macro_ap"] = float(np.nanmean([out[c]["ap"] for c in classes]))
    out["macro_f1"] = float(np.mean([out[c]["f1"] for c in classes]))
    return out


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    fn = float((~pred & (y == 1)).sum())
    return 2 * tp / max(1.0, 2 * tp + fp + fn)


def macro_metric_on_sample(
    y: np.ndarray,
    m: np.ndarray,
    p: np.ndarray,
    classes: list[str],
    thr: dict[str, float],
    sample_idx: np.ndarray,
    fn: Any,
) -> float:
    """Compute macro-averaged class metric on an image resample `sample_idx`.

    Jointly resamples images across all classes so `sample_idx = np.arange(len(y))` reproduces
    the exact unresampled point estimate of `class_metrics`, and bootstrap draws preserve
    cross-class co-occurrence on each image. Raises ValueError if a class has zero positives
    in the draw so `bootstrap_ci` skips degenerate resamples.
    """
    ys, ms, ps = y[sample_idx], m[sample_idx], p[sample_idx]
    vals = []
    for j, c in enumerate(classes):
        k = ms[:, j] > 0
        if not np.any(k) or float(ys[k, j].sum()) == 0.0:
            raise ValueError(f"resample has no positives for class {c}")
        vals.append(float(fn(ys[k, j], ps[k, j], thr[c])))
    return float(np.mean(vals))


def severity_table(fit_cuts: list[float] | None) -> dict[str, Any]:
    """Native BRACOL grade (0-4) versus lesion percent from the symptom masks (no 0-5 mapping)."""
    rows = read_csv(D / "severity_masks.csv")
    by: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sp in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == sp]
        by[sp] = (
            np.array([float(r["lesion_pct"]) for r in rs]),
            np.array([int(r["severity_native"]) for r in rs]),
        )
    cuts = fit_cuts
    if cuts is None:
        x, g = by["train"]
        cuts = [0.01, 3.0, 8.0, 14.0]
        cand = np.unique(np.round(x, 2))
        for _ in range(5):
            for i in range(4):
                best, bv = -1.0, cuts[i]
                for v in cand:
                    t = list(cuts)
                    t[i] = float(v)
                    if sorted(t) != t:
                        continue
                    acc = float((np.searchsorted(t, x, side="right") == g).mean())
                    if acc > best:
                        best, bv = acc, float(v)
                cuts[i] = bv
    out: dict[str, Any] = {"cut_points_pct_fit_on_train": cuts}
    for sp, (x, g) in by.items():
        pred = np.searchsorted(cuts, x, side="right")
        out[sp] = {
            "n": int(len(x)),
            "grade_acc": float((pred == g).mean()),
            "grade_mae": float(np.abs(pred - g).mean()),
            "qwk": float(cohen_kappa_score(g, pred, weights="quadratic")),
            "spearman_pct_vs_grade": float(spearmanr(x, g).statistic),
        }
    return out


def cmd_train(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i4" / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = (run_dir / "train.log").open("w")
    dev = torch.device("cuda")
    tr_rows, tr_img, y_tr, m_tr, classes = load_split("train")
    va_rows, va_img, y_va, m_va, _ = load_split("val")
    pos = (y_tr * m_tr).sum(0)
    neg = ((1 - y_tr) * m_tr).sum(0)
    pos_weight = torch.tensor(
        np.clip(neg / np.maximum(pos, 1), 1.0, 10.0), dtype=torch.float32, device=dev
    )
    ds = C.ClsDataset(tr_img, y_tr, m_tr, out_size=a.imgsz, train=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=a.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True
    )
    model = timm.create_model(a.model, pretrained=True, num_classes=len(classes))
    hub = C.pretrained_hub_info(model)
    cfg = {
        "task": "i4",
        "model": a.model,
        "imgsz": a.imgsz,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "wd": a.wd,
        "seed": 42,
        "classes": classes,
        "pos_weight": pos_weight.tolist(),
        "pretrained": hub,
        "loss": "masked BCEWithLogits with pos_weight (train, clipped 1..10)",
        "torch": torch.__version__,
        "timm": timm.__version__,
        "train_images": len(tr_rows),
        "val_images": len(va_rows),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    C.log_line(logf, json.dumps(cfg))
    model = model.to(dev).to(memory_format=torch.channels_last)
    va_ds = C.ClsDataset(va_img, y_va, m_va, out_size=a.imgsz, train=False)

    def eval_fn(mod: torch.nn.Module) -> tuple[float, dict[str, Any]]:
        p = 1 / (1 + np.exp(-C.predict(mod, va_ds, dev)))
        cm = class_metrics(y_va, m_va, p, classes, None)
        return cm["macro_ap"], {"macro_ap": cm["macro_ap"], "macro_f1": cm["macro_f1"]}

    def loss_fn(out: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        raw = torch.nn.functional.binary_cross_entropy_with_logits(
            out, y, pos_weight=pos_weight, reduction="none"
        )
        return (raw * m).sum() / m.sum().clamp(min=1)

    t0 = time.time()
    best = C.fit(
        model, loader, loss_fn, eval_fn, epochs=a.epochs, lr=a.lr, wd=a.wd, device=dev, logf=logf
    )
    model.load_state_dict(best["state"])
    torch.save(best["state"], run_dir / "best.pt")
    p = 1 / (1 + np.exp(-C.predict(model, va_ds, dev)))
    np.save(run_dir / "val_probs.npy", p)
    cm = class_metrics(y_va, m_va, p, classes, None)
    thr = {c: cm[c]["threshold"] for c in classes}
    xs = torch.stack([va_ds[i][0] for i in range(32)])
    C.export_onnx(model, xs[:1], run_dir / "model.onnx")
    export = C.onnx_parity_and_latency(model, run_dir / "model.onnx", xs)
    metrics = {
        "best_epoch": best["epoch"],
        "selection": "val macro AP",
        "threshold_rule": "per-class max F1 on val (annotated items only)",
        "val": cm,
        "thresholds": thr,
        "severity": severity_table(None),
        "history": best["history"],
        "export": export,
        "train_seconds": time.time() - t0,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sums = C.finalize_run(run_dir, {}, ["best.pt", "model.onnx", "config.json", "metrics.json"])
    C.log_line(
        logf,
        json.dumps({"val": cm, "severity": metrics["severity"], "export": export, "sha256": sums}),
    )


def cmd_test(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i4" / a.run_id
    lock = run_dir / "TEST_EVAL_LOCK.json"
    if lock.exists():
        raise SystemExit("test split already evaluated for this run")
    cfg = json.loads((run_dir / "config.json").read_text())
    met = json.loads((run_dir / "metrics.json").read_text())
    thr = met["thresholds"]
    lock.write_text(
        json.dumps(
            {
                "utc": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "thresholds": thr,
                "weights_sha256": json.loads((run_dir / "sha256.json").read_text())["best.pt"],
            }
        )
    )
    rows, img, y, m, classes = load_split("test")
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    dev = torch.device("cuda")
    model = model.to(dev).to(memory_format=torch.channels_last)
    ds = C.ClsDataset(img, y, m, out_size=cfg["imgsz"], train=False)
    p = 1 / (1 + np.exp(-C.predict(model, ds, dev)))
    np.save(run_dir / "test_probs.npy", p)
    cm = class_metrics(y, m, p, classes, thr)
    cis: dict[str, Any] = {}
    for j, c in enumerate(classes):
        k = np.nonzero(m[:, j] > 0)[0]
        cis[f"{c}.f1"] = C.bootstrap_ci(
            lambda s, j=j, k=k: _f1(y[k][s, j], p[k][s, j] >= thr[classes[j]]), len(k)
        )
        cis[f"{c}.ap"] = C.bootstrap_ci(
            lambda s, j=j, k=k: average_precision_score(y[k][s, j], p[k][s, j]), len(k)
        )

    cis["macro_f1"] = C.bootstrap_ci(
        lambda s: macro_metric_on_sample(
            y, m, p, classes, thr, s, lambda yy, pp, t: _f1(yy, pp >= t)
        ),
        len(rows),
        reps=1000,
    )
    cis["macro_ap"] = C.bootstrap_ci(
        lambda s: macro_metric_on_sample(
            y, m, p, classes, thr, s, lambda yy, pp, _t: average_precision_score(yy, pp)
        ),
        len(rows),
        reps=1000,
    )
    out = {
        "test": cm,
        "severity": severity_table(met["severity"]["cut_points_pct_fit_on_train"]),
        "bootstrap_95ci_(point,low,high)": cis,
        "bootstrap": (
            "per-class: 1000 resamples of annotated test images, seed 42; "
            "macro: 1000 joint image resamples, seed 42"
        ),
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["train", "test"])
    ap.add_argument("--model", default="convnext_atto")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    a = ap.parse_args()
    cmd_train(a) if a.phase == "train" else cmd_test(a)


if __name__ == "__main__":
    main()
