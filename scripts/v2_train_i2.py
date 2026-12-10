#!/usr/bin/env python
"""I2 coffee vs other training / one-shot test evaluation.

python scripts/v2_train_i2.py train --model mobilenetv4_conv_small --run-id r1
python scripts/v2_train_i2.py test  --run-id r1        # opens the locked test split ONCE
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
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import v2_train_common as C  # noqa: E402
from v2_train_sets import OUT, read_csv  # noqa: E402
from v2_train_sets_build import pseudo_otsu  # noqa: E402

D = OUT / "i2_species"
SIZE_STORE = 256


def load_split(split: str) -> tuple[list[dict[str, str]], np.ndarray]:
    rows = [r for r in read_csv(D / "manifest.csv") if r["split"] == split]
    imgs = C.cached_square_images([D / r["path"] for r in rows], SIZE_STORE, f"i2_{split}")
    return rows, imgs


def train_masks(rows: list[dict[str, str]], imgs: np.ndarray) -> dict[int, np.ndarray]:
    """Foreground masks for plain-border train images: i3 mask when it exists, else Otsu."""
    i3 = {r["uid"]: r for r in read_csv(OUT / "i3_leafmask" / "manifest.csv")}
    from PIL import Image

    masks: dict[int, np.ndarray] = {}
    src = {"i3_mask": 0, "otsu": 0, "none": 0}
    for i, r in enumerate(rows):
        if r["plain_border"] != "1":
            continue
        if r["uid"] in i3 and i3[r["uid"]]["split"] == "train":
            m = Image.open(OUT / "i3_leafmask" / i3[r["uid"]]["mask_path"])
            masks[i] = (np.asarray(m.resize((SIZE_STORE, SIZE_STORE), Image.NEAREST)) > 0).astype(
                np.uint8
            )
            src["i3_mask"] += 1
        else:
            m2 = pseudo_otsu(np.asarray(imgs[i]))
            if m2 is None or not 0.03 < m2.mean() < 0.97:
                src["none"] += 1
                continue
            masks[i] = m2.astype(np.uint8)
            src["otsu"] += 1
    print("background-replacement masks:", src, "of", sum(r["plain_border"] == "1" for r in rows))
    return masks


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = p >= thr
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    fn = float((~pred & (y == 1)).sum())
    tn = float((~pred & (y == 0)).sum())
    rec = tp / max(1.0, tp + fn)
    prec = tp / max(1.0, tp + fp)
    spec = tn / max(1.0, tn + fp)
    return {
        "acc": (tp + tn) / len(y),
        "bal_acc": (rec + spec) / 2,
        "f1": 2 * prec * rec / max(1e-9, prec + rec),
        "precision": prec,
        "recall": rec,
        "specificity": spec,
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    cands = np.unique(np.round(p, 4))
    scores = [metrics_at(y, p, t)["bal_acc"] for t in cands]
    return float(cands[int(np.argmax(scores))])


def report(
    rows: list[dict[str, str]], p: np.ndarray, thr: float, field_uids: set[str]
) -> dict[str, Any]:
    y = np.array([1 if r["label"] == "coffee" else 0 for r in rows])
    out: dict[str, Any] = {"threshold": thr, "n": len(y)}
    out["overall"] = {
        **metrics_at(y, p, thr),
        "auroc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
    }
    fm = np.array([r["uid"] in field_uids for r in rows])
    out["field_only"] = {
        "n": int(fm.sum()),
        **metrics_at(y[fm], p[fm], thr),
        "auroc": float(roc_auc_score(y[fm], p[fm])),
        "ap": float(average_precision_score(y[fm], p[fm])),
    }
    out["per_source_acc"] = {
        s: float(
            (
                (p[[r["source"] == s for r in rows]] >= thr) == y[[r["source"] == s for r in rows]]
            ).mean()
        )
        for s in sorted({r["source"] for r in rows})
    }
    pb = np.array([r["plain_border"] == "1" for r in rows])
    out["plain_border_acc"] = {
        "plain": float(((p[pb] >= thr) == y[pb]).mean()),
        "not_plain": float(((p[~pb] >= thr) == y[~pb]).mean()),
    }
    return out


def cmd_train(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i2" / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = (run_dir / "train.log").open("w")
    dev = torch.device("cuda")
    tr_rows, tr_img = load_split("train")
    va_rows, va_img = load_split("val")
    field_val = {r["uid"] for r in read_csv(D / "eval_field_only.csv") if r["split"] == "val"}
    masks = train_masks(tr_rows, tr_img)
    rng = np.random.default_rng(42)
    nonplain = np.array([i for i, r in enumerate(tr_rows) if r["plain_border"] != "1"])
    bank = C.make_bank(np.asarray(tr_img)[nonplain[rng.permutation(len(nonplain))[:600]]], 400, rng)
    y_tr = np.array([1.0 if r["label"] == "coffee" else 0.0 for r in tr_rows], np.float32)
    y_va = np.array([1 if r["label"] == "coffee" else 0 for r in va_rows])
    ds = C.ClsDataset(tr_img, y_tr, None, out_size=a.imgsz, train=True, masks=masks, bank=bank)
    w = torch.tensor([float(r["sample_weight_train"]) for r in tr_rows], dtype=torch.double)
    sampler = torch.utils.data.WeightedRandomSampler(
        w, num_samples=len(tr_rows), replacement=True, generator=torch.Generator().manual_seed(42)
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=a.batch, sampler=sampler, num_workers=4, drop_last=True, pin_memory=True
    )
    model = timm.create_model(a.model, pretrained=True, num_classes=1)
    hub = C.pretrained_hub_info(model)
    log_cfg = {
        "task": "i2",
        "model": a.model,
        "imgsz": a.imgsz,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "wd": a.wd,
        "seed": 42,
        "sampler": "WeightedRandomSampler(sample_weight_train)",
        "bg_replace_prob": ds.bg_prob,
        "pretrained": hub,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "train_images": len(tr_rows),
        "val_images": len(va_rows),
    }
    (run_dir / "config.json").write_text(json.dumps(log_cfg, indent=2))
    C.log_line(logf, json.dumps(log_cfg))
    model = model.to(dev).to(memory_format=torch.channels_last)
    va_ds = C.ClsDataset(va_img, y_va.astype(np.float32), None, out_size=a.imgsz, train=False)

    def eval_fn(m: torch.nn.Module) -> tuple[float, dict[str, Any]]:
        p = 1 / (1 + np.exp(-C.predict(m, va_ds, dev)[:, 0]))
        auc = float(roc_auc_score(y_va, p))
        return auc, {"auroc": auc, "acc@0.5": float(((p >= 0.5) == y_va).mean())}

    def loss_fn(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.binary_cross_entropy_with_logits(
            out[:, 0], y[:, 0] * 0.95 + 0.025
        )

    t0 = time.time()
    best = C.fit(
        model, loader, loss_fn, eval_fn, epochs=a.epochs, lr=a.lr, wd=a.wd, device=dev, logf=logf
    )
    model.load_state_dict(best["state"])
    torch.save(best["state"], run_dir / "best.pt")
    p = 1 / (1 + np.exp(-C.predict(model, va_ds, dev)[:, 0]))
    thr = best_threshold(y_va, p)
    val_rep = report(va_rows, p, thr, field_val)
    np.save(run_dir / "val_probs.npy", p)
    C.log_line(logf, f"best epoch {best['epoch']} val auroc {best['score']:.4f} thr {thr}")
    xs = torch.stack([va_ds[i][0] for i in range(32)])
    C.export_onnx(model, xs[:1], run_dir / "model.onnx")
    export = C.onnx_parity_and_latency(model, run_dir / "model.onnx", xs)
    metrics = {
        "best_epoch": best["epoch"],
        "selection": "val AUROC",
        "threshold_rule": "max balanced accuracy on val",
        "val": val_rep,
        "history": best["history"],
        "export": export,
        "train_seconds": time.time() - t0,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sums = C.finalize_run(run_dir, {}, ["best.pt", "model.onnx", "config.json", "metrics.json"])
    C.log_line(logf, json.dumps({"val": val_rep, "export": export, "sha256": sums}))


def cmd_test(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i2" / a.run_id
    lock = run_dir / "TEST_EVAL_LOCK.json"
    if lock.exists():
        raise SystemExit("test split already evaluated for this run")
    cfg = json.loads((run_dir / "config.json").read_text())
    met = json.loads((run_dir / "metrics.json").read_text())
    thr = met["val"]["threshold"]
    lock.write_text(
        json.dumps(
            {
                "utc": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "threshold": thr,
                "weights_sha256": json.loads((run_dir / "sha256.json").read_text())["best.pt"],
            }
        )
    )
    te_rows, te_img = load_split("test")
    field_te = {r["uid"] for r in read_csv(D / "eval_field_only.csv") if r["split"] == "test"}
    y = np.array([1 if r["label"] == "coffee" else 0 for r in te_rows])
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    dev = torch.device("cuda")
    model = model.to(dev).to(memory_format=torch.channels_last)
    ds = C.ClsDataset(te_img, y.astype(np.float32), None, out_size=cfg["imgsz"], train=False)
    p = 1 / (1 + np.exp(-C.predict(model, ds, dev)[:, 0]))
    rep = report(te_rows, p, thr, field_te)
    fm = np.array([r["uid"] in field_te for r in te_rows])
    cis: dict[str, Any] = {}
    for name, idx in (("overall", np.arange(len(y))), ("field_only", np.nonzero(fm)[0])):
        for mname, fn in (
            ("acc", lambda s, idx=idx: metrics_at(y[idx][s], p[idx][s], thr)["acc"]),
            ("f1", lambda s, idx=idx: metrics_at(y[idx][s], p[idx][s], thr)["f1"]),
            ("bal_acc", lambda s, idx=idx: metrics_at(y[idx][s], p[idx][s], thr)["bal_acc"]),
            ("auroc", lambda s, idx=idx: roc_auc_score(y[idx][s], p[idx][s])),
        ):
            cis[f"{name}.{mname}"] = C.bootstrap_ci(fn, len(idx))
    out = {
        "test": rep,
        "bootstrap_95ci_(point,low,high)": cis,
        "bootstrap": "1000 resamples of images, seed 42",
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["train", "test"])
    ap.add_argument("--model", default="mobilenetv4_conv_small")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    a = ap.parse_args()
    cmd_train(a) if a.phase == "train" else cmd_test(a)


if __name__ == "__main__":
    main()
