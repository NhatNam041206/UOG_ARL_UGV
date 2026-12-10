#!/usr/bin/env python
"""I3 box-prompted leaf mask training (smp U-Net, RGB + box channel) / one-shot test eval.

  python scripts/v2_train_i3.py train --run-id r1
  python scripts/v2_train_i3.py test  --run-id r1
GrabCut baseline uses the in-repo `leafbot.segmenters.grabcut` implementation directly.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import v2_train_common as C  # noqa: E402
from v2_train_sets import OUT, read_csv  # noqa: E402

from leafbot.segmenters.grabcut import GrabCutSegmenter, GrabCutSegmenterConfig  # noqa: E402

D = OUT / "i3_leafmask"
S = 256
GRABCUT = Path(inspect.getfile(GrabCutSegmenter)).resolve()


def jitter_box(box: np.ndarray, rng: np.random.Generator, frac: float = 0.08) -> np.ndarray:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    j = rng.uniform(-frac, frac, size=4)
    nb = np.array([x0 + j[0] * w, y0 + j[1] * h, x1 + j[2] * w, y1 + j[3] * h])
    nb = np.clip(nb, 0, S)
    return nb if nb[2] - nb[0] > 4 and nb[3] - nb[1] > 4 else box


def box_channel(box: np.ndarray) -> np.ndarray:
    ch = np.zeros((S, S), np.float32)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    ch[max(0, y0) : min(S, y1), max(0, x0) : min(S, x1)] = 1.0
    return ch


class SegDataset(torch.utils.data.Dataset):  # type: ignore[type-arg]
    """Square-stretched image + mask + box; train adds flips/transpose (box follows) and jitter."""

    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray,
        boxes_gt: np.ndarray,
        boxes_eval: np.ndarray,
        *,
        train: bool,
        seed: int = 42,
    ) -> None:
        self.images, self.masks = images, masks
        self.boxes_gt, self.boxes_eval = boxes_gt, boxes_eval
        self.train, self.seed, self.epoch = train, seed, 0

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = np.asarray(self.images[i])
        mask = (np.asarray(self.masks[i]) > 0).astype(np.float32)
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            box = jitter_box(self.boxes_gt[i].astype(np.float64), rng)
            img = C.color_jitter(img, rng)
            if rng.random() < 0.5:  # horizontal flip
                img, mask = img[:, ::-1], mask[:, ::-1]
                box = np.array([S - box[2], box[1], S - box[0], box[3]])
            if rng.random() < 0.5:  # vertical flip
                img, mask = img[::-1], mask[::-1]
                box = np.array([box[0], S - box[3], box[2], S - box[1]])
            if rng.random() < 0.5:  # transpose
                img, mask = img.transpose(1, 0, 2), mask.T
                box = np.array([box[1], box[0], box[3], box[2]])
        else:
            box = self.boxes_eval[i]
        x = C.to_tensor(np.ascontiguousarray(img))
        x = torch.cat([x, torch.from_numpy(box_channel(box))[None]], 0)
        return x, torch.from_numpy(np.ascontiguousarray(mask))[None]


def load_split(split: str) -> dict[str, Any]:
    rows = [r for r in read_csv(D / "manifest.csv") if r["split"] == split]
    imgs = C.cached_square_images([D / r["path"] for r in rows], S, f"i3img_{split}")
    msks = C.cached_square_images(
        [D / r["mask_path"] for r in rows], S, f"i3msk_{split}", is_mask=True
    )

    def scaled(key: str) -> np.ndarray:
        b = np.array([json.loads(r[key]) for r in rows], np.float64)
        w = np.array([int(r["w"]) for r in rows], np.float64)
        h = np.array([int(r["h"]) for r in rows], np.float64)
        return b * np.stack([S / w, S / h, S / w, S / h], 1)

    return {
        "rows": rows,
        "imgs": imgs,
        "msks": msks,
        "gt": scaled("box_gt"),
        "jit": scaled("box_jittered"),
    }


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def full_masks(rows: list[dict[str, str]]) -> list[np.ndarray]:
    return [cv2.imread(str(D / r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0 for r in rows]


def unet_ious(probs: np.ndarray, rows: list[dict[str, str]], gts: list[np.ndarray]) -> np.ndarray:
    out = []
    for p, r, g in zip(probs, rows, gts, strict=True):
        pm = cv2.resize(p[0], (int(r["w"]), int(r["h"])), interpolation=cv2.INTER_LINEAR) > 0.5
        out.append(iou(pm, g))
    return np.array(out)


def load_grabcut() -> GrabCutSegmenter:
    """Instantiate the in-repo GrabCut baseline segmenter."""
    return GrabCutSegmenter(GrabCutSegmenterConfig())


def grabcut_ious(rows: list[dict[str, str]], gts: list[np.ndarray]) -> tuple[np.ndarray, float]:
    seg = load_grabcut()
    out, t0 = [], time.perf_counter()
    for r, g in zip(rows, gts, strict=True):
        frame = cv2.imread(str(D / r["path"]))
        box = tuple(float(v) for v in json.loads(r["box_jittered"]))
        out.append(iou(seg.segment(frame, [box])[0].mask, g))
    return np.array(out), (time.perf_counter() - t0) / max(1, len(rows)) * 1000


def per_source(rows: list[dict[str, str]], v: np.ndarray) -> dict[str, float]:
    return {
        s: float(v[[r["source"] == s for r in rows]].mean())
        for s in sorted({r["source"] for r in rows})
    }


def build_model(pretrained: bool) -> tuple[torch.nn.Module, dict[str, str]]:
    import segmentation_models_pytorch as smp

    info = {"encoder": "resnet18", "weights": "none"}
    if pretrained:
        try:
            m = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=4, classes=1)
            hub = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
            files = sorted(hub.glob("resnet18*"))
            info = {
                "encoder": "resnet18",
                "weights": "imagenet (smp / torchvision url)",
                "file": files[-1].name if files else "",
                "sha256": C.sha256_file(files[-1]) if files else "",
            }
            return m, info
        except Exception as exc:  # noqa: BLE001
            info["note"] = f"pretrained load failed: {type(exc).__name__}: {str(exc)[:120]}"
    return smp.Unet("resnet18", encoder_weights=None, in_channels=4, classes=1), info


def cmd_train(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i3" / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = (run_dir / "train.log").open("w")
    dev = torch.device("cuda")
    tr, va = load_split("train"), load_split("val")
    va_gt = full_masks(va["rows"])
    model, winfo = build_model(True)
    cfg = {
        "task": "i3",
        "arch": "smp.Unet(resnet18), 4 input channels (RGB + box)",
        "imgsz": S,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "wd": a.wd,
        "seed": 42,
        "loss": "BCE + soft Dice",
        "weights": winfo,
        "box_jitter_train": "uniform +-8% per side",
        "grabcut_file": str(GRABCUT.name),
        "grabcut_sha256": C.sha256_file(GRABCUT),
        "grabcut_main_commit": "cad5836 (git log -1 of leafbot-vision at run time)",
        "train_items": len(tr["rows"]),
        "val_items": len(va["rows"]),
        "train_kinds": {
            k: sum(r["mask_kind"] == k for r in tr["rows"])
            for k in {r["mask_kind"] for r in tr["rows"]}
        },
        "torch": torch.__version__,
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    C.log_line(logf, json.dumps(cfg))
    model = model.to(dev).to(memory_format=torch.channels_last)
    ds = SegDataset(tr["imgs"], tr["msks"], tr["gt"], tr["jit"], train=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=a.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True
    )
    va_ds = SegDataset(va["imgs"], va["msks"], va["gt"], va["jit"], train=False)

    def eval_fn(m: torch.nn.Module) -> tuple[float, dict[str, Any]]:
        p = 1 / (1 + np.exp(-C.predict(m, va_ds, dev, bs=32)))
        v = unet_ious(p, va["rows"], va_gt)
        return float(v.mean()), {"miou_real": float(v.mean())}

    def loss_fn(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
        p = torch.sigmoid(out)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        return bce + dice.mean()

    t0 = time.time()
    best = C.fit(
        model, loader, loss_fn, eval_fn, epochs=a.epochs, lr=a.lr, wd=a.wd, device=dev, logf=logf
    )
    model.load_state_dict(best["state"])
    torch.save(best["state"], run_dir / "best.pt")
    p = 1 / (1 + np.exp(-C.predict(model, va_ds, dev, bs=32)))
    v = unet_ious(p, va["rows"], va_gt)
    gv, gms = grabcut_ious(va["rows"], va_gt)
    xs = torch.stack([va_ds[i][0] for i in range(32)])
    C.export_onnx(model, xs[:1], run_dir / "model.onnx")
    export = C.onnx_parity_and_latency(model, run_dir / "model.onnx", xs)
    metrics = {
        "best_epoch": best["epoch"],
        "selection": "val mean IoU (real masks only)",
        "val": {
            "unet_miou": float(v.mean()),
            "unet_median_iou": float(np.median(v)),
            "unet_per_source": per_source(va["rows"], v),
            "grabcut_miou": float(gv.mean()),
            "grabcut_median_iou": float(np.median(gv)),
            "grabcut_per_source": per_source(va["rows"], gv),
            "grabcut_ms_per_image": gms,
            "n": len(v),
            "iou_definition": "foreground IoU at stored image resolution, mean over images",
        },
        "history": best["history"],
        "export": export,
        "train_seconds": time.time() - t0,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sums = C.finalize_run(run_dir, {}, ["best.pt", "model.onnx", "config.json", "metrics.json"])
    C.log_line(logf, json.dumps({"val": metrics["val"], "export": export, "sha256": sums}))


def cmd_test(a: argparse.Namespace) -> None:
    run_dir = C.RUNS / "i3" / a.run_id
    lock = run_dir / "TEST_EVAL_LOCK.json"
    if lock.exists():
        raise SystemExit("test split already evaluated for this run")
    lock.write_text(
        json.dumps(
            {
                "utc": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "weights_sha256": json.loads((run_dir / "sha256.json").read_text())["best.pt"],
            }
        )
    )
    te = load_split("test")
    gts = full_masks(te["rows"])
    model, _ = build_model(False)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    dev = torch.device("cuda")
    model = model.to(dev).to(memory_format=torch.channels_last)
    ds = SegDataset(te["imgs"], te["msks"], te["gt"], te["jit"], train=False)
    p = 1 / (1 + np.exp(-C.predict(model, ds, dev, bs=32)))
    v = unet_ious(p, te["rows"], gts)
    gv, gms = grabcut_ious(te["rows"], gts)
    ci_u = C.bootstrap_ci(lambda s: v[s].mean(), len(v))
    ci_g = C.bootstrap_ci(lambda s: gv[s].mean(), len(v))
    diff = C.bootstrap_ci(lambda s: (v[s] - gv[s]).mean(), len(v))
    out = {
        "test": {
            "n": len(v),
            "unet_miou_ci": ci_u,
            "grabcut_miou_ci": ci_g,
            "unet_minus_grabcut_ci": diff,
            "unet_per_source": per_source(te["rows"], v),
            "grabcut_per_source": per_source(te["rows"], gv),
            "grabcut_ms_per_image": gms,
        },
        "bootstrap": "1000 resamples of images, seed 42; ci = (point, low, high)",
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["train", "test"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    a = ap.parse_args()
    cmd_train(a) if a.phase == "train" else cmd_test(a)


if __name__ == "__main__":
    main()
