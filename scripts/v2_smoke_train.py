#!/usr/bin/env python
"""One-epoch GPU smoke runs for the I2 / I3 / I4 recipes (speed and memory only, not accuracy).

Weights are randomly initialised (no download), data comes from the derived train splits and is
preloaded into RAM at the training resolution, so the numbers are GPU step time, not disk time.
Writes one JSON per run under OUT/_smoke/. Example:
  python scripts/v2_smoke_train.py i2 --model mobilenetv3_small_100 --imgsz 224 --batch 64
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

OUT = Path(
    os.environ.get(
        "TRAIN_SETS_OUT", str(Path(__file__).resolve().parents[2] / "datasets_v2" / "derived")
    )
)
DISEASES = ["healthy", "rust", "leaf_miner", "cercospora", "phoma", "red_spider_mite"]


def read_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def preload(paths: list[Path], size: int, *, mask: bool = False) -> np.ndarray:
    out = np.zeros((len(paths), size, size, 3) if not mask else (len(paths), size, size), np.uint8)
    for i, p in enumerate(paths):
        im = Image.open(p)
        im = im.convert("RGB") if not mask else im
        out[i] = np.asarray(im.resize((size, size), Image.NEAREST if mask else Image.BILINEAR))
    return out


CACHE = Path(os.environ.get("SMOKE_CACHE", str(Path.home() / "leafbot-run" / "smoke_cache")))


def load_task(task: str, imgsz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (images uint8 NHWC, targets, loss-mask or None); cached on the local disk."""
    f = CACHE / f"{task}_{imgsz}.npz"
    if f.exists():
        z = np.load(f)
        return z["x"], z["y"], (z["m"] if "m" in z else None)
    x, y, m = _load_task(task, imgsz)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, y=y, **({"m": m} if m is not None else {}))
    return x, y, m


def _load_task(task: str, imgsz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if task == "i2":
        d = OUT / "i2_species"
        rows = [r for r in read_rows(d / "manifest.csv") if r["split"] == "train"]
        x = preload([d / r["path"] for r in rows], imgsz)
        y = np.array([1 if r["label"] == "coffee" else 0 for r in rows], np.float32)
        return x, y, None
    if task == "i4":
        d = OUT / "i4_disease"
        rows = [r for r in read_rows(d / "manifest.csv") if r["split"] == "train"]
        cols = [k[2:] for k in rows[0] if k.startswith("y_")]
        x = preload([d / r["path"] for r in rows], imgsz)
        y = np.array([[float(r[f"y_{c}"]) for c in cols] for r in rows], np.float32)
        m = np.array([[float(r[f"m_{c}"]) for c in cols] for r in rows], np.float32)
        return x, y, m
    d = OUT / "i3_leafmask"
    rows = [r for r in read_rows(d / "manifest.csv") if r["split"] == "train"]
    x = preload([d / r["path"] for r in rows], imgsz)
    masks = preload([d / r["mask_path"] for r in rows], imgsz, mask=True)
    boxes = np.zeros((len(rows), imgsz, imgsz), np.uint8)
    for i, r in enumerate(rows):
        x0, y0, x1, y1 = json.loads(r["box_jittered"])
        sx, sy = imgsz / int(r["w"]), imgsz / int(r["h"])
        boxes[i, int(y0 * sy) : int(np.ceil(y1 * sy)), int(x0 * sx) : int(np.ceil(x1 * sx))] = 1
    x4 = np.concatenate([x, boxes[..., None] * 255], axis=-1)
    return x4, (masks > 0).astype(np.float32), None


def build_model(task: str, name: str, n_out: int) -> torch.nn.Module:
    if task == "i3":
        import segmentation_models_pytorch as smp

        return smp.Unet(name, encoder_weights=None, in_channels=4, classes=1)
    import timm

    return timm.create_model(name, pretrained=False, num_classes=n_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["i2", "i3", "i4"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    t_load = time.time()
    x, y, m = load_task(args.task, args.imgsz)
    load_s = time.time() - t_load
    n = len(x)
    n_out = 1 if args.task == "i2" else (y.shape[1] if args.task == "i4" else 1)
    dev = torch.device("cuda")
    model = build_model(args.task, args.model, n_out).to(dev).to(memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    mean = (
        torch.tensor([0.485, 0.456, 0.406, 0.0][: x.shape[-1]], device=dev).view(1, -1, 1, 1) * 255
    )
    std = (
        torch.tensor([0.229, 0.224, 0.225, 1.0][: x.shape[-1]], device=dev).view(1, -1, 1, 1) * 255
    )
    torch.cuda.reset_peak_memory_stats()
    perm = np.random.permutation(n)
    steps = n // args.batch
    losses: list[float] = []
    step_times: list[float] = []
    model.train()
    torch.cuda.synchronize()
    t_epoch = time.time()
    for s in range(steps):
        idx = perm[s * args.batch : (s + 1) * args.batch]
        t0 = time.time()
        xb = torch.from_numpy(x[idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
        if np.random.rand() < 0.5:
            xb = xb.flip(3)
            flip = True
        else:
            flip = False
        xb = ((xb - mean) / std).contiguous(memory_format=torch.channels_last)
        yb = torch.from_numpy(y[idx]).to(dev)
        if args.task == "i3" and flip:
            yb = yb.flip(2)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(xb)
            if args.task == "i2":
                loss = F.binary_cross_entropy_with_logits(out.squeeze(1).float(), yb)
            elif args.task == "i4":
                mb = torch.from_numpy(m[idx]).to(dev)
                raw = F.binary_cross_entropy_with_logits(out.float(), yb, reduction="none")
                loss = (raw * mb).sum() / mb.sum().clamp(min=1)
            else:
                logit = out.squeeze(1).float()
                bce = F.binary_cross_entropy_with_logits(logit, yb)
                p = torch.sigmoid(logit)
                dice = 1 - (2 * (p * yb).sum((1, 2)) + 1) / (p.sum((1, 2)) + yb.sum((1, 2)) + 1)
                loss = bce + dice.mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        step_times.append(time.time() - t0)
        losses.append(float(loss))
    epoch_s = time.time() - t_epoch
    warm = step_times[3:] if len(step_times) > 6 else step_times
    res = {
        "task": args.task,
        "model": args.model,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "train_images": n,
        "steps": steps,
        "params_m": round(params / 1e6, 2),
        "preload_seconds": round(load_s, 1),
        "epoch_seconds": round(epoch_s, 1),
        "mean_step_ms_after_warmup": round(1000 * float(np.mean(warm)), 1),
        "iterations_per_second": round(1.0 / float(np.mean(warm)), 2),
        "images_per_second": round(args.batch / float(np.mean(warm)), 1),
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 0),
        "loss_first5_mean": round(float(np.mean(losses[:5])), 4),
        "loss_last5_mean": round(float(np.mean(losses[-5:])), 4),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "amp": "fp16",
        "pretrained": False,
        "seed": 42,
    }
    out_dir = OUT / "_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.task}_{args.model}_{args.imgsz}_b{args.batch}{args.tag}.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
