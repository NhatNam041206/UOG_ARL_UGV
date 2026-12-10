"""Shared helpers for the v2 training scripts (data cache, augmentation, fit loop, export)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

CACHE = Path(os.environ.get("TRAIN_CACHE", str(Path.home() / "leafbot-run" / "train_cache")))
RUNS = Path(
    os.environ.get(
        "TRAIN_RUNS", str(Path.home() / "leafbot-run" / "artifacts" / "runs" / "train_v2")
    )
)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_line(fh: Any, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


# --------------------------------------------------------------------------------------------
# image cache
# --------------------------------------------------------------------------------------------


def _load_square(args: tuple[str, int, bool]) -> np.ndarray:
    path, size, is_mask = args
    im = Image.open(path)
    if is_mask:
        return np.asarray(im.resize((size, size), Image.NEAREST), dtype=np.uint8)
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def cached_square_images(
    paths: list[Path], size: int, tag: str, *, is_mask: bool = False, workers: int = 4
) -> np.ndarray:
    """Decode every image to size x size (stretch) once; reuse a memory-mapped .npy afterwards."""
    key = hashlib.sha1("\n".join(map(str, paths)).encode()).hexdigest()[:12]
    f = CACHE / f"{tag}_{size}_{key}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    CACHE.mkdir(parents=True, exist_ok=True)
    with mp.Pool(workers) as pool:
        arrs = pool.map(_load_square, [(str(p), size, is_mask) for p in paths], chunksize=32)
    out = (
        np.stack(arrs) if arrs else np.zeros((0, size, size) + (() if is_mask else (3,)), np.uint8)
    )
    np.save(f, out)
    return np.load(f, mmap_mode="r")


# --------------------------------------------------------------------------------------------
# augmentation (numpy / cv2, deterministic given the rng)
# --------------------------------------------------------------------------------------------


def make_bank(images: np.ndarray, n: int, rng: np.random.Generator, patch: int = 96) -> np.ndarray:
    """Random square patches from (field) images, used as replacement backgrounds."""
    out = []
    size = images.shape[1]
    for _ in range(n):
        im = images[int(rng.integers(len(images)))]
        y, x = (int(rng.integers(0, size - patch + 1)) for _ in range(2))
        out.append(cv2.resize(np.asarray(im[y : y + patch, x : x + patch]), (size, size)))
    return np.stack(out)


def replace_background(
    img: np.ndarray, mask: np.ndarray, bank: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Composite the masked foreground over a random field patch, flat colour or noise."""
    h, w = img.shape[:2]
    kind = rng.random()
    if kind < 0.6 and len(bank):
        bg = bank[int(rng.integers(len(bank)))]
        if rng.random() < 0.5:
            bg = bg[:, ::-1]
    elif kind < 0.8:
        bg = np.empty((h, w, 3), np.uint8)
        bg[:] = rng.integers(20, 200, size=3, dtype=np.int64)
    else:
        noise = rng.normal(110, 40, size=(h // 8 + 1, w // 8 + 1, 3)).clip(0, 255).astype(np.uint8)
        bg = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    return (soft * img + (1.0 - soft) * bg).clip(0, 255).astype(np.uint8)


def random_resized_crop(
    img: np.ndarray, out: int, rng: np.random.Generator, scale: tuple[float, float] = (0.6, 1.0)
) -> np.ndarray:
    h, w = img.shape[:2]
    area = h * w * float(rng.uniform(*scale))
    ratio = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
    cw = int(min(w, max(8, round((area * ratio) ** 0.5))))
    ch = int(min(h, max(8, round((area / ratio) ** 0.5))))
    x = int(rng.integers(0, w - cw + 1))
    y = int(rng.integers(0, h - ch + 1))
    return cv2.resize(img[y : y + ch, x : x + cw], (out, out), interpolation=cv2.INTER_LINEAR)


def color_jitter(img: np.ndarray, rng: np.random.Generator, amount: float = 0.25) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * float(rng.uniform(1 - amount, 1 + amount))
    mean = x.mean()
    x = (x - mean) * float(rng.uniform(1 - amount, 1 + amount)) + mean
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * float(rng.uniform(1 - amount, 1 + amount)) + gray
    if rng.random() < 0.2:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    return x.clip(0, 255).astype(np.uint8)


def flip_rotate(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
    return np.ascontiguousarray(img)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class ClsDataset(torch.utils.data.Dataset):  # type: ignore[type-arg]
    """In-memory classification dataset with optional background replacement (train only)."""

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        loss_mask: np.ndarray | None,
        *,
        out_size: int,
        train: bool,
        seed: int = 42,
        masks: dict[int, np.ndarray] | None = None,
        bank: np.ndarray | None = None,
        bg_prob: float = 0.6,
    ) -> None:
        self.images, self.targets, self.loss_mask = images, targets, loss_mask
        self.out_size, self.train, self.seed = out_size, train, seed
        self.masks = masks or {}
        self.bank = bank if bank is not None else np.zeros((0,), np.uint8)
        self.bg_prob = bg_prob
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, ...]:
        img = np.asarray(self.images[i])
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            if i in self.masks and rng.random() < self.bg_prob:
                img = replace_background(img, self.masks[i], self.bank, rng)
            img = random_resized_crop(img, self.out_size, rng)
            img = flip_rotate(img, rng)
            img = color_jitter(img, rng)
        else:
            img = cv2.resize(img, (self.out_size, self.out_size), interpolation=cv2.INTER_AREA)
        out: list[torch.Tensor] = [to_tensor(img), torch.from_numpy(np.atleast_1d(self.targets[i]))]
        if self.loss_mask is not None:
            out.append(torch.from_numpy(np.atleast_1d(self.loss_mask[i])))
        return tuple(out)


# --------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------


def bootstrap_ci(
    fn: Callable[[np.ndarray], float], n: int, *, reps: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """(point, low, high): 95 percent percentile bootstrap over resampled item indices."""
    rng = np.random.default_rng(seed)
    point = float(fn(np.arange(n)))
    vals = []
    for _ in range(reps):
        try:
            vals.append(float(fn(rng.integers(0, n, size=n))))
        except ValueError:  # single-class resample: skip
            continue
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------------------------
# fit loop
# --------------------------------------------------------------------------------------------


def fit(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,  # type: ignore[type-arg]
    loss_fn: Callable[..., torch.Tensor],
    eval_fn: Callable[[torch.nn.Module], tuple[float, dict[str, Any]]],
    *,
    epochs: int,
    lr: float,
    wd: float,
    device: torch.device,
    logf: Any,
    seed: int = 42,
) -> dict[str, Any]:
    """AdamW + cosine (1 warm-up epoch), fp16 AMP; keeps the best state by eval score."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * len(loader)
    warm = len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda")
    best: dict[str, Any] = {"score": -1e9, "epoch": -1, "state": None, "metrics": {}}
    history: list[dict[str, Any]] = []
    for ep in range(epochs):
        loader.dataset.epoch = ep
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for batch in loader:
            batch = [b.to(device, non_blocking=True) for b in batch]
            x = batch[0].contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            loss = loss_fn(out.float(), *batch[1:])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(x)
            n += len(x)
        score, metrics = eval_fn(model)
        rec = {
            "epoch": ep + 1,
            "train_loss": tot / n,
            "val_score": score,
            "seconds": time.time() - t0,
            **{f"val_{k}": v for k, v in metrics.items() if isinstance(v, int | float)},
        }
        history.append(rec)
        log_line(
            logf,
            json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}),
        )
        if score > best["score"]:
            best.update(
                score=score,
                epoch=ep + 1,
                metrics=metrics,
                state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
    best["history"] = history
    return best


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    bs: int = 128,  # type: ignore[type-arg]
) -> np.ndarray:
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=2)
    outs = []
    for batch in loader:
        x = batch[0].to(device).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            outs.append(model(x).float().cpu())
    return torch.cat(outs).numpy()


# --------------------------------------------------------------------------------------------
# ONNX export, parity, CPU latency
# --------------------------------------------------------------------------------------------


def export_onnx(model: torch.nn.Module, example: torch.Tensor, path: Path) -> None:
    model = model.eval().cpu().float()
    torch.onnx.export(
        model,
        example.cpu().float(),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def onnx_parity_and_latency(
    model: torch.nn.Module, onnx_path: Path, x: torch.Tensor, *, reps: int = 50
) -> dict[str, Any]:
    """Max abs / mean abs logit difference on x, plus CPU latency at batch 1 and 8."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    model = model.eval().cpu().float()
    with torch.no_grad():
        ref = model(x.float()).numpy()
    got = np.concatenate(
        [sess.run(None, {"input": x[i : i + 8].numpy()})[0] for i in range(0, len(x), 8)]
    )
    res: dict[str, Any] = {
        "n_images": int(len(x)),
        "max_abs_diff": float(np.abs(ref - got).max()),
        "mean_abs_diff": float(np.abs(ref - got).mean()),
        "providers": sess.get_providers(),
        "cpu_count": os.cpu_count(),
        "onnxruntime": ort.__version__,
    }
    for b in (1, 8):
        xb = x[:b].numpy()
        for _ in range(5):
            sess.run(None, {"input": xb})
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            sess.run(None, {"input": xb})
            ts.append((time.perf_counter() - t) * 1000)
        res[f"latency_ms_batch{b}"] = {
            "median": float(np.median(ts)),
            "p95": float(np.percentile(ts, 95)),
            "runs": reps,
        }
    return res


def finalize_run(run_dir: Path, state: dict[str, Any], files: list[str]) -> dict[str, str]:
    """Write sha256 of the listed files to sha256.json and return it."""
    sums = {f: sha256_file(run_dir / f) for f in files if (run_dir / f).exists()}
    (run_dir / "sha256.json").write_text(json.dumps(sums, indent=2))
    return sums


def pretrained_hub_info(model: torch.nn.Module) -> dict[str, str]:
    """Repo id of the pretrained weights and sha256 of the cached weight file."""
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    repo = cfg.get("hf_hub_id", "")
    info = {"hf_hub_id": repo, "tag": str(cfg.get("tag", "")), "file": "", "sha256": ""}
    if repo:
        from huggingface_hub import hf_hub_download

        for name in ("model.safetensors", "pytorch_model.bin"):
            try:
                p = Path(hf_hub_download(repo, name))
            except Exception:  # noqa: BLE001
                continue
            info.update(file=name, sha256=sha256_file(p))
            break
    return info
