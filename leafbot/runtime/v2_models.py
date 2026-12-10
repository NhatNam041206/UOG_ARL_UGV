"""Shared ONNX Runtime helpers, preprocessing, and weights resolution for v2 L2-L4 models.

Exact preprocessing constants match `scripts/v2_train_common.py`:
- RGB uint8 input
- ImageNet mean/std scaled to 0-255 (`[0.485, 0.456, 0.406]*255`, `[0.229, 0.224, 0.225]*255`)
- Classification resize: `cv2.INTER_AREA` (`ClsDataset` val path)
- U-Net square resize: `PIL.Image.BILINEAR` (`cached_square_images`) + `cv2.INTER_LINEAR` upsample
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.runtime.backends import BackendUnavailable

V2_MODELS_DIR_ENV = "LEAFBOT_V2_MODELS_DIR"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

IMAGENET_MEAN_255 = np.array([0.485, 0.456, 0.406], dtype=np.float32) * np.float32(255.0)
IMAGENET_STD_255 = np.array([0.229, 0.224, 0.225], dtype=np.float32) * np.float32(255.0)


def resolve_v2_weights_path(
    raw_weights: str,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a v2 L2-L4 ONNX model path via `LEAFBOT_V2_MODELS_DIR` or explicit filesystem path.

    Rules:
    - Expands `$VAR` / `${VAR}` and `~`.
    - Absolute paths are returned strictly as-is (no fallback override).
    - Relative paths (e.g. `i2/model.onnx`, `i3/model.onnx`, `i4/model.onnx`) search:
      1. `$LEAFBOT_V2_MODELS_DIR/<rel>` (stripping optional leading `v2_models/`),
      2. `<cwd>/<rel>`,
      3. `<repo_root>/<rel>`,
      4. `<repo_root.parent>/weights_ext/v2_models/<rel>`.
    """
    text = str(raw_weights or "").strip()
    if not text:
        raise ValueError(
            "Explicit local ONNX 'weights' path is required (e.g. 'i2/model.onnx' with "
            f"{V2_MODELS_DIR_ENV} set)."
        )
    expanded = os.path.expandvars(text)
    p = Path(expanded).expanduser()
    if p.is_absolute():
        return p

    norm = expanded.replace("\\", "/").lstrip("./")
    sub_rel = norm[len("v2_models/") :] if norm.startswith("v2_models/") else norm
    base = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    candidates: list[Path] = []
    env_dir = os.environ.get(V2_MODELS_DIR_ENV, "").strip()
    if env_dir:
        env_base = Path(os.path.expandvars(env_dir)).expanduser()
        candidates.append(env_base / Path(*sub_rel.split("/")))
        if sub_rel != norm:
            candidates.append(env_base / p)
    candidates.append(p)
    candidates.append(base / p)
    candidates.append(base.parent / "weights_ext" / "v2_models" / Path(*sub_rel.split("/")))

    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def normalize_rgb_to_chw(img_rgb: np.ndarray) -> np.ndarray:
    """Normalize an HxWx3 RGB uint8/float image using `v2_train_common.to_tensor` math."""
    x = (img_rgb.astype(np.float32) - IMAGENET_MEAN_255) / IMAGENET_STD_255
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def preprocess_cls_bgr(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    """Preprocess a BGR crop to `(3, size, size)` float32 matching `ClsDataset(train=False)`."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return normalize_rgb_to_chw(rgb)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid matching `1 / (1 + np.exp(-x))` in float32."""
    arr = np.asarray(x, dtype=np.float32)
    clipped = np.clip(arr, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def create_cpu_onnx_session(weights_path: Path, *, num_threads: int = 4) -> Any:
    """Create a CPU-only ONNX Runtime InferenceSession from an existing local file."""
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"ONNX weights file not found at '{weights_path}'. "
            f"Set {V2_MODELS_DIR_ENV} or run `python scripts/install_v2_models.py`."
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise BackendUnavailable(
            "onnxruntime is not installed. Install inside the project venv to use v2 ONNX models."
        ) from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(weights_path.resolve()),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
