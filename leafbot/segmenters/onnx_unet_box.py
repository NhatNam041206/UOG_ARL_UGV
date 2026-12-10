"""Trained Stage 3 (L3) box-prompted U-Net ONNX leaf segmenter (`onnx_unet_box`).

Matches `scripts/v2_train_i3.py` / `scripts/v2_train_common.py`:
- `smp.Unet(resnet18)` with 4 input channels `(R, G, B, box_channel)` at `imgsz=256`.
- RGB square resize uses `PIL.Image.BILINEAR` (identical to `cached_square_images`); RGB channels
  are normalized by ImageNet mean/std in 0-255; channel 4 is a binary float32 box indicator.
- Per-box padded crop (`pad_frac=0.15` matches the 15% field-crop context in `v2_train_sets_build`;
  set `pad_frac=None` for full-image parity mode on pre-cropped `i3_leafmask` val images).
- Probability map upsampled via `cv2.INTER_LINEAR`, pasted into a full-frame `HxW` boolean mask,
  with `mask_quality = mean(prob)` inside the foreground mask.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SEGMENTERS
from leafbot.core.rle import encode_mask_rle, mask_to_polygon
from leafbot.core.types import MaskResult
from leafbot.runtime.v2_models import (
    create_cpu_onnx_session,
    normalize_rgb_to_chw,
    resolve_v2_weights_path,
    sigmoid_np,
)


class OnnxUnetBoxConfig(StrictConfig):
    """Strict configuration for the trained I3 U-Net box-prompted leaf segmenter."""

    type: Literal["onnx_unet_box"] = "onnx_unet_box"
    weights: str = Field(
        default="i3/model.onnx",
        description="Local ONNX path or sub-path resolved via LEAFBOT_V2_MODELS_DIR.",
    )
    imgsz: int = Field(default=256, ge=64, le=1024, description="U-Net square input resolution.")
    pad_frac: float | None = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "Fractional padding around each box crop (0.15 matches i3 field crops); "
            "null disables cropping (full-image mode)."
        ),
    )
    threshold: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Foreground probability threshold."
    )
    min_mask_quality: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Reject masks whose mean foreground probability is below this threshold.",
    )
    min_leaf_area_px: int = Field(
        default=200, ge=1, description="Reject masks whose pixel area is below this threshold."
    )
    num_threads: int = Field(
        default=4, ge=1, le=16, description="CPU threads for ONNX Runtime intra-op execution."
    )


def _box_channel(box_xyxy: tuple[float, float, float, float], size: int) -> np.ndarray:
    """Build the `(size, size)` float32 box prompt channel matching `v2_train_i3.box_channel`."""
    ch = np.zeros((size, size), dtype=np.float32)
    x0, y0, x1, y1 = (int(round(v)) for v in box_xyxy)
    ch[max(0, y0) : min(size, y1), max(0, x0) : min(size, x1)] = 1.0
    return ch


def _prepare_unet_tensor(
    crop_bgr: np.ndarray,
    local_box: tuple[float, float, float, float],
    size: int,
) -> np.ndarray:
    """Prepare one `(4, size, size)` float32 input tensor matching `v2_train_i3.SegDataset`."""
    ch_h, ch_w = crop_bgr.shape[:2]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if ch_h != size or ch_w != size:
        rgb = np.asarray(
            Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    sx = size / max(1.0, float(ch_w))
    sy = size / max(1.0, float(ch_h))
    scaled_box = (
        local_box[0] * sx,
        local_box[1] * sy,
        local_box[2] * sx,
        local_box[3] * sy,
    )
    rgb_chw = normalize_rgb_to_chw(rgb)
    bch = _box_channel(scaled_box, size)[None, :, :]
    return np.concatenate([rgb_chw, bch], axis=0).astype(np.float32)


@SEGMENTERS.register("onnx_unet_box", config_model=OnnxUnetBoxConfig)
class OnnxUnetBoxSegmenter:
    """CPU ONNX Runtime U-Net (ResNet18) box-prompted leaf segmenter."""

    name = "onnx_unet_box"
    config_model = OnnxUnetBoxConfig

    def __init__(self, cfg: OnnxUnetBoxConfig) -> None:
        self.cfg = cfg
        self._sess: Any = None
        self._input_name: str = "input"
        self._weights_path: Path | None = None
        self.last_prob_maps: list[np.ndarray] = []

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            merged = self.cfg.model_dump()
            merged.update({k: v for k, v in cfg.items() if k in OnnxUnetBoxConfig.model_fields})
            self.cfg = OnnxUnetBoxConfig.model_validate(merged)

        weights_path = resolve_v2_weights_path(self.cfg.weights)
        self._sess = create_cpu_onnx_session(weights_path, num_threads=self.cfg.num_threads)
        self._input_name = self._sess.get_inputs()[0].name
        self._weights_path = weights_path.resolve()

    def warmup(self, n: int = 2) -> None:
        if self._sess is None or n <= 0:
            return
        dummy = np.zeros((1, 4, self.cfg.imgsz, self.cfg.imgsz), dtype=np.float32)
        for _ in range(n):
            self._sess.run(None, {self._input_name: dummy})

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]:
        """Segment all prompt boxes in one ONNX batch and return full-frame MaskResults."""
        if not boxes_xyxy:
            self.last_prob_maps = []
            return []
        if self._sess is None:
            self.load({})

        h, w = frame_bgr.shape[:2]
        size = self.cfg.imgsz
        pad_frac = self.cfg.pad_frac

        tensors: list[np.ndarray] = []
        crop_bounds: list[tuple[int, int, int, int]] = []
        for box in boxes_xyxy:
            x1, y1, x2, y2 = (float(v) for v in box)
            if pad_frac is None:
                cx1, cy1, cx2, cy2 = 0, 0, w, h
            else:
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                px = bw * pad_frac
                py = bh * pad_frac
                cx1 = max(0, int(math.floor(x1 - px)))
                cy1 = max(0, int(math.floor(y1 - py)))
                cx2 = min(w, int(math.ceil(x2 + px)))
                cy2 = min(h, int(math.ceil(y2 + py)))
                if cx2 <= cx1 or cy2 <= cy1:
                    cx1, cy1, cx2, cy2 = 0, 0, w, h

            crop = frame_bgr[cy1:cy2, cx1:cx2]
            local_box = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
            tensors.append(_prepare_unet_tensor(crop, local_box, size))
            crop_bounds.append((cx1, cy1, cx2, cy2))

        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits = np.asarray(self._sess.run(None, {self._input_name: batch})[0], dtype=np.float32)
        probs_batch = sigmoid_np(logits[:, 0])
        self.last_prob_maps = [probs_batch[i] for i in range(len(boxes_xyxy))]

        out: list[MaskResult] = []
        for idx, (cx1, cy1, cx2, cy2) in enumerate(crop_bounds):
            cw, ch = cx2 - cx1, cy2 - cy1
            prob_s = probs_batch[idx]
            prob_crop = (
                cv2.resize(prob_s, (cw, ch), interpolation=cv2.INTER_LINEAR)
                if (prob_s.shape[0] != ch or prob_s.shape[1] != cw)
                else prob_s
            )
            crop_mask = prob_crop > float(self.cfg.threshold)

            full_mask = np.zeros((h, w), dtype=bool)
            full_mask[cy1:cy2, cx1:cx2] = crop_mask
            leaf_area_px = int(full_mask.sum())
            mask_quality = round(float(prob_crop[crop_mask].mean()), 4) if leaf_area_px > 0 else 0.0

            status: Literal["accepted", "uncertain", "rejected"] = "accepted"
            reason: str | None = None
            if leaf_area_px < self.cfg.min_leaf_area_px:
                status = "rejected"
                reason = "SMALL_MASK_AREA"
            elif mask_quality < self.cfg.min_mask_quality:
                status = "rejected"
                reason = "LOW_MASK_QUALITY"

            out.append(
                MaskResult(
                    mask=full_mask,
                    leaf_area_px=leaf_area_px,
                    mask_quality=mask_quality,
                    polygon=mask_to_polygon(full_mask),
                    rle=encode_mask_rle(full_mask),
                    status=status,
                    reason=reason,
                )
            )
        return out

    def close(self) -> None:
        self._sess = None

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": str(self._weights_path or self.cfg.weights),
            "imgsz": self.cfg.imgsz,
            "pad_frac": self.cfg.pad_frac,
            "threshold": self.cfg.threshold,
        }
