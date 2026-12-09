"""Box-prompted SAM segmenter (`sam_box`) using Ultralytics SAM on CPU (NO auto-download).

Supports local `mobile_sam.pt` and `sam2.1_t.pt` weights via an explicit local `weights` path.
Auto-download is strictly disabled: if the file does not exist locally, `load()` raises a clear
`FileNotFoundError` before touching Ultralytics.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SEGMENTERS
from leafbot.core.rle import encode_mask_rle, mask_to_polygon
from leafbot.core.types import MaskResult
from leafbot.runtime.backends import BackendUnavailable


class SamBoxSegmenterConfig(StrictConfig):
    """Strict configuration for local Ultralytics SAM / MobileSAM / SAM 2.1 box segmenter."""

    type: Literal["sam_box"] = "sam_box"
    weights: str = Field(
        default="models/mobile_sam.pt",
        description="Explicit local path to mobile_sam.pt or sam2.1_t.pt (never auto-downloaded).",
    )
    device: str = Field(
        default="cpu",
        description="Inference device ('cpu' default to respect 4 GB laptop VRAM budget).",
    )
    min_mask_quality: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Reject masks whose predicted SAM IoU / confidence is below this threshold.",
    )
    min_leaf_area_px: int = Field(
        default=200,
        ge=1,
        description="Reject masks whose pixel area is below this threshold.",
    )


@SEGMENTERS.register("sam_box", config_model=SamBoxSegmenterConfig)
class SamBoxSegmenter:
    """Ultralytics SAM box-prompted segmenter with one image encode per keyframe."""

    name = "sam_box"
    config_model = SamBoxSegmenterConfig

    def __init__(self, cfg: SamBoxSegmenterConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._weights_path: Path | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Load local SAM weights strictly from disk (raises FileNotFoundError if absent)."""
        if cfg:
            merged = self.cfg.model_dump()
            merged.update({k: v for k, v in cfg.items() if k in SamBoxSegmenterConfig.model_fields})
            self.cfg = SamBoxSegmenterConfig.model_validate(merged)

        raw_weights = str(self.cfg.weights or "").strip()
        if not raw_weights:
            raise ValueError(
                "sam_box requires an explicit local 'weights' path (e.g. models/mobile_sam.pt)."
            )
        weights_path = Path(raw_weights).expanduser()
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"SAM weights file not found at '{weights_path}'. "
                "Automatic downloading is disabled; place mobile_sam.pt or sam2.1_t.pt locally "
                "and set segmenter.weights to its path."
            )
        resolved = weights_path.resolve()

        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise BackendUnavailable(
                "ultralytics is not installed. Install inside the project venv to use sam_box."
            ) from exc

        # Pass an absolute verified local path so Ultralytics never attempts a network download.
        self._model = SAM(str(resolved))
        self._weights_path = resolved

    def warmup(self, n: int = 2) -> None:
        if self._model is None or n <= 0:
            return
        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
        for _ in range(n):
            self.segment(dummy, [(64.0, 64.0, 192.0, 192.0)])

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]:
        """Run one image encode per keyframe and batch-decode all prompt boxes."""
        if not boxes_xyxy:
            return []
        if self._model is None:
            self.load({})

        h, w = frame_bgr.shape[:2]
        bboxes = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes_xyxy]
        preds = self._model.predict(
            source=frame_bgr,
            bboxes=bboxes,
            device=self.cfg.device,
            verbose=False,
        )
        pred = preds[0] if preds else None
        raw_masks = (
            pred.masks.data.detach().cpu().numpy()
            if (pred is not None and pred.masks is not None and pred.masks.data is not None)
            else None
        )
        raw_confs = (
            pred.boxes.conf.detach().cpu().numpy()
            if (pred is not None and pred.boxes is not None and pred.boxes.conf is not None)
            else None
        )

        out: list[MaskResult] = []
        for idx, box in enumerate(boxes_xyxy):
            if raw_masks is not None and idx < len(raw_masks):
                m_f = raw_masks[idx]
                if m_f.shape != (h, w):
                    m_u8 = cv2.resize(
                        (m_f > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                    )
                    mask = m_u8 > 0
                else:
                    mask = m_f > 0.5
            else:
                mask = np.zeros((h, w), dtype=bool)

            leaf_area_px = int(mask.sum())
            if raw_confs is not None and idx < len(raw_confs):
                qual = float(np.clip(float(raw_confs[idx]), 0.0, 1.0))
            else:
                bw = max(1.0, float(box[2]) - float(box[0]))
                bh = max(1.0, float(box[3]) - float(box[1]))
                qual = float(np.clip(leaf_area_px / (bw * bh), 0.0, 1.0))
            qual = round(qual, 4)

            status: Literal["accepted", "uncertain", "rejected"] = "accepted"
            reason: str | None = None
            if leaf_area_px < self.cfg.min_leaf_area_px:
                status = "rejected"
                reason = "SMALL_MASK_AREA"
            elif qual < self.cfg.min_mask_quality:
                status = "rejected"
                reason = "LOW_MASK_QUALITY"

            out.append(
                MaskResult(
                    mask=mask,
                    leaf_area_px=leaf_area_px,
                    mask_quality=qual,
                    polygon=mask_to_polygon(mask),
                    rle=encode_mask_rle(mask),
                    status=status,
                    reason=reason,
                )
            )
        return out

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": str(self._weights_path or self.cfg.weights),
            "device": self.cfg.device,
        }
