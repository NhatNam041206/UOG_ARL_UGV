"""Box-prompted SAM segmenter (`sam_box`) using Ultralytics SAM on CPU (NO auto-download).

Supports local `mobile_sam.pt` and `sam2.1_t.pt` weights via an explicit local `weights` path.
Auto-download is strictly disabled: if the file does not exist locally, `load()` raises a clear
`FileNotFoundError` before touching Ultralytics.
"""

from __future__ import annotations

import os
import time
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

SAM_WEIGHTS_ENV = "LEAFBOT_SAM_WEIGHTS"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_sam_weights_path(
    raw_weights: str,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a local SAM weights path without ever triggering auto-downloads.

    Rules:
    - Expands environment variables (`$VAR` / `${VAR}`) and `~`.
    - When `raw_weights` uses a relative `weights_ext/...` placeholder (kept outside the
      git repository because `models/**` is not git-ignored), checks `LEAFBOT_SAM_WEIGHTS`
      first, then `<cwd>/<raw_weights>`, `<repo_root>/<raw_weights>`, and
      `<repo_root.parent>/<raw_weights>`.
    - Any other explicit path (including absolute paths) is returned as-is so missing-file
      checks stay strict and predictable.
    """
    text = str(raw_weights or "").strip()
    if not text:
        env_val = os.environ.get(SAM_WEIGHTS_ENV, "").strip()
        if env_val:
            return Path(os.path.expandvars(env_val)).expanduser()
        raise ValueError(
            "sam_box requires an explicit local 'weights' path "
            f"(or set {SAM_WEIGHTS_ENV} to a local mobile_sam.pt / sam2.1_t.pt file)."
        )

    expanded = os.path.expandvars(text)
    p = Path(expanded).expanduser()
    norm = expanded.replace("\\", "/").lstrip("./")
    if not p.is_absolute() and norm.startswith("weights_ext/"):
        env_val = os.environ.get(SAM_WEIGHTS_ENV, "").strip()
        if env_val:
            env_path = Path(os.path.expandvars(env_val)).expanduser()
            if env_path.is_file():
                return env_path
        base = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
        for cand in (p, base / p, base.parent / p):
            if cand.is_file():
                return cand
        if env_val:
            return Path(os.path.expandvars(env_val)).expanduser()
    return p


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
        self._timed_predictor: Any = None
        self._enc_ms_this_call: float = 0.0
        self.last_encode_ms: float | None = None
        self.last_decode_ms: float | None = None

    def _install_predictor_timers(self) -> None:
        """Wrap Ultralytics predictor encode/decode methods once to record exact timings.

        Note: Ultralytics `prompt_inference()` invokes `get_im_features()` internally when
        features are not pre-cached, so we subtract any nested encode duration from the
        decoder wall time to report pure encode vs pure decode latency without double-counting.
        """
        pred = getattr(self._model, "predictor", None)
        if pred is None or pred is self._timed_predictor:
            return
        orig_enc = getattr(pred, "get_im_features", None)
        orig_dec = getattr(pred, "prompt_inference", None)
        if callable(orig_enc):

            def _timed_enc(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                out = orig_enc(*args, **kwargs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._enc_ms_this_call += dt_ms
                self.last_encode_ms = round(self._enc_ms_this_call, 3)
                return out

            pred.get_im_features = _timed_enc
        if callable(orig_dec):

            def _timed_dec(*args: Any, **kwargs: Any) -> Any:
                enc_before = self._enc_ms_this_call
                t0 = time.perf_counter()
                out = orig_dec(*args, **kwargs)
                dt_total = (time.perf_counter() - t0) * 1000.0
                nested_enc = self._enc_ms_this_call - enc_before
                self.last_decode_ms = round(max(0.0, dt_total - nested_enc), 3)
                return out

            pred.prompt_inference = _timed_dec
        self._timed_predictor = pred

    def load(self, cfg: dict[str, Any]) -> None:
        """Load local SAM weights strictly from disk (raises FileNotFoundError if absent)."""
        if cfg:
            merged = self.cfg.model_dump()
            merged.update({k: v for k, v in cfg.items() if k in SamBoxSegmenterConfig.model_fields})
            self.cfg = SamBoxSegmenterConfig.model_validate(merged)

        weights_path = resolve_sam_weights_path(self.cfg.weights)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"SAM weights file not found at '{weights_path}'. "
                "Automatic downloading is disabled; place mobile_sam.pt or sam2.1_t.pt locally "
                f"and set segmenter.weights or {SAM_WEIGHTS_ENV} to its path."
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
        self._timed_predictor = None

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
        self._enc_ms_this_call = 0.0
        self.last_encode_ms = None
        self.last_decode_ms = None
        self._install_predictor_timers()
        preds = self._model.predict(
            source=frame_bgr,
            bboxes=bboxes,
            device=self.cfg.device,
            verbose=False,
        )
        # On the very first call, Ultralytics lazily builds self._model.predictor inside predict();
        # install hooks right after so every subsequent call records exact encode/decode latency.
        self._install_predictor_timers()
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
