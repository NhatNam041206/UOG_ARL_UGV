"""Trained Stage 4 (L4) multi-label coffee disease ONNX assessor (`onnx_disease`).

Matches `scripts/v2_train_i4.py` / `scripts/v2_train_common.py`:
- ConvNeXt-Atto exported to ONNX (`input`: `(N, 3, 256, 256)` float32, `logits`: `(N, 6)`).
- Classes: `healthy`, `rust`, `leaf_miner`, `cercospora`, `phoma`, `red_spider_mite`.
- Per-class val F1 thresholds loaded from config defaults matching `i4/cnatto_s42/metrics.json`.
- Severity grade scale: **BRACOL native 0-4** (never mapped to 0-5), using the 4 lesion-percentage
  cut points fit on train (`[0.38, 4.57, 9.98, 14.14]` -> `searchsorted(cuts, pct, side="right")`).
- Honest severity reporting: in `v2_train_i4.py`, lesion percentage was computed from ground-truth
  BRACOL 3-class symptom masks (`0=bg, 1=leaf, 2=lesion`). Because no trained pixel-level lesion
  segmenter exists yet, `assess()` computes lesion ratio and BRACOL grade 0-4 ONLY when a 3-class
  symptom mask (with lesion label `2`) is provided; on standard binary L3 leaf masks, severity is
  honestly reported as unavailable (`severity_pct=None`, `severity_grade=None`,
  `reason="SEVERITY_UNAVAILABLE_NO_LESION_MASK"`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import HEALTH
from leafbot.core.types import DiseaseResult, HealthResult, SeverityResult
from leafbot.runtime.v2_models import (
    create_cpu_onnx_session,
    preprocess_cls_bgr,
    resolve_v2_weights_path,
    sigmoid_np,
)

DEFAULT_DISEASE_CLASSES: tuple[str, ...] = (
    "healthy",
    "rust",
    "leaf_miner",
    "cercospora",
    "phoma",
    "red_spider_mite",
)

DEFAULT_DISEASE_THRESHOLDS: dict[str, float] = {
    "healthy": 0.049,
    "rust": 0.865,
    "leaf_miner": 0.796,
    "cercospora": 0.828,
    "phoma": 0.790,
    "red_spider_mite": 0.792,
}

# Native BRACOL severity grade (0-4) cut points (%) fit on train in `i4/cnatto_s42/metrics.json`.
BRACOL_SEVERITY_SCALE = "bracol_native_0_4"
DEFAULT_SEVERITY_CUT_POINTS_PCT: tuple[float, float, float, float] = (0.38, 4.57, 9.98, 14.14)


def grade_from_lesion_pct(
    lesion_pct: float,
    cut_points_pct: Sequence[float] = DEFAULT_SEVERITY_CUT_POINTS_PCT,
) -> int:
    """Map lesion area percent [0, 100] to BRACOL native grade 0-4 (exact `v2_train_i4` rule)."""
    pct = max(0.0, float(lesion_pct))
    cuts = np.asarray(list(cut_points_pct), dtype=np.float64)
    return int(np.searchsorted(cuts, pct, side="right"))


class OnnxDiseaseConfig(StrictConfig):
    """Strict configuration for the trained I4 ConvNeXt-Atto multi-label disease assessor."""

    type: Literal["onnx_disease"] = "onnx_disease"
    weights: str = Field(
        default="i4/model.onnx",
        description="Local ONNX path or sub-path resolved via LEAFBOT_V2_MODELS_DIR.",
    )
    imgsz: int = Field(default=256, ge=32, le=1024, description="Classifier input resolution (px).")
    classes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_DISEASE_CLASSES),
        description="Ordered class names matching the ONNX logit outputs.",
    )
    thresholds: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_DISEASE_THRESHOLDS),
        description="Per-class sigmoid accept thresholds (val max-F1 from I4 metrics.json).",
    )
    severity_cut_points_pct: list[float] = Field(
        default_factory=lambda: list(DEFAULT_SEVERITY_CUT_POINTS_PCT),
        description="BRACOL native 0-4 severity cut points (%) fit on train.",
    )
    mask_background: bool = Field(
        default=False,
        description=(
            "Zero pixels outside the leaf mask before classification (False matches I4 train)."
        ),
    )
    num_threads: int = Field(
        default=4, ge=1, le=16, description="CPU threads for ONNX Runtime intra-op execution."
    )


def _crop_bgr(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    leaf_mask: np.ndarray | None,
    *,
    mask_background: bool,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(box_xyxy[0]))))
    y1 = max(0, min(h - 1, int(round(box_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(round(box_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(round(box_xyxy[3]))))
    crop = frame_bgr[y1:y2, x1:x2].copy()
    if mask_background and leaf_mask is not None and leaf_mask.shape[:2] == (h, w):
        m_crop = leaf_mask[y1:y2, x1:x2] > 0
        if np.any(m_crop):
            crop[~m_crop] = 0
    return crop


def _compute_severity_from_mask(
    leaf_mask: np.ndarray | None,
    cut_points_pct: Sequence[float],
) -> SeverityResult:
    """Compute BRACOL 0-4 severity ONLY when a 3-class symptom mask (label 2 = lesion) is supplied.

    Training (`scripts/v2_train_i4.py`) computed lesion percent from BRACOL annotated 3-class
    symptom masks (`0=bg, 1=leaf, 2=lesion`), not from an image-level model or colour heuristic.
    When only a binary leaf mask is available at runtime, severity is explicitly reported as
    unavailable (`severity_pct=None`, `severity_grade=None`).
    """
    if (
        leaf_mask is not None
        and leaf_mask.dtype != np.bool_
        and np.issubdtype(leaf_mask.dtype, np.integer)
        and int(leaf_mask.max()) >= 2
    ):
        leaf_px = int((leaf_mask > 0).sum())
        lesion_px = int((leaf_mask == 2).sum())
        lesion_pct = round(100.0 * lesion_px / max(1, leaf_px), 4) if leaf_px > 0 else 0.0
        grade = grade_from_lesion_pct(lesion_pct, cut_points_pct)
        return SeverityResult(
            severity_pct=lesion_pct,
            severity_grade=grade,
            severity_scale=BRACOL_SEVERITY_SCALE,
            lesion_area_px=lesion_px,
            status="accepted",
            reason=None,
        )

    return SeverityResult(
        severity_pct=None,
        severity_grade=None,
        severity_scale=BRACOL_SEVERITY_SCALE,
        lesion_area_px=None,
        status="uncertain",
        reason="SEVERITY_UNAVAILABLE_NO_LESION_MASK",
    )


@HEALTH.register("onnx_disease", config_model=OnnxDiseaseConfig)
class OnnxDiseaseAssessor:
    """CPU ONNX Runtime Stage 4 multi-label coffee disease classifier + BRACOL 0-4 severity."""

    name = "onnx_disease"
    config_model = OnnxDiseaseConfig

    def __init__(self, cfg: OnnxDiseaseConfig) -> None:
        self.cfg = cfg
        self._sess: Any = None
        self._input_name: str = "input"
        self._weights_path: Path | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            merged = self.cfg.model_dump()
            merged.update({k: v for k, v in cfg.items() if k in OnnxDiseaseConfig.model_fields})
            self.cfg = OnnxDiseaseConfig.model_validate(merged)

        weights_path = resolve_v2_weights_path(self.cfg.weights)
        self._sess = create_cpu_onnx_session(weights_path, num_threads=self.cfg.num_threads)
        self._input_name = self._sess.get_inputs()[0].name
        self._weights_path = weights_path.resolve()

    def warmup(self, n: int = 2) -> None:
        if self._sess is None or n <= 0:
            return
        dummy = np.zeros((1, 3, self.cfg.imgsz, self.cfg.imgsz), dtype=np.float32)
        for _ in range(n):
            self._sess.run(None, {self._input_name: dummy})

    def predict_probs(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Return multi-label sigmoid probabilities of shape `(len(crops_bgr), num_classes)`."""
        if not crops_bgr:
            return np.zeros((0, len(self.cfg.classes)), dtype=np.float32)
        if self._sess is None:
            self.load({})
        batch = np.stack(
            [preprocess_cls_bgr(crop, self.cfg.imgsz) for crop in crops_bgr], axis=0
        ).astype(np.float32)
        logits = np.asarray(self._sess.run(None, {self._input_name: batch})[0], dtype=np.float32)
        return sigmoid_np(logits)

    def assess(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
        leaf_masks: Sequence[np.ndarray],
    ) -> list[HealthResult]:
        """Classify disease labels per coffee leaf crop and attach honest BRACOL 0-4 severity."""
        if not boxes_xyxy:
            return []
        masks_list: list[np.ndarray | None] = [
            leaf_masks[i] if i < len(leaf_masks) else None for i in range(len(boxes_xyxy))
        ]
        crops = [
            _crop_bgr(
                frame_bgr,
                box,
                mask,
                mask_background=self.cfg.mask_background,
            )
            for box, mask in zip(boxes_xyxy, masks_list, strict=True)
        ]
        probs = self.predict_probs(crops)
        classes = list(self.cfg.classes)
        thresholds = self.cfg.thresholds

        out: list[HealthResult] = []
        for idx, row in enumerate(probs):
            scores = {cls: float(np.clip(float(row[j]), 0.0, 1.0)) for j, cls in enumerate(classes)}
            active_pathogens = sorted(
                [c for c in classes if c != "healthy" and scores[c] >= thresholds.get(c, 0.5)],
                key=lambda c: scores[c],
                reverse=True,
            )
            dis_status: Literal["accepted", "uncertain"] = "accepted"
            dis_reason: str | None = None
            if active_pathogens:
                active = active_pathogens
                top_conf = scores[active_pathogens[0]]
            elif "healthy" in scores and scores["healthy"] >= thresholds.get("healthy", 0.5):
                active = ["healthy"]
                top_conf = scores["healthy"]
            else:
                active = []
                top_conf = max(scores.values()) if scores else 0.0
                dis_status = "uncertain"
                dis_reason = "NO_CLASS_ABOVE_THRESHOLD"

            dis = DiseaseResult(
                diseases=active,
                scores=scores,
                disease_conf=top_conf,
                status=dis_status,
                reason=dis_reason,
            )
            sev = _compute_severity_from_mask(masks_list[idx], self.cfg.severity_cut_points_pct)
            out.append(
                HealthResult(
                    disease=dis,
                    severity=sev,
                    status=dis_status,
                    reason=dis_reason,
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
            "classes": list(self.cfg.classes),
            "severity_scale": BRACOL_SEVERITY_SCALE,
            "severity_cut_points_pct": list(self.cfg.severity_cut_points_pct),
        }
