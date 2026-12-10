"""Trained Stage 2 (L2) coffee-vs-other ONNX classifier (`onnx_species`).

Matches `scripts/v2_train_i2.py` / `scripts/v2_train_common.py`:
- MobileNetV4-Conv-S exported to ONNX (`input`: `(N, 3, 224, 224)` float32, `logits`: `(N, 1)`).
- RGB uint8 resized with `cv2.INTER_AREA`, ImageNet mean/std in 0-255, sigmoid -> `p_coffee`.
- OOD-ish gate band `[uncertain_low, threshold)`:
  - `p >= threshold` -> `species="coffee"`, `status="accepted"`
  - `uncertain_low <= p < threshold` -> `species="uncertain"`, `status="uncertain"`
    (`reason="SPECIES_UNCERTAIN"`)
  - `p < uncertain_low` -> `species="other"`, `status="rejected"`, `reason="NON_COFFEE"`
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from leafbot.core.config import StrictConfig
from leafbot.core.registry import CLASSIFIERS
from leafbot.core.types import SpeciesResult
from leafbot.runtime.v2_models import (
    create_cpu_onnx_session,
    preprocess_cls_bgr,
    resolve_v2_weights_path,
    sigmoid_np,
)


class OnnxSpeciesConfig(StrictConfig):
    """Strict configuration for the trained I2 ONNX coffee-vs-other species classifier."""

    type: Literal["onnx_species"] = "onnx_species"
    weights: str = Field(
        default="i2/model.onnx",
        description="Local ONNX path or sub-path resolved via LEAFBOT_V2_MODELS_DIR.",
    )
    imgsz: int = Field(default=224, ge=32, le=1024, description="Classifier input resolution (px).")
    threshold: float = Field(
        default=0.818,
        ge=0.0,
        le=1.0,
        description="Coffee accept threshold (val max balanced accuracy from I2 metrics.json).",
    )
    uncertain_low: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Lower bound of the uncertain OOD-ish band [uncertain_low, threshold).",
    )
    num_threads: int = Field(
        default=4, ge=1, le=16, description="CPU threads for ONNX Runtime intra-op execution."
    )

    @model_validator(mode="after")
    def _check_band(self) -> OnnxSpeciesConfig:
        if self.uncertain_low > self.threshold:
            raise ValueError(
                f"uncertain_low ({self.uncertain_low}) must be <= threshold ({self.threshold})."
            )
        return self


@CLASSIFIERS.register("onnx_species", config_model=OnnxSpeciesConfig)
class OnnxSpeciesClassifier:
    """CPU ONNX Runtime Stage 2 classifier distinguishing coffee vs other leaves/scenes."""

    name = "onnx_species"
    config_model = OnnxSpeciesConfig

    def __init__(self, cfg: OnnxSpeciesConfig) -> None:
        self.cfg = cfg
        self._sess: Any = None
        self._input_name: str = "input"
        self._weights_path: Path | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            merged = self.cfg.model_dump()
            merged.update({k: v for k, v in cfg.items() if k in OnnxSpeciesConfig.model_fields})
            self.cfg = OnnxSpeciesConfig.model_validate(merged)

        weights_path = resolve_v2_weights_path(self.cfg.weights)
        self._sess = create_cpu_onnx_session(weights_path, num_threads=self.cfg.num_threads)
        self._input_name = self._sess.get_inputs()[0].name
        self._weights_path = weights_path.resolve()

    def warmup(self, n: int = 4) -> None:
        if self._sess is None or n <= 0:
            return
        dummy = np.zeros((1, 3, self.cfg.imgsz, self.cfg.imgsz), dtype=np.float32)
        for _ in range(n):
            self._sess.run(None, {self._input_name: dummy})

    def predict_probs(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Return raw sigmoid probabilities `p_coffee` of shape `(len(crops_bgr),)` float32."""
        if not crops_bgr:
            return np.zeros((0,), dtype=np.float32)
        if self._sess is None:
            self.load({})
        batch = np.stack(
            [preprocess_cls_bgr(crop, self.cfg.imgsz) for crop in crops_bgr], axis=0
        ).astype(np.float32)
        logits = np.asarray(self._sess.run(None, {self._input_name: batch})[0], dtype=np.float32)
        flat = logits[:, 0] if logits.ndim >= 2 else logits.reshape(-1)
        return sigmoid_np(flat)

    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]:
        """Classify leaf crops into `coffee`, `uncertain`, or `other` with calibrated OOD gate."""
        if not crops_bgr:
            return []
        probs = self.predict_probs(crops_bgr)
        thr = float(self.cfg.threshold)
        low = float(self.cfg.uncertain_low)
        results: list[SpeciesResult] = []
        for p_val in probs:
            p = float(np.clip(float(p_val), 0.0, 1.0))
            if p >= thr:
                results.append(
                    SpeciesResult(
                        species="coffee",
                        species_conf=p,
                        ood_score=round(1.0 - p, 6),
                        status="accepted",
                        reason=None,
                        demo=False,
                    )
                )
            elif p >= low:
                results.append(
                    SpeciesResult(
                        species="uncertain",
                        species_conf=p,
                        ood_score=round(1.0 - p, 6),
                        status="uncertain",
                        reason="SPECIES_UNCERTAIN",
                        demo=False,
                    )
                )
            else:
                results.append(
                    SpeciesResult(
                        species="other",
                        species_conf=p,
                        ood_score=round(1.0 - p, 6),
                        status="rejected",
                        reason="NON_COFFEE",
                        demo=False,
                    )
                )
        return results

    def close(self) -> None:
        self._sess = None

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": str(self._weights_path or self.cfg.weights),
            "imgsz": self.cfg.imgsz,
            "threshold": self.cfg.threshold,
            "uncertain_low": self.cfg.uncertain_low,
            "demo": False,
        }
