"""RF-DETR detector plugin with lazy optional-package import (P4.7)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame
from leafbot.storage import sha256_file


class RfDetrDetectorConfig(StrictConfig):
    """Strict configuration schema for RF-DETR detector plugin."""

    type: Literal["rfdetr"] = "rfdetr"
    variant: Literal["nano", "small", "base", "medium"] = "nano"
    weights: str | None = None
    imgsz: int = Field(default=560, ge=64)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    device: str | None = None


_VARIANT_CLASS_MAP: dict[str, str] = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "base": "RFDETRBase",
    "medium": "RFDETRMedium",
}


def _import_rfdetr() -> Any:
    try:
        return importlib.import_module("rfdetr")
    except ImportError as exc:
        raise ImportError(
            "RF-DETR detector requires the optional 'rfdetr' package, which is not installed. "
            "Install it with: pip install rfdetr (typically in Google Colab or a training env)."
        ) from exc


@DETECTORS.register("rfdetr", config_model=RfDetrDetectorConfig)
class RfDetrDetector:
    """Detector plugin backed by Roboflow RF-DETR (Apache-2.0)."""

    name = "rfdetr"
    config_model = RfDetrDetectorConfig

    def __init__(self, cfg: RfDetrDetectorConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._weights_hash: str | None = None
        self._params: int | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Lazily import `rfdetr` and load configured checkpoint weights."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in RfDetrDetectorConfig.model_fields})
        self.cfg = RfDetrDetectorConfig.model_validate(merged)

        rfdetr_mod = _import_rfdetr()
        cls_name = _VARIANT_CLASS_MAP[self.cfg.variant]
        model_cls = getattr(rfdetr_mod, cls_name, None)
        if model_cls is None:
            raise AttributeError(f"Installed 'rfdetr' package does not expose '{cls_name}'.")

        kwargs: dict[str, Any] = {"resolution": self.cfg.imgsz}
        if self.cfg.weights:
            weights_path = Path(self.cfg.weights)
            if weights_path.is_file():
                self._weights_hash = sha256_file(weights_path)
            else:
                self._weights_hash = f"spec:{self.cfg.weights}"
            kwargs["pretrain_weights"] = self.cfg.weights

        self._model = model_cls(**kwargs)
        inner = getattr(self._model, "model", None)
        if inner is not None and hasattr(inner, "parameters"):
            try:
                self._params = int(sum(p.numel() for p in inner.parameters()))
            except Exception:
                self._params = None

    def warmup(self, n: int = 10) -> None:
        """Run `n` dummy forward passes."""
        if self._model is None:
            self.load({})
        dummy = Frame(
            image=np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8),
            frame_id=0,
            timestamp=0.0,
            session_id="warmup",
            camera_id="warmup",
        )
        for _ in range(max(0, int(n))):
            self.detect([dummy])

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Run RF-DETR inference over `frames` and return clamped Detections."""
        if not frames:
            return []
        if self._model is None:
            self.load({})

        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            rgb = frame.image[:, :, ::-1]
            pred = self._model.predict(rgb, threshold=self.cfg.conf)
            dets: list[Detection] = []
            xyxy = getattr(pred, "xyxy", None)
            confidence = getattr(pred, "confidence", None)
            if xyxy is not None and confidence is not None:
                for box, score in zip(xyxy, confidence, strict=True):
                    x1 = max(0.0, min(float(box[0]), float(w)))
                    y1 = max(0.0, min(float(box[1]), float(h)))
                    x2 = max(0.0, min(float(box[2]), float(w)))
                    y2 = max(0.0, min(float(box[3]), float(h)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    dets.append(
                        Detection(
                            box_xyxy=(x1, y1, x2, y2),
                            score_raw=float(np.clip(float(score), 0.0, 1.0)),
                        )
                    )
            outputs.append(dets)
        return outputs

    def info(self) -> dict[str, Any]:
        """Return detector metadata required by the contract test suite."""
        return {
            "name": self.name,
            "params": self._params,
            "flops": None,
            "imgsz": self.cfg.imgsz,
            "precision": "fp32",
            "weights_hash": self._weights_hash,
            "license": "Apache-2.0",
        }
