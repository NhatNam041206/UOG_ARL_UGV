"""MMDetection (RTMDet) detector plugin with lazy optional-package import (P4.7)."""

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


class MmDetDetectorConfig(StrictConfig):
    """Strict configuration schema for MMDetection (RTMDet) detector plugin."""

    type: Literal["mmdet"] = "mmdet"
    config_file: str | None = None
    weights: str | None = None
    imgsz: int = Field(default=640, ge=32)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    device: str = "cpu"


def _import_mmdet_apis() -> Any:
    try:
        return importlib.import_module("mmdet.apis")
    except ImportError as exc:
        raise ImportError(
            "MMDetection detector requires the optional 'mmdet' package, which is not installed. "
            "Install it with: pip install -e .[mmdet] (typically in Google Colab)."
        ) from exc


@DETECTORS.register("mmdet", config_model=MmDetDetectorConfig)
class MmDetDetector:
    """Detector plugin backed by MMDetection (e.g. RTMDet-tiny/s, Apache-2.0)."""

    name = "mmdet"
    config_model = MmDetDetectorConfig

    def __init__(self, cfg: MmDetDetectorConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._apis: Any = None
        self._weights_hash: str | None = None
        self._params: int | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Lazily import `mmdet.apis` and initialize the detector checkpoint."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in MmDetDetectorConfig.model_fields})
        self.cfg = MmDetDetectorConfig.model_validate(merged)

        apis = _import_mmdet_apis()
        if not self.cfg.config_file or not self.cfg.weights:
            raise ValueError("MmDetDetector requires both 'config_file' and 'weights'.")

        weights_path = Path(self.cfg.weights)
        self._weights_hash = (
            sha256_file(weights_path) if weights_path.is_file() else f"spec:{self.cfg.weights}"
        )
        self._apis = apis
        self._model = apis.init_detector(
            self.cfg.config_file, self.cfg.weights, device=self.cfg.device
        )
        if hasattr(self._model, "parameters"):
            try:
                self._params = int(sum(p.numel() for p in self._model.parameters()))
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
        """Run MMDetection inference over `frames` and return clamped Detections."""
        if not frames:
            return []
        if self._model is None or self._apis is None:
            self.load({})

        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            res = self._apis.inference_detector(self._model, frame.image)
            pred = getattr(res, "pred_instances", None)
            dets: list[Detection] = []
            if pred is not None:
                bboxes = pred.bboxes.detach().cpu().numpy()
                scores = pred.scores.detach().cpu().numpy()
                for box, score in zip(bboxes, scores, strict=True):
                    sc = float(score)
                    if sc < self.cfg.conf:
                        continue
                    x1 = max(0.0, min(float(box[0]), float(w)))
                    y1 = max(0.0, min(float(box[1]), float(h)))
                    x2 = max(0.0, min(float(box[2]), float(w)))
                    y2 = max(0.0, min(float(box[3]), float(h)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    dets.append(
                        Detection(
                            box_xyxy=(x1, y1, x2, y2),
                            score_raw=float(np.clip(sc, 0.0, 1.0)),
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
