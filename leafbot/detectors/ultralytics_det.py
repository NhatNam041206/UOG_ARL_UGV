"""Ultralytics YOLO detector plugin (YOLO26, YOLO11, YOLOv8, YOLO26-seg) (P4.7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame
from leafbot.storage import sha256_file


class UltralyticsDetectorConfig(StrictConfig):
    """Strict configuration schema for Ultralytics YOLO detector plugins."""

    type: Literal["yolo_ultralytics"] = "yolo_ultralytics"
    weights: str | None = None
    imgsz: int = Field(default=640, ge=32)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1)
    device: str | None = None
    half: bool = False


@DETECTORS.register("yolo_ultralytics", config_model=UltralyticsDetectorConfig)
class UltralyticsDetector:
    """Detector plugin backed by Ultralytics YOLO models (box or instance-seg)."""

    name = "yolo_ultralytics"
    config_model = UltralyticsDetectorConfig

    def __init__(self, cfg: UltralyticsDetectorConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._weights_hash: str | None = None
        self._params: int | None = None
        self._flops_g: float | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Load the Ultralytics model weights (or architecture YAML for offline testing)."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in UltralyticsDetectorConfig.model_fields})
        self.cfg = UltralyticsDetectorConfig.model_validate(merged)

        if not self.cfg.weights:
            raise ValueError(
                "UltralyticsDetector requires 'weights' (path to best.pt or architecture YAML)."
            )

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "UltralyticsDetector requires 'ultralytics' and 'torch'. "
                "Install with: pip install -e .[train]"
            ) from exc

        weights_path = Path(self.cfg.weights)
        if weights_path.is_file():
            self._weights_hash = sha256_file(weights_path)
        else:
            self._weights_hash = f"spec:{self.cfg.weights}"

        self._model = YOLO(self.cfg.weights)
        if self.cfg.device is None:
            self._device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.cfg.device

        # Inspect parameter count and GFLOPs safely
        try:
            self._params = int(sum(p.numel() for p in self._model.model.parameters()))
        except Exception:
            self._params = None
        try:
            info_tuple = self._model.info(verbose=False)
            if isinstance(info_tuple, tuple) and len(info_tuple) >= 4:
                self._flops_g = round(float(info_tuple[3]), 4)
        except Exception:
            self._flops_g = None

    def warmup(self, n: int = 10) -> None:
        """Run `n` dummy forward passes to stabilize allocations and caches."""
        if self._model is None:
            self.load({})
        dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        use_half = bool(self.cfg.half and self._device != "cpu")
        for _ in range(max(0, int(n))):
            self._model.predict(
                source=[dummy],
                imgsz=self.cfg.imgsz,
                conf=self.cfg.conf,
                iou=self.cfg.iou,
                max_det=self.cfg.max_det,
                device=self._device,
                half=use_half,
                verbose=False,
            )

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Run batched inference over `frames` and return clamped full-frame Detections."""
        if not frames:
            return []
        if self._model is None:
            self.load({})

        images = [f.image for f in frames]
        use_half = bool(self.cfg.half and self._device != "cpu")
        results = self._model.predict(
            source=images,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            max_det=self.cfg.max_det,
            device=self._device,
            half=use_half,
            verbose=False,
        )

        outputs: list[list[Detection]] = []
        for frame, res in zip(frames, results, strict=True):
            h, w = frame.image.shape[:2]
            dets: list[Detection] = []
            boxes = getattr(res, "boxes", None)
            if boxes is None or len(boxes) == 0:
                outputs.append(dets)
                continue

            xyxy_arr = boxes.xyxy.detach().cpu().numpy()
            conf_arr = boxes.conf.detach().cpu().numpy()
            masks_obj = getattr(res, "masks", None)
            masks_data = (
                masks_obj.data.detach().cpu().numpy()
                if masks_obj is not None and getattr(masks_obj, "data", None) is not None
                else None
            )

            for idx in range(len(xyxy_arr)):
                x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx])
                x1 = max(0.0, min(x1, float(w)))
                y1 = max(0.0, min(y1, float(h)))
                x2 = max(0.0, min(x2, float(w)))
                y2 = max(0.0, min(y2, float(h)))
                if x2 <= x1 or y2 <= y1:
                    continue

                score = float(np.clip(float(conf_arr[idx]), 0.0, 1.0))
                mask_bool: np.ndarray | None = None
                if masks_data is not None and idx < len(masks_data):
                    raw_mask = masks_data[idx]
                    if raw_mask.shape != (h, w):
                        raw_mask = cv2.resize(
                            raw_mask.astype(np.float32),
                            (w, h),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    mask_bool = raw_mask > 0.5

                dets.append(
                    Detection(
                        box_xyxy=(x1, y1, x2, y2),
                        score_raw=score,
                        mask=mask_bool,
                    )
                )

            outputs.append(dets)
        return outputs

    def info(self) -> dict[str, Any]:
        """Return detector metadata required by the contract test suite."""
        return {
            "name": self.name,
            "params": self._params,
            "flops": self._flops_g,
            "imgsz": self.cfg.imgsz,
            "precision": "fp16" if self.cfg.half else "fp32",
            "weights_hash": self._weights_hash,
            "license": "AGPL-3.0",
        }
