"""Ultralytics YOLO detector plugin (YOLO26, YOLO11, YOLOv8, YOLO26-seg)."""

from __future__ import annotations

from typing import Any, Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame


class UltralyticsDetectorConfig(StrictConfig):
    """Strict configuration schema for Ultralytics YOLO detector plugins."""

    type: Literal["yolo_ultralytics"] = "yolo_ultralytics"
    weights: str | None = None
    imgsz: int = 640
    conf: float = 0.05
    device: str | None = None
    half: bool = False


@DETECTORS.register("yolo_ultralytics", config_model=UltralyticsDetectorConfig)
class UltralyticsDetector:
    """Stub registration for Ultralytics YOLO detector (full implementation in P4.7)."""

    name = "yolo_ultralytics"
    config_model = UltralyticsDetectorConfig

    def __init__(self, cfg: UltralyticsDetectorConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        raise NotImplementedError("UltralyticsDetector is implemented in phase P4.7.")

    def warmup(self, n: int = 10) -> None:
        raise NotImplementedError("UltralyticsDetector is implemented in phase P4.7.")

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        raise NotImplementedError("UltralyticsDetector is implemented in phase P4.7.")

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": None,
            "imgsz": self.cfg.imgsz,
            "precision": "fp16" if self.cfg.half else "fp32",
            "weights_hash": None,
            "license": "AGPL-3.0",
        }
