"""Classical ExG / ExG-ExR / HSV + Otsu + morphology (+ watershed) baseline detectors (C0)."""

from __future__ import annotations

from typing import Any, Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame


class ClassicalExgConfig(StrictConfig):
    """Strict config schema for classical vegetation baseline detectors (implemented in P3)."""

    type: Literal["classical_exg"] = "classical_exg"
    variant: Literal["exg_otsu", "exg_exr", "hsv", "watershed"] = "exg_otsu"
    imgsz: int = 640
    conf: float = 0.05
    min_area: int = 200
    morph_kernel: int = 5


@DETECTORS.register("classical_exg", config_model=ClassicalExgConfig)
class ClassicalExgDetector:
    """Stub registration for classical baseline detector (full implementation in P3.1)."""

    name = "classical_exg"
    config_model = ClassicalExgConfig

    def __init__(self, cfg: ClassicalExgConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        raise NotImplementedError("ClassicalExgDetector is implemented in phase P3.1.")

    def warmup(self, n: int = 10) -> None:
        raise NotImplementedError("ClassicalExgDetector is implemented in phase P3.1.")

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        raise NotImplementedError("ClassicalExgDetector is implemented in phase P3.1.")

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": 0,
            "imgsz": self.cfg.imgsz,
            "precision": "cpu",
            "weights_hash": "none",
            "license": "free",
        }
