"""Deterministic dummy leaf detector plugin for pipeline testing and smoke checks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame


class DummyDetectorConfig(StrictConfig):
    """Strict configuration for the deterministic dummy detector."""

    type: Literal["dummy"] = "dummy"
    weights: str | None = None
    imgsz: int = 640
    conf: float = 0.05
    boxes: list[tuple[float, float, float, float]] = Field(
        default_factory=lambda: [
            (120.0, 100.0, 260.0, 220.0),
            (340.0, 160.0, 480.0, 300.0),
        ]
    )
    scores: list[float] = Field(default_factory=lambda: [0.92, 0.35])


@DETECTORS.register("dummy", config_model=DummyDetectorConfig)
class DummyDetector:
    """Detector returning fixed boxes clamped to frame bounds (for P1 tests and demos)."""

    name = "dummy"
    config_model = DummyDetectorConfig

    def __init__(self, cfg: DummyDetectorConfig) -> None:
        self.cfg = cfg
        self._loaded = False

    def load(self, cfg: dict[str, Any]) -> None:
        """Validate config and mark detector ready."""
        if cfg:
            self.cfg = DummyDetectorConfig.model_validate(cfg)
        self._loaded = True

    def warmup(self, n: int = 10) -> None:
        """No-op warmup for dummy detector."""
        _ = n

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Return fixed detections (clamped to each frame's dimensions) above raw `conf`."""
        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            dets: list[Detection] = []
            for idx, box in enumerate(self.cfg.boxes):
                score = self.cfg.scores[idx] if idx < len(self.cfg.scores) else 0.9
                if score < self.cfg.conf:
                    continue
                x1 = max(0.0, min(float(w), float(box[0])))
                y1 = max(0.0, min(float(h), float(box[1])))
                x2 = max(0.0, min(float(w), float(box[2])))
                y2 = max(0.0, min(float(h), float(box[3])))
                if x2 > x1 and y2 > y1:
                    dets.append(Detection(box_xyxy=(x1, y1, x2, y2), score_raw=float(score)))
            outputs.append(dets)
        return outputs

    def info(self) -> dict[str, Any]:
        """Return detector metadata."""
        return {
            "name": self.name,
            "params": 0,
            "imgsz": self.cfg.imgsz,
            "precision": "none",
            "weights_hash": "none",
            "license": "internal-test",
        }
