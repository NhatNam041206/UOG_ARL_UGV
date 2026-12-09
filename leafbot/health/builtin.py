"""Built-in Stage 4 (L4) health stubs: `none` and `dummy_health` (L4 disease remains a stub)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from leafbot.core.config import StrictConfig
from leafbot.core.registry import HEALTH
from leafbot.core.types import DiseaseResult, HealthResult, SeverityResult


class NoneHealthConfig(StrictConfig):
    """Disabled Stage 4 health assessor (default for L1-L3)."""

    type: Literal["none"] = "none"


@HEALTH.register("none", config_model=NoneHealthConfig)
class NoneHealthAssessor:
    """No-op Stage 4 health assessor."""

    name = "none"
    config_model = NoneHealthConfig

    def __init__(self, cfg: NoneHealthConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        _ = cfg

    def warmup(self, n: int = 2) -> None:
        _ = n

    def assess(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
        leaf_masks: Sequence[np.ndarray],
    ) -> list[HealthResult]:
        _ = frame_bgr, boxes_xyxy, leaf_masks
        return []

    def info(self) -> dict[str, Any]:
        return {"name": self.name}


class DummyHealthConfig(StrictConfig):
    """Stub Stage 4 health assessor for L4 pipeline scaffolding tests."""

    type: Literal["dummy_health"] = "dummy_health"


@HEALTH.register("dummy_health", config_model=DummyHealthConfig)
class DummyHealthAssessor:
    """Deterministic L4 health stub returning healthy / grade 0."""

    name = "dummy_health"
    config_model = DummyHealthConfig

    def __init__(self, cfg: DummyHealthConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        _ = cfg

    def warmup(self, n: int = 2) -> None:
        _ = n

    def assess(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
        leaf_masks: Sequence[np.ndarray],
    ) -> list[HealthResult]:
        _ = frame_bgr, leaf_masks
        out: list[HealthResult] = []
        for _ in boxes_xyxy:
            dis = DiseaseResult(
                diseases=["healthy"],
                scores={"healthy": 1.0},
                disease_conf=1.0,
                status="accepted",
                reason="STUB",
            )
            sev = SeverityResult(
                severity_pct=0.0,
                severity_grade=0,
                lesion_area_px=0,
                status="accepted",
                reason="STUB",
            )
            out.append(HealthResult(disease=dis, severity=sev, status="accepted", reason="STUB"))
        return out

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "stub": True}
