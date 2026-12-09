"""Built-in Stage 2 (L2) leaf classifiers: `none`, `dummy_classifier`, and `passthrough_coffee`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import CLASSIFIERS
from leafbot.core.types import SpeciesResult


class NoneClassifierConfig(StrictConfig):
    """Disabled Stage 2 classifier (default for L1)."""

    type: Literal["none"] = "none"


@CLASSIFIERS.register("none", config_model=NoneClassifierConfig)
class NoneClassifier:
    """No-op Stage 2 classifier used when level == L1."""

    name = "none"
    config_model = NoneClassifierConfig

    def __init__(self, cfg: NoneClassifierConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        _ = cfg

    def warmup(self, n: int = 4) -> None:
        _ = n

    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]:
        _ = crops_bgr
        return []

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "demo": False}


class DummyClassifierConfig(StrictConfig):
    """Deterministic stub classifier for unit and pipeline scaffolding tests."""

    type: Literal["dummy_classifier"] = "dummy_classifier"
    species: Literal["coffee", "other", "uncertain"] = Field(
        default="coffee", description="Fixed species label emitted for every leaf crop."
    )
    species_conf: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Fixed calibrated probability in [0, 1]."
    )


@CLASSIFIERS.register("dummy_classifier", config_model=DummyClassifierConfig)
class DummyClassifier:
    """Deterministic L2 classifier plugin for testing layer gating and schema v2."""

    name = "dummy_classifier"
    config_model = DummyClassifierConfig

    def __init__(self, cfg: DummyClassifierConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        if cfg:
            self.cfg = DummyClassifierConfig.model_validate(cfg)

    def warmup(self, n: int = 4) -> None:
        _ = n

    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]:
        status: Literal["accepted", "rejected", "uncertain"] = (
            "accepted"
            if self.cfg.species == "coffee"
            else ("uncertain" if self.cfg.species == "uncertain" else "rejected")
        )
        reason = None if self.cfg.species == "coffee" else f"SPECIES_{self.cfg.species.upper()}"
        return [
            SpeciesResult(
                species=self.cfg.species,
                species_conf=float(self.cfg.species_conf),
                status=status,
                reason=reason,
                demo=False,
            )
            for _ in crops_bgr
        ]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "species": self.cfg.species,
            "species_conf": self.cfg.species_conf,
            "demo": False,
        }


class PassthroughCoffeeConfig(StrictConfig):
    """Demo-only Stage 2 classifier that labels every detected leaf as `coffee` (DEMO).

    Allows L3 leaf segmentation to run before the trained I2 coffee species classifier exists.
    Every emitted `SpeciesResult` has `species_conf=None` and `demo=True`.
    """

    type: Literal["passthrough_coffee"] = "passthrough_coffee"


@CLASSIFIERS.register("passthrough_coffee", config_model=PassthroughCoffeeConfig)
class PassthroughCoffeeClassifier:
    """Demo Stage 2 classifier: passes every leaf as `coffee` with `species_conf=None` (DEMO)."""

    name = "passthrough_coffee"
    config_model = PassthroughCoffeeConfig

    def __init__(self, cfg: PassthroughCoffeeConfig) -> None:
        self.cfg = cfg

    def load(self, cfg: dict[str, Any]) -> None:
        _ = cfg

    def warmup(self, n: int = 4) -> None:
        _ = n

    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]:
        return [
            SpeciesResult(
                species="coffee",
                species_conf=None,
                status="accepted",
                reason="DEMO_PASSTHROUGH",
                demo=True,
            )
            for _ in crops_bgr
        ]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "demo": True,
            "note": (
                "DEMO passthrough classifier (labels every leaf as coffee with species_conf=None)."
            ),
        }
