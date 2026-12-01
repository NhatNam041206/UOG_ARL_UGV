"""Composite preprocessing plugin chaining two or more registered preprocessors (P7)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class ComposePreprocessConfig(StrictConfig):
    """Strict configuration for chaining multiple registered preprocessing steps (P7)."""

    method: Literal["compose"] = "compose"
    steps: list[dict[str, Any]] = Field(default_factory=list, min_length=1)

    @field_validator("steps")
    @classmethod
    def _validate_steps(cls, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from leafbot.core.registry import register_builtin_plugins

        register_builtin_plugins()
        validated: list[dict[str, Any]] = []
        for idx, step in enumerate(steps):
            if not isinstance(step, dict) or "method" not in step:
                raise ValueError(f"Compose step {idx} must be a mapping with a 'method' key.")
            method_name = str(step["method"])
            if method_name == "compose":
                raise ValueError("Nested 'compose' preprocessing steps are not allowed.")
            model = PREPROCESSORS.validate_config(method_name, step)
            validated.append(model.model_dump())
        return validated


@PREPROCESSORS.register("compose", config_model=ComposePreprocessConfig)
class ComposePreprocessor:
    """Apply a sequence of registered preprocessing plugins in order (P7)."""

    name = "compose"
    config_model = ComposePreprocessConfig

    def __init__(self, cfg: ComposePreprocessConfig) -> None:
        self.cfg = cfg
        self._children = [PREPROCESSORS.create(step["method"], step) for step in cfg.steps]

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply every child preprocessor's `transform_image` sequentially."""
        out = image_bgr
        for child in self._children:
            out = child.transform_image(out)
        return out

    def process(self, frame: Frame) -> Frame:
        """Compute input quality stats once and apply all child transforms sequentially."""
        meta = dict(frame.meta)
        meta["quality"] = compute_quality_stats(frame)
        meta["preprocess"] = "+".join(child.name for child in self._children)
        return Frame(
            image=self.transform_image(frame.image),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            meta=meta,
        )
