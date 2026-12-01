"""Baseline no-op / pass-through preprocessing plugin (P0)."""

from __future__ import annotations

from typing import Literal

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.quality import compute_quality_stats


class BasicPreprocessConfig(StrictConfig):
    """Strict configuration for the baseline `none` preprocessing plugin."""

    method: Literal["none"] = "none"
    clahe: bool = False
    white_balance: bool = False


@PREPROCESSORS.register("none", config_model=BasicPreprocessConfig)
class BasicPreprocessor:
    """Pass-through preprocessor that attaches cheap per-frame quality stats."""

    name = "none"
    config_model = BasicPreprocessConfig

    def __init__(self, cfg: BasicPreprocessConfig) -> None:
        self.cfg = cfg

    def process(self, frame: Frame) -> Frame:
        """Populate `frame.meta['quality']` and return the frame unchanged."""
        frame.meta["quality"] = compute_quality_stats(frame)
        return frame
