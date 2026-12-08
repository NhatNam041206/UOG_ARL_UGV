"""Named Stage 0 preprocessing presets (`none` / `light` / `full` / `auto` / `custom`)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from leafbot.core.config import StrictConfig
from leafbot.core.registry import PREPROCESSORS
from leafbot.core.types import Frame
from leafbot.preprocess.clahe import ClaheLabConfig, ClaheLabPreprocessor
from leafbot.preprocess.compose import ComposePreprocessConfig, ComposePreprocessor
from leafbot.preprocess.denoise import BilateralDenoiseConfig, BilateralDenoisePreprocessor
from leafbot.preprocess.gamma import AutoGammaConfig, AutoGammaPreprocessor
from leafbot.preprocess.quality import compute_quality_stats
from leafbot.preprocess.whitebalance import GrayWorldConfig, GrayWorldPreprocessor

PresetName = Literal["none", "light", "full", "auto", "custom"]


class PresetPreprocessConfig(StrictConfig):
    """Strict configuration for named Stage 0 preprocessing presets.

    Default `auto` routing thresholds are derived from the `wsl_v2` TRAIN split
    (`n = 3,519` images) 0.5% / 99.5% / 1% quality-stat tails so clean daytime
    and white-background leaf frames pass through untouched while genuine
    extreme-exposure frames are enhanced.
    """

    method: Literal["preset"] = "preset"
    preset: PresetName = Field(
        default="none",
        description=(
            "Named Stage 0 preset: none, light (gray-world + auto-gamma), "
            "full (gray-world + CLAHE + bilateral), auto (quality-routed), or custom."
        ),
    )
    steps: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Ordered list of preprocess step dicts (required only when preset='custom').",
    )
    dark_brightness: float = Field(
        default=56.0,
        ge=0.0,
        le=255.0,
        description="Auto preset lower mean-brightness threshold triggering auto-gamma + CLAHE.",
    )
    bright_brightness: float = Field(
        default=232.0,
        ge=0.0,
        le=255.0,
        description="Auto preset upper mean-brightness threshold triggering auto-gamma + CLAHE.",
    )
    overexposed_frac: float = Field(
        default=0.77,
        ge=0.0,
        le=1.0,
        description="Auto preset overexposed pixel fraction triggering CLAHE.",
    )
    blur_laplacian: float = Field(
        default=16.0,
        ge=0.0,
        description="Auto preset minimum Laplacian variance below which frames skip enhancement.",
    )

    @model_validator(mode="after")
    def _validate_custom_steps(self) -> PresetPreprocessConfig:
        if self.preset == "custom":
            if not self.steps:
                raise ValueError("Preset 'custom' requires a non-empty 'steps' list.")
            # Reuse ComposePreprocessConfig strict step validation.
            ComposePreprocessConfig(steps=self.steps)
        elif self.steps:
            raise ValueError(f"Preset {self.preset!r} does not accept custom 'steps'.")
        return self


@PREPROCESSORS.register("preset", config_model=PresetPreprocessConfig)
class PresetPreprocessor:
    """Stage 0 preprocessor supporting `none`, `light`, `full`, `auto`, and `custom` presets."""

    name = "preset"
    config_model = PresetPreprocessConfig

    def __init__(self, cfg: PresetPreprocessConfig) -> None:
        self.cfg = cfg
        self._grayworld = GrayWorldPreprocessor(GrayWorldConfig())
        self._auto_gamma = AutoGammaPreprocessor(AutoGammaConfig())
        self._clahe = ClaheLabPreprocessor(ClaheLabConfig())
        self._bilateral = BilateralDenoisePreprocessor(BilateralDenoiseConfig())
        self._custom: ComposePreprocessor | None = (
            ComposePreprocessor(ComposePreprocessConfig(steps=cfg.steps))
            if cfg.preset == "custom"
            else None
        )

    def _apply_auto(
        self, image_bgr: np.ndarray, quality: dict[str, float]
    ) -> tuple[np.ndarray, str]:
        mean_b = quality["mean_brightness"]
        overexp = quality["overexposed_frac"]
        blur = quality["blur_laplacian"]

        if mean_b < self.cfg.dark_brightness or mean_b > self.cfg.bright_brightness:
            out = self._auto_gamma.transform_image(image_bgr)
            out = self._clahe.transform_image(out)
            return out, "preset:auto->auto_gamma+clahe_lab"
        if overexp > self.cfg.overexposed_frac:
            return self._clahe.transform_image(image_bgr), "preset:auto->clahe_lab"
        if blur < self.cfg.blur_laplacian:
            return image_bgr.copy(), "preset:auto->none_blurry"
        return image_bgr.copy(), "preset:auto->none"

    def transform_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Transform a single BGR image according to the configured preset."""
        preset = self.cfg.preset
        if preset == "none":
            return image_bgr.copy()
        if preset == "light":
            out = self._grayworld.transform_image(image_bgr)
            return self._auto_gamma.transform_image(out)
        if preset == "full":
            out = self._grayworld.transform_image(image_bgr)
            out = self._clahe.transform_image(out)
            return self._bilateral.transform_image(out)
        if preset == "custom":
            assert self._custom is not None
            return self._custom.transform_image(image_bgr)
        # preset == "auto"
        dummy_frame = Frame(image=image_bgr, frame_id=0, timestamp=0.0, session_id="", camera_id="")
        out, _ = self._apply_auto(image_bgr, compute_quality_stats(dummy_frame))
        return out

    def process(self, frame: Frame) -> Frame:
        """Apply the configured preset and attach `quality` and `preprocess` metadata."""
        quality = compute_quality_stats(frame)
        preset = self.cfg.preset
        if preset == "auto":
            out_img, label = self._apply_auto(frame.image, quality)
        elif preset == "custom":
            assert self._custom is not None
            out_img = self._custom.transform_image(frame.image)
            chain = "+".join(child.name for child in self._custom._children)
            label = f"preset:custom({chain})"
        else:
            out_img = self.transform_image(frame.image)
            label = f"preset:{preset}"

        meta = dict(frame.meta)
        meta["quality"] = quality
        meta["preprocess"] = label
        return Frame(
            image=out_img,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            meta=meta,
        )
