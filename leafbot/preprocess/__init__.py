"""Preprocessing plugins (P0-P7) and training/inference dataset-transform helpers."""

from __future__ import annotations

from leafbot.preprocess.basic import BasicPreprocessConfig, BasicPreprocessor
from leafbot.preprocess.clahe import ClaheLabConfig, ClaheLabPreprocessor
from leafbot.preprocess.compose import ComposePreprocessConfig, ComposePreprocessor
from leafbot.preprocess.dataset_transform import (
    PrerenderResult,
    build_image_transform,
    prerender_dataset_copy,
)
from leafbot.preprocess.denoise import BilateralDenoiseConfig, BilateralDenoisePreprocessor
from leafbot.preprocess.exg_mask import (
    ExgMaskPreprocessConfig,
    ExgMaskPreprocessor,
    compute_vegetation_mask,
)
from leafbot.preprocess.gamma import AutoGammaConfig, AutoGammaPreprocessor
from leafbot.preprocess.presets import PresetPreprocessConfig, PresetPreprocessor
from leafbot.preprocess.retinex import MsrcrConfig, MsrcrPreprocessor
from leafbot.preprocess.whitebalance import GrayWorldConfig, GrayWorldPreprocessor

__all__ = [
    "AutoGammaConfig",
    "AutoGammaPreprocessor",
    "BasicPreprocessConfig",
    "BasicPreprocessor",
    "BilateralDenoiseConfig",
    "BilateralDenoisePreprocessor",
    "ClaheLabConfig",
    "ClaheLabPreprocessor",
    "ComposePreprocessConfig",
    "ComposePreprocessor",
    "ExgMaskPreprocessConfig",
    "ExgMaskPreprocessor",
    "GrayWorldConfig",
    "GrayWorldPreprocessor",
    "MsrcrConfig",
    "MsrcrPreprocessor",
    "PresetPreprocessConfig",
    "PresetPreprocessor",
    "PrerenderResult",
    "build_image_transform",
    "compute_vegetation_mask",
    "prerender_dataset_copy",
]
