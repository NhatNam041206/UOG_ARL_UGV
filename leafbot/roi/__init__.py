"""Region-of-interest (ROI) plugins: full (R0), static (R1), vegetation (R2), tiling (R4)."""

from __future__ import annotations

from leafbot.roi.full import FullRoi, FullRoiConfig
from leafbot.roi.static import StaticRoi, StaticRoiConfig
from leafbot.roi.tiling import TilingRoi, TilingRoiConfig, compute_tile_spans
from leafbot.roi.vegetation import VegetationRoi, VegetationRoiConfig

__all__ = [
    "FullRoi",
    "FullRoiConfig",
    "StaticRoi",
    "StaticRoiConfig",
    "TilingRoi",
    "TilingRoiConfig",
    "VegetationRoi",
    "VegetationRoiConfig",
    "compute_tile_spans",
]
