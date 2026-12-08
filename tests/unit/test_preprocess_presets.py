"""Unit tests for Stage 0 preprocessing presets (none/light/full/auto/custom)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.core.registry import PREPROCESSORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.preprocess.presets import PresetPreprocessConfig, PresetPreprocessor


def _make_frame(img: np.ndarray) -> Frame:
    return Frame(image=img, frame_id=1, timestamp=0.0, session_id="s1", camera_id="c0")


def _textured_mid_frame(brightness: int = 120) -> Frame:
    # Sharp checkerboard-like texture so blur_laplacian is high and mean_brightness is controlled.
    y, x = np.mgrid[0:120, 0:160]
    pattern = ((x // 8 + y // 8) % 2) * 40 - 20
    img = np.clip(brightness + pattern, 0, 255).astype(np.uint8)
    bgr = np.stack([img, np.clip(img + 10, 0, 255).astype(np.uint8), img], axis=-1)
    return _make_frame(bgr)


def test_preset_registered_and_config_validation() -> None:
    register_builtin_plugins()
    assert "preset" in PREPROCESSORS

    cfg = PresetPreprocessConfig(preset="auto")
    assert cfg.method == "preset"
    assert cfg.preset == "auto"

    with pytest.raises(ValidationError):
        PresetPreprocessConfig(preset="custom", steps=[])
    with pytest.raises(ValidationError):
        PresetPreprocessConfig(preset="invalid")  # type: ignore[arg-type]


def test_preset_none_light_full_and_custom() -> None:
    frame = _textured_mid_frame(120)

    p_none = PresetPreprocessor(PresetPreprocessConfig(preset="none"))
    out_none = p_none.process(frame)
    assert np.array_equal(out_none.image, frame.image)
    assert "quality" in out_none.meta
    assert out_none.meta["preprocess"] == "preset:none"

    p_light = PresetPreprocessor(PresetPreprocessConfig(preset="light"))
    out_light = p_light.process(frame)
    assert out_light.image.shape == frame.image.shape
    assert out_light.meta["preprocess"] == "preset:light"

    p_full = PresetPreprocessor(PresetPreprocessConfig(preset="full"))
    out_full = p_full.process(frame)
    assert out_full.image.shape == frame.image.shape
    assert out_full.meta["preprocess"] == "preset:full"

    p_custom = PresetPreprocessor(
        PresetPreprocessConfig(
            preset="custom",
            steps=[{"method": "grayworld"}, {"method": "clahe_lab", "clip_limit": 2.5}],
        )
    )
    out_custom = p_custom.process(frame)
    assert out_custom.image.shape == frame.image.shape
    assert out_custom.meta["preprocess"] == "preset:custom(grayworld+clahe_lab)"


def test_preset_auto_routes_by_quality_stats() -> None:
    p_auto = PresetPreprocessor(PresetPreprocessConfig(preset="auto"))

    # 1. Clean mid-tone sharp frame -> routes to none (identical pixels)
    clean = _textured_mid_frame(125)
    out_clean = p_auto.process(clean)
    assert np.array_equal(out_clean.image, clean.image)
    assert out_clean.meta["preprocess"] == "preset:auto->none"

    # 2. Dark frame (mean_brightness < 56) -> routes to auto_gamma+clahe_lab
    dark = _textured_mid_frame(35)
    out_dark = p_auto.process(dark)
    assert out_dark.meta["preprocess"] == "preset:auto->auto_gamma+clahe_lab"
    assert float(out_dark.image.mean()) > float(dark.image.mean())

    # 3. Severely overexposed patches (>77% pixels >= 250, mean still <= 232) -> clahe_lab
    over = _textured_mid_frame(100).image.copy()
    over[:96, :, :] = 255  # 80% overexposed, mean ~224 <= 232
    out_over = p_auto.process(_make_frame(over))
    assert out_over.meta["preprocess"] == "preset:auto->clahe_lab"

    # 4. Blurry mid-tone frame (blur_laplacian < 16) -> pass-through (don't amplify blur)
    blurry = np.full((120, 160, 3), 120, dtype=np.uint8)
    out_blur = p_auto.process(_make_frame(blurry))
    assert np.array_equal(out_blur.image, blurry)
    assert out_blur.meta["preprocess"] == "preset:auto->none_blurry"
