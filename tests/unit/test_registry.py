"""Unit tests for stage registries and plugin config validation (P1.1)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from leafbot.core.config import StrictConfig
from leafbot.core.registry import (
    DETECTORS,
    PREPROCESSORS,
    ROIS,
    SINKS,
    SOURCES,
    TRACKERS,
    Registry,
    register_builtin_plugins,
)


def test_registry_register_lookup_and_errors() -> None:
    """Registry must support decorator registration, lookup, duplicate/missing errors."""
    reg: Registry[object] = Registry("test_stage")

    class MyCfg(StrictConfig):
        type: str = "alpha"
        scale: float = 1.0

    @reg.register("alpha", config_model=MyCfg)
    class AlphaPlugin:
        def __init__(self, cfg: MyCfg) -> None:
            self.cfg = cfg

    assert "alpha" in reg
    assert reg.names() == ["alpha"]
    assert reg.get("alpha") is AlphaPlugin

    inst = reg.create("alpha", {"type": "alpha", "scale": 2.5})
    assert isinstance(inst, AlphaPlugin)
    assert inst.cfg.scale == 2.5

    # Unknown lookup fails with KeyError naming available plugins
    with pytest.raises(KeyError, match="missing_plugin"):
        reg.get("missing_plugin")

    # Duplicate registration fails unless overwrite=True
    with pytest.raises(ValueError, match="already registered"):

        @reg.register("alpha")
        class DuplicatePlugin:
            pass

    # Unknown config key fails against plugin's strict config_model
    with pytest.raises(ValidationError, match="scle"):
        reg.validate_config("alpha", {"type": "alpha", "scle": 2.0})


def test_builtin_stage_registries_populated() -> None:
    """All six P1.1 stage registries must be populated with built-in plugins."""
    register_builtin_plugins()
    for name in ("image", "folder", "video", "camera", "replay"):
        assert name in SOURCES
    assert "none" in PREPROCESSORS
    assert "full" in ROIS
    assert "dummy" in DETECTORS
    assert "none" in TRACKERS
    assert "bytetrack" in TRACKERS
    for name in ("jsonl", "overlay", "video_writer", "mqtt"):
        assert name in SINKS
