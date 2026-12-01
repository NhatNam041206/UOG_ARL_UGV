"""Unit tests for leafbot.core.config (P0.3 + P1.1 per-plugin strict config validation)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from leafbot.core.config import (
    PipelineConfig,
    apply_overrides,
    config_hash,
    load_config,
    parse_override,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_same_config_gives_same_hash(tmp_path: Path) -> None:
    """Identical resolved configs must produce identical SHA-256 hashes regardless of key order."""
    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"

    cfg_a.write_text(
        """
source:
  type: video
  width: 640
  height: 480
detector:
  type: classical_exg
  conf: 0.05
  imgsz: 640
""",
        encoding="utf-8",
    )
    cfg_b.write_text(
        """
# Reordered keys and comments
detector:
  imgsz: 640
  conf: 0.05
  type: classical_exg
source:
  height: 480
  width: 640
  type: video
""",
        encoding="utf-8",
    )

    loaded_a = load_config(cfg_a)
    loaded_b = load_config(cfg_b)

    assert loaded_a == loaded_b
    hash_a = config_hash(loaded_a)
    hash_b = config_hash(loaded_b)
    assert len(hash_a) == 64
    assert hash_a == hash_b


def test_override_changes_hash(tmp_path: Path) -> None:
    """Applying a `--set key=value` override must update the resolved model and change its hash."""
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        """
source:
  type: camera
  device: 0
preprocess:
  clahe: false
detector:
  type: yolo_ultralytics
  conf: 0.05
  imgsz: 640
sinks:
  - type: jsonl
    path: runs/
""",
        encoding="utf-8",
    )

    base = load_config(cfg_path)
    overridden = load_config(
        cfg_path,
        overrides=[
            "detector.conf=0.25",
            "preprocess.clahe=true",
            "sinks.0.path=runs/custom",
        ],
    )

    assert overridden.detector.model_dump()["conf"] == pytest.approx(0.25)
    assert overridden.preprocess.model_dump()["clahe"] is True
    assert overridden.sinks[0].model_dump()["path"] == "runs/custom"
    assert config_hash(base) != config_hash(overridden)


def test_default_pipeline_yaml_loads_cleanly() -> None:
    """The repository default pipeline config must validate as a PipelineConfig."""
    default_cfg = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
    cfg = load_config(default_cfg)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.source.model_dump()["width"] == 640
    assert cfg.source.model_dump()["height"] == 480
    assert cfg.detector.type == "yolo_ultralytics"
    assert len(cfg.sinks) == 3


def test_parse_override_types_and_errors() -> None:
    """parse_override converts YAML scalars and rejects malformed override strings."""
    assert parse_override("detector.imgsz=512") == (["detector", "imgsz"], 512)
    assert parse_override("preprocess.clahe=true") == (["preprocess", "clahe"], True)
    assert parse_override("postprocess.roi_mask=null") == (["postprocess", "roi_mask"], None)
    assert parse_override("detector.note=") == (["detector", "note"], "")
    assert parse_override("source.glob=*.jpg") == (["source", "glob"], "*.jpg")

    with pytest.raises(ValueError, match="expected 'key=value'"):
        parse_override("detector.imgsz")
    with pytest.raises(ValueError, match="key must not be empty"):
        parse_override("=123")
    with pytest.raises(ValueError, match="empty path segment"):
        parse_override("detector..conf=0.1")


def test_apply_overrides_does_not_mutate_input() -> None:
    """apply_overrides must leave the caller's mapping untouched."""
    original = {"detector": {"conf": 0.05}}
    updated = apply_overrides(original, ["detector.conf=0.3"])
    assert original["detector"]["conf"] == 0.05
    assert updated["detector"]["conf"] == 0.3


def test_unknown_top_level_key_rejected(tmp_path: Path) -> None:
    """Unknown top-level keys in PipelineConfig must raise ValidationError."""
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("unknown_stage:\n  foo: bar\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_cfg)


@pytest.mark.parametrize(
    ("stage", "typo_key"),
    [
        ("preprocess", "clhae"),
        ("postprocess", "min_bx_px"),
        ("confidence", "accept_treshold"),
        ("crops", "max_per_fram"),
    ],
)
def test_unknown_key_in_fixed_schema_stages_rejected(
    tmp_path: Path, stage: str, typo_key: str
) -> None:
    """Fixed-schema stages must forbid unknown keys in YAML and `--set` overrides."""
    cfg_path = tmp_path / f"{stage}_typo.yaml"
    cfg_path.write_text(f"{stage}:\n  {typo_key}: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match=typo_key):
        load_config(cfg_path)

    default_cfg = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
    with pytest.raises(ValidationError, match=typo_key):
        load_config(default_cfg, overrides=[f"{stage}.{typo_key}=0.9"])


@pytest.mark.parametrize(
    ("override", "typo_key"),
    [
        ("detector.cnf=0.3", "cnf"),
        ("source.devce=0", "devce"),
        ("roi.bogus=1", "bogus"),
        ("tracker.enbled=false", "enbled"),
        ("sinks.0.pth=runs/", "pth"),
        ("preprocess.clhae=true", "clhae"),
    ],
)
def test_unknown_key_in_plugin_parameterized_stages_rejected(override: str, typo_key: str) -> None:
    """Every plugin-parameterized stage must validate against its plugin's strict config model."""
    default_cfg = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
    with pytest.raises(ValidationError, match=typo_key):
        load_config(default_cfg, overrides=[override])


def test_unknown_plugin_name_rejected() -> None:
    """Selecting an unregistered plugin name must raise an error naming the plugin."""
    default_cfg = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
    with pytest.raises(KeyError, match="no_such_detector"):
        load_config(default_cfg, overrides=["detector.type=no_such_detector"])
