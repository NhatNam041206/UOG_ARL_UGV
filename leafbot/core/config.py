"""YAML configuration loading into Pydantic models, CLI overrides, and deterministic hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, model_validator

TModel = TypeVar("TModel", bound=BaseModel)


class StrictConfig(BaseModel):
    """Base configuration model for fixed-schema stages and concrete plugin configs."""

    model_config = ConfigDict(extra="forbid")


class PluginConfig(BaseModel):
    """Carrier model for plugin-parameterized stages before per-plugin strict validation.

    Concrete plugin configs inherit from `StrictConfig` (`extra="forbid"`). When a
    `PipelineConfig` is validated, each plugin stage is validated against the registered
    plugin's own strict config model so mistyped or unknown keys are rejected.
    """

    model_config = ConfigDict(extra="allow")


class SourceConfig(PluginConfig):
    """Base frame source stage configuration."""

    type: str = "camera"


class PreprocessConfig(PluginConfig):
    """Base preprocessing stage configuration."""

    method: str = "none"


class RoiConfig(PluginConfig):
    """Base region-of-interest stage configuration."""

    type: str = "full"


class DetectorConfig(PluginConfig):
    """Base swappable detector backend configuration."""

    type: str = "classical_exg"


class PostprocessConfig(StrictConfig):
    """Postprocessing filter and merging configuration."""

    min_box_px: int = Field(
        default=24, description="Drop boxes whose shorter side is below this (px)."
    )
    max_box_px: int | None = Field(default=None, description="Drop boxes larger than this (px).")
    roi_mask: str | None = None
    nms_iou: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="IoU threshold for non-maximum suppression.",
    )


class TrackerConfig(PluginConfig):
    """Base multi-object tracker configuration."""

    type: str = "bytetrack"
    enabled: bool = True


class ConfidenceConfig(StrictConfig):
    """Calibration and rejection threshold configuration."""

    calibrator: str | None = None
    accept_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Calibrated score at or above which a detection is accepted.",
    )


class GuardConfig(PluginConfig):
    """Optional post-L1 / pre-L2 leaf-ness guard configuration (default off)."""

    type: str = "leafness"
    enabled: bool = False


class CropsConfig(StrictConfig):
    """Crop selector configuration for downstream T2 classification."""

    max_per_frame: int = Field(default=5, description="Maximum crops passed downstream per frame.")
    pad: float = Field(default=0.1, description="Fractional padding added around each crop.")
    mask_background: bool = Field(
        default=False, description="Blank the background outside the leaf mask."
    )


class SinkConfig(PluginConfig):
    """Base output sink plugin configuration."""

    type: str


class PipelineConfig(BaseModel):
    """Top-level configuration for the unified Leafbot perception pipeline."""

    model_config = ConfigDict(extra="forbid")

    source: SerializeAsAny[SourceConfig] = Field(default_factory=SourceConfig)
    preprocess: SerializeAsAny[PreprocessConfig] = Field(default_factory=PreprocessConfig)
    roi: SerializeAsAny[RoiConfig] = Field(default_factory=RoiConfig)
    detector: SerializeAsAny[DetectorConfig] = Field(default_factory=DetectorConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    tracker: SerializeAsAny[TrackerConfig] = Field(default_factory=TrackerConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    guard: SerializeAsAny[GuardConfig] = Field(default_factory=GuardConfig)
    crops: CropsConfig = Field(default_factory=CropsConfig)
    sinks: list[SerializeAsAny[SinkConfig]] = Field(default_factory=list)
    mode: Literal["sync", "realtime"] = "sync"

    @model_validator(mode="after")
    def _validate_registered_plugin_configs(self) -> PipelineConfig:
        """Validate every plugin-parameterized stage against its plugin's strict config model."""
        from leafbot.core.registry import (
            DETECTORS,
            GUARDS,
            PREPROCESSORS,
            ROIS,
            SINKS,
            SOURCES,
            TRACKERS,
            register_builtin_plugins,
        )

        register_builtin_plugins()

        self.source = SOURCES.validate_config(  # type: ignore[assignment]
            self.source.type, self.source.model_dump()
        )
        self.preprocess = PREPROCESSORS.validate_config(  # type: ignore[assignment]
            self.preprocess.method, self.preprocess.model_dump()
        )
        self.roi = ROIS.validate_config(  # type: ignore[assignment]
            self.roi.type, self.roi.model_dump()
        )
        self.detector = DETECTORS.validate_config(  # type: ignore[assignment]
            self.detector.type, self.detector.model_dump()
        )
        self.tracker = TRACKERS.validate_config(  # type: ignore[assignment]
            self.tracker.type, self.tracker.model_dump()
        )
        self.guard = GUARDS.validate_config(  # type: ignore[assignment]
            self.guard.type, self.guard.model_dump()
        )
        self.sinks = [
            SINKS.validate_config(sink.type, sink.model_dump())  # type: ignore[misc]
            for sink in self.sinks
        ]
        return self


def parse_override(expr: str) -> tuple[list[str], Any]:
    """Parse a CLI `--set key=value` override expression into path segments and typed value."""
    if "=" not in expr:
        raise ValueError(f"Invalid override {expr!r}: expected 'key=value' format.")

    raw_key, raw_value = expr.split("=", 1)
    key = raw_key.strip()
    if not key:
        raise ValueError(f"Invalid override {expr!r}: key must not be empty.")

    segments = key.split(".")
    if any(not seg for seg in segments):
        raise ValueError(f"Invalid override {expr!r}: key contains empty path segment.")

    if raw_value == "":
        value: Any = ""
    else:
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError:
            value = raw_value
    return segments, value


def apply_overrides(data: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Return a deep copy of `data` with dotted `key=value` overrides applied in order."""
    merged: dict[str, Any] = copy.deepcopy(dict(data))
    for expr in overrides:
        segments, value = parse_override(expr)
        cursor: Any = merged
        for idx, segment in enumerate(segments[:-1]):
            next_segment = segments[idx + 1]
            if isinstance(cursor, dict):
                if segment not in cursor or cursor[segment] is None:
                    cursor[segment] = [] if next_segment.isdigit() else {}
                cursor = cursor[segment]
            elif isinstance(cursor, list):
                list_idx = _parse_list_index(segment, len(cursor), expr)
                cursor = cursor[list_idx]
            else:
                raise ValueError(
                    f"Cannot apply override {expr!r}: '{segment}' parent is not a container."
                )

        leaf = segments[-1]
        if isinstance(cursor, dict):
            cursor[leaf] = value
        elif isinstance(cursor, list):
            list_idx = _parse_list_index(leaf, len(cursor), expr)
            cursor[list_idx] = value
        else:
            raise ValueError(
                f"Cannot apply override {expr!r}: target parent for '{leaf}' is not a container."
            )
    return merged


def _parse_list_index(segment: str, length: int, expr: str) -> int:
    try:
        idx = int(segment)
    except ValueError as exc:
        raise ValueError(
            f"Cannot apply override {expr!r}: expected integer list index, got {segment!r}."
        ) from exc
    if idx < 0 or idx >= length:
        raise ValueError(
            f"Cannot apply override {expr!r}: list index {idx} out of range (len={length})."
        )
    return idx


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its top-level mapping."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected YAML mapping at top level of {cfg_path}, got {type(raw).__name__}."
        )
    return raw


def load_config(
    path: str | Path,
    model_cls: type[TModel] = PipelineConfig,  # type: ignore[assignment]
    overrides: Sequence[str] | None = None,
) -> TModel:
    """Load a YAML config into `model_cls`, applying optional `--set key=value` overrides."""
    raw = load_yaml(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    return model_cls.model_validate(raw)


def config_to_canonical_json(cfg: BaseModel | Mapping[str, Any]) -> str:
    """Serialize a resolved config model or mapping into canonical deterministic JSON."""
    payload = cfg.model_dump(mode="json") if isinstance(cfg, BaseModel) else dict(cfg)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(cfg: BaseModel | Mapping[str, Any]) -> str:
    """Compute the SHA-256 hex digest of a resolved configuration."""
    canonical = config_to_canonical_json(cfg)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
