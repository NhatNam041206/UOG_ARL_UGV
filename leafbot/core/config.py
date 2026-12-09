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


class PersistenceGateConfig(StrictConfig):
    """Temporal IoU confirmation gate (guard v2, default off; see `PersistenceGate`)."""

    enabled: bool = Field(default=False, description="Turn the persistence gate on or off.")
    iou_match: float = Field(
        default=0.5, ge=0.0, le=1.0, description="IoU needed to match a box to an existing track."
    )
    k: int = Field(default=4, ge=1, description="Hits needed inside the window to confirm a track.")
    n: int = Field(default=6, ge=1, description="Window length in processed frames (k of n).")
    grace: int = Field(
        default=2,
        ge=0,
        description="Missed frames tolerated before a confirmed track is dropped.",
    )
    enter_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="A track must reach this score once before it can be confirmed.",
    )
    stay_score: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Later frames of a track count as hits while the score stays at or above this.",
    )
    score_mode: Literal["frame", "mean_n"] = Field(
        default="frame",
        description="`frame` keeps the box score; `mean_n` shows the mean of the last n scores.",
    )
    rescue_low_score: bool = Field(
        default=True,
        description="Show a confirmed track's box when its score dips below accept (>= stay).",
    )
    hold_missing: bool = Field(
        default=False,
        description="Re-draw the last box of a confirmed track during the grace frames.",
    )

    @model_validator(mode="after")
    def _validate_gate(self) -> PersistenceGateConfig:
        if self.k > self.n:
            raise ValueError(f"k ({self.k}) must be <= n ({self.n}).")
        if self.stay_score > self.enter_score:
            raise ValueError(
                f"stay_score ({self.stay_score}) must be <= enter_score ({self.enter_score})."
            )
        return self


class BoxRefinerConfig(StrictConfig):
    """Soft foliage-blob box refinement (guard v2, default off; see `BoxRefiner`)."""

    enabled: bool = Field(default=False, description="Turn the box refiner on or off.")
    work_size: int = Field(default=96, ge=24, le=256, description="Longer side of the work tile.")
    purity_ok: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Keep the box when this share of it is foliage (high purity).",
    )
    pad_frac: float = Field(default=0.06, ge=0.0, le=0.5, description="Padding around the blob.")
    min_core_frac: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Minimum strong-green share of the box; below it the box is kept.",
    )
    grow_frac: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Growth of the green core over the yellow/rust/brown band (share of box side).",
    )
    min_blob_frac: float = Field(
        default=0.02, ge=0.0, le=1.0, description="Smallest blob (share of the tile) that counts."
    )
    min_refined_area_frac: float = Field(
        default=0.03,
        ge=0.0,
        le=1.0,
        description="Keep the original box when the refined area drops below this share.",
    )
    allow_split: bool = Field(
        default=True, description="Split into several boxes when blobs are far apart."
    )
    split_gap_frac: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Blobs further apart than this share of the box side become separate boxes.",
    )
    max_split: int = Field(default=3, ge=1, le=8, description="Largest number of boxes per box.")
    min_box_px: int = Field(default=24, ge=1, description="Shorter side of a refined box (px).")


class PersonSuppressorConfig(StrictConfig):
    """Optional COCO person detector used to reject or trim leaf boxes (default off)."""

    enabled: bool = Field(default=False, description="Turn the person suppressor on or off.")
    weights: str | None = Field(
        default=None, description="Path to the COCO person detector ONNX file."
    )
    imgsz: int = Field(default=320, ge=64, le=1280, description="Input size of the detector.")
    conf: float = Field(default=0.35, ge=0.0, le=1.0, description="Person score threshold.")
    every_n: int = Field(default=3, ge=1, description="Run the person detector every N frames.")
    trigger: Literal["always", "suspicious"] = Field(
        default="suspicious",
        description="`suspicious` runs only on frames with a large box or skin-coloured area.",
    )
    large_box_ratio: float = Field(default=0.12, ge=0.0, le=1.0)
    skin_frac_trigger: float = Field(default=0.25, ge=0.0, le=1.0)
    reject_cover: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Reject (PERSON) when this share of the leaf box lies inside a person box.",
    )
    shrink_cover: float = Field(
        default=0.12,
        ge=0.0,
        le=1.0,
        description="Cut the person away when the overlap is above this share of the leaf box.",
    )
    contain_person_frac: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Cut only when this share of the person box lies inside the leaf box.",
    )
    green_keep_frac: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Never reject as PERSON when the strong-green share of the box is above this.",
    )
    min_keep_frac: float = Field(
        default=0.1, ge=0.0, le=1.0, description="Smallest share of the box kept after cutting."
    )
    max_stale: int = Field(
        default=6, ge=0, description="Frames a person result is carried between detector runs."
    )
    intra_threads: int = Field(default=2, ge=1, le=16, description="CPU threads of the detector.")


class ClassifierConfig(PluginConfig):
    """Base Stage 2 (L2) leaf/species classifier configuration (default none)."""

    type: str = "none"


class SegmenterConfig(PluginConfig):
    """Base Stage 3 (L3) box-prompted leaf segmenter configuration (default none)."""

    type: str = "none"


class HealthConfig(PluginConfig):
    """Base Stage 4 (L4) health assessor configuration (default none / stub)."""

    type: str = "none"


class HeavyScheduleConfig(StrictConfig):
    """Synchronous per-track cache schedule for heavy L2-L4 stages."""

    every_n_frames: int = Field(
        default=15,
        ge=1,
        description="Re-run heavy L2-L4 stages on a tracked leaf every N frames.",
    )
    on_new_track: bool = Field(
        default=True,
        description="Run heavy L2-L4 stages immediately when a new track ID appears.",
    )
    max_leaves_per_frame: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum leaves processed by heavy stages per keyframe.",
    )
    cache_ttl_frames: int = Field(
        default=45,
        ge=1,
        description="Maximum frame age before a cached heavy-stage result expires.",
    )


class SinkConfig(PluginConfig):
    """Base output sink plugin configuration."""

    type: str


class PipelineConfig(BaseModel):
    """Top-level configuration for the unified Leafbot perception pipeline."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["L1", "L2", "L3", "L4"] = Field(
        default="L1",
        description="Pipeline depth level: L1 detect, L2 classify, L3 segment, L4 health.",
    )
    source: SerializeAsAny[SourceConfig] = Field(default_factory=SourceConfig)
    preprocess: SerializeAsAny[PreprocessConfig] = Field(default_factory=PreprocessConfig)
    roi: SerializeAsAny[RoiConfig] = Field(default_factory=RoiConfig)
    detector: SerializeAsAny[DetectorConfig] = Field(default_factory=DetectorConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    tracker: SerializeAsAny[TrackerConfig] = Field(default_factory=TrackerConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    guard: SerializeAsAny[GuardConfig] = Field(default_factory=GuardConfig)
    crops: CropsConfig = Field(default_factory=CropsConfig)
    persistence: PersistenceGateConfig = Field(default_factory=PersistenceGateConfig)
    refine: BoxRefinerConfig = Field(default_factory=BoxRefinerConfig)
    person: PersonSuppressorConfig = Field(default_factory=PersonSuppressorConfig)
    classifier: SerializeAsAny[ClassifierConfig] = Field(default_factory=ClassifierConfig)
    segmenter: SerializeAsAny[SegmenterConfig] = Field(default_factory=SegmenterConfig)
    health: SerializeAsAny[HealthConfig] = Field(default_factory=HealthConfig)
    schedule: HeavyScheduleConfig = Field(default_factory=HeavyScheduleConfig)
    sinks: list[SerializeAsAny[SinkConfig]] = Field(default_factory=list)
    mode: Literal["sync", "realtime"] = "sync"

    @model_validator(mode="after")
    def _validate_registered_plugin_configs(self) -> PipelineConfig:
        """Validate every plugin-parameterized stage and enforce L1-L4 layer dependencies."""
        from leafbot.core.registry import (
            CLASSIFIERS,
            DETECTORS,
            GUARDS,
            HEALTH,
            PREPROCESSORS,
            ROIS,
            SEGMENTERS,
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
        self.classifier = CLASSIFIERS.validate_config(  # type: ignore[assignment]
            self.classifier.type, self.classifier.model_dump()
        )
        self.segmenter = SEGMENTERS.validate_config(  # type: ignore[assignment]
            self.segmenter.type, self.segmenter.model_dump()
        )
        self.health = HEALTH.validate_config(  # type: ignore[assignment]
            self.health.type, self.health.model_dump()
        )
        self.sinks = [
            SINKS.validate_config(sink.type, sink.model_dump())  # type: ignore[misc]
            for sink in self.sinks
        ]

        # Enforce strict L1-L4 prerequisite & orphan-stage guards (pipeline_v2_design.md §1.2).
        has_cls = self.classifier.type != "none"
        has_seg = self.segmenter.type != "none"
        has_hlt = self.health.type != "none"

        if self.level in {"L2", "L3", "L4"} and not has_cls:
            raise ValueError(
                f"Stage classifier is required for level {self.level} "
                "(set classifier.type != 'none')."
            )
        if self.level in {"L3", "L4"} and not has_seg:
            raise ValueError(
                f"Stage segmenter is required for level {self.level} "
                "(set segmenter.type != 'none')."
            )
        if self.level == "L4" and not has_hlt:
            raise ValueError("Stage health is required for level L4 (set health.type != 'none').")

        if has_cls and self.level == "L1":
            raise ValueError(
                f"Orphan stage: classifier '{self.classifier.type}' requires level >= L2 "
                "(currently L1)."
            )
        if has_seg and (self.level in {"L1", "L2"} or not has_cls):
            raise ValueError(
                f"Orphan stage: segmenter '{self.segmenter.type}' requires classifier and "
                f"level >= L3 (currently {self.level})."
            )
        if has_hlt and (self.level != "L4" or not has_seg or not has_cls):
            raise ValueError(
                f"Orphan stage: health '{self.health.type}' requires classifier, segmenter, "
                f"and level == L4 (currently {self.level})."
            )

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
