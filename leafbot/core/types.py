"""Shared dataclasses and protocol interfaces (Frame, Detection, FrameResult, stage protocols)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np


@dataclass
class Frame:
    """Single video/image frame flowing through the perception pipeline."""

    image: np.ndarray  # HxWx3 BGR uint8, original resolution (e.g. 640x480)
    frame_id: int
    timestamp: float
    session_id: str
    camera_id: str
    meta: dict[str, Any] = field(default_factory=dict)  # quality stats filled by Preprocess


@dataclass(frozen=True)
class SpeciesResult:
    """Per-leaf output of Stage 2 (L2) leaf/species classifier."""

    species: Literal["coffee", "other", "uncertain"]
    species_conf: float | None = None
    ood_score: float | None = None
    status: Literal["accepted", "rejected", "uncertain"] = "accepted"
    reason: str | None = None
    demo: bool = False


@dataclass(frozen=True)
class MaskResult:
    """Per-leaf output of Stage 3 (L3) box-prompted leaf instance segmenter."""

    mask: np.ndarray  # HxW bool full-frame mask
    leaf_area_px: int
    mask_quality: float
    polygon: list[list[float]] | None = None
    rle: dict[str, Any] | None = None
    status: Literal["accepted", "uncertain", "rejected"] = "accepted"
    reason: str | None = None


@dataclass(frozen=True)
class DiseaseResult:
    """Per-leaf output of Stage 4a disease classifier (L4 stub)."""

    diseases: list[str]
    scores: dict[str, float]
    disease_conf: float
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None


@dataclass(frozen=True)
class SeverityResult:
    """Per-leaf output of Stage 4b severity estimator (BRACOL native grade 0-4)."""

    severity_pct: float | None = None
    severity_grade: int | None = None
    severity_scale: str = "bracol_native_0_4"
    lesion_area_px: int | None = None
    ordinal_grade: int | None = None
    glare_frac: float = 0.0
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None


@dataclass(frozen=True)
class HealthResult:
    """Per-leaf composite output of Stage 4 (L4) health assessor."""

    disease: DiseaseResult
    severity: SeverityResult
    status: Literal["accepted", "uncertain"] = "accepted"
    reason: str | None = None


@dataclass
class Detection:
    """Single leaf detection in original full-frame pixel coordinates."""

    box_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) original image pixels
    score_raw: float  # backend's own raw score
    score_cal: float | None = None  # calibrated probability
    mask: np.ndarray | None = None  # HxW bool, if backend or segmenter supports masks
    track_id: int | None = None
    truncated: bool = False
    status: str = "accepted"  # "accepted" | "uncertain" | "rejected"
    reject_reason: str | None = None
    species: SpeciesResult | None = None
    mask_result: MaskResult | None = None
    health: HealthResult | None = None
    heavy_cache_age: int | None = None


@dataclass
class RoiCrop:
    """A cropped/tiled view produced by an ROI plugin along with its full-frame offset."""

    frame: Frame
    offset_xy: tuple[float, float] = (0.0, 0.0)


@dataclass
class FrameResult:
    """Complete output of one frame passing through all pipeline stages."""

    frame: Frame
    detections: list[Detection]
    frame_status: str  # "ok" | "rejected"
    frame_reject_reason: str | None
    timings_ms: dict[str, float]  # per-stage latencies in milliseconds
    backend: str  # e.g. "yolo26n@sha256:ab12.." or "dummy"
    crops: list[np.ndarray] = field(default_factory=list)
    level: Literal["L1", "L2", "L3", "L4"] = "L1"
    classifier_name: str | None = None
    segmenter_name: str | None = None
    health_name: str | None = None


class FrameSource(Protocol):
    """Protocol implemented by all registered frame source plugins."""

    name: str

    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


class Preprocessor(Protocol):
    """Protocol implemented by all registered image preprocessing plugins."""

    name: str

    def process(self, frame: Frame) -> Frame: ...


class RoiProcessor(Protocol):
    """Protocol implemented by all registered ROI plugins."""

    name: str

    def extract(self, frame: Frame) -> list[RoiCrop]: ...

    def remap(
        self,
        crop_detections: list[list[Detection]],
        crops: list[RoiCrop],
        orig_frame: Frame,
    ) -> list[Detection]: ...


class Detector(Protocol):
    """Protocol implemented by all registered leaf detector backends."""

    name: str

    def load(self, cfg: dict[str, Any]) -> None: ...

    def warmup(self, n: int = 10) -> None: ...

    def detect(self, frames: list[Frame]) -> list[list[Detection]]: ...

    def info(self) -> dict[str, Any]: ...


class Tracker(Protocol):
    """Protocol implemented by all registered multi-object tracker plugins."""

    name: str

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]: ...

    def reset(self) -> None: ...


class LeafClassifier(Protocol):
    """Protocol implemented by all registered Stage 2 (L2) leaf classifier plugins."""

    name: str

    def load(self, cfg: dict[str, Any]) -> None: ...

    def warmup(self, n: int = 4) -> None: ...

    def classify(self, crops_bgr: Sequence[np.ndarray]) -> list[SpeciesResult]: ...

    def info(self) -> dict[str, Any]: ...


class LeafSegmenter(Protocol):
    """Protocol implemented by all registered Stage 3 (L3) box-prompted segmenter plugins."""

    name: str

    def load(self, cfg: dict[str, Any]) -> None: ...

    def warmup(self, n: int = 2) -> None: ...

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
    ) -> list[MaskResult]: ...

    def info(self) -> dict[str, Any]: ...


class HealthAssessor(Protocol):
    """Protocol implemented by all registered Stage 4 (L4) health assessor plugins."""

    name: str

    def load(self, cfg: dict[str, Any]) -> None: ...

    def warmup(self, n: int = 2) -> None: ...

    def assess(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: Sequence[tuple[float, float, float, float]],
        leaf_masks: Sequence[np.ndarray],
    ) -> list[HealthResult]: ...

    def info(self) -> dict[str, Any]: ...


class Sink(Protocol):
    """Protocol implemented by all registered pipeline output sink plugins."""

    name: str

    def write(self, result: FrameResult) -> None: ...

    def close(self) -> None: ...
