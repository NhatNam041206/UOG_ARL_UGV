"""Training-free LeafnessGuard (internal post-L1 / pre-L2 non-leaf FP filter).

Combines 5 switchable soft cues in [0, 1] via weighted logistic fusion:
  1. Calibrated detector score (`score_cal` / `score_raw`)
  2. Box geometric plausibility (`box_area_ratio`, `box_aspect_ratio`, border touches)
  3. Soft dual-zone foliar chromaticity (CIE Lab a*/b* green + yellow/rust-orange/brown
     union & wide HSV foliage band `H in [10, 95]` — never a hard green cutoff)
  4. Cheap sharpness/texture soft cue (`laplacian_var` + Sobel gradient magnitude)
  5. Temporal consistency (ByteTrack `min_hits` + per-track EMA of leafness score)

Default `enabled: False` keeps all existing v1 configs and L1 `schema: 1` outputs
byte-identical (`AC-L1-04` / `AC-GUARD-04`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from leafbot.confidence.photographic_cues import CUE_NAMES, normalise_cue, raw_cues
from leafbot.core.config import StrictConfig
from leafbot.core.registry import GUARDS
from leafbot.core.types import Detection, Frame


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class NoOpGuardConfig(StrictConfig):
    """Strict config for the pass-through `none` guard plugin."""

    type: Literal["none"] = "none"
    enabled: bool = False


@GUARDS.register("none", config_model=NoOpGuardConfig)
class NoOpGuard:
    """Pass-through guard that leaves detections untouched."""

    name = "none"
    config_model = NoOpGuardConfig

    def __init__(self, cfg: NoOpGuardConfig) -> None:
        self.cfg = cfg

    def evaluate(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        return detections

    def reset(self) -> None:
        return None


class LeafnessGuardConfig(StrictConfig):
    """Strict Pydantic configuration for the training-free `LeafnessGuard`."""

    type: Literal["leafness"] = "leafness"
    enabled: bool = False

    # Switchable component toggles
    use_detector_score: bool = Field(
        default=True, description="Include the calibrated detector score in the fusion."
    )
    use_box_plausibility: bool = Field(
        default=True, description="Include box area, aspect ratio and border-touch plausibility."
    )
    use_foliar_color: bool = Field(
        default=True, description="Include the soft Lab/HSV foliage colour cue."
    )
    use_texture_cue: bool = Field(
        default=True, description="Include the Laplacian and Sobel texture cue."
    )
    use_temporal: bool = Field(
        default=True, description="Use track hits (min_hits) and a per-track EMA of the score."
    )

    # Guard v2: flatness / photographic cue (default off, all weights zero)
    use_flatness_cue: bool = Field(
        default=False,
        description="Compute the flatness/photographic cues (drawings, prints, flat shapes).",
    )
    weight_flat_colorvar: float = Field(
        default=0.0, description="Fusion weight of the local colour variance cue."
    )
    weight_flat_edgesoft: float = Field(
        default=0.0, description="Fusion weight of the soft-edge share cue."
    )
    weight_flat_ncolors: float = Field(
        default=0.0, description="Fusion weight of the distinct-colour entropy cue."
    )
    weight_flat_shading: float = Field(
        default=0.0, description="Fusion weight of the low-frequency shading cue."
    )
    weight_flat_satent: float = Field(
        default=0.0, description="Fusion weight of the saturation entropy cue."
    )

    # Working crop size (kept small so 5 boxes stay well under 3 ms on CPU)
    crop_size: int = Field(
        default=64, ge=16, le=256, description="Side length of the working tile for colour/texture."
    )

    # Box plausibility soft parameters
    min_box_area_ratio: float = Field(default=0.004, ge=0.0, le=1.0)
    max_box_area_ratio: float = Field(default=0.92, gt=0.0, le=1.0)
    max_box_aspect_ratio: float = Field(default=4.5, ge=1.0)

    # Dual-zone foliar chromaticity (green + yellow/rust-orange/brown union)
    lab_a_green_max: float = Field(default=-4.0, ge=-128.0, le=127.0)
    lab_a_warm_max: float = Field(default=18.0, ge=-128.0, le=127.0)
    lab_b_warm_min: float = Field(default=10.0, ge=-128.0, le=127.0)
    hsv_h_min: int = Field(default=10, ge=0, le=179)
    hsv_h_max: int = Field(default=95, ge=0, le=179)
    hsv_s_min: int = Field(default=25, ge=0, le=255)
    hsv_v_min: int = Field(default=25, ge=0, le=255)
    color_midpoint: float = Field(default=0.22, ge=0.0, le=1.0)
    color_scale: float = Field(default=0.12, gt=0.0)

    # Cheap sharpness / texture reference values
    laplacian_ref: float = Field(default=120.0, ge=0.0)
    grad_ref: float = Field(default=28.0, ge=0.0)

    # Weighted logistic combination parameters (fit on train + negatives dev only)
    bias: float = Field(default=-3.0, description="Logistic bias of the fusion.")
    weight_detector: float = Field(default=3.0, description="Fusion weight of the detector score.")
    weight_box: float = Field(default=1.0, description="Fusion weight of box plausibility.")
    weight_color: float = Field(default=2.5, description="Fusion weight of the foliar colour cue.")
    weight_texture: float = Field(default=0.8, description="Fusion weight of the texture cue.")

    # Decision band thresholds
    tau_reject: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Score below this is rejected (NON_LEAF_GUARD).",
    )
    tau_accept: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Score below this (and above tau_reject) is uncertain (LOW_LEAFNESS).",
    )

    # Temporal consistency (ByteTrack min_hits + per-track EMA)
    min_hits: int = Field(
        default=2, ge=1, description="Track hits needed before a box can be accepted."
    )
    ema_alpha: float = Field(
        default=0.6, gt=0.0, le=1.0, description="Smoothing factor of the per-track score EMA."
    )

    @model_validator(mode="after")
    def _validate_thresholds(self) -> LeafnessGuardConfig:
        if self.tau_reject > self.tau_accept:
            raise ValueError(
                f"tau_reject ({self.tau_reject}) must be <= tau_accept ({self.tau_accept})."
            )
        if self.hsv_h_min > self.hsv_h_max:
            raise ValueError(
                f"hsv_h_min ({self.hsv_h_min}) must be <= hsv_h_max ({self.hsv_h_max})."
            )
        if self.min_box_area_ratio > self.max_box_area_ratio:
            raise ValueError(
                f"min_box_area_ratio ({self.min_box_area_ratio}) must be <= "
                f"max_box_area_ratio ({self.max_box_area_ratio})."
            )
        return self


@dataclass(frozen=True)
class LeafnessFeatures:
    """Soft component scores in [0, 1] and raw diagnostics for one detection box."""

    det_score: float
    box_score: float
    color_score: float
    texture_score: float
    raw_box_area_ratio: float
    raw_box_aspect_ratio: float
    raw_border_touches: int
    raw_lab_foliage_frac: float
    raw_hsv_foliage_frac: float
    raw_laplacian_var: float
    raw_grad_mag: float
    flat_cues: tuple[float, ...] = ()
    raw_flat_cues: tuple[float, ...] = ()


@dataclass(frozen=True)
class LeafnessVerdict:
    """Guard decision for one detection box."""

    leafness_score: float
    status: Literal["accepted", "uncertain", "rejected"]
    reason: str | None
    track_hits: int
    features: LeafnessFeatures


@GUARDS.register("leafness", config_model=LeafnessGuardConfig)
class LeafnessGuard:
    """Training-free soft leaf-ness guard placed between L1 confidence and L2/crops."""

    name = "leafness"
    config_model = LeafnessGuardConfig

    def __init__(self, cfg: LeafnessGuardConfig) -> None:
        self.cfg = cfg
        self._track_ema: dict[int, float] = {}

    def reset(self) -> None:
        """Clear per-track EMA leafness history."""
        self._track_ema.clear()

    @staticmethod
    def score_detector(det: Detection) -> float:
        """Return calibrated detector probability clipped to [0, 1]."""
        raw = det.score_cal if det.score_cal is not None else det.score_raw
        return float(min(1.0, max(0.0, float(raw))))

    def score_box_plausibility(
        self,
        box_xyxy: tuple[float, float, float, float],
        image_hw: tuple[int, int],
    ) -> tuple[float, float, float, int]:
        """Compute smooth box geometry plausibility in [0, 1] (area, aspect, borders)."""
        img_h, img_w = max(1, int(image_hw[0])), max(1, int(image_hw[1]))
        x1, y1, x2, y2 = box_xyxy
        bw = max(1.0, float(x2) - float(x1))
        bh = max(1.0, float(y2) - float(y1))

        area_ratio = float(min(1.0, (bw * bh) / float(img_h * img_w)))
        aspect = float(max(bw / bh, bh / bw))
        borders = int(x1 <= 1.0) + int(y1 <= 1.0) + int(x2 >= img_w - 1.0) + int(y2 >= img_h - 1.0)

        min_a = max(1e-6, float(self.cfg.min_box_area_ratio))
        low_area_s = _sigmoid((math.log10(max(1e-6, area_ratio)) - math.log10(min_a)) / 0.35)
        if area_ratio <= self.cfg.max_box_area_ratio:
            high_area_s = 1.0
        else:
            over = (area_ratio - self.cfg.max_box_area_ratio) / max(
                0.02, 1.0 - self.cfg.max_box_area_ratio
            )
            high_area_s = max(0.15, 1.0 - 0.85 * over)

        if aspect <= self.cfg.max_box_aspect_ratio:
            aspect_s = 1.0
        else:
            aspect_s = _sigmoid(-(aspect - self.cfg.max_box_aspect_ratio) / 1.5) * 2.0

        border_s = 1.0 if borders <= 2 else (0.75 if borders == 3 else 0.45)
        box_score = float(min(1.0, max(0.0, low_area_s * high_area_s * aspect_s * border_s)))
        return box_score, area_ratio, aspect, borders

    def _extract_working_tile(
        self,
        image_bgr: np.ndarray,
        box_xyxy: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        if image_bgr.size == 0 or image_bgr.ndim != 3:
            return None
        h, w = image_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(math.floor(box_xyxy[0]))))
        y1 = max(0, min(h - 1, int(math.floor(box_xyxy[1]))))
        x2 = max(x1 + 1, min(w, int(math.ceil(box_xyxy[2]))))
        y2 = max(y1 + 1, min(h, int(math.ceil(box_xyxy[3]))))
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        sz = int(self.cfg.crop_size)
        return cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_AREA)

    def score_foliar_color(self, tile_bgr: np.ndarray) -> tuple[float, float, float]:
        """Compute soft dual-zone foliar chromaticity score in [0, 1] (never a hard green veto).

        Covers green (`Lab a* < lab_a_green_max`) AND yellow/rust-orange/brown diseased foliage
        (`a* in [lab_a_green_max, lab_a_warm_max]` and `b* > lab_b_warm_min`), plus a wide HSV
        foliage hue band `H in [10, 95]`.
        """
        lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB)
        a_chan = lab[:, :, 1].astype(np.float32) - 128.0
        b_chan = lab[:, :, 2].astype(np.float32) - 128.0
        green_zone = (a_chan < self.cfg.lab_a_green_max) & (b_chan > -4.0)
        warm_diseased_zone = (
            (a_chan >= self.cfg.lab_a_green_max)
            & (a_chan <= self.cfg.lab_a_warm_max)
            & (b_chan > self.cfg.lab_b_warm_min)
        )
        lab_foliage_frac = float(np.mean(green_zone | warm_diseased_zone))

        hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        hsv_foliage_frac = float(
            np.mean(
                (s_ch >= self.cfg.hsv_s_min)
                & (v_ch >= self.cfg.hsv_v_min)
                & (h_ch >= self.cfg.hsv_h_min)
                & (h_ch <= self.cfg.hsv_h_max)
            )
        )

        # Union/max keeps yellow/rust/brown diseased leaves high while penalizing neutral/blue/pink
        foliar_frac = max(lab_foliage_frac, hsv_foliage_frac)
        score = _sigmoid((foliar_frac - self.cfg.color_midpoint) / self.cfg.color_scale)
        return float(score), lab_foliage_frac, hsv_foliage_frac

    def score_texture(self, tile_bgr: np.ndarray) -> tuple[float, float, float]:
        """Compute cheap Laplacian-variance + Sobel gradient magnitude soft cue in [0, 1]."""
        gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = float(np.mean(np.abs(gx) + np.abs(gy))) * 0.5

        lap_s = _sigmoid(math.log1p(max(0.0, lap_var)) - math.log1p(self.cfg.laplacian_ref))
        grad_s = _sigmoid((grad_mag - self.cfg.grad_ref) / 25.0)
        return float(0.5 * (lap_s + grad_s)), lap_var, grad_mag

    def extract_features(self, det: Detection, frame: Frame) -> LeafnessFeatures:
        """Extract all soft component scores for a single detection on `frame`."""
        det_score = self.score_detector(det) if self.cfg.use_detector_score else 0.5

        if self.cfg.use_box_plausibility and frame.image.size > 0:
            box_score, area_r, aspect_r, borders = self.score_box_plausibility(
                det.box_xyxy, frame.image.shape[:2]
            )
        else:
            box_score, area_r, aspect_r, borders = 0.5, 0.0, 1.0, 0

        tile = (
            self._extract_working_tile(frame.image, det.box_xyxy)
            if (self.cfg.use_foliar_color or self.cfg.use_texture_cue or self.cfg.use_flatness_cue)
            else None
        )

        if self.cfg.use_foliar_color and tile is not None:
            color_score, lab_f, hsv_f = self.score_foliar_color(tile)
        else:
            color_score, lab_f, hsv_f = 0.5, 0.0, 0.0

        if self.cfg.use_texture_cue and tile is not None:
            tex_score, lap_v, grad_m = self.score_texture(tile)
        else:
            tex_score, lap_v, grad_m = 0.5, 0.0, 0.0

        flat: tuple[float, ...] = ()
        raw_flat: tuple[float, ...] = ()
        if self.cfg.use_flatness_cue and tile is not None:
            raws = raw_cues(tile)
            raw_flat = tuple(round(raws[name], 5) for name in CUE_NAMES)
            flat = tuple(round(normalise_cue(name, raws[name]), 6) for name in CUE_NAMES)

        return LeafnessFeatures(
            det_score=round(det_score, 6),
            box_score=round(box_score, 6),
            color_score=round(color_score, 6),
            texture_score=round(tex_score, 6),
            raw_box_area_ratio=round(area_r, 6),
            raw_box_aspect_ratio=round(aspect_r, 4),
            raw_border_touches=borders,
            raw_lab_foliage_frac=round(lab_f, 4),
            raw_hsv_foliage_frac=round(hsv_f, 4),
            raw_laplacian_var=round(lap_v, 3),
            raw_grad_mag=round(grad_m, 3),
            flat_cues=flat,
            raw_flat_cues=raw_flat,
        )

    def combine_score(self, features: LeafnessFeatures) -> float:
        """Combine active soft component scores via weighted logistic fusion."""
        z = (
            float(self.cfg.bias)
            + float(self.cfg.weight_detector) * features.det_score
            + float(self.cfg.weight_box) * features.box_score
            + float(self.cfg.weight_color) * features.color_score
            + float(self.cfg.weight_texture) * features.texture_score
        )
        if features.flat_cues:
            flat_w = (
                self.cfg.weight_flat_colorvar,
                self.cfg.weight_flat_edgesoft,
                self.cfg.weight_flat_ncolors,
                self.cfg.weight_flat_shading,
                self.cfg.weight_flat_satent,
            )
            z += sum(float(w) * c for w, c in zip(flat_w, features.flat_cues, strict=True))
        return float(_sigmoid(z))

    def apply_temporal(
        self,
        raw_leafness: float,
        det: Detection,
        frame: Frame,
    ) -> tuple[float, int, bool]:
        """Update per-track EMA leafness and read ByteTrack `hits` if tracker metadata exists."""
        tracks_meta = frame.meta.get("tracks")
        if (
            not self.cfg.use_temporal
            or det.track_id is None
            or not isinstance(tracks_meta, dict)
            or det.track_id not in tracks_meta
        ):
            return raw_leafness, 1, False

        tid = int(det.track_id)
        tinfo = tracks_meta[tid]
        hits = int(tinfo.get("hits", 1))
        prev = self._track_ema.get(tid)
        alpha = float(self.cfg.ema_alpha)
        ema_val = raw_leafness if prev is None else (alpha * raw_leafness + (1.0 - alpha) * prev)
        self._track_ema[tid] = ema_val

        # Prune expired tracks absent from current tracker metadata
        if len(self._track_ema) > max(64, len(tracks_meta) * 2):
            active_ids = set(tracks_meta.keys())
            for stale_id in list(self._track_ema):
                if stale_id not in active_ids:
                    self._track_ema.pop(stale_id, None)

        return float(ema_val), hits, True

    def decide(
        self,
        leafness_score: float,
        track_hits: int,
        temporal_active: bool,
    ) -> tuple[Literal["accepted", "uncertain", "rejected"], str | None]:
        """Map soft leafness score & temporal hits into `accepted | uncertain | rejected`."""
        if leafness_score < self.cfg.tau_reject:
            return "rejected", "NON_LEAF_GUARD"
        if leafness_score < self.cfg.tau_accept:
            return "uncertain", "LOW_LEAFNESS"
        if temporal_active and track_hits < self.cfg.min_hits:
            return "uncertain", "UNSTABLE_TRACK"
        return "accepted", None

    def score_detection(self, det: Detection, frame: Frame) -> LeafnessVerdict:
        """Compute full `LeafnessVerdict` for a single detection without mutating `det`."""
        feats = self.extract_features(det, frame)
        raw_score = self.combine_score(feats)
        final_score, hits, temporal_active = self.apply_temporal(raw_score, det, frame)
        status, reason = self.decide(final_score, hits, temporal_active)
        return LeafnessVerdict(
            leafness_score=round(final_score, 6),
            status=status,
            reason=reason,
            track_hits=hits,
            features=feats,
        )

    def evaluate(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Apply `LeafnessGuard` in place to accepted L1 detections (no-op when disabled)."""
        if not self.cfg.enabled:
            return detections

        guard_diag: list[dict[str, Any]] = []
        for idx, det in enumerate(detections):
            if det.status != "accepted":
                continue
            verdict = self.score_detection(det, frame)
            det.status = verdict.status
            if verdict.reason is not None:
                det.reject_reason = verdict.reason
            guard_diag.append(
                {
                    "index": idx,
                    "track_id": det.track_id,
                    "leafness_score": verdict.leafness_score,
                    "status": verdict.status,
                    "reason": verdict.reason,
                    "track_hits": verdict.track_hits,
                }
            )
        frame.meta["guard"] = guard_diag
        return detections
