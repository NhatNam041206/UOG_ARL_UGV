"""Test-time augmentation detector wrapper (T0/T1: horizontal flip + WBF/NMS merge, P5.3)."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field, field_validator

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Detection, Frame
from leafbot.postprocess.merge import merge_detections


class FlipAugConfig(StrictConfig):
    """Strict training flip-augmentation config schema for F0-F3 (`configs/train/f*.yaml`)."""

    name: Literal["F0", "F1", "F2", "F3"]
    description: str
    fliplr: float = Field(ge=0.0, le=1.0)
    flipud: float = Field(ge=0.0, le=1.0)
    rot90: bool = False
    rot90_p: float = Field(default=0.0, ge=0.0, le=1.0)
    degrees: float = Field(default=0.0, ge=0.0, le=180.0)


class TtaDetectorConfig(StrictConfig):
    """Strict configuration for the Test-Time Augmentation (TTA) detector wrapper."""

    type: Literal["tta"] = "tta"
    base_detector: dict[str, Any] = Field(
        default_factory=lambda: {"type": "classical_exg", "variant": "exg_otsu"}
    )
    enabled: bool = True
    horizontal_flip: bool = True
    merge_method: Literal["wbf", "nms"] = "wbf"
    merge_iou: float = Field(default=0.55, gt=0.0, le=1.0)

    @field_validator("base_detector")
    @classmethod
    def _validate_base_detector(cls, raw: dict[str, Any]) -> dict[str, Any]:
        register_builtin_plugins()
        if not isinstance(raw, dict) or "type" not in raw:
            raise ValueError("base_detector must be a mapping containing a 'type' key.")
        det_type = str(raw["type"])
        if det_type == "tta":
            raise ValueError("Nested 'tta' base_detector is not allowed.")
        validated = DETECTORS.validate_config(det_type, raw)
        return validated.model_dump()


def flip_frame_horizontal(frame: Frame) -> Frame:
    """Return a copy of `frame` with its BGR image mirrored left-to-right."""
    flipped_img = cv2.flip(frame.image, 1)
    meta = dict(frame.meta)
    meta["tta_flipped_h"] = True
    return Frame(
        image=flipped_img,
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        session_id=frame.session_id,
        camera_id=frame.camera_id,
        meta=meta,
    )


def unflip_box_horizontal(
    box_xyxy: tuple[float, float, float, float],
    width: int,
) -> tuple[float, float, float, float]:
    """Mirror `(x1, y1, x2, y2)` horizontally back to original image coordinates."""
    w = float(width)
    x1 = max(0.0, min(w, w - float(box_xyxy[2])))
    x2 = max(0.0, min(w, w - float(box_xyxy[0])))
    return (x1, float(box_xyxy[1]), x2, float(box_xyxy[3]))


def unflip_detections_horizontal(
    detections: list[Detection],
    width: int,
) -> list[Detection]:
    """Mirror a list of detections (boxes and optional boolean masks) back to original space."""
    unflipped: list[Detection] = []
    for det in detections:
        box = unflip_box_horizontal(det.box_xyxy, width)
        mask: np.ndarray | None = None
        if det.mask is not None:
            mask = np.ascontiguousarray(det.mask[:, ::-1])
        unflipped.append(
            Detection(
                box_xyxy=box,
                score_raw=det.score_raw,
                score_cal=det.score_cal,
                mask=mask,
                track_id=det.track_id,
                truncated=det.truncated,
                status=det.status,
                reject_reason=det.reject_reason,
            )
        )
    return unflipped


@DETECTORS.register("tta", config_model=TtaDetectorConfig)
class TtaDetector:
    """Detector wrapper implementing T0 (pass-through) and T1 (original + hflip + WBF/NMS)."""

    name = "tta"
    config_model = TtaDetectorConfig

    def __init__(self, cfg: TtaDetectorConfig) -> None:
        self.cfg = cfg
        base_type = str(cfg.base_detector["type"])
        self._base: Any = DETECTORS.create(base_type, cfg.base_detector)
        self.name = f"tta({self._base.name})"

    def load(self, cfg: dict[str, Any]) -> None:
        """Load the wrapped base detector with its validated config."""
        if cfg:
            self.cfg = TtaDetectorConfig.model_validate(cfg)
            base_type = str(self.cfg.base_detector["type"])
            self._base = DETECTORS.create(base_type, self.cfg.base_detector)
            self.name = f"tta({self._base.name})"
        self._base.load(dict(self.cfg.base_detector))

    def warmup(self, n: int = 10) -> None:
        """Warm up the wrapped base detector."""
        self._base.warmup(n)

    def detect_views(
        self,
        frame: Frame,
    ) -> tuple[list[Detection], list[Detection], list[Detection], list[Detection]]:
        """Run original and horizontally flipped views and return all intermediate lists.

        Returns `(orig_dets, raw_flipped_dets, unflipped_dets, merged_dets)`.
        """
        orig_dets: list[Detection] = self._base.detect([frame])[0]
        if not self.cfg.enabled or not self.cfg.horizontal_flip:
            return orig_dets, [], [], list(orig_dets)

        width = int(frame.image.shape[1])
        flipped_frame = flip_frame_horizontal(frame)
        raw_flipped_dets: list[Detection] = self._base.detect([flipped_frame])[0]
        unflipped_dets = unflip_detections_horizontal(raw_flipped_dets, width)
        merged_dets = merge_detections(
            orig_dets + unflipped_dets,
            method=self.cfg.merge_method,
            iou_threshold=self.cfg.merge_iou,
            num_models=2,
        )
        return orig_dets, raw_flipped_dets, unflipped_dets, merged_dets

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Detect leaves with T0 (off) or T1 (original + horizontal flip merged via WBF/NMS)."""
        if not frames:
            return []
        if not self.cfg.enabled or not self.cfg.horizontal_flip:
            return list(self._base.detect(frames))

        orig_batch: list[list[Detection]] = self._base.detect(frames)
        flipped_frames = [flip_frame_horizontal(frame) for frame in frames]
        flip_batch: list[list[Detection]] = self._base.detect(flipped_frames)

        results: list[list[Detection]] = []
        for frame, orig_dets, raw_flip_dets in zip(frames, orig_batch, flip_batch, strict=True):
            width = int(frame.image.shape[1])
            unflipped_dets = unflip_detections_horizontal(raw_flip_dets, width)
            merged = merge_detections(
                orig_dets + unflipped_dets,
                method=self.cfg.merge_method,
                iou_threshold=self.cfg.merge_iou,
                num_models=2,
            )
            results.append(merged)
        return results

    def info(self) -> dict[str, Any]:
        """Return base detector metadata annotated with TTA configuration."""
        base_info = dict(self._base.info())
        base_info["tta"] = {
            "enabled": self.cfg.enabled,
            "horizontal_flip": self.cfg.horizontal_flip,
            "merge_method": self.cfg.merge_method,
            "merge_iou": self.cfg.merge_iou,
        }
        base_info["name"] = self.name
        return base_info
