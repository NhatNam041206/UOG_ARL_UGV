"""Classical ExG / ExG-ExR / HSV + Otsu + morphology (+ watershed) baseline detectors (C0)."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame


class ClassicalExgConfig(StrictConfig):
    """Strict config schema for classical vegetation baseline detectors (C0)."""

    type: Literal["classical_exg"] = "classical_exg"
    variant: Literal["exg_otsu", "exg_exr", "hsv", "watershed"] = "exg_otsu"
    imgsz: int = 640
    conf: float = 0.05
    min_area: int = 200
    morph_kernel: int = 5
    exg_min_threshold: int = 25
    hsv_lower: tuple[int, int, int] = (30, 45, 40)
    hsv_upper: tuple[int, int, int] = (90, 255, 255)
    watershed_dist_ratio: float = 0.35


def _compute_exg_u8(image_bgr: np.ndarray) -> np.ndarray:
    """Compute Excess Green `2G - R - B` clipped to `[0, 255]` uint8."""
    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    exg = (g << 1) - r - b
    return np.clip(exg, 0, 255).astype(np.uint8)


def _compute_exg_exr_u8(image_bgr: np.ndarray) -> np.ndarray:
    """Compute `ExG - ExR = (2G - R - B) - (1.4R - G) = 3G - 2.4R - B` clipped to uint8."""
    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    # Integer approximation: (30*G - 24*R - 10*B) // 10
    val = (30 * g - 24 * r - 10 * b) // 10
    return np.clip(val, 0, 255).astype(np.uint8)


def _otsu_with_floor(index_u8: np.ndarray, floor: int) -> np.ndarray:
    """Apply Otsu thresholding while enforcing a minimum threshold floor to suppress soil noise."""
    otsu_val, mask = cv2.threshold(index_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < floor:
        _, mask = cv2.threshold(index_u8, floor, 255, cv2.THRESH_BINARY)
    return mask


def _clean_mask(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply morphological open + close to suppress speckles and fill small holes."""
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


@DETECTORS.register("classical_exg", config_model=ClassicalExgConfig)
class ClassicalExgDetector:
    """Classical vegetation detector with 4 configurable variants (C0 baseline floor).

    Variants:
    - `exg_otsu`: Excess Green (2G - R - B) + Otsu (floored) + morphology
    - `exg_exr`: Excess Green minus Excess Red (3G - 2.4R - B) + Otsu (floored) + morphology
    - `hsv`: HSV green range threshold + morphology
    - `watershed`: ExG + Otsu + morphology + distance-transform watershed split
    """

    name = "classical_exg"
    config_model = ClassicalExgConfig

    def __init__(self, cfg: ClassicalExgConfig) -> None:
        self.cfg = cfg
        self._kernel = self._make_kernel(cfg.morph_kernel)
        self._hsv_lower = np.array(cfg.hsv_lower, dtype=np.uint8)
        self._hsv_upper = np.array(cfg.hsv_upper, dtype=np.uint8)

    @staticmethod
    def _make_kernel(size: int) -> np.ndarray:
        k = max(1, int(size))
        if k % 2 == 0:
            k += 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def load(self, cfg: dict[str, Any]) -> None:
        """Validate config and refresh morphological kernels / HSV bounds."""
        if cfg:
            self.cfg = ClassicalExgConfig.model_validate(cfg)
        self._kernel = self._make_kernel(self.cfg.morph_kernel)
        self._hsv_lower = np.array(self.cfg.hsv_lower, dtype=np.uint8)
        self._hsv_upper = np.array(self.cfg.hsv_upper, dtype=np.uint8)

    def warmup(self, n: int = 10) -> None:
        """Run `n` cheap synthetic passes to warm up OpenCV/NumPy code paths."""
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        dummy_frame = Frame(
            image=blank, frame_id=0, timestamp=0.0, session_id="warmup", camera_id="warmup"
        )
        for _ in range(max(0, n)):
            self._detect_one(dummy_frame)

    def _segment_mask(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(binary_mask_u8, strength_map_u8)` for the configured variant."""
        variant = self.cfg.variant
        if variant == "exg_otsu" or variant == "watershed":
            strength = _compute_exg_u8(image_bgr)
            raw_mask = _otsu_with_floor(strength, self.cfg.exg_min_threshold)
            mask = _clean_mask(raw_mask, self._kernel)
            return mask, strength

        if variant == "exg_exr":
            strength = _compute_exg_exr_u8(image_bgr)
            raw_mask = _otsu_with_floor(strength, self.cfg.exg_min_threshold)
            mask = _clean_mask(raw_mask, self._kernel)
            return mask, strength

        # variant == "hsv"
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(hsv, self._hsv_lower, self._hsv_upper)
        mask = _clean_mask(raw_mask, self._kernel)
        strength = hsv[:, :, 1]  # saturation as green-leaf confidence proxy
        return mask, strength

    def _extract_from_components(
        self,
        labels: np.ndarray,
        stats: np.ndarray,
        num_labels: int,
        strength: np.ndarray,
    ) -> list[Detection]:
        detections: list[Detection] = []
        min_area = self.cfg.min_area
        conf_floor = self.cfg.conf

        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue

            roi_labels = labels[y : y + h, x : x + w]
            roi_strength = strength[y : y + h, x : x + w]
            mean_strength = float(np.mean(roi_strength[roi_labels == label_idx]))
            # Map vegetation strength smoothly into [0.05, 0.99]
            score = float(min(0.99, max(0.05, mean_strength / 180.0)))
            if score < conf_floor:
                continue

            detections.append(
                Detection(
                    box_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                    score_raw=round(score, 4),
                )
            )
        detections.sort(key=lambda d: d.score_raw, reverse=True)
        return detections

    def _detect_watershed(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        strength: np.ndarray,
    ) -> list[Detection]:
        if not np.any(mask):
            return []

        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist <= 0.0:
            return []

        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
        peak_k = max(7, int(self.cfg.morph_kernel) * 2 + 1)
        peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_k, peak_k))
        local_max = cv2.dilate(dist_smooth, peak_kernel)
        min_peak = max(4.0, max_dist * self.cfg.watershed_dist_ratio * 0.5)
        peaks = ((dist_smooth >= local_max - 1e-4) & (dist_smooth >= min_peak) & (mask > 0)).astype(
            np.uint8
        ) * 255
        sure_fg = cv2.dilate(peaks, self._kernel, iterations=1)
        sure_bg = cv2.dilate(mask, self._kernel, iterations=2)
        unknown = cv2.subtract(sure_bg, sure_fg)

        num_markers, markers = cv2.connectedComponents(sure_fg)
        if num_markers <= 1:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            return self._extract_from_components(labels, stats, num_labels, strength)

        markers = markers + 1
        markers[unknown == 255] = 0
        ws_markers = cv2.watershed(image_bgr.copy(), markers.astype(np.int32))

        detections: list[Detection] = []
        min_area = self.cfg.min_area
        conf_floor = self.cfg.conf
        for marker_id in range(2, num_markers + 1):
            ys, xs = np.nonzero(ws_markers == marker_id)
            area = int(ys.size)
            if area < min_area:
                continue
            x1 = int(xs.min())
            y1 = int(ys.min())
            x2 = int(xs.max()) + 1
            y2 = int(ys.max()) + 1
            mean_strength = float(np.mean(strength[ys, xs]))
            score = float(min(0.99, max(0.05, mean_strength / 180.0)))
            if score < conf_floor:
                continue
            detections.append(
                Detection(
                    box_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    score_raw=round(score, 4),
                )
            )
        detections.sort(key=lambda d: d.score_raw, reverse=True)
        return detections

    def _detect_one(self, frame: Frame) -> list[Detection]:
        image_bgr = frame.image
        if image_bgr.size == 0 or image_bgr.ndim != 3:
            return []

        mask, strength = self._segment_mask(image_bgr)
        if self.cfg.variant == "watershed":
            return self._detect_watershed(image_bgr, mask, strength)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return self._extract_from_components(labels, stats, num_labels, strength)

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Detect candidate leaves on a batch of frames in original pixel coordinates."""
        return [self._detect_one(frame) for frame in frames]

    def info(self) -> dict[str, Any]:
        """Return detector metadata conforming to the Detector protocol."""
        return {
            "name": f"{self.name}:{self.cfg.variant}",
            "variant": self.cfg.variant,
            "params": 0,
            "flops": 0,
            "imgsz": self.cfg.imgsz,
            "precision": "cpu",
            "weights_hash": "none",
            "license": "free",
        }
