"""Overlay rendering sink for boxes, track IDs, confidence, reject reasons, and FPS."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from leafbot.core.config import StrictConfig
from leafbot.core.registry import SINKS
from leafbot.core.types import Detection, FrameResult

DisplayMode = Literal["passed", "passed+uncertain", "all", "rejected", "raw"]
VALID_DISPLAY_MODES: frozenset[str] = frozenset(
    {"passed", "passed+uncertain", "all", "rejected", "raw"}
)


class OverlaySinkConfig(StrictConfig):
    """Strict configuration for the overlay rendering sink."""

    type: Literal["overlay"] = "overlay"
    show: bool = False
    window_name: str = "Leafbot Overlay"


def filter_detections_for_display(
    detections: list[Detection],
    display_mode: DisplayMode,
) -> list[Detection]:
    """Return the subset of detections that should be drawn/listed for `display_mode`."""
    if display_mode not in VALID_DISPLAY_MODES:
        raise ValueError(
            f"Invalid display_mode {display_mode!r}; expected one of {sorted(VALID_DISPLAY_MODES)}."
        )
    if display_mode == "passed":
        return [d for d in detections if d.status == "accepted"]
    if display_mode == "passed+uncertain":
        return [d for d in detections if d.status in {"accepted", "uncertain"}]
    if display_mode == "rejected":
        return [d for d in detections if d.status == "rejected"]
    # "all" and "raw" include every detection
    return list(detections)


def render_overlay(
    result: FrameResult,
    *,
    display_mode: DisplayMode | None = None,
    show_labels: bool = True,
    show_masks: bool = True,
    detector_label: str | None = None,
) -> np.ndarray:
    """Draw masks, boxes, track IDs, confidence, reject reasons, and FPS HUD onto a frame copy.

    When `display_mode` is `None` (existing CLI/sink default) and `result.level == "L1"`,
    all detections are drawn with labels so existing L1 CLI and regression outputs stay
    byte-identical.
    """
    if display_mode == "raw":
        return render_raw_vs_guarded_overlay(
            result,
            show_labels=show_labels,
            show_masks=show_masks,
            detector_label=detector_label,
        )

    canvas = result.frame.image.copy()
    accepted_count = sum(1 for d in result.detections if d.status == "accepted")
    shown = (
        filter_detections_for_display(result.detections, display_mode)
        if display_mode is not None
        else result.detections
    )

    h_img, w_img = canvas.shape[:2]
    for det in shown:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box_xyxy)
        conf = det.score_cal if det.score_cal is not None else det.score_raw
        is_accepted = det.status == "accepted"
        if is_accepted:
            color = (0, 200, 0)
        elif det.status == "uncertain":
            color = (0, 165, 255)  # orange for uncertain / low-leafness / unstable track
        elif det.reject_reason == "NON_LEAF_GUARD":
            color = (140, 140, 140)  # grey for guard-rejected non-leaf boxes
        else:
            color = (0, 80, 255)

        if show_masks and det.mask is not None:
            mask_bool = np.asarray(det.mask, dtype=bool)
            if mask_bool.shape == (h_img, w_img) and np.any(mask_bool):
                tint = np.array(color, dtype=np.float32)
                canvas[mask_bool] = np.clip(
                    canvas[mask_bool].astype(np.float32) * 0.65 + tint * 0.35, 0, 255
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    cv2.drawContours(canvas, contours, -1, color, 2)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if show_labels:
            parts: list[str] = []
            if det.track_id is not None:
                parts.append(f"#{det.track_id}")
            parts.append(f"{conf:.2f}")
            if det.species is not None:
                if det.species.demo:
                    parts.append(f"{det.species.species}[DEMO]")
                elif det.species.species_conf is not None:
                    parts.append(f"{det.species.species}:{det.species.species_conf:.2f}")
                else:
                    parts.append(det.species.species)
            if det.mask_result is not None and det.mask_result.status == "accepted":
                parts.append(f"A={det.mask_result.leaf_area_px}")
            if det.health is not None:
                dis_list = det.health.disease.diseases
                if dis_list:
                    top_tags = [
                        f"{name}:{det.health.disease.scores.get(name, 0.0):.2f}"
                        for name in dis_list[:2]
                    ]
                    parts.append("+".join(top_tags))
                else:
                    parts.append("dis:uncertain")
                sev = det.health.severity
                if sev.severity_pct is not None and sev.severity_grade is not None:
                    parts.append(f"sev={sev.severity_pct:.1f}% G{sev.severity_grade}")
                else:
                    parts.append("sev=n/a")
            if not is_accepted and det.reject_reason:
                parts.append(f"[{det.reject_reason}]")
            elif not is_accepted:
                parts.append(f"[{det.status}]")
            label = " ".join(parts)

            text_y = max(16, y1 - 6)
            cv2.putText(
                canvas,
                label,
                (max(2, x1), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    total_ms = float(result.timings_ms.get("total", 0.0))
    fps = 1000.0 / total_ms if total_ms > 0.0 else 0.0
    backend_text = detector_label if detector_label else result.backend
    header_line = f"FPS: {fps:.1f} ({total_ms:.1f} ms) | {backend_text}"
    if result.level != "L1":
        header_line += f" | {result.level}"
        if result.classifier_name and result.classifier_name != "none":
            header_line += f" cls={result.classifier_name}"
        if result.segmenter_name and result.segmenter_name != "none":
            header_line += f" seg={result.segmenter_name}"
        if result.health_name and result.health_name != "none":
            header_line += f" hlt={result.health_name}"
        if result.classifier_name == "passthrough_coffee":
            header_line += " [DEMO]"
    hud_lines = [
        header_line,
        f"STATUS: {result.frame_status} | LEAVES: {accepted_count}/{len(result.detections)}",
    ]
    for idx, text in enumerate(hud_lines):
        cv2.putText(
            canvas,
            text,
            (10, 24 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def render_raw_vs_guarded_overlay(
    result: FrameResult,
    *,
    show_labels: bool = True,
    show_masks: bool = True,
    detector_label: str | None = None,
) -> np.ndarray:
    """Render side-by-side raw detector boxes (left) beside the guarded overlay (right)."""
    raw_canvas = result.frame.image.copy()
    raw_count = 0
    for det in result.detections:
        raw_count += 1
        x1, y1, x2, y2 = (int(round(v)) for v in det.box_xyxy)
        conf = det.score_cal if det.score_cal is not None else det.score_raw
        color = (235, 200, 0)  # cyan-yellow for all raw detector proposals
        cv2.rectangle(raw_canvas, (x1, y1), (x2, y2), color, 2)
        if show_labels:
            tag = f"RAW {conf:.2f}"
            if det.reject_reason == "NON_LEAF_GUARD":
                tag += " [guard-rej]"
            cv2.putText(
                raw_canvas,
                tag,
                (max(2, x1), max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
    cv2.putText(
        raw_canvas,
        f"RAW DETECTOR | BOXES: {raw_count}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 200, 0),
        2,
        cv2.LINE_AA,
    )

    guarded_canvas = render_overlay(
        result, show_labels=show_labels, show_masks=show_masks, detector_label=detector_label
    )
    divider = np.full((raw_canvas.shape[0], 2, 3), 255, dtype=np.uint8)
    return np.hstack([raw_canvas, divider, guarded_canvas])


@SINKS.register("overlay", config_model=OverlaySinkConfig)
class OverlaySink:
    """Renders detection overlays (optionally displaying them in an OpenCV window)."""

    name = "overlay"
    config_model = OverlaySinkConfig

    def __init__(self, cfg: OverlaySinkConfig) -> None:
        self.cfg = cfg
        self.last_frame: np.ndarray | None = None

    def write(self, result: FrameResult) -> None:
        """Render overlay image and optionally show it on screen."""
        rendered = render_overlay(result)
        self.last_frame = rendered
        if self.cfg.show:
            cv2.imshow(self.cfg.window_name, rendered)
            cv2.waitKey(1)

    def close(self) -> None:
        """Close OpenCV window if display was enabled."""
        if self.cfg.show:
            try:
                cv2.destroyWindow(self.cfg.window_name)
            except cv2.error:
                pass
