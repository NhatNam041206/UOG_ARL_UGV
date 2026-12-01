"""Lightweight dependency-free IoU leaf tracker and pass-through `none` tracker plugins (P6.2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import TRACKERS
from leafbot.core.types import Detection, Frame
from leafbot.postprocess.merge import compute_iou


@dataclass
class TrackState:
    """Internal per-track temporal state (box, velocity, EMA confidence, k-of-n history)."""

    track_id: int
    box_xyxy: tuple[float, float, float, float]
    ema_score: float
    window_n: int
    velocity_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    ema_cal_score: float | None = None
    age: int = 1
    hits: int = 1
    misses: int = 0
    history: deque[bool] = field(default_factory=deque)

    def __post_init__(self) -> None:
        if not self.history:
            self.history = deque([True], maxlen=max(1, int(self.window_n)))

    def predict_box(self) -> tuple[float, float, float, float]:
        """Predict next-frame box using damped constant-velocity motion."""
        x1, y1, x2, y2 = self.box_xyxy
        vx1, vy1, vx2, vy2 = self.velocity_xyxy
        nx1, ny1, nx2, ny2 = x1 + vx1, y1 + vy1, x2 + vx2, y2 + vy2
        if nx2 <= nx1 or ny2 <= ny1:
            return self.box_xyxy
        return (nx1, ny1, nx2, ny2)

    def mark_matched(
        self,
        new_box: tuple[float, float, float, float],
        score: float,
        *,
        ema_alpha: float,
    ) -> None:
        """Update box, velocity, EMA score, and k-of-n window on a matched detection."""
        ox1, oy1, ox2, oy2 = self.box_xyxy
        nx1, ny1, nx2, ny2 = new_box
        dv = (nx1 - ox1, ny1 - oy1, nx2 - ox2, ny2 - oy2)
        pv = self.velocity_xyxy
        # Damped velocity smoothing
        self.velocity_xyxy = tuple(0.5 * p + 0.5 * d for p, d in zip(pv, dv, strict=True))  # type: ignore[assignment]
        self.box_xyxy = new_box
        alpha = float(ema_alpha)
        self.ema_score = alpha * float(score) + (1.0 - alpha) * self.ema_score
        self.age += 1
        self.hits += 1
        self.misses = 0
        self.history.append(True)

    def mark_missed(self) -> None:
        """Advance track state when unmatched in the current frame."""
        self.age += 1
        self.misses += 1
        # Dampen velocity while coasting
        self.velocity_xyxy = tuple(0.5 * v for v in self.velocity_xyxy)  # type: ignore[assignment]
        self.history.append(False)

    def smooth_calibrated(self, score_cal: float, *, ema_alpha: float) -> float:
        """Apply per-track EMA to a calibrated detection confidence."""
        if self.ema_cal_score is None:
            self.ema_cal_score = float(score_cal)
        else:
            alpha = float(ema_alpha)
            self.ema_cal_score = alpha * float(score_cal) + (1.0 - alpha) * self.ema_cal_score
        return self.ema_cal_score

    def metadata(self, *, k_of_n_k: int) -> dict[str, Any]:
        """Serialize track stability metadata into `frame.meta['tracks'][track_id]`."""
        recent_hits = sum(1 for seen in self.history if seen)
        return {
            "track_id": self.track_id,
            "ema_score": round(self.ema_score, 6),
            "hits": self.hits,
            "age": self.age,
            "misses": self.misses,
            "recent_hits": recent_hits,
            "window_n": self.history.maxlen or 1,
            "k_required": k_of_n_k,
            "is_stable": recent_hits >= k_of_n_k,
        }


def greedy_iou_match(
    track_boxes: list[tuple[float, float, float, float]],
    det_boxes: list[tuple[float, float, float, float]],
    *,
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Deterministic greedy IoU matching (highest IoU first, zero extra dependencies).

    Returns `(matched_pairs, unmatched_track_indices, unmatched_det_indices)`.
    """
    if not track_boxes or not det_boxes:
        return [], list(range(len(track_boxes))), list(range(len(det_boxes)))

    pairs: list[tuple[float, int, int]] = []
    for t_idx, t_box in enumerate(track_boxes):
        for d_idx, d_box in enumerate(det_boxes):
            iou = compute_iou(t_box, d_box)
            if iou >= min_iou:
                pairs.append((iou, t_idx, d_idx))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_t: set[int] = set()
    matched_d: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, t_idx, d_idx in pairs:
        if t_idx in matched_t or d_idx in matched_d:
            continue
        matched_t.add(t_idx)
        matched_d.add(d_idx)
        matches.append((t_idx, d_idx))

    unmatched_t = [i for i in range(len(track_boxes)) if i not in matched_t]
    unmatched_d = [j for j in range(len(det_boxes)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


class NoOpTrackerConfig(StrictConfig):
    """Strict configuration for the pass-through `none` tracker."""

    type: Literal["none"] = "none"
    enabled: bool = False


@TRACKERS.register("none", config_model=NoOpTrackerConfig)
class NoOpTracker:
    """Pass-through tracker that leaves detections unmodified."""

    name = "none"
    config_model = NoOpTrackerConfig

    def __init__(self, cfg: NoOpTrackerConfig) -> None:
        self.cfg = cfg

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Return detections unchanged."""
        _ = frame
        return detections

    def reset(self) -> None:
        """No internal state to reset."""


class IouTrackerConfig(StrictConfig):
    """Strict configuration for the dependency-free greedy IoU tracker (P6.2)."""

    type: Literal["iou"] = "iou"
    enabled: bool = True
    iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    max_age: int = Field(default=10, ge=0)
    ema_alpha: float = Field(default=0.6, gt=0.0, le=1.0)
    k_of_n_k: int = Field(default=1, ge=1)
    k_of_n_n: int = Field(default=1, ge=1)


@TRACKERS.register("iou", config_model=IouTrackerConfig)
class IouTracker:
    """Dependency-free IoU multi-leaf tracker with per-track EMA and k-of-n stability (P6.2)."""

    name = "iou"
    config_model = IouTrackerConfig

    def __init__(self, cfg: IouTrackerConfig) -> None:
        if cfg.k_of_n_k > cfg.k_of_n_n:
            raise ValueError(f"k_of_n_k ({cfg.k_of_n_k}) must be <= k_of_n_n ({cfg.k_of_n_n}).")
        self.cfg = cfg
        self._tracks: dict[int, TrackState] = {}
        self._next_id: int = 1

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Associate detections with active tracks via IoU, updating EMA and k-of-n history."""
        if not self.cfg.enabled:
            return detections

        active_indices = [idx for idx, d in enumerate(detections) if d.status == "accepted"]
        det_boxes = [detections[idx].box_xyxy for idx in active_indices]
        track_list = list(self._tracks.values())
        track_boxes = [t.box_xyxy for t in track_list]

        matches, unmatched_t, unmatched_d = greedy_iou_match(
            track_boxes,
            det_boxes,
            min_iou=float(self.cfg.iou_threshold),
        )

        for t_idx, d_pos in matches:
            track = track_list[t_idx]
            det = detections[active_indices[d_pos]]
            score = det.score_cal if det.score_cal is not None else det.score_raw
            track.mark_matched(det.box_xyxy, score, ema_alpha=self.cfg.ema_alpha)
            det.track_id = track.track_id

        for t_idx in unmatched_t:
            track = track_list[t_idx]
            track.mark_missed()
            if track.misses > self.cfg.max_age:
                self._tracks.pop(track.track_id, None)

        for d_pos in unmatched_d:
            det = detections[active_indices[d_pos]]
            score = det.score_cal if det.score_cal is not None else det.score_raw
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = TrackState(
                track_id=tid,
                box_xyxy=det.box_xyxy,
                ema_score=float(score),
                window_n=self.cfg.k_of_n_n,
            )
            det.track_id = tid

        frame.meta["tracks"] = {
            tid: trk.metadata(k_of_n_k=self.cfg.k_of_n_k) for tid, trk in self._tracks.items()
        }
        return detections

    def smooth_confidence(self, track_id: int, score_cal: float) -> float:
        """Apply per-track EMA smoothing to a calibrated confidence score."""
        trk = self._tracks.get(track_id)
        if trk is None:
            return float(score_cal)
        return trk.smooth_calibrated(score_cal, ema_alpha=self.cfg.ema_alpha)

    def reset(self) -> None:
        """Clear all active tracks and reset track ID counter."""
        self._tracks.clear()
        self._next_id = 1
