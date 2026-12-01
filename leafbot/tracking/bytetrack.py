"""ByteTrack two-stage IoU leaf tracker with per-track EMA and k-of-n stability (P6.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import TRACKERS
from leafbot.core.types import Detection, Frame
from leafbot.tracking.iou_tracker import TrackState, greedy_iou_match


class ByteTrackConfig(StrictConfig):
    """Strict configuration schema for the ByteTrack two-stage leaf tracker (P6.2)."""

    type: Literal["bytetrack"] = "bytetrack"
    enabled: bool = True
    track_thresh: float = Field(default=0.5, ge=0.0, le=1.0)
    low_thresh: float = Field(default=0.1, ge=0.0, le=1.0)
    match_thresh: float = Field(default=0.8, ge=0.0, le=1.0)
    second_match_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    track_buffer: int = Field(default=30, ge=0)
    ema_alpha: float = Field(default=0.6, gt=0.0, le=1.0)
    k_of_n_k: int = Field(default=1, ge=1)
    k_of_n_n: int = Field(default=1, ge=1)


@TRACKERS.register("bytetrack", config_model=ByteTrackConfig)
class ByteTrackTracker:
    """Two-stage ByteTrack tracker associating high-score then low-score detections (P6.2).

    - Stage 1 matches high-confidence detections (`score >= track_thresh`) against predicted
      positions of active and recently lost tracks (`IoU >= 1 - match_thresh`).
    - Stage 2 matches remaining unmatched active tracks against low-confidence detections
      (`low_thresh <= score < track_thresh`) at `IoU >= second_match_iou` to maintain stable
      IDs across partial occlusion or brief confidence dips.
    - Maintains per-track EMA confidence and `k`-of-`n` acceptance stability metadata.
    """

    name = "bytetrack"
    config_model = ByteTrackConfig

    def __init__(self, cfg: ByteTrackConfig) -> None:
        if cfg.k_of_n_k > cfg.k_of_n_n:
            raise ValueError(f"k_of_n_k ({cfg.k_of_n_k}) must be <= k_of_n_n ({cfg.k_of_n_n}).")
        self.cfg = cfg
        self._tracks: dict[int, TrackState] = {}
        self._next_id: int = 1

    def update(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Run two-stage ByteTrack association and attach track IDs and stability metadata."""
        if not self.cfg.enabled:
            return detections

        high_indices: list[int] = []
        low_indices: list[int] = []
        for idx, det in enumerate(detections):
            if det.status != "accepted":
                continue
            score = det.score_cal if det.score_cal is not None else det.score_raw
            if score >= self.cfg.track_thresh:
                high_indices.append(idx)
            elif score >= self.cfg.low_thresh:
                low_indices.append(idx)

        all_tracks = list(self._tracks.values())
        pred_boxes = [trk.predict_box() for trk in all_tracks]
        high_boxes = [detections[idx].box_xyxy for idx in high_indices]

        # Stage 1: high-confidence detections vs all active + lost tracks
        min_iou_stage1 = max(0.0, 1.0 - float(self.cfg.match_thresh))
        matches1, unmatched_t1, unmatched_high = greedy_iou_match(
            pred_boxes,
            high_boxes,
            min_iou=min_iou_stage1,
        )

        matched_track_ids: set[int] = set()
        for t_idx, d_pos in matches1:
            trk = all_tracks[t_idx]
            det = detections[high_indices[d_pos]]
            score = det.score_cal if det.score_cal is not None else det.score_raw
            trk.mark_matched(det.box_xyxy, score, ema_alpha=self.cfg.ema_alpha)
            det.track_id = trk.track_id
            matched_track_ids.add(trk.track_id)

        # Stage 2: remaining unmatched active tracks (misses == 0) vs low-confidence detections
        stage2_tracks = [
            all_tracks[t_idx] for t_idx in unmatched_t1 if all_tracks[t_idx].misses == 0
        ]
        stage2_boxes = [trk.predict_box() for trk in stage2_tracks]
        low_boxes = [detections[idx].box_xyxy for idx in low_indices]
        matches2, _, _ = greedy_iou_match(
            stage2_boxes,
            low_boxes,
            min_iou=float(self.cfg.second_match_iou),
        )
        for t_idx, d_pos in matches2:
            trk = stage2_tracks[t_idx]
            det = detections[low_indices[d_pos]]
            score = det.score_cal if det.score_cal is not None else det.score_raw
            trk.mark_matched(det.box_xyxy, score, ema_alpha=self.cfg.ema_alpha)
            det.track_id = trk.track_id
            matched_track_ids.add(trk.track_id)

        # Advance unmatched tracks and expire beyond track_buffer
        for trk in all_tracks:
            if trk.track_id in matched_track_ids:
                continue
            trk.mark_missed()
            if trk.misses > self.cfg.track_buffer:
                self._tracks.pop(trk.track_id, None)

        # Spawn new tracks from unmatched high-confidence detections
        for d_pos in unmatched_high:
            det = detections[high_indices[d_pos]]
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
        """Clear all active/lost tracks and reset track ID counter."""
        self._tracks.clear()
        self._next_id = 1
