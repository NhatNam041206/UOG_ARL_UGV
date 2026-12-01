"""P6.2 trackers and stability metrics checked against hand-scripted sequences.

Every expected value in this file is derived by hand in the comments; none is produced by
running the code under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from leafbot.core.types import Detection, Frame
from leafbot.eval.video_eval import compute_tracking_metrics
from leafbot.tracking.bytetrack import ByteTrackConfig, ByteTrackTracker
from leafbot.tracking.iou_tracker import IouTracker, IouTrackerConfig, greedy_iou_match

A = (0.0, 0.0, 10.0, 10.0)
A_SHIFT = (1.0, 0.0, 11.0, 10.0)  # IoU(A, A_SHIFT) = 90 / 110 = 0.818...


def _frame(frame_id: int) -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        frame_id=frame_id,
        timestamp=float(frame_id),
        session_id="t",
        camera_id="t",
    )


def _det(box: tuple[float, float, float, float], score: float) -> Detection:
    return Detection(box_xyxy=box, score_raw=score)


def test_iou_tracker_keeps_id_then_reassigns_after_max_age_expiry() -> None:
    # max_age = 2: a track survives 2 consecutive misses and is removed on the 3rd.
    tracker = IouTracker(IouTrackerConfig(iou_threshold=0.3, max_age=2))
    script = [[A], [A_SHIFT], [], [], [], [A_SHIFT]]
    ids: list[int | None] = []
    for t, boxes in enumerate(script):
        dets = [_det(b, 0.9) for b in boxes]
        out = tracker.update(dets, _frame(t))
        ids.append(out[0].track_id if out else None)
    # f0 new id 1; f1 matched to 1; f2, f3 coasting; f4 removed; f5 new id 2
    assert ids == [1, 1, None, None, None, 2]


def test_gt_id_switch_and_per_100_frames_match_scripted_run() -> None:
    tracker = IouTracker(IouTrackerConfig(iou_threshold=0.3, max_age=2))
    script = [[A], [A_SHIFT], [], [], [], [A_SHIFT]]
    frame_dets: list[list[Detection]] = []
    for t, boxes in enumerate(script):
        frame_dets.append(tracker.update([_det(b, 0.9) for b in boxes], _frame(t)))

    gt_tracks = [[{"gt_id": 0, "box_xyxy": A_SHIFT}] for _ in script]
    gt_tracks[0] = [{"gt_id": 0, "box_xyxy": A}]
    gt_tracks[2:5] = [[], [], []]  # the object is not visible while the tracker coasts

    metrics = compute_tracking_metrics(frame_dets, gt_tracks=gt_tracks)
    # GT 0 is matched to track 1 at f0,f1 and to track 2 at f5: one ID switch.
    assert metrics["id_switches"] == 1
    # 1 switch over 6 frames -> 1 / 6 * 100 = 16.6667 per 100 frames.
    assert metrics["id_switches_per_100_frames"] == pytest.approx(16.6667, abs=1e-4)


def test_ema_confidence_matches_hand_computed_sequence() -> None:
    # alpha = 0.5. Scores 0.8, 0.4, 0.6:
    #   ema1 = 0.8
    #   ema2 = 0.5 * 0.4 + 0.5 * 0.8 = 0.6
    #   ema3 = 0.5 * 0.6 + 0.5 * 0.6 = 0.6
    tracker = IouTracker(IouTrackerConfig(ema_alpha=0.5, max_age=5))
    tracker.update([_det(A, 0.8)], _frame(0))
    assert tracker.smooth_confidence(1, 0.8) == pytest.approx(0.8)
    assert tracker.smooth_confidence(1, 0.4) == pytest.approx(0.6)
    assert tracker.smooth_confidence(1, 0.6) == pytest.approx(0.6)


def test_k_of_n_stability_matches_hand_computed_window() -> None:
    # k = 3 of n = 5. Hits: f0 f1 f2 matched, then misses f3 f4 f5.
    # Window after each frame (last 5 outcomes):
    #   f0 [T]            -> 1 hit  -> unstable
    #   f1 [T,T]          -> 2 hits -> unstable
    #   f2 [T,T,T]        -> 3 hits -> stable
    #   f3 [T,T,T,F]      -> 3 hits -> stable
    #   f4 [T,T,T,F,F]    -> 3 hits -> stable
    #   f5 [T,T,F,F,F]    -> 2 hits -> unstable (window slides, first T kept only at f5)
    tracker = IouTracker(IouTrackerConfig(k_of_n_k=3, k_of_n_n=5, max_age=10))
    script = [[A], [A], [A], [], [], []]
    stable: list[bool] = []
    for t, boxes in enumerate(script):
        frame = _frame(t)
        tracker.update([_det(b, 0.9) for b in boxes], frame)
        stable.append(bool(frame.meta["tracks"][1]["is_stable"]))
    assert stable == [False, False, True, True, True, False]


def test_bytetrack_associates_low_scores_and_ignores_very_low() -> None:
    # track_thresh 0.5, low_thresh 0.1. Static box B so the predicted box equals B.
    cfg = ByteTrackConfig(track_thresh=0.5, low_thresh=0.1, track_buffer=3, ema_alpha=0.5)
    tracker = ByteTrackTracker(cfg)
    B = (0.0, 0.0, 10.0, 10.0)
    C = (100.0, 100.0, 110.0, 110.0)
    script: list[list[Detection]] = [
        [_det(B, 0.9)],  # f0 high -> new track 1
        [_det(B, 0.3)],  # f1 low (stage 2) -> keeps track 1
        [_det(B, 0.05)],  # f2 below low_thresh -> ignored, track 1 coasts
        [_det(B, 0.9)],  # f3 high -> stage 1 matches track 1 again
        [_det(B, 0.3)],  # f4 low -> stage 2 keeps track 1
        [_det(C, 0.3)],  # f5 low-only, no track -> no new track
        [_det(C, 0.9)],  # f6 high -> new track 2
    ]
    ids = []
    for t, dets in enumerate(script):
        out = tracker.update(dets, _frame(t))
        ids.append(out[0].track_id)
    assert ids == [1, 1, None, 1, 1, None, 2]


def test_greedy_iou_match_is_deterministic_and_one_to_one() -> None:
    tracks = [(0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)]
    dets = [(0.0, 0.0, 10.0, 10.0)]
    matches, unmatched_t, unmatched_d = greedy_iou_match(tracks, dets, min_iou=0.3)
    assert matches == [(0, 0)]  # tie broken by lower track index
    assert unmatched_t == [1]
    assert unmatched_d == []


def test_tracking_metrics_gt_mode_flicker_and_jitter_hand_values() -> None:
    # One GT object present in all 6 frames. Predictions (track_id, score):
    #   f0 tid1 0.6 | f1 tid1 0.8 | f2 none | f3 tid2 0.5 | f4 none | f5 tid2 0.9
    # Track 1 span [0,1]: transitions 1, toggles 0.
    # Track 2 span [3,5]: transitions 2; present at 3 and 5, absent at 4 -> toggles 2.
    # flicker = 2 / 3 = 0.666667. Jitter: track 1 consecutive delta |0.8-0.6| = 0.2;
    # track 2 frames 3 and 5 are not consecutive, so no delta. Mean jitter 0.2.
    B = (0.0, 0.0, 10.0, 10.0)
    frames = [
        [{"track_id": 1, "box_xyxy": B, "score_cal": 0.6}],
        [{"track_id": 1, "box_xyxy": B, "score_cal": 0.8}],
        [],
        [{"track_id": 2, "box_xyxy": B, "score_cal": 0.5}],
        [],
        [{"track_id": 2, "box_xyxy": B, "score_cal": 0.9}],
    ]
    gt = [[{"gt_id": 0, "box_xyxy": B}] for _ in frames]
    m = compute_tracking_metrics(frames, gt_tracks=gt)
    assert m["num_tracks"] == 2
    assert m["mean_track_length"] == pytest.approx(2.0)
    assert m["flicker_toggles"] == 2
    assert m["flicker_transitions"] == 3
    assert m["flicker_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert m["confidence_jitter"] == pytest.approx(0.2)
    assert m["id_switches"] == 1


def test_tracking_metrics_spatial_mode_switch_and_no_switch_cases() -> None:
    # Spatial mode: a box overlapping the previous frame's box changes ID while the old ID
    # disappears -> 1 switch in 2 frames -> 50 per 100 frames.
    B = (0.0, 0.0, 10.0, 10.0)
    switched = [
        [{"track_id": 1, "box_xyxy": B, "score_cal": 0.9}],
        [{"track_id": 2, "box_xyxy": B, "score_cal": 0.9}],
    ]
    m = compute_tracking_metrics(switched)
    assert m["id_switches"] == 1
    assert m["id_switches_per_100_frames"] == pytest.approx(50.0)

    # Same box, but the old ID 1 still exists elsewhere in frame 1 -> not a switch.
    kept = [
        [{"track_id": 1, "box_xyxy": B, "score_cal": 0.9}],
        [
            {"track_id": 2, "box_xyxy": B, "score_cal": 0.9},
            {"track_id": 1, "box_xyxy": (200.0, 200.0, 210.0, 210.0), "score_cal": 0.9},
        ],
    ]
    assert compute_tracking_metrics(kept)["id_switches"] == 0


def test_tracking_metrics_empty_input_is_zero() -> None:
    m = compute_tracking_metrics([])
    assert m["num_frames"] == 0
    assert m["id_switches_per_100_frames"] == 0.0
    assert m["flicker_rate"] == 0.0
