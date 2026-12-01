"""P6.1 postprocess filters: hand-computed oracles for size, truncation, score, ROI and NMS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from leafbot.core.config import PostprocessConfig
from leafbot.core.types import Detection, Frame
from leafbot.postprocess.filters import apply_postprocess, load_roi_mask
from leafbot.postprocess.merge import compute_iou, nms_detections

H, W = 480, 640


def _frame() -> Frame:
    return Frame(
        image=np.zeros((H, W, 3), dtype=np.uint8),
        frame_id=0,
        timestamp=0.0,
        session_id="t",
        camera_id="t",
    )


def _det(box: tuple[float, float, float, float], score: float = 0.9) -> Detection:
    return Detection(box_xyxy=box, score_raw=score)


def test_too_small_box_is_rejected_with_reason() -> None:
    # bw = 10, bh = 40 -> min side 10 < min_box_px 24
    out = apply_postprocess([_det((100, 100, 110, 140))], _frame(), PostprocessConfig())
    assert out[0].status == "rejected"
    assert out[0].reject_reason == "TOO_SMALL"


def test_min_side_exactly_at_min_box_px_is_kept() -> None:
    # bw = 24 (not < 24), bh = 100 -> accepted
    out = apply_postprocess([_det((100, 100, 124, 200))], _frame(), PostprocessConfig())
    assert out[0].status == "accepted"
    assert out[0].reject_reason is None


def test_too_large_box_is_rejected_when_max_set() -> None:
    # bw = 150 > max_box_px 100
    cfg = PostprocessConfig(max_box_px=100)
    out = apply_postprocess([_det((100, 100, 250, 160))], _frame(), cfg)
    assert out[0].reject_reason == "TOO_LARGE"


def test_max_box_px_none_never_rejects_large_boxes() -> None:
    out = apply_postprocess([_det((0, 0, 600, 400))], _frame(), PostprocessConfig())
    assert out[0].status == "accepted"


def test_truncation_flag_uses_2px_border_margin() -> None:
    dets = [
        _det((0, 100, 50, 150)),  # x1 = 0 <= 2 -> truncated
        _det((100, 100, 150, 150)),  # interior -> not truncated
        _det((590, 100, 638, 150)),  # x2 = 638 >= 640 - 2 -> truncated
        _det((100, 100, 150, 479)),  # y2 = 479 >= 480 - 2 = 478 -> truncated
    ]
    out = apply_postprocess(dets, _frame(), PostprocessConfig())
    assert [d.truncated for d in out] == [True, False, True, True]


def test_min_score_floor_rejects_low_score_and_keeps_boundary() -> None:
    dets = [
        _det((100, 100, 160, 160), score=0.4),  # < 0.5 -> LOW_SCORE
        _det((300, 300, 360, 360), score=0.5),  # == 0.5 -> kept
    ]
    out = apply_postprocess(dets, _frame(), PostprocessConfig(), min_score=0.5)
    by_box = {d.box_xyxy: d for d in out}  # NMS returns survivors by descending score
    assert by_box[(100, 100, 160, 160)].reject_reason == "LOW_SCORE"
    assert by_box[(300, 300, 360, 360)].status == "accepted"


def test_rejected_detections_are_preserved_not_dropped() -> None:
    dets = [_det((100, 100, 110, 110)), _det((200, 200, 260, 260))]
    out = apply_postprocess(dets, _frame(), PostprocessConfig())
    assert len(out) == 2
    assert [d.status for d in out] == ["rejected", "accepted"]


def test_roi_polygon_mask_rejects_centers_outside(tmp_path: Path) -> None:
    # Normalized polygon covering the left half of the frame: x in [0, 0.5]
    poly = tmp_path / "roi_left_half.json"
    poly.write_text(
        json.dumps({"normalized": True, "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}),
        encoding="utf-8",
    )
    mask = load_roi_mask(poly, W, H)
    assert mask.shape == (H, W)
    assert bool(mask[100, 100]) is True
    assert bool(mask[100, 600]) is False

    cfg = PostprocessConfig(roi_mask=str(poly))
    inside = _det((80, 80, 120, 120))  # centre x = 100 -> inside
    outside = _det((500, 80, 560, 120))  # centre x = 530 -> outside
    out = apply_postprocess([inside, outside], _frame(), cfg)
    assert out[0].status == "accepted"
    assert out[1].reject_reason == "OUTSIDE_ROI"


def test_roi_mask_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_roi_mask(tmp_path / "missing.json", W, H)


def test_compute_iou_hand_value() -> None:
    # A = (0,0,10,10) area 100; B = (5,5,15,15) area 100; inter = 5*5 = 25; union = 175
    assert compute_iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25.0 / 175.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_nms_suppresses_only_above_threshold() -> None:
    a = _det((0, 0, 10, 10), score=0.9)
    b = _det((0, 0, 10, 5), score=0.8)  # IoU(a, b) = 50 / 100 = 0.5 <= 0.6 -> kept
    c = _det((0, 0, 10, 9), score=0.7)  # IoU(a, c) = 90 / 100 = 0.9 > 0.6 -> suppressed
    kept = nms_detections([a, b, c], iou_threshold=0.6)
    assert kept == [a, b]


def test_apply_postprocess_applies_nms_when_configured() -> None:
    dets = [
        _det((100, 100, 160, 160), score=0.9),
        _det((100, 100, 160, 160), score=0.6),  # duplicate, IoU 1.0 -> removed by NMS
        _det((300, 300, 360, 360), score=0.8),
    ]
    out = apply_postprocess(dets, _frame(), PostprocessConfig(nms_iou=0.6))
    assert len(out) == 2
    assert {d.box_xyxy for d in out} == {(100, 100, 160, 160), (300, 300, 360, 360)}
