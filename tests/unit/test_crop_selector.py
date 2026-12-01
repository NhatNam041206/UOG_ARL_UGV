"""P6.5 crop selector: cap of 5, truncation rule, padding geometry, mask blanking, T2 batching."""

from __future__ import annotations

import numpy as np

from leafbot.core.config import CropsConfig
from leafbot.core.types import Detection, Frame
from leafbot.crops.selector import batch_crops_for_t2, select_crops

H, W = 480, 640


def _frame() -> Frame:
    img = np.arange(H * W * 3, dtype=np.uint64).reshape(H, W, 3) % 251
    return Frame(
        image=img.astype(np.uint8),
        frame_id=0,
        timestamp=0.0,
        session_id="t",
        camera_id="t",
    )


def _det(
    box: tuple[float, float, float, float],
    score: float,
    *,
    truncated: bool = False,
    mask: np.ndarray | None = None,
) -> Detection:
    return Detection(
        box_xyxy=box,
        score_raw=score,
        score_cal=score,
        truncated=truncated,
        mask=mask,
    )


def test_never_more_than_five_crops_even_with_many_leaves() -> None:
    dets = [_det((10.0 + 40 * i, 10.0, 40.0 + 40 * i, 40.0), 0.5 + 0.01 * i) for i in range(8)]
    crops = select_crops(_frame(), dets, CropsConfig())
    assert len(crops) == 5


def test_max_per_frame_is_respected_when_lower() -> None:
    dets = [_det((10.0 + 40 * i, 10.0, 40.0 + 40 * i, 40.0), 0.9) for i in range(4)]
    assert len(select_crops(_frame(), dets, CropsConfig(max_per_frame=2))) == 2
    assert select_crops(_frame(), dets, CropsConfig(max_per_frame=0)) == []


def test_ranking_is_by_calibrated_score_then_area() -> None:
    small_high = _det((200.0, 200.0, 220.0, 220.0), 0.9)  # 20 px, pad 2 px -> 24 px crop
    big_high = _det((100.0, 100.0, 200.0, 200.0), 0.9)  # 100 px, pad 10 px -> 120 px crop
    low = _det((300.0, 300.0, 420.0, 420.0), 0.6)
    crops = select_crops(_frame(), [small_high, low, big_high], CropsConfig(max_per_frame=2))
    assert len(crops) == 2
    # Same score 0.9: the larger box ranks first; the 0.6 box is dropped by the cap of 2.
    assert crops[0].shape[:2] == (120, 120)
    assert crops[1].shape[:2] == (24, 24)


def test_truncated_leaves_are_excluded_when_disabled_and_kept_when_allowed() -> None:
    truncated_top = _det((0.0, 100.0, 60.0, 160.0), 0.99, truncated=True)
    interior = _det((200.0, 200.0, 260.0, 260.0), 0.5)
    only_interior = select_crops(_frame(), [truncated_top, interior], CropsConfig())
    assert len(only_interior) == 1

    with_trunc = select_crops(
        _frame(), [truncated_top, interior], CropsConfig(), allow_truncated=True
    )
    assert len(with_trunc) == 2


def test_rejected_leaves_never_produce_crops() -> None:
    rejected = _det((100.0, 100.0, 160.0, 160.0), 0.9)
    rejected.status = "rejected"
    rejected.reject_reason = "LOW_SCORE"
    assert select_crops(_frame(), [rejected], CropsConfig()) == []


def test_padding_geometry_hand_value() -> None:
    # Box 100x100 with pad 0.1 -> 10 px each side -> 120 x 120 crop, inside the frame.
    crops = select_crops(_frame(), [_det((100.0, 100.0, 200.0, 200.0), 0.9)], CropsConfig(pad=0.1))
    assert crops[0].shape == (120, 120, 3)
    frame = _frame()
    assert np.array_equal(crops[0], frame.image[90:210, 90:210])


def test_padding_is_clipped_to_frame_bounds() -> None:
    crops = select_crops(_frame(), [_det((0.0, 0.0, 50.0, 50.0), 0.9)], CropsConfig(pad=0.5))
    # Left/top would extend to -25 -> clipped to 0; right/bottom 50 + 25 = 75.
    assert crops[0].shape == (75, 75, 3)


def test_mask_background_blanks_pixels_outside_mask() -> None:
    mask = np.zeros((H, W), dtype=bool)
    mask[100:150, 100:150] = True  # leaf pixels only in the top-left quadrant of the box
    det = _det((100.0, 100.0, 200.0, 200.0), 0.9, mask=mask)
    crops = select_crops(_frame(), [det], CropsConfig(pad=0.0, mask_background=True))
    crop = crops[0]
    assert crop.shape == (100, 100, 3)
    assert np.all(crop[50:, :] == 0)  # outside the mask: blanked
    assert np.all(crop[:, 50:] == 0)
    assert np.array_equal(crop[:50, :50], _frame().image[100:150, 100:150])  # inside: kept

    unmasked = select_crops(_frame(), [det], CropsConfig(pad=0.0, mask_background=False))
    assert np.array_equal(unmasked[0], _frame().image[100:200, 100:200])


def test_batch_crops_for_t2_shapes_and_dtypes() -> None:
    crops = [np.zeros((50, 80, 3), np.uint8), np.ones((30, 30, 3), np.uint8)]
    batch = batch_crops_for_t2(crops, target_size=(224, 224))
    assert batch.shape == (2, 224, 224, 3)
    assert batch.dtype == np.uint8

    chw = batch_crops_for_t2(crops, target_size=(64, 32), channels_first=True, normalize=True)
    assert chw.shape == (2, 3, 32, 64)
    assert chw.dtype == np.float32
    assert float(chw.max()) <= 1.0

    empty = batch_crops_for_t2([], target_size=(224, 224))
    assert empty.shape == (0, 224, 224, 3)
