"""Unit tests for BoxRefiner, PersonSuppressor rules and the flatness cues (guard v2)."""

from __future__ import annotations

import cv2
import numpy as np

from leafbot.confidence.box_refiner import BoxRefiner
from leafbot.confidence.leafness_guard import LeafnessGuard, LeafnessGuardConfig
from leafbot.confidence.person_suppressor import PersonSuppressor, cut_person
from leafbot.confidence.photographic_cues import CUE_NAMES, normalise_cue, raw_cues
from leafbot.core.config import BoxRefinerConfig, PersonSuppressorConfig
from leafbot.core.types import Detection, Frame


def _scene() -> np.ndarray:
    img = np.full((300, 600, 3), (170, 170, 175), np.uint8)  # gray wall
    cv2.ellipse(img, (140, 150), (70, 40), 15, 0, 360, (35, 150, 45), -1)  # green leaf
    cv2.rectangle(img, (260, 20), (420, 290), (90, 70, 60), -1)  # person-like dark body
    cv2.circle(img, (340, 60), 30, (120, 150, 200), -1)  # skin-ish head
    return img


def _frame(img: np.ndarray) -> Frame:
    return Frame(image=img, frame_id=0, timestamp=0.0, session_id="s", camera_id="c")


def test_refiner_shrinks_box_that_includes_a_non_foliage_region() -> None:
    img = _scene()
    box = (50.0, 90.0, 430.0, 280.0)  # leaf + person body
    ref = BoxRefiner(BoxRefinerConfig(enabled=True))
    boxes, info = ref.refine_box(img, box)
    assert info["action"] in {"shrunk", "split"}
    x1, y1, x2, y2 = boxes[0]
    assert x2 < 300.0 and x1 >= 50.0  # person columns are gone
    assert (x2 - x1) * (y2 - y1) < (box[2] - box[0]) * (box[3] - box[1]) * 0.6


def test_refiner_keeps_pure_leaf_box_and_weak_evidence() -> None:
    img = _scene()
    ref = BoxRefiner(BoxRefinerConfig(enabled=True))
    box = (70.0, 110.0, 210.0, 190.0)
    boxes, info = ref.refine_box(img, box)
    assert boxes == [box] and info["action"].startswith("kept")
    gray = (350.0, 150.0, 560.0, 280.0)  # no green at all
    boxes, info = ref.refine_box(img, gray)
    assert boxes == [gray] and info["action"] == "kept_weak_core"


def test_refiner_keeps_diseased_region_attached_to_green() -> None:
    img = np.full((200, 300, 3), (170, 170, 175), np.uint8)
    cv2.ellipse(img, (110, 100), (80, 45), 0, 0, 360, (35, 150, 45), -1)
    cv2.ellipse(img, (190, 100), (35, 30), 0, 0, 360, (35, 120, 190), -1)  # rust patch touching
    box = (20.0, 40.0, 290.0, 170.0)
    boxes, _ = BoxRefiner(BoxRefinerConfig(enabled=True, grow_frac=0.3)).refine_box(img, box)
    assert boxes[0][2] >= 215.0  # rust patch stays inside the refined box


def test_refiner_disabled_changes_nothing() -> None:
    img = _scene()
    det = Detection(box_xyxy=(50.0, 90.0, 430.0, 280.0), score_raw=0.8, score_cal=0.8)
    out = BoxRefiner(BoxRefinerConfig()).evaluate([det], _frame(img))
    assert out == [det] and det.box_xyxy == (50.0, 90.0, 430.0, 280.0)


def test_refiner_split_far_apart_blobs() -> None:
    img = np.full((200, 600, 3), (170, 170, 175), np.uint8)
    cv2.ellipse(img, (80, 100), (60, 40), 0, 0, 360, (35, 150, 45), -1)
    cv2.ellipse(img, (520, 100), (60, 40), 0, 0, 360, (35, 150, 45), -1)
    box = (10.0, 30.0, 590.0, 180.0)
    boxes, info = BoxRefiner(BoxRefinerConfig(enabled=True)).refine_box(img, box)
    assert info["action"] == "split" and len(boxes) == 2
    one, info1 = BoxRefiner(BoxRefinerConfig(enabled=True, allow_split=False)).refine_box(img, box)
    assert len(one) == 1


def test_cut_person_and_rules() -> None:
    leaf = (0.0, 0.0, 400.0, 200.0)
    person = (250.0, 0.0, 400.0, 200.0)
    assert cut_person(leaf, person) == (0.0, 0.0, 250.0, 200.0)

    sup = PersonSuppressor(PersonSuppressorConfig(enabled=False))
    img = _scene()
    inside = Detection(box_xyxy=(270.0, 100.0, 410.0, 280.0), score_raw=0.8, score_cal=0.8)
    straddle = Detection(box_xyxy=(50.0, 90.0, 430.0, 280.0), score_raw=0.8, score_cal=0.8)
    leaf_only = Detection(box_xyxy=(70.0, 110.0, 210.0, 190.0), score_raw=0.8, score_cal=0.8)
    sup.apply_rules([inside, straddle, leaf_only], img, [(255.0, 10.0, 425.0, 295.0)])
    assert inside.status == "rejected" and inside.reject_reason == "PERSON"
    assert straddle.status == "accepted" and straddle.box_xyxy[2] <= 255.0
    assert leaf_only.status == "accepted" and leaf_only.box_xyxy == (70.0, 110.0, 210.0, 190.0)


def test_person_green_box_is_never_rejected() -> None:
    img = np.full((300, 600, 3), (170, 170, 175), np.uint8)
    cv2.rectangle(img, (270, 100), (410, 280), (35, 150, 45), -1)  # green held in front of body
    det = Detection(box_xyxy=(270.0, 100.0, 410.0, 280.0), score_raw=0.8, score_cal=0.8)
    PersonSuppressor(PersonSuppressorConfig()).apply_rules(
        [det], img, [(255.0, 10.0, 425.0, 295.0)]
    )
    assert det.status == "accepted"


def test_person_suppressor_disabled_is_noop_and_needs_no_weights() -> None:
    sup = PersonSuppressor(PersonSuppressorConfig())
    det = Detection(box_xyxy=(0.0, 0.0, 10.0, 10.0), score_raw=0.8, score_cal=0.8)
    assert sup.evaluate([det], _frame(_scene())) == [det]


def test_flatness_cues_separate_flat_from_textured() -> None:
    rng = np.random.default_rng(0)
    flat = np.full((64, 64, 3), (50, 150, 50), np.uint8)
    photo = np.clip(
        np.full((64, 64, 3), (60, 140, 70), np.float32) + rng.normal(0, 14, (64, 64, 3)), 0, 255
    ).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)
    rf, rp = raw_cues(flat), raw_cues(photo)
    assert rp["colorvar"] > rf["colorvar"]
    assert rp["ncolors"] > rf["ncolors"]
    assert set(rf) == set(CUE_NAMES)
    assert all(0.0 <= normalise_cue(n, rf[n]) <= 1.0 for n in CUE_NAMES)


def test_guard_output_unchanged_when_flatness_cue_off_or_zero_weight() -> None:
    img = _scene()
    frame = _frame(img)
    det = Detection(box_xyxy=(70.0, 110.0, 210.0, 190.0), score_raw=0.85, score_cal=0.85)
    base = LeafnessGuard(LeafnessGuardConfig(enabled=True, use_temporal=False))
    flat0 = LeafnessGuard(
        LeafnessGuardConfig(enabled=True, use_temporal=False, use_flatness_cue=True)
    )
    a = base.score_detection(det, frame).leafness_score
    b = flat0.score_detection(det, frame).leafness_score
    assert a == b
    flat1 = LeafnessGuard(
        LeafnessGuardConfig(
            enabled=True, use_temporal=False, use_flatness_cue=True, weight_flat_colorvar=2.0
        )
    )
    assert flat1.score_detection(det, frame).features.flat_cues  # computed


def test_union_box_is_cut_towards_the_green_side_not_rejected() -> None:
    img = np.full((300, 600, 3), (170, 170, 175), np.uint8)
    cv2.rectangle(img, (150, 20), (350, 290), (90, 70, 60), -1)  # person body
    cv2.ellipse(img, (440, 150), (50, 35), 20, 0, 360, (35, 150, 45), -1)  # leaf on the right
    union = Detection(box_xyxy=(150.0, 10.0, 500.0, 295.0), score_raw=0.8, score_cal=0.8)
    sup = PersonSuppressor(PersonSuppressorConfig())
    sup.apply_rules([union], img, [(140.0, 10.0, 360.0, 295.0)])
    assert union.status == "accepted"
    assert union.box_xyxy[0] >= 360.0  # the strip beside the person that holds the leaf
