"""Unit tests for PersistenceGate (guard v2): k-of-n, hysteresis, grace, default-off."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.confidence.persistence_gate import PersistenceGate
from leafbot.core.config import PersistenceGateConfig, PipelineConfig
from leafbot.core.registry import POST_STAGES, register_builtin_plugins
from leafbot.core.types import Detection, Frame


def _frame(i: int, session: str = "s") -> Frame:
    return Frame(
        image=np.zeros((48, 64, 3), np.uint8),
        frame_id=i,
        timestamp=float(i),
        session_id=session,
        camera_id="c",
    )


def _det(box=(10.0, 10.0, 40.0, 40.0), score=0.8, status="accepted", reason=None) -> Detection:
    return Detection(
        box_xyxy=box, score_raw=score, score_cal=score, status=status, reject_reason=reason
    )


def _gate(**kw) -> PersistenceGate:
    return PersistenceGate(PersistenceGateConfig(enabled=True, **kw))


def test_registry_and_defaults_off() -> None:
    register_builtin_plugins()
    assert "persistence" in POST_STAGES
    assert PersistenceGateConfig().enabled is False
    assert PipelineConfig().persistence.enabled is False
    assert PipelineConfig().refine.enabled is False
    assert PipelineConfig().person.enabled is False


def test_invalid_config_rejected() -> None:
    with pytest.raises(ValidationError):
        PersistenceGateConfig(k=7, n=6)
    with pytest.raises(ValidationError):
        PersistenceGateConfig(enter_score=0.3, stay_score=0.5)
    with pytest.raises(ValidationError):
        PersistenceGateConfig(unknown_key=1)  # type: ignore[call-arg]


def test_disabled_gate_does_not_touch_detections() -> None:
    gate = PersistenceGate(PersistenceGateConfig())
    d = _det()
    out = gate.evaluate([d], _frame(0))
    assert out == [d] and d.status == "accepted" and d.reject_reason is None


def test_confirms_after_k_hits_with_confirming_reason() -> None:
    gate = _gate(k=4, n=6)
    statuses = []
    reasons = []
    for i in range(6):
        d = _det()
        gate.evaluate([d], _frame(i))
        statuses.append(d.status)
        reasons.append(d.reject_reason)
    assert statuses[:3] == ["uncertain"] * 3
    assert reasons[:3] == ["CONFIRMING (1/4)", "CONFIRMING (2/4)", "CONFIRMING (3/4)"]
    assert statuses[3:] == ["accepted"] * 3
    assert reasons[3] is None


def test_one_frame_flicker_never_confirms() -> None:
    gate = _gate()
    for i in range(30):
        # a box appears at a new place every frame: never matches the previous one
        x = 5.0 + (i % 2) * 300.0
        d = _det(box=(x, 10.0, x + 30.0, 40.0))
        gate.evaluate([d], _frame(i))
        assert d.status == "uncertain"


def test_hysteresis_enter_and_stay() -> None:
    # Scores never reach enter (0.5): never confirmed even after many hits.
    gate = _gate()
    for i in range(10):
        d = _det(score=0.45, status="rejected", reason="LOW_SCORE")
        gate.evaluate([d], _frame(i))
        assert d.status == "rejected"
    # One frame >= enter, then low-but-above-stay frames keep the track confirmed and rescued.
    gate = _gate(k=3, n=5)
    for i, s in enumerate([0.8, 0.8, 0.8]):
        gate.evaluate([_det(score=s)], _frame(i))
    d = _det(score=0.35, status="rejected", reason="LOW_SCORE")
    gate.evaluate([d], _frame(3))
    assert d.status == "accepted" and d.reject_reason is None
    # Below stay: not a candidate, not rescued
    d2 = _det(score=0.2, status="rejected", reason="LOW_SCORE")
    gate.evaluate([d2], _frame(4))
    assert d2.status == "rejected"


def test_grace_keeps_confirmed_track_and_then_drops_it() -> None:
    gate = _gate(k=2, n=4, grace=2)
    for i in range(3):
        gate.evaluate([_det()], _frame(i))
    gate.evaluate([], _frame(3))  # miss 1
    gate.evaluate([], _frame(4))  # miss 2
    d = _det()
    gate.evaluate([d], _frame(5))  # back inside grace: still confirmed
    assert d.status == "accepted"
    gate.evaluate([], _frame(6))
    gate.evaluate([], _frame(7))
    gate.evaluate([], _frame(8))  # miss 3 > grace: dropped
    d = _det()
    gate.evaluate([d], _frame(9))
    assert d.status == "uncertain"


def test_hold_missing_emits_ghost_inside_grace_only() -> None:
    gate = _gate(k=2, n=4, grace=1, hold_missing=True)
    for i in range(3):
        gate.evaluate([_det()], _frame(i))
    out = gate.evaluate([], _frame(3))
    assert len(out) == 1 and out[0].status == "accepted"
    out = gate.evaluate([], _frame(4))
    assert out == []


def test_session_change_resets() -> None:
    gate = _gate(k=2, n=4)
    for i in range(3):
        gate.evaluate([_det()], _frame(i, "a"))
    d = _det()
    gate.evaluate([d], _frame(3, "b"))
    assert d.status == "uncertain"


def test_guard_rejected_boxes_are_never_touched() -> None:
    gate = _gate()
    d = _det(status="rejected", reason="NON_LEAF_GUARD")
    gate.evaluate([d], _frame(0))
    assert d.status == "rejected" and d.reject_reason == "NON_LEAF_GUARD"


def test_two_objects_tracked_independently() -> None:
    gate = _gate(k=2, n=3)
    for i in range(3):
        a = _det(box=(5.0, 5.0, 30.0, 30.0))
        b = _det(box=(100.0, 5.0, 130.0, 30.0))
        gate.evaluate([a, b], _frame(i))
    assert a.status == "accepted" and b.status == "accepted"
    b2 = _det(box=(300.0, 5.0, 330.0, 30.0))
    a2 = _det(box=(5.0, 5.0, 30.0, 30.0))
    gate.evaluate([a2, b2], _frame(3))
    assert a2.status == "accepted" and b2.status == "uncertain"


def test_mean_n_score_mode() -> None:
    gate = _gate(k=2, n=3, score_mode="mean_n")
    for i, s in enumerate([0.9, 0.7, 0.8]):
        d = _det(score=s)
        gate.evaluate([d], _frame(i))
    assert d.score_cal == pytest.approx((0.9 + 0.7 + 0.8) / 3, abs=1e-5)


def _pipeline_cfg(tmp_path, extra: dict) -> PipelineConfig:
    import cv2

    in_dir = tmp_path / "imgs"
    in_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    img = np.clip(rng.normal((60, 140, 70), 40, (480, 640, 3)), 0, 255).astype(np.uint8)
    for i in range(8):
        cv2.imwrite(str(in_dir / f"f{i}.png"), img)
    cfg = {
        "source": {"type": "folder", "path": str(in_dir)},
        "preprocess": {"method": "none"},
        "roi": {"type": "full"},
        "detector": {"type": "dummy", "scores": [0.92, 0.9]},
        "tracker": {"type": "none", "enabled": False},
        "confidence": {"accept_threshold": 0.5},
        "mode": "sync",
        **extra,
    }
    return PipelineConfig.model_validate(cfg)


def test_pipeline_off_state_identical_and_gate_confirms_over_frames(tmp_path) -> None:
    from leafbot.core.pipeline import Pipeline

    off = Pipeline(_pipeline_cfg(tmp_path, {})).run(max_frames=6)
    assert all("persistence" not in r.timings_ms for r in off)
    assert all(d.status == "accepted" for d in off[0].detections)

    on_cfg = _pipeline_cfg(tmp_path, {"persistence": {"enabled": True, "k": 3, "n": 4}})
    on = Pipeline(on_cfg).run(max_frames=6)
    assert "persistence" in on[0].timings_ms
    first = [d.status for d in on[0].detections]
    last = [d.status for d in on[5].detections]
    assert first == ["uncertain", "uncertain"]
    assert last == ["accepted", "accepted"]
    assert on[0].detections[0].reject_reason == "CONFIRMING (1/3)"
    # same boxes and scores as the off state: only the status moved
    assert [d.box_xyxy for d in on[0].detections] == [d.box_xyxy for d in off[0].detections]
