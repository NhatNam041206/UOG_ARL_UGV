"""Contract tests that every runnable registered detector backend must pass."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Detection, Frame
from leafbot.testing.synth import generate_synthetic_frame

REQUIRED_INFO_KEYS: tuple[str, ...] = (
    "name",
    "params",
    "imgsz",
    "precision",
    "weights_hash",
    "license",
)


@pytest.mark.parametrize(
    ("detector_name", "cfg"),
    [
        ("dummy", {"type": "dummy"}),
        ("classical_exg", {"type": "classical_exg", "variant": "exg_otsu"}),
        ("classical_exg", {"type": "classical_exg", "variant": "exg_exr"}),
        ("classical_exg", {"type": "classical_exg", "variant": "hsv"}),
        ("classical_exg", {"type": "classical_exg", "variant": "watershed"}),
        (
            "yolo_ultralytics",
            {
                "type": "yolo_ultralytics",
                "weights": "yolo26n.yaml",
                "imgsz": 160,
                "conf": 0.01,
                "device": "cpu",
            },
        ),
    ],
)
def test_detector_contract(detector_name: str, cfg: dict[str, Any]) -> None:
    """Every detector returns valid Detection types, in-bounds coords, determinism, and info()."""
    register_builtin_plugins()
    det = DETECTORS.create(detector_name, cfg)
    det.load(cfg)
    det.warmup(1)

    info = det.info()
    for key in REQUIRED_INFO_KEYS:
        assert key in info, f"Detector {detector_name} info() missing '{key}'"

    rng = np.random.default_rng(101)
    img_a, _ = generate_synthetic_frame(rng, width=640, height=480, num_leaves=3)
    img_b, _ = generate_synthetic_frame(rng, width=640, height=480, num_leaves=2)
    frames = [
        Frame(image=img_a, frame_id=0, timestamp=0.0, session_id="contract", camera_id="c0"),
        Frame(image=img_b, frame_id=1, timestamp=0.1, session_id="contract", camera_id="c0"),
    ]

    out_1 = det.detect(frames)
    out_2 = det.detect(frames)

    assert len(out_1) == len(frames)
    assert len(out_2) == len(frames)

    for frame, dets_1, dets_2 in zip(frames, out_1, out_2, strict=True):
        h, w = frame.image.shape[:2]
        assert len(dets_1) == len(dets_2)
        for d1, d2 in zip(dets_1, dets_2, strict=True):
            assert isinstance(d1, Detection)
            x1, y1, x2, y2 = d1.box_xyxy
            assert 0.0 <= x1 < x2 <= float(w)
            assert 0.0 <= y1 < y2 <= float(h)
            assert 0.0 <= d1.score_raw <= 1.0
            # Deterministic output on identical inputs
            assert d1.box_xyxy == d2.box_xyxy
            assert d1.score_raw == d2.score_raw


@pytest.mark.parametrize(
    ("detector_name", "pkg_name", "valid_cfg", "expected_license"),
    [
        ("rfdetr", "rfdetr", {"type": "rfdetr", "variant": "nano", "imgsz": 560}, "Apache-2.0"),
        ("mmdet", "mmdet", {"type": "mmdet", "imgsz": 640}, "Apache-2.0"),
    ],
)
def test_optional_detector_registration_and_lazy_import(
    detector_name: str,
    pkg_name: str,
    valid_cfg: dict[str, Any],
    expected_license: str,
) -> None:
    """Optional detectors validate strict configs, expose info(), and fail cleanly if absent."""
    register_builtin_plugins()
    assert detector_name in DETECTORS

    det = DETECTORS.create(detector_name, valid_cfg)
    info = det.info()
    for key in REQUIRED_INFO_KEYS:
        assert key in info
    assert info["license"] == expected_license

    with pytest.raises(ValidationError):
        DETECTORS.validate_config(detector_name, {**valid_cfg, "unknown_key": 123})

    if importlib.util.find_spec(pkg_name) is None:
        with pytest.raises(ImportError, match=pkg_name):
            det.load(valid_cfg)
