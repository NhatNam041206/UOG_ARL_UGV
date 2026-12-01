"""P7.2 detectors and the fallback chain TensorRT -> ORT CUDA -> ORT CPU.

Hand-computed oracles cover letterbox, box decoding and NMS. The chain is tested with explicit
provider and TensorRT overrides, and then for real on this machine (ORT CPU only, no TensorRT).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.detectors.onnx_det import (
    decode_yolo_output,
    letterbox,
    nms_numpy,
    yolo_scores_and_boxes,
)
from leafbot.export.trt_build import build_fp16_engine, engine_version_info
from leafbot.runtime.backends import (
    ORT_CPU,
    ORT_CUDA,
    BackendUnavailable,
    ort_available_providers,
    select_backend,
    select_providers,
    tensorrt_status,
)
from leafbot.testing.synth import generate_synthetic_frame

# ------------------------------------------------------------------ letterbox oracle


def test_letterbox_640x480_into_640_pads_top_and_bottom_by_80() -> None:
    # scale = min(640/480, 640/640) = 1; new size 640x480; pad_y = (640-480)/2 = 80.
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    nchw, scale, left, top = letterbox(img, 640)
    assert nchw.shape == (1, 3, 640, 640)
    assert nchw.dtype == np.float32
    assert scale == pytest.approx(1.0)
    assert (left, top) == (0, 80)
    assert nchw[0, 0, 0, 0] == pytest.approx(114 / 255.0)  # padding value
    assert nchw[0, 0, 100, 100] == pytest.approx(200 / 255.0)  # image content (RGB channel)


def test_letterbox_300x600_into_640_scales_by_16_over_15() -> None:
    # scale = min(640/300, 640/600) = 16/15 = 1.0666...; new size 640x320; pad_y = 160.
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    _, scale, left, top = letterbox(img, 640)
    assert scale == pytest.approx(16.0 / 15.0)
    assert (left, top) == (0, 160)


# ------------------------------------------------------------------ NMS and decode oracles


def test_nms_keeps_boxes_below_iou_threshold() -> None:
    # A=(80,90,120,110) area 800; B=(82,91,122,111) IoU(A,B)=722/878=0.822 -> suppressed.
    # C=(275,275,325,325) disjoint -> kept.
    boxes = np.array(
        [[80, 90, 120, 110], [82, 91, 122, 111], [275, 275, 325, 325]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.6], dtype=np.float32)
    assert nms_numpy(boxes, scores, 0.5).tolist() == [0, 2]
    assert nms_numpy(boxes, scores, 0.9).tolist() == [0, 1, 2]


def test_decode_identity_mapping_with_nms_matches_hand_boxes() -> None:
    # Raw (1, 5, 3): cx, cy, w, h, leaf score per anchor, model space == original (scale 1, pad 0).
    # A: centre (100,100) 40x20 -> (80,90,120,110), score 0.9
    # B: centre (102,101) 40x20 -> (82,91,122,111), score 0.8 (IoU with A 0.822 -> suppressed)
    # C: centre (300,300) 50x50 -> (275,275,325,325), score 0.6 (kept)
    raw = np.array(
        [
            [
                [100.0, 102.0, 300.0],  # cx
                [100.0, 101.0, 300.0],  # cy
                [40.0, 40.0, 50.0],  # w
                [20.0, 20.0, 50.0],  # h
                [0.9, 0.8, 0.6],  # score
            ]
        ],
        dtype=np.float32,
    )  # shape (1, 5, 3)
    dets = decode_yolo_output(
        raw,
        scale=1.0,
        left=0,
        top=0,
        orig_hw=(640, 640),
        conf=0.05,
        iou=0.5,
        max_det=300,
    )
    assert [round(s, 2) for _, s in dets] == [0.9, 0.6]
    assert dets[0][0] == pytest.approx((80.0, 90.0, 120.0, 110.0))
    assert dets[1][0] == pytest.approx((275.0, 275.0, 325.0, 325.0))


def test_decode_maps_back_through_letterbox_scale_and_padding() -> None:
    # Model box (190,110,230,130) with scale 2 and padding left 10, top 20:
    #   x = (190 - 10) / 2 = 90, y = (110 - 20) / 2 = 45, x2 = (230 - 10) / 2 = 110, y2 = 55.
    raw = np.array([[[210.0], [120.0], [40.0], [20.0], [0.9]]], dtype=np.float32)  # (1, 5, 1)
    dets = decode_yolo_output(
        raw, scale=2.0, left=10, top=20, orig_hw=(400, 400), conf=0.05, iou=0.5, max_det=10
    )
    assert dets[0][0] == pytest.approx((90.0, 45.0, 110.0, 55.0))


def test_decode_drops_below_confidence_and_clamps_to_frame() -> None:
    # Anchor 0: centre (5,5), 40x40 -> (-15,-15,25,25), score 0.9 -> clamped to (0,0,25,25).
    # Anchor 1: centre (50,50), 20x20, score 0.04 -> below conf 0.05 -> dropped.
    raw = np.array(
        [
            [
                [5.0, 50.0],  # cx
                [5.0, 50.0],  # cy
                [40.0, 20.0],  # w
                [40.0, 20.0],  # h
                [0.9, 0.04],  # score
            ]
        ],
        dtype=np.float32,
    )  # (1, 5, 2)
    dets = decode_yolo_output(
        raw, scale=1.0, left=0, top=0, orig_hw=(100, 100), conf=0.05, iou=0.5, max_det=10
    )
    assert len(dets) == 1
    assert dets[0][0] == pytest.approx((0.0, 0.0, 25.0, 25.0))
    assert dets[0][1] == pytest.approx(0.9)


def test_yolo_output_rejects_bad_layout() -> None:
    with pytest.raises(ValueError, match="raw YOLO output"):
        yolo_scores_and_boxes(np.zeros((1, 3, 10), dtype=np.float32))


# ------------------------------------------------------------------ provider chain


def test_select_providers_keeps_preference_order_and_rejects_none() -> None:
    assert select_providers([ORT_CUDA, ORT_CPU], [ORT_CPU, ORT_CUDA]) == [ORT_CUDA, ORT_CPU]
    assert select_providers([ORT_CUDA, ORT_CPU], [ORT_CPU]) == [ORT_CPU]
    with pytest.raises(BackendUnavailable, match="None of the requested"):
        select_providers([ORT_CUDA], [ORT_CPU])


@pytest.fixture()
def onnx_and_engine(tmp_path: Path, random_onnx_640: Path) -> tuple[Path, Path]:
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"placeholder-not-a-real-engine")  # existence only; never deserialized here
    return random_onnx_640, engine


def test_chain_uses_engine_when_tensorrt_is_available(onnx_and_engine: tuple[Path, Path]) -> None:
    onnx, engine = onnx_and_engine
    choice = select_backend(
        engine_path=str(engine),
        onnx_path=str(onnx),
        tensorrt_available=True,
        tensorrt_reason="tensorrt importable",
        ort_providers=[ORT_CUDA, ORT_CPU],
    )
    assert choice.stage == "tensorrt"
    assert choice.providers == ()
    assert [a.status for a in choice.attempts] == ["selected"]


def test_chain_falls_back_to_ort_cuda_when_engine_missing(
    tmp_path: Path, random_onnx_640: Path
) -> None:
    choice = select_backend(
        engine_path=str(tmp_path / "missing.engine"),
        onnx_path=str(random_onnx_640),
        tensorrt_available=True,
        tensorrt_reason="tensorrt importable",
        ort_providers=[ORT_CUDA, ORT_CPU],
    )
    assert choice.stage == "onnxruntime-cuda"
    assert choice.providers == (ORT_CUDA, ORT_CPU)
    trt = choice.attempts[0]
    assert (trt.stage, trt.status) == ("tensorrt", "unavailable")
    assert "engine file not found" in trt.reason


def test_chain_falls_back_to_ort_cpu_when_tensorrt_package_missing(
    onnx_and_engine: tuple[Path, Path],
) -> None:
    onnx, engine = onnx_and_engine
    choice = select_backend(
        engine_path=str(engine),
        onnx_path=str(onnx),
        tensorrt_available=False,
        tensorrt_reason="tensorrt Python package is not installed",
        ort_providers=[ORT_CPU],
    )
    assert choice.stage == "onnxruntime-cpu"
    assert choice.providers == (ORT_CPU,)
    assert [(a.stage, a.status) for a in choice.attempts] == [
        ("tensorrt", "unavailable"),
        ("onnxruntime-cuda", "unavailable"),
        ("onnxruntime-cpu", "selected"),
    ]


def test_chain_skips_tensorrt_when_disabled(onnx_and_engine: tuple[Path, Path]) -> None:
    onnx, engine = onnx_and_engine
    choice = select_backend(
        engine_path=str(engine),
        onnx_path=str(onnx),
        tensorrt_available=True,
        tensorrt_reason="x",
        ort_providers=[ORT_CPU],
        allow_tensorrt=False,
    )
    assert choice.stage == "onnxruntime-cpu"
    assert choice.attempts[0].status == "skipped"


def test_chain_fails_clearly_without_any_provider_or_onnx(
    tmp_path: Path, random_onnx_640: Path
) -> None:
    with pytest.raises(BackendUnavailable, match="No backend in the chain"):
        select_backend(
            engine_path=None,
            onnx_path=str(random_onnx_640),
            tensorrt_available=False,
            tensorrt_reason="x",
            ort_providers=[],
        )
    with pytest.raises(BackendUnavailable, match="no ONNX fallback"):
        select_backend(
            engine_path=None,
            onnx_path=None,
            tensorrt_available=False,
            tensorrt_reason="x",
            ort_providers=[ORT_CPU],
        )


def test_real_environment_probes_match_installed_packages() -> None:
    providers = ort_available_providers()
    assert ORT_CPU in providers  # onnxruntime CPU provider is present on this machine
    available, version, reason = tensorrt_status()
    assert available == (importlib.util.find_spec("tensorrt") is not None)
    assert reason
    assert (version is None) or isinstance(version, str)


# ------------------------------------------------------------------ ONNX detector (real ORT)


def _synthetic_frames(n: int = 2) -> list[Frame]:
    rng = np.random.default_rng(101)
    frames = []
    for i in range(n):
        img, _ = generate_synthetic_frame(rng, width=640, height=480, num_leaves=3)
        frames.append(
            Frame(image=img, frame_id=i, timestamp=0.1 * i, session_id="t", camera_id="c")
        )
    return frames


def test_onnx_detector_runs_on_cpu_with_contract_and_determinism(random_onnx_640: Path) -> None:
    register_builtin_plugins()
    cfg = {"type": "onnx", "weights": str(random_onnx_640), "imgsz": 640, "conf": 0.05}
    det = DETECTORS.create("onnx", cfg)
    det.load(cfg)
    det.warmup(1)
    frames = _synthetic_frames()
    out_a = det.detect(frames)
    out_b = det.detect(frames)

    assert len(out_a) == len(frames)
    for frame, dets_a, dets_b in zip(frames, out_a, out_b, strict=True):
        h, w = frame.image.shape[:2]
        assert [d.box_xyxy for d in dets_a] == [d.box_xyxy for d in dets_b]
        for d in dets_a:
            x1, y1, x2, y2 = d.box_xyxy
            assert 0.0 <= x1 < x2 <= float(w)
            assert 0.0 <= y1 < y2 <= float(h)
            assert 0.05 <= d.score_raw <= 1.0

    info = det.info()
    for key in ("name", "params", "imgsz", "precision", "weights_hash", "license"):
        assert key in info
    assert info["weights_hash"].startswith("sha256:")
    assert info["engine"]["providers_selected"] == [ORT_CPU]  # CUDA not present here
    assert det.name == "onnxruntime-cpu"


def test_onnx_detector_explicit_unavailable_provider_fails(random_onnx_640: Path) -> None:
    from leafbot.detectors.onnx_det import OnnxDetector, OnnxDetectorConfig

    det = OnnxDetector(
        OnnxDetectorConfig(weights=str(random_onnx_640), providers=["TensorrtExecutionProvider"])
    )
    with pytest.raises(BackendUnavailable):
        det.load({})


# ------------------------------------------------------------------ TRT detector fallback


def test_trt_detector_falls_back_to_onnx_on_this_machine(
    tmp_path: Path, random_onnx_640: Path
) -> None:
    register_builtin_plugins()
    cfg = {
        "type": "trt",
        "weights": str(tmp_path / "not_built.engine"),
        "onnx": str(random_onnx_640),
        "imgsz": 640,
    }
    det = DETECTORS.create("trt", cfg)
    det.load(cfg)
    assert det.name == "onnxruntime-cpu"
    engine = det.info()["engine"]
    assert engine["stage"] == "onnxruntime-cpu"
    assert engine["attempts"][0]["stage"] == "tensorrt"
    assert engine["attempts"][0]["status"] == "unavailable"
    dets = det.detect(_synthetic_frames(1))
    assert len(dets) == 1


def test_trt_detector_without_any_backend_fails(tmp_path: Path) -> None:
    from leafbot.detectors.trt_det import TrtDetector, TrtDetectorConfig

    det = TrtDetector(TrtDetectorConfig(weights=str(tmp_path / "x.engine"), onnx=None))
    with pytest.raises(BackendUnavailable):
        det.load({})


# ------------------------------------------------------------------ TensorRT build (BLOCKED here)


def test_tensorrt_build_is_blocked_here_with_a_clear_reason(
    tmp_path: Path, random_onnx_640: Path
) -> None:
    if importlib.util.find_spec("tensorrt") is not None:  # pragma: no cover - laptop only
        pytest.fail("tensorrt is installed here: the BLOCKED build test does not apply")
    with pytest.raises(BackendUnavailable, match="BLOCKED"):
        build_fp16_engine(random_onnx_640, tmp_path / "x.engine", fp16=True)
    assert not (tmp_path / "x.engine").exists()  # never writes a placeholder engine


def test_engine_version_info_reports_installed_components() -> None:
    info = engine_version_info()
    for key in (
        "onnxruntime",
        "tensorrt",
        "cuda_runtime",
        "nvidia_driver",
        "onnxruntime_providers",
    ):
        assert key in info
    assert info["onnxruntime"] is not None  # installed here
    assert info["tensorrt"] is None  # not installed here (BLOCKED for TensorRT)
    assert ORT_CPU in info["onnxruntime_providers"]
