"""Unit tests for OpenVinoDetector, NMS-free YOLO26 decoding, and OnnxDetector thread options."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from leafbot.core.registry import DETECTORS, register_builtin_plugins
from leafbot.core.types import Frame
from leafbot.detectors.onnx_det import (
    OnnxDetector,
    OnnxDetectorConfig,
    decode_yolo_output,
)
from leafbot.detectors.openvino_det import OpenVinoDetector, OpenVinoDetectorConfig
from leafbot.runtime.backends import BackendUnavailable


def _sample_frame(w: int = 640, h: int = 480) -> Frame:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    return Frame(image=img, frame_id=1, timestamp=1.0, session_id="s1", camera_id="c0")


def test_openvino_registered_and_config_strict() -> None:
    register_builtin_plugins()
    assert "openvino" in DETECTORS
    cfg = OpenVinoDetectorConfig(weights="model.xml", imgsz=512, num_threads=6)
    assert cfg.device == "CPU"
    assert cfg.performance_hint == "LATENCY"
    assert cfg.num_threads == 6
    with pytest.raises(ValidationError):
        OpenVinoDetectorConfig(weights="model.xml", unknown_flag=123)  # type: ignore[call-arg]


def test_openvino_missing_dependency_raises_backend_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_path = tmp_path / "model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")
    det = OpenVinoDetector(OpenVinoDetectorConfig(weights=str(xml_path), imgsz=416))

    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "openvino" or name.startswith("openvino."):
            raise ImportError("simulated missing openvino")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    with pytest.raises(BackendUnavailable, match="openvino"):
        det.load({})


def test_decode_yolo_output_supports_nms_free_end2end_and_standard() -> None:
    # Case 1: NMS-free YOLO26 end-to-end output (1, 300, 6) -> [x1, y1, x2, y2, conf, cls]
    e2e = np.zeros((1, 300, 6), dtype=np.float32)
    e2e[0, 0] = [100.0, 120.0, 220.0, 260.0, 0.91, 0.0]
    e2e[0, 1] = [102.0, 122.0, 218.0, 258.0, 0.80, 0.0]  # overlapping box kept without NMS
    e2e[0, 2] = [10.0, 10.0, 40.0, 40.0, 0.05, 0.0]  # below conf=0.25
    decoded = decode_yolo_output(
        e2e,
        scale=1.0,
        left=0,
        top=0,
        orig_hw=(480, 640),
        conf=0.25,
        iou=0.5,
        max_det=300,
    )
    assert len(decoded) == 2
    assert decoded[0][1] == pytest.approx(0.91, abs=1e-5)
    assert decoded[0][0] == pytest.approx((100.0, 120.0, 220.0, 260.0), abs=1e-4)
    # NMS-free preserves both overlapping boxes sorted by score
    assert decoded[1][1] == pytest.approx(0.80, abs=1e-5)

    # Case 2: Standard Ultralytics (1, 5, N) -> [cx, cy, w, h, conf] with NMS
    std = np.zeros((1, 5, 100), dtype=np.float32)
    std[0, :, 0] = [160.0, 190.0, 120.0, 140.0, 0.88]
    std[0, :, 1] = [161.0, 191.0, 120.0, 140.0, 0.72]  # suppressed by NMS
    decoded_std = decode_yolo_output(
        std,
        scale=1.0,
        left=0,
        top=0,
        orig_hw=(480, 640),
        conf=0.25,
        iou=0.5,
        max_det=300,
    )
    assert len(decoded_std) == 1
    assert decoded_std[0][1] == pytest.approx(0.88, abs=1e-5)


def test_openvino_detector_stub_standard_and_end2end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_path = tmp_path / "yolo26n.xml"
    xml_path.write_text("<net/>", encoding="utf-8")
    (tmp_path / "yolo26n.bin").write_bytes(b"\x00\x01\x02\x03")

    compiled_props: dict[str, Any] = {}

    class _FakeCompiled:
        def __init__(self, out_arr: np.ndarray) -> None:
            self._out = out_arr
            self.calls = 0

        def output(self, idx: int = 0) -> str:
            return "output0"

        def __call__(self, inputs: list[np.ndarray]) -> dict[str, np.ndarray]:
            self.calls += 1
            assert inputs[0].shape == (1, 3, 512, 512)
            return {"output0": self._out}

    e2e_out = np.zeros((1, 300, 6), dtype=np.float32)
    # 640x480 letterboxed to 512: scale=0.8, new_w=512, new_h=384, left=0, top=64
    e2e_out[0, 0] = [80.0, 144.0, 240.0, 304.0, 0.87, 0.0]
    fake_compiled = _FakeCompiled(e2e_out)

    class _FakeCore:
        def read_model(self, model: str) -> str:
            return f"ir:{model}"

        def compile_model(
            self, model: Any, device_name: str, config: dict[str, Any] | None = None
        ) -> _FakeCompiled:
            compiled_props["device"] = device_name
            compiled_props["config"] = dict(config or {})
            return fake_compiled

    class _FakeOv:
        __version__ = "2026.5.0-test"
        Core = _FakeCore

    monkeypatch.setitem(__import__("sys").modules, "openvino", _FakeOv())

    det = OpenVinoDetector(
        OpenVinoDetectorConfig(
            weights=str(xml_path),
            imgsz=512,
            conf=0.25,
            num_threads=6,
            performance_hint="LATENCY",
            precision="int8",
        )
    )
    det.load({})
    assert compiled_props["device"] == "CPU"
    assert compiled_props["config"]["PERFORMANCE_HINT"] == "LATENCY"
    assert compiled_props["config"]["INFERENCE_NUM_THREADS"] == 6

    det.warmup(2)
    assert fake_compiled.calls == 2

    res = det.detect([_sample_frame(640, 480)])
    assert len(res) == 1 and len(res[0]) == 1
    d0 = res[0][0]
    assert d0.score_raw == pytest.approx(0.87, abs=1e-5)
    # Unletterboxed: x=(80..240)/0.8 = 100..300; y=(144-64..304-64)/0.8 = 100..300
    assert d0.box_xyxy == pytest.approx((100.0, 100.0, 300.0, 300.0), abs=1e-2)
    info = det.info()
    assert info["name"] == "openvino-cpu"
    assert info["precision"] == "int8"
    assert info["engine"]["num_threads"] == 6


def test_onnx_detector_optional_session_options_preserves_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default config keeps all new fields None
    default_cfg = OnnxDetectorConfig(weights="m.onnx")
    assert default_cfg.intra_op_num_threads is None
    assert default_cfg.inter_op_num_threads is None
    assert default_cfg.execution_mode is None

    onnx_path = tmp_path / "m.onnx"
    onnx_path.write_bytes(b"fake-onnx")

    captured: dict[str, Any] = {}

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.execution_mode = None

    class _FakeExecMode:
        ORT_SEQUENTIAL = "SEQ"
        ORT_PARALLEL = "PAR"

    class _FakeInput:
        name = "images"

    class _FakeSession:
        def __init__(
            self, path: str, *, sess_options: Any = None, providers: list[str] | None = None
        ) -> None:
            captured["sess_options"] = sess_options
            captured["providers"] = providers

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

    class _FakeOrt:
        __version__ = "1.28.0-test"
        SessionOptions = _FakeSessionOptions
        ExecutionMode = _FakeExecMode
        InferenceSession = _FakeSession

        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CPUExecutionProvider"]

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", _FakeOrt())

    # 1. Default: sess_options is None
    det_default = OnnxDetector(
        OnnxDetectorConfig(weights=str(onnx_path), providers=["CPUExecutionProvider"])
    )
    det_default.load({})
    assert captured["sess_options"] is None

    # 2. Explicit threads & sequential execution mode
    det_tuned = OnnxDetector(
        OnnxDetectorConfig(
            weights=str(onnx_path),
            providers=["CPUExecutionProvider"],
            intra_op_num_threads=6,
            inter_op_num_threads=1,
            execution_mode="sequential",
        )
    )
    det_tuned.load({})
    so = captured["sess_options"]
    assert so is not None
    assert so.intra_op_num_threads == 6
    assert so.inter_op_num_threads == 1
    assert so.execution_mode == "SEQ"
