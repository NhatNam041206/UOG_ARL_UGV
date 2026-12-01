"""TensorRT FP16 engine detector plugin (P7.2) with the fallback chain TRT -> ORT CUDA -> ORT CPU.

Selection is done by `leafbot.runtime.backends.select_backend` and recorded in `info()["engine"]`.
The TensorRT inference path (`TensorRTEngine`) is written against the TensorRT 10 Python API and
executes only on a machine with TensorRT and a CUDA GPU. On this development machine it is BLOCKED
(no tensorrt, no CUDA), so it is covered by the chain-selection tests and not by an inference test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame
from leafbot.detectors.onnx_det import (
    OnnxDetector,
    OnnxDetectorConfig,
    decode_yolo_output,
    letterbox,
)
from leafbot.runtime.backends import (
    STAGE_TENSORRT,
    BackendChoice,
    BackendUnavailable,
    ort_available_providers,
    select_backend,
    tensorrt_status,
)
from leafbot.storage import sha256_file


class TensorRTEngine:
    """Runs a serialized TensorRT engine on the GPU with torch CUDA buffers (TensorRT 10 API).

    BLOCKED on machines without TensorRT or CUDA; constructing it there raises BackendUnavailable.
    """

    def __init__(self, engine_path: str | Path) -> None:
        try:
            import tensorrt as trt
            import torch
        except ImportError as exc:
            raise BackendUnavailable(
                "TensorRT engine inference needs the 'tensorrt' and 'torch' (CUDA) packages. "
                "Install the [trt] extra on the RTX laptop."
            ) from exc
        if not torch.cuda.is_available():
            raise BackendUnavailable("TensorRT engine inference needs a CUDA GPU (none found).")

        self._torch = torch
        self._trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self._engine is None:
            raise BackendUnavailable(f"Failed to deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()
        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self._input_name = next(
            n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        )
        self._output_name = next(
            n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        )

    def infer(self, nchw: np.ndarray) -> np.ndarray:
        """Run one forward pass for a `(1, 3, H, W)` float32 tensor and return the raw output."""
        torch = self._torch
        inp = torch.from_numpy(nchw).to("cuda")
        self._context.set_input_shape(self._input_name, tuple(inp.shape))
        out_shape = tuple(self._context.get_tensor_shape(self._output_name))
        out = torch.empty(out_shape, dtype=torch.float32, device="cuda")
        self._context.set_tensor_address(self._input_name, int(inp.data_ptr()))
        self._context.set_tensor_address(self._output_name, int(out.data_ptr()))
        stream = torch.cuda.current_stream().cuda_stream
        self._context.execute_async_v3(stream)
        torch.cuda.current_stream().synchronize()
        return out.cpu().numpy()


class TrtDetectorConfig(StrictConfig):
    """Strict configuration for the TensorRT detector with ONNX fallback."""

    type: Literal["trt"] = "trt"
    weights: str | None = None  # serialized engine (.engine)
    onnx: str | None = None  # ONNX fallback (.onnx) used when the engine cannot run
    imgsz: int = Field(default=640, ge=32)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1)
    license: str = "unknown"
    allow_tensorrt: bool = True


@DETECTORS.register("trt", config_model=TrtDetectorConfig)
class TrtDetector:
    """Detector that runs the first working backend in TensorRT -> ORT CUDA -> ORT CPU order."""

    name = "trt"
    config_model = TrtDetectorConfig

    def __init__(self, cfg: TrtDetectorConfig) -> None:
        self.cfg = cfg
        self._choice: BackendChoice | None = None
        self._engine: TensorRTEngine | None = None
        self._onnx: OnnxDetector | None = None
        self._engine_hash: str | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Select the backend through the chain and load the chosen one."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in TrtDetectorConfig.model_fields})
        self.cfg = TrtDetectorConfig.model_validate(merged)

        available, _version, reason = tensorrt_status()
        self._choice = select_backend(
            engine_path=self.cfg.weights,
            onnx_path=self.cfg.onnx,
            tensorrt_available=available,
            tensorrt_reason=reason,
            ort_providers=ort_available_providers(),
            allow_tensorrt=self.cfg.allow_tensorrt,
        )
        if self._choice.stage == STAGE_TENSORRT:
            self._engine = TensorRTEngine(self.cfg.weights or "")
            self._engine_hash = sha256_file(Path(self.cfg.weights or ""))
            self.name = "tensorrt"
            return

        self._onnx = OnnxDetector(
            OnnxDetectorConfig(
                weights=self.cfg.onnx,
                imgsz=self.cfg.imgsz,
                conf=self.cfg.conf,
                iou=self.cfg.iou,
                max_det=self.cfg.max_det,
                license=self.cfg.license,
                providers=list(self._choice.providers),
            )
        )
        self._onnx.load({})
        self.name = self._onnx.name

    def warmup(self, n: int = 10) -> None:
        """Warm up the loaded backend."""
        if self._choice is None:
            self.load({})
        if self._onnx is not None:
            self._onnx.warmup(n)
            return
        blank = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        nchw, _, _, _ = letterbox(blank, self.cfg.imgsz)
        for _ in range(max(0, int(n))):
            self._run_engine(nchw)

    def _run_engine(self, nchw: np.ndarray) -> np.ndarray:
        if self._engine is None:
            raise RuntimeError("TensorRT engine is not loaded.")
        return self._engine.infer(nchw)

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Run the selected backend frame by frame."""
        if self._choice is None:
            self.load({})
        if self._onnx is not None:
            return self._onnx.detect(frames)
        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            nchw, scale, left, top = letterbox(frame.image, self.cfg.imgsz)
            raw = self._run_engine(nchw)
            decoded = decode_yolo_output(
                raw,
                scale=scale,
                left=left,
                top=top,
                orig_hw=(h, w),
                conf=self.cfg.conf,
                iou=self.cfg.iou,
                max_det=self.cfg.max_det,
            )
            outputs.append(
                [Detection(box_xyxy=box, score_raw=float(score)) for box, score in decoded]
            )
        return outputs

    def info(self) -> dict[str, Any]:
        """Backend metadata including the fallback chain, for run records."""
        engine_info: dict[str, Any] = {}
        if self._choice is not None:
            engine_info = self._choice.as_dict()
        return {
            "name": self.name,
            "params": None,
            "imgsz": self.cfg.imgsz,
            # The engine's precision is fixed at build time and not read back here.
            "precision": "engine" if self._engine is not None else "fp32",
            "weights_hash": f"sha256:{self._engine_hash}" if self._engine_hash else None,
            "license": self.cfg.license,
            "engine": engine_info,
        }
