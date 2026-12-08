"""OpenVINO CPU leaf detector plugin (Phase I1: FP32 / INT8 IR, LATENCY hint).

Reuses the exact letterbox preprocessing and raw-output decoder (`decode_yolo_output`) from
`leafbot.detectors.onnx_det`, supporting both standard `(1, 4+nc, N)` YOLO heads and NMS-free
end-to-end `(1, M, 6)` YOLO26 heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame
from leafbot.detectors.onnx_det import decode_yolo_output, letterbox
from leafbot.runtime.backends import BackendUnavailable
from leafbot.storage import sha256_file


class OpenVinoDetectorConfig(StrictConfig):
    """Strict configuration for the OpenVINO leaf detector."""

    type: Literal["openvino"] = "openvino"
    weights: str | None = None  # path to .xml IR file or directory containing a single .xml
    imgsz: int = Field(default=640, ge=32)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1)
    device: str = "CPU"
    performance_hint: Literal["LATENCY", "THROUGHPUT", "CUMULATIVE_THROUGHPUT"] = "LATENCY"
    num_threads: int | None = Field(default=None, ge=1)
    precision: Literal["fp32", "fp16", "int8"] = "fp32"
    license: str = "unknown"


def _resolve_ir_xml(weights: str) -> Path:
    path = Path(weights)
    if path.is_dir():
        xmls = sorted(path.glob("*.xml"))
        if not xmls:
            raise FileNotFoundError(f"No OpenVINO .xml IR file found in directory: {path}")
        return xmls[0]
    if not path.is_file():
        raise FileNotFoundError(f"OpenVINO IR file not found: {path}")
    return path


@DETECTORS.register("openvino", config_model=OpenVinoDetectorConfig)
class OpenVinoDetector:
    """OpenVINO Runtime detector optimized for x86 CPU inference (FP32 / INT8)."""

    name = "openvino"
    config_model = OpenVinoDetectorConfig

    def __init__(self, cfg: OpenVinoDetectorConfig) -> None:
        self.cfg = cfg
        self._compiled: Any = None
        self._output_key: Any = None
        self._ov_version: str | None = None
        self._weights_hash: str | None = None
        self._xml_path: Path | None = None

    def load(self, cfg: dict[str, Any]) -> None:
        """Load and compile an OpenVINO IR `.xml`/`.bin` model on the configured device."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in OpenVinoDetectorConfig.model_fields})
        self.cfg = OpenVinoDetectorConfig.model_validate(merged)
        if not self.cfg.weights:
            raise ValueError("OpenVinoDetector requires 'weights' (path to an .xml IR file).")
        xml_path = _resolve_ir_xml(self.cfg.weights)

        try:
            import openvino as ov
        except ImportError as exc:
            raise BackendUnavailable(
                "openvino is not installed. Install inside the project venv with: "
                "pip install openvino"
            ) from exc

        core = ov.Core()
        model = core.read_model(str(xml_path))
        ov_config: dict[str, Any] = {"PERFORMANCE_HINT": self.cfg.performance_hint}
        if self.cfg.num_threads is not None:
            ov_config["INFERENCE_NUM_THREADS"] = int(self.cfg.num_threads)
            ov_config["NUM_STREAMS"] = 1

        self._compiled = core.compile_model(model, self.cfg.device, ov_config)
        self._output_key = self._compiled.output(0)
        self._ov_version = getattr(ov, "__version__", None)
        self._xml_path = xml_path
        bin_path = xml_path.with_suffix(".bin")
        hash_target = bin_path if bin_path.is_file() else xml_path
        self._weights_hash = sha256_file(hash_target)
        self.name = f"openvino-{self.cfg.device.lower()}"

    def warmup(self, n: int = 10) -> None:
        """Run `n` forward passes on a blank image to warm caches and JIT kernels."""
        if self._compiled is None:
            self.load({})
        blank = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        tensor, _, _, _ = letterbox(blank, self.cfg.imgsz)
        for _ in range(max(0, int(n))):
            self._compiled([tensor])

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Run single-batch inference over `frames` and decode boxes in original image space."""
        if self._compiled is None:
            self.load({})
        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            tensor, scale, left, top = letterbox(frame.image, self.cfg.imgsz)
            raw_map = self._compiled([tensor])
            raw = raw_map[self._output_key]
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
        """Backend metadata for evaluation records, benchmarks, and the web app."""
        return {
            "name": self.name,
            "params": None,
            "imgsz": self.cfg.imgsz,
            "precision": self.cfg.precision,
            "weights_hash": f"sha256:{self._weights_hash}" if self._weights_hash else None,
            "license": self.cfg.license,
            "engine": {
                "openvino": self._ov_version,
                "device": self.cfg.device,
                "performance_hint": self.cfg.performance_hint,
                "num_threads": self.cfg.num_threads,
                "xml_path": str(self._xml_path) if self._xml_path else None,
            },
        }
