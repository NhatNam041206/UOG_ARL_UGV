"""ONNX Runtime leaf detector plugin (P7.2): CUDA if available, else CPU.

The same letterbox preprocessing and raw-output decoder are used here, by the export parity check
(`leafbot.export.onnx_export`) and by the TensorRT backend (`trt_det.py`), so every backend decodes
boxes identically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from leafbot.core.config import StrictConfig
from leafbot.core.registry import DETECTORS
from leafbot.core.types import Detection, Frame
from leafbot.runtime.backends import (
    ORT_CPU,
    ORT_CUDA,
    BackendUnavailable,
    ort_version,
    select_providers,
)
from leafbot.storage import sha256_file

LETTERBOX_PAD_VALUE = 114
MAX_CANDIDATES = 3000  # top candidates by score entering NMS (ultralytics uses 30000)


def letterbox(image_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio, pad to `imgsz` square, return `(NCHW, scale, left, top)`.

    `scale` and the `(left, top)` padding map model-space pixels back to the original image:
    `x_orig = (x_model - left) / scale`.
    """
    h, w = image_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    left = int(round((imgsz - new_w) / 2 - 0.1))
    top = int(round((imgsz - new_h) / 2 - 0.1))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), LETTERBOX_PAD_VALUE, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(chw), float(scale), left, top


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy class-agnostic NMS on `(N, 4)` xyxy boxes; returns kept indices in score order."""
    if boxes.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def is_end2end_yolo_output(raw: np.ndarray) -> bool:
    """Return True if `raw` matches NMS-free end-to-end YOLO output `(1, M, 6)` / `(M, 6)`."""
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr.ndim == 2 and arr.shape[1] == 6 and arr.shape[0] != 6


def yolo_scores_and_boxes(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a raw Ultralytics head output into xyxy boxes and max class score.

    Supports both:
    - Standard head `(1, 4 + nc, N)` (`[cx, cy, w, h, cls_scores...]`).
    - NMS-free end-to-end head `(1, M, 6)` (`[x1, y1, x2, y2, score, class_id]`).

    Boxes are `(N, 4)` in model-input pixels; scores are `(N,)` in [0, 1].
    """
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"Unexpected raw YOLO output shape {raw.shape}; expected (1, 4+nc, N) or (1, M, 6)."
        )
    if arr.shape[1] == 6 and arr.shape[0] != 6:
        boxes = arr[:, :4]
        scores = arr[:, 4]
        return boxes, scores
    if arr.shape[0] < 5:
        raise ValueError(f"Unexpected raw YOLO output shape {raw.shape}; expected (1, 4+nc, N).")
    cx, cy, bw, bh = arr[0], arr[1], arr[2], arr[3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    scores = arr[4:].max(axis=0)
    return boxes, scores


def decode_yolo_output(
    raw: np.ndarray,
    *,
    scale: float,
    left: int,
    top: int,
    orig_hw: tuple[int, int],
    conf: float,
    iou: float,
    max_det: int,
) -> list[tuple[tuple[float, float, float, float], float]]:
    """Decode raw output to `((x1, y1, x2, y2), score)` in original image pixels.

    Standard `(1, 4+nc, N)` heads undergo greedy NMS; NMS-free `(1, M, 6)` heads skip NMS.
    """
    end2end = is_end2end_yolo_output(raw)
    boxes, scores = yolo_scores_and_boxes(raw)
    keep_conf = np.nonzero(scores >= conf)[0]
    if keep_conf.size == 0:
        return []
    if end2end:
        order = np.argsort(-scores[keep_conf], kind="stable")[:max_det]
        cand_boxes = boxes[keep_conf[order]]
        cand_scores = scores[keep_conf[order]]
        kept = np.arange(cand_boxes.shape[0], dtype=np.int64)
    else:
        if keep_conf.size > MAX_CANDIDATES:
            order = np.argsort(-scores[keep_conf], kind="stable")[:MAX_CANDIDATES]
            keep_conf = keep_conf[order]
        cand_boxes = boxes[keep_conf]
        cand_scores = scores[keep_conf]
        kept = nms_numpy(cand_boxes, cand_scores, iou)[:max_det]

    h, w = orig_hw
    out: list[tuple[tuple[float, float, float, float], float]] = []
    for idx in kept:
        x1, y1, x2, y2 = cand_boxes[idx]
        ox1 = min(max((x1 - left) / scale, 0.0), float(w))
        oy1 = min(max((y1 - top) / scale, 0.0), float(h))
        ox2 = min(max((x2 - left) / scale, 0.0), float(w))
        oy2 = min(max((y2 - top) / scale, 0.0), float(h))
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        out.append(((float(ox1), float(oy1), float(ox2), float(oy2)), float(cand_scores[idx])))
    return out


class OnnxDetectorConfig(StrictConfig):
    """Strict configuration for the ONNX Runtime detector."""

    type: Literal["onnx"] = "onnx"
    weights: str | None = None
    imgsz: int = Field(default=640, ge=32)
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1)
    license: str = "unknown"
    precision: Literal["fp32", "fp16", "int8"] = "fp32"
    providers: list[str] | None = None  # explicit ORT providers; None = CUDA then CPU chain
    intra_op_num_threads: int | None = Field(default=None, ge=1)
    inter_op_num_threads: int | None = Field(default=None, ge=1)
    execution_mode: Literal["sequential", "parallel"] | None = None


@DETECTORS.register("onnx", config_model=OnnxDetectorConfig)
class OnnxDetector:
    """ONNX Runtime detector: uses CUDA when ORT has it, otherwise the CPU provider."""

    name = "onnx"
    config_model = OnnxDetectorConfig

    def __init__(self, cfg: OnnxDetectorConfig) -> None:
        self.cfg = cfg
        self._session: Any = None
        self._input_name: str = ""
        self._providers: list[str] = []
        self._weights_hash: str | None = None
        self._ort_available: list[str] = []

    def load(self, cfg: dict[str, Any]) -> None:
        """Create the ONNX Runtime session with the providers selected from the chain."""
        merged = self.cfg.model_dump()
        merged.update({k: v for k, v in cfg.items() if k in OnnxDetectorConfig.model_fields})
        self.cfg = OnnxDetectorConfig.model_validate(merged)
        if not self.cfg.weights:
            raise ValueError("OnnxDetector requires 'weights' (path to an .onnx file).")
        onnx_path = Path(self.cfg.weights)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise BackendUnavailable(
                "onnxruntime is not installed. Install with: pip install onnxruntime "
                "(or the [train] extra)."
            ) from exc

        self._ort_available = list(ort.get_available_providers())
        requested = self.cfg.providers or [ORT_CUDA, ORT_CPU]
        selected = select_providers(requested, self._ort_available)
        sess_options = None
        if (
            self.cfg.intra_op_num_threads is not None
            or self.cfg.inter_op_num_threads is not None
            or self.cfg.execution_mode is not None
        ):
            sess_options = ort.SessionOptions()
            if self.cfg.intra_op_num_threads is not None:
                sess_options.intra_op_num_threads = int(self.cfg.intra_op_num_threads)
            if self.cfg.inter_op_num_threads is not None:
                sess_options.inter_op_num_threads = int(self.cfg.inter_op_num_threads)
            if self.cfg.execution_mode == "sequential":
                sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            elif self.cfg.execution_mode == "parallel":
                sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        if sess_options is not None:
            self._session = ort.InferenceSession(
                str(onnx_path), sess_options=sess_options, providers=selected
            )
        else:
            self._session = ort.InferenceSession(str(onnx_path), providers=selected)
        bound = list(self._session.get_providers())
        self._providers = bound or selected
        self._input_name = self._session.get_inputs()[0].name
        self._weights_hash = sha256_file(onnx_path)
        self.name = "onnxruntime-cuda" if self._providers[0] == ORT_CUDA else "onnxruntime-cpu"

    def warmup(self, n: int = 10) -> None:
        """Run `n` forward passes on a blank frame to stabilize allocations."""
        if self._session is None:
            self.load({})
        blank = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        tensor, _, _, _ = letterbox(blank, self.cfg.imgsz)
        for _ in range(max(0, int(n))):
            self._session.run(None, {self._input_name: tensor})

    def detect(self, frames: list[Frame]) -> list[list[Detection]]:
        """Run inference frame by frame (the exported graph has a fixed batch of 1)."""
        if self._session is None:
            self.load({})
        outputs: list[list[Detection]] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            tensor, scale, left, top = letterbox(frame.image, self.cfg.imgsz)
            raw = self._session.run(None, {self._input_name: tensor})[0]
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
        """Backend metadata for run records and the web app."""
        return {
            "name": self.name,
            "params": None,
            "imgsz": self.cfg.imgsz,
            "precision": self.cfg.precision,
            "weights_hash": f"sha256:{self._weights_hash}" if self._weights_hash else None,
            "license": self.cfg.license,
            "engine": {
                "onnxruntime": ort_version(),
                "providers_available": list(self._ort_available),
                "providers_selected": list(self._providers),
                "intra_op_num_threads": self.cfg.intra_op_num_threads,
                "inter_op_num_threads": self.cfg.inter_op_num_threads,
                "execution_mode": self.cfg.execution_mode,
            },
        }
