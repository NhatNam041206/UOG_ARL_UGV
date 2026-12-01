"""PyTorch-to-ONNX (opset 17) export and numerical parity verification (P4 minimal; P7 extends)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from leafbot.storage import atomic_copy, sha256_file
from leafbot.testing.synth import generate_synthetic_frame


@dataclass(frozen=True)
class OnnxExportResult:
    """Result metadata from exporting a trained model to ONNX."""

    onnx_path: Path
    onnx_sha256: str
    opset: int
    imgsz: int
    max_abs_diff: float
    parity_passed: bool


def _prepare_input_tensor(image_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    resized = cv2.resize(image_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def verify_onnx_numerical_parity(
    weights_path: Path,
    onnx_path: Path,
    *,
    imgsz: int = 640,
    verify_images: list[np.ndarray] | None = None,
    atol: float = 1e-2,
) -> tuple[float, bool]:
    """Compare PyTorch Ultralytics forward pass output against ONNX Runtime CPU output."""
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    if verify_images:
        samples = verify_images
    else:
        rng = np.random.default_rng(123)
        samples = [
            generate_synthetic_frame(rng, width=imgsz, height=imgsz, num_leaves=2)[0]
            for _ in range(2)
        ]

    yolo = YOLO(str(weights_path))
    pt_model = yolo.model.eval().to("cpu")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    max_diff = 0.0
    shape_matched = True
    for img in samples:
        inp = _prepare_input_tensor(img, imgsz)
        with torch.no_grad():
            pt_out = pt_model(torch.from_numpy(inp))
        if isinstance(pt_out, (tuple, list)):
            pt_tensor = pt_out[0]
        elif isinstance(pt_out, dict):
            first_val = next(iter(pt_out.values()))
            pt_tensor = first_val[0] if isinstance(first_val, (tuple, list)) else first_val
        else:
            pt_tensor = pt_out
        pt_arr = pt_tensor.detach().cpu().numpy()

        ort_out = session.run(None, {input_name: inp})[0]
        if pt_arr.shape == ort_out.shape:
            diff = float(np.max(np.abs(pt_arr - ort_out)))
        elif pt_arr.size == ort_out.size:
            diff = float(np.max(np.abs(pt_arr.reshape(ort_out.shape) - ort_out)))
        else:
            shape_matched = False
            diff = float("inf")
        max_diff = max(max_diff, diff)

    passed = bool(shape_matched and np.isfinite(max_diff) and max_diff <= atol)
    return (round(max_diff, 6) if np.isfinite(max_diff) else max_diff), passed


def export_ultralytics_to_onnx(
    weights_path: str | Path,
    out_onnx_path: str | Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    verify_images: list[np.ndarray] | None = None,
    atol: float = 1e-2,
) -> OnnxExportResult:
    """Export an Ultralytics `.pt` checkpoint to ONNX (opset 17) and check numerical parity."""
    src_weights = Path(weights_path)
    if not src_weights.is_file():
        raise FileNotFoundError(f"Weights file not found for ONNX export: {src_weights}")

    from ultralytics import YOLO

    yolo = YOLO(str(src_weights))
    exported = yolo.export(
        format="onnx",
        imgsz=int(imgsz),
        opset=int(opset),
        simplify=False,
        dynamic=False,
    )
    exported_path = Path(str(exported))
    dest_path = Path(out_onnx_path)
    if exported_path.resolve() != dest_path.resolve():
        atomic_copy(exported_path, dest_path)

    max_diff, passed = verify_onnx_numerical_parity(
        src_weights, dest_path, imgsz=imgsz, verify_images=verify_images, atol=atol
    )
    return OnnxExportResult(
        onnx_path=dest_path,
        onnx_sha256=sha256_file(dest_path),
        opset=opset,
        imgsz=imgsz,
        max_abs_diff=max_diff,
        parity_passed=passed,
    )
