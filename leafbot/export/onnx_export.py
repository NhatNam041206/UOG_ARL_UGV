"""PyTorch-to-ONNX (opset 17) export with two numerical checks against PyTorch (P4, P7.1).

1. Raw tensor check (P4): max absolute difference of the raw head output, `atol` 1e-2.
2. Box check (P7.1): decode the top-K anchors of the PyTorch and ONNX outputs with the deployment
   decoder (`leafbot.detectors.onnx_det`) and compare the box coordinates in model-input pixels.
   Requirement: max difference < 1 px over at least 20 images. The synthetic check runs here; the
   real-validation check runs on Colab through the queue (see docs/DEPLOY_EDGE.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leafbot.detectors.onnx_det import letterbox, yolo_scores_and_boxes
from leafbot.storage import atomic_copy, sha256_file
from leafbot.testing.synth import generate_synthetic_frame

BOX_CHECK_MIN_IMAGES = 20
BOX_CHECK_TOP_K = 20


@dataclass(frozen=True)
class OnnxExportResult:
    """Result metadata from exporting a trained model to ONNX."""

    onnx_path: Path
    onnx_sha256: str
    opset: int
    imgsz: int
    max_abs_diff: float
    parity_passed: bool
    max_box_diff_px: float | None = None
    box_check_images: int = 0
    box_check_passed: bool | None = None


def make_random_checkpoint(
    path: str | Path,
    *,
    seed: int,
    model_yaml: str = "yolo26n.yaml",
    init_std: float = 0.05,
    head_box_std: float = 0.3,
) -> Path:
    """Save an untrained YOLO checkpoint whose weights are non-degenerate.

    Ultralytics' default init leaves the box-regression branch almost uniform, so the decoded boxes
    depend only on the anchor grid and two different models look identical to the box check. Drawing
    every parameter from N(0, init_std) makes the boxes vary per anchor and per model. This is for
    engine-parity tests and benchmarks only; it never produces a usable detector.
    """
    import torch
    from ultralytics import YOLO

    torch.manual_seed(seed)
    yolo = YOLO(model_yaml)
    with torch.no_grad():
        for param in yolo.model.parameters():
            param.copy_(torch.randn_like(param) * init_std)
        # The global scale still leaves the box-regression branch nearly constant, so the head's
        # box convolutions get a larger scale. Boxes remain untrained (timing and parity only).
        for param in yolo.model.model[-1].cv2.parameters():
            param.copy_(torch.randn_like(param) * head_box_std)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(dest))
    return dest


def synthetic_parity_images(n: int, *, size: int, seed: int = 7) -> list[np.ndarray]:
    """Deterministic synthetic BGR images used as parity inputs (never real data)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    return [
        generate_synthetic_frame(rng, width=size, height=size, num_leaves=2)[0] for _ in range(n)
    ]


def _pytorch_raw(pt_model: object, nchw: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = pt_model(torch.from_numpy(nchw))  # type: ignore[operator]
    tensor = out[0] if isinstance(out, (tuple, list)) else out
    return tensor.detach().cpu().numpy()


def _top_anchor_boxes(raw: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(indices, xyxy boxes)` for the `top_k` anchors by max class score."""
    boxes, scores = yolo_scores_and_boxes(raw)
    order = np.argsort(-scores, kind="stable")[:top_k]
    return order, boxes[order]


def verify_onnx_box_parity(
    weights_path: str | Path,
    onnx_path: str | Path,
    *,
    imgsz: int,
    images: list[np.ndarray],
    top_k: int = BOX_CHECK_TOP_K,
) -> float:
    """Max box coordinate difference in model-input pixels over `images` and the top-K anchors.

    The same anchors are compared in both outputs (same index), so no NMS or sorting differences
    can hide an error. Preprocessing is the deployment letterbox.
    """
    import onnxruntime as ort
    from ultralytics import YOLO

    if not images:
        raise ValueError("At least one image is required for the box check.")
    pt_model = YOLO(str(weights_path)).model.eval().to("cpu")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    max_diff = 0.0
    for img in images:
        nchw, _, _, _ = letterbox(img, imgsz)
        pt_raw = _pytorch_raw(pt_model, nchw)
        onnx_raw = session.run(None, {input_name: nchw})[0]
        idx, pt_boxes = _top_anchor_boxes(pt_raw, top_k)
        onnx_boxes_all, _ = yolo_scores_and_boxes(onnx_raw)
        onnx_boxes = onnx_boxes_all[idx]
        if pt_boxes.shape != onnx_boxes.shape:
            raise ValueError(f"Output layout mismatch: {pt_raw.shape} vs {onnx_raw.shape}")
        max_diff = max(max_diff, float(np.max(np.abs(pt_boxes - onnx_boxes))))
    return round(max_diff, 6)


def verify_onnx_numerical_parity(
    weights_path: Path,
    onnx_path: Path,
    *,
    imgsz: int = 640,
    verify_images: list[np.ndarray] | None = None,
    atol: float = 1e-2,
) -> tuple[float, bool]:
    """Compare PyTorch Ultralytics forward pass output against ONNX Runtime CPU output (raw)."""
    import onnxruntime as ort
    from ultralytics import YOLO

    if verify_images:
        samples = verify_images
    else:
        samples = synthetic_parity_images(2, size=imgsz, seed=123)

    yolo = YOLO(str(weights_path))
    pt_model = yolo.model.eval().to("cpu")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    max_diff = 0.0
    shape_matched = True
    for img in samples:
        inp = _prepare_input_tensor(img, imgsz)
        pt_arr = _pytorch_raw(pt_model, inp)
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


def _prepare_input_tensor(image_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    """Letterbox preprocessing used for every parity and deployment input (NCHW float32)."""
    nchw, _, _, _ = letterbox(image_bgr, imgsz)
    return nchw


def export_ultralytics_to_onnx(
    weights_path: str | Path,
    out_onnx_path: str | Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    verify_images: list[np.ndarray] | None = None,
    atol: float = 1e-2,
    box_check_images: int = BOX_CHECK_MIN_IMAGES,
    box_atol_px: float = 1.0,
) -> OnnxExportResult:
    """Export an Ultralytics `.pt` checkpoint to ONNX (opset 17) and run both parity checks.

    `box_check_images` synthetic images are used for the box check (at least 20 by default).
    Set it to 0 to skip the box check (only the raw check runs, as in P4).
    """
    src_weights = Path(weights_path)
    if not src_weights.is_file():
        raise FileNotFoundError(f"Weights file not found for ONNX export: {src_weights}")
    if box_check_images not in (0,) and box_check_images < BOX_CHECK_MIN_IMAGES:
        raise ValueError(f"box_check_images must be 0 or >= {BOX_CHECK_MIN_IMAGES}.")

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

    box_diff: float | None = None
    box_passed: bool | None = None
    if box_check_images > 0:
        images = synthetic_parity_images(box_check_images, size=imgsz, seed=7)
        box_diff = verify_onnx_box_parity(src_weights, dest_path, imgsz=imgsz, images=images)
        box_passed = bool(box_diff < box_atol_px)

    return OnnxExportResult(
        onnx_path=dest_path,
        onnx_sha256=sha256_file(dest_path),
        opset=opset,
        imgsz=imgsz,
        max_abs_diff=max_diff,
        parity_passed=passed,
        max_box_diff_px=box_diff,
        box_check_images=box_check_images,
        box_check_passed=box_passed,
    )
