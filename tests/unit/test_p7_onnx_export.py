"""P7.1 ONNX export: box parity with PyTorch on 20 synthetic images, opset 17, negative control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from ultralytics import YOLO

from leafbot.detectors.onnx_det import letterbox
from leafbot.export.onnx_export import (
    _pytorch_raw,
    _top_anchor_boxes,
    export_ultralytics_to_onnx,
    make_random_checkpoint,
    synthetic_parity_images,
    verify_onnx_box_parity,
)
from leafbot.storage import sha256_file


def test_export_is_opset_17_and_box_parity_under_one_pixel_on_20_images(
    random_pt_weights: Path, tmp_path: Path
) -> None:
    out = tmp_path / "model.onnx"
    res = export_ultralytics_to_onnx(random_pt_weights, out, imgsz=640, box_check_images=20)

    model = onnx.load(str(out))
    opsets = {imp.domain: imp.version for imp in model.opset_import}
    assert opsets.get("", opsets.get("ai.onnx")) == 17
    assert res.opset == 17
    assert res.onnx_sha256 == sha256_file(out)

    assert res.box_check_images == 20
    assert res.max_box_diff_px is not None
    assert res.max_box_diff_px < 1.0  # plan P7.1: max box difference < 1 px
    assert res.box_check_passed is True
    assert res.parity_passed is True  # raw tensor check (P4) still holds


def test_box_parity_is_not_vacuous_for_a_different_model(
    random_pt_weights: Path, tmp_path: Path
) -> None:
    """Negative control: an ONNX file from other weights must fail the same check."""
    other_pt = make_random_checkpoint(tmp_path / "other.pt", seed=12345)
    other_onnx = tmp_path / "other.onnx"
    export_ultralytics_to_onnx(other_pt, other_onnx, imgsz=640, box_check_images=0)

    images = synthetic_parity_images(20, size=640, seed=7)
    diff = verify_onnx_box_parity(random_pt_weights, other_onnx, imgsz=640, images=images)
    assert diff >= 1.0, "a mismatched model must exceed the 1 px tolerance"


def test_checkpoint_boxes_vary_per_anchor_so_the_check_has_power(random_pt_weights: Path) -> None:
    """The parity check is only meaningful if the decoded boxes are not all the same."""
    model = YOLO(str(random_pt_weights)).model.eval().to("cpu")
    img = synthetic_parity_images(1, size=640, seed=7)[0]
    nchw, _, _, _ = letterbox(img, 640)
    idx, boxes = _top_anchor_boxes(_pytorch_raw(model, nchw), 20)
    widths = boxes[:, 2] - boxes[:, 0]
    assert len(idx) == 20
    # Random-init heads give small box spreads; 0.1 px is the floor that rules out a degenerate
    # head whose boxes depend on the anchor grid alone. The negative control is the real test.
    assert float(np.std(widths)) > 0.1, "top-anchor box widths must vary"


def test_synthetic_parity_images_are_deterministic_and_correct_shape() -> None:
    a = synthetic_parity_images(3, size=320, seed=7)
    b = synthetic_parity_images(3, size=320, seed=7)
    assert len(a) == 3
    for x, y in zip(a, b, strict=True):
        assert x.shape == (320, 320, 3)
        assert x.dtype == np.uint8
        assert np.array_equal(x, y)


def test_box_check_requires_at_least_20_images(random_pt_weights: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="box_check_images"):
        export_ultralytics_to_onnx(
            random_pt_weights, tmp_path / "x.onnx", imgsz=640, box_check_images=5
        )
