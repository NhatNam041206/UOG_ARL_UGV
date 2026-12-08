"""Swappable leaf detector backend plugins and test-time augmentation."""

# The ONNX Runtime and TensorRT plugins are registered by importing their modules. The builtin
# list in core/registry.py is not edited for P7 (see the report, Requests to Claude), and every
# builtin detector module imports this package, so these imports run whenever a detector loads.
from leafbot.detectors import onnx_det as _onnx_det  # noqa: F401
from leafbot.detectors import openvino_det as _openvino_det  # noqa: F401
from leafbot.detectors import trt_det as _trt_det  # noqa: F401
