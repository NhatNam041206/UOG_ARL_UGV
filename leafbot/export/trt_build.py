"""Laptop-local TensorRT FP16 engine builder and engine/runtime version info (P7.2).

Engines are GPU- and driver-specific, so they are built on the RTX laptop from the synced ONNX file,
never on Colab. `build_fp16_engine` needs the `tensorrt` package and a CUDA GPU. On machines
without them it raises `BackendUnavailable` with the reason; it never writes a placeholder engine.

The TensorRT 10 builder calls below are not executed on this machine (BLOCKED: no tensorrt, no
CUDA). They are kept small and are verified only on the laptop.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from leafbot.runtime.backends import (
    BackendUnavailable,
    ort_available_providers,
    ort_version,
    tensorrt_status,
)
from leafbot.storage import atomic_write_json, sha256_file


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_driver_version() -> str | None:
    """Driver version from `nvidia-smi`, or `None` when it is not installed."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    lines = out.decode("utf-8").strip().splitlines()
    return lines[0].strip() if lines else None


def engine_version_info() -> dict[str, Any]:
    """Versions that define engine compatibility, for `run.json` (plan section 7).

    Only values read from installed packages or the driver are reported; missing items are `None`.
    """
    cuda_version: str | None = None
    gpu_name: str | None = None
    try:
        import torch

        cuda_version = torch.version.cuda
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort_version(),
        "onnxruntime_providers": ort_available_providers(),
        "tensorrt": tensorrt_status()[1],
        "cuda_runtime": cuda_version,
        "nvidia_driver": _nvidia_driver_version(),
        "gpu_name": gpu_name,
    }


def _convert_onnx_to_fp16(src: Path, dst: Path) -> Path:
    """Convert an FP32 ONNX graph to strongly-typed FP16 (keeping FP32 I/O) for TensorRT 11+."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(src))
    model_fp16 = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(dst))
    return dst


def build_fp16_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    *,
    fp16: bool = True,
    workspace_gb: float = 2.0,
) -> dict[str, Any]:
    """Build a serialized TensorRT engine from `onnx_path` and write it to `engine_path`.

    Supports both TensorRT 10 (`BuilderFlag.FP16`) and TensorRT 11+ (strongly-typed FP16 ONNX,
    where weak-typing `BuilderFlag.FP16` and `Builder.platform_has_fast_fp16` were removed).
    Raises `BackendUnavailable` when TensorRT is not importable.
    """
    src = Path(onnx_path)
    if not src.is_file():
        raise FileNotFoundError(f"ONNX file not found for TensorRT build: {src}")
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise BackendUnavailable(
            "TensorRT engine build is BLOCKED: the 'tensorrt' package is not installed on this "
            "machine. Build on the RTX laptop with the [trt] extra."
        ) from exc

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    has_fp16_flag = hasattr(trt.BuilderFlag, "FP16")

    fp16_mode = "disabled"
    with tempfile.TemporaryDirectory(prefix="leafbot_trt_") as tmp_dir:
        parse_src = src
        network_flags = 0
        if fp16:
            if not getattr(builder, "platform_has_fast_fp16", True):
                raise BackendUnavailable(
                    "This GPU has no fast FP16 support; build with fp16=False."
                )
            if has_fp16_flag:
                fp16_mode = "builder_flag_fp16"
            else:
                parse_src = _convert_onnx_to_fp16(src, Path(tmp_dir) / f"{src.stem}_fp16.onnx")
                strong_flag = getattr(
                    getattr(trt, "NetworkDefinitionCreationFlag", None), "STRONGLY_TYPED", 0
                )
                network_flags = int(strong_flag)
                fp16_mode = "strongly_typed_fp16_onnx"

        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(parse_src)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"TensorRT ONNX parse failed: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
        if fp16 and has_fp16_flag:
            config.set_flag(trt.BuilderFlag.FP16)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT returned no engine (build failed; see the log above).")

    dest = Path(engine_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(bytes(serialized))
    tmp.replace(dest)
    info = {
        "engine_path": str(dest),
        "engine_sha256": sha256_file(dest),
        "onnx_sha256": sha256_file(src),
        "fp16": bool(fp16),
        "fp16_mode": fp16_mode,
        "workspace_gb": float(workspace_gb),
        "versions": engine_version_info(),
    }
    atomic_write_json(dest.with_suffix(".build.json"), info)
    return info


def read_build_info(engine_path: str | Path) -> dict[str, Any] | None:
    """Return the build sidecar JSON written next to an engine, or `None`."""
    sidecar = Path(engine_path).with_suffix(".build.json")
    if not sidecar.is_file():
        return None
    return json.loads(sidecar.read_text(encoding="utf-8"))
