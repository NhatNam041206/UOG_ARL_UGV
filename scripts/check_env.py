"""Environment verification script for Leafbot vision (Colab and laptop).

Prints Python, PyTorch, CUDA, GPU name, VRAM, OpenCV, ONNX Runtime providers,
TensorRT (if present), and whether ARTIFACT_ROOT is reachable.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

COLAB_DEFAULT_ARTIFACT_ROOT = "/content/drive/MyDrive/leafbot"


def detect_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab") is not None


def resolve_artifact_root(cli_override: str | None = None) -> tuple[Path | None, str]:
    """Resolve ARTIFACT_ROOT from CLI flag, environment variable, or Colab default."""
    if cli_override:
        return Path(cli_override), "cli"
    env_val = os.environ.get("ARTIFACT_ROOT")
    if env_val:
        return Path(env_val), "env:ARTIFACT_ROOT"
    if detect_colab():
        return Path(COLAB_DEFAULT_ARTIFACT_ROOT), "colab-default"
    return None, "unset"


def check_artifact_root(path: Path | None) -> dict[str, Any]:
    """Check whether the resolved ARTIFACT_ROOT exists and is accessible."""
    if path is None:
        return {
            "path": None,
            "reachable": False,
            "exists": False,
            "is_dir": False,
            "writable": False,
            "reason": "ARTIFACT_ROOT environment variable is not set.",
        }
    exists = path.exists()
    is_dir = path.is_dir()
    writable = os.access(path, os.W_OK) if is_dir else False
    reachable = exists and is_dir and writable
    if reachable:
        reason = "ok"
    elif not exists:
        reason = "Path does not exist."
    elif not is_dir:
        reason = "Path is not a directory."
    else:
        reason = "Directory is not writable."
    return {
        "path": str(path),
        "reachable": reachable,
        "exists": exists,
        "is_dir": is_dir,
        "writable": writable,
        "reason": reason,
    }


def collect_env_info(artifact_root_override: str | None = None) -> dict[str, Any]:
    """Collect hardware, runtime library, and ARTIFACT_ROOT diagnostics."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "is_colab": detect_colab(),
    }

    # PyTorch / CUDA / GPU / VRAM
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpus: list[dict[str, Any]] = []
        if cuda_available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_bytes = int(props.total_memory)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_mb": round(vram_bytes / (1024 * 1024), 1),
                        "vram_gb": round(vram_bytes / (1024**3), 2),
                    }
                )
        info["torch"] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "gpus": gpus,
        }
    except ImportError:
        info["torch"] = {
            "installed": False,
            "version": None,
            "cuda_available": False,
            "cuda_version": None,
            "gpus": [],
        }

    # OpenCV
    try:
        import cv2

        info["opencv"] = {"installed": True, "version": cv2.__version__}
    except ImportError:
        info["opencv"] = {"installed": False, "version": None}

    # ONNX Runtime
    try:
        import onnxruntime as ort

        info["onnxruntime"] = {
            "installed": True,
            "version": ort.__version__,
            "providers": list(ort.get_available_providers()),
        }
    except ImportError:
        info["onnxruntime"] = {"installed": False, "version": None, "providers": []}

    # TensorRT (optional)
    try:
        import tensorrt as trt

        info["tensorrt"] = {"installed": True, "version": getattr(trt, "__version__", "installed")}
    except ImportError:
        info["tensorrt"] = {"installed": False, "version": None}

    # ARTIFACT_ROOT
    root_path, source = resolve_artifact_root(artifact_root_override)
    artifact_status = check_artifact_root(root_path)
    artifact_status["source"] = source
    info["artifact_root"] = artifact_status

    return info


def format_env_report(info: dict[str, Any]) -> str:
    """Format environment diagnostics as human-readable text."""
    lines: list[str] = [
        "=== Leafbot Vision Environment Check ===",
        f"Python:         {info['python_version']} ({info['python_executable']})",
        f"Platform:       {info['platform']}",
        f"Environment:    {'Google Colab' if info['is_colab'] else 'Local / Laptop'}",
    ]

    torch_info = info["torch"]
    if torch_info["installed"]:
        lines.append(f"PyTorch:        {torch_info['version']}")
        cuda_avail = torch_info["cuda_available"]
        cuda_ver = torch_info["cuda_version"]
        lines.append(f"CUDA available: {cuda_avail} (CUDA: {cuda_ver})")
        if torch_info["gpus"]:
            for gpu in torch_info["gpus"]:
                lines.append(
                    f"GPU [{gpu['index']}]:        {gpu['name']} "
                    f"(VRAM: {gpu['vram_gb']:.2f} GB / {gpu['vram_mb']:.1f} MB)"
                )
        else:
            lines.append("GPU:            none detected by PyTorch CUDA")
    else:
        lines.append("PyTorch:        not installed")
        lines.append("CUDA available: False")
        lines.append("GPU:            unavailable (PyTorch not installed)")

    cv_info = info["opencv"]
    cv_ver = cv_info["version"] if cv_info["installed"] else "not installed"
    lines.append(f"OpenCV:         {cv_ver}")

    ort_info = info["onnxruntime"]
    if ort_info["installed"]:
        providers = ", ".join(ort_info["providers"]) if ort_info["providers"] else "none"
        lines.append(f"ONNX Runtime:   {ort_info['version']} (providers: {providers})")
    else:
        lines.append("ONNX Runtime:   not installed")

    trt_info = info["tensorrt"]
    trt_ver = trt_info["version"] if trt_info["installed"] else "not installed"
    lines.append(f"TensorRT:       {trt_ver}")

    art = info["artifact_root"]
    art_path = art["path"] if art["path"] is not None else "<unset>"
    lines.append(
        f"ARTIFACT_ROOT:  {art_path} (source: {art['source']}, "
        f"reachable: {art['reachable']}, status: {art['reason']})"
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scripts/check_env.py."""
    parser = argparse.ArgumentParser(description="Check Leafbot vision runtime environment.")
    parser.add_argument(
        "--artifact-root",
        default=None,
        help="Optional override path to check as ARTIFACT_ROOT.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print output as JSON instead of plain text.",
    )
    args = parser.parse_args(argv)

    info = collect_env_info(artifact_root_override=args.artifact_root)
    if args.as_json:
        print(json.dumps(info, indent=2))
    else:
        print(format_env_report(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
