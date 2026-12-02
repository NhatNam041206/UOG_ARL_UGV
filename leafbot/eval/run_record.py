"""Provenance run record generation and validation (`run.json`, P3.6)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from leafbot.core.config import config_hash

REQUIRED_RUN_RECORD_FIELDS: tuple[str, ...] = (
    "git_sha",
    "config_hash",
    "weights_hash",
    "dataset_version",
    "hardware",
    "library_versions",
)


def get_git_sha(cwd: Path | None = None) -> str:
    """Return current git HEAD SHA (with `-dirty` suffix if modified), or `unknown`."""
    target = str(cwd) if cwd is not None else str(Path(__file__).resolve().parents[2])
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=target, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        dirty = (
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=target,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def collect_hardware_info() -> dict[str, Any]:
    """Collect CPU, OS, and CUDA GPU hardware metadata for `run.json`."""
    gpu_present = False
    gpu_name: str | None = None
    vram_gb: float | None = None
    cuda_version: str | None = None
    try:
        import torch

        cuda_version = torch.version.cuda
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            gpu_present = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "gpu_present": gpu_present,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_version": cuda_version,
    }


def collect_library_versions() -> dict[str, str | None]:
    """Collect versions of key runtime libraries for reproducibility."""
    packages = (
        "leafbot",
        "numpy",
        "opencv-python",
        "pydantic",
        "pycocotools",
        "torch",
        "torchvision",
        "ultralytics",
        "onnxruntime",
    )
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            if pkg == "onnxruntime":
                from leafbot.runtime.backends import ort_version

                versions[pkg] = ort_version()
            else:
                versions[pkg] = None
    return versions


def build_run_record(
    cfg: BaseModel | dict[str, Any],
    *,
    weights_hash: str = "none",
    dataset_version: str = "synthetic",
    run_kind: str = "eval",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete provenance dictionary suitable for `run.json`."""
    record: dict[str, Any] = {
        "run_kind": run_kind,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": get_git_sha(),
        "config_hash": config_hash(cfg),
        "weights_hash": weights_hash,
        "dataset_version": dataset_version,
        "hardware": collect_hardware_info(),
        "library_versions": collect_library_versions(),
    }
    if extra:
        record.update(extra)
    return record


def write_run_record(run_dir: str | Path, record: dict[str, Any]) -> Path:
    """Write `run.json` inside `run_dir` and return its path."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run.json"
    run_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return run_path


def validate_run_record(run_dir: str | Path) -> dict[str, Any]:
    """Load and validate `run.json` in `run_dir`, raising ValueError if missing or incomplete."""
    run_path = Path(run_dir) / "run.json"
    if not run_path.is_file():
        raise ValueError(f"Missing required provenance file: {run_path}")
    try:
        data = json.loads(run_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {run_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {run_path}.")
    missing = [key for key in REQUIRED_RUN_RECORD_FIELDS if key not in data or data[key] is None]
    if missing:
        raise ValueError(f"Incomplete run.json in {run_path}; missing fields: {missing}")
    return data
