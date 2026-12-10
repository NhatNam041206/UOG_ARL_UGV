"""Hard Colab + Google Drive + GPU training gate.

Boss rule (2026-12-08): training happens ONLY when Google Drive is mounted and writable
AND a Colab GPU (`torch.cuda.is_available()`) is usable. Never on the laptop, and never
with a silent fallback to Colab local ephemeral disk.

CI dry-run tests off Colab may opt in explicitly by setting `LEAFBOT_ALLOW_LOCAL_TRAIN_CI=1`.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from leafbot.storage import get_artifact_root, is_colab

ALLOW_OFF_COLAB_TRAIN_ENV = "LEAFBOT_ALLOW_LOCAL_TRAIN_CI"
COLAB_DRIVE_MOUNT_ROOT = Path("/content/drive")
COLAB_MYDRIVE_ROOT = Path("/content/drive/MyDrive")


class TrainingGateError(RuntimeError):
    """Raised when a training entrypoint is invoked without Colab + Drive + GPU."""


def is_ci_dry_run_allowed() -> bool:
    """Return True only when the explicit CI dry-run override env var is enabled."""
    val = os.environ.get(ALLOW_OFF_COLAB_TRAIN_ENV, "").strip().lower()
    return val in {"1", "true", "yes"}


def probe_cuda_gpu() -> dict[str, Any]:
    """Inspect CUDA availability, active GPU name, and free/total VRAM (MB)."""
    info: dict[str, Any] = {
        "available": False,
        "gpu_name": None,
        "free_vram_mb": None,
        "total_vram_mb": None,
    }
    try:
        import torch
    except ImportError:
        return info

    if not bool(torch.cuda.is_available()):
        return info

    info["available"] = True
    try:
        idx = int(torch.cuda.current_device())
        info["gpu_name"] = str(torch.cuda.get_device_name(idx))
    except Exception:
        info["gpu_name"] = "CUDA GPU"

    try:
        free_b, total_b = torch.cuda.mem_get_info()
        info["free_vram_mb"] = round(float(free_b) / (1024.0 * 1024.0), 1)
        info["total_vram_mb"] = round(float(total_b) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return info


def verify_drive_mounted_and_writable(
    drive_path: str | Path,
    *,
    mount_check_fn: Callable[[Path], bool] | None = None,
) -> Path:
    """Verify `drive_path` is backed by a mounted Drive and is writable (temp write + unlink).

    Never silently creates `/content/drive/MyDrive` on Colab local ephemeral disk if Drive
    is not mounted.
    """
    target = Path(drive_path)
    normalized = str(target).replace("\\", "/")

    # Guard against creating /content/drive/MyDrive on local ephemeral disk when unmounted.
    if normalized == "/content/drive" or normalized.startswith("/content/drive/"):
        mount_ok = (
            mount_check_fn(COLAB_DRIVE_MOUNT_ROOT)
            if mount_check_fn is not None
            else (os.path.ismount(str(COLAB_DRIVE_MOUNT_ROOT)) or COLAB_MYDRIVE_ROOT.is_dir())
        )
        if not mount_ok or not COLAB_MYDRIVE_ROOT.is_dir():
            raise TrainingGateError(
                f"Google Drive is not mounted at {COLAB_DRIVE_MOUNT_ROOT} (required for {target}). "
                "Mount Drive first; silent fallback to local disk is disabled."
            )
    elif mount_check_fn is not None:
        if not mount_check_fn(target):
            raise TrainingGateError(
                f"Drive path {target} failed mount verification. "
                "Mount Google Drive first; silent fallback to local disk is disabled."
            )

    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TrainingGateError(
            f"Drive path {target} cannot be created or is not writable: {exc}"
        ) from exc

    if not target.is_dir():
        raise TrainingGateError(f"Drive path {target} is not a directory.")

    probe = target / f".leafbot_write_probe.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    payload = b"leafbot-drive-probe\n"
    try:
        with probe.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if probe.stat().st_size != len(payload):
            raise OSError(f"Write probe size mismatch on {target}")
    except OSError as exc:
        raise TrainingGateError(
            f"Drive path {target} is not writable (write probe failed: {exc})."
        ) from exc
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass

    return target


def enforce_training_gate(
    artifact_root: str | Path | None = None,
    *,
    require_colab: bool = True,
    require_drive_writable: bool = True,
    require_gpu: bool = True,
    allow_ci_env: bool = True,
    is_colab_fn: Callable[[], bool] | None = None,
    cuda_probe_fn: Callable[[], dict[str, Any]] | None = None,
    mount_check_fn: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Enforce the boss training rule: Colab runtime + mounted writable Drive + CUDA GPU.

    Off-Colab dry-run tests are allowed only when `allow_ci_env=True` AND
    `LEAFBOT_ALLOW_LOCAL_TRAIN_CI=1` is explicitly set in the environment.
    """
    if allow_ci_env and is_ci_dry_run_allowed():
        return {
            "allowed": True,
            "mode": "ci_dry_run",
            "colab": bool((is_colab_fn or is_colab)()),
            "artifact_root": str(artifact_root) if artifact_root is not None else None,
            "gpu_name": None,
            "free_vram_mb": None,
            "total_vram_mb": None,
        }

    colab_active = bool((is_colab_fn or is_colab)())
    if require_colab and not colab_active:
        raise TrainingGateError(
            "Refusing to start training off Google Colab (boss rule: train only on Colab GPU "
            f"with Google Drive mounted). Set {ALLOW_OFF_COLAB_TRAIN_ENV}=1 only for CI dry-run "
            "tests with the dummy trainer."
        )

    resolved_root: Path | None = None
    if require_drive_writable:
        try:
            resolved_root = get_artifact_root(artifact_root)
        except RuntimeError as exc:
            raise TrainingGateError(f"Google Drive artifact root is not configured: {exc}") from exc
        verify_drive_mounted_and_writable(resolved_root, mount_check_fn=mount_check_fn)

    gpu_info: dict[str, Any] = {
        "available": False,
        "gpu_name": None,
        "free_vram_mb": None,
        "total_vram_mb": None,
    }
    if require_gpu:
        gpu_info = dict((cuda_probe_fn or probe_cuda_gpu)())
        if not gpu_info.get("available"):
            raise TrainingGateError(
                "Refusing to start training: torch.cuda.is_available() is False. "
                "Attach a Colab GPU (Runtime > Change runtime type > GPU) and restart."
            )

    return {
        "allowed": True,
        "mode": "colab_drive_gpu",
        "colab": colab_active,
        "artifact_root": str(resolved_root) if resolved_root is not None else None,
        "gpu_name": gpu_info.get("gpu_name"),
        "free_vram_mb": gpu_info.get("free_vram_mb"),
        "total_vram_mb": gpu_info.get("total_vram_mb"),
    }
