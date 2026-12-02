"""Edge inference backend selection: TensorRT -> ONNX Runtime CUDA -> ONNX Runtime CPU (P7.2).

The selection is a pure function of its inputs (engine file, ONNX file, TensorRT availability,
ONNX Runtime provider list), so the fallback chain is tested with explicit overrides on any
machine. `ort_available_providers()` and `tensorrt_status()` are the only places that touch the
real environment, and both fail closed (empty list / `False`) when the library is absent.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ORT_CUDA = "CUDAExecutionProvider"
ORT_CPU = "CPUExecutionProvider"

STAGE_TENSORRT = "tensorrt"
STAGE_ORT_CUDA = "onnxruntime-cuda"
STAGE_ORT_CPU = "onnxruntime-cpu"
CHAIN_ORDER: tuple[str, ...] = (STAGE_TENSORRT, STAGE_ORT_CUDA, STAGE_ORT_CPU)


class BackendUnavailable(RuntimeError):
    """Raised when no backend in the fallback chain can run, with the reason."""


@dataclass(frozen=True)
class AttemptRecord:
    """One stage of the fallback chain and why it was or was not used."""

    stage: str
    status: str  # "selected" | "unavailable" | "skipped"
    reason: str


@dataclass(frozen=True)
class BackendChoice:
    """Which backend runs, the ONNX Runtime providers it uses, and the full attempt log."""

    stage: str
    providers: tuple[str, ...]
    engine_path: str | None
    onnx_path: str | None
    attempts: tuple[AttemptRecord, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """JSON-safe summary for `info()` and `run.json`."""
        return {
            "stage": self.stage,
            "providers": list(self.providers),
            "engine_path": self.engine_path,
            "onnx_path": self.onnx_path,
            "attempts": [
                {"stage": a.stage, "status": a.status, "reason": a.reason} for a in self.attempts
            ],
        }


def ort_available_providers() -> list[str]:
    """Return ONNX Runtime's available execution providers, or `[]` if onnxruntime is absent."""
    if importlib.util.find_spec("onnxruntime") is None:
        return []
    import onnxruntime as ort

    return list(ort.get_available_providers())


def _first_dist_version(names: Sequence[str]) -> str | None:
    """Return the first installed distribution version among `names`, or `None`."""
    for dist_name in names:
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def ort_version() -> str | None:
    """Installed onnxruntime / onnxruntime-gpu version, or `None` when absent."""
    ver = _first_dist_version(("onnxruntime", "onnxruntime-gpu"))
    if ver is not None:
        return ver
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    import onnxruntime as ort

    return getattr(ort, "__version__", None)


def tensorrt_status() -> tuple[bool, str | None, str]:
    """Return `(available, version, reason)` for the `tensorrt` Python package."""
    if importlib.util.find_spec("tensorrt") is None:
        return False, None, "tensorrt Python package is not installed"
    version = _first_dist_version(
        (
            "tensorrt",
            "tensorrt-cu12",
            "tensorrt-cu13",
            "tensorrt-cu12-bindings",
            "tensorrt-cu13-bindings",
        )
    )
    if version is None:
        try:
            import tensorrt as trt

            version = getattr(trt, "__version__", None)
        except Exception:
            version = None
    return True, version, "tensorrt importable"


def select_providers(
    preferred: Sequence[str],
    available: Sequence[str],
) -> list[str]:
    """Keep the preferred ONNX Runtime providers that are available, in preference order.

    Raises `BackendUnavailable` when none of them is available.
    """
    chosen = [p for p in preferred if p in available]
    if not chosen:
        raise BackendUnavailable(
            f"None of the requested ONNX Runtime providers {list(preferred)} is available; "
            f"available: {list(available) or '<onnxruntime not installed>'}. "
            "Install onnxruntime (CPU) or onnxruntime-gpu for CUDA."
        )
    return chosen


def select_backend(
    *,
    engine_path: str | None,
    onnx_path: str | None,
    tensorrt_available: bool,
    tensorrt_reason: str,
    ort_providers: Sequence[str],
    allow_tensorrt: bool = True,
) -> BackendChoice:
    """Pick the first working backend: TensorRT engine, then ORT CUDA, then ORT CPU.

    Every stage that is not used is recorded in `attempts` with its reason, so the run record
    shows exactly why a faster backend was not used.
    """
    attempts: list[AttemptRecord] = []

    if not allow_tensorrt:
        attempts.append(AttemptRecord(STAGE_TENSORRT, "skipped", "allow_tensorrt is false"))
    elif engine_path is None:
        attempts.append(AttemptRecord(STAGE_TENSORRT, "skipped", "no engine path configured"))
    elif not Path(engine_path).is_file():
        attempts.append(
            AttemptRecord(STAGE_TENSORRT, "unavailable", f"engine file not found: {engine_path}")
        )
    elif not tensorrt_available:
        attempts.append(AttemptRecord(STAGE_TENSORRT, "unavailable", tensorrt_reason))
    else:
        attempts.append(AttemptRecord(STAGE_TENSORRT, "selected", "engine loaded"))
        return BackendChoice(
            stage=STAGE_TENSORRT,
            providers=(),
            engine_path=engine_path,
            onnx_path=onnx_path,
            attempts=tuple(attempts),
        )

    if onnx_path is None:
        raise BackendUnavailable(
            "TensorRT is not usable and no ONNX fallback is configured. "
            f"Attempts: {[(a.stage, a.status, a.reason) for a in attempts]}"
        )
    if not Path(onnx_path).is_file():
        raise BackendUnavailable(f"ONNX fallback file not found: {onnx_path}")

    if ORT_CUDA in ort_providers:
        attempts.append(AttemptRecord(STAGE_ORT_CUDA, "selected", "CUDA provider available"))
        return BackendChoice(
            stage=STAGE_ORT_CUDA,
            providers=(ORT_CUDA, ORT_CPU) if ORT_CPU in ort_providers else (ORT_CUDA,),
            engine_path=engine_path,
            onnx_path=onnx_path,
            attempts=tuple(attempts),
        )
    attempts.append(
        AttemptRecord(STAGE_ORT_CUDA, "unavailable", f"{ORT_CUDA} not in ONNX Runtime providers")
    )

    if ORT_CPU in ort_providers:
        attempts.append(AttemptRecord(STAGE_ORT_CPU, "selected", "CPU provider available"))
        return BackendChoice(
            stage=STAGE_ORT_CPU,
            providers=(ORT_CPU,),
            engine_path=engine_path,
            onnx_path=onnx_path,
            attempts=tuple(attempts),
        )
    attempts.append(AttemptRecord(STAGE_ORT_CPU, "unavailable", f"{ORT_CPU} not available"))
    raise BackendUnavailable(
        "No backend in the chain can run. Attempts: "
        f"{[(a.stage, a.status, a.reason) for a in attempts]}"
    )
