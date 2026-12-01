"""Unit tests for scripts/check_env.py (P0.2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_check_env() -> Any:
    script_path = REPO_ROOT / "scripts" / "check_env.py"
    spec = importlib.util.spec_from_file_location("check_env", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_env_collects_and_formats_report(tmp_path: Path) -> None:
    """collect_env_info and format_env_report include all required P0.2 diagnostic fields."""
    mod = _load_check_env()
    info = mod.collect_env_info(artifact_root_override=str(tmp_path))

    assert info["artifact_root"]["reachable"] is True
    assert info["artifact_root"]["source"] == "cli"

    report = mod.format_env_report(info)
    for label in (
        "Python:",
        "PyTorch:",
        "CUDA available:",
        "OpenCV:",
        "ONNX Runtime:",
        "TensorRT:",
        "ARTIFACT_ROOT:",
    ):
        assert label in report


def test_check_env_unreachable_artifact_root(tmp_path: Path) -> None:
    """Non-existent ARTIFACT_ROOT must report reachable=False without raising."""
    mod = _load_check_env()
    missing = tmp_path / "does_not_exist"
    status = mod.check_artifact_root(missing)
    assert status["reachable"] is False
    assert status["exists"] is False
