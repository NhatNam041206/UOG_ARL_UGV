"""Shared fixtures for P7 tests: one untrained YOLO26n checkpoint and its ONNX export.

The checkpoint is untrained (random, non-degenerate weights, see `make_random_checkpoint`). The
parity checks compare two engines on the same network, so trained weights are not needed for them;
the real-validation check runs on Colab.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from leafbot.train.colab_gate import ALLOW_OFF_COLAB_TRAIN_ENV


@pytest.fixture(autouse=True)
def _allow_ci_dry_run_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt CI unit tests into off-Colab dry-run training (gate tests explicitly unset this)."""
    monkeypatch.setenv(ALLOW_OFF_COLAB_TRAIN_ENV, "1")


@pytest.fixture(scope="session")
def random_pt_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Untrained YOLO26n (80 classes) checkpoint with non-degenerate weights."""
    from leafbot.export.onnx_export import make_random_checkpoint

    return make_random_checkpoint(
        tmp_path_factory.mktemp("p7_weights") / "yolo26n_random.pt", seed=0
    )


@pytest.fixture(scope="session")
def random_onnx_640(random_pt_weights: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """ONNX export (opset 17, 640 input) of the random checkpoint, with the raw check only."""
    from leafbot.export.onnx_export import export_ultralytics_to_onnx

    out = tmp_path_factory.mktemp("p7_onnx") / "yolo26n_random_640.onnx"
    res = export_ultralytics_to_onnx(random_pt_weights, out, imgsz=640, box_check_images=0)
    assert res.onnx_path.is_file()
    return out
