"""Unit tests for the label mapping and mask helpers of scripts/v2_train_sets_build.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import v2_train_sets_build as b  # noqa: E402


def _rec(source: str, label: str, **extra: str) -> dict:
    return {"source": source, "label_raw": label, "extra": extra}


def test_bracol_multilabel_and_masked_class() -> None:
    ex = {
        "predominant_stress": "2",
        "miner": "1",
        "rust": "1",
        "phoma": "0",
        "cercospora": "0",
        "severity": "3",
    }
    lab = b.labels_for(_rec("bracol", "predominant_2", **ex))
    assert lab is not None
    assert lab["y"]["rust"] == 1 and lab["y"]["leaf_miner"] == 1 and lab["y"]["healthy"] == 0
    assert lab["m"]["red_spider_mite"] == 0 and lab["m"]["rust"] == 1
    assert lab["sev"] == 3


def test_bracol_healthy_and_undetermined_without_flags() -> None:
    zero = {"miner": "0", "rust": "0", "phoma": "0", "cercospora": "0", "severity": "0"}
    healthy = b.labels_for(_rec("bracol", "predominant_0", predominant_stress="0", **zero))
    assert healthy is not None and healthy["y"]["healthy"] == 1
    assert b.labels_for(_rec("bracol", "predominant_5", predominant_stress="5", **zero)) is None


def test_rocole_partial_labels() -> None:
    rust = b.labels_for(_rec("rocole", "rust_level_3", rocole_classification="rust_level_3"))
    assert rust is not None
    assert rust["y"]["rust"] == 1 and rust["sev"] == 3
    assert [rust["m"][c] for c in ("leaf_miner", "phoma", "cercospora")] == [0, 0, 0]
    mite = b.labels_for(_rec("rocole", "red_spider_mite", rocole_classification="red_spider_mite"))
    assert mite is not None and mite["y"]["red_spider_mite"] == 1 and mite["sev"] == ""


def test_coleaf_deficiency_is_abiotic_control() -> None:
    lab = b.labels_for(_rec("coleaf", "iron-Fe"))
    assert lab is not None
    assert sum(lab["y"].values()) == 0
    assert lab["m"]["healthy"] == 0 and lab["m"]["rust"] == 1
    healthy = b.labels_for(_rec("coleaf", "healthy"))
    assert healthy is not None and healthy["y"]["healthy"] == 1


def test_jmuben_single_label_folder() -> None:
    lab = b.labels_for(_rec("jmuben", "phoma"))
    assert lab is not None and lab["y"]["phoma"] == 1 and sum(lab["y"].values()) == 1
    assert lab["m"]["red_spider_mite"] == 0


def _leaf_on_white() -> tuple[np.ndarray, np.ndarray]:
    img = np.full((120, 200, 3), 250, np.uint8)
    truth = np.zeros((120, 200), bool)
    yy, xx = np.mgrid[:120, :200]
    truth[((yy - 60) / 40.0) ** 2 + ((xx - 100) / 70.0) ** 2 <= 1] = True
    img[truth] = (40, 120, 40)
    return img, truth


def test_pseudo_otsu_recovers_leaf_on_white() -> None:
    img, truth = _leaf_on_white()
    mask = b.pseudo_otsu(img)
    assert mask is not None
    assert b.iou(mask, truth) > 0.95


def test_pseudo_otsu_none_without_foreground() -> None:
    flat = np.full((64, 64, 3), 255, np.uint8)
    mask = b.pseudo_otsu(flat)
    assert mask is None or mask.mean() < 0.05


@pytest.mark.parametrize("uid", ["a", "b", "c"])
def test_jitter_box_is_deterministic_and_valid(uid: str) -> None:
    box = (20, 30, 120, 90)
    j1 = b.jitter_box(box, uid, 200, 150)
    assert j1 == b.jitter_box(box, uid, 200, 150)
    assert 0 <= j1[0] < j1[2] <= 200 and 0 <= j1[1] < j1[3] <= 150
    assert abs(j1[0] - box[0]) <= 0.08 * 100 + 1 and abs(j1[3] - box[3]) <= 0.08 * 60 + 1
