"""Tiny synthetic tests for the v2 training data loaders, augmentation and statistics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import v2_train_common as c  # noqa: E402
import v2_train_i3 as i3  # noqa: E402
import v2_train_i4 as i4  # noqa: E402


def _imgs(n: int = 6, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(n, size, size, 3), dtype=np.uint8)


def test_cls_dataset_shapes_and_determinism() -> None:
    x = _imgs()
    y = np.arange(6, dtype=np.float32)[:, None] % 2
    ds = c.ClsDataset(x, y, None, out_size=32, train=True)
    a, b = ds[2], ds[2]
    assert a[0].shape == (3, 32, 32) and a[1].shape == (1,)
    assert np.allclose(a[0].numpy(), b[0].numpy())  # same (seed, epoch, idx) -> same augmentation
    ds.epoch = 1
    assert not np.allclose(ds[2][0].numpy(), a[0].numpy())
    val = c.ClsDataset(x, y, None, out_size=32, train=False)
    assert np.allclose(val[2][0].numpy(), val[2][0].numpy())


def test_loss_mask_is_returned() -> None:
    x = _imgs(3)
    ds = c.ClsDataset(
        x, np.zeros((3, 4), np.float32), np.ones((3, 4), np.float32), out_size=16, train=False
    )
    assert len(ds[0]) == 3 and ds[0][2].shape == (4,)


def test_replace_background_keeps_foreground() -> None:
    rng = np.random.default_rng(1)
    img = np.full((64, 64, 3), 255, np.uint8)
    img[16:48, 16:48] = (30, 140, 30)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 1
    bank = c.make_bank(_imgs(4, 64), 3, rng, patch=16)
    out = c.replace_background(img, mask, bank, rng)
    assert np.abs(out[24:40, 24:40].astype(int) - img[24:40, 24:40].astype(int)).max() <= 2
    assert np.abs(out[:8].astype(int) - 255).max() > 5  # corner background changed


def test_bootstrap_ci_brackets_point() -> None:
    v = np.r_[np.ones(60), np.zeros(40)]
    point, lo, hi = c.bootstrap_ci(lambda s: v[s].mean(), len(v), reps=300)
    assert lo <= point <= hi and abs(point - 0.6) < 1e-9 and hi - lo < 0.25


def test_seg_dataset_box_follows_flips() -> None:
    s = i3.S
    img = np.zeros((1, s, s, 3), np.uint8)
    mask = np.zeros((1, s, s), np.uint8)
    mask[0, 40:120, 150:230] = 1
    box = np.array([[150, 40, 230, 120]], np.float64)
    ds = i3.SegDataset(img, mask, box, box, train=True)
    for ep in range(8):
        ds.epoch = ep
        x, m = ds[0]
        ys, xs = np.nonzero(m[0].numpy() > 0)
        cy, cx = int(ys.mean()), int(xs.mean())
        assert x[3, cy, cx] == 1.0  # box channel covers the mask centre whatever the flip
        assert x.shape == (4, s, s)


def test_class_balanced_sampler_weights_sum() -> None:
    import torch

    w = torch.tensor([1.0, 1.0, 4.0, 4.0], dtype=torch.double)
    smp = torch.utils.data.WeightedRandomSampler(
        w, 2000, replacement=True, generator=torch.Generator().manual_seed(0)
    )
    idx = np.array(list(smp))
    assert (idx >= 2).mean() > 0.7


def test_i4_macro_metric_on_sample_matches_point_and_ci() -> None:
    rng = np.random.default_rng(7)
    n, k = 80, 3
    y = rng.integers(0, 2, size=(n, k)).astype(np.float32)
    m = np.ones((n, k), dtype=np.float32)
    # Introduce masked entries on class 2 to verify mask handling
    m[:15, 2] = 0.0
    p = np.clip(y * 0.75 + rng.uniform(0.0, 0.35, size=(n, k)), 0.0, 1.0)
    classes = ["c0", "c1", "c2"]
    thr = {"c0": 0.5, "c1": 0.5, "c2": 0.5}

    per_class = i4.class_metrics(y, m, p, classes, thr)
    expected_f1 = per_class["macro_f1"]
    expected_ap = per_class["macro_ap"]

    full_idx = np.arange(n)
    got_f1 = i4.macro_metric_on_sample(
        y, m, p, classes, thr, full_idx, lambda yy, pp, t: i4._f1(yy, pp >= t)
    )
    got_ap = i4.macro_metric_on_sample(
        y, m, p, classes, thr, full_idx, lambda yy, pp, _t: i4.average_precision_score(yy, pp)
    )
    assert abs(got_f1 - expected_f1) < 1e-12
    assert abs(got_ap - expected_ap) < 1e-12

    pt, lo, hi = c.bootstrap_ci(
        lambda s: i4.macro_metric_on_sample(
            y, m, p, classes, thr, s, lambda yy, pp, t: i4._f1(yy, pp >= t)
        ),
        n,
        reps=200,
    )
    assert abs(pt - expected_f1) < 1e-12
    assert lo <= pt <= hi
