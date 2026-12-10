"""Unit tests for leafbot.data.v2_splits on small synthetic data."""

from __future__ import annotations

import numpy as np

from leafbot.data.v2_splits import (
    assign_group_splits,
    cluster_near_duplicates,
    cross_split_matches,
    dense_matches_between,
    near_duplicate_pairs,
    phash_d4_variants,
    popcount64,
)


def _random_images(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        small = rng.integers(0, 255, size=(8, 8), dtype=np.uint8)
        out.append(np.kron(small, np.ones((8, 8), dtype=np.uint8)))
    return out


def test_popcount64() -> None:
    values = np.array([0, 1, 3, 2**63, 2**64 - 1], dtype=np.uint64)
    assert popcount64(values).tolist() == [0, 1, 2, 1, 64]


def test_d4_variants_make_rotated_copy_a_duplicate() -> None:
    imgs = _random_images(6)
    var = [phash_d4_variants(g) for g in imgs]
    assert all(len(v) == 8 for v in var)
    rotated = np.ascontiguousarray(np.rot90(imgs[2]))
    flipped = np.ascontiguousarray(imgs[4][:, ::-1])
    all_var = [*var, phash_d4_variants(rotated), phash_d4_variants(flipped)]
    labels = cluster_near_duplicates(all_var, max_hamming=4)
    assert labels[6] == labels[2]
    assert labels[7] == labels[4]
    assert len({labels[i] for i in range(6)}) == 6


def test_pigeonhole_matches_brute_force() -> None:
    rng = np.random.default_rng(1)
    base = rng.integers(0, 2**63, size=300, dtype=np.uint64)
    # plant near-duplicates: flip 0-6 random bits of an earlier hash
    planted = base.copy()
    for i in range(1, 300, 3):
        bits = rng.choice(64, size=int(rng.integers(0, 7)), replace=False)
        value = int(base[i - 1])
        for b in bits:
            value ^= 1 << int(b)
        planted[i] = np.uint64(value)
    variants = np.stack([planted], axis=1)
    fast = {tuple(p) for p in near_duplicate_pairs(variants, 4).tolist()}
    dense = {
        (min(i, j), max(i, j)) for i, j, _ in dense_matches_between(variants, variants, 4) if i != j
    }
    assert fast == dense
    assert len(fast) > 20


def test_assign_group_splits_keeps_groups_and_ratios() -> None:
    groups = [f"g{i // 3}" for i in range(900)]  # 300 groups of 3
    strata = ["a" if i % 2 == 0 else "b" for i in range(900)]
    splits, report = assign_group_splits(groups, strata, seed=42)
    by_group: dict[str, set[str]] = {}
    for g, s in zip(groups, splits, strict=True):
        by_group.setdefault(g, set()).add(s)
    assert all(len(v) == 1 for v in by_group.values())
    frac = {s: splits.count(s) / 900 for s in ("train", "val", "test")}
    assert abs(frac["train"] - 0.70) < 0.03
    assert abs(frac["val"] - 0.15) < 0.03
    assert abs(frac["test"] - 0.15) < 0.03
    assert report["pinned_groups"] == 0
    again, _ = assign_group_splits(groups, strata, seed=42)
    assert again == splits


def test_assign_group_splits_pins_and_prefers_strictest() -> None:
    groups = ["x", "x", "y", "z", "z", "w"] * 10
    groups = [f"{g}{i}" for i, g in enumerate(groups)]
    groups[1] = groups[0]  # two pinned members of one group, different splits
    pinned: list[str | None] = [None] * len(groups)
    pinned[0], pinned[1] = "train", "test"
    pinned[2] = "val"
    splits, report = assign_group_splits(groups, ["s"] * len(groups), pinned=pinned)
    assert splits[0] == splits[1] == "test"
    assert splits[2] == "val"
    assert report["pinned_conflict_groups"] == 1
    assert report["pinned_items_moved"] == 1


def test_cross_split_matches_detects_leak() -> None:
    imgs = _random_images(10, seed=5)
    var = [phash_d4_variants(g) for g in imgs]
    var.append(phash_d4_variants(np.ascontiguousarray(np.rot90(imgs[0], 3))))
    splits = ["train"] * 6 + ["val"] * 2 + ["test"] * 2 + ["test"]
    counts = cross_split_matches(var, splits, max_hamming=4)
    assert counts["train-test"] == 1
    assert counts["train-val"] == 0
    assert counts["val-test"] == 0
    clean = cross_split_matches(var[:10], splits[:10], max_hamming=4)
    assert sum(clean.values()) == 0
