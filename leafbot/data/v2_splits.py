"""Group-aware, dedupe-aware splitting helpers for the v2 training sets.

Three pieces, all pure functions on arrays so they can be unit-tested on synthetic data:

* `phash_d4_variants`: 64-bit pHash of an image under the 8 dihedral (D4) transforms.
* `cluster_near_duplicates` / `cross_split_matches`: near-duplicate search (Hamming distance
  <= `max_hamming`, any D4 transform) using pigeonhole chunk buckets, plus an exact dense
  cross-split check used as the final leakage test.
* `assign_group_splits`: stratified assignment of whole groups to train/val/test.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Hashable, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from leafbot.data.dedup import compute_phash

SPLITS: tuple[str, str, str] = ("train", "val", "test")
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def phash_d4_variants(gray: np.ndarray) -> list[int]:
    """Return 8 pHash values for a 2-D uint8 image; index 0 is the untransformed image."""
    if gray.ndim != 2:
        raise ValueError("phash_d4_variants expects a 2-D grayscale array")
    out: list[int] = []
    for flip in (False, True):
        base = gray[:, ::-1] if flip else gray
        for k in range(4):
            out.append(compute_phash(np.ascontiguousarray(np.rot90(base, k))))
    return out


def popcount64(values: np.ndarray) -> np.ndarray:
    """Per-element population count of a uint64 array."""
    arr = np.ascontiguousarray(values, dtype=np.uint64)
    return _POP16[arr.view(np.uint16).reshape(arr.shape + (4,))].sum(axis=-1, dtype=np.int32)


def _as_u64(variants: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(variants, dtype=np.uint64)
    if arr.ndim != 2:
        raise ValueError("variants must be a 2-D (n, k) array of 64-bit hashes")
    return arr


def near_duplicate_pairs(
    variants: Sequence[Sequence[int]] | np.ndarray,
    max_hamming: int = 4,
    *,
    block_candidates: int = 4_000_000,
) -> np.ndarray:
    """Return unique unordered index pairs (i, j), i < j, that are near-duplicates.

    Image j matches image i when Hamming(base_i, any D4 variant of j) <= `max_hamming`, where
    `variants[:, 0]` is the untransformed hash. Candidates come from the pigeonhole principle:
    with at most d differing bits, one of d + 1 bit chunks is identical.
    """
    var = _as_u64(variants)
    n, k = var.shape
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    base = var[:, 0]
    nchunks = max_hamming + 1
    bounds = np.linspace(0, 64, nchunks + 1).astype(int)
    found: list[np.ndarray] = []
    flat = var.ravel()
    for c in range(nchunks):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        mask = np.uint64((1 << (hi - lo)) - 1)
        shift = np.uint64(lo)
        bkey = (base >> shift) & mask
        order = np.argsort(bkey, kind="stable")
        sorted_keys = bkey[order]
        qkey = (flat >> shift) & mask
        left = np.searchsorted(sorted_keys, qkey, side="left")
        right = np.searchsorted(sorted_keys, qkey, side="right")
        counts = right - left
        csum = np.cumsum(counts)
        start = 0
        while start < len(qkey):
            prev = int(csum[start - 1]) if start else 0
            end = int(np.searchsorted(csum, prev + block_candidates, side="right"))
            end = max(end, start + 1)
            cnt = counts[start:end]
            total = int(cnt.sum())
            if total:
                qi = np.repeat(np.arange(start, end), cnt)
                offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                bi = order[left[qi] + offs]
                img_j = qi // k
                keep = bi != img_j
                bi, img_j, qi = bi[keep], img_j[keep], qi[keep]
                dist = popcount64(flat[qi] ^ base[bi])
                ok = dist <= max_hamming
                a = np.minimum(bi[ok], img_j[ok])
                b = np.maximum(bi[ok], img_j[ok])
                if len(a):
                    found.append(np.unique(np.stack([a, b], axis=1), axis=0))
            start = end
    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(found, axis=0), axis=0)


def cluster_near_duplicates(
    variants: Sequence[Sequence[int]] | np.ndarray, max_hamming: int = 4
) -> np.ndarray:
    """Connected components of the near-duplicate graph; returns one label per image."""
    var = _as_u64(variants)
    n = var.shape[0]
    pairs = near_duplicate_pairs(var, max_hamming)
    if len(pairs) == 0:
        return np.arange(n)
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), (n, n))
    return connected_components(graph, directed=False)[1]


def dense_matches_between(
    variants_a: Sequence[Sequence[int]] | np.ndarray,
    variants_b: Sequence[Sequence[int]] | np.ndarray,
    max_hamming: int = 4,
    *,
    block: int = 256,
) -> list[tuple[int, int, int]]:
    """Exact brute force: (i, j, distance) with Hamming(base_a_i, any D4 variant of b_j) <= d."""
    va, vb = _as_u64(variants_a), _as_u64(variants_b)
    if len(va) == 0 or len(vb) == 0:
        return []
    base_a = va[:, 0]
    flat_b = vb.ravel()
    k = vb.shape[1]
    out: list[tuple[int, int, int]] = []
    for s in range(0, len(base_a), block):
        chunk = base_a[s : s + block]
        dist = popcount64(chunk[:, None] ^ flat_b[None, :]).reshape(len(chunk), len(vb), k)
        best = dist.min(axis=2)
        ii, jj = np.nonzero(best <= max_hamming)
        out.extend((int(s + i), int(j), int(best[i, j])) for i, j in zip(ii, jj, strict=True))
    return out


def cross_split_matches(
    variants: Sequence[Sequence[int]] | np.ndarray,
    splits: Sequence[str],
    max_hamming: int = 4,
) -> dict[str, int]:
    """Count near-duplicate pairs across every pair of splits with the exact dense method."""
    var = _as_u64(variants)
    split_arr = np.asarray(splits)
    result: dict[str, int] = {}
    names = [s for s in SPLITS if (split_arr == s).any()]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ia = np.nonzero(split_arr == a)[0]
            ib = np.nonzero(split_arr == b)[0]
            result[f"{a}-{b}"] = len(dense_matches_between(var[ia], var[ib], max_hamming))
    return result


def assign_group_splits(
    groups: Sequence[Hashable],
    strata: Sequence[Hashable],
    *,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    pinned: Sequence[str | None] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Assign every item to train/val/test so that each group stays in one split.

    Groups are placed greedily (largest first, seeded tie-break) into the split with the largest
    per-stratum deficit versus `fractions`. `pinned` gives a forced split for some items; a group
    holding pinned items takes the strictest pinned split (test > val > train) so that nothing is
    moved from a held-out split into training. Returns (split per item, report counters).
    """
    n = len(groups)
    if len(strata) != n or (pinned is not None and len(pinned) != n):
        raise ValueError("groups, strata and pinned must have the same length")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    members: dict[Hashable, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        members[grp].append(idx)
    total: dict[Hashable, int] = defaultdict(int)
    for s in strata:
        total[s] += 1
    current: dict[Hashable, list[int]] = {s: [0, 0, 0] for s in total}
    result: list[str | None] = [None] * n
    report = {"pinned_groups": 0, "pinned_conflict_groups": 0, "pinned_items_moved": 0}
    rank = {"train": 0, "val": 1, "test": 2}

    free: list[Hashable] = []
    for grp, idxs in members.items():
        pins = {pinned[i] for i in idxs if pinned is not None and pinned[i]} if pinned else set()
        if not pins:
            free.append(grp)
            continue
        report["pinned_groups"] += 1
        chosen = max(pins, key=lambda p: rank[p])
        if len(pins) > 1:
            report["pinned_conflict_groups"] += 1
        for i in idxs:
            if pinned is not None and pinned[i] and pinned[i] != chosen:
                report["pinned_items_moved"] += 1
            result[i] = chosen
            current[strata[i]][rank[chosen]] += 1

    rng = random.Random(seed)
    tiebreak = {grp: rng.random() for grp in free}
    free.sort(key=lambda g: (-len(members[g]), tiebreak[g]))
    for grp in free:
        per_stratum: dict[Hashable, int] = defaultdict(int)
        for i in members[grp]:
            per_stratum[strata[i]] += 1
        best, best_score = 0, -1e18
        for sp in range(3):
            score = sum(
                cnt * (fractions[sp] - current[s][sp] / total[s]) for s, cnt in per_stratum.items()
            )
            if score > best_score + 1e-12:
                best, best_score = sp, score
        for i in members[grp]:
            result[i] = SPLITS[best]
            current[strata[i]][best] += 1
    return [str(r) for r in result], report
