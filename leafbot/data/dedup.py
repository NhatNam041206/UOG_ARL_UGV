"""Perceptual hash (64-bit DCT pHash) and near-duplicate image grouping (P2.4)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from leafbot.data._io import atomic_write_text, iter_images


@dataclass(frozen=True)
class DedupItem:
    """Per-image perceptual hash and assigned duplicate group."""

    image: str
    path: Path
    phash: str
    dedup_group: str
    is_representative: bool
    sharpness: float


@dataclass(frozen=True)
class DedupResult:
    """Result of grouping near-duplicate images."""

    items: list[DedupItem]
    groups: dict[str, list[str]]
    kept: list[str]
    dropped: list[str]
    max_hamming: int
    csv_path: Path | None = None


def compute_phash(image_or_path: str | Path | np.ndarray) -> int:
    """Compute a 64-bit DCT perceptual hash (pHash) for an image array or file path."""
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read image for pHash: {image_or_path}")
    else:
        arr = image_or_path
        if arr.ndim == 3:
            img = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            img = arr

    resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    # Exclude DC coefficient at index 0 when computing median threshold
    median_val = float(np.median(low_freq[1:]))
    bits = low_freq > median_val
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the Hamming distance (number of differing bits) between two integer hashes."""
    return (int(hash_a) ^ int(hash_b)).bit_count()


def _laplacian_sharpness(path: Path) -> float:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def group_near_duplicates(
    images: str | Path | Sequence[str | Path],
    *,
    max_hamming: int = 6,
    keep: Literal["first", "sharpest"] = "sharpest",
    base_dir: str | Path | None = None,
    out_csv: str | Path | None = None,
    out_json: str | Path | None = None,
) -> DedupResult:
    """Group near-duplicate images whose 64-bit pHash Hamming distance <= `max_hamming`."""
    if max_hamming < 0:
        raise ValueError(f"max_hamming must be >= 0, got {max_hamming}")

    if isinstance(images, (str, Path)):
        root = Path(images)
        paths = iter_images(root, recursive=True)
        rel_base = Path(base_dir).resolve() if base_dir is not None else root.resolve()
    else:
        paths = sorted(Path(p) for p in images)
        rel_base = Path(base_dir).resolve() if base_dir is not None else None

    hashes = [compute_phash(p) for p in paths]
    sharpness_vals = [_laplacian_sharpness(p) for p in paths]

    uf = _UnionFind(len(paths))
    for i in range(len(paths)):
        hi = hashes[i]
        for j in range(i + 1, len(paths)):
            if hamming_distance(hi, hashes[j]) <= max_hamming:
                uf.union(i, j)

    raw_clusters: dict[int, list[int]] = {}
    for idx in range(len(paths)):
        root_idx = uf.find(idx)
        raw_clusters.setdefault(root_idx, []).append(idx)

    items: list[DedupItem] = []
    groups: dict[str, list[str]] = {}
    kept: list[str] = []
    dropped: list[str] = []

    def _rel_label(path: Path) -> str:
        if rel_base is not None:
            try:
                return path.resolve().relative_to(rel_base).as_posix()
            except ValueError:
                pass
        return path.name

    for group_num, (_, member_indices) in enumerate(sorted(raw_clusters.items())):
        group_id = f"grp_{group_num:04d}"
        if keep == "sharpest":
            rep_idx = max(member_indices, key=lambda idx: (sharpness_vals[idx], -idx))
        else:
            rep_idx = member_indices[0]

        member_names: list[str] = []
        for idx in member_indices:
            label = _rel_label(paths[idx])
            member_names.append(label)
            is_rep = idx == rep_idx
            if is_rep:
                kept.append(label)
            else:
                dropped.append(label)
            items.append(
                DedupItem(
                    image=label,
                    path=paths[idx],
                    phash=f"{hashes[idx]:016x}",
                    dedup_group=group_id,
                    is_representative=is_rep,
                    sharpness=round(sharpness_vals[idx], 2),
                )
            )
        groups[group_id] = member_names

    items.sort(key=lambda item: item.image)
    kept.sort()
    dropped.sort()

    csv_written: Path | None = None
    if out_csv is not None:
        csv_path = Path(out_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["image", "phash", "dedup_group", "is_representative", "sharpness"],
            )
            writer.writeheader()
            for item in items:
                writer.writerow(
                    {
                        "image": item.image,
                        "phash": item.phash,
                        "dedup_group": item.dedup_group,
                        "is_representative": str(item.is_representative).lower(),
                        "sharpness": f"{item.sharpness:.2f}",
                    }
                )
        csv_written = csv_path

    if out_json is not None:
        summary = {
            "total_images": len(items),
            "num_groups": len(groups),
            "kept_count": len(kept),
            "dropped_count": len(dropped),
            "max_hamming": max_hamming,
            "groups": groups,
        }
        atomic_write_text(out_json, json.dumps(summary, indent=2) + "\n")

    return DedupResult(
        items=items,
        groups=groups,
        kept=kept,
        dropped=dropped,
        max_hamming=max_hamming,
        csv_path=csv_written,
    )


def load_dedup_groups_csv(csv_path: str | Path) -> dict[str, str]:
    """Load `image -> dedup_group` mapping from a `dedup_groups.csv` file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dedup CSV not found: {path}")
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image = str(row.get("image", "")).strip()
            group = str(row.get("dedup_group", "")).strip()
            if image and group:
                mapping[image] = group
    return mapping
