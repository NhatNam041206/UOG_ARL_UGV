"""Streaming dataset quality, EXIF orientation, and exact pHash near-duplicate audit (R2)."""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageFile

from leafbot.data.dedup import _UnionFind, compute_phash, hamming_distance
from leafbot.data.orientation import EXIF_ORIENTATION_TAG

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

# Keep strict Pillow loading so truncated/corrupt files are caught rather than silently padded.
ImageFile.LOAD_TRUNCATED_IMAGES = False


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_free_ram_gb() -> float | None:
    """Return available physical RAM in GiB (Windows or Linux), or None if unavailable."""
    if os.name == "nt":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullAvailPhys / (1024**3), 3)
        except Exception:
            return None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / (1024**2), 3)
    return None


@dataclass(frozen=True)
class ImageAuditRecord:
    """Lightweight per-image audit summary."""

    source_path: str
    class_label: str
    width: int
    height: int
    exif_orientation: int
    phash: int | None
    sha256: str
    corrupt: bool
    error: str = ""


@dataclass(frozen=True)
class NearDupSummary:
    """Near-duplicate and exact-duplicate statistics across valid images."""

    total_valid: int
    exact_byte_dups: int
    unique_phash_values: int
    unique_phash_groups: int
    near_dup_images: int
    near_dup_rate: float
    max_hamming: int
    clusters_gt1: int
    largest_cluster_size: int
    sample_large_clusters: list[list[str]]


@dataclass(frozen=True)
class DatasetAuditReport:
    """Complete audit report for one dataset (one or more folders/zips)."""

    dataset_name: str
    inputs: list[str]
    total_files: int
    valid_images: int
    corrupt_images: int
    corrupt_samples: list[dict[str, str]]
    width_min: int | None
    width_median: int | None
    width_max: int | None
    height_min: int | None
    height_median: int | None
    height_max: int | None
    top_resolutions: list[tuple[str, int]]
    exif_orientations: dict[str, int]
    class_counts: dict[str, int]
    near_dups: NearDupSummary
    filename_prefix_count: int
    top_filename_prefixes: list[tuple[str, int]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"


def _is_image_member(name: str) -> bool:
    norm = name.replace("\\", "/")
    if norm.endswith("/"):
        return False
    parts = norm.split("/")
    if any(p == "__MACOSX" or p.startswith(".") for p in parts):
        return False
    return Path(norm).suffix.lower() in IMAGE_EXTENSIONS


def _infer_class_label(
    member_path: str,
    *,
    zip_stem: str | None,
    class_mode: Literal["parent", "zip_stem", "none"],
) -> str:
    if class_mode == "none":
        return ""
    if class_mode == "zip_stem" and zip_stem:
        return zip_stem
    parts = [p for p in member_path.replace("\\", "/").split("/") if p]
    if len(parts) >= 2:
        return parts[-2]
    return zip_stem or ""


def _filename_prefix(source_path: str) -> str:
    stem = Path(source_path.replace("\\", "/")).stem
    m = re.match(r"^([A-Za-z]+(?:[_-][A-Za-z]+)?)", stem)
    if m:
        return m.group(1)
    parts = re.split(r"[_-]", stem)
    return parts[0] if parts else stem


def audit_image_bytes(
    data: bytes,
    source_path: str,
    *,
    class_label: str = "",
) -> ImageAuditRecord:
    """Validate image bytes, read stored W/H & EXIF orientation, and compute 64-bit pHash."""
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
            exif = im.getexif()
            orientation = int(exif.get(EXIF_ORIENTATION_TAG, 1) or 1)
            # Trigger full pixel decode in Pillow to catch truncated/corrupt streams.
            im.load()
    except Exception as exc:
        return ImageAuditRecord(
            source_path=source_path,
            class_label=class_label,
            width=0,
            height=0,
            exif_orientation=0,
            phash=None,
            sha256=digest,
            corrupt=True,
            error=f"{type(exc).__name__}: {exc}",
        )

    arr = np.frombuffer(data, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return ImageAuditRecord(
            source_path=source_path,
            class_label=class_label,
            width=int(width),
            height=int(height),
            exif_orientation=orientation,
            phash=None,
            sha256=digest,
            corrupt=True,
            error="cv2.imdecode returned None",
        )

    phash = compute_phash(gray)
    return ImageAuditRecord(
        source_path=source_path,
        class_label=class_label,
        width=int(width),
        height=int(height),
        exif_orientation=orientation,
        phash=phash,
        sha256=digest,
        corrupt=False,
    )


def cluster_phashes_exact(
    records: Sequence[ImageAuditRecord],
    *,
    max_hamming: int = 6,
    max_sample_clusters: int = 5,
) -> NearDupSummary:
    """Cluster valid image records whose 64-bit pHash Hamming distance <= `max_hamming`.

    Uses exact pigeonhole multi-index hashing over deduplicated unique 64-bit hashes:
    splitting 64 bits into `B = max_hamming + 1` disjoint slices guarantees 100% recall
    of every pair with Hamming distance <= `max_hamming`.
    """
    if max_hamming < 0:
        raise ValueError(f"max_hamming must be >= 0, got {max_hamming}")

    valid = [r for r in records if not r.corrupt and r.phash is not None]
    total_valid = len(valid)
    if total_valid == 0:
        return NearDupSummary(
            total_valid=0,
            exact_byte_dups=0,
            unique_phash_values=0,
            unique_phash_groups=0,
            near_dup_images=0,
            near_dup_rate=0.0,
            max_hamming=max_hamming,
            clusters_gt1=0,
            largest_cluster_size=0,
            sample_large_clusters=[],
        )

    sha_counts = Counter(r.sha256 for r in valid)
    exact_byte_dups = sum(c - 1 for c in sha_counts.values() if c > 1)

    # Collapse identical 64-bit hashes first so large exact-pHash buckets stay O(U).
    hash_to_members: dict[int, list[int]] = {}
    for idx, rec in enumerate(valid):
        assert rec.phash is not None
        hash_to_members.setdefault(rec.phash, []).append(idx)

    unique_hashes = list(hash_to_members.keys())
    num_unique = len(unique_hashes)
    uf = _UnionFind(num_unique)

    if max_hamming > 0 and num_unique > 1:
        if num_unique <= 512 or max_hamming > 15:
            for i in range(num_unique):
                hi = unique_hashes[i]
                for j in range(i + 1, num_unique):
                    if hamming_distance(hi, unique_hashes[j]) <= max_hamming:
                        uf.union(i, j)
        else:
            num_bands = max_hamming + 1
            band_bits = 64 // num_bands
            band_mask = (1 << band_bits) - 1
            for b in range(num_bands):
                shift = b * band_bits
                buckets: dict[int, list[int]] = {}
                for uid, hval in enumerate(unique_hashes):
                    key = (hval >> shift) & band_mask
                    buckets.setdefault(key, []).append(uid)
                for members in buckets.values():
                    m_len = len(members)
                    if m_len < 2:
                        continue
                    for p in range(m_len):
                        u_a = members[p]
                        ha = unique_hashes[u_a]
                        for q in range(p + 1, m_len):
                            u_b = members[q]
                            if uf.find(u_a) != uf.find(u_b):
                                if hamming_distance(ha, unique_hashes[u_b]) <= max_hamming:
                                    uf.union(u_a, u_b)

    clusters: dict[int, list[int]] = {}
    for uid, rec_indices in enumerate(hash_to_members.values()):
        root = uf.find(uid)
        clusters.setdefault(root, []).extend(rec_indices)

    cluster_lists = sorted(clusters.values(), key=len, reverse=True)
    unique_groups = len(cluster_lists)
    near_dup_images = total_valid - unique_groups
    clusters_gt1 = sum(1 for c in cluster_lists if len(c) > 1)
    largest = len(cluster_lists[0]) if cluster_lists else 0
    samples = [
        [valid[i].source_path for i in grp[:6]]
        for grp in cluster_lists[:max_sample_clusters]
        if len(grp) > 1
    ]

    return NearDupSummary(
        total_valid=total_valid,
        exact_byte_dups=exact_byte_dups,
        unique_phash_values=num_unique,
        unique_phash_groups=unique_groups,
        near_dup_images=near_dup_images,
        near_dup_rate=round(near_dup_images / total_valid, 4),
        max_hamming=max_hamming,
        clusters_gt1=clusters_gt1,
        largest_cluster_size=largest,
        sample_large_clusters=samples,
    )


def _iter_input_images(
    inputs: Sequence[Path],
    *,
    class_mode: Literal["parent", "zip_stem", "none"],
) -> Iterator[tuple[str, str, bytes]]:
    for inp in inputs:
        if inp.is_file() and inp.suffix.lower() == ".zip":
            zstem = inp.stem
            with zipfile.ZipFile(inp, "r") as zf:
                for info in zf.infolist():
                    if not _is_image_member(info.filename):
                        continue
                    label = _infer_class_label(info.filename, zip_stem=zstem, class_mode=class_mode)
                    yield f"{inp.name}::{info.filename}", label, zf.read(info)
        elif inp.is_dir():
            zips = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() == ".zip")
            direct_imgs = sorted(
                p for p in inp.rglob("*") if p.is_file() and _is_image_member(p.as_posix())
            )
            if direct_imgs:
                for img_path in direct_imgs:
                    rel = img_path.relative_to(inp).as_posix()
                    label = _infer_class_label(rel, zip_stem=None, class_mode=class_mode)
                    yield rel, label, img_path.read_bytes()
            for zp in zips:
                yield from _iter_input_images([zp], class_mode=class_mode)
        elif inp.is_file() and _is_image_member(inp.name):
            label = _infer_class_label(inp.as_posix(), zip_stem=None, class_mode=class_mode)
            yield inp.name, label, inp.read_bytes()


def audit_dataset(
    inputs: Sequence[str | Path],
    *,
    dataset_name: str,
    max_hamming: int = 6,
    class_mode: Literal["parent", "zip_stem", "none"] = "parent",
    max_corrupt_samples: int = 20,
) -> DatasetAuditReport:
    """Stream-audit images across one or more directories or `.zip` archives."""
    paths = [Path(p) for p in inputs]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Audit input not found: {p}")

    records: list[ImageAuditRecord] = []
    for source_path, label, raw_bytes in _iter_input_images(paths, class_mode=class_mode):
        records.append(audit_image_bytes(raw_bytes, source_path, class_label=label))

    valid = [r for r in records if not r.corrupt]
    corrupt = [r for r in records if r.corrupt]

    widths = sorted(r.width for r in valid)
    heights = sorted(r.height for r in valid)
    res_counter = Counter(f"{r.width}x{r.height}" for r in valid)
    exif_counter = Counter(str(r.exif_orientation) for r in valid)
    class_counter = Counter(r.class_label or "(unlabeled)" for r in valid)
    prefix_counter = Counter(_filename_prefix(r.source_path) for r in valid)

    near_dups = cluster_phashes_exact(records, max_hamming=max_hamming)

    def _median(vals: list[int]) -> int | None:
        if not vals:
            return None
        mid = len(vals) // 2
        return vals[mid]

    return DatasetAuditReport(
        dataset_name=dataset_name,
        inputs=[str(p) for p in paths],
        total_files=len(records),
        valid_images=len(valid),
        corrupt_images=len(corrupt),
        corrupt_samples=[
            {"source_path": r.source_path, "error": r.error} for r in corrupt[:max_corrupt_samples]
        ],
        width_min=widths[0] if widths else None,
        width_median=_median(widths),
        width_max=widths[-1] if widths else None,
        height_min=heights[0] if heights else None,
        height_median=_median(heights),
        height_max=heights[-1] if heights else None,
        top_resolutions=res_counter.most_common(8),
        exif_orientations=dict(sorted(exif_counter.items())),
        class_counts=dict(sorted(class_counter.items())),
        near_dups=near_dups,
        filename_prefix_count=len(prefix_counter),
        top_filename_prefixes=prefix_counter.most_common(10),
    )
