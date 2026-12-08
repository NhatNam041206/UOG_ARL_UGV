"""Unit tests for streaming dataset audit and exact multi-index pHash clustering."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from leafbot.data.audit import (
    ImageAuditRecord,
    audit_dataset,
    audit_image_bytes,
    cluster_phashes_exact,
)
from scripts.audit_dataset import main as audit_cli_main


def _make_jpeg_bytes(
    width: int,
    height: int,
    seed: int,
    *,
    exif_orientation: int | None = None,
) -> bytes:
    rng = np.random.default_rng(seed)
    # Smooth gradient + noise so DCT pHashes differ meaningfully across seeds.
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    gx, gy = np.meshgrid(x, y)
    angle = (seed % 7) * 0.7
    pattern = (np.sin(gx * 0.08 + angle) + np.cos(gy * 0.08 - angle)) * 60 + 128
    noise = rng.normal(0, 10, size=(height, width))
    arr = np.clip(pattern + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    im = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = im.getexif()
        exif[274] = exif_orientation
        im.save(buf, format="JPEG", quality=92, exif=exif)
    else:
        im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_audit_image_bytes_valid_exif_and_corrupt() -> None:
    jpg = _make_jpeg_bytes(64, 48, seed=1, exif_orientation=6)
    rec = audit_image_bytes(jpg, "sample.jpg", class_label="rust")
    assert not rec.corrupt
    assert (rec.width, rec.height) == (64, 48)
    assert rec.exif_orientation == 6
    assert rec.phash is not None
    assert rec.class_label == "rust"

    bad = audit_image_bytes(b"not-a-valid-jpeg", "broken.jpg", class_label="rust")
    assert bad.corrupt
    assert bad.phash is None
    assert bad.error


def test_cluster_phashes_exact_matches_bruteforce_above_band_threshold() -> None:
    # 600 unique hashes triggers the exact pigeonhole band index (> 512 unique hashes).
    rng = np.random.default_rng(42)
    base_hashes = [int(rng.integers(0, 1 << 63)) for _ in range(590)]
    # Add 10 controlled near-duplicates differing by 3 bits from early hashes.
    near_dups = [base_hashes[i] ^ 0b10110000 for i in range(10)]
    all_hashes = base_hashes + near_dups

    records = [
        ImageAuditRecord(
            source_path=f"img_{i:04d}.jpg",
            class_label="healthy",
            width=64,
            height=64,
            exif_orientation=1,
            phash=h,
            sha256=f"{i:064x}",
            corrupt=False,
        )
        for i, h in enumerate(all_hashes)
    ]
    summary = cluster_phashes_exact(records, max_hamming=6)
    assert summary.total_valid == 600
    assert summary.near_dup_images >= 10
    assert summary.clusters_gt1 >= 10
    assert summary.largest_cluster_size >= 2


def test_audit_dataset_streams_zips_and_cli_writes_json(tmp_path: Path) -> None:
    zip_a = tmp_path / "Rust.zip"
    zip_b = tmp_path / "Healthy.zip"

    img_same = _make_jpeg_bytes(80, 60, seed=10, exif_orientation=6)
    img_other = _make_jpeg_bytes(100, 90, seed=21, exif_orientation=1)

    with zipfile.ZipFile(zip_a, "w") as zf:
        zf.writestr("Rust/a1.jpg", img_same)
        zf.writestr("Rust/a2_copy.jpg", img_same)
        zf.writestr("Rust/corrupt.jpg", b"\xff\xd8truncated")
        zf.writestr("__MACOSX/Rust/._a1.jpg", b"junk")

    with zipfile.ZipFile(zip_b, "w") as zf:
        zf.writestr("Healthy/h1.jpg", img_other)

    report = audit_dataset([tmp_path], dataset_name="tiny_coffee", max_hamming=6)
    assert report.total_files == 4
    assert report.valid_images == 3
    assert report.corrupt_images == 1
    assert report.class_counts == {"Healthy": 1, "Rust": 2}
    assert report.exif_orientations == {"1": 1, "6": 2}
    assert report.near_dups.exact_byte_dups == 1
    assert report.near_dups.near_dup_images >= 1

    out_json = tmp_path / "out" / "audit.json"
    rc = audit_cli_main(
        [
            "--name",
            "tiny_coffee",
            "--input",
            str(tmp_path),
            "--class-mode",
            "zip_stem",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["dataset_name"] == "tiny_coffee"
    assert parsed["valid_images"] == 3
    assert parsed["corrupt_images"] == 1
