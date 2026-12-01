"""Unit tests for `leafbot/storage.py` (P4.1 artifact store & atomic writes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from leafbot.storage import (
    ArtifactStore,
    atomic_copy,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    get_artifact_root,
    sha256_bytes,
    sha256_file,
)


def test_get_artifact_root_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "custom_drive"
    monkeypatch.setenv("ARTIFACT_ROOT", str(target))
    assert get_artifact_root() == target


def test_atomic_copy_and_sha256(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    payload = b"leafbot-checkpoint-bytes" * 1024
    src.write_bytes(payload)

    dst = tmp_path / "nested" / "dst.bin"
    out = atomic_copy(src, dst)
    assert out == dst
    assert dst.read_bytes() == payload
    assert sha256_file(dst) == sha256_bytes(payload)
    # No leftover temp files
    assert list(dst.parent.glob("*.tmp.*")) == []


def test_atomic_copy_mid_write_interruption_leaves_no_partial_file(tmp_path: Path) -> None:
    """Simulating a crash mid-copy must leave neither a partial target nor temp file."""
    src = tmp_path / "big.pt"
    src.write_bytes(b"A" * 4096)
    dst = tmp_path / "drive" / "last.pt"

    chunks_seen = 0

    def fail_midway(_written: int) -> None:
        nonlocal chunks_seen
        chunks_seen += 1
        if chunks_seen == 2:
            raise RuntimeError("Simulated Colab disconnect mid-write")

    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        atomic_copy(src, dst, chunk_size=1024, on_chunk=fail_midway)

    assert not dst.exists()
    assert list(dst.parent.glob("*.tmp.*")) == []


def test_atomic_copy_preserves_existing_good_file_on_interruption(tmp_path: Path) -> None:
    """If a previous valid checkpoint exists, a crashed overwrite keeps the old file intact."""
    src = tmp_path / "new.pt"
    src.write_bytes(b"NEW_DATA" * 512)
    dst = tmp_path / "drive" / "last.pt"
    atomic_write_bytes(dst, b"GOOD_PREVIOUS_CHECKPOINT")

    def boom(_written: int) -> None:
        raise OSError("Simulated Drive I/O timeout")

    with pytest.raises(OSError, match="Simulated Drive I/O timeout"):
        atomic_copy(src, dst, chunk_size=512, on_chunk=boom)

    assert dst.read_bytes() == b"GOOD_PREVIOUS_CHECKPOINT"
    assert list(dst.parent.glob("*.tmp.*")) == []


def test_artifact_store_paths_and_sha256sums(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "leafbot_root")
    assert store.train_run_dir("r1") == store.root / "runs" / "train" / "r1"
    assert store.train_checkpoints_dir("r1") == store.root / "runs" / "train" / "r1" / "checkpoints"
    assert store.eval_run_dir("e1") == store.root / "runs" / "eval" / "e1"
    assert store.queue_path("s1") == store.root / "queue" / "s1.json"
    assert store.registry_path() == store.root / "registry" / "models.yaml"
    assert store.reports_dir() == store.root / "reports"

    export_dir = store.data_exports_dir("v1")
    sample = export_dir / "annotations" / "coco_val.json"
    atomic_write_json(sample, {"images": [], "annotations": []})
    digest = sha256_file(sample)
    atomic_write_text(export_dir / "SHA256SUMS", f"{digest}  annotations/coco_val.json\n")

    assert store.verify_sha256sums(export_dir) == ["annotations/coco_val.json"]

    # Tampering must raise ValueError
    atomic_write_json(sample, {"images": [{"id": 1}], "annotations": []})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.verify_sha256sums(export_dir)
