"""Artifact root resolution (Google Drive on Colab, synced folder on laptop) and atomic copies."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

COLAB_DEFAULT_ARTIFACT_ROOT = Path("/content/drive/MyDrive/leafbot")


def is_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    return "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab") is not None


def get_artifact_root(override: str | Path | None = None) -> Path:
    """Resolve `ARTIFACT_ROOT` from explicit override, env var, or Colab Drive default."""
    if override is not None:
        return Path(override)
    env_val = os.environ.get("ARTIFACT_ROOT")
    if env_val:
        return Path(env_val)
    if is_colab():
        return COLAB_DEFAULT_ARTIFACT_ROOT
    raise RuntimeError(
        "ARTIFACT_ROOT is not set. Set the ARTIFACT_ROOT environment variable to your "
        "synced Google Drive folder (e.g. MyDrive/leafbot) or pass --artifact-root."
    )


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the streaming SHA-256 hex digest of a file on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _make_temp_path(dest: Path) -> Path:
    token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    return dest.parent / f".{dest.name}.{token}.tmp"


def atomic_write_bytes(
    dest: str | Path,
    data: bytes,
    *,
    chunk_size: int = 1024 * 1024,
    on_chunk: Callable[[int], None] | None = None,
) -> Path:
    """Atomically write bytes to `dest` via a sibling temp file, fsync, and `os.replace`."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_temp_path(dest_path)
    try:
        with tmp_path.open("wb") as fh:
            for idx, offset in enumerate(range(0, len(data), chunk_size)):
                fh.write(data[offset : offset + chunk_size])
                if on_chunk is not None:
                    on_chunk(idx)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest_path


def atomic_write_text(dest: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to `dest`."""
    return atomic_write_bytes(dest, text.encode(encoding))


def atomic_write_json(dest: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON to `dest`."""
    return atomic_write_text(dest, json.dumps(payload, indent=2, ensure_ascii=True) + "\n")


def atomic_copy(
    src: str | Path,
    dest: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
    on_chunk: Callable[[int], None] | None = None,
) -> Path:
    """Atomically copy `src` to `dest` via a temp file + fsync + rename.

    If interrupted mid-write, cleans up the temp file and never leaves a partial `dest`.
    """
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source file not found for atomic copy: {src_path}")
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _make_temp_path(dest_path)
    try:
        with src_path.open("rb") as in_fh, tmp_path.open("wb") as out_fh:
            chunk_idx = 0
            while True:
                chunk = in_fh.read(chunk_size)
                if not chunk:
                    break
                out_fh.write(chunk)
                if on_chunk is not None:
                    on_chunk(chunk_idx)
                chunk_idx += 1
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest_path


class ArtifactStore:
    """Path manager and integrity helper rooted at `ARTIFACT_ROOT` (`MyDrive/leafbot/`)."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = get_artifact_root(root)

    def data_exports_dir(self, dataset_version: str) -> Path:
        """Return `data/exports/<dataset_version>/` under `ARTIFACT_ROOT`."""
        return self.root / "data" / "exports" / dataset_version

    def train_run_dir(self, run_id: str) -> Path:
        """Return `runs/train/<run_id>/` under `ARTIFACT_ROOT`."""
        return self.root / "runs" / "train" / run_id

    def train_checkpoints_dir(self, run_id: str) -> Path:
        """Return `runs/train/<run_id>/checkpoints/` under `ARTIFACT_ROOT`."""
        return self.train_run_dir(run_id) / "checkpoints"

    def eval_run_dir(self, run_id: str) -> Path:
        """Return `runs/eval/<run_id>/` under `ARTIFACT_ROOT`."""
        return self.root / "runs" / "eval" / run_id

    def queue_path(self, sweep_name: str) -> Path:
        """Return `queue/<sweep_name>.json` under `ARTIFACT_ROOT`."""
        return self.root / "queue" / f"{sweep_name}.json"

    def registry_path(self) -> Path:
        """Return `registry/models.yaml` under `ARTIFACT_ROOT`."""
        return self.root / "registry" / "models.yaml"

    def reports_dir(self) -> Path:
        """Return `reports/` under `ARTIFACT_ROOT`."""
        return self.root / "reports"

    def verify_sha256sums(self, directory: str | Path) -> list[str]:
        """Verify all files listed in `<directory>/SHA256SUMS`; return verified relative paths."""
        base = Path(directory)
        sums_file = base / "SHA256SUMS"
        if not sums_file.is_file():
            raise FileNotFoundError(f"SHA256SUMS not found in {base}")
        verified: list[str] = []
        for raw_line in sums_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
            expected_hash, rel_name = parts[0].lower(), parts[1].lstrip("*").strip()
            target = base / rel_name
            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected_hash}, got {actual_hash}"
                )
            verified.append(rel_name)
        return verified
