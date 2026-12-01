"""Filesystem, hashing, and artifact-root helpers for `leafbot.data`."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})


def resolve_artifact_root(artifact_root: str | Path | None = None) -> Path:
    """Resolve the active artifact root directory.

    Priority:
    1. Explicit `artifact_root` argument.
    2. `ARTIFACT_ROOT` environment variable (e.g. `MyDrive/leafbot`).
    3. Current working directory.
    """
    if artifact_root is not None:
        return Path(artifact_root)
    env_root = os.environ.get("ARTIFACT_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path.cwd()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_bytes(dest: str | Path, data: bytes) -> Path:
    """Atomically write bytes to `dest` via a sibling temporary file and `os.replace`."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(dest: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to `dest`."""
    return atomic_write_bytes(dest, text.encode(encoding))


def atomic_copy(src: str | Path, dest: str | Path) -> Path:
    """Atomically copy `src` to `dest` via a sibling temporary file and `os.replace`."""
    src_path = Path(src)
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with src_path.open("rb") as src_handle, os.fdopen(fd, "wb") as dst_handle:
            shutil.copyfileobj(src_handle, dst_handle, length=1024 * 1024)
            dst_handle.flush()
            os.fsync(dst_handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_sha256sums(
    files: Sequence[str | Path],
    out_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Write a standard `SHA256SUMS` file (`<hex>  <posix_relpath>`) sorted by path."""
    out = Path(out_path)
    root = Path(base_dir).resolve() if base_dir is not None else out.parent.resolve()
    entries: list[tuple[str, str]] = []
    for item in files:
        file_path = Path(item).resolve()
        try:
            rel = file_path.relative_to(root).as_posix()
        except ValueError:
            rel = file_path.name
        entries.append((rel, sha256_file(file_path)))
    entries.sort(key=lambda pair: pair[0])
    content = "".join(f"{digest}  {rel}\n" for rel, digest in entries)
    return atomic_write_text(out, content)


def verify_sha256sums(
    sums_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify every file listed in `SHA256SUMS`; returns `(all_ok, error_messages)`."""
    sums = Path(sums_path)
    root = Path(base_dir) if base_dir is not None else sums.parent
    errors: list[str] = []
    if not sums.is_file():
        return False, [f"SHA256SUMS not found: {sums}"]

    for line_no, raw_line in enumerate(sums.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Line {line_no}: malformed SHA256SUMS entry: {raw_line!r}")
            continue
        expected_hex, rel_path = parts[0].lower(), parts[1].strip()
        if rel_path.startswith("*"):
            rel_path = rel_path[1:]
        target = root / rel_path
        if not target.is_file():
            errors.append(f"Missing file: {rel_path}")
            continue
        actual_hex = sha256_file(target)
        if actual_hex != expected_hex:
            errors.append(
                f"Checksum mismatch for {rel_path}: expected {expected_hex}, got {actual_hex}"
            )
    return (len(errors) == 0), errors


def iter_images(directory: str | Path, *, recursive: bool = True) -> list[Path]:
    """Return a deterministically sorted list of image paths under `directory`."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
