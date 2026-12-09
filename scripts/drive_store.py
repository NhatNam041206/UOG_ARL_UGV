"""Offload data, checkpoints and artifacts to a Google Drive store, and fetch them back on demand.

Stdlib only (Python 3.11+). Works on Windows and in WSL.

Store layout, under --store (or the LEAFBOT_DRIVE_STORE environment variable):

    <store>/index.json                             all items and their versions
    <store>/items/<name>/<version>/part-0000.tar   parts of one tar stream
    <store>/items/<name>/<version>/manifest.json   per-file and per-part sha256

A payload is packed into one tar stream that is cut into parts of a fixed size. Parts are
written to a local temp folder first, copied to the store, re-read from the store and hashed.
The manifest is written after all parts verify, and the index is updated last, so a version
that is missing its manifest is incomplete and is never listed as a stored copy.

Commands: push, pull, list, verify, du, prune-local. See docs/DRIVE_STORE.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO

log = logging.getLogger("drive_store")

TOOL_VERSION = "1.0.0"
FORMAT_VERSION = 1
STORE_ENV = "LEAFBOT_DRIVE_STORE"
DEFAULT_PART_SIZE = 2 * 1024**3
CHUNK = 8 * 1024 * 1024
KINDS = ("dataset", "checkpoint", "artifact")
INDEX_NAME = "index.json"
MANIFEST_NAME = "manifest.json"
ITEMS_DIR = "items"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SIZE_RE = re.compile(r"^(\d+)\s*([KMG])?(i?B)?$", re.IGNORECASE)
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class StoreError(Exception):
    """A user-facing failure: the command stops and the message is printed."""


@dataclass
class FileEntry:
    path: str
    size: int
    sha256: str


@dataclass
class PartEntry:
    name: str
    size: int
    sha256: str


# ---------------------------------------------------------------- small helpers


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def fmt_bytes(n: float) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024:
            return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def parse_size(text: str) -> int:
    """Parse sizes such as 65536, 64K, 512MB, 2GB or 2GiB (binary units)."""
    match = SIZE_RE.match(text.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"invalid size {text!r} (examples: 512MB, 2GB)")
    multiplier = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[(match.group(2) or "").upper()]
    value = int(match.group(1)) * multiplier
    if value <= 0:
        raise argparse.ArgumentTypeError("size must be positive")
    return value


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise StoreError(
            f"invalid name {name!r}: use letters, digits, '.', '_' and '-' (max 128 characters)"
        )
    return name


def check_version(version: str) -> str:
    if not VERSION_RE.match(version) or version == "latest":
        raise StoreError(f"invalid version {version!r}: use letters, digits, '.', '_' and '-'")
    return version


def sha256_file(path: Path, progress: Throughput | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
            if progress is not None:
                progress.add(len(chunk))
    return digest.hexdigest()


class Throughput:
    """Counts bytes and logs the transfer rate at most every 10 seconds."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.total = 0
        self.start = time.monotonic()
        self._last_log = self.start

    def add(self, nbytes: int) -> None:
        self.total += nbytes
        now = time.monotonic()
        if now - self._last_log >= 10:
            self._last_log = now
            log.info("%s", self.summary())

    def summary(self) -> str:
        elapsed = max(time.monotonic() - self.start, 1e-9)
        rate = self.total / elapsed
        return f"{self.label}: {fmt_bytes(self.total)} in {elapsed:.1f} s ({fmt_bytes(rate)}/s)"


def part_name(index: int) -> str:
    return f"part-{index:04d}.tar"


def version_dir(root: Path, name: str, version: str) -> Path:
    return root / ITEMS_DIR / name / version


# ---------------------------------------------------------------- store access


def resolve_store(arg: str | None) -> Path:
    raw = arg or os.environ.get(STORE_ENV)
    if not raw:
        raise StoreError(f"no store given: pass --store or set the {STORE_ENV} variable")
    return Path(raw)


def require_store(root: Path, create: bool) -> None:
    """Fail clearly when the Drive is offline. Creates only the store folder, never its parent."""
    if root.is_dir():
        return
    if create and root.parent.is_dir():
        root.mkdir()
        log.info("created store root %s", root)
        return
    raise StoreError(
        f"store root not found: {root} (is Google Drive for Desktop running and mounted?)"
    )


def read_index(root: Path) -> dict:
    path = root / INDEX_NAME
    if not path.exists():
        return {"format": FORMAT_VERSION, "items": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"cannot read {path}: {exc}. It was not changed.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("items"), dict):
        raise StoreError(f"{path} has an unexpected layout; it was not changed")
    return data


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def resolve_version(index: dict, name: str, version_arg: str | None) -> str:
    item = index["items"].get(name)
    if item is None:
        raise StoreError(f"no item named {name!r} in the store (see the list command)")
    if version_arg in (None, "latest"):
        version = item.get("latest")
    else:
        version = version_arg
    if not version or version not in item.get("versions", {}):
        raise StoreError(f"item {name!r} has no stored version {version!r}")
    return version


def load_manifest(root: Path, name: str, version: str) -> dict:
    path = version_dir(root, name, version) / MANIFEST_NAME
    if not path.is_file():
        raise StoreError(f"no complete copy of {name} {version} in the store (manifest missing)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"cannot read manifest {path}: {exc}") from exc
    if (
        data.get("format") != FORMAT_VERSION
        or data.get("name") != name
        or data.get("version") != version
        or not isinstance(data.get("files"), list)
        or not isinstance(data.get("parts"), list)
    ):
        raise StoreError(f"manifest {path} does not match {name} {version}")
    return data


# ---------------------------------------------------------------- source scanning and packing


def collect_entries(source: Path) -> list[tuple[Path, str, bool]]:
    """Return (path, arcname, is_dir) for a file or a folder, sorted by arcname.

    Symlinks and special files are refused: a link would silently store something else.
    """
    if source.is_symlink():
        raise StoreError(f"symlinks are not supported: {source}")
    if source.is_file():
        return [(source, source.name, False)]
    if not source.is_dir():
        raise StoreError(f"source not found: {source}")
    entries: list[tuple[Path, str, bool]] = []
    for dirpath, dirnames, filenames in os.walk(source):
        current = Path(dirpath)
        for name in dirnames + filenames:
            path = current / name
            arcname = path.relative_to(source).as_posix()
            if path.is_symlink():
                raise StoreError(f"symlinks are not supported, resolve or remove: {path}")
            if path.is_dir():
                entries.append((path, arcname, True))
            elif path.is_file():
                entries.append((path, arcname, False))
            else:
                raise StoreError(f"special file not supported: {path}")
    entries.sort(key=lambda entry: entry[1])
    return entries


class PartWriter:
    """File-like sink that cuts one byte stream into part files of exactly part_size bytes."""

    def __init__(self, out_dir: Path, part_size: int, progress: Throughput) -> None:
        self.out_dir = out_dir
        self.part_size = part_size
        self.progress = progress
        self.parts: list[PartEntry] = []
        self._fh: BinaryIO | None = None
        self._hash = hashlib.sha256()
        self._room = 0

    def _open_next(self) -> None:
        self._close_current()
        name = part_name(len(self.parts))
        self._fh = (self.out_dir / name).open("wb")
        self._hash = hashlib.sha256()
        self._room = self.part_size
        self.parts.append(PartEntry(name=name, size=0, sha256=""))

    def _close_current(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        self._fh = None
        last = self.parts[-1]
        self.parts[-1] = PartEntry(
            name=last.name,
            size=self.part_size - self._room,
            sha256=self._hash.hexdigest(),
        )

    def write(self, data: bytes) -> int:
        view = memoryview(data)
        pos = 0
        while pos < len(view):
            if self._fh is None or self._room == 0:
                self._open_next()
            take = min(len(view) - pos, self._room)
            chunk = view[pos : pos + take]
            self._fh.write(chunk)
            self._hash.update(chunk)
            self._room -= take
            pos += take
        self.progress.add(len(data))
        return len(data)

    def close(self) -> list[PartEntry]:
        self._close_current()
        return list(self.parts)


class HashingReader:
    """Wraps a file so that the bytes read by tarfile are hashed on the way."""

    def __init__(self, fh: BinaryIO) -> None:
        self._fh = fh
        self.hash = hashlib.sha256()
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        data = self._fh.read(size)
        self.hash.update(data)
        self.count += len(data)
        return data


def pack(
    entries: list[tuple[Path, str, bool]],
    staging: Path,
    part_size: int,
    gzip: bool,
    progress: Throughput,
) -> tuple[list[PartEntry], list[FileEntry]]:
    writer = PartWriter(staging, part_size, progress)
    files: list[FileEntry] = []
    mode = "w|gz" if gzip else "w|"
    with tarfile.open(fileobj=writer, mode=mode) as tar:
        for path, arcname, is_dir in entries:
            info = tar.gettarinfo(str(path), arcname=arcname)
            if is_dir:
                tar.addfile(info)
                continue
            with path.open("rb") as fh:
                reader = HashingReader(fh)
                tar.addfile(info, reader)
            if reader.count != info.size:
                raise StoreError(f"{path} changed while it was being packed; push it again")
            files.append(FileEntry(path=arcname, size=info.size, sha256=reader.hash.hexdigest()))
    parts = writer.close()
    return parts, files


# ---------------------------------------------------------------- copying


def copy_file_hashed(src: Path, dst: Path, progress: Throughput) -> str:
    """Copy src to dst through a .partial file and return the sha256 of the bytes read."""
    tmp = dst.with_name(dst.name + ".partial")
    digest = hashlib.sha256()
    try:
        with src.open("rb") as fin, tmp.open("wb") as fout:
            while chunk := fin.read(CHUNK):
                fout.write(chunk)
                digest.update(chunk)
                progress.add(len(chunk))
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)
    return digest.hexdigest()


def part_present(path: Path, part: PartEntry) -> bool:
    return path.is_file() and path.stat().st_size == part.size and sha256_file(path) == part.sha256


def push_part(staged: Path, dst: Path, part: PartEntry, progress: Throughput) -> None:
    """Copy one staged part into the store, then re-read the store copy and compare hashes."""
    copy_file_hashed(staged, dst, progress)
    if sha256_file(dst) != part.sha256:
        dst.unlink(missing_ok=True)
        raise StoreError(f"{dst.name}: the copy in the store does not match its hash")


# ---------------------------------------------------------------- extraction


class ConcatReader:
    """Reads several part files back to back, as one stream."""

    def __init__(self, paths: list[Path]) -> None:
        self._paths = list(paths)
        self._fh: BinaryIO | None = None

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = CHUNK
        out = bytearray()
        while len(out) < size:
            if self._fh is None:
                if not self._paths:
                    break
                self._fh = self._paths.pop(0).open("rb")
            chunk = self._fh.read(size - len(out))
            if not chunk:
                self._fh.close()
                self._fh = None
                continue
            out += chunk
        return bytes(out)


def safe_member_path(name: str) -> PurePosixPath:
    """Return the archive member name as a relative path, or refuse it."""
    if not name or "\x00" in name:
        raise StoreError(f"invalid archive member name: {name!r}")
    posix = name.replace("\\", "/")
    if posix.startswith("/") or WINDOWS_DRIVE_RE.match(posix):
        raise StoreError(f"absolute path in archive rejected: {name}")
    path = PurePosixPath(posix)
    if ".." in path.parts or not path.parts:
        raise StoreError(f"path escapes the destination, rejected: {name}")
    return path


def extract_parts(part_paths: list[Path], dest: Path, manifest: dict, progress: Throughput) -> None:
    expected = {entry["path"]: entry for entry in manifest["files"]}
    seen: set[str] = set()
    dest_root = dest.resolve()
    with tarfile.open(fileobj=ConcatReader(part_paths), mode="r|*") as tar:
        for member in tar:
            rel = safe_member_path(member.name)
            target = dest_root.joinpath(*rel.parts)
            if not target.resolve().is_relative_to(dest_root):
                raise StoreError(f"path escapes the destination, rejected: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isreg():
                raise StoreError(
                    f"unsupported archive member (links and devices are refused): {member.name}"
                )
            key = rel.as_posix()
            spec = expected.get(key)
            if spec is None:
                raise StoreError(f"archive member not listed in the manifest: {member.name}")
            if key in seen:
                raise StoreError(f"duplicate archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise StoreError(f"cannot read archive member: {member.name}")
            digest = hashlib.sha256()
            written = 0
            with target.open("wb") as out:
                while chunk := source.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    progress.add(len(chunk))
            if written != spec["size"] or digest.hexdigest() != spec["sha256"]:
                raise StoreError(f"{member.name}: extracted content does not match the manifest")
            seen.add(key)
    missing = sorted(set(expected) - seen)
    if missing:
        raise StoreError(
            f"{len(missing)} file(s) listed in the manifest are missing from the archive, "
            f"e.g. {missing[0]}"
        )


# ---------------------------------------------------------------- verification


def verify_version(root: Path, name: str, version: str, progress: Throughput) -> dict:
    """Re-hash every part in the store against the manifest. Raises StoreError on any mismatch."""
    manifest = load_manifest(root, name, version)
    vdir = version_dir(root, name, version)
    for part in manifest["parts"]:
        path = vdir / part["name"]
        if not path.is_file():
            raise StoreError(f"part missing from the store: {part['name']}")
        size = path.stat().st_size
        if size != part["size"]:
            raise StoreError(f"{part['name']}: size {size} does not match manifest {part['size']}")
        if sha256_file(path, progress) != part["sha256"]:
            raise StoreError(f"{part['name']}: sha256 mismatch, the store copy is corrupted")
    return manifest


# ---------------------------------------------------------------- commands


def cmd_push(args: argparse.Namespace) -> int:
    name = check_name(args.name)
    version = check_version(args.version or default_version())
    source = Path(args.path).resolve()
    root = resolve_store(args.store)
    require_store(root, create=not args.dry_run)
    index = read_index(root)
    existing = index["items"].get(name)
    if existing is not None and existing.get("kind") != args.kind:
        raise StoreError(f"item {name!r} is stored as kind {existing.get('kind')!r}")
    vdir = version_dir(root, name, version)
    if (vdir / MANIFEST_NAME).is_file():
        raise StoreError(f"{name} {version} is already complete in the store; use a new --version")

    entries = collect_entries(source)
    payload = sum(os.stat(path).st_size for path, _, is_dir in entries if not is_dir)
    if args.dry_run:
        estimate = math.ceil(payload / args.part_size) if payload else 1
        log.info(
            "dry run: would push %s (%d entries, %s payload) as %s %s in about %d part(s) "
            "of %s to %s",
            source,
            len(entries),
            fmt_bytes(payload),
            name,
            version,
            estimate,
            fmt_bytes(args.part_size),
            vdir,
        )
        return 0

    work = Path(tempfile.mkdtemp(prefix=f"drive-store-{name}-", dir=args.work_dir))
    try:
        pack_progress = Throughput("pack")
        parts, files = pack(entries, work, args.part_size, args.gzip, pack_progress)
        log.info("%s", pack_progress.summary())
        manifest = {
            "format": FORMAT_VERSION,
            "tool": "drive_store",
            "tool_version": TOOL_VERSION,
            "name": name,
            "kind": args.kind,
            "version": version,
            "source_path": str(source),
            "created_utc": utc_now_iso(),
            "compression": "gzip" if args.gzip else "none",
            "part_size": args.part_size,
            "payload_bytes": sum(f.size for f in files),
            "total_bytes": sum(p.size for p in parts),
            "files": [asdict(f) for f in files],
            "parts": [asdict(p) for p in parts],
        }
        (work / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        vdir.mkdir(parents=True, exist_ok=True)
        copy_progress = Throughput("store copy")
        for part in parts:
            dst = vdir / part.name
            if part_present(dst, part):
                log.info("skip %s: already in the store and verified", part.name)
                continue
            push_part(work / part.name, dst, part, copy_progress)
            log.info("stored and verified %s (%s)", part.name, fmt_bytes(part.size))
        log.info("%s", copy_progress.summary())

        # The manifest is written last: its presence marks the version as complete.
        tmp = vdir / (MANIFEST_NAME + ".tmp")
        shutil.copyfile(work / MANIFEST_NAME, tmp)
        os.replace(tmp, vdir / MANIFEST_NAME)

        item = index["items"].setdefault(name, {"kind": args.kind, "latest": None, "versions": {}})
        item["versions"][version] = {
            "created_utc": manifest["created_utc"],
            "source_path": manifest["source_path"],
            "compression": manifest["compression"],
            "payload_bytes": manifest["payload_bytes"],
            "total_bytes": manifest["total_bytes"],
            "files": len(files),
            "parts": len(parts),
            "manifest": f"{ITEMS_DIR}/{name}/{version}/{MANIFEST_NAME}",
        }
        item["latest"] = version
        index["updated_utc"] = utc_now_iso()
        write_json_atomic(root / INDEX_NAME, index)
        log.info(
            "pushed %s %s: %d file(s), %d part(s), %s",
            name,
            version,
            len(files),
            len(parts),
            fmt_bytes(manifest["total_bytes"]),
        )
        print(version)
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cmd_pull(args: argparse.Namespace) -> int:
    name = check_name(args.name)
    root = resolve_store(args.store)
    require_store(root, create=False)
    index = read_index(root)
    version = resolve_version(index, name, args.version)
    manifest = load_manifest(root, name, version)
    dest = Path(args.dest)
    total = sum(p["size"] for p in manifest["parts"])
    if args.dry_run:
        log.info(
            "dry run: would pull %s %s (%d file(s), %d part(s), %s) into %s",
            name,
            version,
            len(manifest["files"]),
            len(manifest["parts"]),
            fmt_bytes(total),
            dest,
        )
        return 0
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise StoreError(f"destination {dest} must not exist or must be an empty folder")

    # A fixed folder per item and version, so an interrupted pull resumes; kept on failure.
    base = Path(args.work_dir) if args.work_dir else Path(tempfile.gettempdir())
    work = base / f"drive-store-pull-{name}-{version}"
    work.mkdir(parents=True, exist_ok=True)
    progress = Throughput("fetch")
    vdir = version_dir(root, name, version)
    local_parts: list[Path] = []
    for part in manifest["parts"]:
        local = work / part["name"]
        spec = PartEntry(part["name"], part["size"], part["sha256"])
        if part_present(local, spec):
            log.info("skip %s: already fetched and verified", part["name"])
        else:
            fetched = copy_file_hashed(vdir / part["name"], local, progress)
            if fetched != part["sha256"]:
                local.unlink(missing_ok=True)
                raise StoreError(f"{part['name']}: store copy does not match the manifest sha256")
        local_parts.append(local)
    log.info("%s", progress.summary())

    dest.mkdir(parents=True, exist_ok=True)
    extract_progress = Throughput("extract")
    extract_parts(local_parts, dest, manifest, extract_progress)
    log.info("%s", extract_progress.summary())
    shutil.rmtree(work, ignore_errors=True)
    log.info("pulled %s %s into %s", name, version, dest)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    root = resolve_store(args.store)
    require_store(root, create=False)
    items = read_index(root)["items"]
    if not items:
        print("store is empty")
        return 0
    for name in sorted(items):
        item = items[name]
        versions = item.get("versions", {})
        total = sum(v.get("total_bytes", 0) for v in versions.values())
        print(
            f"{name}  kind={item.get('kind')}  latest={item.get('latest')}  "
            f"versions={len(versions)}  total={fmt_bytes(total)}"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    name = check_name(args.name)
    root = resolve_store(args.store)
    require_store(root, create=False)
    version = resolve_version(read_index(root), name, args.version)
    progress = Throughput("verify")
    manifest = verify_version(root, name, version, progress)
    log.info("%s", progress.summary())
    print(f"OK {name} {version}: {len(manifest['parts'])} part(s) match their sha256")
    return 0


def cmd_du(args: argparse.Namespace) -> int:
    root = resolve_store(args.store)
    require_store(root, create=False)
    items = read_index(root)["items"]
    grand = 0
    for name in sorted(items):
        folder = root / ITEMS_DIR / name
        size = 0
        if folder.is_dir():
            for dirpath, _, filenames in os.walk(folder):
                for filename in filenames:
                    size += (Path(dirpath) / filename).stat().st_size
        grand += size
        print(f"{name}  {fmt_bytes(size)}")
    index_path = root / INDEX_NAME
    if index_path.is_file():
        grand += index_path.stat().st_size
    print(f"store total: {fmt_bytes(grand)} ({len(items)} item(s))")
    return 0


def cmd_prune_local(args: argparse.Namespace) -> int:
    name = check_name(args.name)
    root = resolve_store(args.store)
    require_store(root, create=False)
    version = resolve_version(read_index(root), name, args.version)
    local = Path(args.path)
    if local.is_symlink() or not local.exists():
        raise StoreError(f"local path not found or is a symlink: {local}")

    # A fresh verification of the stored copy, on every run and before any deletion.
    manifest = verify_version(root, name, version, Throughput("verify"))

    entries = collect_entries(local)
    local_files = {arc: path for path, arc, is_dir in entries if not is_dir}
    local_dirs = sorted((arc for _, arc, is_dir in entries if is_dir), key=lambda a: a.count("/"))
    expected = {entry["path"]: entry for entry in manifest["files"]}
    extra = sorted(set(local_files) - set(expected))
    if extra:
        raise StoreError(
            f"refusing to prune: {len(extra)} local file(s) are not in the stored "
            f"copy, e.g. {extra[0]}"
        )
    missing = sorted(set(expected) - set(local_files))
    if missing:
        raise StoreError(
            f"refusing to prune: {len(missing)} stored file(s) are missing locally, "
            f"e.g. {missing[0]}"
        )
    hash_progress = Throughput("local hash")
    for arc, spec in expected.items():
        path = local_files[arc]
        if (
            path.stat().st_size != spec["size"]
            or sha256_file(path, hash_progress) != spec["sha256"]
        ):
            raise StoreError(f"refusing to prune: local file differs from the stored copy: {arc}")

    total = sum(spec["size"] for spec in expected.values())
    removable = [local_files[arc] for arc in sorted(local_files)]
    log.info(
        "stored copy %s %s verified; %d file(s), %s would be removed from %s",
        name,
        version,
        len(removable),
        fmt_bytes(total),
        local,
    )
    for path in removable[:20]:
        log.info("  %s", path)
    if len(removable) > 20:
        log.info("  ... and %d more", len(removable) - 20)
    if args.dry_run or not args.yes_delete_local:
        log.info("nothing deleted; re-run with --yes-delete-local to delete the local copy")
        return 0

    for path in removable:
        path.unlink()
    if local.is_dir():
        for arc in reversed(local_dirs):
            (local / arc).rmdir()
        local.rmdir()
    log.info("deleted %d local file(s) from %s", len(removable), local)
    return 0


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drive_store",
        description="Offload data to a Google Drive store and fetch it back (sha256 verified).",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_store(p: argparse.ArgumentParser) -> None:
        p.add_argument("--store", help=f"store root folder (default: ${STORE_ENV})")

    p = sub.add_parser("push", help="pack a file or folder and store it")
    p.add_argument("path", help="file or folder to store")
    p.add_argument("--name", required=True)
    p.add_argument("--kind", choices=KINDS, default="artifact")
    p.add_argument(
        "--part-size",
        type=parse_size,
        default=DEFAULT_PART_SIZE,
        help="part size, e.g. 2GB (binary units; default 2GB)",
    )
    p.add_argument("--gzip", action="store_true", help="gzip the stream (images need not)")
    p.add_argument("--version", help="version id (default: UTC timestamp); reuse it to resume")
    p.add_argument("--work-dir", help="local temp folder for parts (default: system temp)")
    p.add_argument("--dry-run", action="store_true")
    add_store(p)
    p.set_defaults(func=cmd_push)

    p = sub.add_parser("pull", help="fetch a stored item and extract it")
    p.add_argument("name")
    p.add_argument("--version", default="latest")
    p.add_argument("--dest", required=True, help="empty folder to extract into")
    p.add_argument("--work-dir", help="local temp folder for fetched parts (default: system temp)")
    p.add_argument("--dry-run", action="store_true")
    add_store(p)
    p.set_defaults(func=cmd_pull)

    p = sub.add_parser("list", help="list stored items")
    add_store(p)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("verify", help="re-hash the parts of a stored version")
    p.add_argument("name")
    p.add_argument("--version", default="latest")
    add_store(p)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("du", help="size per item and store total")
    add_store(p)
    p.set_defaults(func=cmd_du)

    p = sub.add_parser(
        "prune-local", help="delete a local copy that matches a verified stored version"
    )
    p.add_argument("path", help="local file or folder that was pushed")
    p.add_argument("--name", required=True)
    p.add_argument("--version", default="latest")
    p.add_argument(
        "--yes-delete-local",
        action="store_true",
        help="actually delete; without it the command only reports",
    )
    p.add_argument("--dry-run", action="store_true")
    add_store(p)
    p.set_defaults(func=cmd_prune_local)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return int(args.func(args))
    except StoreError as exc:
        log.error("%s", exc)
        return 1
    except OSError as exc:
        log.error("file operation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
