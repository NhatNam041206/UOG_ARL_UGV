"""Tests for scripts/drive_store.py, run against a fake store in temporary folders.

No Google Drive path is touched: every store is a tmp_path folder.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "drive_store.py"
_spec = importlib.util.spec_from_file_location("drive_store", SCRIPT)
assert _spec is not None and _spec.loader is not None
drive_store = importlib.util.module_from_spec(_spec)
sys.modules["drive_store"] = drive_store
_spec.loader.exec_module(drive_store)


def _run(*args: str) -> int:
    return drive_store.main([str(a) for a in args])


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    store = tmp_path / "store"
    store.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    return store, work, tmp_path


def _make_source(base: Path) -> Path:
    src = base / "src"
    (src / "sub" / "deep").mkdir(parents=True)
    (src / "emptydir").mkdir()
    rng = random.Random(42)
    (src / "a.bin").write_bytes(rng.randbytes(300_000))
    (src / "sub" / "b.txt").write_text("hello leaf\n", encoding="utf-8")
    (src / "sub" / "deep" / "c.bin").write_bytes(rng.randbytes(1000))
    (src / "empty.txt").write_bytes(b"")
    return src


def _tree(root: Path) -> dict[str, bytes | None]:
    out: dict[str, bytes | None] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            out[(Path(dirpath) / name).relative_to(root).as_posix()] = None
        for name in filenames:
            path = Path(dirpath) / name
            out[path.relative_to(root).as_posix()] = path.read_bytes()
    return out


def _push(src: Path, store: Path, work: Path, version: str = "v1", *extra: str) -> int:
    return _run(
        "push",
        src,
        "--name",
        "demo",
        "--kind",
        "dataset",
        "--store",
        store,
        "--part-size",
        "64K",
        "--version",
        version,
        "--work-dir",
        work,
        *extra,
    )


def _pull(store: Path, work: Path, dest: Path, *extra: str) -> int:
    return _run("pull", "demo", "--dest", dest, "--store", store, "--work-dir", work, *extra)


@pytest.mark.parametrize("gzip", [False, True], ids=["tar", "tar-gz"])
def test_round_trip_multi_part(tmp_path: Path, gzip: bool) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    expected = _tree(src)
    extra = ("--gzip",) if gzip else ()
    assert _push(src, store, work, "v1", *extra) == 0

    manifest = json.loads((store / "items/demo/v1/manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["parts"]) >= 4
    assert manifest["compression"] == ("gzip" if gzip else "none")
    assert sum(p["size"] for p in manifest["parts"]) == manifest["total_bytes"]

    dest = base / "out"
    assert _pull(store, work, dest) == 0
    assert _tree(dest) == expected


def test_resume_after_interrupted_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    expected = _tree(src)
    real_push_part = drive_store.push_part
    calls: list[str] = []

    def interrupted_on_second(staged: Path, dst: Path, part, progress) -> None:
        calls.append(dst.name)
        if len(calls) == 2:
            data = staged.read_bytes()
            dst.with_name(dst.name + ".partial").write_bytes(data[: len(data) // 2])
            raise OSError("simulated drop during copy")
        real_push_part(staged, dst, part, progress)

    monkeypatch.setattr(drive_store, "push_part", interrupted_on_second)
    assert _push(src, store, work) == 1
    vdir = store / "items/demo/v1"
    assert (vdir / "part-0000.tar").is_file()
    assert not (vdir / "manifest.json").exists()

    resumed: list[str] = []

    def spy(staged: Path, dst: Path, part, progress) -> None:
        resumed.append(dst.name)
        real_push_part(staged, dst, part, progress)

    monkeypatch.setattr(drive_store, "push_part", spy)
    assert _push(src, store, work) == 0
    assert "part-0000.tar" not in resumed
    assert resumed[0] == "part-0001.tar"
    assert not (vdir / "part-0001.tar.partial").exists()

    assert _run("verify", "demo", "--store", store) == 0
    dest = base / "out"
    assert _pull(store, work, dest) == 0
    assert _tree(dest) == expected


def test_corrupted_part_is_detected(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    assert _push(src, store, work) == 0

    part = store / "items/demo/v1/part-0000.tar"
    data = bytearray(part.read_bytes())
    data[100] ^= 0xFF
    part.write_bytes(bytes(data))

    assert _run("verify", "demo", "--store", store) == 1
    dest = base / "out"
    assert _pull(store, work, dest) == 1
    assert not dest.exists()


def _raw_item(
    store: Path, name: str, version: str, members: list[tarfile.TarInfo], bodies: dict[str, bytes]
) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for info in members:
            body = bodies.get(info.name)
            if body is None:
                tar.addfile(info)
            else:
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
    data = buf.getvalue()
    vdir = store / "items" / name / version
    vdir.mkdir(parents=True)
    (vdir / "part-0000.tar").write_bytes(data)
    manifest = {
        "format": 1,
        "name": name,
        "version": version,
        "kind": "artifact",
        "files": [],
        "parts": [
            {"name": "part-0000.tar", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        ],
    }
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    index = {
        "format": 1,
        "items": {name: {"kind": "artifact", "latest": version, "versions": {version: {}}}},
    }
    (store / "index.json").write_text(json.dumps(index), encoding="utf-8")


def _evil_file(name: str) -> Callable[[], tuple[list[tarfile.TarInfo], dict[str, bytes]]]:
    def build() -> tuple[list[tarfile.TarInfo], dict[str, bytes]]:
        return [tarfile.TarInfo(name)], {name: b"evil"}

    return build


def _evil_symlink() -> tuple[list[tarfile.TarInfo], dict[str, bytes]]:
    info = tarfile.TarInfo("link")
    info.type = tarfile.SYMTYPE
    info.linkname = "../../outside"
    return [info], {}


@pytest.mark.parametrize(
    "build",
    [_evil_file("../evil.txt"), _evil_file("/abs-evil.txt"), _evil_symlink],
    ids=["dotdot", "absolute", "symlink"],
)
def test_pull_rejects_unsafe_archive_members(tmp_path: Path, build: Callable[[], tuple]) -> None:
    store, work, base = _setup(tmp_path)
    members, bodies = build()
    _raw_item(store, "demo", "v1", members, bodies)
    dest = base / "out"
    assert _pull(store, work, dest) == 1
    assert not (base / "evil.txt").exists()
    assert not (base / "abs-evil.txt").exists()
    assert not (base / "outside").exists()


def test_prune_dry_run_then_delete_and_pull_back(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    expected = _tree(src)
    assert _push(src, store, work) == 0

    assert _run("prune-local", src, "--name", "demo", "--store", store) == 0
    assert (src / "a.bin").exists()
    assert (
        _run(
            "prune-local",
            src,
            "--name",
            "demo",
            "--store",
            store,
            "--dry-run",
            "--yes-delete-local",
        )
        == 0
    )
    assert (src / "a.bin").exists()

    assert _run("prune-local", src, "--name", "demo", "--store", store, "--yes-delete-local") == 0
    assert not src.exists()

    dest = base / "back"
    assert _pull(store, work, dest) == 0
    assert _tree(dest) == expected


def test_prune_refuses_without_verified_copy(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    assert _push(src, store, work) == 0

    # No stored item under this name: nothing to prove a copy exists.
    assert _run("prune-local", src, "--name", "other", "--store", store, "--yes-delete-local") == 1
    assert (src / "a.bin").exists()

    # A local file that differs from the stored copy.
    (src / "a.bin").write_bytes(b"changed")
    assert _run("prune-local", src, "--name", "demo", "--store", store, "--yes-delete-local") == 1
    assert (src / "a.bin").read_bytes() == b"changed"


def test_prune_refuses_when_store_copy_is_corrupted(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    assert _push(src, store, work) == 0
    part = store / "items/demo/v1/part-0000.tar"
    data = bytearray(part.read_bytes())
    data[200] ^= 0x01
    part.write_bytes(bytes(data))

    assert _run("prune-local", src, "--name", "demo", "--store", store, "--yes-delete-local") == 1
    assert (src / "a.bin").exists()


def test_missing_store_root_is_a_clear_error(tmp_path: Path) -> None:
    src = _make_source(tmp_path)
    store = tmp_path / "offline-drive" / "store"
    assert _run("push", src, "--name", "demo", "--store", store) == 1
    assert not store.exists()
    assert not (tmp_path / "offline-drive").exists()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    assert _push(src, store, work, "v1", "--dry-run") == 0
    assert list(store.iterdir()) == []


def test_store_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(drive_store.STORE_ENV, raising=False)
    src = _make_source(tmp_path)
    assert _run("push", src, "--name", "demo") == 1


def test_symlink_in_source_is_refused(tmp_path: Path) -> None:
    store, work, base = _setup(tmp_path)
    src = _make_source(base)
    try:
        os.symlink(src / "a.bin", src / "link.bin")
    except OSError:
        pytest.skip("this host cannot create symlinks")
    assert _push(src, store, work) == 1
    assert not (store / "index.json").exists()


def test_name_and_size_validation() -> None:
    with pytest.raises(drive_store.StoreError):
        drive_store.check_name("../bad")
    assert drive_store.parse_size("2GB") == 2 * 1024**3
    assert drive_store.parse_size("64K") == 64 * 1024
    assert drive_store.parse_size("1024") == 1024
