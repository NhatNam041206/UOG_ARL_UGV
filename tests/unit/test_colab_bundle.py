"""Tests for scripts/make_colab_bundle.py, using a throw-away git repository."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "make_colab_bundle", REPO / "scripts" / "make_colab_bundle.py"
)
assert _spec and _spec.loader
bundle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bundle)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _repo_with_commit(tmp_path: Path, extra: dict[str, str] | None = None) -> Path:
    repo = tmp_path / "repo"
    (repo / "notebooks").mkdir(parents=True)
    shutil.copy(
        REPO / "notebooks" / "leafbot_colab_train_eda.ipynb",
        repo / "notebooks" / "leafbot_colab_train_eda.ipynb",
    )
    (repo / "README.md").write_text("readme\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (repo / "constraints.txt").write_text("pytest==9.0.2\n", encoding="utf-8")
    for rel, text in (extra or {}).items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_bundle_from_head_has_prefix_no_git_no_data_and_matching_sums(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path)
    out = tmp_path / "dist"
    info = bundle.build_bundle(repo, out)
    with zipfile.ZipFile(info["zip"]) as archive:
        names = archive.namelist()
    assert names and all(n.startswith("leafbot-vision/") for n in names)
    assert "leafbot-vision/notebooks/leafbot_colab_train_eda.ipynb" in names
    assert "leafbot-vision/constraints.txt" in names
    assert not any("/.git/" in n or n.endswith("/.git") for n in names)
    assert not any("/data/" in n or "/weights/" in n or "/runs/" in n for n in names)
    assert bundle._check_archive(info["zip"]) == []
    assert (
        info["notebook"].read_bytes()
        == (REPO / "notebooks" / "leafbot_colab_train_eda.ipynb").read_bytes()
    )

    sums = {
        name.lstrip("*"): digest
        for digest, name in (
            line.split(" ", 1) for line in info["sha256sums"].read_text().splitlines()
        )
    }
    for path in (info["zip"], info["notebook"]):
        assert sums[path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    readme = info["readme"].read_text(encoding="utf-8")
    assert "Five steps" in readme and "upload leafbot-colab.zip" in readme
    assert "Built from a clean, committed tree." in readme


def test_dirty_tree_is_refused_then_built_from_head_when_allowed(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path)
    (repo / "uncommitted.txt").write_text("not in the bundle\n", encoding="utf-8")
    with pytest.raises(bundle.BundleError, match="dirty tree"):
        bundle.build_bundle(repo, tmp_path / "dist")
    info = bundle.build_bundle(repo, tmp_path / "dist", allow_dirty=True)
    with zipfile.ZipFile(info["zip"]) as archive:
        names = archive.namelist()
    assert "leafbot-vision/uncommitted.txt" not in names
    readme = info["readme"].read_text(encoding="utf-8")
    assert "--allow-dirty" in readme and "uncommitted.txt" in readme


def test_forbidden_committed_file_is_refused(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path, extra={"data/leaf.jpg": "not really a jpeg"})
    with pytest.raises(bundle.BundleError, match="forbidden"):
        bundle.build_bundle(repo, tmp_path / "dist")


def test_notebook_must_be_committed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "constraints.txt").write_text("x\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    with pytest.raises(bundle.BundleError, match="not in HEAD"):
        bundle.build_bundle(repo, tmp_path / "dist")


def test_cli_main_prints_paths_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo_with_commit(tmp_path)
    code = bundle.main(["--repo", str(repo), "--out", str(tmp_path / "dist")])
    out = capsys.readouterr().out
    assert code == 0
    assert "leafbot-colab.zip" in out and "entries in zip" in out
    assert subprocess.run(["git", "--version"], capture_output=True).returncode == 0


def _sha256sum_check(sums: Path) -> list[tuple[str, bool]]:
    """Independent re-implementation of `sha256sum -c` for this file (does not use leafbot code).

    Each line must be `<64 lowercase hex> *<name>` (binary mode) or `<64 hex>  <name>` (text mode),
    with LF line endings only. The named file is resolved next to SHA256SUMS and re-hashed.
    """
    import re

    raw = sums.read_bytes()
    assert b"\r" not in raw, "SHA256SUMS must use LF line endings only"
    results: list[tuple[str, bool]] = []
    for line in raw.decode("utf-8").split("\n"):
        if not line:
            continue
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        assert match, f"malformed checksum line: {line!r}"
        digest, name = match.groups()
        target = sums.parent / name
        actual = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
        results.append((name, actual == digest))
    return results


def test_sha256sums_has_no_carriage_return_and_verifies_like_sha256sum(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path)
    info = bundle.build_bundle(repo, tmp_path / "dist")
    sums = info["sha256sums"]
    assert b"\r" not in sums.read_bytes()
    assert b"\r" not in info["readme"].read_bytes()
    checked = _sha256sum_check(sums)
    assert [name for name, _ in checked] == [info["zip"].name, info["notebook"].name]
    assert all(ok for _, ok in checked), checked
    assert sums.read_bytes().splitlines()[0].split(b" ", 1)[1].startswith(b"*leafbot-colab.zip")


def test_independent_checker_detects_a_changed_file(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path)
    info = bundle.build_bundle(repo, tmp_path / "dist")
    info["notebook"].write_bytes(info["notebook"].read_bytes() + b"\n")
    results = dict(_sha256sum_check(info["sha256sums"]))
    assert results[info["zip"].name] is True
    assert results[info["notebook"].name] is False


def test_python_checker_accepts_the_written_sums_unchanged(tmp_path: Path) -> None:
    """The existing checker in leafbot/data/colab.py reads the new format, unchanged."""
    from leafbot.data.colab import verify_bundle_sha

    repo = _repo_with_commit(tmp_path)
    info = bundle.build_bundle(repo, tmp_path / "dist")
    status = verify_bundle_sha(info["zip"], info["sha256sums"])
    assert status == "verified against SHA256SUMS"
