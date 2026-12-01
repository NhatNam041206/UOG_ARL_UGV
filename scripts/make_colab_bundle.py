"""Build the Colab upload bundle from the committed git HEAD.

Output folder (default `dist/colab/` in the repository, git-ignored):
- `leafbot-colab.zip`: top-level folder `leafbot-vision/` with the repository at HEAD (including
  `notebooks/` and `constraints.txt`), built with `git archive`. No `.git`, no data, weights, runs,
  or recordings.
- `leafbot_colab_train_eda.ipynb`: the notebook, taken from the same archive.
- `SHA256SUMS`: SHA-256 of the three files above.
- `README_COLAB.txt`: the five upload and run steps.

A dirty working tree is refused unless `--allow-dirty` is given. The bundle is still built from HEAD
(uncommitted changes are not in it), and the README records that the tree was dirty.

Usage:
    python scripts/make_colab_bundle.py [--out dist/colab] [--allow-dirty]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
BUNDLE_ZIP = "leafbot-colab.zip"
NOTEBOOK_IN_REPO = "notebooks/leafbot_colab_train_eda.ipynb"
NOTEBOOK_OUT = "leafbot_colab_train_eda.ipynb"
TOP_FOLDER = "leafbot-vision"
FORBIDDEN_PREFIXES: tuple[str, ...] = (
    ".git/",
    "data/",
    "weights/",
    "runs/",
    "recordings/",
    "dist/",
)
FORBIDDEN_SUFFIXES: tuple[str, ...] = (".pt", ".onnx", ".engine", ".mp4", ".jpg", ".jpeg", ".png")


class BundleError(RuntimeError):
    """The bundle cannot be built (dirty tree, git failure, or a forbidden file in the archive)."""


def _git(repo: Path, *args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BundleError(f"git {' '.join(args)} failed: {exc}") from exc
    return out.stdout.decode("utf-8", errors="replace").strip()


def git_state(repo: Path) -> dict[str, Any]:
    head = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    return {"head": head, "dirty": bool(status), "changed": status.splitlines()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_archive(zip_path: Path) -> list[str]:
    """Return the names of archive entries that must not be in the bundle."""
    bad: list[str] = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.startswith(TOP_FOLDER + "/"):
                bad.append(name)
                continue
            rel = name[len(TOP_FOLDER) + 1 :].lower()
            if rel.startswith(FORBIDDEN_PREFIXES) or rel.endswith(FORBIDDEN_SUFFIXES):
                bad.append(name)
    return bad


def build_bundle(repo: Path, out_dir: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    """Build the bundle in `out_dir` from `HEAD` of `repo`. Returns the paths and sizes."""
    state = git_state(repo)
    if state["dirty"] and not allow_dirty:
        listed = "; ".join(state["changed"][:6])
        raise BundleError(
            "Refusing to build the bundle from a dirty tree. Commit first, or pass --allow-dirty "
            f"(the bundle is still built from HEAD and the README records it). Changed: {listed}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / BUNDLE_ZIP
    if zip_path.exists():
        zip_path.unlink()
    # git archive writes only committed files (no untracked, no ignored, no .git).
    subprocess.run(
        ["git", "archive", f"--prefix={TOP_FOLDER}/", "--format=zip", "-o", str(zip_path), "HEAD"],
        cwd=repo,
        check=True,
    )
    bad = _check_archive(zip_path)
    if bad:
        zip_path.unlink()
        raise BundleError(f"Archive contains forbidden entries (first 5): {bad[:5]}")
    with zipfile.ZipFile(zip_path) as archive:
        if f"{TOP_FOLDER}/{NOTEBOOK_IN_REPO}" not in archive.namelist():
            raise BundleError(f"{NOTEBOOK_IN_REPO} is not in HEAD; commit the notebook first.")
        if f"{TOP_FOLDER}/constraints.txt" not in archive.namelist():
            raise BundleError("constraints.txt is not in HEAD; commit it first.")
        notebook_bytes = archive.read(f"{TOP_FOLDER}/{NOTEBOOK_IN_REPO}")
    notebook_path = out_dir / NOTEBOOK_OUT
    notebook_path.write_bytes(notebook_bytes)

    readme_path = out_dir / "README_COLAB.txt"
    readme_path.write_text(
        _readme(state, zip_path, notebook_path, allow_dirty), encoding="utf-8", newline="\n"
    )

    sums = out_dir / "SHA256SUMS"
    # Binary-mode line format ("<hash> *<name>"), LF line endings: sha256sum -c reads it on
    # Colab. Written with newline="\n" so Windows does not add CRLF.
    lines = [f"{_sha256(p)} *{p.name}" for p in (zip_path, notebook_path)]
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return {
        "head": state["head"],
        "dirty": state["dirty"],
        "zip": zip_path,
        "notebook": notebook_path,
        "sha256sums": sums,
        "readme": readme_path,
        "zip_bytes": zip_path.stat().st_size,
        "entries": len(zipfile.ZipFile(zip_path).namelist()),
    }


def _readme(state: dict[str, Any], zip_path: Path, notebook: Path, allow_dirty: bool) -> str:
    dirty_note = (
        "This bundle was built with --allow-dirty: uncommitted changes are NOT in the zip. "
        "Changed files: " + "; ".join(state["changed"][:20])
        if state["dirty"]
        else "Built from a clean, committed tree."
    )
    return "\n".join(
        [
            "Leafbot Colab bundle",
            "====================",
            "",
            f"Commit: {state['head']}",
            f"Built (UTC): {datetime.now(UTC).isoformat()}",
            f"Files: {zip_path.name} ({zip_path.stat().st_size} bytes), {notebook.name},",
            "       SHA256SUMS, README_COLAB.txt",
            f"Tree state: {dirty_note}",
            "",
            "Five steps",
            "----------",
            "1. In Google Colab: File > Upload notebook, and choose leafbot_colab_train_eda.ipynb.",
            "2. Runtime > Change runtime type > Hardware accelerator: GPU.",
            "3. In the file panel (folder icon), upload leafbot-colab.zip to /content.",
            "4. Optional: create /content/data_zips and upload each dataset archive there as",
            "   <dataset>.zip (the names are listed in Step 3 of the notebook).",
            "   Missing ones are skipped.",
            "5. Run all cells (Runtime > Run all). In Step 2, keep USE_DRIVE on if you have Drive.",
            "",
            "Check the zip: sha256sum (or certutil -hashfile on Windows) must match SHA256SUMS.",
            "No raw data, weights, runs, or recordings are in this bundle.",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Colab upload bundle from git HEAD.")
    parser.add_argument("--out", type=Path, default=REPO / "dist" / "colab")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--repo", type=Path, default=REPO)
    args = parser.parse_args(argv)
    try:
        info = build_bundle(args.repo, args.out.resolve(), allow_dirty=args.allow_dirty)
    except BundleError as exc:
        print(f"Bundle error: {exc}", file=sys.stderr)
        return 1
    print(f"Commit: {info['head']}  dirty: {info['dirty']}")
    for key in ("zip", "notebook", "sha256sums", "readme"):
        path = info[key]
        print(f"{key}: {path} ({path.stat().st_size} bytes)")
    print(f"entries in zip: {info['entries']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
