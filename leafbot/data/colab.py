"""Glue for the Colab training notebook (`notebooks/leafbot_colab_train_eda.ipynb`).

The notebook only calls the functions in this module and CLI commands. The logic lives here so that
it can be unit tested. The top level of this module imports only the standard library, so the first
notebook cell can import it before the package is installed (the bundle is unpacked first).

Conventions (all under ARTIFACT_ROOT):
- `data/raw/<name>/`         extracted archive of a dataset card (and SOURCE.md)
- `data/canonical/<name>/`   `coco.json` (single class `leaf`) and `meta.json` (images directory)
- `data/eda/<name>/`         output of `leafbot data eda` (eda.json, EDA.md, plots/)
- `data/training/<version>/` images, COCO splits, YOLO export, SHA256SUMS for training
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

BUNDLE_NAME = "leafbot-colab.zip"
REPO_FOLDER = "leafbot-vision"
LOCAL_ARCHIVE_NAME = "leaf_local"

# Packages that must not be forced onto Colab: Colab ships its own CUDA torch and NumPy, and the
# Windows-generated constraints pin packages that are Windows-only or conflict with Colab's image.
COLAB_DROP_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "torchvision",
        "torchaudio",
        "numpy",
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "colorama",
        "pywin32",
        "pywin32-ctypes",
        "pypiwin32",
        "win32-setctime",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(zip_path: Path, dest: Path, *, windows: bool | None = None) -> list[str]:
    """Extract a zip into `dest`, refusing entries that would leave `dest` (zip-slip).

    On Windows, members are written under Windows-safe, case-unique names (see `leafbot.data.names`)
    and the mapping is saved as `_name_map.json`. Elsewhere the archive is extracted unchanged.
    """
    from leafbot.data.names import name_map_from_plan, plan_extraction, write_name_map

    is_windows = (os.name == "nt") if windows is None else windows
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.namelist() if not m.endswith("/")]
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"Refusing to extract {member.filename!r}: it leaves {dest}")
        if not is_windows:
            archive.extractall(dest)
            return archive.namelist()
        plan = plan_extraction(members, windows=True)
        for member, disk in plan.items():
            target = dest / disk
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
        write_name_map(dest, name_map_from_plan(plan))
        return members


def _sums_entry(sums_path: Path, filename: str) -> str | None:
    """Return the SHA-256 listed for `filename` in a `SHA256SUMS` file, or None."""
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and Path(parts[1].strip().lstrip("*")).name == filename:
            return parts[0].lower()
    return None


def unpack_bundle(
    zip_path: str | Path = f"/content/{BUNDLE_NAME}",
    dest_dir: str | Path = "/content",
    *,
    sums_path: str | Path | None = None,
) -> dict[str, Any]:
    """Unpack the upload bundle to `dest_dir/leafbot-vision` and check its SHA-256.

    If a `SHA256SUMS` file is found (next to the zip, or passed in), the zip's hash must be listed
    there and must match. Without one the hash is printed and the check is reported as not done.
    """
    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(
            f"Bundle not found: {zip_file}. Upload {BUNDLE_NAME} to /content in the Colab file "
            "panel (or set LEAFBOT_BUNDLE_ZIP to its path)."
        )
    digest = _sha256(zip_file)
    candidates = [Path(sums_path)] if sums_path else [zip_file.parent / "SHA256SUMS"]
    sums = next((c for c in candidates if c.is_file()), None)
    if sums is None:
        check = "not checked: no SHA256SUMS next to the zip"
    else:
        expected = _sums_entry(sums, zip_file.name)
        if expected is None:
            raise ValueError(f"{sums} has no entry for {zip_file.name}")
        if expected != digest:
            raise ValueError(
                f"SHA-256 mismatch for {zip_file.name}: expected {expected}, got {digest}. "
                "Upload the bundle again."
            )
        check = "verified against SHA256SUMS"
    _safe_extract(zip_file, Path(dest_dir))
    repo = Path(dest_dir) / REPO_FOLDER
    if not (repo / "pyproject.toml").is_file():
        raise FileNotFoundError(f"Bundle does not contain {REPO_FOLDER}/pyproject.toml")
    return {"repo": str(repo), "zip": str(zip_file), "sha256": digest, "sha_check": check}


def verify_bundle_sha(
    zip_path: str | Path = f"/content/{BUNDLE_NAME}", sums_path: str | Path | None = None
) -> str:
    """Check the bundle zip against `SHA256SUMS` (next to it, or `sums_path`). Returns a status."""
    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(f"Bundle not found: {zip_file}")
    digest = _sha256(zip_file)
    sums = Path(sums_path) if sums_path else zip_file.parent / "SHA256SUMS"
    if not sums.is_file():
        print(f"SHA-256 of {zip_file.name}: {digest} (no SHA256SUMS found: not verified)")
        return "not checked: no SHA256SUMS next to the zip"
    expected = _sums_entry(sums, zip_file.name)
    if expected is None:
        raise ValueError(f"{sums} has no entry for {zip_file.name}")
    if expected != digest:
        raise ValueError(
            f"SHA-256 mismatch for {zip_file.name}: expected {expected}, got {digest}."
        )
    print(f"SHA-256 of {zip_file.name} verified against SHA256SUMS.")
    return "verified against SHA256SUMS"


def training_dataset_names(
    cards_dir: str | Path, artifact_root: str | Path, demo: bool
) -> list[str]:
    """Datasets that have a canonical COCO file and are used for training (DEMO adds demo sets)."""
    names = [
        n for n in list_card_names(cards_dir) if resolve_canonical(artifact_root, n)[0].is_file()
    ]
    if demo:
        names += [
            p.name
            for p in sorted((Path(artifact_root) / "data" / "canonical").glob("demo_*"))
            if (p / "coco.json").is_file()
        ]
    return names


def resolve_sweep(
    sweep: str,
    *,
    artifact_root: str | Path,
    repo_dir: str | Path,
    demo: bool,
    device: str,
    dataset_version: str,
) -> Path:
    """Return the sweep file to run. DEMO mode always runs the tiny CPU demo sweep."""
    if demo:
        return write_demo_sweep(
            Path(artifact_root) / "sweeps" / "demo_tiny.yaml",
            dataset_version=dataset_version,
            device=device,
        )
    path = Path(repo_dir) / "configs" / "sweeps" / f"{sweep}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Sweep not found in the bundle: {path}")
    return path


COLAB_INSTALL_EXTRAS = ".[train,web]"
PIP_LOG_TAIL_LINES = 25
PROBED_PACKAGES: tuple[str, ...] = ("ultralytics", "numpy", "onnxruntime", "opencv-python")


def _log_tail(log: str, lines: int = PIP_LOG_TAIL_LINES) -> str:
    return "\n".join(log.strip().splitlines()[-lines:])


def probe_python_env() -> dict[str, Any]:
    """Torch and key package versions, read in a fresh subprocess (not stale kernel modules)."""
    code = (
        "import importlib.metadata as m, json\n"
        "out = {'torch': None, 'cuda': None}\n"
        "try:\n"
        "    import torch\n"
        "    out['torch'] = torch.__version__\n"
        "    out['cuda'] = bool(torch.cuda.is_available())\n"
        "except ImportError:\n"
        "    pass\n"
        f"for pkg in {PROBED_PACKAGES!r}:\n"
        "    try:\n"
        "        out[pkg] = m.version(pkg)\n"
        "    except m.PackageNotFoundError:\n"
        "        out[pkg] = None\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"torch": None, "cuda": None, "error": _log_tail(proc.stderr, 5)}


def run_pip(args: list[str], cwd: str | Path) -> tuple[int, str]:
    """Run `python -m pip <args>` with the kernel's interpreter. Returns (exit code, full log)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pip", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def install_package(
    repo_dir: str | Path,
    constraints_file: str | Path | None = None,
    *,
    record_path: str | Path | None = None,
    runner: Any = None,
    probe: Any = None,
) -> dict[str, Any]:
    """Install the repository in editable mode, pinned when possible, and guard Colab's CUDA torch.

    1. `pip install -e ".[train,web]" -c <constraints>`. If that fails, the log tail is printed
       and the install is retried once without the constraints (reported as NOT pinned).
    2. Torch and key versions are probed before and after. If Colab's CUDA torch was available
       before and is not after, or the torch version changed, the install is refused.
    The result is printed and, when `record_path` is given, written as JSON.
    """
    run = runner or run_pip
    read_env = probe or probe_python_env
    before = read_env()
    args = ["install", "-e", COLAB_INSTALL_EXTRAS]
    pinned = constraints_file is not None
    cmd = args + (["-c", str(constraints_file)] if pinned else [])
    returncode, log = run(cmd, repo_dir)
    retried = False
    if returncode != 0 and pinned:
        print("PIP FAILED WITH THE PINNED CONSTRAINTS. Last lines of the log:")
        print(_log_tail(log))
        print("RETRYING WITHOUT CONSTRAINTS.")
        print("The install is NOT pinned: results are less reproducible.")
        pinned = False
        retried = True
        returncode, log = run(args, repo_dir)
    if returncode != 0:
        raise RuntimeError(f"pip install failed (exit {returncode}). Last lines:\n{_log_tail(log)}")
    after = read_env()
    cuda_lost = before.get("cuda") is True and after.get("cuda") is not True
    torch_changed = before.get("torch") is not None and before.get("torch") != after.get("torch")
    if cuda_lost or torch_changed:
        raise RuntimeError(
            "the install replaced Colab's CUDA torch: before="
            f"{before.get('torch')} cuda={before.get('cuda')}, after="
            f"{after.get('torch')} cuda={after.get('cuda')}. Pip log tail:\n{_log_tail(log)}"
        )
    summary: dict[str, Any] = {
        "pinned": pinned,
        "retried": retried,
        "returncode": returncode,
        "constraints": str(constraints_file) if constraints_file is not None else None,
        "torch_before": before,
        "torch_after": after,
        "versions": {
            "torch": after.get("torch"),
            "ultralytics": after.get("ultralytics"),
            "numpy": after.get("numpy"),
            "onnxruntime": after.get("onnxruntime"),
        },
    }
    if record_path is not None:
        Path(record_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    state = "pinned to constraints" if pinned else "NOT pinned (retry without constraints)"
    print(f"Install: {state}. torch={after.get('torch')} cuda={after.get('cuda')}")
    print("Versions:", summary["versions"])
    return summary


def runtime_report(*, warn: bool = True) -> dict[str, Any]:
    """Print and return GPU (nvidia-smi) and torch (version, CUDA availability) facts."""
    info: dict[str, Any] = {"nvidia_smi": None, "gpu_found": False, "torch": None, "cuda": None}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "-L"], capture_output=True, text=True, timeout=30, check=False
            )
            info["nvidia_smi"] = out.stdout.strip() or out.stderr.strip()
            info["gpu_found"] = out.returncode == 0 and "GPU" in out.stdout
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["nvidia_smi"] = f"nvidia-smi failed: {exc}"
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
    except ImportError:
        info["torch"] = "not installed"
    print("GPU:", info["nvidia_smi"] or "nvidia-smi not found")
    print("torch:", info["torch"], "| torch.cuda.is_available():", info["cuda"])
    if warn and not info["gpu_found"]:
        print(
            "WARNING: no GPU is attached. Training would be far too slow to finish. In Colab use "
            "Runtime > Change runtime type > Hardware accelerator > GPU, then restart the session."
        )
    return info


def make_colab_constraints(src: str | Path, dst: str | Path) -> dict[str, Any]:
    """Write `dst` from the repo constraints, dropping torch, numpy, OpenCV, Windows-only pins."""
    lines_in = Path(src).read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    dropped: list[str] = []
    for line in lines_in:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            kept.append(line)
            continue
        name = re.split(r"[=<>!~\[ ;]", stripped, maxsplit=1)[0].strip().lower()
        if name in COLAB_DROP_PACKAGES:
            dropped.append(name)
        else:
            kept.append(line)
    header = [
        "# Generated at runtime from constraints.txt for Google Colab.",
        "# Dropped (Colab provides or must keep its own): " + ", ".join(sorted(set(dropped))),
    ]
    Path(dst).write_text("\n".join(header + kept) + "\n", encoding="utf-8")
    return {
        "written": str(dst),
        "kept": len([line for line in kept if line.strip() and not line.startswith("#")]),
        "dropped": sorted(set(dropped)),
    }


def setup_artifact_root(
    use_drive: bool = True,
    drive_path: str = "/content/drive/MyDrive/leafbot",
    fallback: str | None = None,
    *,
    off_colab: bool = False,
    require_gpu: bool = True,
    cuda_check: Any = None,
    mount_check: Any = None,
) -> str:
    """Require Google Drive (mounted & writable) AND CUDA GPU; never fall back to local disk.

    Boss rule (2026-12-08): training happens only when Google Drive is mounted and writable
    AND `torch.cuda.is_available()` is True. `fallback` is retained only for backwards
    signature compatibility and is never used as a silent local fallback.
    """
    _ = fallback
    if not use_drive:
        raise RuntimeError(
            "Google Drive is required (use_drive=False is disallowed). "
            "Silent fallback to Colab local disk is disabled."
        )
    if not off_colab:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")

    target = Path(drive_path)
    normalized = str(target).replace("\\", "/")
    if normalized == "/content/drive" or normalized.startswith("/content/drive/"):
        drive_root = Path("/content/drive")
        mydrive = Path("/content/drive/MyDrive")
        mounted = (
            bool(mount_check(drive_root))
            if mount_check is not None
            else (os.path.ismount(str(drive_root)) or mydrive.is_dir())
        )
        if not mounted or not mydrive.is_dir():
            raise RuntimeError(
                f"Google Drive is not mounted at {drive_root} (needed for {target}). "
                "Refusing to fall back to local disk."
            )
    elif mount_check is not None and not mount_check(target):
        raise RuntimeError(
            f"Drive path {target} is not mounted. Refusing to fall back to local disk."
        )

    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Drive path {target} is not writable: {exc}") from exc

    if not target.is_dir():
        raise RuntimeError(f"Drive path {target} is not a directory.")

    probe = target / f".leafbot_write_probe.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    payload = b"leafbot-drive-probe\n"
    try:
        with probe.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if probe.stat().st_size != len(payload):
            raise OSError("write probe size mismatch")
    except OSError as exc:
        raise RuntimeError(f"Drive path {target} is not writable: {exc}") from exc
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass

    if require_gpu:
        if cuda_check is not None:
            cuda_ok = bool(cuda_check())
        else:
            try:
                import torch

                cuda_ok = bool(torch.cuda.is_available())
            except ImportError:
                cuda_ok = False
        if not cuda_ok:
            raise RuntimeError(
                "Colab GPU is required: torch.cuda.is_available() is False. "
                "Attach a GPU runtime (Runtime > Change runtime type > GPU) and restart."
            )

    root = str(target)
    os.environ["ARTIFACT_ROOT"] = root
    print(f"ARTIFACT_ROOT = {root} (Google Drive verified writable; CUDA GPU verified).")
    return root


def canonical_dir(artifact_root: str | Path, name: str) -> Path:
    return Path(artifact_root) / "data" / "canonical" / name


def raw_dir(artifact_root: str | Path, name: str) -> Path:
    return Path(artifact_root) / "data" / "raw" / name


def eda_dir(artifact_root: str | Path, name: str) -> Path:
    return Path(artifact_root) / "data" / "eda" / name


def resolve_canonical(artifact_root: str | Path, name: str) -> tuple[Path, Path]:
    """Return (canonical COCO path, images directory) for a converted dataset name."""
    cdir = canonical_dir(artifact_root, name)
    coco = cdir / "coco.json"
    meta_path = cdir / "meta.json"
    images = raw_dir(artifact_root, name)
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        images = Path(meta.get("images_dir", images))
    return coco, images


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


def load_card(name: str, cards_dir: str | Path) -> Any:
    from leafbot.data.download import load_dataset_card

    return load_dataset_card(name, cards_dir=cards_dir)


def list_card_names(cards_dir: str | Path) -> list[str]:
    """Names of every dataset card (`datasets/*.yaml`) plus the local captures dataset."""
    names = sorted(p.stem for p in Path(cards_dir).glob("*.yaml"))
    if LOCAL_ARCHIVE_NAME not in names:
        names.append(LOCAL_ARCHIVE_NAME)
    return names


def dataset_table_markdown(cards_dir: str | Path) -> str:
    """Markdown table of every dataset card: name, group, task, license, download, upload name."""
    lines = [
        "| Dataset | Group / task | License | Download | Upload this file (Colab) | "
        "Card instructions |",
        "|---|---|---|---|---|---|",
    ]
    for name in list_card_names(cards_dir):
        try:
            card = load_card(name, cards_dir)
        except Exception:  # noqa: BLE001 - a broken card must not hide the others
            lines.append(f"| {name} | card failed to load | | | | |")
            continue
        download = "manual" if card.manual_download else "automatic"
        upload = f"`/content/data_zips/{name}.zip`" if card.manual_download else "not needed"
        instructions = " ".join(card.manual_instructions.split()) or "(none)"
        if card.format in {"classification", "images_only"}:
            instructions += f" *(format `{card.format}`: no box EDA)*"
        lines.append(
            f"| `{name}` | {card.group} / {card.task} | {card.license} | {download} | {upload} | "
            f"{instructions} |"
        )
    return "\n".join(lines)


DEFAULT_UPLOAD_DIR = "/content/data_zips"
DEFAULT_DRIVE_ZIPS = "/content/drive/MyDrive/leafbot/data_zips"


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_advice(
    name: str,
    *,
    upload_dir: str | Path = DEFAULT_UPLOAD_DIR,
    drive_dir: str | Path = DEFAULT_DRIVE_ZIPS,
) -> str:
    """What to do when an archive is damaged or incomplete: upload it again through Drive."""
    # Colab paths are POSIX, also when this text is built on Windows.
    target = PurePosixPath(str(upload_dir)) / f"{name}.zip"
    source = PurePosixPath(str(drive_dir)) / f"{name}.zip"
    return (
        "The archive is incomplete or damaged, so it was not extracted. Upload it again:\n"
        f"  1. Upload the whole file to Google Drive as {source} (Drive for desktop or the Drive\n"
        "     web page). Wait until the upload is finished.\n"
        f'  2. Copy it into Colab: !cp "{source}" "{target}"  (or turn on USE_DRIVE and run the\n'
        "     Drive-copy cell in Step 3, which copies it for you).\n"
        "  3. Run this dataset's cell again."
    )


def locate_dataset(
    name: str,
    *,
    upload_dir: str | Path = DEFAULT_UPLOAD_DIR,
    artifact_root: str | Path,
    cards_dir: str | Path,
    drive_dir: str | Path = DEFAULT_DRIVE_ZIPS,
) -> dict[str, Any]:
    """Find `<upload_dir>/<name>.zip`, check it, extract it, and write SOURCE.md.

    The checks, in order: the file size against the card (`expected_zip_bytes`), MD5 and SHA-256
    when the card pins them, and that the archive can be read. A damaged archive is reported with a
    status (`size_mismatch`, `md5_mismatch`, `sha_mismatch`, `bad_zip`) and the advice to upload it
    again; it is never extracted and never raises. A missing archive is reported and skipped.

    Extraction goes to `<raw>.partial` and is renamed to `<raw>` only when it succeeded, so an
    interrupted or failed run never leaves a folder that looks already present.
    """
    card = load_card(name, cards_dir)
    dest = raw_dir(artifact_root, name)
    if dest.is_dir() and any(dest.iterdir()):
        return {"name": name, "status": "already_present", "path": str(dest)}
    zip_path = Path(upload_dir) / f"{name}.zip"
    if not zip_path.is_file():
        return {
            "name": name,
            "status": "missing",
            "expected": str(zip_path),
            "instructions": " ".join(card.manual_instructions.split()),
        }
    file_bytes = zip_path.stat().st_size
    expected_bytes = card.expected_zip_bytes
    base: dict[str, Any] = {
        "name": name,
        "file": str(zip_path),
        "file_bytes": file_bytes,
        "expected_bytes": expected_bytes,
    }

    def advice() -> str:
        return upload_advice(name, upload_dir=upload_dir, drive_dir=drive_dir)

    if expected_bytes is not None and file_bytes != expected_bytes:
        return {**base, "status": "size_mismatch", "advice": advice()}

    pinned_md5 = {f.filename: f.md5 for f in card.files if f.md5}
    expected_md5 = pinned_md5.get(zip_path.name)
    if expected_md5:
        actual_md5 = _md5(zip_path)
        if actual_md5 != expected_md5.lower():
            return {
                **base,
                "status": "md5_mismatch",
                "expected": expected_md5,
                "actual": actual_md5,
                "advice": advice(),
            }

    digest = _sha256(zip_path)
    pinned = {f.filename: f.sha256 for f in card.files if f.sha256}
    if pinned:
        expected = pinned.get(zip_path.name)
        if expected and expected.lower() != digest:
            return {
                **base,
                "status": "sha_mismatch",
                "expected": expected,
                "actual": digest,
                "advice": advice(),
            }
        sha_note = "verified against the card" if expected else "card pins other files; not checked"
    else:
        sha_note = "not pinned in the card: SHA-256 recorded only"
    if expected_bytes is not None:
        sha_note += f"; size matches the card ({expected_bytes} bytes)"
    if expected_md5:
        sha_note += "; MD5 verified against the card"

    partial = dest.with_name(dest.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # left over from an interrupted run; this function's own temp folder
    try:
        _safe_extract(zip_path, partial)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
        shutil.rmtree(partial, ignore_errors=True)
        return {
            **base,
            "status": "bad_zip",
            "reason": f"{type(exc).__name__}: {exc}",
            "advice": advice(),
        }
    source = [
        f"# Dataset Source: {name}",
        "",
        f"- Card version: {card.version}",
        f"- Group / task: {card.group} / {card.task}",
        f"- License: {card.license}",
        f"- Homepage: {card.homepage or 'not given'}",
        f"- Archive: `{zip_path.name}` ({file_bytes} bytes)",
        f"- SHA-256: `{digest}` ({sha_note})",
        f"- Extracted (UTC): {_now()}",
        "",
    ]
    (partial / "SOURCE.md").write_text("\n".join(source), encoding="utf-8")
    if dest.exists():
        dest.rmdir()  # an empty folder from an older run; the rename needs the target to be absent
    partial.rename(dest)
    return {
        "name": name,
        "status": "extracted",
        "path": str(dest),
        "sha256": digest,
        "sha_note": sha_note,
    }


def print_locate_result(result: dict[str, Any]) -> None:
    """Print one `locate_dataset` result for the notebook. Damaged archives print the advice."""
    name = result["name"]
    status = result["status"]
    if status in {"extracted", "already_present"}:
        print(f"[{name}] {status}: {result['path']}")
        return
    if status == "missing":
        print(f"[{name}] missing: {result['expected']} (skipped; this dataset is not used).")
        if result.get("instructions"):
            print(f"  Card: {result['instructions']}")
        return
    if status == "size_mismatch":
        print(
            f"[{name}] SIZE MISMATCH: {result['file']} is {result['file_bytes']} bytes, the card "
            f"expects {result['expected_bytes']} bytes. The upload is truncated or not the "
            "published file. Nothing was extracted."
        )
    elif status == "bad_zip":
        print(
            f"[{name}] BAD ZIP: {result['file']} ({result['file_bytes']} bytes) cannot be read "
            f"({result['reason']}). Nothing was extracted."
        )
    else:
        print(
            f"[{name}] {status.upper()}: {result['file']} has checksum {result['actual']}, "
            "the card "
            f"expects {result['expected']}. Nothing was extracted."
        )
    print(result["advice"])


def copy_zips_from_drive(
    *,
    cards_dir: str | Path,
    upload_dir: str | Path = DEFAULT_UPLOAD_DIR,
    drive_dir: str | Path = DEFAULT_DRIVE_ZIPS,
) -> list[dict[str, Any]]:
    """Copy `<drive_dir>/<name>.zip` to `<upload_dir>/<name>.zip` where the local copy is missing or
    has another size (a truncated upload). Local files that already match are left alone."""
    Path(upload_dir).mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for name in list_card_names(cards_dir):
        src = Path(drive_dir) / f"{name}.zip"
        dst = Path(upload_dir) / f"{name}.zip"
        if not src.is_file():
            results.append({"name": name, "status": "not_on_drive"})
            continue
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            results.append({"name": name, "status": "up_to_date", "bytes": src.stat().st_size})
            continue
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        results.append({"name": name, "status": "copied", "bytes": dst.stat().st_size})
        print(f"[{name}] copied {src} -> {dst} ({dst.stat().st_size} bytes)")
    print("Drive copy:", ", ".join(f"{r['name']}={r['status']}" for r in results))
    return results


def convert_to_canonical(
    name: str, *, artifact_root: str | Path, cards_dir: str | Path
) -> dict[str, Any]:
    """Convert one extracted dataset to canonical single-class `leaf` COCO (or report why not)."""
    out_coco, _ = resolve_canonical(artifact_root, name)
    if out_coco.is_file():
        return {"name": name, "status": "already_canonical", "coco": str(out_coco)}
    src = raw_dir(artifact_root, name)
    if not src.is_dir():
        return {"name": name, "status": "skipped", "reason": "archive not extracted (not present)"}
    try:
        card = load_card(name, cards_dir)
    except FileNotFoundError:
        return {"name": name, "status": "skipped", "reason": f"no dataset card named {name}"}
    if not src.is_dir():
        return {"name": name, "status": "skipped", "reason": "archive not extracted (not present)"}
    if card.format in {"classification", "images_only"}:
        return {
            "name": name,
            "status": "skipped",
            "reason": f"format `{card.format}` has no box annotations, so no box EDA",
        }
    from leafbot.data.coco_utils import save_coco
    from leafbot.data.convert.layouts import (
        bind_by_stem_for,
        convert_inputs,
        count_raw_objects,
        discover_inputs,
        images_root_for,
    )

    out_coco.parent.mkdir(parents=True, exist_ok=True)
    try:
        inputs, discovery = discover_inputs(src, name, card.format)
    except FileNotFoundError as exc:
        return {"name": name, "status": "failed", "reason": str(exc)}
    images_root = images_root_for(src, name)
    try:
        coco, parts = convert_inputs(
            src, images_root, card.format, inputs, bind_by_stem=bind_by_stem_for(name)
        )
    except Exception as exc:  # noqa: BLE001 - report the converter error, keep going
        return {"name": name, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    from leafbot.data.orientation import annotate_label_frames

    frames = annotate_label_frames(coco, images_root)
    save_coco(coco, out_coco)
    raw_objects = count_raw_objects(card.format, inputs)
    boxes = len(coco.get("annotations", []))
    ignore = sum(1 for a in coco.get("annotations", []) if int(a.get("ignore", 0) or 0))
    truncated = sum(1 for a in coco.get("annotations", []) if a.get("truncated"))
    stale = [i for i in coco.get("images", []) if "xml_filename" in (i.get("attributes") or {})]
    report = {
        "dataset": name,
        "format": card.format,
        "discovery": discovery,
        "inputs": parts,
        "images": len(coco.get("images", [])),
        "boxes": boxes,
        "raw_objects": raw_objects,
        "dropped_objects": raw_objects - boxes,
        "ignore_flags": ignore,
        "truncated_flags": truncated,
        "images_root": str(images_root),
        "label_frames": frames["counts"],
        "ambiguous_frame_images": frames["ambiguous"],
        "stale_xml_filename_images": [
            {"file_name": i["file_name"], "xml_filename": i["attributes"]["xml_filename"]}
            for i in stale
        ],
    }
    (out_coco.parent / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_coco.parent / "meta.json").write_text(
        json.dumps({"images_dir": str(images_root), "source_format": card.format}, indent=2),
        encoding="utf-8",
    )
    return {
        "name": name,
        "status": "converted",
        "coco": str(out_coco),
        "images": report["images"],
        "boxes": boxes,
        "raw_objects": raw_objects,
        "dropped_objects": report["dropped_objects"],
        "ignore_flags": ignore,
        "truncated_flags": truncated,
        "inputs": [p["input"] for p in parts],
    }


def eda_for_dataset(
    name: str,
    *,
    artifact_root: str | Path,
    cards_dir: str | Path,
    grid_samples: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    """Run `leafbot data eda` for one canonical dataset. Missing inputs are reported, not faked."""
    from leafbot.data.eda import EdaError, run_eda

    coco, images = resolve_canonical(artifact_root, name)
    if not coco.is_file():
        return {"name": name, "status": "skipped", "reason": "no canonical COCO for this dataset"}
    manifest = images / "manifest.csv"
    splits = images / "splits"
    try:
        result = run_eda(
            name,
            coco,
            images,
            eda_dir(artifact_root, name),
            manifest_path=manifest if manifest.is_file() else None,
            splits_dir=splits if splits.is_dir() else None,
            grid_samples=grid_samples,
            seed=seed,
        )
    except EdaError as exc:
        return {"name": name, "status": "failed", "reason": str(exc)}
    return {
        "name": name,
        "status": "done",
        "out": str(result.out_dir),
        "eda_md": str(result.eda_md),
        "plots": [str(p) for p in result.plots],
        "notes": result.notes,
        "counts": result.summary["counts"],
    }


def display_markdown(text: str) -> None:
    """Show Markdown inline in Colab (IPython), or print it when IPython is not available."""
    try:
        from IPython.display import Markdown, display  # type: ignore[import-not-found]

        display(Markdown(text))
    except ImportError:
        print(text)


def show_eda_for_dataset(
    name: str,
    *,
    artifact_root: str | Path,
    cards_dir: str | Path,
    grid_samples: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    """Convert (if needed), run EDA, and display the key results for one dataset section."""
    conv = convert_to_canonical(name, artifact_root=artifact_root, cards_dir=cards_dir)
    print(
        f"[{name}] conversion: {conv['status']}"
        + (f" ({conv.get('reason')})" if conv.get("reason") else "")
    )
    eda = eda_for_dataset(
        name, artifact_root=artifact_root, cards_dir=cards_dir, grid_samples=grid_samples, seed=seed
    )
    if eda["status"] != "done":
        print(f"[{name}] EDA {eda['status']}: {eda.get('reason')}")
        return {"conversion": conv, "eda": eda}
    md = Path(eda["eda_md"]).read_text(encoding="utf-8")
    display_markdown(md)
    out_dir = Path(eda["out"])
    _display_image(out_dir / "plots" / "sample_grid.png")
    _display_image(out_dir / "plots" / "short_side_eq480.png")
    return {"conversion": conv, "eda": eda}


def _display_image(path: Path) -> None:
    if not path.is_file():
        return
    try:
        from IPython.display import Image, display  # type: ignore[import-not-found]

        display(Image(filename=str(path)))
    except ImportError:
        print(f"(image) {path}")


def summarize_eda(artifact_root: str | Path) -> Path:
    """Write `EDA_SUMMARY.md` for every EDA folder and display it."""
    from leafbot.data.eda import write_eda_summary

    root = Path(artifact_root) / "data" / "eda"
    root.mkdir(parents=True, exist_ok=True)
    path = write_eda_summary(root)
    display_markdown(path.read_text(encoding="utf-8"))
    return path


def generate_demo_datasets(artifact_root: str | Path, *, seed: int = 42) -> list[str]:
    """DEMO mode: create the synthetic multi-resolution datasets as if they had been uploaded."""
    from leafbot.data.demo_datasets import build_demo_datasets

    staging = Path(artifact_root) / "data" / "demo_generated"
    names: list[str] = []
    for ds in build_demo_datasets(staging, seed=seed):
        target_raw = raw_dir(artifact_root, ds.name)
        target_raw.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ds.images_dir, target_raw / "images", dirs_exist_ok=True)
        shutil.copy2(ds.manifest_path, target_raw / "manifest.csv")
        shutil.copytree(ds.splits_dir, target_raw / "splits", dirs_exist_ok=True)
        (target_raw / "SOURCE.md").write_text(
            f"# Synthetic demo dataset: {ds.name}\n\nGenerated at runtime by "
            "leafbot.data.demo_datasets. Not real data.\n",
            encoding="utf-8",
        )
        canonical = canonical_dir(artifact_root, ds.name)
        canonical.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ds.coco_path, canonical / "coco.json")
        (canonical / "meta.json").write_text(
            json.dumps(
                {"images_dir": str(target_raw / "images"), "source_format": "synthetic"}, indent=2
            ),
            encoding="utf-8",
        )
        names.append(ds.name)
    print("DEMO_SYNTHETIC: generated synthetic datasets:", ", ".join(names))
    return names


def _unique_training_filename(dataset: str, rel_file_name: str, *, max_bytes: int = 240) -> str:
    """Build a deterministic flat filename preserving subfolder/split identity (RV01-001)."""
    posix_rel = rel_file_name.replace("\\", "/").lstrip("/")
    p = PurePosixPath(posix_rel)
    parent_parts = [part for part in p.parts[:-1] if part not in {"", "."}]
    if not parent_parts:
        candidate = f"{dataset}__{p.name}"
    else:
        rel_hash = hashlib.sha256(posix_rel.encode("utf-8")).hexdigest()[:8]
        parent_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", parent_parts[-1])[:32]
        candidate = f"{dataset}__{parent_tag}_{rel_hash}__{p.name}"
    if len(candidate.encode("utf-8")) <= max_bytes:
        return candidate
    rel_hash = hashlib.sha256(posix_rel.encode("utf-8")).hexdigest()[:12]
    suffix = p.suffix
    prefix = f"{dataset}__{rel_hash}__"
    budget = max(8, max_bytes - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8")))
    stem_bytes = p.stem.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    return f"{prefix}{stem_bytes}{suffix}"


def prepare_training_data(
    artifact_root: str | Path,
    *,
    dataset_version: str,
    names: list[str],
    local_root: str | Path,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
) -> dict[str, Any]:
    """Merge converted datasets, make group splits (test is written, never opened), export, copy.

    Public datasets have no plant identity, so each public image is its own plant. Groups by
    near-duplicate (pHash) and by plant (when a manifest exists) still prevent leakage.
    """
    from leafbot.data._io import write_sha256sums
    from leafbot.data.coco_utils import load_coco
    from leafbot.data.dedup import group_near_duplicates
    from leafbot.data.export_yolo import export_coco_to_yolo
    from leafbot.data.manifest import ManifestRow, load_manifest
    from leafbot.data.orientation import write_training_copy
    from leafbot.data.splits import (
        assert_no_split_leakage,
        filter_coco_by_images,
        load_splits_dir,
        make_splits,
    )

    root = Path(artifact_root) / "data" / "training" / dataset_version
    images_out = root / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    combined: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "leaf", "supercategory": "plant"}],
    }
    rows: list[ManifestRow] = []
    flat_path: dict[str, Path] = {}
    flat_source: dict[str, str] = {}
    seen_stems: dict[str, str] = {}
    skipped_missing: list[str] = []
    skipped_ambiguous: list[str] = []
    copy_kinds: dict[str, int] = {"copied": 0, "restamped": 0, "rotated": 0}
    next_img = 1
    next_ann = 1
    for name in names:
        coco_path, img_dir = resolve_canonical(artifact_root, name)
        if not coco_path.is_file():
            skipped_missing.append(name)
            continue
        coco = load_coco(coco_path)
        manifest_by_image: dict[str, ManifestRow] = {}
        manifest = img_dir / "manifest.csv"
        if manifest.is_file():
            manifest_by_image = {r.image: r for r in load_manifest(manifest)}
        id_map: dict[int, int] = {}
        for img in coco.get("images", []):
            src_file = img_dir / img["file_name"]
            if not src_file.is_file():
                skipped_missing.append(f"{name}/{img['file_name']}")
                continue
            attrs = img.get("attributes") or {}
            if attrs.get("label_frame") == "ambiguous":
                skipped_ambiguous.append(f"{name}/{img['file_name']}: {attrs.get('frame_reason')}")
                continue
            flat = _unique_training_filename(name, str(img["file_name"]))
            src_label = f"{name}/{img['file_name']}"
            if flat in flat_path:
                raise ValueError(
                    f"Duplicate training filename {flat!r}: both {flat_source[flat]!r} and "
                    f"{src_label!r} map to the same output file."
                )
            stem = Path(flat).stem
            if stem in seen_stems:
                raise ValueError(
                    f"Duplicate YOLO label stem {stem!r}: both {seen_stems[stem]!r} and "
                    f"{src_label!r} map to the same label file."
                )
            kind = write_training_copy(
                src_file,
                images_out / flat,
                str(attrs.get("label_frame", "none")),
                int(attrs.get("exif_orientation") or 1),
            )
            copy_kinds[kind] += 1
            flat_path[flat] = images_out / flat
            flat_source[flat] = src_label
            seen_stems[stem] = src_label
            id_map[int(img["id"])] = next_img
            combined["images"].append(
                {
                    "id": next_img,
                    "file_name": flat,
                    "width": img.get("width"),
                    "height": img.get("height"),
                }
            )
            base_row = manifest_by_image.get(img["file_name"])
            rows.append(
                ManifestRow(
                    image=flat,
                    plant_id=f"{name}:{base_row.plant_id}" if base_row else f"{name}:{flat}",
                    session_id=base_row.session_id if base_row else name,
                    lighting=base_row.lighting if base_row else "unknown",
                    background=base_row.background if base_row else "unknown",
                )
            )
            next_img += 1
        for ann in coco.get("annotations", []):
            if int(ann["image_id"]) not in id_map:
                continue
            new_ann = dict(ann)
            new_ann["id"] = next_ann
            new_ann["image_id"] = id_map[int(ann["image_id"])]
            combined["annotations"].append(new_ann)
            next_ann += 1
    if not rows:
        raise ValueError(f"No images to train on. Missing datasets: {names}")

    dedup = group_near_duplicates(list(flat_path.values()), max_hamming=6, keep="first")
    dedup_map = {item.image: item.dedup_group for item in dedup.items}
    make_splits(rows, ratios=ratios, seed=seed, dedup_groups=dedup_map, out_dir=root / "splits")
    split_files = load_splits_dir(root / "splits")
    assert_no_split_leakage(split_files, rows, dedup_groups=dedup_map)  # raises on any violation

    coco_files: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        names_in = split_files.get(split, [])
        sub = filter_coco_by_images(combined, names_in)
        path = root / f"coco_{split}.json"
        path.write_text(json.dumps(sub, indent=2), encoding="utf-8")
        coco_files[split] = path
    # The test file is written for the record. It is never loaded or evaluated in this step.

    yolo_dir = root / "yolo"
    for split in ("train", "val"):
        export_coco_to_yolo(
            load_coco(coco_files[split]),
            images_out,
            yolo_dir,
            split_name=split,
            dataset_name=dataset_version,
        )
    files = [p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"]
    write_sha256sums(files, root / "SHA256SUMS", base_dir=root)

    local = Path(local_root) / dataset_version
    if local.exists():
        shutil.rmtree(local)
    shutil.copytree(root, local)
    return {
        "dataset_version": dataset_version,
        "datasets": names,
        "missing": skipped_missing,
        "ambiguous_frame": skipped_ambiguous,
        "copy_kinds": copy_kinds,
        "images": len(combined["images"]),
        "boxes": len(combined["annotations"]),
        "split_images": {k: len(v) for k, v in split_files.items()},
        "leakage": "none (assert_no_split_leakage passed)",
        "remote_export": str(root),
        "local_data_yaml": str(local / "yolo" / "dataset.yaml"),
        "local_coco_val": str(local / "coco_val.json"),
        "local_images": str(local / "images"),
        "seed": seed,
    }


def write_demo_sweep(path: str | Path, *, dataset_version: str, device: str) -> Path:
    """Write a tiny sweep (one YOLO run, 1 epoch, 160 px) used by DEMO mode and smoke checks."""
    body = {
        "name": "demo_tiny",
        "base": {
            "family": "ultralytics",
            "model": "yolo26n",
            "size": "n",
            "imgsz": 160,
            "epochs": 1,
            "batch": 2,
            "seed": 42,
            "dataset_version": dataset_version,
            "pretrained": "yolo26n.yaml",
            "device": device,
            "workers": 0,
            "snapshot_every": 1,
            "keep_snapshots": 3,
            "preprocess": "P0",
            "flip": "F1",
            "tier": 1,
        },
        "runs": [{"model": "yolo26n", "size": "n", "pretrained": "yolo26n.yaml"}],
    }
    import yaml

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return out


def run_training(
    sweep_path: str | Path,
    *,
    artifact_root: str | Path,
    dataset_version: str,
    data_yaml: str | Path,
    coco_val: str | Path,
    images_root: str | Path,
    max_hours: float | None,
    heartbeat_interval_s: float = 120.0,
    stop_after_epoch: int | None = None,
    should_stop: Any = None,
    on_heartbeat: Any = None,
    check_control_files: bool = True,
) -> dict[str, Any]:
    """Run (or resume) the training queue with Colab+Drive+GPU gate, heartbeat, and stop hooks."""
    from leafbot.storage import ArtifactStore
    from leafbot.train.colab_gate import enforce_training_gate
    from leafbot.train.queue import run_queue

    store = ArtifactStore(artifact_root)
    enforce_training_gate(store.root)

    summary = run_queue(
        sweep_path,
        store=store,
        dataset_version=dataset_version,
        data_yaml=str(data_yaml),
        max_hours=max_hours,
        coco_val_json=Path(coco_val),
        images_root=Path(images_root),
        negatives_dir=None,
        export_onnx=True,
        register_model=True,
        stop_after_epoch=stop_after_epoch,
        heartbeat_interval_s=heartbeat_interval_s,
        should_stop=should_stop,
        on_heartbeat=on_heartbeat,
        check_control_files=check_control_files,
    )
    print("Queue summary:", json.dumps(summary, default=str)[:800])
    return summary


def run_drive_jobs(
    artifact_root: str | Path,
    *,
    repo_root: str | Path | None = None,
    poll_interval_s: float = 30.0,
    max_polls: int | None = None,
    max_jobs: int | None = None,
    stop_when_idle: bool = False,
) -> list[dict[str, Any]]:
    """Run the Drive job worker (`<DRIVE>/leafbot/jobs/pending/*.json`) with PAUSE/STOP support."""
    from leafbot.train.colab_gate import enforce_training_gate
    from leafbot.train.drive_jobs import DriveJobRunner

    enforce_training_gate(artifact_root)
    runner = DriveJobRunner(
        artifact_root,
        repo_root=repo_root,
        poll_interval_s=poll_interval_s,
    )
    events = runner.run_loop(
        max_polls=max_polls,
        max_jobs=max_jobs,
        stop_when_idle=stop_when_idle,
    )
    print("Drive worker events:", json.dumps(events, default=str)[:800])
    return events


def evaluate_and_compare(
    sweep_path: str | Path,
    *,
    artifact_root: str | Path,
    dataset_version: str,
    coco_val: str | Path,
    images_root: str | Path,
) -> dict[str, Any]:
    """Evaluate finished runs on the val split only, build the leaderboard, and display it."""
    from leafbot.storage import ArtifactStore
    from leafbot.train.notebook_helpers import build_comparison_report, evaluate_pending_done_runs

    store = ArtifactStore(artifact_root)
    evaluated = evaluate_pending_done_runs(
        sweep_path,
        store,
        dataset_version=dataset_version,
        coco_val_json=coco_val,
        images_root=images_root,
    )
    report = build_comparison_report(store)
    if report.get("leaderboard_md"):
        display_markdown(Path(report["leaderboard_md"]).read_text(encoding="utf-8"))
    else:
        print("No finished evaluations yet: the leaderboard is empty.")
    return {"evaluated": [str(p) for p in evaluated], "rows": len(report.get("rows", []))}


def register_runs(
    sweep_path: str | Path, *, artifact_root: str | Path, dataset_version: str
) -> list[str]:
    from leafbot.storage import ArtifactStore
    from leafbot.train.notebook_helpers import register_and_export_runs

    entries = register_and_export_runs(
        sweep_path, ArtifactStore(artifact_root), dataset_version=dataset_version
    )
    return [e.id for e in entries]


RESULT_IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".mp4", ".mov", ".pt"})


def results_zip(artifact_root: str | Path, out_zip: str | Path) -> dict[str, Any]:
    """Zip the results: reports, registry, eval and EDA outputs, and training metadata.

    Raw data is never included (no `data/raw`, `data/canonical`, `data/training`). Training folders
    keep ONNX, calibrators, `results.csv`, `run.json`, and `status.json`, but not `.pt` checkpoints
    or images.
    """
    root = Path(artifact_root)
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in ("reports", "registry", "runs/eval", "runs/train", "data/eda"):
            base = root / rel
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                skip_binary = (
                    rel.startswith("runs/train") and path.suffix.lower() in RESULT_IMAGE_SUFFIXES
                )
                if skip_binary and path.suffix.lower() != ".onnx":
                    continue
                if rel == "runs/eval" and path.suffix.lower() in {".jpg", ".jpeg"}:
                    continue
                archive.write(path, arcname=str(path.relative_to(root)).replace("\\", "/"))
                count += 1
    return {"zip": str(out), "files": count, "bytes": out.stat().st_size}


def offer_download(path: str | Path, *, off_colab: bool = False) -> None:
    """Start a browser download in Colab. Off Colab this only prints the path."""
    if off_colab:
        print(f"(off Colab) download skipped; file is at {path}")
        return
    from google.colab import files  # type: ignore[import-not-found]

    files.download(str(path))


def run_cli(args: list[str], *, off_colab: bool = False) -> int:
    """Run `leafbot <args>` in a subprocess and stream its output. Raises if it fails."""
    if off_colab and args[:1] == ["smoke"] and "colab" in args:
        print("OFF_COLAB: `leafbot smoke --level colab` needs a Colab GPU runtime; skipped here.")
        return 0
    exe = [sys.executable, "-m", "leafbot.cli", *args]
    print("$", "leafbot", *args)
    proc = subprocess.run(exe, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"leafbot {' '.join(args)} failed with exit code {proc.returncode}")
    return proc.returncode


__all__ = [
    "BUNDLE_NAME",
    "COLAB_DROP_PACKAGES",
    "LOCAL_ARCHIVE_NAME",
    "make_colab_constraints",
    "unpack_bundle",
]
