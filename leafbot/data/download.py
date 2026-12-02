"""Dataset cards and resumable downloader driven by `datasets/<name>.yaml` (P2.1)."""

from __future__ import annotations

import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from leafbot.data._io import (
    atomic_copy,
    atomic_write_text,
    resolve_artifact_root,
    sha256_file,
    write_sha256sums,
)


class DatasetFileSpec(BaseModel):
    """Single archive or file entry inside a dataset card."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    url: str | None = None
    url_status: Literal["verified", "unverified"] = "unverified"
    sha256: str | None = None
    # MD5 as published by the host (for example figshare). Checked only when the card pins it.
    md5: str | None = None
    extract: bool = False


class DatasetCard(BaseModel):
    """Metadata card stored in `datasets/<name>.yaml` (no raw data in git)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    group: Literal["A", "B", "C", "D", "E"]
    task: Literal["T1", "T2", "T1+T2", "negatives"]
    format: Literal[
        "voc",
        "labelbox",
        "via",
        "coco",
        "png_masks",
        "images_only",
        "classification",
    ]
    license: str
    version: str
    homepage: str | None = None
    files: list[DatasetFileSpec] = Field(default_factory=list)
    manual_download: bool = False
    manual_instructions: str = ""
    expected_images: int | None = None
    expected_annotations: int | None = None
    # Size in bytes of the archive as published (or as measured from the archive on disk). A
    # `<name>.zip` of another size is reported as `size_mismatch` (for example a truncated upload).
    expected_zip_bytes: int | None = None
    count_status: Literal["verified", "report", "recount"] = "report"
    notes: str = ""


@dataclass(frozen=True)
class DownloadedArchive:
    """Result record for a single archive handled by `download_dataset`."""

    filename: str
    url: str
    dest_path: Path
    sha256: str
    size_bytes: int
    skipped: bool
    resumed: bool


@dataclass(frozen=True)
class DownloadResult:
    """Summary of a completed `download_dataset` call."""

    card: DatasetCard
    raw_dir: Path
    source_md: Path
    sha256sums: Path
    archives: list[DownloadedArchive]


def default_cards_dir() -> Path:
    """Return the repository's `datasets/` directory."""
    return Path(__file__).resolve().parents[2] / "datasets"


def load_dataset_card(
    name_or_path: str | Path,
    *,
    cards_dir: str | Path | None = None,
) -> DatasetCard:
    """Load and validate a `DatasetCard` by dataset name or explicit YAML path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        card_path = candidate
    else:
        base = Path(cards_dir) if cards_dir is not None else default_cards_dir()
        stem = str(name_or_path)
        if not stem.endswith(".yaml"):
            stem = f"{stem}.yaml"
        card_path = base / stem

    if not card_path.is_file():
        raise FileNotFoundError(f"Dataset card not found: {card_path}")

    raw = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset card must be a YAML mapping: {card_path}")
    return DatasetCard.model_validate(raw)


def list_dataset_cards(cards_dir: str | Path | None = None) -> list[DatasetCard]:
    """Load all dataset cards in `datasets/*.yaml`, sorted by filename."""
    base = Path(cards_dir) if cards_dir is not None else default_cards_dir()
    if not base.is_dir():
        return []
    cards: list[DatasetCard] = []
    for path in sorted(base.glob("*.yaml")):
        cards.append(load_dataset_card(path))
    return cards


def _download_one_url(
    url: str,
    part_path: Path,
    *,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
) -> bool:
    """Download `url` into `part_path`, attempting HTTP Range resume if `part_path` exists.

    Returns `True` if download resumed from an existing partial file, else `False`.
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "file"}:
        raise ValueError(f"Unsupported URL scheme {scheme!r} for {url!r}")

    part_path.parent.mkdir(parents=True, exist_ok=True)
    existing_size = part_path.stat().st_size if part_path.is_file() else 0

    if scheme == "file":
        local_src = Path(urllib.request.url2pathname(parsed.path))
        if not local_src.is_file():
            raise FileNotFoundError(f"Local file URL target does not exist: {local_src}")
        src_size = local_src.stat().st_size
        resumed = False
        if 0 < existing_size < src_size:
            with local_src.open("rb") as src_handle, part_path.open("ab") as dst_handle:
                src_handle.seek(existing_size)
                shutil.copyfileobj(src_handle, dst_handle, length=chunk_size)
            resumed = True
        elif existing_size == src_size and src_size > 0:
            resumed = True
        else:
            shutil.copyfile(local_src, part_path)
        return resumed

    headers: dict[str, str] = {"User-Agent": "leafbot-vision/0.1"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_size > 0:
            # Already fully downloaded in partial file
            return True
        raise

    with response:
        status = getattr(response, "status", 200)
        resumed = bool(existing_size > 0 and status == 206)
        mode = "ab" if resumed else "wb"
        with part_path.open(mode) as out_handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_handle.write(chunk)
    return resumed


def _render_source_md(card: DatasetCard, archives: list[DownloadedArchive], utc_iso: str) -> str:
    """Format `$ARTIFACT_ROOT/data/raw/<name>/SOURCE.md`."""
    lines = [
        f"# Dataset Source: {card.name}",
        "",
        f"- **Version:** {card.version}",
        f"- **Group / Task:** {card.group} / {card.task}",
        f"- **Format:** {card.format}",
        f"- **License:** {card.license}",
        f"- **Homepage:** {card.homepage or 'TBD (confirm source)'}",
        f"- **Downloaded (UTC):** {utc_iso}",
        "",
        "## Archives",
        "",
        "| Filename | URL | Size (bytes) | SHA-256 |",
        "|---|---|---|---|",
    ]
    for arc in archives:
        lines.append(f"| `{arc.filename}` | {arc.url} | {arc.size_bytes} | `{arc.sha256}` |")
    if card.notes:
        lines.extend(["", "## Notes", "", card.notes])
    lines.append("")
    return "\n".join(lines)


def download_dataset(
    name_or_card_path: str | Path,
    *,
    artifact_root: str | Path | None = None,
    local_dir: str | Path | None = None,
    cards_dir: str | Path | None = None,
    force: bool = False,
    verify_sha256: bool = True,
    allow_unverified: bool = False,
    timeout: float = 60.0,
) -> DownloadResult:
    """Download a dataset defined by its card to local disk, then atomically store on Drive.

    Stores original archives under `$ARTIFACT_ROOT/data/raw/<name>/`, writes `SOURCE.md`
    (URL, license, date, SHA-256) and `SHA256SUMS`. Skips archives already present and valid.
    Refuses any file whose `url_status` is `unverified` unless `allow_unverified=True`.
    """
    card = load_dataset_card(name_or_card_path, cards_dir=cards_dir)
    if card.manual_download and not card.files:
        raise RuntimeError(
            f"Dataset {card.name!r} requires manual download. {card.manual_instructions}"
        )
    if not card.files:
        raise ValueError(f"Dataset card {card.name!r} lists no downloadable files.")

    # Validate URL availability and verification status before starting any transfer
    for spec in card.files:
        if not spec.url:
            raise RuntimeError(
                f"Dataset {card.name!r} file {spec.filename!r} has no direct URL "
                f"(manual download required). {card.manual_instructions}"
            )
        if spec.url_status != "verified" and not allow_unverified:
            raise ValueError(
                f"Refusing to download {spec.filename!r} for dataset {card.name!r}: "
                f"url_status is {spec.url_status!r}. Verify the URL first or pass "
                "`--allow-unverified` / `allow_unverified=True`."
            )

    root = resolve_artifact_root(artifact_root)
    raw_dir = root / "data" / "raw" / card.name
    raw_dir.mkdir(parents=True, exist_ok=True)

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if local_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"leafbot_dl_{card.name}_")
        staging_dir = Path(temp_ctx.name)
    else:
        staging_dir = Path(local_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

    archives: list[DownloadedArchive] = []
    try:
        for spec in card.files:
            assert spec.url is not None
            dest_path = raw_dir / spec.filename
            expected_sha = spec.sha256.lower() if spec.sha256 else None

            # Skip if already present and valid (unless forced)
            if not force and dest_path.is_file() and dest_path.stat().st_size > 0:
                actual_sha = sha256_file(dest_path)
                if not verify_sha256 or expected_sha is None or actual_sha == expected_sha:
                    archives.append(
                        DownloadedArchive(
                            filename=spec.filename,
                            url=spec.url,
                            dest_path=dest_path,
                            sha256=actual_sha,
                            size_bytes=dest_path.stat().st_size,
                            skipped=True,
                            resumed=False,
                        )
                    )
                    continue

            part_path = staging_dir / f"{spec.filename}.part"
            if force and part_path.exists():
                part_path.unlink()

            resumed = _download_one_url(spec.url, part_path, timeout=timeout)
            actual_sha = sha256_file(part_path)
            if verify_sha256 and expected_sha is not None and actual_sha != expected_sha:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {spec.filename}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

            atomic_copy(part_path, dest_path)
            part_path.unlink(missing_ok=True)

            archives.append(
                DownloadedArchive(
                    filename=spec.filename,
                    url=spec.url,
                    dest_path=dest_path,
                    sha256=actual_sha,
                    size_bytes=dest_path.stat().st_size,
                    skipped=False,
                    resumed=resumed,
                )
            )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    utc_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_md = atomic_write_text(
        raw_dir / "SOURCE.md",
        _render_source_md(card, archives, utc_iso),
    )
    sha256sums = write_sha256sums(
        [arc.dest_path for arc in archives],
        raw_dir / "SHA256SUMS",
        base_dir=raw_dir,
    )
    return DownloadResult(
        card=card,
        raw_dir=raw_dir,
        source_md=source_md,
        sha256sums=sha256sums,
        archives=archives,
    )
