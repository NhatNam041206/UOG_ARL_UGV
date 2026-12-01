"""Local dataset `manifest.csv` schema, loader, writer, and validator (P2.5)."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "image",
    "plant_id",
    "session_id",
    "lighting",
    "occlusion",
    "background",
    "labeler",
    "label_version",
)

OPTIONAL_MANIFEST_COLUMNS: tuple[str, ...] = (
    "dedup_group",
    "is_negative",
    "notes",
)

VALID_LIGHTING: frozenset[str] = frozenset({"sun", "shade", "overcast", "mixed", "unknown"})
VALID_OCCLUSION: frozenset[str] = frozenset({"low", "medium", "high", "none", "unknown"})
VALID_BACKGROUND: frozenset[str] = frozenset(
    {"soil", "mulch", "weeds", "gravel", "concrete", "mixed", "unknown"}
)


class ManifestRow(BaseModel):
    """One row of `manifest.csv` for a local Leafbot dataset."""

    model_config = ConfigDict(extra="forbid")

    image: str
    plant_id: str
    session_id: str
    lighting: str = "unknown"
    occlusion: str = "unknown"
    background: str = "unknown"
    labeler: str = "unknown"
    label_version: str = "v1"
    dedup_group: str = ""
    is_negative: bool = False
    notes: str = ""

    @field_validator(
        "image",
        "plant_id",
        "session_id",
        "lighting",
        "occlusion",
        "background",
        "labeler",
        "label_version",
        mode="before",
    )
    @classmethod
    def _strip_required(cls, value: object) -> str:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError("Required manifest field must not be empty.")
        return text

    @field_validator("image", mode="after")
    @classmethod
    def _normalize_image_path(cls, value: str) -> str:
        return Path(value).as_posix()

    @field_validator("lighting", mode="after")
    @classmethod
    def _check_lighting(cls, value: str) -> str:
        lower = value.lower()
        if lower not in VALID_LIGHTING:
            allowed = ", ".join(sorted(VALID_LIGHTING))
            raise ValueError(f"Invalid lighting {value!r}; expected one of: {allowed}")
        return lower

    @field_validator("occlusion", mode="after")
    @classmethod
    def _check_occlusion(cls, value: str) -> str:
        lower = value.lower()
        if lower not in VALID_OCCLUSION:
            allowed = ", ".join(sorted(VALID_OCCLUSION))
            raise ValueError(f"Invalid occlusion {value!r}; expected one of: {allowed}")
        return lower

    @field_validator("background", mode="after")
    @classmethod
    def _check_background(cls, value: str) -> str:
        lower = value.lower()
        if lower not in VALID_BACKGROUND:
            allowed = ", ".join(sorted(VALID_BACKGROUND))
            raise ValueError(f"Invalid background {value!r}; expected one of: {allowed}")
        return lower

    @field_validator("is_negative", mode="before")
    @classmethod
    def _parse_bool(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        text = str(value or "").strip().lower()
        return text in {"1", "true", "yes", "y"}

    @field_validator("dedup_group", "notes", mode="before")
    @classmethod
    def _strip_optional(cls, value: object) -> str:
        return str(value or "").strip()


def load_manifest(path: str | Path) -> list[ManifestRow]:
    """Load and validate all rows from a `manifest.csv` file."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV is empty: {csv_path}")
        missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Manifest CSV missing required columns: {missing}")

        rows: list[ManifestRow] = []
        allowed_cols = set(REQUIRED_MANIFEST_COLUMNS) | set(OPTIONAL_MANIFEST_COLUMNS)
        for idx, raw_row in enumerate(reader, start=2):
            filtered = {
                k: v for k, v in raw_row.items() if k in allowed_cols and v is not None and v != ""
            }
            try:
                rows.append(ManifestRow.model_validate(filtered))
            except Exception as exc:
                raise ValueError(f"Manifest row {idx} invalid: {exc}") from exc
    return rows


def save_manifest(rows: Sequence[ManifestRow], path: str | Path) -> Path:
    """Write `ManifestRow` records to `manifest.csv`."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(REQUIRED_MANIFEST_COLUMNS) + list(OPTIONAL_MANIFEST_COLUMNS)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            data = row.model_dump()
            data["is_negative"] = "true" if row.is_negative else "false"
            writer.writerow(data)
    return csv_path


def validate_manifest(
    rows: Sequence[ManifestRow],
    *,
    images_dir: str | Path | None = None,
) -> list[str]:
    """Check a manifest for duplicate images and optional missing files on disk."""
    errors: list[str] = []
    seen: set[str] = set()
    img_root = Path(images_dir) if images_dir is not None else None

    for row in rows:
        if row.image in seen:
            errors.append(f"Duplicate image entry in manifest: {row.image}")
        seen.add(row.image)
        if img_root is not None and not (img_root / row.image).is_file():
            errors.append(f"Manifest image missing on disk: {img_root / row.image}")
    return errors
