"""Shared file-safety helpers for the Web Lab (profiles, clips, negatives).

Every id and file name that reaches the disk passes through this module. Ids are restricted to
a small slug alphabet and every resolved path must stay inside the Lab root, so a request can
never read or write outside `lab_root` (handoff section 4, AC-LAB-09).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
NAME_MAX_LEN = 80
NOTES_MAX_LEN = 2000
TAG_MAX_COUNT = 16
TAG_MAX_LEN = 32
TRASH_DIR_NAME = ".trash"


class LabError(Exception):
    """An error with the HTTP status the API should return."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")


def validate_id(value: object) -> str:
    """Return `value` if it is a safe slug id, else raise a 400 `LabError`."""
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise LabError(400, "Invalid id: use 1-64 lowercase letters, digits, '-' or '_'.")
    return value


def slugify(name: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48].strip("-")
    return slug or fallback


def unique_id(base: str, exists: Callable[[str], bool]) -> str:
    """Return `base` or `base-2`, `base-3`, ... whichever is not taken."""
    candidate = base
    n = 2
    while exists(candidate):
        candidate = f"{base}-{n}"
        n += 1
    return candidate


def validate_name(value: object, *, field: str = "name") -> str:
    if not isinstance(value, str):
        raise LabError(422, f"{field} must be a string.")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > NAME_MAX_LEN:
        raise LabError(422, f"{field} must be 1-{NAME_MAX_LEN} characters.")
    if any(ord(ch) < 32 for ch in cleaned):
        raise LabError(422, f"{field} must not contain control characters.")
    return cleaned


def validate_notes(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > NOTES_MAX_LEN:
        raise LabError(422, f"notes must be text of at most {NOTES_MAX_LEN} characters.")
    return value


def validate_tags(value: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > TAG_MAX_COUNT:
        raise LabError(422, f"tags must be a list of at most {TAG_MAX_COUNT} items.")
    tags: list[str] = []
    for tag in value:
        if not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > TAG_MAX_LEN:
            raise LabError(422, f"each tag must be 1-{TAG_MAX_LEN} characters.")
        cleaned = tag.strip()
        if cleaned not in tags:
            tags.append(cleaned)
    return tags


def sanitize_filename(raw: str | None, fallback: str = "upload") -> str:
    """Keep only the base name with a conservative character set."""
    base = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")[:120]
    return cleaned or fallback


def safe_child(root: Path, *parts: str) -> Path:
    """Join `parts` under `root` and refuse any result that escapes `root`."""
    root_resolved = root.resolve()
    target = root_resolved.joinpath(*parts).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise LabError(400, "Path escapes the Lab storage root.")
    return target


def dir_usage_bytes(root: Path) -> int:
    """Total size in bytes of every regular file under `root` (0 when it does not exist)."""
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total
