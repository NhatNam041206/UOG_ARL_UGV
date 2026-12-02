"""File-name handling for archives extracted on Windows (stdlib only).

Two Windows-only problems appear in the real dataset archives:
1. Names with characters Windows does not allow (PlantDoc has names with '?', for example
   `image_%281%29.jpg?1438794239`). Python's zipfile silently replaces them with '_', which breaks
   the link between an annotation's `<filename>` and the file on disk.
2. Names that differ only by case (PlantDoc has 10 pairs such as `Blueberry-Leaf.jpg` and
   `blueberry-leaf.jpg`). NTFS is case-insensitive, so the second file would overwrite the first.

On Linux and macOS both problems do not exist and nothing here changes the extraction. On Windows,
`plan_extraction` gives every archive member a disk path: invalid characters become `%xx`, and
a case collision gets a `~2`, `~3`, ... suffix before the extension. Every member whose disk
path differs from its archive path is written to `_name_map.json` (archive path -> disk path,
relative to the extraction root). Converters call `resolve_reference`, which consults
that map first, so an annotation that names `blueberry-leaf.jpg` still reaches the right file.
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Iterable
from pathlib import Path

NAME_MAP_FILE = "_name_map.json"
_INVALID_WINDOWS_CHARS: dict[str, str] = {
    "?": "%3F",
    "<": "%3C",
    ">": "%3E",
    ":": "%3A",
    '"': "%22",
    "|": "%7C",
    "*": "%2A",
}


def windows_safe_part(part: str) -> str:
    """Replace the characters Windows rejects in one path component, and trailing dots or spaces."""
    out = "".join(_INVALID_WINDOWS_CHARS.get(ch, ch) for ch in part)
    if out.endswith((".", " ")):
        out = out[:-1] + ("%2E" if out.endswith(".") else "%20")
    return out


def windows_safe_relpath(relpath: str) -> str:
    """Apply `windows_safe_part` to every component of a POSIX relative path."""
    return "/".join(windows_safe_part(p) for p in relpath.split("/"))


def plan_extraction(members: Iterable[str], *, windows: bool) -> dict[str, str]:
    """Return {archive member path: disk relative path}. On non-Windows this is the identity."""
    members = [m for m in members if m and not m.endswith("/")]
    if not windows:
        return {m: m for m in members}
    plan: dict[str, str] = {}
    taken: set[str] = set()
    for member in members:
        disk = windows_safe_relpath(member)
        if disk.lower() in taken:
            head, slash, name = disk.rpartition("/")
            stem, dot, ext = name.rpartition(".")
            if not dot:
                stem, ext = name, ""
            n = 2
            while True:
                candidate = f"{stem}~{n}" + (f".{ext}" if ext else "")
                full = f"{head}{slash}{candidate}"
                if full.lower() not in taken:
                    disk = full
                    break
                n += 1
        taken.add(disk.lower())
        plan[member] = disk
    return plan


def name_map_from_plan(plan: dict[str, str]) -> dict[str, str]:
    """Only the members whose disk path differs from the archive path (the ones that need a map)."""
    return {member: disk for member, disk in plan.items() if member != disk}


def write_name_map(root: str | Path, mapping: dict[str, str]) -> Path | None:
    """Write `_name_map.json` under `root` if anything needs mapping. Returns the path or None."""
    if not mapping:
        return None
    path = Path(root) / NAME_MAP_FILE
    path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_name_map(root: str | Path) -> dict[str, str]:
    path = Path(root) / NAME_MAP_FILE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def resolve_reference(
    root: str | Path, search_dir: str | Path, reference: str, name_map: dict[str, str] | None = None
) -> Path | None:
    """Find the file an annotation refers to. `reference` may be a bare name or a relative path.

    Order: (1) the name map (archive path of the reference, relative to `root`), so colliding names
    resolve to the file that was really archived; (2) the file next to the annotation, by exact
    name; (3) the Windows-safe name next to the annotation; (4) anywhere under `root` by base name,
    preferring
    files in the same folder (deterministic: sorted order).
    """
    root_path = Path(root)
    base_dir = Path(search_dir)
    ref = reference.replace("\\", "/").strip()
    try:
        rel_dir = base_dir.resolve().relative_to(root_path.resolve()).as_posix()
    except ValueError:
        rel_dir = ""
    mapping = name_map if name_map is not None else load_name_map(root_path)

    key = posixpath.normpath(posixpath.join(rel_dir, ref)) if rel_dir else posixpath.normpath(ref)
    if key in mapping:
        mapped = root_path / mapping[key]
        if mapped.is_file():
            return mapped
    direct = base_dir / ref
    if direct.is_file():
        return direct
    safe = base_dir / windows_safe_relpath(ref)
    if safe.is_file():
        return safe
    basename = posixpath.basename(ref)
    candidates = sorted(p for p in root_path.rglob(basename) if p.is_file()) if basename else []
    if candidates:
        same_folder = [p for p in candidates if p.parent == base_dir]
        return (same_folder or candidates)[0]
    return None
