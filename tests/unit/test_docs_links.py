"""Verify that relative Markdown links in user-facing docs resolve to existing files."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[2]

# Matches inline markdown links/images: [text](target) or ![alt](target)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_SKIP_SCHEMES = ("http://", "https://", "mailto:", "file://", "tel:", "data:")


def _doc_files() -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "CHANGELOG.md"):
        p = REPO_ROOT / name
        if p.is_file():
            files.append(p)
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(docs_dir.glob("*.md")))
    device_dir = REPO_ROOT / "device_test"
    if device_dir.is_dir():
        files.extend(sorted(device_dir.glob("*.md")))
    return files


def _extract_relative_targets(md_path: Path) -> list[tuple[int, str]]:
    """Return (line_number, raw_target) for relative Markdown links outside fenced code blocks."""
    results: list[tuple[int, str]] = []
    in_fence = False
    for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in _MD_LINK_RE.finditer(line):
            raw = match.group(1).strip()
            if not raw:
                continue
            # Strip optional angle brackets <path> and optional title "title"
            if raw.startswith("<") and ">" in raw:
                target = raw[1 : raw.index(">")].strip()
            else:
                target = raw.split()[0].strip()
            if not target or target.startswith("#"):
                continue
            if target.lower().startswith(_SKIP_SCHEMES):
                continue
            results.append((lineno, target))
    return results


def test_relative_markdown_links_resolve() -> None:
    docs = _doc_files()
    assert docs, "Expected user-facing Markdown docs to exist"

    broken: list[str] = []
    for md_path in docs:
        rel_doc = md_path.relative_to(REPO_ROOT).as_posix()
        for lineno, raw_target in _extract_relative_targets(md_path):
            path_part = unquote(raw_target.split("#", 1)[0].split("?", 1)[0])
            if not path_part:
                continue
            # Skip references into docs/superpowers (historical handoffs)
            resolved = (md_path.parent / path_part).resolve()
            try:
                rel_target = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
            except ValueError:
                broken.append(f"{rel_doc}:{lineno} -> {raw_target} (escapes repo root)")
                continue
            if rel_target == "docs/superpowers" or rel_target.startswith("docs/superpowers/"):
                continue
            if not resolved.exists():
                broken.append(f"{rel_doc}:{lineno} -> {raw_target} (missing: {rel_target})")

    assert not broken, "Broken relative Markdown links found:\n" + "\n".join(broken)
