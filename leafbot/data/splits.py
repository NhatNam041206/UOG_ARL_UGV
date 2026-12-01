"""Leakage-free group splits by plant, session, and dedup group (P2.5)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leafbot.data._io import (
    atomic_write_text,
    sha256_file,
    verify_sha256sums,
    write_sha256sums,
)
from leafbot.data.manifest import ManifestRow, load_manifest


class SplitLeakageError(ValueError):
    """Raised when an image, plant_id, or dedup_group appears in more than one split."""


@dataclass(frozen=True)
class SplitResult:
    """Computed dataset splits and written split artifacts."""

    train: list[str]
    val: list[str]
    test: list[str]
    negatives: list[str]
    seed: int
    ratios: tuple[float, float, float]
    out_dir: Path | None = None
    split_files: dict[str, Path] | None = None
    sha256sums: Path | None = None
    file_hashes: dict[str, str] | None = None


def _resolve_dedup_group(
    row: ManifestRow,
    dedup_groups: Mapping[str, str] | None,
) -> str | None:
    if row.dedup_group:
        return row.dedup_group
    if dedup_groups is not None:
        if row.image in dedup_groups:
            return dedup_groups[row.image]
        name = Path(row.image).name
        if name in dedup_groups:
            return dedup_groups[name]
    return None


def check_split_leakage(
    splits: Mapping[str, Sequence[str]],
    manifest_rows: Sequence[ManifestRow],
    *,
    dedup_groups: Mapping[str, str] | None = None,
) -> list[str]:
    """Return all leakage violations across splits (`train`, `val`, `test`, `negatives`).

    Checks:
    1. No `image` appears in more than one split.
    2. No `plant_id` appears in more than one positive split (`train`/`val`/`test`).
    3. No `dedup_group` appears in more than one split.
    """
    violations: list[str] = []
    row_by_image = {row.image: row for row in manifest_rows}

    image_splits: dict[str, set[str]] = defaultdict(set)
    plant_splits: dict[str, set[str]] = defaultdict(set)
    dedup_splits: dict[str, set[str]] = defaultdict(set)

    for split_name, images in splits.items():
        for raw_img in images:
            img = Path(raw_img).as_posix()
            image_splits[img].add(split_name)
            row = row_by_image.get(img)
            if row is None:
                continue
            if split_name in {"train", "val", "test"} and not row.is_negative:
                plant_splits[row.plant_id].add(split_name)
            dgrp = _resolve_dedup_group(row, dedup_groups)
            if dgrp:
                dedup_splits[dgrp].add(split_name)

    for img, seen in sorted(image_splits.items()):
        if len(seen) > 1:
            violations.append(f"Image leakage: {img!r} appears in splits {sorted(seen)}")
    for plant, seen in sorted(plant_splits.items()):
        if len(seen) > 1:
            violations.append(f"Plant leakage: plant_id={plant!r} appears in splits {sorted(seen)}")
    for dgrp, seen in sorted(dedup_splits.items()):
        if len(seen) > 1:
            violations.append(
                f"Dedup-group leakage: dedup_group={dgrp!r} appears in splits {sorted(seen)}"
            )
    return violations


def assert_no_split_leakage(
    splits: Mapping[str, Sequence[str]],
    manifest_rows: Sequence[ManifestRow],
    *,
    dedup_groups: Mapping[str, str] | None = None,
) -> None:
    """Raise `SplitLeakageError` if any leakage violation exists."""
    violations = check_split_leakage(splits, manifest_rows, dedup_groups=dedup_groups)
    if violations:
        raise SplitLeakageError("Split leakage detected:\n- " + "\n- ".join(violations))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass
class _AtomicUnit:
    unit_id: int
    rows: list[ManifestRow]
    sessions: frozenset[str]

    @property
    def size(self) -> int:
        return len(self.rows)


def _build_atomic_units(
    pos_rows: list[ManifestRow],
    dedup_groups: Mapping[str, str] | None,
) -> list[_AtomicUnit]:
    """Group rows sharing a `plant_id` or `dedup_group` into unbreakable atomic units."""
    uf = _UnionFind(len(pos_rows))
    first_by_plant: dict[str, int] = {}
    first_by_dedup: dict[str, int] = {}

    for idx, row in enumerate(pos_rows):
        if row.plant_id in first_by_plant:
            uf.union(first_by_plant[row.plant_id], idx)
        else:
            first_by_plant[row.plant_id] = idx

        dgrp = _resolve_dedup_group(row, dedup_groups)
        if dgrp:
            if dgrp in first_by_dedup:
                uf.union(first_by_dedup[dgrp], idx)
            else:
                first_by_dedup[dgrp] = idx

    grouped: dict[int, list[ManifestRow]] = defaultdict(list)
    for idx, row in enumerate(pos_rows):
        grouped[uf.find(idx)].append(row)

    units: list[_AtomicUnit] = []
    for uid, (_, members) in enumerate(sorted(grouped.items())):
        sessions = frozenset(m.session_id for m in members)
        units.append(_AtomicUnit(unit_id=uid, rows=members, sessions=sessions))
    return units


def make_splits(
    manifest_rows: Sequence[ManifestRow],
    *,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 42,
    dedup_groups: Mapping[str, str] | None = None,
    out_dir: str | Path | None = None,
) -> SplitResult:
    """Create deterministic 70/10/20 group splits by plant, session, and dedup group.

    Guarantees:
    - No `plant_id` ever appears in more than one split.
    - No `dedup_group` ever appears in more than one split.
    - When >= 3 distinct sessions exist without cross-session plant ties, holds out at least
      one whole session for `test` so test includes unseen session(s).
    - Negative rows (`is_negative=True`) go exclusively into `negatives`.
    """
    r_train, r_val, r_test = ratios
    if min(r_train, r_val, r_test) < 0.0 or abs((r_train + r_val + r_test) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be non-negative and sum to 1.0, got {ratios}")

    pos_rows = [row for row in manifest_rows if not row.is_negative]
    neg_rows = sorted({row.image for row in manifest_rows if row.is_negative})

    units = _build_atomic_units(pos_rows, dedup_groups)
    total_pos = len(pos_rows)
    targets = {
        "train": total_pos * r_train,
        "val": total_pos * r_val,
        "test": total_pos * r_test,
    }
    assigned: dict[str, list[ManifestRow]] = {"train": [], "val": [], "test": []}
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    rng = random.Random(seed)

    # Group atomic units into session-level super-clusters when sessions are clean.
    # If a plant spans sessions, its atomic unit stays intact.
    session_buckets: dict[str, list[_AtomicUnit]] = defaultdict(list)
    for unit in units:
        primary_session = sorted(unit.sessions)[0]
        session_buckets[primary_session].append(unit)

    remaining_units: list[_AtomicUnit] = []
    if len(session_buckets) >= 3 and r_test > 0.0:
        # Pick one whole session closest to test target (seeded tie-break) as held-out test session
        session_items = sorted(session_buckets.items(), key=lambda kv: kv[0])
        rng.shuffle(session_items)
        # Prefer a session whose units do not span into other sessions and fits reasonably
        pure_sessions = [
            (sess, ulist)
            for sess, ulist in session_items
            if all(len(u.sessions) == 1 for u in ulist)
        ]
        candidates = pure_sessions if pure_sessions else session_items
        # Choose session with size closest to target test count (but not taking all data)
        best_sess, best_units = min(
            candidates,
            key=lambda kv: (
                abs(sum(u.size for u in kv[1]) - targets["test"]),
                sum(u.size for u in kv[1]),
            ),
        )
        best_size = sum(u.size for u in best_units)
        if best_size < total_pos and (len(units) - len(best_units)) >= 2:
            for u in best_units:
                assigned["test"].extend(u.rows)
                counts["test"] += u.size
            for sess, ulist in session_items:
                if sess != best_sess:
                    remaining_units.extend(ulist)
        else:
            remaining_units = list(units)
    else:
        remaining_units = list(units)

    # Assign remaining atomic units (seeded shuffle, largest-first within ties)
    rng.shuffle(remaining_units)
    remaining_units.sort(key=lambda u: u.size, reverse=True)

    split_order = ("test", "val", "train")
    for unit in remaining_units:
        # Score each split by normalized remaining deficit: (target - current) / max(target, 1)
        def _deficit_score(split_name: str) -> tuple[float, float]:
            tgt = targets[split_name]
            if tgt <= 0.0:
                return (-1e9, -1e9)
            # Prioritize empty splits when target > 0 and we still have units
            empty_bonus = 1.0 if counts[split_name] == 0 else 0.0
            rel_deficit = (tgt - counts[split_name]) / max(tgt, 1.0)
            return (empty_bonus if rel_deficit > 0 else 0.0, rel_deficit)

        chosen = max(split_order, key=_deficit_score)
        assigned[chosen].extend(unit.rows)
        counts[chosen] += unit.size

    train_imgs = sorted(r.image for r in assigned["train"])
    val_imgs = sorted(r.image for r in assigned["val"])
    test_imgs = sorted(r.image for r in assigned["test"])

    split_map = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs,
        "negatives": neg_rows,
    }
    assert_no_split_leakage(split_map, manifest_rows, dedup_groups=dedup_groups)

    written_files: dict[str, Path] | None = None
    sums_path: Path | None = None
    file_hashes: dict[str, str] | None = None
    resolved_out: Path | None = None

    if out_dir is not None:
        resolved_out = Path(out_dir)
        resolved_out.mkdir(parents=True, exist_ok=True)
        written_files = {}
        file_hashes = {}
        for name in ("train", "val", "test", "negatives"):
            items = split_map[name]
            if name == "negatives" and not items:
                continue
            target_file = resolved_out / f"{name}.txt"
            content = "\n".join(items) + ("\n" if items else "")
            atomic_write_text(target_file, content)
            written_files[name] = target_file
            file_hashes[f"{name}.txt"] = sha256_file(target_file)

        sums_path = write_sha256sums(
            list(written_files.values()),
            resolved_out / "SHA256SUMS",
            base_dir=resolved_out,
        )
        summary = {
            "seed": seed,
            "ratios": list(ratios),
            "counts": {k: len(v) for k, v in split_map.items()},
            "sha256": file_hashes,
        }
        atomic_write_text(resolved_out / "split_summary.json", json.dumps(summary, indent=2) + "\n")

    return SplitResult(
        train=train_imgs,
        val=val_imgs,
        test=test_imgs,
        negatives=neg_rows,
        seed=seed,
        ratios=ratios,
        out_dir=resolved_out,
        split_files=written_files,
        sha256sums=sums_path,
        file_hashes=file_hashes,
    )


def load_splits_dir(splits_dir: str | Path) -> dict[str, list[str]]:
    """Read `train.txt`, `val.txt`, `test.txt`, and optional `negatives.txt` from `splits_dir`."""
    root = Path(splits_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Splits directory not found: {root}")
    loaded: dict[str, list[str]] = {}
    for name in ("train", "val", "test", "negatives"):
        path = root / f"{name}.txt"
        if path.is_file():
            loaded[name] = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    return loaded


def verify_splits_dir(
    splits_dir: str | Path,
    manifest_path: str | Path,
    *,
    dedup_groups: Mapping[str, str] | None = None,
) -> tuple[bool, list[str]]:
    """Verify both `SHA256SUMS` integrity and zero plant/dedup/image leakage for `splits_dir`."""
    root = Path(splits_dir)
    errors: list[str] = []
    sums_path = root / "SHA256SUMS"
    if sums_path.is_file():
        ok_hashes, hash_errors = verify_sha256sums(sums_path, base_dir=root)
        if not ok_hashes:
            errors.extend(hash_errors)
    else:
        errors.append(f"Missing SHA256SUMS in {root}")

    rows = load_manifest(manifest_path)
    splits = load_splits_dir(root)
    errors.extend(check_split_leakage(splits, rows, dedup_groups=dedup_groups))
    return (len(errors) == 0), errors


def filter_coco_by_images(
    coco: dict[str, Any],
    allowed_images: Sequence[str],
) -> dict[str, Any]:
    """Return a subset canonical COCO dict containing only images in `allowed_images`."""
    allowed_set = {Path(name).as_posix() for name in allowed_images}
    allowed_basenames = {Path(name).name for name in allowed_images}

    kept_images = [
        dict(img)
        for img in coco.get("images", [])
        if Path(str(img["file_name"])).as_posix() in allowed_set
        or Path(str(img["file_name"])).name in allowed_basenames
    ]
    kept_ids = {int(img["id"]) for img in kept_images}
    kept_anns = [
        dict(ann) for ann in coco.get("annotations", []) if int(ann["image_id"]) in kept_ids
    ]
    return {
        "info": dict(coco.get("info") or {}),
        "images": kept_images,
        "annotations": kept_anns,
        "categories": [dict(cat) for cat in coco.get("categories", [])],
    }
