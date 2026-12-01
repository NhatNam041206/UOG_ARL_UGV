"""Write and verify `freeze.yaml`, the P9.1 record that pins everything the final test depends on.

The file records the dataset version and split file hashes, the weights and calibrator hashes,
the thresholds, the resolved pipeline config (with its config hash), library versions, hardware,
and the git state. A `freeze_hash` over the content detects any edit. The boss's approval is a
separate file, `freeze.approved`, which this code never creates.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from leafbot.confidence.calibrate import load_calibrator
from leafbot.core.config import PipelineConfig, config_hash
from leafbot.eval.run_record import collect_hardware_info, collect_library_versions
from leafbot.storage import atomic_write_text, sha256_file

SCHEMA_VERSION = 1
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test", "negatives")
NO_WEIGHTS = "none"
REPO_ROOT = Path(__file__).resolve().parents[2]


class FreezeRefused(RuntimeError):
    """A freeze cannot be written (dirty tree, missing input, or the file already exists)."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class FreezeReport:
    path: Path
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def mismatches(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.ok]


def git_state(repo_root: Path = REPO_ROOT) -> tuple[str, bool, str]:
    """Return (HEAD sha, dirty flag, porcelain status). Untracked files count as dirty."""
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        ).decode("utf-8")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FreezeRefused(f"Freeze needs a git repository at {repo_root}: {exc}") from exc
    return sha, bool(status.strip()), status


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_freeze_hash(doc: dict[str, Any]) -> str:
    """SHA-256 of the freeze content, excluding the hash fields themselves."""
    body = {k: v for k, v in doc.items() if k not in {"freeze_hash", "freeze_id"}}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _file_entry(path: Path, label: str) -> dict[str, str]:
    if not path.is_file():
        raise FreezeRefused(f"{label} not found: {path}")
    return {"path": str(path), "sha256": sha256_file(path)}


def _dir_or_refuse(path: Path, label: str) -> str:
    if not path.is_dir():
        raise FreezeRefused(f"{label} directory not found: {path}")
    return str(path)


def build_freeze_doc(
    cfg: PipelineConfig,
    *,
    dataset_version: str,
    splits_dir: Path,
    coco_test: Path,
    images_root: Path,
    negatives_dir: Path,
    manifest: Path | None = None,
    synthetic: bool = False,
    allow_dirty: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build the freeze document (in memory). Refuses a dirty tree unless `allow_dirty`."""
    sha, dirty, status = git_state(repo_root)
    if dirty and not allow_dirty:
        listed = "; ".join(line.strip() for line in status.splitlines()[:5])
        raise FreezeRefused(
            "Refusing to freeze a dirty git tree (commit first, or pass --allow-dirty to record "
            f"it). Changed: {listed}"
        )

    splits = {
        name: _file_entry(splits_dir / f"{name}.txt", f"split {name}") for name in SPLIT_NAMES
    }
    weights_path = getattr(cfg.detector, "weights", None)
    if weights_path:
        weights: dict[str, Any] = {
            "path": str(weights_path),
            **_file_entry(Path(str(weights_path)), "weights"),
        }
    else:
        weights = {"path": None, "sha256": NO_WEIGHTS}

    calibrator: dict[str, str] | None = None
    reject_threshold: float | None = None
    reject_target_met: bool | None = None
    if cfg.confidence.calibrator:
        calibrator = _file_entry(Path(cfg.confidence.calibrator), "calibrator")
        meta = dict(getattr(load_calibrator(calibrator["path"]), "meta", {}) or {})
        if "selected_threshold" in meta:
            reject_threshold = float(meta["selected_threshold"])
        if "reject_target_met" in meta:
            reject_target_met = bool(meta["reject_target_met"])

    doc: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "synthetic": bool(synthetic),
        "dataset": {
            "version": dataset_version,
            "splits": splits,
            "coco_test": _file_entry(coco_test, "test COCO ground truth"),
            "manifest": _file_entry(manifest, "manifest") if manifest is not None else None,
            "images_root": _dir_or_refuse(images_root, "images root"),
            "negatives_dir": _dir_or_refuse(negatives_dir, "negatives"),
        },
        "weights": weights,
        "calibrator": calibrator,
        "thresholds": {
            "accept_threshold": float(cfg.confidence.accept_threshold),
            "reject_threshold": reject_threshold,
            "reject_target_met": reject_target_met,
        },
        "pipeline": {
            "config": cfg.model_dump(mode="json"),
            "config_hash": config_hash(cfg),
        },
        "library_versions": collect_library_versions(),
        "hardware": collect_hardware_info(),
        "git": {"sha": sha, "dirty": dirty, "allow_dirty": bool(allow_dirty)},
    }
    doc["freeze_hash"] = compute_freeze_hash(doc)
    doc["freeze_id"] = doc["freeze_hash"][:12]
    return doc


def write_freeze(doc: dict[str, Any], path: Path) -> Path:
    """Write `freeze.yaml`. Never overwrites: an existing freeze is part of the record."""
    target = Path(path)
    if target.exists():
        raise FreezeRefused(f"{target} already exists; choose a new --out (freezes are immutable).")
    text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    atomic_write_text(target, text)
    return target


def load_freeze(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FreezeRefused(f"{path} is not a freeze mapping.")
    return data


def verify_freeze(path: Path) -> FreezeReport:
    """Re-check every hash and cross-reference in `freeze.yaml`; report each mismatch."""
    target = Path(path)
    checks: list[CheckResult] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append(CheckResult(name, bool(ok), detail))

    try:
        doc = load_freeze(target)
    except (OSError, yaml.YAMLError, FreezeRefused) as exc:
        add("parse", False, f"cannot read freeze file: {exc}")
        return FreezeReport(target, tuple(checks))

    add("schema", doc.get("schema") == SCHEMA_VERSION, f"schema={doc.get('schema')}")
    stored = doc.get("freeze_hash")
    recomputed = compute_freeze_hash(doc)
    add("freeze_hash", stored == recomputed, f"stored={stored} recomputed={recomputed}")
    add(
        "freeze_id",
        doc.get("freeze_id") == str(recomputed)[:12],
        f"freeze_id={doc.get('freeze_id')}",
    )

    dataset = doc.get("dataset", {}) or {}
    for name, entry in (dataset.get("splits", {}) or {}).items():
        _check_file(add, f"split:{name}", entry)
    _check_file(add, "coco_test", dataset.get("coco_test"))
    if dataset.get("manifest") is not None:
        _check_file(add, "manifest", dataset.get("manifest"))
    for label in ("images_root", "negatives_dir"):
        d = Path(str(dataset.get(label, "")))
        add(label, d.is_dir(), f"{label}={d}")

    weights = doc.get("weights", {}) or {}
    if weights.get("sha256") == NO_WEIGHTS:
        add("weights", weights.get("path") is None, "no weights (classical detector)")
    else:
        _check_file(add, "weights", weights)
    if doc.get("calibrator") is not None:
        _check_file(add, "calibrator", doc.get("calibrator"))

    pipeline = doc.get("pipeline", {}) or {}
    try:
        cfg = PipelineConfig.model_validate(pipeline.get("config", {}))
        rehash = config_hash(cfg)
        add(
            "pipeline.config_hash",
            rehash == pipeline.get("config_hash"),
            f"recorded={pipeline.get('config_hash')} recomputed={rehash}",
        )
        accept = float((doc.get("thresholds") or {}).get("accept_threshold", -1.0))
        add(
            "thresholds.accept",
            abs(accept - float(cfg.confidence.accept_threshold)) < 1e-12,
            f"accept_threshold={accept}",
        )
    except (ValidationError, TypeError, ValueError) as exc:
        add("pipeline.config", False, f"config does not validate: {exc}")

    git = doc.get("git", {}) or {}
    add("git.dirty_recorded", True, f"sha={git.get('sha')} dirty={git.get('dirty')}")
    add("synthetic", True, f"synthetic={bool(doc.get('synthetic'))}")
    return FreezeReport(target, tuple(checks))


def _check_file(add: Any, name: str, entry: Any) -> None:
    if not isinstance(entry, dict) or "path" not in entry:
        add(name, False, "missing file entry")
        return
    p = Path(str(entry["path"]))
    if not p.is_file():
        add(name, False, f"file missing: {p}")
        return
    actual = sha256_file(p)
    add(name, actual == entry.get("sha256"), f"recorded={entry.get('sha256')} actual={actual}")
