"""Model registry (`registry/models.yaml`) and Drive-to-laptop sync utilities (P4.8)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from leafbot.storage import ArtifactStore, atomic_copy, atomic_write_text, sha256_file


class ModelEntry(BaseModel):
    """Single trained model entry stored in `registry/models.yaml`."""

    id: str
    family: str
    size: str
    imgsz: int
    run_id: str
    status: str = "done"
    weights_pt: str
    weights_onnx: str | None = None
    sha256: str
    onnx_sha256: str | None = None
    calibrator: str | None = None
    dataset_version: str
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    gpu_type: str = "cpu"
    train_time_s: float = 0.0
    license: str = "unknown"
    registered_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ModelRegistry:
    """Reads, updates, and atomically writes `registry/models.yaml`."""

    def __init__(self, registry_path: str | Path) -> None:
        self.path = Path(registry_path)

    def load_entries(self) -> list[ModelEntry]:
        """Load all registered `ModelEntry` records (empty list if file does not exist)."""
        if not self.path.is_file():
            return []
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        items = raw.get("models", []) if isinstance(raw, dict) else []
        return [ModelEntry.model_validate(item) for item in items]

    def save_entries(self, entries: list[ModelEntry]) -> Path:
        """Atomically persist `entries` to `registry/models.yaml`."""
        payload = {
            "version": 1,
            "updated_utc": datetime.now(UTC).isoformat(),
            "models": [entry.model_dump(mode="json") for entry in entries],
        }
        return atomic_write_text(self.path, yaml.safe_dump(payload, sort_keys=False))

    def register(self, entry: ModelEntry) -> ModelEntry:
        """Insert or update `entry` by `entry.id` and persist atomically."""
        entries = self.load_entries()
        by_id = {e.id: e for e in entries}
        by_id[entry.id] = entry
        ordered = [by_id[k] for k in sorted(by_id)]
        self.save_entries(ordered)
        return entry

    def get(self, model_id: str) -> ModelEntry:
        """Return the entry matching `model_id`, or raise KeyError."""
        for entry in self.load_entries():
            if entry.id == model_id:
                return entry
        raise KeyError(f"Model '{model_id}' not found in registry {self.path}")

    def list_models(self, *, only_done: bool = False) -> list[ModelEntry]:
        """Return registered models (optionally filtered to `status == 'done'`)."""
        entries = self.load_entries()
        if only_done:
            return [e for e in entries if e.status == "done"]
        return entries


def _resolve_under_root(root: Path, rel_or_abs: str) -> tuple[Path, str]:
    p = Path(rel_or_abs)
    if p.is_absolute():
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = f"weights/{p.name}"
        return p, rel
    return root / p, p.as_posix()


def sync_models(
    source_store: ArtifactStore,
    dest_root: str | Path,
    *,
    model_ids: list[str] | None = None,
) -> list[ModelEntry]:
    """Copy only `registry/models.yaml` and chosen model weights/ONNX/calibrators to `dest_root`."""
    src_reg = ModelRegistry(source_store.registry_path())
    all_entries = src_reg.list_models(only_done=False)
    if model_ids:
        wanted = set(model_ids)
        selected = [e for e in all_entries if e.id in wanted]
        missing = wanted - {e.id for e in selected}
        if missing:
            raise KeyError(f"Requested model_id(s) not found in registry: {sorted(missing)}")
    else:
        selected = list(all_entries)

    dest_store = ArtifactStore(dest_root)
    synced: list[ModelEntry] = []

    for entry in selected:
        src_pt, rel_pt = _resolve_under_root(source_store.root, entry.weights_pt)
        dest_pt = dest_store.root / rel_pt
        atomic_copy(src_pt, dest_pt)
        if entry.sha256 and entry.sha256 != "none":
            actual = sha256_file(dest_pt)
            if actual != entry.sha256:
                raise ValueError(
                    f"SHA-256 mismatch syncing {entry.id} weights: "
                    f"expected {entry.sha256}, got {actual}"
                )

        rel_onnx: str | None = None
        if entry.weights_onnx:
            src_onnx, rel_onnx = _resolve_under_root(source_store.root, entry.weights_onnx)
            if src_onnx.is_file():
                dest_onnx = dest_store.root / rel_onnx
                atomic_copy(src_onnx, dest_onnx)
                if entry.onnx_sha256:
                    actual_onnx = sha256_file(dest_onnx)
                    if actual_onnx != entry.onnx_sha256:
                        raise ValueError(f"SHA-256 mismatch syncing {entry.id} ONNX.")

        rel_calib: str | None = None
        if entry.calibrator:
            src_cal, rel_calib = _resolve_under_root(source_store.root, entry.calibrator)
            if src_cal.is_file():
                atomic_copy(src_cal, dest_store.root / rel_calib)

        synced.append(
            entry.model_copy(
                update={
                    "weights_pt": rel_pt,
                    "weights_onnx": rel_onnx,
                    "calibrator": rel_calib,
                }
            )
        )

    dest_reg = ModelRegistry(dest_store.registry_path())
    dest_reg.save_entries(synced)
    return synced
