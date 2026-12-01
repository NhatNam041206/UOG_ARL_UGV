"""Per-epoch atomic checkpoint syncing to Drive and corrupted-checkpoint fallback (P4.3)."""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Callable
from pathlib import Path

from leafbot.storage import ArtifactStore, atomic_copy, atomic_write_text
from leafbot.train.run_state import RunStateStore

logger = logging.getLogger(__name__)

_SNAPSHOT_RE = re.compile(r"^epoch_(\d+)\.pt$")


def is_valid_torch_checkpoint(path: Path) -> bool:
    """Return True if `path` exists, is non-empty, and loads cleanly via `torch.load`."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        import torch

        obj = torch.load(str(path), map_location="cpu", weights_only=False)
        return obj is not None
    except Exception:
        return False


def deduplicate_results_csv(csv_path: str | Path) -> int:
    """Ensure `results.csv` has strictly unique, ordered epoch rows; return row count."""
    path = Path(csv_path)
    if not path.is_file():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) <= 1:
        return 0

    reader = csv.reader(lines)
    raw_header = next(reader)
    header = [col.strip() for col in raw_header]
    epoch_idx = 0
    for idx, col in enumerate(header):
        if col.lower() == "epoch":
            epoch_idx = idx
            break

    by_epoch: dict[int, list[str]] = {}
    order: list[int] = []
    for row in reader:
        if not row or len(row) <= epoch_idx:
            continue
        cleaned = [cell.strip() for cell in row]
        try:
            ep = int(float(cleaned[epoch_idx]))
        except ValueError:
            continue
        if ep not in by_epoch:
            order.append(ep)
        by_epoch[ep] = cleaned

    ordered_epochs = sorted(order)
    out_lines = [",".join(header)]
    for ep in ordered_epochs:
        out_lines.append(",".join(by_epoch[ep]))
    atomic_write_text(path, "\n".join(out_lines) + "\n")
    return len(ordered_epochs)


class CheckpointSyncer:
    """Syncs `last.pt`, `best.pt`, `results.csv`, `status.json`, and periodic `epoch_NNN.pt`."""

    def __init__(
        self,
        store: ArtifactStore,
        run_id: str,
        state_store: RunStateStore,
        *,
        snapshot_every: int = 10,
        keep_snapshots: int = 3,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.state_store = state_store
        self.snapshot_every = int(snapshot_every)
        self.keep_snapshots = int(keep_snapshots)
        self.run_dir = store.train_run_dir(run_id)
        self.ckpt_dir = store.train_checkpoints_dir(run_id)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    @property
    def last_pt(self) -> Path:
        return self.ckpt_dir / "last.pt"

    @property
    def best_pt(self) -> Path:
        return self.ckpt_dir / "best.pt"

    @property
    def results_csv(self) -> Path:
        return self.run_dir / "results.csv"

    def list_snapshots(self) -> list[tuple[int, Path]]:
        """Return `(epoch_num, path)` for all `epoch_<NNN>.pt` snapshots sorted ascending."""
        if not self.ckpt_dir.is_dir():
            return []
        found: list[tuple[int, Path]] = []
        for p in self.ckpt_dir.iterdir():
            m = _SNAPSHOT_RE.match(p.name)
            if m and p.is_file():
                found.append((int(m.group(1)), p))
        found.sort(key=lambda item: item[0])
        return found

    def _prune_snapshots(self) -> None:
        if self.keep_snapshots <= 0:
            return
        snaps = self.list_snapshots()
        excess = len(snaps) - self.keep_snapshots
        for _, old_path in snaps[: max(0, excess)]:
            try:
                old_path.unlink()
            except OSError:
                pass

    def sync_epoch(
        self,
        epoch: int,
        *,
        local_last: Path | None = None,
        local_best: Path | None = None,
        local_results_csv: Path | None = None,
        best_val_map50: float | None = None,
        minutes_per_epoch: float | None = None,
    ) -> None:
        """Atomically copy end-of-epoch checkpoints, CSV, and `status.json` to `ArtifactStore`."""
        if local_last is not None and local_last.is_file():
            atomic_copy(local_last, self.last_pt)
            if self.snapshot_every > 0 and epoch > 0 and epoch % self.snapshot_every == 0:
                snap_path = self.ckpt_dir / f"epoch_{epoch:03d}.pt"
                atomic_copy(local_last, snap_path)
                self._prune_snapshots()

        if local_best is not None and local_best.is_file():
            atomic_copy(local_best, self.best_pt)

        if local_results_csv is not None and local_results_csv.is_file():
            atomic_copy(local_results_csv, self.results_csv)
            deduplicate_results_csv(self.results_csv)

        self.state_store.transition(
            "running",
            epoch=epoch,
            best_val_map50=best_val_map50,
            minutes_per_epoch=minutes_per_epoch,
        )

    def find_resumable_checkpoint(
        self,
        *,
        validator: Callable[[Path], bool] | None = None,
    ) -> tuple[Path | None, str]:
        """Return `(checkpoint_path, reason)` preferring `last.pt` and falling back to snapshots.

        If `last.pt` is corrupted, logs a warning and falls back to the newest valid
        `epoch_<NNN>.pt` snapshot.
        """
        check_fn = validator or is_valid_torch_checkpoint
        if self.last_pt.is_file():
            if check_fn(self.last_pt):
                return self.last_pt, "last.pt"
            logger.warning(
                "Corrupted checkpoint detected at %s for run '%s'; scanning epoch snapshots.",
                self.last_pt,
                self.run_id,
            )

        for epoch_num, snap_path in reversed(self.list_snapshots()):
            if check_fn(snap_path):
                logger.warning(
                    "Falling back to snapshot %s (epoch %d) for run '%s'.",
                    snap_path.name,
                    epoch_num,
                    self.run_id,
                )
                return snap_path, f"fallback:{snap_path.name}"

        return None, "none"
