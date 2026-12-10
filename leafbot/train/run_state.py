"""Run identity, status.json state machine, and heartbeat tracking (P4.2)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from leafbot.core.config import StrictConfig
from leafbot.storage import atomic_write_json, read_json_tolerant

logger = logging.getLogger(__name__)

RunStatus = Literal["pending", "running", "interrupted", "done", "failed"]

STALE_HEARTBEAT_SECONDS: float = 30.0 * 60.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS: float = 120.0

VALID_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    "pending": frozenset({"pending", "running", "failed"}),
    "running": frozenset({"running", "interrupted", "done", "failed"}),
    "interrupted": frozenset({"interrupted", "running", "done", "failed"}),
    "failed": frozenset({"failed", "running", "pending"}),
    "done": frozenset({"done"}),
}


class TrainRunConfig(StrictConfig):
    """Strict configuration for a single resumable training run."""

    family: str = "ultralytics"
    model: str = "yolo26n"
    size: str = "n"
    imgsz: int = 640
    epochs: int = 50
    batch: int | Literal["auto"] = "auto"
    seed: int = 42
    dataset_version: str = "synthetic"
    data_yaml: str = ""
    preprocess: str = "none"
    flip: Literal["F0", "F1", "F2", "F3"] = "F1"
    pretrained: str | None = None
    device: str | None = None
    workers: int = 0
    snapshot_every: int = 10
    keep_snapshots: int = 3
    tier: int = 1
    extra_args: dict[str, Any] = Field(default_factory=dict)


def compute_run_id(cfg: TrainRunConfig, *, hash_length: int = 12) -> str:
    """Derive a deterministic `run_id` from the resolved experiment config.

    Excludes machine-local paths (`data_yaml`, `device`, `workers`) so re-starting the
    same logical experiment on a new Colab VM always resolves to the same `run_id`.
    """
    identity = {
        "family": cfg.family,
        "model": cfg.model,
        "size": cfg.size,
        "imgsz": cfg.imgsz,
        "epochs": cfg.epochs,
        "preprocess": cfg.preprocess,
        "flip": cfg.flip,
        "dataset_version": cfg.dataset_version,
        "seed": cfg.seed,
        "extra_args": cfg.extra_args,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    short_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:hash_length]
    safe_model = cfg.model.replace("/", "_").replace(" ", "_")
    return f"{safe_model}_{short_hash}"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class RunState(BaseModel):
    """Serializable state persisted in `<run_dir>/status.json`."""

    run_id: str
    status: RunStatus = "pending"
    epoch: int = 0
    total_epochs: int = 0
    best_val_map50: float | None = None
    minutes_per_epoch: float | None = None
    heartbeat_utc: str | None = None
    updated_utc: str = Field(default_factory=lambda: _utc_now().isoformat())
    error: str | None = None
    stop_reason: str | None = None


class RunStateStore:
    """Reads, validates transitions, and atomically writes `status.json` for one run."""

    def __init__(self, run_dir: str | Path, run_id: str, total_epochs: int = 0) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.total_epochs = total_epochs
        self.status_path = self.run_dir / "status.json"
        self._lock = threading.Lock()

    def read(
        self,
        *,
        now: datetime | None = None,
        stale_after_s: float = STALE_HEARTBEAT_SECONDS,
    ) -> RunState:
        """Read `status.json`, treating a `running` run with a stale heartbeat as `interrupted`."""
        with self._lock:
            if not self.status_path.is_file():
                return RunState(
                    run_id=self.run_id,
                    status="pending",
                    epoch=0,
                    total_epochs=self.total_epochs,
                )
            data = read_json_tolerant(self.status_path)
            if data is None:
                logger.warning(
                    "Partial or unreadable status.json at %s; treating as pending.",
                    self.status_path,
                )
                return RunState(
                    run_id=self.run_id,
                    status="pending",
                    epoch=0,
                    total_epochs=self.total_epochs,
                )
            try:
                state = RunState.model_validate(data)
            except Exception as exc:
                logger.warning(
                    "Invalid status.json payload at %s (%s); treating as pending.",
                    self.status_path,
                    exc,
                )
                return RunState(
                    run_id=self.run_id,
                    status="pending",
                    epoch=0,
                    total_epochs=self.total_epochs,
                )

        if state.status == "running":
            ref_time = now if now is not None else _utc_now()
            hb = _parse_iso_utc(state.heartbeat_utc) or _parse_iso_utc(state.updated_utc)
            if hb is not None and (ref_time - hb).total_seconds() > stale_after_s:
                state.status = "interrupted"
        return state

    def write(self, state: RunState) -> Path:
        """Atomically persist `state` to `status.json`."""
        with self._lock:
            return atomic_write_json(self.status_path, state.model_dump(mode="json"))

    def transition(
        self,
        new_status: RunStatus,
        *,
        epoch: int | None = None,
        total_epochs: int | None = None,
        best_val_map50: float | None = None,
        minutes_per_epoch: float | None = None,
        error: str | None = None,
        stop_reason: str | None = None,
        now: datetime | None = None,
    ) -> RunState:
        """Validate and persist a status transition with an updated heartbeat timestamp."""
        current = self.read(now=now)
        allowed = VALID_TRANSITIONS[current.status]
        if new_status not in allowed:
            raise ValueError(
                f"Invalid run status transition for '{self.run_id}': "
                f"{current.status!r} -> {new_status!r}"
            )

        ts = (now if now is not None else _utc_now()).isoformat()
        updated = current.model_copy(
            update={
                "status": new_status,
                "epoch": current.epoch if epoch is None else epoch,
                "total_epochs": (current.total_epochs if total_epochs is None else total_epochs),
                "best_val_map50": (
                    current.best_val_map50 if best_val_map50 is None else best_val_map50
                ),
                "minutes_per_epoch": (
                    current.minutes_per_epoch if minutes_per_epoch is None else minutes_per_epoch
                ),
                "heartbeat_utc": ts if new_status == "running" else current.heartbeat_utc,
                "updated_utc": ts,
                "error": error if new_status == "failed" else None,
                "stop_reason": stop_reason if new_status == "interrupted" else None,
            }
        )
        self.write(updated)
        return updated

    def touch_heartbeat(self, *, now: datetime | None = None) -> RunState:
        """Update `heartbeat_utc` for an active `running` run."""
        current = self.read(now=now)
        ts = (now if now is not None else _utc_now()).isoformat()
        updated = current.model_copy(update={"heartbeat_utc": ts, "updated_utc": ts})
        self.write(updated)
        return updated


class HeartbeatThread:
    """Background daemon thread updating `status.json` heartbeat every `interval_s` seconds."""

    def __init__(
        self,
        state_store: RunStateStore,
        *,
        interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        on_heartbeat: Callable[[], None] | None = None,
    ) -> None:
        self.state_store = state_store
        self.interval_s = float(interval_s)
        self.on_heartbeat = on_heartbeat
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the daemon heartbeat thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"leafbot-hb-{self.state_store.run_id}",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            try:
                self.state_store.touch_heartbeat()
            except Exception:
                pass
            if self.on_heartbeat is not None:
                try:
                    self.on_heartbeat()
                except Exception:
                    pass

    def stop(self) -> None:
        """Stop the heartbeat thread and join cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> HeartbeatThread:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
