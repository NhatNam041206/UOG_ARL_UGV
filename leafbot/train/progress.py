"""Training progress tracker logic: run scanning, metrics, telemetry, rendering, notifications.

Reads training runs under `<artifact_root>/runs/train/*` without modifying any training
artifacts, computes per-run and sweep-queue ETAs, collects optional GPU and WSL host RAM
telemetry, writes atomic reports (`progress.json`, `progress.md`, `history.csv`,
`progress.html`, and optional `curves.png`), and emits deduplicated orchestrator notifications.
"""

from __future__ import annotations

import csv
import html
import io
import json
import logging
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from leafbot.storage import read_json_tolerant
from leafbot.train.drive_jobs import (
    normalize_cross_platform_path,
    read_control_signal,
)
from leafbot.train.queue import _deep_merge
from leafbot.train.run_state import STALE_HEARTBEAT_SECONDS, TrainRunConfig, compute_run_id

logger = logging.getLogger(__name__)

RunTrackerStatus = Literal["pending", "running", "interrupted", "done", "failed", "stale"]

HEARTBEAT_NOTIFY_EVERY_TICKS = 4
DEFAULT_HERDR_TIMEOUT_S = 15.0
DEFAULT_CMD_TIMEOUT_S = 5.0

HISTORY_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "run_id",
    "model",
    "imgsz",
    "status",
    "stale",
    "epoch",
    "epochs",
    "last_map50",
    "best_map50",
    "last_map50_95",
    "best_map50_95",
    "box_loss",
    "cls_loss",
    "sec_per_epoch",
    "sec_per_epoch_source",
    "eta_s",
    "heartbeat_age_s",
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "gpu_temp_c",
    "ram_available_mb",
)

_SVG_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#dc2626",
    "#9333ea",
    "#ea580c",
    "#0891b2",
    "#ca8a04",
    "#db2777",
)

CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class EpochMetric:
    """Per-epoch metrics extracted from a run's `results.csv`."""

    epoch: int
    time_s: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    box_loss: float | None = None
    cls_loss: float | None = None
    val_box_loss: float | None = None
    val_cls_loss: float | None = None


@dataclass(frozen=True)
class RunProgress:
    """Normalized progress snapshot for a single training run."""

    run_id: str
    model: str
    imgsz: int | None
    status: RunTrackerStatus
    raw_status: str
    epoch: int
    epochs: int
    last_map50: float | None = None
    best_map50: float | None = None
    last_map50_95: float | None = None
    best_map50_95: float | None = None
    box_loss: float | None = None
    cls_loss: float | None = None
    val_box_loss: float | None = None
    val_cls_loss: float | None = None
    sec_per_epoch: float | None = None
    sec_per_epoch_source: str | None = None
    eta_s: float | None = None
    heartbeat_utc: str | None = None
    heartbeat_age_s: float | None = None
    stale: bool = False
    error: str | None = None
    sweeps: tuple[str, ...] = ()
    history: tuple[EpochMetric, ...] = ()


@dataclass(frozen=True)
class GpuStats:
    """Snapshot of GPU telemetry from `nvidia-smi`."""

    name: str
    util_pct: float | None
    mem_used_mb: float | None
    mem_total_mb: float | None
    temp_c: float | None


@dataclass(frozen=True)
class RamStats:
    """Snapshot of WSL / host memory telemetry."""

    total_mb: float
    available_mb: float
    free_mb: float | None
    source: str


@dataclass(frozen=True)
class QueueSummary:
    """Aggregate status and ETA across expanded sweep runs."""

    sweep_names: tuple[str, ...] = ()
    sweep_run_ids: tuple[str, ...] = ()
    total_runs: int = 0
    done_runs: int = 0
    running_runs: int = 0
    failed_runs: int = 0
    stale_runs: int = 0
    pending_runs: int = 0
    interrupted_runs: int = 0
    queue_eta_s: float | None = None
    chain_done: bool = False


@dataclass(frozen=True)
class RunnerSnapshot:
    """Snapshot of `<artifact_root>/status/runner.json` written by the Colab Drive worker."""

    state: str
    current_job: str | None = None
    last_poll_utc: str | None = None
    poll_age_s: float | None = None
    gpu_name: str | None = None
    free_vram_mb: float | None = None
    total_vram_mb: float | None = None
    runner_id: str | None = None
    control_signal: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class DriveJobsSummary:
    """Counts of Drive job files under `<artifact_root>/jobs/*` and active control signal."""

    pending: int = 0
    running: int = 0
    done: int = 0
    failed: int = 0
    control_signal: str | None = None


@dataclass(frozen=True)
class ProgressSnapshot:
    """Complete point-in-time progress snapshot for one tracker tick."""

    timestamp_utc: str
    artifact_root: str
    runs: tuple[RunProgress, ...]
    queue: QueueSummary
    gpu: GpuStats | None = None
    ram: RamStats | None = None
    runner: RunnerSnapshot | None = None
    drive_jobs: DriveJobsSummary | None = None


@dataclass
class NotifierState:
    """Persisted state for orchestrator notifications to avoid duplicate alerts."""

    tick_count: int = 0
    ticks_since_progress_sent: int = 0
    last_fingerprint: str | None = None
    sent_events: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick_count": self.tick_count,
            "ticks_since_progress_sent": self.ticks_since_progress_sent,
            "last_fingerprint": self.last_fingerprint,
            "sent_events": dict(self.sent_events),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NotifierState:
        sent_raw = data.get("sent_events")
        sent = {str(k): str(v) for k, v in sent_raw.items()} if isinstance(sent_raw, dict) else {}
        return cls(
            tick_count=int(data.get("tick_count", 0) or 0),
            ticks_since_progress_sent=int(data.get("ticks_since_progress_sent", 0) or 0),
            last_fingerprint=(
                str(data["last_fingerprint"]) if data.get("last_fingerprint") is not None else None
            ),
            sent_events=sent,
        )


def _default_cmd_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def atomic_write_bytes_safe(dest: str | Path, data: bytes) -> Path:
    """Atomically write bytes via a sibling temp file and `os.replace`.

    Tolerates `OSError` from `os.fsync()` on network/UNC/9P mounts (e.g. `\\\\wsl$\\...`)
    while still guaranteeing temp-file write, flush, and atomic rename.
    """
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_path = dest_path.parent / f".{dest_path.name}.{token}.tmp"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest_path


def atomic_write_text_safe(dest: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to `dest`."""
    return atomic_write_bytes_safe(dest, text.encode(encoding))


def atomic_write_json_safe(dest: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON to `dest`."""
    return atomic_write_text_safe(dest, json.dumps(payload, indent=2, ensure_ascii=True) + "\n")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "inf", "-inf", "none", "null", "n/a", "[n/a]"}:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if parsed != parsed:  # NaN guard
        return None
    return parsed


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    if f is None:
        return None
    return int(round(f))


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = read_json_tolerant(path, retries=3, retry_delay_s=0.01)
    if data is None:
        logger.warning("Could not parse JSON %s (missing, empty, or partial sync)", path)
    return data


def read_runner_snapshot(artifact_root: str | Path, *, now: datetime) -> RunnerSnapshot | None:
    """Read `<artifact_root>/status/runner.json`, tolerating missing or partial sync files."""
    path = Path(artifact_root) / "status" / "runner.json"
    data = _read_json_safe(path)
    if data is None:
        return None
    last_poll = data.get("last_poll_utc")
    poll_dt = _parse_iso_utc(last_poll if isinstance(last_poll, str) else None)
    poll_age_s = (
        max(0.0, round((now - poll_dt).total_seconds(), 1)) if poll_dt is not None else None
    )
    return RunnerSnapshot(
        state=str(data.get("state") or "unknown"),
        current_job=str(data["current_job"]) if data.get("current_job") is not None else None,
        last_poll_utc=str(last_poll) if isinstance(last_poll, str) else None,
        poll_age_s=poll_age_s,
        gpu_name=str(data["gpu_name"]) if data.get("gpu_name") is not None else None,
        free_vram_mb=_safe_float(data.get("free_vram_mb")),
        total_vram_mb=_safe_float(data.get("total_vram_mb")),
        runner_id=str(data["runner_id"]) if data.get("runner_id") is not None else None,
        control_signal=(
            str(data["control_signal"]) if data.get("control_signal") is not None else None
        ),
        message=str(data["message"]) if data.get("message") is not None else None,
    )


def scan_drive_jobs(artifact_root: str | Path) -> DriveJobsSummary | None:
    """Summarize `<artifact_root>/jobs/{pending,running,done,failed}` and `control/{PAUSE,STOP}`."""
    root = Path(artifact_root)
    jobs_root = root / "jobs"
    ctrl_sig = read_control_signal(root)
    if not jobs_root.is_dir() and ctrl_sig is None:
        return None

    def _count(sub: str) -> int:
        folder = jobs_root / sub
        if not folder.is_dir():
            return 0
        try:
            return sum(
                1 for p in folder.glob("*.json") if p.is_file() and not p.name.startswith(".")
            )
        except OSError:
            return 0

    return DriveJobsSummary(
        pending=_count("pending"),
        running=_count("running"),
        done=_count("done"),
        failed=_count("failed"),
        control_signal=ctrl_sig,
    )


def _find_column(header_map: dict[str, int], candidates: tuple[str, ...]) -> int | None:
    for cand in candidates:
        idx = header_map.get(cand.lower())
        if idx is not None:
            return idx
    return None


def parse_results_csv(csv_path: str | Path) -> list[EpochMetric]:
    """Parse an Ultralytics/leafbot `results.csv`, tolerating padded headers and partial lines."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return []

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []

    try:
        reader = csv.reader(lines)
        header_raw = next(reader)
    except (csv.Error, StopIteration):
        return []

    headers = [col.strip() for col in header_raw]
    header_map = {name.lower(): idx for idx, name in enumerate(headers) if name}
    expected_cols = len(headers)

    epoch_idx = _find_column(header_map, ("epoch",))
    if epoch_idx is None:
        return []

    time_idx = _find_column(header_map, ("time", "elapsed_s", "epoch_time"))
    map50_idx = _find_column(
        header_map,
        ("metrics/map50(b)", "metrics/map50", "val/map50", "map50"),
    )
    map50_95_idx = _find_column(
        header_map,
        ("metrics/map50-95(b)", "metrics/map50-95", "val/map50-95", "map50_95", "map50-95"),
    )
    box_idx = _find_column(header_map, ("train/box_loss", "box_loss", "train/loss_box"))
    cls_idx = _find_column(header_map, ("train/cls_loss", "cls_loss", "train/loss_cls"))
    val_box_idx = _find_column(header_map, ("val/box_loss", "val/loss_box"))
    val_cls_idx = _find_column(header_map, ("val/cls_loss", "val/loss_cls"))

    by_epoch: dict[int, EpochMetric] = {}
    for row in reader:
        # Partial/truncated lines written mid-flush are silently skipped.
        if len(row) < expected_cols:
            continue
        epoch_val = _safe_int(row[epoch_idx])
        if epoch_val is None or epoch_val < 0:
            continue

        def _col(idx: int | None, r: list[str] = row) -> float | None:
            if idx is None or idx >= len(r):
                return None
            return _safe_float(r[idx])

        # Skip lines whose metric columns are all blank/corrupted when metric columns exist.
        map50_val = _col(map50_idx)
        map50_95_val = _col(map50_95_idx)
        box_val = _col(box_idx)
        cls_val = _col(cls_idx)
        val_box_val = _col(val_box_idx)
        val_cls_val = _col(val_cls_idx)
        time_val = _col(time_idx)

        has_any_metric = any(
            v is not None
            for v in (time_val, map50_val, map50_95_val, box_val, cls_val, val_box_val, val_cls_val)
        )
        if not has_any_metric and expected_cols > 1:
            continue

        by_epoch[epoch_val] = EpochMetric(
            epoch=epoch_val,
            time_s=time_val,
            map50=map50_val,
            map50_95=map50_95_val,
            box_loss=box_val,
            cls_loss=cls_val,
            val_box_loss=val_box_val,
            val_cls_loss=val_cls_val,
        )

    return [by_epoch[ep] for ep in sorted(by_epoch)]


def compute_sec_per_epoch(
    history: list[EpochMetric],
    *,
    status_minutes_per_epoch: float | None = None,
    run_start_utc: datetime | None = None,
    last_update_utc: datetime | None = None,
    completed_epochs: int = 0,
) -> tuple[float | None, str | None]:
    """Compute average seconds per epoch and report which data source was used.

    Priority:
    1. `results_csv_time`: per-epoch deltas from the cumulative `time` column in `results.csv`,
       handling mid-run resume resets (where `time` resets to a smaller positive number).
    2. `status_json`: `minutes_per_epoch * 60` from `status.json`.
    3. `timestamps`: `(last_update_utc - run_start_utc) / completed_epochs`.
    """
    timed = [(m.epoch, m.time_s) for m in history if m.time_s is not None and m.time_s > 0.0]
    if timed:
        deltas: list[float] = []
        prev_ep: int | None = None
        prev_t: float | None = None
        for ep, t_s in timed:
            if prev_ep is None or prev_t is None:
                if ep == 1:
                    deltas.append(t_s)
            else:
                ep_diff = ep - prev_ep
                if ep_diff > 0:
                    if t_s > prev_t:
                        deltas.append((t_s - prev_t) / ep_diff)
                    elif ep_diff == 1:
                        # Ultralytics resets cumulative `time` after resuming from a checkpoint.
                        deltas.append(t_s)
            prev_ep = ep
            prev_t = t_s
        if deltas:
            return round(sum(deltas) / len(deltas), 3), "results_csv_time"
        # Single row with epoch > 1: divide cumulative time by epoch count.
        first_ep, first_t = timed[0]
        if first_ep > 0 and first_t > 0:
            return round(first_t / first_ep, 3), "results_csv_time"

    if status_minutes_per_epoch is not None and status_minutes_per_epoch > 0.0:
        return round(status_minutes_per_epoch * 60.0, 3), "status_json"

    if (
        completed_epochs > 0
        and run_start_utc is not None
        and last_update_utc is not None
        and last_update_utc > run_start_utc
    ):
        elapsed = (last_update_utc - run_start_utc).total_seconds()
        if elapsed > 0.0:
            return round(elapsed / completed_epochs, 3), "timestamps"

    return None, None


def _translate_wsl_path_for_host(
    raw_path: str,
    *,
    artifact_root: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Normalize Windows, WSL (`/mnt/<drive>`), and Colab (`/content/...`) paths for the host."""
    return normalize_cross_platform_path(raw_path, artifact_root=artifact_root, repo_root=repo_root)


def _infer_dataset_version(
    artifact_root: Path,
    *,
    sweep_name: str | None = None,
) -> str | None:
    """Infer `dataset_version` from existing queue files or run metadata when not given."""
    queue_dir = artifact_root / "queue"
    if queue_dir.is_dir():
        candidates: list[Path] = []
        if sweep_name:
            exact = queue_dir / f"{sweep_name}.json"
            if exact.is_file():
                candidates.append(exact)
        others = sorted(
            (p for p in queue_dir.glob("*.json") if p not in candidates),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        candidates.extend(others)
        for qpath in candidates:
            qdata = _read_json_safe(qpath)
            if not qdata:
                continue
            for entry in qdata.get("runs") or []:
                if isinstance(entry, dict):
                    cfg = entry.get("config")
                    if isinstance(cfg, dict) and cfg.get("dataset_version"):
                        return str(cfg["dataset_version"])

    train_dir = artifact_root / "runs" / "train"
    if train_dir.is_dir():
        run_jsons = sorted(
            train_dir.glob("*/run.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for rpath in run_jsons:
            rdata = _read_json_safe(rpath)
            if rdata and rdata.get("dataset_version"):
                return str(rdata["dataset_version"])
    return None


def expand_sweep_for_tracker(
    sweep_path: str | Path,
    *,
    artifact_root: Path,
    dataset_version: str | None = None,
) -> tuple[str, list[tuple[str, TrainRunConfig]]]:
    """Expand a sweep YAML into `(sweep_name, [(run_id, TrainRunConfig), ...])`.

    Handles cross-platform `base_config` paths (WSL mount paths on Windows) and infers
    `dataset_version` from `<artifact_root>/queue/*.json` or `runs/train/*/run.json`
    when `--dataset-version` is omitted.
    """
    path = Path(sweep_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Sweep YAML must be a mapping: {path}")

    sweep_name = str(raw.get("name") or path.stem)
    resolved_ds_ver = dataset_version or _infer_dataset_version(
        artifact_root, sweep_name=sweep_name
    )

    base: dict[str, Any] = {}
    if raw.get("base_config"):
        raw_base = str(raw["base_config"])
        repo_root = Path(__file__).resolve().parents[2]
        base_cfg_path = _translate_wsl_path_for_host(
            raw_base, artifact_root=artifact_root, repo_root=repo_root
        )
        if not base_cfg_path.is_file() and not base_cfg_path.is_absolute():
            candidate = (path.parent / base_cfg_path).resolve()
            if candidate.is_file():
                base_cfg_path = candidate
        if not base_cfg_path.is_file() and Path(raw_base.replace("\\", "/")).name == "base.yaml":
            repo_base = repo_root / "configs" / "train" / "base.yaml"
            if repo_base.is_file():
                base_cfg_path = repo_base
        if base_cfg_path.is_file():
            loaded_base = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded_base, dict):
                base = _deep_merge(base, loaded_base)

    if isinstance(raw.get("base"), dict):
        base = _deep_merge(base, raw["base"])

    explicit_runs: list[dict[str, Any]] = raw.get("runs") or [{}]
    vary: dict[str, Any] = raw.get("vary") or {}

    if vary:
        import itertools

        vary_keys = list(vary.keys())
        vary_lists = [v if isinstance(v, list) else [v] for v in vary.values()]
        vary_combos = [
            dict(zip(vary_keys, vals, strict=True)) for vals in itertools.product(*vary_lists)
        ]
    else:
        vary_combos = [{}]

    items: list[tuple[str, TrainRunConfig]] = []
    seen_ids: set[str] = set()
    for run_override in explicit_runs:
        for combo in vary_combos:
            merged = _deep_merge(_deep_merge(base, run_override), combo)
            if resolved_ds_ver is not None:
                merged["dataset_version"] = resolved_ds_ver
            cfg = TrainRunConfig.model_validate(merged)
            rid = compute_run_id(cfg)
            if rid not in seen_ids:
                seen_ids.add(rid)
                items.append((rid, cfg))
    return sweep_name, items


def _infer_model_from_run_id(run_id: str) -> str:
    if "_" in run_id:
        return run_id.rsplit("_", 1)[0]
    return run_id


def scan_run_dir(
    run_dir: Path,
    *,
    now: datetime,
    stale_after_s: float = STALE_HEARTBEAT_SECONDS,
    sweep_cfg: TrainRunConfig | None = None,
    sweeps: tuple[str, ...] = (),
) -> RunProgress:
    """Read one run directory (`status.json`, `run.json`, `results.csv`) into `RunProgress`."""
    status_data = _read_json_safe(run_dir / "status.json") or {}
    run_data = _read_json_safe(run_dir / "run.json") or {}
    history = parse_results_csv(run_dir / "results.csv")

    run_id = str(status_data.get("run_id") or run_data.get("run_id") or run_dir.name)
    model = str(
        run_data.get("model")
        or (sweep_cfg.model if sweep_cfg is not None else None)
        or _infer_model_from_run_id(run_id)
    )
    imgsz = _safe_int(
        run_data.get("imgsz")
        if run_data.get("imgsz") is not None
        else (sweep_cfg.imgsz if sweep_cfg is not None else None)
    )

    raw_status = str(status_data.get("status") or ("running" if history else "pending"))
    if raw_status not in {"pending", "running", "interrupted", "done", "failed"}:
        raw_status = "pending"

    status_epoch = _safe_int(status_data.get("epoch")) or 0
    csv_last_epoch = history[-1].epoch if history else 0
    epoch = max(status_epoch, csv_last_epoch)

    epochs = (
        _safe_int(status_data.get("total_epochs"))
        or _safe_int(run_data.get("epochs"))
        or (sweep_cfg.epochs if sweep_cfg is not None else 0)
        or 0
    )

    hb_raw = status_data.get("heartbeat_utc") or status_data.get("updated_utc")
    hb_dt = _parse_iso_utc(hb_raw if isinstance(hb_raw, str) else None)
    if hb_dt is None:
        for fallback_file in (run_dir / "status.json", run_dir / "results.csv"):
            if fallback_file.is_file():
                try:
                    hb_dt = datetime.fromtimestamp(fallback_file.stat().st_mtime, tz=UTC)
                    hb_raw = hb_dt.isoformat()
                    break
                except OSError:
                    pass

    heartbeat_age_s: float | None = None
    if hb_dt is not None:
        heartbeat_age_s = max(0.0, round((now - hb_dt).total_seconds(), 1))

    is_stale = (
        raw_status == "running" and heartbeat_age_s is not None and heartbeat_age_s > stale_after_s
    )
    effective_status: RunTrackerStatus = "stale" if is_stale else raw_status  # type: ignore[assignment]

    map50_vals = [m.map50 for m in history if m.map50 is not None]
    map50_95_vals = [m.map50_95 for m in history if m.map50_95 is not None]
    box_vals = [m.box_loss for m in history if m.box_loss is not None]
    cls_vals = [m.cls_loss for m in history if m.cls_loss is not None]
    val_box_vals = [m.val_box_loss for m in history if m.val_box_loss is not None]
    val_cls_vals = [m.val_cls_loss for m in history if m.val_cls_loss is not None]

    last_map50 = map50_vals[-1] if map50_vals else None
    status_best_map50 = _safe_float(status_data.get("best_val_map50"))
    best_map50_candidates = [*map50_vals]
    if status_best_map50 is not None:
        best_map50_candidates.append(status_best_map50)
    best_map50 = max(best_map50_candidates) if best_map50_candidates else None

    last_map50_95 = map50_95_vals[-1] if map50_95_vals else None
    best_map50_95 = max(map50_95_vals) if map50_95_vals else None

    box_loss = box_vals[-1] if box_vals else (val_box_vals[-1] if val_box_vals else None)
    cls_loss = cls_vals[-1] if cls_vals else (val_cls_vals[-1] if val_cls_vals else None)
    val_box_loss = val_box_vals[-1] if val_box_vals else None
    val_cls_loss = val_cls_vals[-1] if val_cls_vals else None

    run_start_dt = _parse_iso_utc(
        run_data.get("timestamp_utc") if isinstance(run_data.get("timestamp_utc"), str) else None
    )
    updated_dt = (
        _parse_iso_utc(
            status_data.get("updated_utc")
            if isinstance(status_data.get("updated_utc"), str)
            else None
        )
        or hb_dt
    )

    sec_per_epoch, sec_source = compute_sec_per_epoch(
        history,
        status_minutes_per_epoch=_safe_float(status_data.get("minutes_per_epoch")),
        run_start_utc=run_start_dt,
        last_update_utc=updated_dt,
        completed_epochs=epoch,
    )

    eta_s: float | None = None
    if effective_status == "done":
        eta_s = 0.0
    elif effective_status != "failed" and epochs > 0 and sec_per_epoch is not None:
        eta_s = round(max(0, epochs - epoch) * sec_per_epoch, 1)

    raw_error = status_data.get("error")
    err_summary: str | None = None
    if isinstance(raw_error, str) and raw_error.strip():
        err_summary = raw_error.strip().splitlines()[0][:160]

    return RunProgress(
        run_id=run_id,
        model=model,
        imgsz=imgsz,
        status=effective_status,
        raw_status=raw_status,
        epoch=epoch,
        epochs=epochs,
        last_map50=last_map50,
        best_map50=best_map50,
        last_map50_95=last_map50_95,
        best_map50_95=best_map50_95,
        box_loss=box_loss,
        cls_loss=cls_loss,
        val_box_loss=val_box_loss,
        val_cls_loss=val_cls_loss,
        sec_per_epoch=sec_per_epoch,
        sec_per_epoch_source=sec_source,
        eta_s=eta_s,
        heartbeat_utc=str(hb_raw) if hb_raw else None,
        heartbeat_age_s=heartbeat_age_s,
        stale=is_stale,
        error=err_summary,
        sweeps=sweeps,
        history=tuple(history),
    )


def collect_gpu_stats(
    *,
    runner: CommandRunner = _default_cmd_runner,
    timeout_s: float = DEFAULT_CMD_TIMEOUT_S,
) -> GpuStats | None:
    """Query GPU utilization, memory, and temperature via `nvidia-smi` (optional)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = runner(cmd, timeout_s)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi unavailable: %s", exc)
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return None
    return GpuStats(
        name=parts[0] or "GPU",
        util_pct=_safe_float(parts[1]),
        mem_used_mb=_safe_float(parts[2]),
        mem_total_mb=_safe_float(parts[3]),
        temp_c=_safe_float(parts[4]),
    )


def _parse_proc_meminfo(text: str, *, source: str) -> RamStats | None:
    values_kb: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if not tokens:
            continue
        val = _safe_float(tokens[0])
        if val is not None:
            values_kb[key.strip()] = val
    total_kb = values_kb.get("MemTotal")
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree"))
    if total_kb is None or avail_kb is None:
        return None
    free_kb = values_kb.get("MemFree")
    return RamStats(
        total_mb=round(total_kb / 1024.0, 1),
        available_mb=round(avail_kb / 1024.0, 1),
        free_mb=round(free_kb / 1024.0, 1) if free_kb is not None else None,
        source=source,
    )


def _detect_wsl_distro(artifact_root: str | Path | None) -> str | None:
    if artifact_root is None:
        return None
    raw = str(artifact_root)
    match = re.match(r"^(?:\\\\|//)(?:wsl\$|wsl\.localhost)[\\/]([^\\/]+)", raw, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def collect_host_ram(
    *,
    artifact_root: str | Path | None = None,
    wsl_distro: str | None = None,
    runner: CommandRunner = _default_cmd_runner,
    timeout_s: float = DEFAULT_CMD_TIMEOUT_S,
) -> RamStats | None:
    """Collect free/available RAM of the WSL host (or local Linux/Windows host)."""
    meminfo_path = Path("/proc/meminfo")
    if sys.platform != "win32" and meminfo_path.is_file():
        try:
            return _parse_proc_meminfo(
                meminfo_path.read_text(encoding="utf-8"),
                source="linux:/proc/meminfo",
            )
        except OSError:
            pass

    if sys.platform == "win32":
        distro = wsl_distro or _detect_wsl_distro(artifact_root) or "Ubuntu-22.04"
        try:
            proc = runner(["wsl", "-d", distro, "--", "cat", "/proc/meminfo"], timeout_s)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = _parse_proc_meminfo(proc.stdout, source=f"wsl:{distro}:/proc/meminfo")
                if parsed is not None:
                    return parsed
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("WSL /proc/meminfo query failed: %s", exc)

    try:
        import psutil

        vm = psutil.virtual_memory()
        return RamStats(
            total_mb=round(vm.total / (1024.0 * 1024.0), 1),
            available_mb=round(vm.available / (1024.0 * 1024.0), 1),
            free_mb=round(getattr(vm, "free", vm.available) / (1024.0 * 1024.0), 1),
            source="host:psutil",
        )
    except Exception:
        return None


def _estimate_pending_sec_per_epoch(
    runs: list[RunProgress],
    *,
    model: str,
    imgsz: int | None,
) -> float | None:
    same_model_size = [
        r.sec_per_epoch
        for r in runs
        if r.sec_per_epoch is not None
        and r.sec_per_epoch > 0
        and r.model == model
        and r.imgsz == imgsz
    ]
    if same_model_size:
        return sum(same_model_size) / len(same_model_size)

    same_size = [
        r.sec_per_epoch
        for r in runs
        if r.sec_per_epoch is not None and r.sec_per_epoch > 0 and r.imgsz == imgsz
    ]
    if same_size:
        return sum(same_size) / len(same_size)

    all_observed = [
        r.sec_per_epoch for r in runs if r.sec_per_epoch is not None and r.sec_per_epoch > 0
    ]
    if all_observed:
        return sum(all_observed) / len(all_observed)
    return None


def collect_progress(
    artifact_root: str | Path,
    *,
    sweeps: list[str | Path] | None = None,
    dataset_version: str | None = None,
    now: datetime | None = None,
    stale_after_s: float = STALE_HEARTBEAT_SECONDS,
    wsl_distro: str | None = None,
    include_system_stats: bool = True,
    cmd_runner: CommandRunner = _default_cmd_runner,
) -> ProgressSnapshot:
    """Scan `<artifact_root>/runs/train/*` and optional sweep YAMLs into a `ProgressSnapshot`."""
    root = Path(artifact_root)
    ref_now = now.astimezone(UTC) if now is not None else datetime.now(UTC)

    sweep_names: list[str] = []
    sweep_run_order: list[str] = []
    sweep_cfg_by_id: dict[str, TrainRunConfig] = {}
    sweep_membership: dict[str, list[str]] = {}

    for sp in sweeps or []:
        try:
            sname, expanded = expand_sweep_for_tracker(
                sp, artifact_root=root, dataset_version=dataset_version
            )
        except Exception as exc:
            logger.warning("Failed to expand sweep %s: %s", sp, exc)
            continue
        if sname not in sweep_names:
            sweep_names.append(sname)
        for rid, cfg in expanded:
            if rid not in sweep_cfg_by_id:
                sweep_cfg_by_id[rid] = cfg
                sweep_run_order.append(rid)
            sweep_membership.setdefault(rid, [])
            if sname not in sweep_membership[rid]:
                sweep_membership[rid].append(sname)

    runs_by_id: dict[str, RunProgress] = {}
    train_root = root / "runs" / "train"
    if train_root.is_dir():
        try:
            subdirs = sorted((p for p in train_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        except OSError as exc:
            logger.warning("Could not list %s: %s", train_root, exc)
            subdirs = []
        for run_dir in subdirs:
            rid = run_dir.name
            rp = scan_run_dir(
                run_dir,
                now=ref_now,
                stale_after_s=stale_after_s,
                sweep_cfg=sweep_cfg_by_id.get(rid),
                sweeps=tuple(sweep_membership.get(rid, ())),
            )
            runs_by_id[rp.run_id] = rp

    # Add pending sweep runs whose directories have not been created yet.
    for rid in sweep_run_order:
        if rid not in runs_by_id:
            cfg = sweep_cfg_by_id[rid]
            runs_by_id[rid] = RunProgress(
                run_id=rid,
                model=cfg.model,
                imgsz=cfg.imgsz,
                status="pending",
                raw_status="pending",
                epoch=0,
                epochs=cfg.epochs,
                sweeps=tuple(sweep_membership.get(rid, ())),
            )

    # Order: active/running first, then stale, interrupted, pending (in sweep order), failed, done.
    status_rank = {
        "running": 0,
        "stale": 1,
        "interrupted": 2,
        "pending": 3,
        "failed": 4,
        "done": 5,
    }
    sweep_pos = {rid: idx for idx, rid in enumerate(sweep_run_order)}
    ordered_runs = sorted(
        runs_by_id.values(),
        key=lambda r: (
            status_rank.get(r.status, 9),
            sweep_pos.get(r.run_id, 10_000),
            r.run_id,
        ),
    )

    # Build queue summary across sweep runs (or all runs if no sweeps were supplied).
    target_ids = sweep_run_order if sweep_run_order else [r.run_id for r in ordered_runs]
    target_runs = [runs_by_id[rid] for rid in target_ids if rid in runs_by_id]

    done_count = sum(1 for r in target_runs if r.status == "done")
    running_count = sum(1 for r in target_runs if r.status == "running")
    failed_count = sum(1 for r in target_runs if r.status == "failed")
    stale_count = sum(1 for r in target_runs if r.status == "stale")
    pending_count = sum(1 for r in target_runs if r.status == "pending")
    interrupted_count = sum(1 for r in target_runs if r.status == "interrupted")

    queue_eta_s: float | None = None
    remaining_runs = [r for r in target_runs if r.status not in {"done", "failed"}]
    if not remaining_runs and target_runs:
        queue_eta_s = 0.0
    elif remaining_runs:
        total_eta = 0.0
        all_known = True
        for r in remaining_runs:
            if r.eta_s is not None:
                total_eta += r.eta_s
            else:
                est_spe = _estimate_pending_sec_per_epoch(
                    ordered_runs, model=r.model, imgsz=r.imgsz
                )
                if est_spe is not None and r.epochs > 0:
                    total_eta += max(0, r.epochs - r.epoch) * est_spe
                else:
                    all_known = False
                    break
        queue_eta_s = round(total_eta, 1) if all_known else None

    any_running_anywhere = any(r.status == "running" for r in ordered_runs)
    chain_done = (
        bool(sweep_run_order)
        and not any_running_anywhere
        and len(target_runs) == len(sweep_run_order)
        and all(r.status == "done" for r in target_runs)
    )

    queue_summary = QueueSummary(
        sweep_names=tuple(sweep_names),
        sweep_run_ids=tuple(sweep_run_order),
        total_runs=len(target_runs),
        done_runs=done_count,
        running_runs=running_count,
        failed_runs=failed_count,
        stale_runs=stale_count,
        pending_runs=pending_count,
        interrupted_runs=interrupted_count,
        queue_eta_s=queue_eta_s,
        chain_done=chain_done,
    )

    gpu_stats = collect_gpu_stats(runner=cmd_runner) if include_system_stats else None
    ram_stats = (
        collect_host_ram(
            artifact_root=root,
            wsl_distro=wsl_distro,
            runner=cmd_runner,
        )
        if include_system_stats
        else None
    )

    runner_snap = read_runner_snapshot(root, now=ref_now)
    drive_jobs_summary = scan_drive_jobs(root)

    return ProgressSnapshot(
        timestamp_utc=ref_now.isoformat(),
        artifact_root=str(root),
        runs=tuple(ordered_runs),
        queue=queue_summary,
        gpu=gpu_stats,
        ram=ram_stats,
        runner=runner_snap,
        drive_jobs=drive_jobs_summary,
    )


def format_duration(seconds: float | None) -> str:
    """Format seconds into a compact human string like `1h12m`, `14m30s`, or `45s`."""
    if seconds is None:
        return "-"
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m{rem_s:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m"


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def snapshot_to_dict(snapshot: ProgressSnapshot) -> dict[str, Any]:
    """Convert `ProgressSnapshot` to a JSON-serializable dictionary."""
    return {
        "schema_version": "1.0",
        "timestamp_utc": snapshot.timestamp_utc,
        "artifact_root": snapshot.artifact_root,
        "gpu": asdict(snapshot.gpu) if snapshot.gpu is not None else None,
        "ram": asdict(snapshot.ram) if snapshot.ram is not None else None,
        "runner": asdict(snapshot.runner) if snapshot.runner is not None else None,
        "drive_jobs": asdict(snapshot.drive_jobs) if snapshot.drive_jobs is not None else None,
        "queue": asdict(snapshot.queue),
        "runs": [
            {
                **asdict(r),
                "sweeps": list(r.sweeps),
                "history": [asdict(ep) for ep in r.history],
            }
            for r in snapshot.runs
        ],
    }


def render_progress_markdown(snapshot: ProgressSnapshot) -> str:
    """Render a human-readable Markdown summary table for `progress.md`."""
    lines: list[str] = [
        "# Leafbot Training Progress",
        "",
        f"- **Updated (UTC):** `{snapshot.timestamp_utc}`",
        f"- **Artifact root:** `{snapshot.artifact_root}`",
    ]

    if snapshot.gpu is not None:
        g = snapshot.gpu
        util = f"{g.util_pct:.0f}%" if g.util_pct is not None else "n/a"
        mem = (
            f"{g.mem_used_mb:.0f}/{g.mem_total_mb:.0f} MiB"
            if g.mem_used_mb is not None and g.mem_total_mb is not None
            else "n/a"
        )
        temp = f"{g.temp_c:.0f} C" if g.temp_c is not None else "n/a"
        lines.append(f"- **GPU:** {g.name} — util `{util}`, VRAM `{mem}`, temp `{temp}`")
    else:
        lines.append("- **GPU:** unavailable (`nvidia-smi` not detected)")

    if snapshot.ram is not None:
        r = snapshot.ram
        lines.append(
            f"- **WSL / Host RAM:** `{r.available_mb / 1024.0:.2f} GiB` available / "
            f"`{r.total_mb / 1024.0:.2f} GiB` total (`{r.source}`)"
        )
    else:
        lines.append("- **WSL / Host RAM:** unavailable")

    if snapshot.runner is not None:
        rn = snapshot.runner
        vram = f"{rn.free_vram_mb:.0f} MiB free" if rn.free_vram_mb is not None else "n/a"
        ctrl = f", control `{rn.control_signal}`" if rn.control_signal else ""
        lines.append(
            f"- **Colab Runner:** `{rn.state}` (job `{rn.current_job or '-'}`, "
            f"GPU `{rn.gpu_name or 'n/a'}`, VRAM `{vram}`, "
            f"last poll `{format_duration(rn.poll_age_s)}` ago{ctrl})"
        )

    if snapshot.drive_jobs is not None:
        dj = snapshot.drive_jobs
        ctrl_str = f", control `{dj.control_signal}`" if dj.control_signal else ""
        lines.append(
            f"- **Drive Jobs:** {dj.pending} pending, {dj.running} running, "
            f"{dj.done} done, {dj.failed} failed{ctrl_str}"
        )

    q = snapshot.queue
    sweep_label = ", ".join(q.sweep_names) if q.sweep_names else "all runs"
    lines.append(
        f"- **Queue ({sweep_label}):** "
        f"{q.done_runs}/{q.total_runs} done, {q.running_runs} running, "
        f"{q.pending_runs} pending, {q.interrupted_runs} interrupted, "
        f"{q.stale_runs} stale, {q.failed_runs} failed — "
        f"**Queue ETA:** `{format_duration(q.queue_eta_s)}`"
    )
    lines.append("")

    if not snapshot.runs:
        lines.append("_No training runs found._")
        lines.append("")
        return "\n".join(lines)

    lines.append(
        "| Run ID | Model | ImgSz | Status | Epoch | Last mAP50 | Best mAP50 | "
        "Last mAP50-95 | Best mAP50-95 | Box Loss | Cls Loss | Sec/Ep (src) | ETA | HB Age |"
    )
    lines.append(
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| --- | ---: | ---: |"
    )

    for run in snapshot.runs:
        ep_str = f"{run.epoch}/{run.epochs}" if run.epochs > 0 else str(run.epoch)
        spe_str = (
            f"{run.sec_per_epoch:.1f}s ({run.sec_per_epoch_source})"
            if run.sec_per_epoch is not None
            else "-"
        )
        status_str = f"{run.status} (STALE)" if run.stale else run.status
        lines.append(
            f"| `{run.run_id}` | {run.model} | {run.imgsz or '-'} | {status_str} | "
            f"{ep_str} | {_fmt_float(run.last_map50)} | {_fmt_float(run.best_map50)} | "
            f"{_fmt_float(run.last_map50_95)} | {_fmt_float(run.best_map50_95)} | "
            f"{_fmt_float(run.box_loss, 3)} | {_fmt_float(run.cls_loss, 3)} | "
            f"{spe_str} | {format_duration(run.eta_s)} | {format_duration(run.heartbeat_age_s)} |"
        )

    alerts = [r for r in snapshot.runs if r.stale or r.status == "failed"]
    if alerts:
        lines.append("")
        lines.append("## Alerts")
        lines.append("")
        for r in alerts:
            if r.stale:
                age = format_duration(r.heartbeat_age_s)
                lines.append(f"- **STALE** `{r.run_id}`: heartbeat age `{age}`")
            if r.status == "failed":
                detail = f" — `{r.error}`" if r.error else ""
                lines.append(f"- **FAILED** `{r.run_id}`{detail}")

    lines.append("")
    return "\n".join(lines)


def _render_svg_chart(
    title: str,
    y_label: str,
    series: list[tuple[str, str, bool, list[tuple[float, float]]]],
    *,
    width: int = 560,
    height: int = 280,
    y_bounds: tuple[float, float] | None = None,
) -> str:
    """Render a self-contained inline SVG line chart with axes, gridlines, and legend."""
    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [x for _, _, _, pts in series for x, _ in pts]
    all_y = [y for _, _, _, pts in series for _, y in pts]

    if not all_x or not all_y:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="{html.escape(title)}" class="chart-svg">'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" '
            f'stroke="#e2e8f0" rx="8"/>'
            f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="14" '
            f'font-weight="600" fill="#0f172a">{html.escape(title)}</text>'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'font-size="13" fill="#64748b">No epoch metrics yet</text></svg>'
        )

    x_min = min(all_x)
    x_max = max(all_x)
    if x_max <= x_min:
        x_min = max(0.0, x_min - 1.0)
        x_max = x_min + 2.0

    if y_bounds is not None:
        y_min, y_max = y_bounds
    else:
        y_min = min(all_y)
        y_max = max(all_y)
        span = y_max - y_min
        if span <= 1e-9:
            y_min = max(0.0, y_min - 0.1)
            y_max = y_max + 0.1
        else:
            y_min = max(0.0, y_min - 0.08 * span)
            y_max = y_max + 0.08 * span

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        clamped = min(max(y, y_min), y_max)
        return pad_t + plot_h - ((clamped - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{html.escape(title)}" class="chart-svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" '
        f'stroke="#e2e8f0" rx="8"/>',
        f'<text x="{width / 2:.1f}" y="22" text-anchor="middle" font-size="14" '
        f'font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
    ]

    # Horizontal gridlines + Y tick labels
    for step in range(5):
        frac = step / 4.0
        y_val = y_min + frac * (y_max - y_min)
        y_px = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{y_px:.1f}" x2="{pad_l + plot_w}" y2="{y_px:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y_px + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{y_val:.2f}</text>'
        )

    # X axis ticks
    tick_count = min(6, max(2, int(x_max - x_min) + 1))
    for step in range(tick_count):
        frac = step / (tick_count - 1)
        x_val = x_min + frac * (x_max - x_min)
        x_px = pad_l + frac * plot_w
        parts.append(
            f'<line x1="{x_px:.1f}" y1="{pad_t + plot_h}" x2="{x_px:.1f}" '
            f'y2="{pad_t + plot_h + 4}" stroke="#94a3b8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x_px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{int(round(x_val))}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" '
        f'font-size="11" fill="#475569">Epoch</text>'
    )
    parts.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="11" '
        f'fill="#475569" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">'
        f"{html.escape(y_label)}</text>"
    )

    # Series polylines and end markers
    for label, color, dashed, pts in series:
        if not pts:
            continue
        dash_attr = ' stroke-dasharray="5,3"' if dashed else ""
        if len(pts) >= 2:
            coord_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2"{dash_attr} '
                f'points="{coord_str}"><title>{html.escape(label)}</title></polyline>'
            )
        lx, ly = pts[-1]
        parts.append(
            f'<circle cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="3.2" fill="{color}">'
            f"<title>{html.escape(label)}: ep {int(lx)} = {ly:.4f}</title></circle>"
        )

    parts.append("</svg>")
    return "".join(parts)


def render_progress_html(snapshot: ProgressSnapshot) -> str:
    """Render a self-contained offline HTML dashboard with auto-refresh and inline SVG curves."""
    map_series: list[tuple[str, str, bool, list[tuple[float, float]]]] = []
    loss_series: list[tuple[str, str, bool, list[tuple[float, float]]]] = []
    legend_items: list[tuple[str, str]] = []

    for idx, run in enumerate(snapshot.runs):
        color = _SVG_PALETTE[idx % len(_SVG_PALETTE)]
        m_pts = [(float(ep.epoch), ep.map50) for ep in run.history if ep.map50 is not None]
        b_pts = [(float(ep.epoch), ep.box_loss) for ep in run.history if ep.box_loss is not None]
        c_pts = [(float(ep.epoch), ep.cls_loss) for ep in run.history if ep.cls_loss is not None]
        if m_pts or b_pts or c_pts:
            legend_items.append((run.run_id, color))
        if m_pts:
            map_series.append((f"{run.run_id} mAP50", color, False, m_pts))
        if b_pts:
            loss_series.append((f"{run.run_id} box", color, False, b_pts))
        if c_pts:
            loss_series.append((f"{run.run_id} cls", color, True, c_pts))

    map_svg = _render_svg_chart(
        "Validation mAP50 vs Epoch",
        "mAP50",
        map_series,
        y_bounds=(0.0, 1.0),
    )
    loss_svg = _render_svg_chart(
        "Training Loss vs Epoch (solid: box, dashed: cls)",
        "Loss",
        loss_series,
    )

    gpu_card = "Unavailable"
    if snapshot.gpu is not None:
        g = snapshot.gpu
        util = f"{g.util_pct:.0f}%" if g.util_pct is not None else "n/a"
        mem = (
            f"{g.mem_used_mb:.0f}/{g.mem_total_mb:.0f} MiB"
            if g.mem_used_mb is not None and g.mem_total_mb is not None
            else "n/a"
        )
        temp = f"{g.temp_c:.0f} &deg;C" if g.temp_c is not None else "n/a"
        gpu_card = (
            f"{html.escape(g.name)}<br>"
            f"<small>Util {util} &middot; VRAM {mem} &middot; {temp}</small>"
        )

    ram_card = "Unavailable"
    if snapshot.ram is not None:
        r = snapshot.ram
        ram_card = (
            f"{r.available_mb / 1024.0:.2f} / {r.total_mb / 1024.0:.2f} GiB free"
            f"<br><small>{html.escape(r.source)}</small>"
        )

    q = snapshot.queue
    queue_label = ", ".join(q.sweep_names) if q.sweep_names else "all runs"
    q_eta = html.escape(format_duration(q.queue_eta_s))
    queue_card = (
        f"{q.done_runs}/{q.total_runs} done &middot; ETA {q_eta}"
        f"<br><small>{html.escape(queue_label)} "
        f"(run:{q.running_runs} pend:{q.pending_runs} "
        f"stale:{q.stale_runs} fail:{q.failed_runs})</small>"
    )

    rows_html: list[str] = []
    for run in snapshot.runs:
        ep_str = f"{run.epoch}/{run.epochs}" if run.epochs > 0 else str(run.epoch)
        spe_str = (
            f"{run.sec_per_epoch:.1f}s ({run.sec_per_epoch_source})"
            if run.sec_per_epoch is not None
            else "-"
        )
        badge_cls = f"badge-{run.status}"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(run.run_id)}</code></td>"
            f"<td>{html.escape(run.model)}</td>"
            f"<td class='num'>{run.imgsz or '-'}</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(run.status)}</span></td>"
            f"<td class='num'>{html.escape(ep_str)}</td>"
            f"<td class='num'>{_fmt_float(run.last_map50)}</td>"
            f"<td class='num'><strong>{_fmt_float(run.best_map50)}</strong></td>"
            f"<td class='num'>{_fmt_float(run.last_map50_95)}</td>"
            f"<td class='num'>{_fmt_float(run.best_map50_95)}</td>"
            f"<td class='num'>{_fmt_float(run.box_loss, 3)}</td>"
            f"<td class='num'>{_fmt_float(run.cls_loss, 3)}</td>"
            f"<td>{html.escape(spe_str)}</td>"
            f"<td class='num'>{html.escape(format_duration(run.eta_s))}</td>"
            f"<td class='num'>{html.escape(format_duration(run.heartbeat_age_s))}</td>"
            "</tr>"
        )

    legend_html = "".join(
        f"<span class='legend-item'><span class='swatch' style='background:{color}'></span>"
        f"<code>{html.escape(rid)}</code></span>"
        for rid, color in legend_items
    )

    tbody_html = (
        "".join(rows_html)
        if rows_html
        else '<tr><td colspan="14">No training runs found.</td></tr>'
    )
    ts_esc = html.escape(snapshot.timestamp_utc)
    root_esc = html.escape(snapshot.artifact_root)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="60">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Leafbot Training Progress</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 20px; background: #f8fafc; color: #0f172a;
    }}
    h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
    .meta {{ color: #475569; font-size: 13px; margin-bottom: 16px; }}
    .cards {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .card {{
      background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px;
    }}
    .card-title {{
      font-size: 11px; text-transform: uppercase; letter-spacing: .04em;
      color: #64748b; margin-bottom: 4px;
    }}
    .card-body {{ font-size: 15px; font-weight: 600; }}
    .card-body small {{ font-weight: 400; color: #475569; }}
    .table-wrap {{
      overflow-x: auto; background: #fff; border: 1px solid #e2e8f0;
      border-radius: 8px; margin-bottom: 18px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{
      padding: 8px 10px; border-bottom: 1px solid #e2e8f0;
      text-align: left; white-space: nowrap;
    }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px;
      font-size: 11px; font-weight: 600; text-transform: uppercase;
    }}
    .badge-running {{ background: #dbeafe; color: #1d4ed8; }}
    .badge-done {{ background: #dcfce7; color: #15803d; }}
    .badge-failed {{ background: #fee2e2; color: #b91c1c; }}
    .badge-stale {{ background: #fef3c7; color: #b45309; }}
    .badge-interrupted {{ background: #ffedd5; color: #c2410c; }}
    .badge-pending {{ background: #f1f5f9; color: #475569; }}
    .charts {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 16px; margin-bottom: 12px;
    }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .legend {{
      display: flex; flex-wrap: wrap; gap: 12px;
      font-size: 12px; color: #334155; margin-bottom: 10px;
    }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
  </style>
</head>
<body>
  <h1>Leafbot Training Progress</h1>
  <div class="meta">
    Updated (UTC): <code>{ts_esc}</code> &middot;
    Artifact root: <code>{root_esc}</code> &middot; Auto-refresh: 60s
  </div>
  <div class="cards">
    <div class="card">
      <div class="card-title">Queue</div>
      <div class="card-body">{queue_card}</div>
    </div>
    <div class="card">
      <div class="card-title">GPU</div>
      <div class="card-body">{gpu_card}</div>
    </div>
    <div class="card">
      <div class="card-title">WSL / Host RAM</div>
      <div class="card-body">{ram_card}</div>
    </div>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Run ID</th><th>Model</th><th class="num">ImgSz</th><th>Status</th>
          <th class="num">Epoch</th><th class="num">Last mAP50</th><th class="num">Best mAP50</th>
          <th class="num">Last mAP50-95</th><th class="num">Best mAP50-95</th>
          <th class="num">Box Loss</th><th class="num">Cls Loss</th>
          <th>Sec/Ep (src)</th><th class="num">ETA</th><th class="num">HB Age</th>
        </tr>
      </thead>
      <tbody>
        {tbody_html}
      </tbody>
    </table>
  </div>
  <div class="legend">{legend_html}</div>
  <div class="charts">
    <div>{map_svg}</div>
    <div>{loss_svg}</div>
  </div>
</body>
</html>
"""


def append_history_csv(csv_path: str | Path, snapshot: ProgressSnapshot) -> Path:
    """Atomically append one row per run for this tick to `history.csv`."""
    path = Path(csv_path)
    buf = io.StringIO()
    write_header = True
    existing_text = ""
    if path.is_file():
        try:
            existing_text = path.read_text(encoding="utf-8")
            if existing_text.strip():
                write_header = False
        except OSError:
            existing_text = ""

    if existing_text:
        buf.write(existing_text)
        if not existing_text.endswith("\n"):
            buf.write("\n")

    writer = csv.writer(buf, lineterminator="\n")
    if write_header:
        writer.writerow(HISTORY_CSV_COLUMNS)

    g = snapshot.gpu
    r_mem = snapshot.ram
    for run in snapshot.runs:
        writer.writerow(
            [
                snapshot.timestamp_utc,
                run.run_id,
                run.model,
                "" if run.imgsz is None else run.imgsz,
                run.status,
                str(run.stale).lower(),
                run.epoch,
                run.epochs,
                "" if run.last_map50 is None else f"{run.last_map50:.6f}",
                "" if run.best_map50 is None else f"{run.best_map50:.6f}",
                "" if run.last_map50_95 is None else f"{run.last_map50_95:.6f}",
                "" if run.best_map50_95 is None else f"{run.best_map50_95:.6f}",
                "" if run.box_loss is None else f"{run.box_loss:.6f}",
                "" if run.cls_loss is None else f"{run.cls_loss:.6f}",
                "" if run.sec_per_epoch is None else f"{run.sec_per_epoch:.3f}",
                run.sec_per_epoch_source or "",
                "" if run.eta_s is None else f"{run.eta_s:.1f}",
                "" if run.heartbeat_age_s is None else f"{run.heartbeat_age_s:.1f}",
                "" if g is None or g.util_pct is None else f"{g.util_pct:.1f}",
                "" if g is None or g.mem_used_mb is None else f"{g.mem_used_mb:.1f}",
                "" if g is None or g.temp_c is None else f"{g.temp_c:.1f}",
                "" if r_mem is None else f"{r_mem.available_mb:.1f}",
            ]
        )

    return atomic_write_text_safe(path, buf.getvalue())


def render_curves_png(snapshot: ProgressSnapshot, dest_path: str | Path) -> Path | None:
    """Render `curves.png` via optional `matplotlib` (returns None if matplotlib is missing)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    fig, (ax_map, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=120)
    plotted_map = False
    plotted_loss = False

    for idx, run in enumerate(snapshot.runs):
        color = _SVG_PALETTE[idx % len(_SVG_PALETTE)]
        m_pts = [(ep.epoch, ep.map50) for ep in run.history if ep.map50 is not None]
        if m_pts:
            ax_map.plot(
                [p[0] for p in m_pts],
                [p[1] for p in m_pts],
                label=run.run_id,
                color=color,
                linewidth=1.8,
            )
            plotted_map = True

        b_pts = [(ep.epoch, ep.box_loss) for ep in run.history if ep.box_loss is not None]
        if b_pts:
            ax_loss.plot(
                [p[0] for p in b_pts],
                [p[1] for p in b_pts],
                label=f"{run.run_id} box",
                color=color,
                linewidth=1.8,
                linestyle="-",
            )
            plotted_loss = True

        c_pts = [(ep.epoch, ep.cls_loss) for ep in run.history if ep.cls_loss is not None]
        if c_pts:
            ax_loss.plot(
                [p[0] for p in c_pts],
                [p[1] for p in c_pts],
                label=f"{run.run_id} cls",
                color=color,
                linewidth=1.4,
                linestyle="--",
            )
            plotted_loss = True

    ax_map.set_title("Validation mAP50 vs Epoch")
    ax_map.set_xlabel("Epoch")
    ax_map.set_ylabel("mAP50")
    ax_map.set_ylim(0.0, 1.0)
    ax_map.grid(True, alpha=0.3)
    if plotted_map:
        ax_map.legend(fontsize=8)
    else:
        ax_map.text(0.5, 0.5, "No mAP50 data", ha="center", va="center", transform=ax_map.transAxes)

    ax_loss.set_title("Training Loss vs Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    if plotted_loss:
        ax_loss.legend(fontsize=8)
    else:
        ax_loss.text(
            0.5, 0.5, "No loss data", ha="center", va="center", transform=ax_loss.transAxes
        )

    fig.suptitle(f"Leafbot Training Curves ({snapshot.timestamp_utc[:19]}Z)", fontsize=11)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return atomic_write_bytes_safe(dest_path, buf.getvalue())


def write_progress_outputs(
    snapshot: ProgressSnapshot,
    out_dir: str | Path,
) -> dict[str, Path | None]:
    """Atomically write all per-tick tracker outputs to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = atomic_write_json_safe(out / "progress.json", snapshot_to_dict(snapshot))
    md_path = atomic_write_text_safe(out / "progress.md", render_progress_markdown(snapshot))
    csv_path = append_history_csv(out / "history.csv", snapshot)
    html_path = atomic_write_text_safe(out / "progress.html", render_progress_html(snapshot))
    png_path = render_curves_png(snapshot, out / "curves.png")
    return {
        "progress_json": json_path,
        "progress_md": md_path,
        "history_csv": csv_path,
        "progress_html": html_path,
        "curves_png": png_path,
    }


def compute_progress_fingerprint(snapshot: ProgressSnapshot) -> str:
    """Compute a deterministic change-detection fingerprint over run status/epoch/mAP."""
    summary = [
        {
            "run_id": r.run_id,
            "status": r.status,
            "stale": r.stale,
            "epoch": r.epoch,
            "epochs": r.epochs,
            "best_map50": None if r.best_map50 is None else round(r.best_map50, 5),
        }
        for r in snapshot.runs
    ]
    return json.dumps(summary, sort_keys=True, separators=(",", ":"))


def format_progress_line(snapshot: ProgressSnapshot) -> str:
    """Format one compact single-line `TRAIN_PROGRESS ...` message for the orchestrator."""
    running = [r for r in snapshot.runs if r.status == "running"]
    parts = ["TRAIN_PROGRESS"]

    if running:
        active = running[0]
        ep_str = f"{active.epoch}/{active.epochs}" if active.epochs > 0 else str(active.epoch)
        parts.append(f"run={active.run_id}")
        parts.append(f"ep={ep_str}")
        parts.append(f"best_map50={_fmt_float(active.best_map50)}")
        parts.append(f"eta={format_duration(active.eta_s)}")
    else:
        parts.append("run=idle")
        parts.append(f"done={snapshot.queue.done_runs}/{snapshot.queue.total_runs}")

    if snapshot.queue.sweep_names or snapshot.queue.queue_eta_s is not None:
        parts.append(f"queue_eta={format_duration(snapshot.queue.queue_eta_s)}")

    if snapshot.gpu is not None and snapshot.gpu.temp_c is not None:
        parts.append(f"gpu_temp={snapshot.gpu.temp_c:.0f}C")
    else:
        parts.append("gpu_temp=na")

    stale_ids = [r.run_id for r in snapshot.runs if r.stale]
    if stale_ids:
        parts.append(f"stale={','.join(stale_ids)}")

    failed_ids = [r.run_id for r in snapshot.runs if r.status == "failed"]
    if failed_ids:
        parts.append(f"failed={','.join(failed_ids)}")

    return " ".join(parts)


def load_notifier_state(state_path: str | Path) -> NotifierState:
    """Load persisted notifier state (or return empty state if missing/corrupt)."""
    data = _read_json_safe(Path(state_path))
    if not data:
        return NotifierState()
    try:
        return NotifierState.from_dict(data)
    except Exception:
        return NotifierState()


def save_notifier_state(state_path: str | Path, state: NotifierState) -> Path:
    """Atomically persist `NotifierState` to `state_path`."""
    return atomic_write_json_safe(state_path, state.to_dict())


def send_herdr_message(
    target: str,
    message: str,
    *,
    runner: CommandRunner = _default_cmd_runner,
    timeout_s: float = DEFAULT_HERDR_TIMEOUT_S,
) -> bool:
    """Send a single orchestrator notification via `herdr agent prompt` using an arg list."""
    cmd = ["herdr", "agent", "prompt", target, message]
    try:
        proc = runner(cmd, timeout_s)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Failed to invoke herdr for %s: %s", target, exc)
        return False
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        logger.warning("herdr returned %s: %s", proc.returncode, stderr[:200])
        return False
    return True


def _event_candidate_runs(snapshot: ProgressSnapshot) -> list[RunProgress]:
    """Select runs eligible for event notifications.

    When sweeps are provided, emit done/failed/stale events for sweep runs (plus any active
    stale run outside the sweeps so hangs are never missed). Without sweeps, cover all runs.
    """
    if not snapshot.queue.sweep_run_ids:
        return list(snapshot.runs)
    sweep_set = set(snapshot.queue.sweep_run_ids)
    return [r for r in snapshot.runs if r.run_id in sweep_set or r.stale]


def dispatch_notifications(
    snapshot: ProgressSnapshot,
    *,
    target: str,
    state_path: str | Path,
    runner: CommandRunner = _default_cmd_runner,
    timeout_s: float = DEFAULT_HERDR_TIMEOUT_S,
    heartbeat_every_ticks: int = HEARTBEAT_NOTIFY_EVERY_TICKS,
) -> list[str]:
    """Evaluate and send `TRAIN_EVENT` and `TRAIN_PROGRESS` messages with deduplication.

    Returns the list of messages successfully sent during this tick.
    """
    state = load_notifier_state(state_path)
    state.tick_count += 1
    sent_messages: list[str] = []

    # 1. Immediate, one-shot event notifications.
    events_to_send: list[tuple[str, str]] = []
    for run in _event_candidate_runs(snapshot):
        if run.status == "done":
            key = f"run_done:{run.run_id}"
            if key not in state.sent_events:
                msg = f"TRAIN_EVENT run_done {run.run_id} best_map50={_fmt_float(run.best_map50)}"
                events_to_send.append((key, msg))
        elif run.status == "failed":
            key = f"run_failed:{run.run_id}"
            if key not in state.sent_events:
                events_to_send.append((key, f"TRAIN_EVENT run_failed {run.run_id}"))
        elif run.stale:
            key = f"stale:{run.run_id}"
            if key not in state.sent_events:
                events_to_send.append((key, f"TRAIN_EVENT stale {run.run_id}"))

    if snapshot.queue.chain_done and "chain_done" not in state.sent_events:
        events_to_send.append(("chain_done", "TRAIN_EVENT chain_done"))

    for event_key, msg in events_to_send:
        if send_herdr_message(target, msg, runner=runner, timeout_s=timeout_s):
            state.sent_events[event_key] = snapshot.timestamp_utc
            sent_messages.append(msg)

    # 2. Periodic `TRAIN_PROGRESS` summary (suppress unchanged except every N ticks).
    fp = compute_progress_fingerprint(snapshot)
    changed = state.last_fingerprint is None or fp != state.last_fingerprint
    if changed:
        should_send_progress = True
    else:
        state.ticks_since_progress_sent += 1
        should_send_progress = state.ticks_since_progress_sent >= heartbeat_every_ticks

    if should_send_progress:
        progress_msg = format_progress_line(snapshot)
        if send_herdr_message(target, progress_msg, runner=runner, timeout_s=timeout_s):
            state.last_fingerprint = fp
            state.ticks_since_progress_sent = 0
            sent_messages.append(progress_msg)

    try:
        save_notifier_state(state_path, state)
    except OSError as exc:
        logger.warning("Could not save notifier state %s: %s", state_path, exc)

    return sent_messages


def run_tracker_tick(
    artifact_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    sweeps: list[str | Path] | None = None,
    dataset_version: str | None = None,
    stale_after_s: float = STALE_HEARTBEAT_SECONDS,
    notify_herdr: str | None = None,
    wsl_distro: str | None = None,
    include_system_stats: bool = True,
    now: datetime | None = None,
    cmd_runner: CommandRunner = _default_cmd_runner,
    herdr_runner: CommandRunner | None = None,
    herdr_timeout_s: float = DEFAULT_HERDR_TIMEOUT_S,
) -> tuple[ProgressSnapshot, dict[str, Path | None], list[str]]:
    """Execute one full tracker tick: scan, write atomic outputs, and notify if enabled."""
    root = Path(artifact_root)
    resolved_out = Path(out_dir) if out_dir is not None else (root / "reports" / "progress")

    snapshot = collect_progress(
        root,
        sweeps=sweeps,
        dataset_version=dataset_version,
        now=now,
        stale_after_s=stale_after_s,
        wsl_distro=wsl_distro,
        include_system_stats=include_system_stats,
        cmd_runner=cmd_runner,
    )
    outputs = write_progress_outputs(snapshot, resolved_out)

    sent: list[str] = []
    if notify_herdr:
        sent = dispatch_notifications(
            snapshot,
            target=notify_herdr,
            state_path=resolved_out / "tracker_state.json",
            runner=herdr_runner or cmd_runner,
            timeout_s=herdr_timeout_s,
        )

    return snapshot, outputs, sent
