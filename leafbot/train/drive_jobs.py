"""Google Drive job queue protocol, PAUSE/STOP control files, and runner status heartbeat.

Layout under `<DRIVE>/leafbot/` (`artifact_root`):
- `jobs/pending/*.json`  queued jobs awaiting atomic claim
- `jobs/running/*.json`  actively claimed job(s)
- `jobs/done/*.json`     completed jobs with summary metadata
- `jobs/failed/*.json`   failed jobs with error details
- `status/runner.json`   runner state, current job, last poll UTC, GPU name, free VRAM
- `control/PAUSE`        graceful pause at epoch end / between runs (re-queues interrupted job)
- `control/STOP`         graceful stop at epoch end / between runs (runner exits cleanly)
"""

from __future__ import annotations

import os
import re
import socket
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from leafbot.core.config import StrictConfig
from leafbot.storage import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_text,
    read_json_tolerant,
)
from leafbot.train.colab_gate import enforce_training_gate, probe_cuda_gpu
from leafbot.train.run_state import DEFAULT_HEARTBEAT_INTERVAL_SECONDS

JobState = Literal["pending", "running", "done", "failed"]
RunnerState = Literal["idle", "running", "paused", "stopped", "error"]
ControlSignal = Literal["PAUSE", "STOP"]

CONTROL_PAUSE_FILE = "PAUSE"
CONTROL_STOP_FILE = "STOP"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def read_control_signal(artifact_root: str | Path) -> ControlSignal | None:
    """Check `<artifact_root>/control/STOP` then `PAUSE`; `STOP` takes precedence."""
    ctrl_dir = Path(artifact_root) / "control"
    if (ctrl_dir / CONTROL_STOP_FILE).exists():
        return "STOP"
    if (ctrl_dir / CONTROL_PAUSE_FILE).exists():
        return "PAUSE"
    return None


def write_control_signal(
    artifact_root: str | Path,
    signal: ControlSignal,
    *,
    note: str = "",
) -> Path:
    """Atomically create `<artifact_root>/control/<PAUSE|STOP>`."""
    ctrl_dir = Path(artifact_root) / "control"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    body = f"{signal} {_utc_now_iso()}" + (f"\n{note}\n" if note else "\n")
    return atomic_write_text(ctrl_dir / signal, body)


def clear_control_signal(artifact_root: str | Path, signal: ControlSignal) -> bool:
    """Remove `<artifact_root>/control/<PAUSE|STOP>` if present; return True if removed."""
    target = Path(artifact_root) / "control" / signal
    if target.exists():
        target.unlink()
        return True
    return False


def normalize_cross_platform_path(
    raw_path: str | Path,
    *,
    artifact_root: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve Windows, WSL (`/mnt/<drive>`), and Colab (`/content/...`) path forms locally."""
    text = str(raw_path).strip()
    if not text:
        return Path(text)

    posix_text = text.replace("\\", "/")

    # Translate Colab Drive paths into the local synced artifact_root when provided.
    if artifact_root is not None:
        colab_drive_prefix = "/content/drive/MyDrive/leafbot/"
        if posix_text.startswith(colab_drive_prefix):
            rel = posix_text[len(colab_drive_prefix) :]
            return Path(artifact_root) / Path(*rel.split("/"))

    # Translate Colab unpacked repo paths into the local repo_root when provided.
    if repo_root is not None:
        colab_repo_prefix = "/content/leafbot-vision/"
        if posix_text.startswith(colab_repo_prefix):
            rel = posix_text[len(colab_repo_prefix) :]
            return Path(repo_root) / Path(*rel.split("/"))

    # On Windows, translate `/mnt/<drive>/...` to `<DRIVE>:/...`.
    if os.name == "nt":
        m_wsl = re.match(r"^/mnt/([a-zA-Z])/(.*)$", posix_text)
        if m_wsl:
            return Path(f"{m_wsl.group(1).upper()}:/{m_wsl.group(2)}")
        return Path(text)

    # On POSIX/WSL, translate `<DRIVE>:/...` or `<DRIVE>:\...` to `/mnt/<drive>/...` if mounted.
    m_win = re.match(r"^([a-zA-Z]):[\\/](.*)$", text)
    if m_win:
        drive_letter = m_win.group(1).lower()
        rest = m_win.group(2).replace("\\", "/")
        candidate = Path(f"/mnt/{drive_letter}/{rest}")
        if Path(f"/mnt/{drive_letter}").is_dir():
            return candidate
        if artifact_root is not None:
            # Fallback: extract relative suffix after `leafbot/` if present in a synced Drive path.
            marker = "/leafbot/"
            lower_rest = f"/{rest}".lower()
            idx = lower_rest.find(marker)
            if idx != -1:
                rel_after = rest[idx + len(marker) - 1 :]
                return Path(artifact_root) / Path(*rel_after.split("/"))
        return Path(posix_text)

    return Path(posix_text)


class DriveJobSpec(StrictConfig):
    """Strict job specification submitted into `<DRIVE>/leafbot/jobs/pending/*.json`."""

    job_id: str = Field(default_factory=lambda: f"job_{uuid.uuid4().hex[:10]}")
    sweep: str
    dataset_version: str | None = None
    data_yaml: str | None = None
    coco_val: str | None = None
    images_root: str | None = None
    max_hours: float | None = None
    batch: int | str | None = None
    workers: int | None = None
    device: str | None = None
    retry_failed: bool = False
    export_onnx: bool = True
    register_model: bool = True
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    stop_after_epoch: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class DriveJobRecord(BaseModel):
    """Persisted Drive job file across `pending`, `running`, `done`, and `failed` folders."""

    job_id: str
    sweep: str
    dataset_version: str | None = None
    data_yaml: str | None = None
    coco_val: str | None = None
    images_root: str | None = None
    max_hours: float | None = None
    batch: int | str | None = None
    workers: int | None = None
    device: str | None = None
    retry_failed: bool = False
    export_onnx: bool = True
    register_model: bool = True
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    stop_after_epoch: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    state: JobState = "pending"
    created_utc: str = Field(default_factory=_utc_now_iso)
    claimed_utc: str | None = None
    finished_utc: str | None = None
    runner_id: str | None = None
    attempts: int = 0
    interrupted_reason: str | None = None
    error: str | None = None
    result_summary: dict[str, Any] | None = None

    @classmethod
    def from_spec(cls, spec: DriveJobSpec) -> DriveJobRecord:
        return cls(**spec.model_dump())


class RunnerStatus(BaseModel):
    """Persisted runner heartbeat at `<DRIVE>/leafbot/status/runner.json`."""

    state: RunnerState
    current_job: str | None = None
    current_run_id: str | None = None
    last_poll_utc: str = Field(default_factory=_utc_now_iso)
    gpu_name: str | None = None
    free_vram_mb: float | None = None
    total_vram_mb: float | None = None
    runner_id: str = "colab-runner"
    control_signal: ControlSignal | None = None
    message: str | None = None


class DriveJobQueue:
    """Atomic file-based job queue and runner status store under `<DRIVE>/leafbot`."""

    def __init__(self, artifact_root: str | Path) -> None:
        self.store = ArtifactStore(artifact_root)
        self.root = self.store.root

    def ensure_layout(self) -> None:
        """Create `jobs/{pending,running,done,failed}`, `status/`, and `control/`."""
        for st in ("pending", "running", "done", "failed"):
            self.store.jobs_dir(st).mkdir(parents=True, exist_ok=True)
        self.store.runner_status_path().parent.mkdir(parents=True, exist_ok=True)
        self.store.control_dir().mkdir(parents=True, exist_ok=True)

    def submit_job(self, spec: DriveJobSpec) -> Path:
        """Atomically enqueue `spec` into `jobs/pending/<job_id>.json`."""
        self.ensure_layout()
        record = DriveJobRecord.from_spec(spec)
        dest = self.store.jobs_dir("pending") / f"{record.job_id}.json"
        if dest.exists():
            raise FileExistsError(f"Pending job already exists: {dest}")
        return atomic_write_json(dest, record.model_dump(mode="json"))

    def list_jobs(self, state: JobState) -> list[Path]:
        """Return sorted non-hidden `*.json` job files in `jobs/<state>/`."""
        folder = self.store.jobs_dir(state)
        if not folder.is_dir():
            return []
        return sorted(
            p for p in folder.glob("*.json") if p.is_file() and not p.name.startswith(".")
        )

    def read_job_tolerant(self, path: str | Path) -> DriveJobRecord | None:
        """Read and validate a job JSON file, tolerating partial/truncated files."""
        raw = read_json_tolerant(path)
        if raw is None:
            return None
        try:
            return DriveJobRecord.model_validate(raw)
        except Exception:
            return None

    def claim_next_job(self, runner_id: str) -> tuple[DriveJobRecord, Path] | None:
        """Atomically claim the next pending job by rename; safe under concurrent workers.

        Uses a unique per-worker intermediate rename target so only ONE worker can ever win
        `os.rename(pending_path, claim_tmp)` even across POSIX and Windows filesystems.
        """
        self.ensure_layout()
        running_dir = self.store.jobs_dir("running")
        for pending_path in self.list_jobs("pending"):
            claim_token = f"{runner_id}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            claim_tmp = running_dir / f".claim.{pending_path.name}.{claim_token}"
            try:
                os.rename(pending_path, claim_tmp)
            except (FileNotFoundError, FileExistsError, PermissionError, OSError):
                # Another worker claimed it first or Drive sync transiently locked it.
                continue

            raw = read_json_tolerant(claim_tmp)
            if raw is None:
                # Partial/unreadable job file: move into failed so it does not block the queue.
                failed_path = self.store.jobs_dir("failed") / pending_path.name
                try:
                    os.replace(claim_tmp, failed_path)
                except OSError:
                    pass
                continue

            try:
                record = DriveJobRecord.model_validate(raw)
            except Exception as exc:
                failed_path = self.store.jobs_dir("failed") / pending_path.name
                atomic_write_json(
                    failed_path,
                    {
                        "job_id": pending_path.stem,
                        "raw": raw,
                        "state": "failed",
                        "error": f"Invalid job schema: {exc}",
                        "finished_utc": _utc_now_iso(),
                    },
                )
                claim_tmp.unlink(missing_ok=True)
                continue

            claimed = record.model_copy(
                update={
                    "state": "running",
                    "claimed_utc": _utc_now_iso(),
                    "finished_utc": None,
                    "runner_id": runner_id,
                    "attempts": record.attempts + 1,
                    "interrupted_reason": None,
                    "error": None,
                }
            )
            running_path = running_dir / f"{claimed.job_id}.json"
            atomic_write_json(running_path, claimed.model_dump(mode="json"))
            claim_tmp.unlink(missing_ok=True)
            return claimed, running_path

        return None

    def finish_job(
        self,
        record: DriveJobRecord,
        running_path: Path,
        *,
        target_state: Literal["done", "failed", "pending"],
        error: str | None = None,
        interrupted_reason: str | None = None,
        result_summary: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically move a claimed running job to `done`, `failed`, or back to `pending`."""
        self.ensure_layout()
        updated = record.model_copy(
            update={
                "state": target_state,
                "finished_utc": _utc_now_iso() if target_state in ("done", "failed") else None,
                "error": error,
                "interrupted_reason": interrupted_reason,
                "result_summary": result_summary,
            }
        )
        dest = self.store.jobs_dir(target_state) / f"{updated.job_id}.json"
        atomic_write_json(dest, updated.model_dump(mode="json"))
        if running_path.exists() and running_path.resolve() != dest.resolve():
            running_path.unlink(missing_ok=True)
        return dest

    def write_runner_status(self, status: RunnerStatus) -> Path:
        """Atomically write `<DRIVE>/leafbot/status/runner.json` with size verification."""
        self.ensure_layout()
        return atomic_write_json(self.store.runner_status_path(), status.model_dump(mode="json"))

    def read_runner_status(self) -> RunnerStatus | None:
        """Read `<DRIVE>/leafbot/status/runner.json`, tolerating partial/truncated files."""
        raw = read_json_tolerant(self.store.runner_status_path())
        if raw is None:
            return None
        try:
            return RunnerStatus.model_validate(raw)
        except Exception:
            return None


class DriveJobRunner:
    """Polls `<DRIVE>/leafbot/jobs/pending/`, runs training queues, honors PAUSE/STOP."""

    def __init__(
        self,
        artifact_root: str | Path,
        *,
        repo_root: str | Path | None = None,
        runner_id: str | None = None,
        poll_interval_s: float = 30.0,
        cuda_probe_fn: Callable[[], dict[str, Any]] | None = None,
        enforce_gate: bool = True,
    ) -> None:
        self.queue = DriveJobQueue(artifact_root)
        self.store = self.queue.store
        self.repo_root = (
            Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        )
        self.runner_id = runner_id or f"{socket.gethostname()}-{os.getpid()}"
        self.poll_interval_s = float(poll_interval_s)
        self.cuda_probe_fn = cuda_probe_fn or probe_cuda_gpu
        self.enforce_gate = enforce_gate

    def _publish_status(
        self,
        state: RunnerState,
        *,
        current_job: str | None = None,
        current_run_id: str | None = None,
        control_signal: ControlSignal | None = None,
        message: str | None = None,
    ) -> RunnerStatus:
        gpu = self.cuda_probe_fn()
        status = RunnerStatus(
            state=state,
            current_job=current_job,
            current_run_id=current_run_id,
            last_poll_utc=_utc_now_iso(),
            gpu_name=gpu.get("gpu_name"),
            free_vram_mb=gpu.get("free_vram_mb"),
            total_vram_mb=gpu.get("total_vram_mb"),
            runner_id=self.runner_id,
            control_signal=control_signal,
            message=message,
        )
        self.queue.write_runner_status(status)
        return status

    def _resolve_sweep_path(self, raw_sweep: str) -> Path:
        candidate = normalize_cross_platform_path(
            raw_sweep, artifact_root=self.store.root, repo_root=self.repo_root
        )
        if candidate.is_file():
            return candidate
        if not candidate.is_absolute():
            rel_repo = self.repo_root / candidate
            if rel_repo.is_file():
                return rel_repo
            rel_sweeps = self.repo_root / "configs" / "sweeps" / f"{raw_sweep}.yaml"
            if rel_sweeps.is_file():
                return rel_sweeps
            rel_art = self.store.root / candidate
            if rel_art.is_file():
                return rel_art
        raise FileNotFoundError(f"Sweep file for job not found: {raw_sweep!r}")

    def _resolve_optional_path(self, raw: str | None) -> Path | None:
        if not raw:
            return None
        p = normalize_cross_platform_path(
            raw, artifact_root=self.store.root, repo_root=self.repo_root
        )
        if not p.is_absolute() and not p.exists():
            art_p = self.store.root / p
            if art_p.exists():
                return art_p
        return p

    def run_once(self) -> dict[str, Any]:
        """Execute one poll/claim/run cycle and update `status/runner.json`."""
        from leafbot.train.queue import run_queue

        self.queue.ensure_layout()
        signal = read_control_signal(self.store.root)
        if signal == "STOP":
            self._publish_status("stopped", control_signal="STOP", message="STOP file detected")
            return {"action": "stopped", "control_signal": "STOP"}
        if signal == "PAUSE":
            self._publish_status("paused", control_signal="PAUSE", message="PAUSE file detected")
            return {"action": "paused", "control_signal": "PAUSE"}

        claimed = self.queue.claim_next_job(self.runner_id)
        if claimed is None:
            self._publish_status("idle", message="No pending jobs")
            return {"action": "idle"}

        record, running_path = claimed
        self._publish_status(
            "running",
            current_job=record.job_id,
            message=f"Running sweep {record.sweep}",
        )

        if self.enforce_gate:
            try:
                enforce_training_gate(self.store.root)
            except Exception as exc:
                self.queue.finish_job(
                    record,
                    running_path,
                    target_state="failed",
                    error=str(exc),
                )
                self._publish_status("error", current_job=record.job_id, message=str(exc))
                raise

        try:
            sweep_path = self._resolve_sweep_path(record.sweep)
            data_yaml_p = self._resolve_optional_path(record.data_yaml)
            coco_val_p = self._resolve_optional_path(record.coco_val)
            images_root_p = self._resolve_optional_path(record.images_root)

            def _hb() -> None:
                self._publish_status(
                    "running",
                    current_job=record.job_id,
                    control_signal=read_control_signal(self.store.root),
                )

            summary = run_queue(
                sweep_path,
                store=self.store,
                dataset_version=record.dataset_version,
                data_yaml=str(data_yaml_p) if data_yaml_p is not None else None,
                batch=record.batch,
                workers=record.workers,
                device=record.device,
                retry_failed=record.retry_failed,
                max_hours=record.max_hours,
                coco_val_json=coco_val_p,
                images_root=images_root_p,
                export_onnx=record.export_onnx,
                register_model=record.register_model,
                stop_after_epoch=record.stop_after_epoch,
                heartbeat_interval_s=record.heartbeat_interval_s,
                should_stop=lambda: read_control_signal(self.store.root),
                on_heartbeat=_hb,
                check_control_files=True,
            )
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                self.queue.finish_job(
                    record,
                    running_path,
                    target_state="pending",
                    interrupted_reason="KeyboardInterrupt",
                )
                self._publish_status(
                    "stopped",
                    current_job=record.job_id,
                    message="Interrupted by KeyboardInterrupt; job re-queued",
                )
                raise
            self.queue.finish_job(
                record,
                running_path,
                target_state="failed",
                error=str(exc),
            )
            self._publish_status("error", current_job=record.job_id, message=str(exc))
            return {"action": "failed", "job_id": record.job_id, "error": str(exc)}

        ctrl_after = summary.get("stopped_by_control") or read_control_signal(self.store.root)
        any_interrupted = any(r.get("status") == "interrupted" for r in summary.get("runs", []))
        if ctrl_after or summary.get("stopped_by_time_budget") or any_interrupted:
            reason = str(
                ctrl_after
                or ("time_budget" if summary.get("stopped_by_time_budget") else "interrupted")
            )
            self.queue.finish_job(
                record,
                running_path,
                target_state="pending",
                interrupted_reason=reason,
                result_summary=summary,
            )
            next_state: RunnerState = (
                "stopped"
                if ctrl_after == "STOP"
                else ("paused" if ctrl_after == "PAUSE" else "idle")
            )
            self._publish_status(
                next_state,
                current_job=None,
                control_signal=ctrl_after if ctrl_after in ("PAUSE", "STOP") else None,
                message=f"Job {record.job_id} interrupted ({reason}) and re-queued",
            )
            return {
                "action": "interrupted",
                "job_id": record.job_id,
                "reason": reason,
                "summary": summary,
            }

        self.queue.finish_job(
            record,
            running_path,
            target_state="done",
            result_summary=summary,
        )
        self._publish_status("idle", current_job=None, message=f"Completed job {record.job_id}")
        return {"action": "done", "job_id": record.job_id, "summary": summary}

    def run_loop(
        self,
        *,
        max_polls: int | None = None,
        max_jobs: int | None = None,
        stop_when_idle: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[dict[str, Any]]:
        """Poll for jobs until `STOP`, `max_polls`, `max_jobs`, or `stop_when_idle`."""
        events: list[dict[str, Any]] = []
        polls = 0
        jobs_done = 0
        while True:
            if max_polls is not None and polls >= max_polls:
                break
            polls += 1
            ev = self.run_once()
            events.append(ev)
            action = ev.get("action")
            if action == "stopped":
                break
            if action in ("done", "failed"):
                jobs_done += 1
                if max_jobs is not None and jobs_done >= max_jobs:
                    break
            elif action == "interrupted":
                if ev.get("reason") == "STOP":
                    break
                if max_polls is not None and polls >= max_polls:
                    break
                sleep_fn(self.poll_interval_s)
            elif action == "idle":
                if stop_when_idle:
                    break
                if max_polls is not None and polls >= max_polls:
                    break
                sleep_fn(self.poll_interval_s)
            elif action == "paused":
                if max_polls is not None and polls >= max_polls:
                    break
                sleep_fn(self.poll_interval_s)
        return events
