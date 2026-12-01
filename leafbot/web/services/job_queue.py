"""In-process sequential background video job queue using the unified Pipeline (P8.1)."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from leafbot.core.pipeline import Pipeline
from leafbot.storage import atomic_write_json
from leafbot.web.services.pipeline_service import (
    MAX_VIDEO_UPLOAD_BYTES,
    ModelBusyError,
    PipelineService,
)


@dataclass
class VideoJob:
    """State and outputs of a single background video inference job."""

    job_id: str
    model_id: str
    filename: str
    input_path: Path
    output_dir: Path
    overrides: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued | running | done | failed
    frames_processed: int = 0
    total_frames: int = 0
    progress: float = 0.0
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_utc: str | None = None
    finished_utc: str | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None

    @property
    def video_path(self) -> Path:
        return self.output_dir / "overlay.mp4"

    @property
    def jsonl_path(self) -> Path:
        return self.output_dir / "results.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "filename": self.filename,
            "status": self.status,
            "frames_processed": self.frames_processed,
            "total_frames": self.total_frames,
            "progress": round(self.progress, 4),
            "created_utc": self.created_utc,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "summary": self.summary,
            "error": self.error,
            "video_url": f"/api/jobs/{self.job_id}/video" if self.status == "done" else None,
            "jsonl_url": (
                f"/api/jobs/{self.job_id}/results.jsonl" if self.status == "done" else None
            ),
        }


class VideoJobQueue:
    """Processes uploaded video jobs one at a time in a background worker thread."""

    def __init__(self, pipeline_service: PipelineService) -> None:
        self.pipeline_service = pipeline_service
        self._jobs: dict[str, VideoJob] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_loop, name="leafbot-video-jobs", daemon=True
        )
        self._worker.start()

    def submit(
        self,
        video_bytes: bytes,
        filename: str,
        model_id: str,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> VideoJob:
        """Validate upload size & model eligibility, persist upload, and enqueue the job."""
        if len(video_bytes) > MAX_VIDEO_UPLOAD_BYTES:
            raise OverflowError(
                f"Uploaded video '{filename}' exceeds the 500 MB limit ({len(video_bytes)} bytes)."
            )
        busy_owner = self.pipeline_service.slot_owner
        if busy_owner is not None:
            raise ModelBusyError(
                f"The model slot is busy ({busy_owner}). "
                "Wait for it to finish or stop the live session first."
            )
        # Validate model and overrides eagerly before queuing
        self.pipeline_service.build_pipeline_config(
            model_id,
            source={"type": "video", "path": ""},
            sinks=[],
            mode="sync",
            overrides=overrides,
        )

        job_id = uuid.uuid4().hex[:12]
        out_dir = self.pipeline_service.web_runs_dir() / "jobs" / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix.lower() or ".mp4"
        input_path = out_dir / f"input{suffix}"
        input_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(input_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()

        job = VideoJob(
            job_id=job_id,
            model_id=model_id,
            filename=filename,
            input_path=input_path,
            output_dir=out_dir,
            overrides=dict(overrides or {}),
            total_frames=max(0, total_frames),
        )
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job_id)
        return job

    def get(self, job_id: str) -> VideoJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Video job '{job_id}' not found.")
            return self._jobs[job_id]

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in reversed(list(self._jobs.values()))]

    def _run_one(self, job: VideoJob) -> None:
        owner = f"video:{job.job_id}"
        try:
            self.pipeline_service.acquire_slot(owner)
        except ModelBusyError as exc:
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.finished_utc = datetime.now(UTC).isoformat()
            return

        with self._lock:
            job.status = "running"
            job.started_utc = datetime.now(UTC).isoformat()

        try:
            self._process_job(job)
        finally:
            self.pipeline_service.release_slot(owner)

    def _process_job(self, job: VideoJob) -> None:
        # Unload any cached image model before loading the video job's Pipeline (1 model resident)
        self.pipeline_service.unload_active_model()

        t0 = time.perf_counter()
        total_leaves = 0
        rejected_leaves = 0
        conf_sum = 0.0
        conf_count = 0
        total_latency_ms = 0.0

        try:
            _, cfg = self.pipeline_service.build_pipeline_config(
                job.model_id,
                source={"type": "video", "path": str(job.input_path)},
                sinks=[
                    {"type": "jsonl", "path": str(job.output_dir), "filename": "results.jsonl"},
                    {
                        "type": "video_writer",
                        "path": str(job.output_dir),
                        "filename": "overlay.mp4",
                    },
                ],
                mode="sync",
                overrides=job.overrides,
            )
            pipeline = Pipeline(cfg, warmup_frames=0)
            try:
                for res in pipeline.iter_results():
                    total_leaves += len(res.detections)
                    total_latency_ms += float(res.timings_ms.get("total", 0.0))
                    for det in res.detections:
                        if det.status != "accepted":
                            rejected_leaves += 1
                        conf_val = det.score_cal if det.score_cal is not None else det.score_raw
                        conf_sum += float(conf_val)
                        conf_count += 1

                    with self._lock:
                        job.frames_processed += 1
                        if job.total_frames > 0:
                            job.progress = min(1.0, job.frames_processed / job.total_frames)
            finally:
                pipeline.close()
                del pipeline
                self.pipeline_service.unload_active_model()

            elapsed_s = max(1e-6, time.perf_counter() - t0)
            frames = job.frames_processed
            summary = {
                "frames_processed": frames,
                "total_leaves": total_leaves,
                "leaves_per_frame": round(total_leaves / frames, 4) if frames > 0 else 0.0,
                "mean_confidence": round(conf_sum / conf_count, 4) if conf_count > 0 else 0.0,
                "reject_rate": (
                    round(rejected_leaves / total_leaves, 4) if total_leaves > 0 else 0.0
                ),
                "fps": round(frames / elapsed_s, 2) if frames > 0 else 0.0,
                "avg_latency_ms": round(total_latency_ms / frames, 3) if frames > 0 else 0.0,
                "elapsed_s": round(elapsed_s, 3),
            }
            atomic_write_json(job.output_dir / "summary.json", summary)

            with self._lock:
                job.summary = summary
                job.total_frames = max(job.total_frames, frames)
                job.progress = 1.0
                job.status = "done"
                job.finished_utc = datetime.now(UTC).isoformat()
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.finished_utc = datetime.now(UTC).isoformat()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job_id is None:
                break
            try:
                job = self.get(job_id)
                self._run_one(job)
            finally:
                self._queue.task_done()

    def shutdown(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        self._worker.join(timeout=5.0)
