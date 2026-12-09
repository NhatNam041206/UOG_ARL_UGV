"""Clip store for the Web Lab: webcam recordings and uploaded videos under `clips/`.

Layout of one clip (`clips/<id>/`):
  meta.json        name, notes, tags, source, fps, size, frame count, negative frames, runs
  raw.mp4          the raw clip (never overwritten by a run)
  thumb.jpg        first frame
  runs/<run_id>/   optional annotated render (overlay.mp4), per-frame results.jsonl, run.json

Deleting moves the whole clip folder into `clips/.trash/` (undo = move back). Webcam recording
opens the camera only through `capture_factory`, which the tests replace with a synthetic source.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.sinks.jsonl import frame_result_to_record
from leafbot.sinks.overlay import render_overlay
from leafbot.storage import atomic_write_bytes, atomic_write_json
from leafbot.web.services.lab_store import (
    TRASH_DIR_NAME,
    LabError,
    dir_usage_bytes,
    safe_child,
    slugify,
    unique_id,
    utc_now_iso,
    utc_stamp,
    validate_id,
    validate_name,
    validate_notes,
    validate_tags,
)

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
UPLOAD_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
FALLBACK_FPS = 10.0
_QUOTA_CHECK_EVERY = 30  # frames between quota checks while recording
_CaptureFactory = Callable[[Any], Any]


def _open_capture(device: Any) -> Any:  # pragma: no cover - real camera, never used in tests
    return cv2.VideoCapture(device)


def probe_video(path: Path) -> dict[str, Any]:
    """Read fps, size and the exact frame count of a video file (reads every frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise LabError(415, "The file could not be opened as a video.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = 0
        width = height = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frames == 0:
                height, width = frame.shape[:2]
            frames += 1
    finally:
        cap.release()
    if frames == 0 or width == 0:
        raise LabError(415, "The file contains no decodable video frames.")
    if fps <= 0:
        fps = FALLBACK_FPS
    return {
        "fps": round(fps, 3),
        "width": int(width),
        "height": int(height),
        "frames": int(frames),
        "duration_s": round(frames / fps, 3),
    }


def _write_thumbnail(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if ok:
        atomic_write_bytes(path, encoded.tobytes())


class _Recording:
    """One webcam recording thread; the camera is released in `finally`."""

    def __init__(
        self,
        store: ClipStore,
        clip_id: str,
        clip_dir: Path,
        device: Any,
        max_seconds: float | None,
        width: int | None,
        height: int | None,
        fps_hint: float | None,
    ) -> None:
        self.store = store
        self.clip_id = clip_id
        self.clip_dir = clip_dir
        self.device = device
        self.max_seconds = max_seconds
        self.width = width
        self.height = height
        self.fps_hint = fps_hint
        self.stop_event = threading.Event()
        self.error: str | None = None
        self.stop_reason: str | None = None
        self.thread = threading.Thread(target=self._run, name="leafbot-lab-record", daemon=True)

    def _run(self) -> None:
        cap = None
        writer = None
        frames = 0
        first: np.ndarray | None = None
        raw_path = self.clip_dir / "raw.mp4"
        try:
            cap = self.store._capture_factory(self.device)
            if not cap.isOpened():
                self.error = f"Camera {self.device!r} could not be opened."
                return
            if self.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            if self.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps_source = "camera"
            if fps <= 0:
                fps = float(self.fps_hint or FALLBACK_FPS)
                fps_source = "fallback"
            ok, frame = cap.read()
            if not ok:
                self.error = "The camera opened but delivered no frame."
                return
            first = frame.copy()
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (int(width), int(height))
            )
            self.store._recording_meta_update(
                self.clip_id, fps=fps, fps_source=fps_source, width=width, height=height
            )
            max_frames = int(self.max_seconds * fps) if self.max_seconds else None
            while True:
                if self.stop_event.is_set():
                    self.stop_reason = "stopped"
                    break
                if max_frames is not None and frames >= max_frames:
                    self.stop_reason = "max_seconds"
                    break
                writer.write(frame)
                frames += 1
                if frames % _QUOTA_CHECK_EVERY == 0:
                    used = self.store.usage_bytes()
                    if used >= self.store.quota_bytes:
                        self.stop_reason = "quota"
                        break
                ok, frame = cap.read()
                if not ok:
                    self.stop_reason = "camera_ended"
                    break
        except Exception as exc:  # the thread must not die silently with the camera open
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if first is not None:
                _write_thumbnail(self.clip_dir / "thumb.jpg", first)
            self.store._finish_recording(self.clip_id, frames, self.stop_reason, self.error)


class ClipStore:
    """Clip CRUD, webcam recording, uploads, trim, runs and negatives export."""

    def __init__(
        self,
        lab_root: Path,
        *,
        quota_bytes: int,
        capture_factory: _CaptureFactory | None = None,
    ) -> None:
        self.lab_root = Path(lab_root)
        self.dir = self.lab_root / "clips"
        self.trash_dir = self.dir / TRASH_DIR_NAME
        self.negatives_dir = self.lab_root / "negatives"
        self.snapshots_dir = self.lab_root / "snapshots"
        self.quota_bytes = int(quota_bytes)
        self._capture_factory: _CaptureFactory = capture_factory or _open_capture
        self._lock = threading.RLock()
        self._recording: _Recording | None = None
        self._run_threads: dict[str, threading.Thread] = {}

    # ----- storage -----------------------------------------------------------------------
    def usage_bytes(self) -> int:
        return (
            dir_usage_bytes(self.lab_root / "clips")
            + dir_usage_bytes(self.negatives_dir)
            + dir_usage_bytes(self.snapshots_dir)
        )

    def storage_summary(self) -> dict[str, Any]:
        used = self.usage_bytes()
        return {
            "quota_bytes": self.quota_bytes,
            "used_bytes": used,
            "percent": round(100.0 * used / self.quota_bytes, 2) if self.quota_bytes else None,
            "clips_bytes": dir_usage_bytes(self.dir),
            "negatives_bytes": dir_usage_bytes(self.negatives_dir),
            "snapshots_bytes": dir_usage_bytes(self.snapshots_dir),
            "privacy": (
                "Clips and snapshots stay on this machine and are git-ignored; never commit them."
            ),
        }

    def set_quota(self, quota_bytes: int) -> None:
        if quota_bytes <= 0:
            raise LabError(422, "quota must be positive.")
        self.quota_bytes = int(quota_bytes)

    def _clip_dir(self, clip_id: str) -> Path:
        return safe_child(self.dir, validate_id(clip_id))

    def _meta_path(self, clip_id: str) -> Path:
        return self._clip_dir(clip_id) / "meta.json"

    def _read_meta(self, clip_id: str) -> dict[str, Any]:
        path = self._meta_path(clip_id)
        if not path.is_file():
            raise LabError(404, f"Clip '{clip_id}' not found.")
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def _write_meta(self, clip_id: str, meta: dict[str, Any]) -> None:
        atomic_write_json(self._meta_path(clip_id), meta)

    def _exists(self, clip_id: str) -> bool:
        return self._meta_path(clip_id).is_file()

    def _recording_meta_update(self, clip_id: str, **fields: Any) -> None:
        with self._lock:
            meta = self._read_meta(clip_id)
            meta.update(fields)
            self._write_meta(clip_id, meta)

    def _finish_recording(
        self, clip_id: str, frames: int, stop_reason: str | None, error: str | None
    ) -> None:
        with self._lock:
            meta = self._read_meta(clip_id)
            fps = float(meta.get("fps") or FALLBACK_FPS)
            raw = self._clip_dir(clip_id) / "raw.mp4"
            meta.update(
                {
                    "status": "error" if error else "done",
                    "error": error,
                    "stop_reason": stop_reason,
                    "frames": int(frames),
                    "duration_s": round(frames / fps, 3) if fps else 0.0,
                    "size_bytes": raw.stat().st_size if raw.is_file() else 0,
                    "updated_utc": utc_now_iso(),
                }
            )
            self._write_meta(clip_id, meta)

    # ----- queries -----------------------------------------------------------------------
    def list_clips(self, query: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if self.dir.is_dir():
            for path in sorted(self.dir.iterdir()):
                if path.is_dir() and path.name != TRASH_DIR_NAME and _safe(path.name):
                    if (path / "meta.json").is_file():
                        rows.append(self._read_meta(path.name))
        if query:
            needle = query.strip().lower()
            rows = [
                r
                for r in rows
                if needle in str(r.get("name", "")).lower()
                or needle in str(r.get("notes", "")).lower()
                or any(needle in t.lower() for t in r.get("tags", []))
            ]
        return rows

    def get(self, clip_id: str) -> dict[str, Any]:
        return self._read_meta(clip_id)

    def raw_path(self, clip_id: str) -> Path:
        self._read_meta(clip_id)
        return self._clip_dir(clip_id) / "raw.mp4"

    def thumbnail_path(self, clip_id: str) -> Path:
        self._read_meta(clip_id)
        return self._clip_dir(clip_id) / "thumb.jpg"

    # ----- webcam recording --------------------------------------------------------------
    def recording_status(self) -> dict[str, Any]:
        with self._lock:
            rec = self._recording
            if rec is None:
                return {"recording": False}
            return {
                "recording": rec.thread.is_alive(),
                "clip_id": rec.clip_id,
                "error": rec.error,
                "stop_reason": rec.stop_reason,
            }

    def start_recording(
        self,
        *,
        device: Any = 0,
        max_seconds: float | None = None,
        name: Any = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        live_uses_camera: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._recording is not None and self._recording.thread.is_alive():
                raise LabError(409, "A recording is already running.")
            if live_uses_camera:
                raise LabError(409, "The live session is using a camera. Stop it first.")
            used = self.usage_bytes()
            if used >= self.quota_bytes:
                raise LabError(
                    507, f"Recording refused: storage quota reached ({used} bytes used)."
                )
            if max_seconds is not None and not (0 < max_seconds <= 3600):
                raise LabError(422, "max_seconds must be between 0 and 3600.")
            if isinstance(device, str) and device.strip().isdigit():
                device = int(device.strip())
            clean_name = validate_name(name) if name is not None else f"webcam {utc_stamp()}"
            clip_id = unique_id(slugify(clean_name, "webcam"), self._exists)
            clip_dir = self._clip_dir(clip_id)
            clip_dir.mkdir(parents=True, exist_ok=False)
            now = utc_now_iso()
            meta = {
                "id": clip_id,
                "name": clean_name,
                "notes": "",
                "tags": [],
                "source": "webcam",
                "camera_device": str(device),
                "status": "recording",
                "created_utc": now,
                "updated_utc": now,
                "negative_frames": [],
                "runs": [],
                "fps": None,
                "frames": 0,
                "duration_s": None,
                "width": None,
                "height": None,
                "size_bytes": 0,
            }
            self._write_meta(clip_id, meta)
            rec = _Recording(
                self,
                clip_id,
                clip_dir,
                device,
                max_seconds,
                width,
                height,
                fps,
            )
            self._recording = rec
            rec.thread.start()
            return {"clip_id": clip_id, "recording": True}

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            rec = self._recording
        if rec is None:
            return {"recording": False, "clip": None}
        rec.stop_event.set()
        rec.thread.join(timeout=15.0)
        if rec.thread.is_alive():
            raise LabError(500, "The recording thread did not stop within 15 s.")
        with self._lock:
            self._recording = None
        return {"recording": False, "clip": self.get(rec.clip_id)}

    def shutdown(self) -> None:
        """Stop any recording so the camera is released on application exit."""
        if self._recording is not None:
            try:
                self.stop_recording()
            except LabError:
                pass

    # ----- uploads, trim, edits, trash ---------------------------------------------------
    def create_from_file(
        self, src: Path, *, original_name: str, name: Any, notes: Any = None, tags: Any = None
    ) -> dict[str, Any]:
        """Register an already-written upload (`src` is inside the Lab root temp area)."""
        suffix = Path(original_name).suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            raise LabError(
                415, f"Unsupported video type '{suffix or '?'}'. Use mp4, avi, mov, mkv or webm."
            )
        clean_name = (
            validate_name(name) if name is not None else Path(original_name).stem[:80] or "upload"
        )
        probe = probe_video(src)
        with self._lock:
            clip_id = unique_id(slugify(clean_name, "clip"), self._exists)
            clip_dir = self._clip_dir(clip_id)
            clip_dir.mkdir(parents=True, exist_ok=False)
            shutil.move(str(src), str(clip_dir / "raw.mp4"))
            cap = cv2.VideoCapture(str(clip_dir / "raw.mp4"))
            ok, first = cap.read()
            cap.release()
            if ok:
                _write_thumbnail(clip_dir / "thumb.jpg", first)
            now = utc_now_iso()
            meta = {
                "id": clip_id,
                "name": clean_name,
                "notes": validate_notes(notes),
                "tags": validate_tags(tags),
                "source": "upload",
                "original_name": Path(original_name).name[:120],
                "status": "done",
                "created_utc": now,
                "updated_utc": now,
                "negative_frames": [],
                "runs": [],
                "size_bytes": (clip_dir / "raw.mp4").stat().st_size,
                **probe,
            }
            self._write_meta(clip_id, meta)
            return meta

    def update(self, clip_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            meta = self._read_meta(clip_id)
            if "name" in patch:
                meta["name"] = validate_name(patch["name"])
            if "notes" in patch:
                meta["notes"] = validate_notes(patch["notes"])
            if "tags" in patch:
                meta["tags"] = validate_tags(patch["tags"])
            meta["updated_utc"] = utc_now_iso()
            self._write_meta(clip_id, meta)
            return meta

    def trim(
        self, clip_id: str, *, start_frame: int, end_frame: int, name: Any = None
    ) -> dict[str, Any]:
        """Write frames [start_frame, end_frame) of a clip to a new clip (exact frame count)."""
        src_meta = self._read_meta(clip_id)
        total = int(src_meta.get("frames") or 0)
        if not (0 <= start_frame < end_frame <= total):
            raise LabError(422, f"Trim range must satisfy 0 <= start < end <= {total}.")
        clean_name = validate_name(name) if name is not None else f"{src_meta['name']} trim"
        with self._lock:
            new_id = unique_id(slugify(clean_name, "trim"), self._exists)
            new_dir = self._clip_dir(new_id)
            new_dir.mkdir(parents=True, exist_ok=False)
            cap = cv2.VideoCapture(str(self._clip_dir(clip_id) / "raw.mp4"))
            writer = None
            written = 0
            try:
                fps = float(src_meta["fps"])
                index = 0
                while True:
                    ok, frame = cap.read()
                    if not ok or index >= end_frame:
                        break
                    if index >= start_frame:
                        if writer is None:
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(
                                str(new_dir / "raw.mp4"),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                fps,
                                (int(w), int(h)),
                            )
                            _write_thumbnail(new_dir / "thumb.jpg", frame)
                        writer.write(frame)
                        written += 1
                    index += 1
            finally:
                cap.release()
                if writer is not None:
                    writer.release()
            if written != end_frame - start_frame:
                shutil.rmtree(new_dir, ignore_errors=True)
                raise LabError(
                    500, f"Trim wrote {written} frames, expected {end_frame - start_frame}."
                )
            now = utc_now_iso()
            meta = {
                "id": new_id,
                "name": clean_name,
                "notes": f"Trimmed from {clip_id} frames [{start_frame}, {end_frame}).",
                "tags": list(src_meta.get("tags", [])),
                "source": "trim",
                "parent": clip_id,
                "status": "done",
                "created_utc": now,
                "updated_utc": now,
                "negative_frames": [],
                "runs": [],
                "fps": fps,
                "fps_source": src_meta.get("fps_source", "file"),
                "width": src_meta.get("width"),
                "height": src_meta.get("height"),
                "frames": written,
                "duration_s": round(written / fps, 3),
                "size_bytes": (new_dir / "raw.mp4").stat().st_size,
            }
            self._write_meta(new_id, meta)
            return meta

    @property
    def incoming_dir(self) -> Path:
        """Staging folder for uploads (hidden from listings, counted in the quota)."""
        return self.dir / ".incoming"

    def trash(self, clip_id: str, *, confirm: bool) -> str:
        with self._lock:
            if not confirm:
                raise LabError(400, "Deleting a clip needs confirm=true.")
            self._read_meta(clip_id)
            trash_id = f"{clip_id}--{utc_stamp()}"
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            os.replace(self._clip_dir(clip_id), safe_child(self.trash_dir, trash_id))
            return trash_id

    def list_trash(self) -> list[dict[str, Any]]:
        if not self.trash_dir.is_dir():
            return []
        return [
            {"trash_id": p.name, "id": p.name.rsplit("--", 1)[0]}
            for p in sorted(self.trash_dir.iterdir())
            if p.is_dir()
        ]

    def restore(self, trash_id: str) -> dict[str, Any]:
        with self._lock:
            src = safe_child(self.trash_dir, trash_id)
            if not src.is_dir():
                raise LabError(404, "Trash item not found.")
            original = trash_id.rsplit("--", 1)[0]
            validate_id(original)
            if self._exists(original):
                raise LabError(409, f"Clip '{original}' already exists; cannot restore over it.")
            os.replace(src, self._clip_dir(original))
            return self._read_meta(original)

    # ----- negatives ---------------------------------------------------------------------
    def mark_negatives(
        self, clip_id: str, frames: list[int], *, replace: bool = False
    ) -> dict[str, Any]:
        with self._lock:
            meta = self._read_meta(clip_id)
            total = int(meta.get("frames") or 0)
            cleaned: set[int] = set(meta.get("negative_frames", [])) if not replace else set()
            for value in frames:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not (0 <= value < total)
                ):
                    raise LabError(422, f"Frame indices must be integers in [0, {total}).")
                cleaned.add(value)
            meta["negative_frames"] = sorted(cleaned)
            meta["updated_utc"] = utc_now_iso()
            self._write_meta(clip_id, meta)
            return meta

    def export_negatives(self, clip_id: str) -> dict[str, Any]:
        """Write marked frames as JPEGs and append them to `negatives/manifest.csv`."""
        with self._lock:
            meta = self._read_meta(clip_id)
            wanted = set(int(i) for i in meta.get("negative_frames", []))
            if not wanted:
                raise LabError(422, "No frames are marked as 'no leaf here' in this clip.")
            out_dir = safe_child(self.negatives_dir, "webcam", clip_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest = self.negatives_dir / "manifest.csv"
            new_manifest = not manifest.exists()
            cap = cv2.VideoCapture(str(self._clip_dir(clip_id) / "raw.mp4"))
            exported: list[str] = []
            try:
                index = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if index in wanted:
                        name = f"frame_{index:06d}.jpg"
                        target = out_dir / name
                        if not target.exists():
                            ok_enc, enc = cv2.imencode(".jpg", frame)
                            if ok_enc:
                                atomic_write_bytes(target, enc.tobytes())
                        exported.append(name)
                    index += 1
            finally:
                cap.release()
            with manifest.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                if new_manifest:
                    writer.writerow(["source", "clip_id", "frame_index", "file", "exported_utc"])
                for idx in sorted(wanted):
                    writer.writerow(
                        [
                            meta.get("source", "unknown"),
                            clip_id,
                            idx,
                            f"webcam/{clip_id}/frame_{idx:06d}.jpg",
                            utc_now_iso(),
                        ]
                    )
            return {"exported": len(exported), "dir": f"negatives/webcam/{clip_id}"}

    # ----- runs (profile on a clip) ------------------------------------------------------
    def start_run(
        self,
        clip_id: str,
        *,
        config: dict[str, Any],
        profile_id: str | None,
        pipeline_service: Any,
        display_mode: Any = None,
        show_labels: bool = True,
        show_masks: bool = True,
    ) -> dict[str, Any]:
        """Run a validated pipeline config over a clip in a background thread."""
        meta = self._read_meta(clip_id)
        run_id = f"run-{utc_stamp()}-{uuid.uuid4().hex[:6]}"
        owner = f"clip-run:{run_id}"
        pipeline_service.acquire_slot(owner)  # raises ModelBusyError (409) when busy
        try:
            raw_cfg = dict(config)
            raw_cfg["source"] = {"type": "video", "path": str(self.raw_path(clip_id))}
            raw_cfg["sinks"] = []
            raw_cfg["mode"] = "sync"
            cfg = PipelineConfig.model_validate(raw_cfg)
        except Exception:
            pipeline_service.release_slot(owner)
            raise
        run_dir = self._clip_dir(clip_id) / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        run = {
            "run_id": run_id,
            "profile_id": profile_id,
            "display_mode": display_mode if display_mode is not None else "passed+uncertain",
            "show_labels": bool(show_labels),
            "show_masks": bool(show_masks),
            "status": "running",
            "frames": 0,
            "error": None,
            "started_utc": utc_now_iso(),
            "finished_utc": None,
            "dir": f"runs/{run_id}",
        }
        with self._lock:
            meta.setdefault("runs", []).append(run)
            self._write_meta(clip_id, meta)

        def _work() -> None:
            self._run_pipeline(
                clip_id,
                run_id,
                cfg,
                run_dir,
                pipeline_service,
                owner,
                display_mode=display_mode,
                show_labels=show_labels,
                show_masks=show_masks,
            )

        thread = threading.Thread(target=_work, name=f"leafbot-lab-run-{run_id}", daemon=True)
        self._run_threads[run_id] = thread
        thread.start()
        return run

    def _run_pipeline(
        self,
        clip_id: str,
        run_id: str,
        cfg: PipelineConfig,
        run_dir: Path,
        pipeline_service: Any,
        owner: str,
        *,
        display_mode: Any = None,
        show_labels: bool = True,
        show_masks: bool = True,
    ) -> None:
        frames = 0
        error: str | None = None
        writer = None
        pipeline = None
        try:
            fps = float(self.get(clip_id).get("fps") or FALLBACK_FPS)
            pipeline = Pipeline(cfg, warmup_frames=0)
            with (run_dir / "results.jsonl").open("w", encoding="utf-8") as jf:
                for result in pipeline.iter_results():
                    jf.write(
                        json.dumps(frame_result_to_record(result), separators=(",", ":")) + "\n"
                    )
                    overlay = render_overlay(
                        result,
                        display_mode=display_mode,
                        show_labels=show_labels,
                        show_masks=show_masks,
                    )
                    if writer is None:
                        h, w = overlay.shape[:2]
                        writer = cv2.VideoWriter(
                            str(run_dir / "overlay.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (int(w), int(h)),
                        )
                    writer.write(overlay)
                    frames += 1
        except Exception as exc:
            error = str(exc)
        finally:
            if pipeline is not None:
                try:
                    pipeline.close()
                except Exception:
                    pass
            if writer is not None:
                writer.release()
            pipeline_service.unload_active_model()
            pipeline_service.release_slot(owner)
            with self._lock:
                meta = self._read_meta(clip_id)
                for item in meta.get("runs", []):
                    if item["run_id"] == run_id:
                        item.update(
                            {
                                "status": "error" if error else "done",
                                "frames": frames,
                                "error": error,
                                "finished_utc": utc_now_iso(),
                            }
                        )
                meta["updated_utc"] = utc_now_iso()
                self._write_meta(clip_id, meta)
            self._run_threads.pop(run_id, None)

    def wait_for_runs(self, timeout_s: float = 60.0) -> None:
        """Block until background runs finish (used by tests and shutdown)."""
        deadline = time.monotonic() + timeout_s
        for thread in list(self._run_threads.values()):
            thread.join(max(0.0, deadline - time.monotonic()))


def _safe(name: str) -> bool:
    try:
        validate_id(name)
    except LabError:
        return False
    return True
