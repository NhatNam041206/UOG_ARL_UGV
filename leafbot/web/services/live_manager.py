"""Live streaming session manager with FPS-paced file playback, MJPEG, WS, and recording (P8.1)."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from leafbot.core.pipeline import Pipeline
from leafbot.sinks.jsonl import frame_result_to_record
from leafbot.sinks.overlay import render_overlay
from leafbot.sources.recorder import FrameRecorder
from leafbot.web.services.pacing import PacedSourceWrapper
from leafbot.web.services.pipeline_service import PipelineService


def parse_live_source_spec(spec: str, recordings_root: Path) -> dict[str, Any]:
    """Parse `camera:0`, `video:<path>`, or `replay:<session>` into a source config dict."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid source {spec!r}: expected 'camera:<id>', 'video:<path>', or 'replay:<dir>'."
        )
    src_type, raw_arg = spec.split(":", 1)
    src_type = src_type.strip()
    raw_arg = raw_arg.strip()
    if src_type not in {"camera", "video", "replay"} or not raw_arg:
        raise ValueError(
            f"Unsupported live source {spec!r}: use 'camera:<id>', 'video:<path>', "
            "or 'replay:<session>'."
        )
    if src_type == "camera":
        device: int | str = int(raw_arg) if raw_arg.isdigit() else raw_arg
        return {"type": "camera", "device": device}
    if src_type == "replay":
        candidate = Path(raw_arg)
        if not candidate.exists():
            rec_candidate = recordings_root / raw_arg
            if rec_candidate.exists():
                candidate = rec_candidate
        return {"type": "replay", "path": str(candidate)}
    return {"type": "video", "path": raw_arg}


class LiveSessionManager:
    """Manages one live perception session (MJPEG stream, WebSocket feed, optional recorder)."""

    def __init__(self, pipeline_service: PipelineService) -> None:
        self.pipeline_service = pipeline_service
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)

        self._active: bool = False
        self._source_spec: str | None = None
        self._model_id: str | None = None
        self._pipeline: Pipeline | None = None
        self._thread: threading.Thread | None = None
        self._error: str | None = None

        self._frame_seq: int = 0
        self._latest_jpeg: bytes | None = None
        self._latest_payload: dict[str, Any] | None = None
        self._live_fps: float = 0.0
        self._processed_frames: int = 0
        self._dropped_frames: int = 0

        # Recording state
        self._recorder: FrameRecorder | None = None
        self._recording_dir: Path | None = None

        # WebSocket subscribers: list of (loop, asyncio.Queue)
        self._ws_subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
        ] = []

    def start(
        self,
        source_spec: str,
        model_id: str,
        *,
        overrides: dict[str, Any] | None = None,
        max_frames: int | None = None,
        loop_video: bool = True,
        speed_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        """Stop any existing live session, unload cached model, and start a new live session."""
        self.stop()
        owner = f"live:{uuid.uuid4().hex[:8]}"
        # Enforce 1 resident model: claim the slot (ModelBusyError if an image/video job holds it)
        self.pipeline_service.acquire_slot(owner)
        try:
            self.pipeline_service.unload_active_model()

            recordings_root = self.pipeline_service.store.root / "recordings"
            src_cfg = parse_live_source_spec(source_spec, recordings_root)
            if max_frames is not None and src_cfg["type"] == "video":
                src_cfg["max_frames"] = int(max_frames)

            entry, cfg = self.pipeline_service.build_pipeline_config(
                model_id,
                source=src_cfg,
                sinks=[],
                mode="realtime",
                overrides=overrides,
            )

            pipeline = Pipeline(cfg, warmup_frames=0)
            # Review requirement: pace file-backed sources at native FPS inside web/services
            if src_cfg["type"] in {"video", "replay"}:
                should_loop = loop_video and max_frames is None
                pipeline.source = PacedSourceWrapper(
                    pipeline.source,
                    # Requests to Claude: Pipeline has no public stop_event yet (uses _stop_event)
                    stop_event=pipeline._stop_event,
                    fallback_fps=10.0,
                    loop=should_loop,
                    speed_multiplier=speed_multiplier,
                )
        except Exception:
            self.pipeline_service.release_slot(owner)
            raise

        with self._frame_cond:
            self._active = True
            self._source_spec = source_spec
            self._model_id = entry.id
            self._pipeline = pipeline
            self._error = None
            self._frame_seq = 0
            self._latest_jpeg = None
            self._latest_payload = None
            self._live_fps = 0.0
            self._processed_frames = 0
            self._dropped_frames = 0

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(pipeline, max_frames, owner),
                name="leafbot-live-session",
                daemon=True,
            )
            self._thread.start()

        return self.status()

    def _broadcast_ws(self, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._ws_subscribers)
        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put_nowait(target_q: asyncio.Queue[dict[str, Any]] = q) -> None:
                if target_q.full():
                    try:
                        target_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    target_q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put_nowait)
            except RuntimeError:
                pass

    def _run_loop(self, pipeline: Pipeline, max_frames: int | None, owner: str) -> None:
        prev_t = time.monotonic()
        try:
            for result in pipeline.iter_results(max_frames=max_frames):
                now = time.monotonic()
                dt = max(1e-6, now - prev_t)
                inst_fps = 1.0 / dt
                prev_t = now

                overlay = render_overlay(result)
                ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                jpeg_bytes = encoded.tobytes() if ok else b""

                record = frame_result_to_record(result)
                with self._frame_cond:
                    if self._recorder is not None:
                        try:
                            self._recorder.write(result.frame)
                        except Exception:
                            pass
                    self._live_fps = (
                        inst_fps
                        if self._processed_frames == 0
                        else 0.8 * self._live_fps + 0.2 * inst_fps
                    )
                    self._processed_frames = pipeline.processed_frames
                    self._dropped_frames = pipeline.dropped_frames
                    payload = {
                        **record,
                        "timings_ms": result.timings_ms,
                        "live_fps": round(self._live_fps, 2),
                        "dropped_frames": self._dropped_frames,
                        "model_id": self._model_id,
                        "recording": self._recorder is not None,
                    }
                    self._latest_jpeg = jpeg_bytes
                    self._latest_payload = payload
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

                self._broadcast_ws(payload)
        except Exception as exc:
            with self._frame_cond:
                self._error = str(exc)
                self._frame_cond.notify_all()
        finally:
            try:
                pipeline.close()
            except Exception:
                pass
            with self._frame_cond:
                self._stop_recording_locked()
                if self._pipeline is pipeline:
                    self._active = False
                    self._pipeline = None
                self._frame_cond.notify_all()
            self.pipeline_service.unload_active_model()
            self.pipeline_service.release_slot(owner)

    def stop(self) -> dict[str, Any]:
        """Stop the active live session and release resources cleanly."""
        with self._frame_cond:
            pipeline = self._pipeline
            thread = self._thread
            self._active = False
            self._stop_recording_locked()
            if pipeline is not None:
                pipeline.stop()
            self._frame_cond.notify_all()

        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

        with self._frame_cond:
            self._thread = None
            self._pipeline = None
        self.pipeline_service.unload_active_model()
        return self.status()

    def _stop_recording_locked(self) -> None:
        if self._recorder is not None:
            try:
                self._recorder.close()
            except Exception:
                pass
            self._recorder = None

    def set_recording(self, enabled: bool, *, session_id: str | None = None) -> dict[str, Any]:
        """Start or stop recording raw frames from the active live session."""
        with self._lock:
            if enabled:
                if not self._active:
                    raise RuntimeError("Cannot start recording: no active live session.")
                if self._recorder is None:
                    sid = session_id or datetime.now(UTC).strftime("live_%Y%m%d_%H%M%S")
                    out_dir = self.pipeline_service.store.root / "recordings" / sid
                    rec = FrameRecorder(out_dir)
                    rec.open()
                    self._recorder = rec
                    self._recording_dir = out_dir
            else:
                self._stop_recording_locked()

            return {
                "recording": self._recorder is not None,
                "recording_dir": str(self._recording_dir) if self._recording_dir else None,
                "frames_written": self._recorder.frames_written if self._recorder else 0,
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "source": self._source_spec,
                "model_id": self._model_id,
                "live_fps": round(self._live_fps, 2),
                "processed_frames": self._processed_frames,
                "dropped_frames": self._dropped_frames,
                "recording": self._recorder is not None,
                "recording_dir": str(self._recording_dir) if self._recording_dir else None,
                "error": self._error,
                "latest": self._latest_payload,
            }

    def iter_mjpeg(
        self, *, max_frames: int | None = None, timeout_s: float = 5.0
    ) -> Iterator[bytes]:
        """Yield multipart MJPEG boundary frames from the active live session."""
        last_seq = 0
        sent = 0
        while True:
            if max_frames is not None and sent >= max_frames:
                break
            with self._frame_cond:
                if self._frame_seq == last_seq:
                    if not self._active and self._latest_jpeg is None:
                        break
                    self._frame_cond.wait(timeout=timeout_s)
                if self._frame_seq == last_seq:
                    if not self._active:
                        break
                    continue
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq

            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    + jpeg
                    + b"\r\n"
                )
                sent += 1

    def subscribe_ws(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
        with self._lock:
            self._ws_subscribers.append((loop, q))
            if self._latest_payload is not None:
                try:
                    q.put_nowait(self._latest_payload)
                except asyncio.QueueFull:
                    pass
        return q

    def unsubscribe_ws(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._ws_subscribers = [item for item in self._ws_subscribers if item[1] is not q]
