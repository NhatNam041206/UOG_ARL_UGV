"""Live streaming session manager with FPS-paced file playback, MJPEG, WS, and recording (P8.1)."""

from __future__ import annotations

import asyncio
import copy
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from leafbot.confidence.reject import RejectPolicy, apply_confidence_and_reject
from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import DETECTORS, GUARDS, TRACKERS
from leafbot.core.types import Detection, Frame, FrameResult
from leafbot.postprocess.filters import apply_postprocess
from leafbot.sinks.jsonl import frame_result_to_record
from leafbot.sinks.overlay import VALID_DISPLAY_MODES, DisplayMode, render_overlay
from leafbot.sources.recorder import FrameRecorder
from leafbot.web.services.lab_models import (
    apply_model_override,
    check_model_mismatch,
    describe_actual_detector,
    resolve_models_dir,
)
from leafbot.web.services.lab_store import utc_now_iso
from leafbot.web.services.pacing import PacedSourceWrapper
from leafbot.web.services.pipeline_service import PipelineService

# Stages whose change needs a restart of the live session (not a frame-boundary swap).
RESTART_FIELDS: tuple[str, ...] = (
    "source",
    "preprocess",
    "roi",
    "mode",
    "confidence.calibrator",
    "level",
    "classifier",
    "segmenter",
    "health",
)


def _dotted_get(data: dict[str, Any], dotted: str) -> Any:
    cursor: Any = data
    for part in dotted.split("."):
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(part)
    return cursor


def restart_fields(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Return the restart-only fields whose values differ between two config dumps."""
    return [f for f in RESTART_FIELDS if _dotted_get(old, f) != _dotted_get(new, f)]


# Detector fields that can be updated in place without reloading model weights.
DETECTOR_HOT_PARAMS: frozenset[str] = frozenset({"conf", "iou", "max_det"})

# Supported auto-hold event rules (off by default).
VALID_AUTO_HOLD_MODES: frozenset[str] = frozenset(
    {"off", "first_rejected", "any_uncertain", "zero_after_n"}
)


def evaluate_auto_hold_trigger(
    mode: str,
    detections: list[Detection],
    *,
    positive_streak: int,
    min_streak: int,
) -> tuple[bool, int]:
    """Evaluate whether a frame should trigger auto-hold and return `(should_hold, next_streak)`."""
    if mode == "off":
        return False, 0
    if mode == "first_rejected":
        return any(d.status == "rejected" for d in detections), positive_streak
    if mode == "any_uncertain":
        return any(d.status == "uncertain" for d in detections), positive_streak
    if mode == "zero_after_n":
        if detections:
            return False, positive_streak + 1
        if positive_streak >= max(1, int(min_streak)):
            return True, 0
        return False, 0
    return False, 0


def _detector_needs_reload(old_det: dict[str, Any], new_det: dict[str, Any]) -> bool:
    """Return True if detector changes require reloading weights/session."""
    old_struct = {k: v for k, v in old_det.items() if k not in DETECTOR_HOT_PARAMS}
    new_struct = {k: v for k, v in new_det.items() if k not in DETECTOR_HOT_PARAMS}
    return old_struct != new_struct


def compute_score_histogram(scores: list[float] | deque[float]) -> dict[str, Any]:
    """Compute a cheap 10-bin histogram over calibrated detection scores in [0, 1]."""
    bins = [0] * 10
    for s in scores:
        val = max(0.0, min(1.0, float(s)))
        idx = min(9, int(val * 10.0))
        bins[idx] += 1
    return {
        "edges": [round(i * 0.1, 1) for i in range(11)],
        "counts": bins,
        "total": sum(bins),
    }


def relabel_frame_result(
    base_result: FrameResult,
    cfg: PipelineConfig,
    *,
    calibrator: Any | None = None,
) -> FrameResult:
    """Re-apply decision stages (conf floor, NMS, accept_threshold, guard) on a cached frame."""
    frame_copy = Frame(
        image=base_result.frame.image,
        frame_id=base_result.frame.frame_id,
        timestamp=base_result.frame.timestamp,
        session_id=base_result.frame.session_id,
        camera_id=base_result.frame.camera_id,
        meta=copy.deepcopy(base_result.frame.meta),
    )
    det_conf = getattr(cfg.detector, "conf", None)
    cloned: list[Detection] = []
    for d in base_result.detections:
        if det_conf is not None and float(d.score_raw) < float(det_conf):
            continue
        cloned.append(
            Detection(
                box_xyxy=d.box_xyxy,
                score_raw=float(d.score_raw),
                score_cal=d.score_cal,
                mask=d.mask,
                track_id=d.track_id,
                truncated=d.truncated,
                status="accepted",
                reject_reason=None,
                species=d.species,
                mask_result=d.mask_result,
                health=d.health,
                heavy_cache_age=d.heavy_cache_age,
            )
        )

    dets = apply_postprocess(cloned, frame_copy, cfg.postprocess)
    policy = RejectPolicy(accept_threshold=float(cfg.confidence.accept_threshold))
    dets, frame_status, frame_reason = apply_confidence_and_reject(
        dets,
        frame_copy,
        cfg.confidence,
        calibrator=calibrator,
        reject_policy=policy,
        tracker=None,
    )
    if cfg.guard.enabled:
        guard = GUARDS.create(cfg.guard.type, cfg.guard)
        dets = guard.evaluate(dets, frame_copy)

    return FrameResult(
        frame=frame_copy,
        detections=dets,
        frame_status=frame_status,
        frame_reject_reason=frame_reason,
        timings_ms=dict(base_result.timings_ms),
        backend=base_result.backend,
        crops=list(base_result.crops),
        level=base_result.level,
        classifier_name=base_result.classifier_name,
        segmenter_name=base_result.segmenter_name,
        health_name=base_result.health_name,
    )


def hot_apply_pipeline(
    pipeline: Pipeline,
    cfg: PipelineConfig,
    *,
    update_detector_cfg: bool = True,
) -> None:
    """Swap the stateful and parameter-only stages of a running pipeline between frames.

    The tracker and guard are rebuilt (their per-track state resets), detector hot params
    (`conf`, `iou`, `max_det`) are updated in place without reloading weights when the detector
    config type matches, the reject policy is recomputed, and postprocess/crops/confidence values
    are read from `cfg` on the next frame. Call only from the thread that runs the pipeline.
    """
    if update_detector_cfg and hasattr(pipeline.detector, "cfg"):
        if type(pipeline.detector.cfg) is type(cfg.detector):
            pipeline.detector.cfg = cfg.detector
    pipeline.cfg = cfg
    pipeline.tracker = TRACKERS.create(cfg.tracker.type, cfg.tracker)
    pipeline.guard = GUARDS.create(cfg.guard.type, cfg.guard)
    pipeline.reject_policy = pipeline._build_reject_policy()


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

    def __init__(
        self,
        pipeline_service: PipelineService,
        *,
        models_dir: Path | None = None,
    ) -> None:
        self.pipeline_service = pipeline_service
        self.models_dir: Path = resolve_models_dir(models_dir)
        # Web Lab hook: maps Lab-only source specs (e.g. "clip:<id>") to live source specs.
        self.source_resolver: Callable[[str], str] | None = None
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)

        self._active: bool = False
        self._source_spec: str | None = None
        self._model_id: str | None = None
        self._pipeline: Pipeline | None = None
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._config_dump: dict[str, Any] | None = None
        self._pending_apply: tuple[str, dict[str, Any]] | None = None
        self._last_apply: dict[str, Any] | None = None

        self._frame_seq: int = 0
        self._latest_jpeg: bytes | None = None
        self._latest_result: Any = None
        self._latest_raw_result: Any = None
        self._latest_payload: dict[str, Any] | None = None
        self._live_fps: float = 0.0
        self._processed_frames: int = 0
        self._dropped_frames: int = 0
        self._pacing: str = "realtime"
        self._display_mode: DisplayMode = "passed+uncertain"
        self._show_labels: bool = True
        self._show_masks: bool = True
        self._raw_overlay: bool = False
        self._overlay_rev: int = 0
        self._detector_reload_count: int = 0
        self._score_history: deque[float] = deque(maxlen=300)
        self._paced_wrapper: PacedSourceWrapper | None = None

        # Hold (freeze) & auto-hold state
        self._held: bool = False
        self._hold_reason: str | None = None
        self._held_at_utc: str | None = None
        self._held_raw_result: FrameResult | None = None
        self._held_result: FrameResult | None = None
        self._auto_hold_mode: str = "off"
        self._auto_hold_min_streak: int = 3
        self._positive_det_streak: int = 0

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
        full_config: dict[str, Any] | None = None,
        pacing: str = "realtime",
        raw_overlay: bool | None = None,
        display_mode: DisplayMode | None = None,
        show_labels: bool | None = None,
        show_masks: bool | None = None,
    ) -> dict[str, Any]:
        """Stop any existing live session, unload cached model, and start a new live session.

        `full_config` (Web Lab) is a complete pipeline config; it is validated here, its source
        is replaced by `source_spec`. For file-backed Lab replay (`video:` / `replay:`), `mode`
        is set to `"sync"` with `PacedSourceWrapper` so `pacing="fast"` is truly unpaced and
        `pause()`/`step()` advance exact single frames with zero dropped frames.
        """
        self.stop()
        owner = f"live:{uuid.uuid4().hex[:8]}"
        # Enforce 1 resident model: claim the slot (ModelBusyError if an image/video job holds it)
        self.pipeline_service.acquire_slot(owner)
        paced_wrapper: PacedSourceWrapper | None = None
        try:
            self.pipeline_service.unload_active_model()

            recordings_root = self.pipeline_service.store.root / "recordings"
            src_cfg = parse_live_source_spec(self.resolve_source(source_spec), recordings_root)
            if max_frames is not None and src_cfg["type"] == "video":
                src_cfg["max_frames"] = int(max_frames)

            is_file_source = src_cfg["type"] in {"video", "replay"}
            unpaced = pacing == "fast"

            if full_config is None:
                entry, cfg = self.pipeline_service.build_pipeline_config(
                    model_id,
                    source=src_cfg,
                    sinks=[],
                    mode="realtime",
                    overrides=overrides,
                )
                resolved_model_id = entry.id
            else:
                raw = copy.deepcopy(full_config)
                if model_id and str(model_id).strip():
                    clean_mid = str(model_id).strip()
                    if not clean_mid.startswith("local:"):
                        entry = self.pipeline_service.get_eligible_model(clean_mid)
                        resolved_model_id = entry.id
                    else:
                        resolved_model_id = clean_mid
                    cur_actual = describe_actual_detector(config=raw)
                    if check_model_mismatch(
                        resolved_model_id,
                        cur_actual["actual_detector_type"],
                        cur_actual["actual_weights"],
                        models_dir=self.models_dir,
                        pipeline_svc=self.pipeline_service,
                    ):
                        raw = apply_model_override(
                            raw,
                            resolved_model_id,
                            models_dir=self.models_dir,
                            pipeline_svc=self.pipeline_service,
                        )
                else:
                    resolved_model_id = str((raw.get("detector") or {}).get("type", "custom"))
                raw["source"] = src_cfg
                raw["sinks"] = []
                # File-backed Lab replay uses sync mode so fast pacing & single-step drop 0 frames.
                raw["mode"] = "sync" if is_file_source else "realtime"
                cfg = PipelineConfig.model_validate(raw)

            pipeline = Pipeline(cfg, warmup_frames=0)
            # Review requirement: pace file-backed sources at native FPS inside web/services
            if is_file_source:
                should_loop = loop_video and max_frames is None
                paced_wrapper = PacedSourceWrapper(
                    pipeline.source,
                    stop_event=pipeline.stop_event,
                    fallback_fps=10.0,
                    loop=should_loop,
                    speed_multiplier=speed_multiplier,
                    unpaced=unpaced,
                )
                pipeline.source = paced_wrapper
        except Exception:
            self.pipeline_service.release_slot(owner)
            raise

        with self._frame_cond:
            self._active = True
            self._source_spec = source_spec
            self._model_id = resolved_model_id
            self._pipeline = pipeline
            self._paced_wrapper = paced_wrapper
            self._pacing = pacing
            if display_mode is not None:
                self._display_mode = display_mode
                self._raw_overlay = display_mode == "raw"
            elif raw_overlay is not None:
                self._raw_overlay = bool(raw_overlay)
                self._display_mode = "raw" if self._raw_overlay else "passed+uncertain"
            if show_labels is not None:
                self._show_labels = bool(show_labels)
            if show_masks is not None:
                self._show_masks = bool(show_masks)
            self._config_dump = cfg.model_dump(mode="json")
            self._pending_apply = None
            self._error = None
            self._frame_seq = 0
            self._latest_jpeg = None
            self._latest_result = None
            self._latest_raw_result = None
            self._latest_payload = None
            self._live_fps = 0.0
            self._processed_frames = 0
            self._dropped_frames = 0
            self._detector_reload_count = 0
            self._score_history.clear()
            self._held = False
            self._hold_reason = None
            self._held_at_utc = None
            self._held_raw_result = None
            self._held_result = None
            self._positive_det_streak = 0

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(pipeline, max_frames, owner),
                name="leafbot-live-session",
                daemon=True,
            )
            self._thread.start()

        return self.status()

    def start_with_config(
        self,
        source_spec: str,
        model_id: str,
        full_config: dict[str, Any],
        *,
        max_frames: int | None = None,
        loop_video: bool = True,
        speed_multiplier: float = 1.0,
        pacing: str = "realtime",
        raw_overlay: bool | None = None,
        display_mode: DisplayMode | None = None,
        show_labels: bool | None = None,
        show_masks: bool | None = None,
    ) -> dict[str, Any]:
        """Start a session from a complete validated pipeline config (Web Lab path)."""
        return self.start(
            source_spec,
            model_id,
            max_frames=max_frames,
            loop_video=loop_video,
            speed_multiplier=speed_multiplier,
            full_config=full_config,
            pacing=pacing,
            raw_overlay=raw_overlay,
            display_mode=display_mode,
            show_labels=show_labels,
            show_masks=show_masks,
        )

    def pause(self) -> dict[str, Any]:
        """Pause an active file-backed replay session."""
        with self._frame_cond:
            if not self._active:
                raise RuntimeError("No active live session to pause.")
            if self._paced_wrapper is None:
                raise RuntimeError("Pause is only supported for clip/video/replay sources.")
            self._paced_wrapper.pause()
            self._frame_cond.notify_all()
        return self.status()

    def resume(self) -> dict[str, Any]:
        """Resume a paused replay session."""
        with self._frame_cond:
            if not self._active:
                raise RuntimeError("No active live session to resume.")
            if self._paced_wrapper is None:
                raise RuntimeError("Resume is only supported for clip/video/replay sources.")
            self._paced_wrapper.resume()
            self._frame_cond.notify_all()
        return self.status()

    def step(self, count: int = 1, *, wait_timeout_s: float = 5.0) -> dict[str, Any]:
        """Advance a paused replay session by exactly `count` frame(s) and wait for completion."""
        steps = max(1, int(count))
        with self._frame_cond:
            if not self._active:
                raise RuntimeError("No active live session to step.")
            if self._paced_wrapper is None:
                raise RuntimeError("Single-step is only supported for clip/video/replay sources.")
            if self._held:
                raise RuntimeError("Frame is held. Release Hold (H) before stepping.")
            target_processed = self._processed_frames + steps
            self._paced_wrapper.step(steps)
            deadline = time.monotonic() + max(0.1, float(wait_timeout_s))
            while self._active and self._processed_frames < target_processed:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._frame_cond.wait(timeout=rem)
        return self.status()

    def _actual_detector_info_locked(self) -> dict[str, Any]:
        det = self._pipeline.detector if self._pipeline is not None else None
        actual = describe_actual_detector(det, self._config_dump)
        mismatch = False
        if self._active and self._model_id:
            mismatch = check_model_mismatch(
                self._model_id,
                actual["actual_detector_type"],
                actual["actual_weights"],
                models_dir=self.models_dir,
                pipeline_svc=self.pipeline_service,
            )
        return {
            **actual,
            "requested_model_id": self._model_id,
            "model_mismatch": mismatch,
        }

    def _encode_result_jpeg(
        self,
        result: Any,
        *,
        display_mode: DisplayMode | None = None,
        show_labels: bool = True,
        show_masks: bool | None = None,
        detector_label: str | None = None,
    ) -> bytes:
        mode = display_mode if display_mode is not None else self._display_mode
        masks_flag = self._show_masks if show_masks is None else bool(show_masks)
        label = detector_label
        if label is None:
            with self._lock:
                label = self._actual_detector_info_locked()["actual_detector_label"]
        overlay = render_overlay(
            result,
            display_mode=mode,
            show_labels=show_labels,
            show_masks=masks_flag,
            detector_label=label,
        )
        ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return encoded.tobytes() if ok else b""

    def _build_payload_locked(self, result: Any) -> dict[str, Any]:
        record = frame_result_to_record(result)
        actual = self._actual_detector_info_locked()
        accept_thr = float(
            (self._config_dump or {}).get("confidence", {}).get("accept_threshold", 0.55)
        )
        would_pass = sum(
            1
            for d in result.detections
            if (d.score_cal if d.score_cal is not None else d.score_raw) >= accept_thr
        )
        return {
            **record,
            **actual,
            "timings_ms": result.timings_ms,
            "live_fps": round(self._live_fps, 2),
            "dropped_frames": self._dropped_frames,
            "model_id": self._model_id,
            "recording": self._recorder is not None,
            "paused": bool(self._paced_wrapper.paused if self._paced_wrapper else False),
            "held": self._held,
            "hold_reason": self._hold_reason,
            "held_at_utc": self._held_at_utc,
            "auto_hold_mode": self._auto_hold_mode,
            "auto_hold_min_streak": self._auto_hold_min_streak,
            "display_mode": self._display_mode,
            "show_labels": self._show_labels,
            "show_masks": self._show_masks,
            "raw_overlay": self._raw_overlay,
            "would_pass_at_threshold": would_pass,
            "accept_threshold": accept_thr,
            "score_histogram": compute_score_histogram(self._score_history),
        }

    def set_display_options(
        self,
        *,
        display_mode: DisplayMode | None = None,
        show_labels: bool | None = None,
        show_masks: bool | None = None,
        raw_overlay: bool | None = None,
    ) -> dict[str, Any]:
        """Update display filter / labels / masks toggle immediately (including while paused)."""
        if display_mode is not None and display_mode not in VALID_DISPLAY_MODES:
            allowed = sorted(VALID_DISPLAY_MODES)
            raise ValueError(f"Invalid display_mode {display_mode!r}; expected one of {allowed}.")
        payload_to_broadcast: dict[str, Any] | None = None
        with self._frame_cond:
            if display_mode is not None:
                self._display_mode = display_mode
                self._raw_overlay = display_mode == "raw"
            elif raw_overlay is not None:
                self._raw_overlay = bool(raw_overlay)
                self._display_mode = "raw" if self._raw_overlay else "passed+uncertain"
            if show_labels is not None:
                self._show_labels = bool(show_labels)
            if show_masks is not None:
                self._show_masks = bool(show_masks)
            self._overlay_rev += 1
            target_result = self._held_result if self._held else self._latest_result
            if target_result is not None:
                self._latest_jpeg = self._encode_result_jpeg(
                    target_result,
                    display_mode=self._display_mode,
                    show_labels=self._show_labels,
                    show_masks=self._show_masks,
                )
                payload_to_broadcast = self._build_payload_locked(target_result)
                self._latest_payload = payload_to_broadcast
                self._frame_seq += 1
                self._frame_cond.notify_all()
        if payload_to_broadcast is not None:
            self._broadcast_ws(payload_to_broadcast)
        return self.status()

    def hold_frame(self, *, reason: str = "manual") -> dict[str, Any]:
        """Freeze the displayed frame and its raw detections in memory without restarting source."""
        payload_to_broadcast: dict[str, Any] | None = None
        with self._frame_cond:
            base_raw = self._latest_raw_result or self._latest_result
            current = self._latest_result
            if base_raw is None or current is None:
                raise RuntimeError("No frame available to hold yet.")
            self._held = True
            self._hold_reason = reason
            self._held_at_utc = utc_now_iso()
            self._held_raw_result = base_raw
            self._held_result = current
            self._latest_jpeg = self._encode_result_jpeg(
                current,
                display_mode=self._display_mode,
                show_labels=self._show_labels,
            )
            payload_to_broadcast = self._build_payload_locked(current)
            self._latest_payload = payload_to_broadcast
            self._frame_seq += 1
            self._frame_cond.notify_all()
        if payload_to_broadcast is not None:
            self._broadcast_ws(payload_to_broadcast)
        return self.status()

    def release_hold(self) -> dict[str, Any]:
        """Unfreeze a held frame and resume live updates without restarting the source."""
        payload_to_broadcast: dict[str, Any] | None = None
        with self._frame_cond:
            self._held = False
            self._hold_reason = None
            self._held_at_utc = None
            self._held_raw_result = None
            self._held_result = None
            self._positive_det_streak = 0
            if self._latest_result is not None:
                payload_to_broadcast = self._build_payload_locked(self._latest_result)
                self._latest_payload = payload_to_broadcast
            self._frame_cond.notify_all()
        if payload_to_broadcast is not None:
            self._broadcast_ws(payload_to_broadcast)
        return self.status()

    def set_auto_hold(self, *, mode: str, min_streak: int | None = None) -> dict[str, Any]:
        """Configure optional automatic hold-on-event rule (validates without stopping stream)."""
        if mode not in VALID_AUTO_HOLD_MODES:
            allowed = sorted(VALID_AUTO_HOLD_MODES)
            raise ValueError(f"Invalid auto_hold mode {mode!r}; expected one of {allowed}.")
        if min_streak is not None:
            if not isinstance(min_streak, int) or isinstance(min_streak, bool):
                raise ValueError("min_streak must be an integer between 1 and 1000.")
            if not (1 <= min_streak <= 1000):
                raise ValueError("min_streak must be between 1 and 1000.")
        with self._frame_cond:
            self._auto_hold_mode = mode
            if min_streak is not None:
                self._auto_hold_min_streak = int(min_streak)
            self._positive_det_streak = 0
            self._frame_cond.notify_all()
        return self.status()

    def get_held_snapshot_data(self) -> dict[str, Any]:
        """Return a snapshot bundle for the currently held frame (raises if no frame is held)."""
        with self._lock:
            if not self._held or self._held_result is None or self._held_raw_result is None:
                raise RuntimeError("No frame is currently held. Press Hold (H) first.")
            result = self._held_result
            actual = self._actual_detector_info_locked()
            raw_image = result.frame.image.copy()
            annotated_image = render_overlay(
                result,
                display_mode=self._display_mode,
                show_labels=self._show_labels,
                show_masks=self._show_masks,
                detector_label=actual["actual_detector_label"],
            )
            record = frame_result_to_record(result)
            cfg = copy.deepcopy(self._config_dump) if self._config_dump else {}
            return {
                "raw_image": raw_image,
                "annotated_image": annotated_image,
                "frame_id": int(result.frame.frame_id),
                "source": self._source_spec or "unknown",
                "model_id": self._model_id,
                **actual,
                "hold_reason": self._hold_reason or "manual",
                "held_at_utc": self._held_at_utc or utc_now_iso(),
                "display_mode": self._display_mode,
                "show_labels": self._show_labels,
                "config": cfg,
                "timings_ms": dict(result.timings_ms),
                "detections": record.get("leaves") or [],
            }

    def set_raw_overlay(self, enabled: bool) -> dict[str, Any]:
        """Toggle side-by-side raw-vs-guarded overlay rendering immediately."""
        return self.set_display_options(raw_overlay=enabled)

    def apply_thresholds_live(self, new_config_dump: dict[str, Any]) -> dict[str, Any]:
        """Apply validated decision-threshold changes live with 0 model reload & instant relabel."""
        validated = PipelineConfig.model_validate(new_config_dump)
        # Validate RejectPolicy & Guard upfront before mutating any live state.
        RejectPolicy(accept_threshold=float(validated.confidence.accept_threshold))
        if validated.guard.enabled:
            GUARDS.create(validated.guard.type, validated.guard)
        canonical = validated.model_dump(mode="json")
        relabeled = False
        counts = {"accepted": 0, "uncertain": 0, "rejected": 0}
        would_pass = 0
        payload_to_broadcast: dict[str, Any] | None = None

        with self._frame_cond:
            cal = (
                self._pipeline.calibrator if (self._active and self._pipeline is not None) else None
            )
            base_result = (
                self._held_raw_result
                if (self._held and self._held_raw_result is not None)
                else (self._latest_raw_result or self._latest_result)
            )
            updated_res = (
                relabel_frame_result(base_result, validated, calibrator=cal)
                if base_result is not None
                else None
            )

            # Commit atomically only after validation & relabel succeed.
            self._config_dump = canonical
            if self._active and self._pipeline is not None:
                self._pending_apply = (self._model_id or "", copy.deepcopy(canonical))

            if updated_res is not None:
                if self._held:
                    self._held_result = updated_res
                self._latest_result = updated_res
                self._latest_jpeg = self._encode_result_jpeg(
                    updated_res,
                    display_mode=self._display_mode,
                    show_labels=self._show_labels,
                )
                payload_to_broadcast = self._build_payload_locked(updated_res)
                self._latest_payload = payload_to_broadcast
                self._frame_seq += 1
                relabeled = True
                for d in updated_res.detections:
                    counts[d.status] = counts.get(d.status, 0) + 1
                would_pass = int(payload_to_broadcast["would_pass_at_threshold"])
            self._record_apply(ok=True, message="Decision thresholds applied (no model reload).")
            self._frame_cond.notify_all()

        if payload_to_broadcast is not None:
            self._broadcast_ws(payload_to_broadcast)

        return {
            "relabeled": relabeled,
            "counts": counts,
            "would_pass_at_threshold": would_pass,
            "accept_threshold": float(validated.confidence.accept_threshold),
            "detector_reload_count": self._detector_reload_count,
            "live": self.status(),
        }

    def resolve_source(self, source_spec: str) -> str:
        """Return the live source spec for `source_spec` (identity unless a Lab resolver is set)."""
        if self.source_resolver is None:
            return source_spec
        return self.source_resolver(source_spec)

    def active_config(self) -> dict[str, Any] | None:
        """Canonical config dump of the running session (None when idle)."""
        with self._lock:
            return copy.deepcopy(self._config_dump) if self._active else None

    def queue_apply(self, model_id: str, config_dump: dict[str, Any]) -> None:
        """Queue a validated config for the live thread to apply at the next frame boundary.

        Only stages that can be swapped in place are handled here (tracker, guard, postprocess,
        confidence, crops, and the detector). Source, preprocess, ROI, mode and calibrator
        changes need a restart and are routed by the caller.
        """
        with self._frame_cond:
            if not self._active or self._pipeline is None:
                raise RuntimeError("No active live session to apply to.")
            self._pending_apply = (model_id, copy.deepcopy(config_dump))
            self._frame_cond.notify_all()

    def _apply_pending(self, pipeline: Pipeline) -> None:
        """Runs on the live thread between frames; a failed detector reload keeps the old one."""
        with self._frame_cond:
            pending = self._pending_apply
            self._pending_apply = None
        if pending is None:
            return
        model_id, config_dump = pending
        new_cfg = PipelineConfig.model_validate(config_dump)
        failure: str | None = None
        needs_reload = _detector_needs_reload(
            pipeline.cfg.detector.model_dump(), new_cfg.detector.model_dump()
        ) or (bool(model_id) and model_id != self._model_id)
        if needs_reload:
            try:
                new_detector = DETECTORS.create(new_cfg.detector.type, new_cfg.detector)
                new_detector.load(new_cfg.detector.model_dump())
            except Exception as exc:
                failure = f"Model '{model_id}' failed to load; kept '{self._model_id}': {exc}"
                new_detector = None
            if new_detector is not None:
                old_detector = pipeline.detector
                pipeline.detector = new_detector
                with self._frame_cond:
                    self._model_id = model_id
                    self._detector_reload_count += 1
                close = getattr(old_detector, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
        if failure is not None:
            # Keep the previous detector config so pipeline.cfg matches the kept detector.
            kept_dump = copy.deepcopy(config_dump)
            kept_dump["detector"] = pipeline.cfg.detector.model_dump(mode="json")
            new_cfg = PipelineConfig.model_validate(kept_dump)
            config_dump = kept_dump
        hot_apply_pipeline(pipeline, new_cfg, update_detector_cfg=(failure is None))
        with self._frame_cond:
            self._config_dump = config_dump
            if failure is not None:
                self._record_apply(ok=False, message=failure)
            else:
                self._record_apply(ok=True, message="Settings applied at a frame boundary.")

    def _record_apply(self, *, ok: bool, message: str) -> None:
        self._last_apply = {"ok": ok, "message": message, "utc": utc_now_iso()}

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
                self._apply_pending(pipeline)
                now = time.monotonic()
                dt = max(1e-6, now - prev_t)
                inst_fps = 1.0 / dt
                prev_t = now

                with self._lock:
                    display_mode = self._display_mode
                    show_labels = self._show_labels
                    show_masks = self._show_masks
                    overlay_rev = self._overlay_rev
                jpeg_bytes = self._encode_result_jpeg(
                    result,
                    display_mode=display_mode,
                    show_labels=show_labels,
                    show_masks=show_masks,
                )

                payload: dict[str, Any] | None = None
                with self._frame_cond:
                    if not self._held:
                        if self._overlay_rev != overlay_rev:
                            jpeg_bytes = self._encode_result_jpeg(
                                result,
                                display_mode=self._display_mode,
                                show_labels=self._show_labels,
                                show_masks=self._show_masks,
                            )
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
                        for d in result.detections:
                            sc = d.score_cal if d.score_cal is not None else d.score_raw
                            self._score_history.append(float(sc))
                        self._latest_raw_result = result
                        self._latest_result = result
                        self._latest_jpeg = jpeg_bytes

                        should_hold, next_streak = evaluate_auto_hold_trigger(
                            self._auto_hold_mode,
                            result.detections,
                            positive_streak=self._positive_det_streak,
                            min_streak=self._auto_hold_min_streak,
                        )
                        self._positive_det_streak = next_streak
                        if should_hold:
                            self._held = True
                            self._hold_reason = self._auto_hold_mode
                            self._held_at_utc = utc_now_iso()
                            self._held_raw_result = result
                            self._held_result = result

                        payload = self._build_payload_locked(result)
                        self._latest_payload = payload
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

                if payload is not None:
                    self._broadcast_ws(payload)

                # While held, pause inference cheaply without closing/restarting the source.
                with self._frame_cond:
                    while self._held and self._active:
                        self._frame_cond.wait(timeout=0.1)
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
                    self._paced_wrapper = None
                self._frame_cond.notify_all()
            self.pipeline_service.unload_active_model()
            self.pipeline_service.release_slot(owner)

    def stop(self) -> dict[str, Any]:
        """Stop the active live session and release resources cleanly."""
        with self._frame_cond:
            pipeline = self._pipeline
            thread = self._thread
            paced = self._paced_wrapper
            self._active = False
            self._held = False
            self._hold_reason = None
            self._held_at_utc = None
            self._held_raw_result = None
            self._held_result = None
            self._stop_recording_locked()
            if pipeline is not None:
                pipeline.stop()
            if paced is not None:
                paced.wake()
            self._frame_cond.notify_all()

        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

        with self._frame_cond:
            self._thread = None
            self._pipeline = None
            self._paced_wrapper = None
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
            actual = self._actual_detector_info_locked()
            return {
                "active": self._active,
                "source": self._source_spec,
                "model_id": self._model_id,
                **actual,
                "live_fps": round(self._live_fps, 2),
                "processed_frames": self._processed_frames,
                "dropped_frames": self._dropped_frames,
                "recording": self._recorder is not None,
                "recording_dir": str(self._recording_dir) if self._recording_dir else None,
                "error": self._error,
                "paused": bool(self._paced_wrapper.paused if self._paced_wrapper else False),
                "held": self._held,
                "hold_reason": self._hold_reason,
                "held_at_utc": self._held_at_utc,
                "auto_hold_mode": self._auto_hold_mode,
                "auto_hold_min_streak": self._auto_hold_min_streak,
                "pacing": self._pacing,
                "display_mode": self._display_mode,
                "show_labels": self._show_labels,
                "show_masks": self._show_masks,
                "raw_overlay": self._raw_overlay,
                "detector_reload_count": self._detector_reload_count,
                "score_histogram": compute_score_histogram(self._score_history),
                "latest": self._latest_payload,
                "last_apply": copy.deepcopy(self._last_apply),
            }

    def latest_jpeg(self) -> bytes | None:
        """Return the most recently rendered overlay JPEG bytes (or None if idle)."""
        with self._lock:
            return self._latest_jpeg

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
