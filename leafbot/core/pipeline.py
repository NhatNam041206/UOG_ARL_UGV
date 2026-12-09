"""Unified Pipeline runner used by CLI, evaluation harness, and web app."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from typing import Any

from leafbot.confidence.calibrate import Calibrator, load_calibrator
from leafbot.confidence.reject import RejectPolicy, apply_confidence_and_reject
from leafbot.core.config import PipelineConfig
from leafbot.core.registry import (
    DETECTORS,
    GUARDS,
    POST_STAGES,
    PREPROCESSORS,
    ROIS,
    SINKS,
    SOURCES,
    TRACKERS,
    register_builtin_plugins,
)
from leafbot.core.timing import time_stage
from leafbot.core.types import Frame, FrameResult
from leafbot.crops.selector import select_crops
from leafbot.postprocess.filters import apply_postprocess

_SENTINEL: object = object()


class Pipeline:
    """Unified perception pipeline: source -> preprocess -> roi -> detector -> postprocess
    -> tracker -> confidence -> crops -> sinks.

    Every stage plugin is instantiated via its registry from `PipelineConfig` (no if/else
    on method names). Supports `sync` (every frame) and `realtime` (capture thread + size-1
    queue dropping stale frames) execution modes.
    """

    def __init__(self, cfg: PipelineConfig, *, warmup_frames: int = 0) -> None:
        register_builtin_plugins()
        self.cfg = cfg
        self.source: Any = SOURCES.create(cfg.source.type, cfg.source)
        self.preprocessor: Any = PREPROCESSORS.create(cfg.preprocess.method, cfg.preprocess)
        self.roi: Any = ROIS.create(cfg.roi.type, cfg.roi)
        self.detector: Any = DETECTORS.create(cfg.detector.type, cfg.detector)
        self.tracker: Any = TRACKERS.create(cfg.tracker.type, cfg.tracker)
        self.guard: Any = GUARDS.create(cfg.guard.type, cfg.guard)
        self.person: Any = POST_STAGES.create("person_suppressor", cfg.person)
        self.refiner: Any = POST_STAGES.create("box_refiner", cfg.refine)
        self.persistence: Any = POST_STAGES.create("persistence", cfg.persistence)
        self.sinks: list[Any] = [SINKS.create(sink.type, sink) for sink in cfg.sinks]
        self.calibrator: Calibrator | None = (
            load_calibrator(cfg.confidence.calibrator) if cfg.confidence.calibrator else None
        )
        self.reject_policy: RejectPolicy | None = self._build_reject_policy()
        self.allow_truncated_crops: bool = False

        self.detector.load(cfg.detector.model_dump())
        if warmup_frames > 0:
            self.detector.warmup(warmup_frames)

        self.dropped_frames: int = 0
        self.processed_frames: int = 0
        self._stop_event = threading.Event()

    def _build_reject_policy(self) -> RejectPolicy:
        """Resolve RejectPolicy from calibrator metadata and explicit ConfidenceConfig fields."""
        policy_data: dict[str, Any] = {}
        cal_meta = getattr(self.calibrator, "meta", None) if self.calibrator is not None else None
        if isinstance(cal_meta, dict):
            if isinstance(cal_meta.get("reject_policy"), dict):
                policy_data.update(cal_meta["reject_policy"])
            elif "selected_threshold" in cal_meta:
                policy_data["accept_threshold"] = float(cal_meta["selected_threshold"])
        if (
            "accept_threshold" in self.cfg.confidence.model_fields_set
            or "accept_threshold" not in policy_data
        ):
            policy_data["accept_threshold"] = float(self.cfg.confidence.accept_threshold)
        return RejectPolicy.model_validate(policy_data)

    def process_frame(self, frame: Frame, *, source_ms: float = 0.0) -> FrameResult:
        """Run one Frame through every stage and emit to all configured sinks."""
        timings_ms: dict[str, float] = {"source": round(source_ms, 4)}
        overall_start = time.perf_counter()

        with time_stage(timings_ms, "preprocess"):
            pre_frame = self.preprocessor.process(frame)

        with time_stage(timings_ms, "roi"):
            roi_crops = self.roi.extract(pre_frame)

        with time_stage(timings_ms, "detector"):
            crop_frames = [rc.frame for rc in roi_crops]
            crop_detections = self.detector.detect(crop_frames) if crop_frames else []
            detections = self.roi.remap(crop_detections, roi_crops, pre_frame)

        with time_stage(timings_ms, "postprocess"):
            detections = apply_postprocess(detections, pre_frame, self.cfg.postprocess)

        with time_stage(timings_ms, "tracker"):
            if self.cfg.tracker.enabled:
                detections = self.tracker.update(detections, pre_frame)

        with time_stage(timings_ms, "confidence"):
            detections, frame_status, frame_reject_reason = apply_confidence_and_reject(
                detections,
                pre_frame,
                self.cfg.confidence,
                calibrator=self.calibrator,
                reject_policy=self.reject_policy,
                tracker=self.tracker if self.cfg.tracker.enabled else None,
            )

        # Guard v2 stages are default off: no timing key and no change to detections when off.
        if self.cfg.person.enabled:
            with time_stage(timings_ms, "person"):
                detections = self.person.evaluate(detections, pre_frame)

        if self.cfg.refine.enabled:
            with time_stage(timings_ms, "refine"):
                detections = self.refiner.evaluate(detections, pre_frame)

        if self.cfg.guard.enabled:
            with time_stage(timings_ms, "guard"):
                detections = self.guard.evaluate(detections, pre_frame)

        if self.cfg.persistence.enabled:
            with time_stage(timings_ms, "persistence"):
                detections = self.persistence.evaluate(detections, pre_frame)

        with time_stage(timings_ms, "crops"):
            selected_crops = select_crops(
                pre_frame,
                detections,
                self.cfg.crops,
                allow_truncated=self.allow_truncated_crops,
            )

        pre_sink_total_ms = (time.perf_counter() - overall_start) * 1000.0 + source_ms
        timings_ms["total"] = round(pre_sink_total_ms, 4)

        result = FrameResult(
            frame=pre_frame,
            detections=detections,
            frame_status=frame_status,
            frame_reject_reason=frame_reject_reason,
            timings_ms=timings_ms,
            backend=self.detector.name,
            crops=selected_crops,
        )

        with time_stage(timings_ms, "sinks"):
            for sink in self.sinks:
                sink.write(result)

        timings_ms["total"] = round((time.perf_counter() - overall_start) * 1000.0 + source_ms, 4)
        self.processed_frames += 1
        return result

    @property
    def stop_event(self) -> threading.Event:
        """Public stop signal: set it (or call `stop()`) to end the current or next run."""
        return self._stop_event

    def iter_results(self, *, max_frames: int | None = None) -> Iterator[FrameResult]:
        """Iterate FrameResult objects in either `sync` or `realtime` mode.

        A `stop()` issued before or during a run ends that run (a run that is stopped before
        it starts yields zero frames). The stop request is consumed when the run ends, so a
        later run starts normally.
        """
        try:
            if self.cfg.mode == "realtime":
                yield from self._iter_realtime(max_frames=max_frames)
            else:
                yield from self._iter_sync(max_frames=max_frames)
        finally:
            self._stop_event.clear()

    def _iter_sync(self, *, max_frames: int | None = None) -> Iterator[FrameResult]:
        it = iter(self.source)
        count = 0
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and count >= max_frames:
                    break
                t0 = time.perf_counter()
                try:
                    frame = next(it)
                except StopIteration:
                    break
                source_ms = (time.perf_counter() - t0) * 1000.0
                yield self.process_frame(frame, source_ms=source_ms)
                count += 1
        finally:
            self.close()

    def _iter_realtime(self, *, max_frames: int | None = None) -> Iterator[FrameResult]:
        frame_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        capture_error: list[BaseException] = []

        def _capture_loop() -> None:
            it = iter(self.source)
            try:
                while not self._stop_event.is_set():
                    t0 = time.perf_counter()
                    try:
                        frame = next(it)
                    except StopIteration:
                        break
                    source_ms = (time.perf_counter() - t0) * 1000.0

                    if frame_queue.full():
                        try:
                            frame_queue.get_nowait()
                            self.dropped_frames += 1
                        except queue.Empty:
                            pass
                    frame_queue.put((frame, source_ms))
            except BaseException as exc:
                capture_error.append(exc)
            finally:
                while True:
                    try:
                        frame_queue.put(_SENTINEL, timeout=0.05)
                        break
                    except queue.Full:
                        try:
                            frame_queue.get_nowait()
                            self.dropped_frames += 1
                        except queue.Empty:
                            pass

        thread = threading.Thread(target=_capture_loop, name="leafbot-capture", daemon=True)
        thread.start()

        count = 0
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and count >= max_frames:
                    self._stop_event.set()
                    break
                item = frame_queue.get()
                if item is _SENTINEL:
                    break
                frame, source_ms = item
                yield self.process_frame(frame, source_ms=source_ms)
                count += 1
            if capture_error:
                raise capture_error[0]
        finally:
            self._stop_event.set()
            thread.join(timeout=2.0)
            self.close()

    def run(self, *, max_frames: int | None = None) -> list[FrameResult]:
        """Execute the pipeline to completion and return all FrameResult items."""
        return list(self.iter_results(max_frames=max_frames))

    def stop(self) -> None:
        """Signal an active pipeline loop to stop cleanly."""
        self._stop_event.set()

    def close(self) -> None:
        """Release source and all sinks cleanly."""
        self.source.close()
        for sink in self.sinks:
            sink.close()
