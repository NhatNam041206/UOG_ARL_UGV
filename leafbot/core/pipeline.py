"""Unified Pipeline runner used by CLI, evaluation harness, and web app."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from leafbot.confidence.calibrate import Calibrator, load_calibrator
from leafbot.confidence.reject import RejectPolicy, apply_confidence_and_reject
from leafbot.core.config import PipelineConfig
from leafbot.core.registry import (
    CLASSIFIERS,
    DETECTORS,
    GUARDS,
    HEALTH,
    POST_STAGES,
    PREPROCESSORS,
    ROIS,
    SEGMENTERS,
    SINKS,
    SOURCES,
    TRACKERS,
    register_builtin_plugins,
)
from leafbot.core.run_logging import relative_path_label
from leafbot.core.timing import time_stage
from leafbot.core.types import (
    Detection,
    Frame,
    FrameResult,
    HealthResult,
    MaskResult,
    SpeciesResult,
)
from leafbot.crops.selector import select_crops
from leafbot.postprocess.filters import apply_postprocess

_SENTINEL: object = object()
logger = logging.getLogger("leafbot.pipeline")


@dataclass
class _CachedHeavy:
    """Per-track cached L2-L4 results."""

    frame_idx: int
    species: SpeciesResult | None = None
    mask_result: MaskResult | None = None
    health: HealthResult | None = None


def _crop_box_bgr(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    return image[y1:y2, x1:x2]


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
        self.stage_load_info: dict[str, dict[str, Any]] = {}
        self.calibrator: Calibrator | None = None
        if cfg.confidence.calibrator:
            t_cal = time.perf_counter()
            cal_label = relative_path_label(cfg.confidence.calibrator)
            try:
                self.calibrator = load_calibrator(cfg.confidence.calibrator)
            except Exception as exc:
                exc._leafbot_load_stage = "calibrator"  # type: ignore[attr-defined]
                logger.error("Failed loading stage=calibrator path=%s: %s", cal_label, exc)
                raise
            cal_ms = (time.perf_counter() - t_cal) * 1000.0
            self.stage_load_info["calibrator"] = {
                "plugin": "calibrator",
                "weights": cal_label,
                "load_ms": round(cal_ms, 2),
            }
            logger.info("Loaded stage=calibrator path=%s (%.1f ms)", cal_label, cal_ms)
        self.reject_policy: RejectPolicy | None = self._build_reject_policy()
        self.allow_truncated_crops: bool = False

        self._load_stage("detector", self.detector, cfg.detector, warmup_frames)

        # Heavy L2-L4 stages are instantiated and loaded only when level >= L2 (L1 unchanged).
        self.classifier: Any | None = None
        self.segmenter: Any | None = None
        self.health: Any | None = None
        self._heavy_cache: dict[int, _CachedHeavy] = {}
        if cfg.level in {"L2", "L3", "L4"}:
            self.classifier = CLASSIFIERS.create(cfg.classifier.type, cfg.classifier)
            self._load_stage(
                "classifier",
                self.classifier,
                cfg.classifier,
                min(2, warmup_frames) if warmup_frames > 0 else 0,
            )
        if cfg.level in {"L3", "L4"}:
            self.segmenter = SEGMENTERS.create(cfg.segmenter.type, cfg.segmenter)
            self._load_stage(
                "segmenter",
                self.segmenter,
                cfg.segmenter,
                min(2, warmup_frames) if warmup_frames > 0 else 0,
            )
        if cfg.level == "L4":
            self.health = HEALTH.create(cfg.health.type, cfg.health)
            self._load_stage(
                "health",
                self.health,
                cfg.health,
                min(2, warmup_frames) if warmup_frames > 0 else 0,
            )

        self.dropped_frames: int = 0
        self.processed_frames: int = 0
        self._stop_event = threading.Event()

    def _load_stage(self, stage: str, plugin: Any, cfg_model: Any, warmup_frames: int) -> None:
        """Load and optionally warm up one stage plugin while recording timing/weight logs."""
        plugin_name = getattr(plugin, "name", getattr(cfg_model, "type", type(plugin).__name__))
        raw_weights = getattr(cfg_model, "weights", None)
        logger.debug(
            "Loading stage=%s plugin=%s weights=%s",
            stage,
            plugin_name,
            relative_path_label(raw_weights) or "none",
        )
        t0 = time.perf_counter()
        try:
            plugin.load(cfg_model.model_dump())
            if warmup_frames > 0:
                plugin.warmup(warmup_frames)
        except Exception as exc:
            exc._leafbot_load_stage = stage  # type: ignore[attr-defined]
            logger.error(
                "Failed loading stage=%s plugin=%s weights=%s: %s",
                stage,
                plugin_name,
                relative_path_label(raw_weights) or "none",
                exc,
            )
            raise
        load_ms = (time.perf_counter() - t0) * 1000.0
        resolved_weights = (
            getattr(plugin, "_weights_path", None)
            or getattr(plugin, "weights_path", None)
            or raw_weights
        )
        weights_label = relative_path_label(resolved_weights)
        self.stage_load_info[stage] = {
            "plugin": plugin_name,
            "weights": weights_label,
            "load_ms": round(load_ms, 2),
        }
        logger.info(
            "Loaded stage=%s plugin=%s weights=%s (%.1f ms)",
            stage,
            plugin_name,
            weights_label or "none",
            load_ms,
        )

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

        # Heavy L2-L4 stages run only when level >= L2 (L1 path & timing keys stay untouched).
        if self.cfg.level != "L1":
            self._run_heavy_stages(pre_frame, detections, timings_ms)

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
            level=self.cfg.level,
            classifier_name=self.classifier.name if self.classifier is not None else None,
            segmenter_name=self.segmenter.name if self.segmenter is not None else None,
            health_name=self.health.name if self.health is not None else None,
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

    def _run_heavy_stages(
        self,
        pre_frame: Frame,
        detections: list[Detection],
        timings_ms: dict[str, float],
    ) -> None:
        """Run L2-L4 stages synchronously with a per-track cache (schedule.every_n_frames)."""
        sched = self.cfg.schedule
        frame_idx = self.processed_frames

        # Evict stale tracks from cache
        stale_ids = [
            tid
            for tid, entry in self._heavy_cache.items()
            if (frame_idx - entry.frame_idx) > sched.cache_ttl_frames
        ]
        for tid in stale_ids:
            self._heavy_cache.pop(tid, None)

        candidates = [d for d in detections if d.status != "rejected"]
        candidates.sort(
            key=lambda d: float(d.score_cal if d.score_cal is not None else d.score_raw),
            reverse=True,
        )
        candidates = candidates[: sched.max_leaves_per_frame]

        due: list[Detection] = []
        for det in candidates:
            tid = det.track_id
            if tid is None:
                due.append(det)
                continue
            cached = self._heavy_cache.get(tid)
            if cached is None:
                if sched.on_new_track or (frame_idx % sched.every_n_frames == 0):
                    due.append(det)
                continue
            age = frame_idx - cached.frame_idx
            if age >= sched.every_n_frames:
                due.append(det)
            else:
                det.species = cached.species
                det.mask_result = cached.mask_result
                if cached.mask_result is not None:
                    det.mask = cached.mask_result.mask
                det.health = cached.health
                det.heavy_cache_age = age

        if not due:
            return

        # Stage 2: Classifier (L2+)
        if self.classifier is not None:
            with time_stage(timings_ms, "classifier"):
                crops = [_crop_box_bgr(pre_frame.image, d.box_xyxy) for d in due]
                sp_results = self.classifier.classify(crops)
                for det, sp in zip(due, sp_results, strict=False):
                    det.species = sp
                    det.heavy_cache_age = 0

        # Stage 3: Box-prompted Segmenter (L3+), coffee leaves only, one encode per keyframe
        if self.segmenter is not None:
            coffee_due = [d for d in due if d.species is not None and d.species.species == "coffee"]
            if coffee_due:
                with time_stage(timings_ms, "segmenter"):
                    boxes = [d.box_xyxy for d in coffee_due]
                    mask_results = self.segmenter.segment(pre_frame.image, boxes)
                    for det, mres in zip(coffee_due, mask_results, strict=False):
                        det.mask_result = mres
                        det.mask = mres.mask
                        if mres.status == "rejected":
                            det.status = "rejected"
                            det.reject_reason = mres.reason or "LOW_MASK_QUALITY"

        # Stage 4: Health stub (L4), accepted coffee masks only
        if self.health is not None:
            health_due = [
                d
                for d in due
                if d.species is not None
                and d.species.species == "coffee"
                and d.mask_result is not None
                and d.mask_result.status == "accepted"
            ]
            if health_due:
                with time_stage(timings_ms, "health"):
                    boxes = [d.box_xyxy for d in health_due]
                    masks = [d.mask_result.mask for d in health_due if d.mask_result is not None]
                    h_results = self.health.assess(pre_frame.image, boxes, masks)
                    for det, hres in zip(health_due, h_results, strict=False):
                        det.health = hres

        # Store fresh heavy results in per-track cache
        for det in due:
            if det.track_id is not None:
                self._heavy_cache[det.track_id] = _CachedHeavy(
                    frame_idx=frame_idx,
                    species=det.species,
                    mask_result=det.mask_result,
                    health=det.health,
                )

    def close(self) -> None:
        """Release source, heavy stages, and all sinks cleanly."""
        self.source.close()
        for plugin in (self.classifier, self.segmenter, self.health):
            close_fn = getattr(plugin, "close", None)
            if callable(close_fn):
                close_fn()
        for sink in self.sinks:
            sink.close()
