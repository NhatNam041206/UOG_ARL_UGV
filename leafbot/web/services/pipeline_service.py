"""Single-resident Pipeline service backed strictly by the synced model registry (P8.1)."""

from __future__ import annotations

import copy
import gc
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig, config_hash
from leafbot.core.pipeline import Pipeline
from leafbot.core.registry import (
    DETECTORS,
    PREPROCESSORS,
    ROIS,
    SOURCES,
    TRACKERS,
    register_builtin_plugins,
)
from leafbot.core.types import Frame, FrameResult
from leafbot.sinks.jsonl import frame_result_to_record
from leafbot.sinks.overlay import render_overlay
from leafbot.storage import ArtifactStore, atomic_write_json
from leafbot.train.registry import ModelEntry, ModelRegistry, sync_models

MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_VIDEO_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB


def _release_gpu_memory() -> None:
    """Force garbage collection and free CUDA cache if PyTorch CUDA is available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_entry_eligible(entry: ModelEntry) -> bool:
    """Plan P8 rule: models without `done` status and val metrics are not shown."""
    return entry.status == "done" and bool(entry.val_metrics)


def _resolve_web_providers(
    providers: list[str] | None = None,
    cpu_only: bool | None = None,
) -> tuple[list[str] | None, bool]:
    """Resolve ONNX Runtime provider pinning and CPU-only mode from args or env vars.

    Env vars:
    - `LEAFBOT_WEB_CPU_ONLY=1` (or `true`/`yes`): pins ONNX Runtime to `CPUExecutionProvider`,
      disables TensorRT engines, forces PyTorch fallback to `device='cpu'`, and skips CUDA cleanup.
    - `LEAFBOT_WEB_PROVIDERS=CPUExecutionProvider` (comma-separated): explicit ORT provider list.
    """
    env_cpu = os.environ.get("LEAFBOT_WEB_CPU_ONLY", "").strip().lower() in {"1", "true", "yes"}
    resolved_cpu = env_cpu if cpu_only is None else bool(cpu_only)

    resolved_providers: list[str] | None = list(providers) if providers is not None else None
    if resolved_providers is None:
        raw_env = os.environ.get("LEAFBOT_WEB_PROVIDERS", "").strip()
        if raw_env:
            parsed = [p.strip() for p in raw_env.split(",") if p.strip()]
            if parsed:
                resolved_providers = parsed

    if resolved_cpu and resolved_providers is None:
        resolved_providers = ["CPUExecutionProvider"]
    elif resolved_providers == ["CPUExecutionProvider"]:
        resolved_cpu = True

    return resolved_providers, resolved_cpu


class ModelBusyError(RuntimeError):
    """The single resident-model slot is held by another job (image, video job, or live)."""


class PipelineService:
    """Loads models strictly from `registry/models.yaml` (1 resident model, worker thread)."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        configs_root: Path | None = None,
        providers: list[str] | None = None,
        cpu_only: bool | None = None,
        models_dir: Path | None = None,
    ) -> None:
        register_builtin_plugins()
        self.store = store
        self.models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self.configs_root = (
            configs_root
            if configs_root is not None
            else Path(__file__).resolve().parents[3] / "configs"
        )
        self._ort_providers, self._cpu_only = _resolve_web_providers(providers, cpu_only)
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leafbot-web-infer")
        self._active_key: str | None = None
        self._active_model_id: str | None = None
        self._active_pipeline: Pipeline | None = None
        self._slot_owner: str | None = None
        self._switch_count: int = 0
        self._default_model_path = self.store.root / "registry" / "web_default_model.json"

    @property
    def active_model_id(self) -> str | None:
        with self._lock:
            return self._active_model_id

    @property
    def switch_count(self) -> int:
        with self._lock:
            return self._switch_count

    @property
    def slot_owner(self) -> str | None:
        """Who currently holds the single resident-model slot (None when free)."""
        with self._lock:
            return self._slot_owner

    def acquire_slot(self, owner: str) -> None:
        """Claim the single resident-model slot; raise `ModelBusyError` if another job holds it."""
        with self._lock:
            if self._slot_owner is not None:
                raise ModelBusyError(
                    f"The model slot is busy ({self._slot_owner}). "
                    "Wait for it to finish or stop the live session first."
                )
            self._slot_owner = owner

    def release_slot(self, owner: str) -> None:
        """Release the slot if `owner` holds it (idempotent, safe from any thread)."""
        with self._lock:
            if self._slot_owner == owner:
                self._slot_owner = None

    def shutdown(self) -> None:
        """Unload active model and shut down the inference worker pool."""
        self.unload_active_model()
        self._executor.shutdown(wait=True, cancel_futures=False)

    def get_registry(self) -> ModelRegistry:
        return ModelRegistry(self.store.registry_path())

    def list_eligible_models(self) -> list[ModelEntry]:
        """Return only `done` models that have validation metrics in `registry/models.yaml`."""
        entries = self.get_registry().list_models(only_done=False)
        return [e for e in entries if _is_entry_eligible(e)]

    def get_eligible_model(self, model_id: str) -> ModelEntry:
        """Fetch an eligible model from the registry, raising KeyError/ValueError if unavailable."""
        entry = self.get_registry().get(model_id)
        if not _is_entry_eligible(entry):
            raise ValueError(
                f"Model '{model_id}' is not eligible for the web app "
                "(requires status='done' and non-empty val_metrics)."
            )
        return entry

    def get_default_model_id(self) -> str | None:
        """Return persisted default model ID (or first eligible model if unset/missing)."""
        eligible = self.list_eligible_models()
        eligible_ids = [e.id for e in eligible]
        if self._default_model_path.is_file():
            try:
                data = json.loads(self._default_model_path.read_text(encoding="utf-8"))
                saved = data.get("default_model_id")
                if isinstance(saved, str) and saved in eligible_ids:
                    return saved
            except Exception:
                pass
        return eligible_ids[0] if eligible_ids else None

    def set_default_model_id(self, model_id: str) -> str:
        """Validate `model_id` is in the eligible registry and persist it as Live default."""
        self.get_eligible_model(model_id)
        atomic_write_json(
            self._default_model_path,
            {"default_model_id": model_id, "updated_utc": datetime.now(UTC).isoformat()},
        )
        return model_id

    def sync_from_source(
        self,
        source_root: str | Path,
        *,
        model_ids: list[str] | None = None,
    ) -> list[ModelEntry]:
        """Sync registry and chosen weights from `source_root` into `self.store.root`."""
        src_store = ArtifactStore(source_root)
        return sync_models(src_store, self.store.root, model_ids=model_ids)

    def resolve_weights_path(self, rel_or_abs: str | None) -> Path | None:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return self.store.root / p

    def _detector_config_for_entry(self, entry: ModelEntry) -> dict[str, Any]:
        """Map a registered ModelEntry to its detector plugin config.

        Weight preference (plan P8): laptop-local TensorRT engine -> ONNX -> `best.pt`.
        Falls back cleanly when TensorRT/ONNX plugins are not yet installed (P7).
        """
        register_builtin_plugins()
        family = entry.family.lower()

        if family == "dummy":
            return {"type": "dummy"}
        if family == "classical_exg":
            return {"type": "classical_exg"}

        pt_path = self.resolve_weights_path(entry.weights_pt)
        onnx_path = self.resolve_weights_path(entry.weights_onnx)

        # Check laptop-local TensorRT engine next to ONNX or PT if trt plugin exists (P7.2)
        if not self._cpu_only and "trt" in DETECTORS:
            candidates = []
            if onnx_path is not None:
                candidates.append(onnx_path.with_suffix(".engine"))
            if pt_path is not None:
                candidates.append(pt_path.with_suffix(".engine"))
            for eng in candidates:
                if eng.is_file():
                    return {"type": "trt", "weights": str(eng), "imgsz": entry.imgsz, "conf": 0.05}

        if family == "ultralytics":
            # Prefer ONNX Runtime when exported weights and the `onnx` plugin are present.
            if "onnx" in DETECTORS and onnx_path is not None and onnx_path.is_file():
                det_cfg: dict[str, Any] = {
                    "type": "onnx",
                    "weights": str(onnx_path),
                    "imgsz": entry.imgsz,
                    "conf": 0.05,
                    "license": entry.license,
                }
                if self._ort_providers is not None:
                    det_cfg["providers"] = list(self._ort_providers)
                return det_cfg

            # Ultralytics supports .pt directly (and .onnx if .pt absent)
            chosen = pt_path if (pt_path is not None and pt_path.is_file()) else onnx_path
            if chosen is None or not chosen.is_file():
                raise FileNotFoundError(
                    f"Weights not found for registered model '{entry.id}': {entry.weights_pt}"
                )
            det_cfg = {
                "type": "yolo_ultralytics",
                "weights": str(chosen),
                "imgsz": entry.imgsz,
                "conf": 0.05,
            }
            if self._cpu_only:
                det_cfg["device"] = "cpu"
                det_cfg["half"] = False
            return det_cfg

        if family == "rfdetr":
            chosen = pt_path
            return {
                "type": "rfdetr",
                "weights": str(chosen) if chosen is not None else None,
                "imgsz": entry.imgsz,
                "conf": 0.05,
            }

        if family == "mmdet":
            chosen = pt_path
            return {
                "type": "mmdet",
                "weights": str(chosen) if chosen is not None else None,
                "imgsz": entry.imgsz,
                "conf": 0.05,
            }

        if family in DETECTORS:
            return {"type": family}

        raise ValueError(f"Unsupported registered model family '{entry.family}' for '{entry.id}'.")

    def build_pipeline_config(
        self,
        model_id: str,
        *,
        source: dict[str, Any] | None = None,
        sinks: list[dict[str, Any]] | None = None,
        mode: str = "sync",
        overrides: dict[str, Any] | None = None,
    ) -> tuple[ModelEntry, PipelineConfig]:
        """Build a validated `PipelineConfig` from a registry or `local:` model ID and overrides."""
        if model_id.startswith("local:"):
            from leafbot.web.services.lab_models import (
                build_local_detector_config,
                resolve_models_dir,
            )

            mdir = resolve_models_dir(self.models_dir)
            try:
                det_cfg, match = build_local_detector_config(
                    model_id,
                    models_dir=mdir,
                    pipeline_svc=self,
                )
            except Exception as exc:
                raise KeyError(str(exc)) from exc
            measured_map = (match.get("measured") or {}).get("map_50")
            entry = ModelEntry(
                id=model_id,
                family=str(match.get("detector_type") or "onnx"),
                size=str(match.get("precision") or "local"),
                imgsz=int(match.get("input_size") or 640),
                run_id="local",
                status="done",
                weights_pt=str(match.get("weights") or ""),
                sha256="local",
                dataset_version=str(match.get("dataset_version") or "local"),
                calibrator=match.get("calibrator"),
                val_metrics={"map_50": float(measured_map)}
                if isinstance(measured_map, (int, float))
                else {},
                license=str(match.get("license") or "check model README"),
            )
        else:
            entry = self.get_eligible_model(model_id)
            det_cfg = self._detector_config_for_entry(entry)

        ov = copy.deepcopy(overrides or {})
        raw: dict[str, Any] = {
            "source": source if source is not None else {"type": "image", "path": ""},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "detector": det_cfg,
            "tracker": {"type": "bytetrack", "enabled": False},
            "confidence": {"accept_threshold": 0.55},
            "sinks": sinks if sinks is not None else [],
            "mode": mode,
        }

        # Attach calibrator from registry if present on disk
        calib_path = self.resolve_weights_path(entry.calibrator)
        if calib_path is not None and calib_path.is_file():
            raw["confidence"]["calibrator"] = str(calib_path)

        # Apply structured UI overrides safely
        if "preprocess" in ov and ov["preprocess"] is not None:
            if isinstance(ov["preprocess"], str):
                raw["preprocess"] = {"method": ov["preprocess"]}
            elif isinstance(ov["preprocess"], dict):
                raw["preprocess"] = ov["preprocess"]

        if "roi" in ov and ov["roi"] is not None:
            if isinstance(ov["roi"], str):
                raw["roi"] = {"type": ov["roi"]}
            elif isinstance(ov["roi"], dict):
                raw["roi"] = ov["roi"]

        if "tracker" in ov and ov["tracker"] is not None:
            if isinstance(ov["tracker"], bool):
                raw["tracker"] = {"type": "bytetrack", "enabled": ov["tracker"]}
            elif isinstance(ov["tracker"], str):
                raw["tracker"] = {"type": ov["tracker"], "enabled": ov["tracker"] != "none"}
            elif isinstance(ov["tracker"], dict):
                raw["tracker"].update(ov["tracker"])

        if "confidence" in ov and isinstance(ov["confidence"], dict):
            raw["confidence"].update(ov["confidence"])

        if "postprocess" in ov and isinstance(ov["postprocess"], dict):
            raw["postprocess"] = ov["postprocess"]

        if "detector" in ov and isinstance(ov["detector"], dict):
            # Allow safe inference knobs while preserving registered model type/weights
            det_type = raw["detector"]["type"]
            if det_type == "yolo_ultralytics":
                for allowed_key in ("conf", "iou", "max_det", "device", "half"):
                    if allowed_key in ov["detector"]:
                        if self._cpu_only and allowed_key in {"device", "half"}:
                            continue
                        raw["detector"][allowed_key] = ov["detector"][allowed_key]
            elif det_type == "onnx":
                for allowed_key in ("conf", "iou", "max_det", "providers"):
                    if allowed_key in ov["detector"]:
                        if self._cpu_only and allowed_key == "providers":
                            continue
                        raw["detector"][allowed_key] = ov["detector"][allowed_key]
            elif det_type == "openvino":
                for allowed_key in ("conf", "iou", "max_det", "num_threads", "performance_hint"):
                    if allowed_key in ov["detector"]:
                        raw["detector"][allowed_key] = ov["detector"][allowed_key]

        # TTA toggle wraps the registered detector in the registered `tta` plugin
        if ov.get("tta"):
            raw["detector"] = {
                "type": "tta",
                "base_detector": raw["detector"],
                "enabled": True,
                "horizontal_flip": True,
            }

        cfg = PipelineConfig.model_validate(raw)
        return entry, cfg

    def unload_active_model(self) -> None:
        """Release the currently resident Pipeline and clear GPU memory."""
        with self._lock:
            if self._active_pipeline is not None:
                try:
                    self._active_pipeline.close()
                except Exception:
                    pass
                self._active_pipeline = None
                self._active_key = None
                self._active_model_id = None
                if self._cpu_only:
                    gc.collect()
                else:
                    _release_gpu_memory()

    def _get_or_load_image_pipeline(
        self,
        model_id: str,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> tuple[ModelEntry, Pipeline]:
        """Return the resident Pipeline for `(model_id, overrides)`, unloading any prior model."""
        entry, cfg = self.build_pipeline_config(
            model_id,
            source={"type": "image", "path": ""},
            sinks=[],
            mode="sync",
            overrides=overrides,
        )
        key = f"{model_id}:{config_hash(cfg)}"
        with self._lock:
            if self._active_pipeline is not None and self._active_key == key:
                return entry, self._active_pipeline

            # Enforce single resident model on GPU (unload previous before loading new)
            if self._active_pipeline is not None:
                self.unload_active_model()

            pipeline = Pipeline(cfg, warmup_frames=0)
            self._active_pipeline = pipeline
            self._active_key = key
            self._active_model_id = model_id
            self._switch_count += 1
            return entry, pipeline

    def web_runs_dir(self) -> Path:
        date_str = datetime.now(UTC).strftime("%Y-%m-%d")
        d = self.store.root / "runs" / "web" / date_str
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _infer_image_sync(
        self,
        image_bytes: bytes,
        filename: str,
        model_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode uploaded image '{filename}'.")

        run_dir = self.web_runs_dir() / "images"
        run_dir.mkdir(parents=True, exist_ok=True)
        stem = uuid.uuid4().hex[:12]
        orig_ext = Path(filename).suffix.lower()
        if orig_ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            orig_ext = ".png"
        input_path = run_dir / f"{stem}_input{orig_ext}"
        input_path.write_bytes(image_bytes)

        self.acquire_slot("image")
        try:
            with self._lock:
                entry, pipeline = self._get_or_load_image_pipeline(model_id, overrides=overrides)
                frame = Frame(
                    image=bgr,
                    frame_id=0,
                    timestamp=0.0,
                    session_id=f"web_{stem}",
                    camera_id="upload",
                    meta={"filename": filename, "saved_path": str(input_path)},
                )
                result: FrameResult = pipeline.process_frame(frame, source_ms=0.0)
        finally:
            self.release_slot("image")

        overlay_bgr = render_overlay(result)
        overlay_path = run_dir / f"{stem}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay_bgr)

        record = frame_result_to_record(result)
        rel_overlay = overlay_path.relative_to(self.store.root / "runs" / "web").as_posix()
        return {
            "model_id": entry.id,
            "filename": filename,
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "record": record,
            "timings_ms": result.timings_ms,
            "overlay_url": f"/api/web-assets/{rel_overlay}",
            "overlay_path": str(overlay_path),
        }

    def infer_image(
        self,
        image_bytes: bytes,
        filename: str,
        model_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit single-image inference to the worker thread and wait for its result."""
        if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise OverflowError(
                f"Uploaded image '{filename}' exceeds the 20 MB limit ({len(image_bytes)} bytes)."
            )
        future = self._executor.submit(
            self._infer_image_sync, image_bytes, filename, model_id, overrides
        )
        return future.result()

    def run_in_worker(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute an inference callable on the dedicated single-worker thread."""
        return self._executor.submit(fn, *args, **kwargs).result()

    def get_available_configs(self) -> dict[str, Any]:
        """Return available pipeline config files and registered plugin options."""
        register_builtin_plugins()
        pipeline_configs: list[str] = []
        pipe_dir = self.configs_root / "pipeline"
        if pipe_dir.is_dir():
            pipeline_configs = sorted(p.name for p in pipe_dir.glob("*.yaml"))

        return {
            "pipeline_configs": pipeline_configs,
            "plugins": {
                "sources": SOURCES.names(),
                "preprocessors": PREPROCESSORS.names(),
                "rois": ROIS.names(),
                "detectors": DETECTORS.names(),
                "trackers": TRACKERS.names(),
            },
            "limits": {
                "max_image_bytes": MAX_IMAGE_UPLOAD_BYTES,
                "max_video_bytes": MAX_VIDEO_UPLOAD_BYTES,
            },
            "default_model_id": self.get_default_model_id(),
            "active_model_id": self.active_model_id,
            "cpu_only": self._cpu_only,
            "ort_providers": list(self._ort_providers) if self._ort_providers else None,
        }
