"""Sequential A/B profile comparison on the same image or stored clip (Web Lab).

Obeys the single-resident-model invariant by acquiring the pipeline slot once and running
side A completely, closing it, then running side B, and releasing the slot. Each side may
use a different profile and/or a different detector model (registry or `models_dir`).
"""

from __future__ import annotations

import copy
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.core.config import PipelineConfig
from leafbot.core.pipeline import Pipeline
from leafbot.core.types import Frame, FrameResult
from leafbot.sinks.jsonl import frame_result_to_record
from leafbot.sinks.overlay import DisplayMode, render_overlay
from leafbot.web.services.lab_context import LabContext
from leafbot.web.services.lab_models import describe_models, inspect_config_models
from leafbot.web.services.lab_store import LabError
from leafbot.web.services.pipeline_service import PipelineService
from leafbot.web.services.profiles_service import diff_configs, validate_config

DEFAULT_COMPARE_CLIP_MAX_FRAMES = 120


def _resolve_profile_side(
    lab: LabContext,
    pipeline_svc: PipelineService,
    *,
    profile_id: str,
    model_id: str | None = None,
) -> tuple[str, dict[str, Any], str | None]:
    """Resolve `(profile_name, validated_config, resolved_model_id)` for one A/B side."""
    if profile_id == "current":
        if lab.current is None or not lab.current.get("config"):
            raise LabError(400, "No current Lab settings applied yet; choose a saved profile.")
        profile_name = "Current settings"
        base_cfg = copy.deepcopy(lab.current["config"])
        effective_model = model_id or lab.current.get("model_id")
    else:
        rec = lab.profiles.read(profile_id)
        if not rec["valid"]:
            raise LabError(422, f"Profile '{profile_id}' is invalid: {rec['error']}")
        profile_name = str(rec["meta"].get("name") or profile_id)
        base_cfg = copy.deepcopy(rec["config"])
        effective_model = model_id or rec["meta"].get("model_id")

    if effective_model:
        base_cfg = _apply_model_override(base_cfg, effective_model, lab, pipeline_svc)

    minfo = inspect_config_models(
        base_cfg, models_dir=lab.models_dir, repo_root=lab.profiles.repo_root
    )
    if minfo["model_status"] == "missing":
        raise LabError(400, "; ".join(minfo["missing_files"]))
    resolved_cfg = validate_config(minfo["resolved_config"])
    return profile_name, resolved_cfg, effective_model


def _apply_model_override(
    config: dict[str, Any],
    model_id: str,
    lab: LabContext,
    pipeline_svc: PipelineService,
) -> dict[str, Any]:
    """Patch `config['detector']` (and calibrator if present) from a registry or local model."""
    out = copy.deepcopy(config)
    if model_id.startswith("local:"):
        listing = describe_models(pipeline_svc, models_dir=lab.models_dir)["models"]
        match = next((m for m in listing if m["id"] == model_id), None)
        if match is None:
            raise LabError(404, f"Local model '{model_id}' not found in {lab.models_dir}.")
        det_type = match["detector_type"]
        det_cfg: dict[str, Any] = {"type": det_type, "weights": match["weights"]}
        if match.get("input_size"):
            det_cfg["imgsz"] = int(match["input_size"])
        if det_type == "openvino":
            det_cfg["device"] = "CPU"
        out["detector"] = det_cfg
        if match.get("calibrator"):
            out.setdefault("confidence", {})["calibrator"] = match["calibrator"]
        return out

    _, model_cfg = pipeline_svc.build_pipeline_config(
        model_id,
        source={"type": "image", "path": "memory.png"},
        sinks=[],
        mode="sync",
    )
    model_dump = model_cfg.model_dump(mode="json")
    out["detector"] = model_dump["detector"]
    if model_dump.get("confidence", {}).get("calibrator"):
        out.setdefault("confidence", {})["calibrator"] = model_dump["confidence"]["calibrator"]
    return out


def _enforce_cpu_only(cfg: dict[str, Any], pipeline_svc: PipelineService) -> dict[str, Any]:
    """Honor `LEAFBOT_WEB_CPU_ONLY` inside A/B comparison runs."""
    if not getattr(pipeline_svc, "_cpu_only", False):
        return cfg
    patched = copy.deepcopy(cfg)
    det = patched.get("detector")
    if isinstance(det, dict):
        dtype = det.get("type")
        if dtype == "onnx":
            det["providers"] = ["CPUExecutionProvider"]
        elif dtype == "openvino":
            det["device"] = "CPU"
        elif dtype in {"yolo_ultralytics", "rfdetr", "mmdet"}:
            det["device"] = "cpu"
    return patched


def _summarize_single_result(result: FrameResult) -> dict[str, Any]:
    rec = frame_result_to_record(result)
    leaves = rec.get("leaves") or []
    accepted = sum(1 for lf in leaves if lf.get("status") == "accepted")
    uncertain = sum(1 for lf in leaves if lf.get("status") == "uncertain")
    rejected = sum(1 for lf in leaves if lf.get("status") == "rejected")
    reasons: dict[str, int] = dict(
        Counter(
            str(lf["reject_reason"])
            for lf in leaves
            if lf.get("status") != "accepted" and lf.get("reject_reason")
        )
    )
    total_ms = float(result.timings_ms.get("total", 0.0))
    fps = round(1000.0 / total_ms, 2) if total_ms > 0.0 else 0.0
    return {
        "fps": fps,
        "total_ms": round(total_ms, 3),
        "timings_ms": {k: round(float(v), 3) for k, v in result.timings_ms.items()},
        "accepted": accepted,
        "uncertain": uncertain,
        "rejected": rejected,
        "reject_reasons": reasons,
        "leaves": leaves,
    }


def _run_image_side(
    image_bgr: np.ndarray,
    config_dict: dict[str, Any],
    *,
    out_png: Path,
    display_mode: DisplayMode | None,
    show_labels: bool,
    pipeline_svc: PipelineService,
) -> dict[str, Any]:
    cfg_dict = _enforce_cpu_only(config_dict, pipeline_svc)
    cfg_dict = {
        **cfg_dict,
        "source": {"type": "image", "path": "compare_input.png"},
        "sinks": [],
        "mode": "sync",
    }
    cfg = PipelineConfig.model_validate(cfg_dict)
    pipeline = Pipeline(cfg, warmup_frames=0)
    try:
        frame = Frame(
            image=image_bgr.copy(),
            frame_id=0,
            timestamp=0.0,
            session_id="lab_compare",
            camera_id="upload",
        )
        result = pipeline.process_frame(frame)
        overlay = render_overlay(result, display_mode=display_mode, show_labels=show_labels)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_png), overlay)
        metrics = _summarize_single_result(result)
        return {
            "detector_type": cfg.detector.type,
            "guard_enabled": bool(cfg.guard.enabled),
            "metrics": metrics,
        }
    finally:
        pipeline.close()


def _run_clip_side(
    clip_path: Path,
    config_dict: dict[str, Any],
    *,
    out_video: Path,
    out_preview: Path,
    max_frames: int,
    display_mode: DisplayMode | None,
    show_labels: bool,
    pipeline_svc: PipelineService,
) -> dict[str, Any]:
    cfg_dict = _enforce_cpu_only(config_dict, pipeline_svc)
    cfg_dict = {
        **cfg_dict,
        "source": {"type": "video", "path": str(clip_path), "max_frames": int(max_frames)},
        "sinks": [],
        "mode": "sync",
    }
    cfg = PipelineConfig.model_validate(cfg_dict)
    pipeline = Pipeline(cfg, warmup_frames=0)

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    frames_count = 0
    total_accepted = 0
    total_uncertain = 0
    total_rejected = 0
    reasons: Counter[str] = Counter()
    stage_sums: Counter[str] = Counter()
    preview_written = False
    t0 = time.perf_counter()

    try:
        for res in pipeline.iter_results(max_frames=max_frames):
            overlay = render_overlay(res, display_mode=display_mode, show_labels=show_labels)
            if writer is None:
                h, w = overlay.shape[:2]
                fps = float(res.frame.meta.get("fps") or 15.0)
                if fps <= 0.0:
                    fps = 15.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_video), fourcc, fps, (w, h))
            writer.write(overlay)
            if not preview_written:
                cv2.imwrite(str(out_preview), overlay)
                preview_written = True

            frames_count += 1
            for det in res.detections:
                if det.status == "accepted":
                    total_accepted += 1
                elif det.status == "uncertain":
                    total_uncertain += 1
                    if det.reject_reason:
                        reasons[det.reject_reason] += 1
                else:
                    total_rejected += 1
                    if det.reject_reason:
                        reasons[det.reject_reason] += 1
            for k, v in res.timings_ms.items():
                stage_sums[k] += float(v)
    finally:
        if writer is not None:
            writer.release()
        pipeline.close()

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    mean_timings = (
        {k: round(v / frames_count, 3) for k, v in stage_sums.items()} if frames_count else {}
    )
    mean_total_ms = float(mean_timings.get("total", 0.0))
    mean_fps = (
        round(1000.0 / mean_total_ms, 2)
        if mean_total_ms > 0.0
        else round(frames_count / elapsed_s, 2)
    )
    return {
        "detector_type": cfg.detector.type,
        "guard_enabled": bool(cfg.guard.enabled),
        "metrics": {
            "frames": frames_count,
            "fps": mean_fps,
            "total_ms": round(mean_total_ms, 3),
            "timings_ms": mean_timings,
            "accepted": total_accepted,
            "uncertain": total_uncertain,
            "rejected": total_rejected,
            "reject_reasons": dict(reasons),
        },
    }


def compare_image_ab(
    image_bytes: bytes,
    *,
    lab: LabContext,
    pipeline_svc: PipelineService,
    profile_a: str,
    profile_b: str,
    model_a: str | None = None,
    model_b: str | None = None,
    raw_overlay: bool = False,
    display_mode: DisplayMode | None = None,
    show_labels: bool = True,
) -> dict[str, Any]:
    """Run Profile A then Profile B sequentially on the same uploaded image."""
    effective_mode: DisplayMode | None = (
        display_mode if display_mode is not None else ("raw" if raw_overlay else "passed+uncertain")
    )
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise LabError(422, "Could not decode image file.")

    name_a, cfg_a, mod_a = _resolve_profile_side(
        lab, pipeline_svc, profile_id=profile_a, model_id=model_a
    )
    name_b, cfg_b, mod_b = _resolve_profile_side(
        lab, pipeline_svc, profile_id=profile_b, model_id=model_b
    )

    cmp_id = f"cmp_{uuid.uuid4().hex[:10]}"
    out_dir = pipeline_svc.store.root / "runs" / "web" / "lab_compare" / cmp_id
    owner = f"lab-compare:{cmp_id}"

    pipeline_svc.acquire_slot(owner)
    try:
        pipeline_svc.unload_active_model()
        left_res = _run_image_side(
            img,
            cfg_a,
            out_png=out_dir / "a.png",
            display_mode=effective_mode,
            show_labels=show_labels,
            pipeline_svc=pipeline_svc,
        )
        right_res = _run_image_side(
            img,
            cfg_b,
            out_png=out_dir / "b.png",
            display_mode=effective_mode,
            show_labels=show_labels,
            pipeline_svc=pipeline_svc,
        )
    finally:
        pipeline_svc.release_slot(owner)

    return {
        "compare_id": cmp_id,
        "kind": "image",
        "execution": "sequential",
        "raw_overlay": effective_mode == "raw",
        "display_mode": effective_mode,
        "show_labels": show_labels,
        "left": {
            "profile_id": profile_a,
            "profile_name": name_a,
            "model_id": mod_a,
            "overlay_url": f"/api/web-assets/lab_compare/{cmp_id}/a.png",
            **left_res,
        },
        "right": {
            "profile_id": profile_b,
            "profile_name": name_b,
            "model_id": mod_b,
            "overlay_url": f"/api/web-assets/lab_compare/{cmp_id}/b.png",
            **right_res,
        },
        "config_diff": diff_configs(cfg_a, cfg_b),
    }


def compare_clip_ab(
    clip_id: str,
    *,
    lab: LabContext,
    pipeline_svc: PipelineService,
    profile_a: str,
    profile_b: str,
    model_a: str | None = None,
    model_b: str | None = None,
    max_frames: int = DEFAULT_COMPARE_CLIP_MAX_FRAMES,
    raw_overlay: bool = False,
    display_mode: DisplayMode | None = None,
    show_labels: bool = True,
) -> dict[str, Any]:
    """Run Profile A then Profile B sequentially on the same stored clip."""
    effective_mode: DisplayMode | None = (
        display_mode if display_mode is not None else ("raw" if raw_overlay else "passed+uncertain")
    )
    clip_path = lab.clips.raw_path(clip_id)
    name_a, cfg_a, mod_a = _resolve_profile_side(
        lab, pipeline_svc, profile_id=profile_a, model_id=model_a
    )
    name_b, cfg_b, mod_b = _resolve_profile_side(
        lab, pipeline_svc, profile_id=profile_b, model_id=model_b
    )

    cmp_id = f"cmp_{uuid.uuid4().hex[:10]}"
    out_dir = pipeline_svc.store.root / "runs" / "web" / "lab_compare" / cmp_id
    owner = f"lab-compare:{cmp_id}"

    pipeline_svc.acquire_slot(owner)
    try:
        pipeline_svc.unload_active_model()
        left_res = _run_clip_side(
            clip_path,
            cfg_a,
            out_video=out_dir / "a.mp4",
            out_preview=out_dir / "a_preview.png",
            max_frames=max_frames,
            display_mode=effective_mode,
            show_labels=show_labels,
            pipeline_svc=pipeline_svc,
        )
        right_res = _run_clip_side(
            clip_path,
            cfg_b,
            out_video=out_dir / "b.mp4",
            out_preview=out_dir / "b_preview.png",
            max_frames=max_frames,
            display_mode=effective_mode,
            show_labels=show_labels,
            pipeline_svc=pipeline_svc,
        )
    finally:
        pipeline_svc.release_slot(owner)

    return {
        "compare_id": cmp_id,
        "kind": "clip",
        "clip_id": clip_id,
        "execution": "sequential",
        "raw_overlay": effective_mode == "raw",
        "display_mode": effective_mode,
        "show_labels": show_labels,
        "left": {
            "profile_id": profile_a,
            "profile_name": name_a,
            "model_id": mod_a,
            "video_url": f"/api/web-assets/lab_compare/{cmp_id}/a.mp4",
            "overlay_url": f"/api/web-assets/lab_compare/{cmp_id}/a_preview.png",
            **left_res,
        },
        "right": {
            "profile_id": profile_b,
            "profile_name": name_b,
            "model_id": mod_b,
            "video_url": f"/api/web-assets/lab_compare/{cmp_id}/b.mp4",
            "overlay_url": f"/api/web-assets/lab_compare/{cmp_id}/b_preview.png",
            **right_res,
        },
        "config_diff": diff_configs(cfg_a, cfg_b),
    }
