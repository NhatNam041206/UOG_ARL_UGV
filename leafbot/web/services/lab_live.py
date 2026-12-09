"""Live settings for the Web Lab: validate a candidate config, then apply it without a restart
when that is safe, restart when it is not, and fall back to the previous settings on failure.

Decision table (handoff section 1, 5):
- no live session: the settings are stored; the next Start uses them ("stored").
- same source and model, only hot-swappable stages changed: queued for the next frame
  boundary ("queued"). A detector change reloads only the detector inside the live thread;
  if that load fails the previous detector stays and the error is shown in `last_apply`.
- source, preprocess, ROI, mode or calibrator changed, or the source spec changed: the live
  session is restarted ("restarted"). If the restart fails, the previous session is restarted
  and the response carries the error ("fallback").
Invalid configs never reach the live session: `validate_config` raises before anything changes.
"""

from __future__ import annotations

import copy
from typing import Any

from leafbot.web.services.lab_context import LabContext
from leafbot.web.services.lab_models import (
    apply_model_override,
    describe_models,
    find_matching_model_id,
    inspect_config_models,
)
from leafbot.web.services.lab_store import LabError
from leafbot.web.services.live_manager import (
    LiveSessionManager,
    parse_live_source_spec,
    restart_fields,
)
from leafbot.web.services.pipeline_service import PipelineService
from leafbot.web.services.profiles_service import validate_config

VALID_PACING = frozenset({"realtime", "fast"})
REPLAY_SPEED = {"realtime": 1.0, "fast": 1.0}  # "fast" uses true unpaced mode in PacedSourceWrapper


def resolve_lab_source(spec: str, lab: LabContext) -> str:
    """Map `clip:<id>` (a stored clip replayed as the live source) to `video:<raw path>`."""
    if spec.startswith("clip:"):
        return f"video:{lab.clips.raw_path(spec[len('clip:') :].strip())}"
    return spec


def build_candidate(
    config_raw: dict[str, Any],
    source_spec: str,
    live: LiveSessionManager,
    *,
    lab: LabContext | None = None,
    model_id: str | None = None,
    apply_model: bool = True,
    require_models_present: bool = False,
) -> dict[str, Any]:
    """Validate `config_raw`, apply selected `model_id` (if any), and resolve `models/...` paths."""
    resolved = live.resolve_source(source_spec)
    try:
        src_cfg = parse_live_source_spec(resolved, live.pipeline_service.store.root / "recordings")
    except ValueError as exc:
        raise LabError(422, str(exc)) from exc
    mode = "sync" if src_cfg["type"] in {"video", "replay"} else "realtime"
    # Always validate the submitted config first so invalid detector/stage fields return 422.
    candidate = validate_config({**config_raw, "source": src_cfg, "sinks": [], "mode": mode})
    if apply_model and model_id and str(model_id).strip() and lab is not None:
        patched = apply_model_override(
            candidate,
            str(model_id).strip(),
            models_dir=lab.models_dir,
            pipeline_svc=live.pipeline_service,
        )
        candidate = validate_config({**patched, "source": src_cfg, "sinks": [], "mode": mode})
    if lab is not None:
        minfo = inspect_config_models(
            candidate, models_dir=lab.models_dir, repo_root=lab.profiles.repo_root
        )
        if require_models_present and minfo["model_status"] == "missing":
            raise LabError(400, "; ".join(minfo["missing_files"]))
        candidate = minfo["resolved_config"]
    return candidate


def _pick_preferred_local_model(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the best local ML model (preferring OpenVINO INT8 > OpenVINO > ONNX > PyTorch)."""
    locals_only = [m for m in models if m.get("source") == "models_dir"]
    if not locals_only:
        return None

    def _rank(row: dict[str, Any]) -> tuple[int, int, str]:
        det = str(row.get("detector_type") or "")
        prec = str(row.get("precision") or "").lower()
        det_rank = {"openvino": 0, "onnx": 1, "yolo_ultralytics": 2, "tensorrt": 3}.get(det, 9)
        prec_rank = {"int8": 0, "fp16": 1, "fp32": 2}.get(prec, 5)
        return (det_rank, prec_rank, str(row.get("id") or ""))

    return sorted(locals_only, key=_rank)[0]


def default_settings(lab: LabContext, pipeline_svc: PipelineService) -> dict[str, Any]:
    """Current settings for the Lab page.

    Precedence:
    1. Last applied settings in this session (`lab.current`).
    2. User-configured startup default profile (when valid and weights exist).
    3. Built-in OpenVINO webcam profile (`webcam_openvino` or `webcam_openvino_guard` with
       guard disabled) when its model files are present on disk.
    4. Any available local model in `models_dir` with fast `preprocess: none` and guard off.
    5. Default registered model in `registry/models.yaml`.
    6. Fallback (`from="none"`, Lab form uses `default.yaml` / `classical_exg`).
    """
    if lab.current is not None:
        return {
            "model_id": lab.current["model_id"],
            "source": lab.current["source"],
            "config": lab.current["config"],
            "profile_id": lab.current.get("profile_id"),
            "from": "applied",
        }

    # 2. User startup default profile
    startup_pid = lab.profiles.get_default_id()
    if startup_pid:
        try:
            rec = lab.profiles.read(startup_pid)
            if rec.get("valid") and rec.get("model_status") != "missing":
                cfg = copy.deepcopy(rec["config"])
                mid = rec["meta"].get("model_id") or find_matching_model_id(
                    cfg,
                    models_dir=lab.models_dir,
                    pipeline_svc=pipeline_svc,
                    repo_root=lab.profiles.repo_root,
                )
                return {
                    "model_id": mid,
                    "source": "camera:0",
                    "config": cfg,
                    "profile_id": startup_pid,
                    "from": "default_profile",
                }
        except LabError:
            pass

    # 3. Built-in OpenVINO webcam profile (guard disabled by default) when weights are present
    for builtin_id in ("builtin:webcam_openvino", "builtin:webcam_openvino_guard"):
        try:
            rec = lab.profiles.read(builtin_id)
        except LabError:
            continue
        if rec.get("valid") and rec.get("model_status") == "ok":
            cfg = copy.deepcopy(rec["config"])
            cfg["source"] = {"type": "camera", "device": 0}
            cfg["preprocess"] = {"method": "none"}
            if isinstance(cfg.get("guard"), dict):
                cfg["guard"]["enabled"] = False
            mid = find_matching_model_id(
                cfg,
                models_dir=lab.models_dir,
                pipeline_svc=pipeline_svc,
                repo_root=lab.profiles.repo_root,
            )
            return {
                "model_id": mid,
                "source": "camera:0",
                "config": validate_config(cfg),
                "profile_id": builtin_id,
                "from": "builtin_openvino",
            }

    # 4. Any local model discovered under models_dir (avoids classical_exg + auto_gamma slowness)
    listing = describe_models(pipeline_svc, models_dir=lab.models_dir)["models"]
    preferred_local = _pick_preferred_local_model(listing)
    if preferred_local is not None:
        base_fast: dict[str, Any] = {
            "source": {"type": "camera", "device": 0},
            "preprocess": {"method": "none"},
            "roi": {"type": "full"},
            "tracker": {"type": "bytetrack", "enabled": True},
            "confidence": {"accept_threshold": 0.55},
            "guard": {"type": "leafness", "enabled": False},
            "sinks": [],
            "mode": "realtime",
        }
        patched = apply_model_override(
            base_fast,
            preferred_local["id"],
            models_dir=lab.models_dir,
            pipeline_svc=pipeline_svc,
        )
        return {
            "model_id": preferred_local["id"],
            "source": "camera:0",
            "config": validate_config(patched),
            "profile_id": None,
            "from": "local_model",
        }

    # 5. Registry default model
    model_id = pipeline_svc.get_default_model_id()
    if model_id is None:
        return {
            "model_id": None,
            "source": "camera:0",
            "config": None,
            "profile_id": "builtin:default",
            "from": "none",
        }
    _, cfg = pipeline_svc.build_pipeline_config(
        model_id,
        source={"type": "camera", "device": 0},
        sinks=[],
        mode="realtime",
    )
    dump = cfg.model_dump(mode="json")
    dump["source"] = {"type": "camera", "device": 0}
    return {
        "model_id": model_id,
        "source": "camera:0",
        "config": dump,
        "profile_id": None,
        "from": "default_model",
    }


def apply_live_settings(
    live: LiveSessionManager,
    lab: LabContext,
    *,
    source_spec: str,
    model_id: str,
    config_raw: dict[str, Any],
    pacing: str = "realtime",
    loop_video: bool = True,
    raw_overlay: bool | None = None,
    display_mode: str | None = None,
    show_labels: bool | None = None,
    show_masks: bool | None = None,
) -> dict[str, Any]:
    if pacing not in VALID_PACING:
        raise LabError(422, "pacing must be 'realtime' or 'fast'.")
    status = live.status()
    old = live.active_config() or {}
    # Apply dropdown model override unless the user kept the same running model_id AND
    # explicitly switched the detector plugin type inside the Modules form.
    raw_det = config_raw.get("detector") if isinstance(config_raw, dict) else None
    old_det = old.get("detector") if isinstance(old, dict) else None
    explicit_module_swap = (
        bool(status.get("active"))
        and bool(model_id)
        and model_id == status.get("model_id")
        and isinstance(raw_det, dict)
        and isinstance(old_det, dict)
        and raw_det.get("type") != old_det.get("type")
    )
    should_override = bool(model_id and str(model_id).strip()) and not explicit_module_swap

    candidate = build_candidate(
        config_raw,
        source_spec,
        live,
        lab=lab,
        model_id=model_id,
        apply_model=should_override,
    )
    if model_id and not model_id.startswith("local:"):
        live.pipeline_service.get_eligible_model(model_id)  # ValueError/KeyError -> caller maps it

    if not status["active"]:
        lab.current = {"model_id": model_id, "source": source_spec, "config": candidate}
        return {"applied": "stored", "live": status, "config": candidate}

    restart = restart_fields(old, candidate)
    pacing_changed = status.get("pacing") != pacing
    if restart or pacing_changed or status["source"] != source_spec:
        previous_source = status["source"]
        previous_model = status["model_id"]
        previous_pacing = str(status.get("pacing") or "realtime")
        try:
            live.start_with_config(
                source_spec,
                model_id,
                candidate,
                loop_video=loop_video,
                pacing=pacing,
                raw_overlay=raw_overlay,
                display_mode=display_mode,
                show_labels=show_labels,
                show_masks=show_masks,
            )
            lab.current = {"model_id": model_id, "source": source_spec, "config": candidate}
            return {
                "applied": "restarted",
                "restart_fields": restart,
                "live": live.status(),
                "config": candidate,
            }
        except Exception as exc:  # the detector or source failed to load
            error = str(exc)
            if previous_source and previous_model:
                try:
                    live.start_with_config(
                        previous_source,
                        previous_model,
                        old,
                        loop_video=loop_video,
                        pacing=previous_pacing,
                    )
                except Exception as exc2:
                    error = f"{error} (restoring the previous session also failed: {exc2})"
            return {"applied": "fallback", "error": error, "live": live.status()}

    if (
        display_mode is not None
        or show_labels is not None
        or show_masks is not None
        or raw_overlay is not None
    ):
        live.set_display_options(
            display_mode=display_mode,  # type: ignore[arg-type]
            show_labels=show_labels,
            show_masks=show_masks,
            raw_overlay=raw_overlay,
        )
    live.queue_apply(model_id, candidate)
    lab.current = {"model_id": model_id, "source": source_spec, "config": candidate}
    return {"applied": "queued", "live": live.status(), "config": candidate}
