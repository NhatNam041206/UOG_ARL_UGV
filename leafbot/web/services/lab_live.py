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

from typing import Any

from leafbot.web.services.lab_context import LabContext
from leafbot.web.services.lab_models import inspect_config_models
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
    require_models_present: bool = False,
) -> dict[str, Any]:
    """Validate `config_raw` with the live source applied and resolve `models/...` paths."""
    resolved = live.resolve_source(source_spec)
    try:
        src_cfg = parse_live_source_spec(resolved, live.pipeline_service.store.root / "recordings")
    except ValueError as exc:
        raise LabError(422, str(exc)) from exc
    mode = "sync" if src_cfg["type"] in {"video", "replay"} else "realtime"
    candidate = validate_config({**config_raw, "source": src_cfg, "sinks": [], "mode": mode})
    if lab is not None:
        minfo = inspect_config_models(
            candidate, models_dir=lab.models_dir, repo_root=lab.profiles.repo_root
        )
        if require_models_present and minfo["model_status"] == "missing":
            raise LabError(400, "; ".join(minfo["missing_files"]))
        candidate = minfo["resolved_config"]
    return candidate


def default_settings(lab: LabContext, pipeline_svc: PipelineService) -> dict[str, Any]:
    """Current settings for the Lab page: last applied, else the default registered model."""
    if lab.current is not None:
        return {
            "model_id": lab.current["model_id"],
            "source": lab.current["source"],
            "config": lab.current["config"],
            "from": "applied",
        }
    model_id = pipeline_svc.get_default_model_id()
    if model_id is None:
        return {"model_id": None, "source": "camera:0", "config": None, "from": "none"}
    _, cfg = pipeline_svc.build_pipeline_config(
        model_id,
        source={"type": "camera", "device": 0},
        sinks=[],
        mode="realtime",
    )
    dump = cfg.model_dump(mode="json")
    dump["source"] = {"type": "camera", "device": 0}
    return {"model_id": model_id, "source": "camera:0", "config": dump, "from": "default_model"}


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
) -> dict[str, Any]:
    if pacing not in VALID_PACING:
        raise LabError(422, "pacing must be 'realtime' or 'fast'.")
    candidate = build_candidate(config_raw, source_spec, live, lab=lab)
    if model_id and not model_id.startswith("local:"):
        live.pipeline_service.get_eligible_model(model_id)  # ValueError/KeyError -> caller maps it
    status = live.status()

    if not status["active"]:
        lab.current = {"model_id": model_id, "source": source_spec, "config": candidate}
        return {"applied": "stored", "live": status}

    old = live.active_config() or {}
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
            )
            return {"applied": "restarted", "restart_fields": restart, "live": live.status()}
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

    if display_mode is not None or show_labels is not None or raw_overlay is not None:
        live.set_display_options(
            display_mode=display_mode,  # type: ignore[arg-type]
            show_labels=show_labels,
            raw_overlay=raw_overlay,
        )
    live.queue_apply(model_id, candidate)
    return {"applied": "queued", "live": live.status()}
