"""REST endpoints of the Web Lab (`/api/lab/*`): capabilities, profiles, models, clips, live apply.

Every state-changing request under `/api/lab/` passes the same-origin check installed in
`app.py` (CSRF-safe because the Lab can open a camera). Errors from the Lab services are
`LabError` objects that carry the HTTP status; they are converted here.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar
from urllib.parse import urlparse

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from leafbot.sinks.overlay import VALID_DISPLAY_MODES, DisplayMode
from leafbot.web.api.routes import _read_upload_with_limit
from leafbot.web.services.clips_service import MAX_UPLOAD_BYTES, ClipStore
from leafbot.web.services.lab_compare import (
    DEFAULT_COMPARE_CLIP_MAX_FRAMES,
    compare_clip_ab,
    compare_image_ab,
)
from leafbot.web.services.lab_context import LabContext
from leafbot.web.services.lab_live import (
    VALID_PACING,
    apply_live_settings,
    build_candidate,
    default_settings,
)
from leafbot.web.services.lab_models import describe_models, inspect_config_models
from leafbot.web.services.lab_schema import build_capabilities
from leafbot.web.services.lab_store import LabError, safe_child
from leafbot.web.services.pipeline_service import MAX_IMAGE_UPLOAD_BYTES, ModelBusyError
from leafbot.web.services.profiles_service import MAX_IMPORT_BYTES, validate_config

T = TypeVar("T")
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_RUN_ID_RE = re.compile(r"^run-[0-9]{8}T[0-9]{6,12}-[0-9a-f]{6}$")


def same_origin_violation(method: str, headers: Any) -> bool:
    """True when a state-changing request comes from another origin (CSRF guard)."""
    if method.upper() not in UNSAFE_METHODS:
        return False
    host = headers.get("host", "")
    origin = headers.get("origin")
    if origin is not None and urlparse(origin).netloc != host:
        return True
    fetch_site = headers.get("sec-fetch-site")
    return fetch_site is not None and fetch_site not in {"same-origin", "none"}


def _call(fn: Callable[[], T]) -> T:
    """Run a Lab service call and convert `LabError` into an HTTP error response."""
    try:
        return fn()
    except LabError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _live_call(fn: Callable[[], T]) -> T:
    """Like `_call`, plus busy-slot (409), unknown model (404) and validation (422) errors."""
    try:
        return fn()
    except LabError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except ModelBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=str(exc.args[0]) if exc.args else "Not found."
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ProfileCreateRequest(BaseModel):
    name: str
    notes: str = ""
    tags: list[str] = Field(default_factory=list)
    config: dict[str, Any]
    model_id: str | None = None


class ProfileUpdateRequest(BaseModel):
    base_version: str
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None
    config: dict[str, Any] | None = None
    model_id: str | None = None


class ProfileDuplicateRequest(BaseModel):
    name: str | None = None


class DefaultProfileRequest(BaseModel):
    id: str


class QuotaRequest(BaseModel):
    quota_gb: float = Field(gt=0.0, le=10000.0)


class RecordStartRequest(BaseModel):
    device: str | int = 0
    max_seconds: float | None = Field(default=None, gt=0.0, le=3600.0)
    name: str | None = None
    width: int | None = Field(default=None, ge=16, le=7680)
    height: int | None = Field(default=None, ge=16, le=4320)
    fps: float | None = Field(default=None, gt=0.0, le=240.0)


class ClipPatchRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None


class TrimRequest(BaseModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(gt=0)
    name: str | None = None


class NegativesRequest(BaseModel):
    frames: list[int] = Field(max_length=100000)
    replace: bool = False


class ClipRunRequest(BaseModel):
    profile_id: str | None = None
    config: dict[str, Any] | None = None
    display_mode: DisplayMode | None = None
    show_labels: bool = True
    show_masks: bool = True


class LiveSettingsRequest(BaseModel):
    source: str = Field(default="camera:0", max_length=512)
    model_id: str | None = None
    config: dict[str, Any]
    pacing: str = "realtime"
    loop_video: bool = True
    raw_overlay: bool | None = None
    display_mode: DisplayMode | None = None
    show_labels: bool | None = None
    show_masks: bool | None = None


class StepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=60)


class OverlayModeRequest(BaseModel):
    raw_overlay: bool | None = None
    display_mode: DisplayMode | None = None
    show_labels: bool | None = None
    show_masks: bool | None = None


class ThresholdsUpdateRequest(BaseModel):
    detector_conf: float | None = Field(default=None, ge=0.0, le=1.0)
    nms_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    accept_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    tau_accept: float | None = Field(default=None, ge=0.0, le=1.0)
    tau_reject: float | None = Field(default=None, ge=0.0, le=1.0)
    min_hits: int | None = Field(default=None, ge=1, le=20)
    ema_alpha: float | None = Field(default=None, gt=0.0, le=1.0)
    guard_enabled: bool | None = None


class AutoHoldRequest(BaseModel):
    mode: str = "off"
    min_streak: int | None = Field(default=None, ge=1, le=1000)


class SnapshotCreateRequest(BaseModel):
    name: str | None = None
    format: str = "png"
    include_annotated: bool = True
    leaf_missed: bool = False
    export_as_negative: bool = False
    profile_id: str | None = None
    notes: str | None = None
    tags: list[str] | None = None


class SnapshotPatchRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None
    leaf_missed: bool | None = None


class CompareClipRequest(BaseModel):
    clip_id: str
    profile_a: str
    profile_b: str
    model_a: str | None = None
    model_b: str | None = None
    max_frames: int = Field(default=DEFAULT_COMPARE_CLIP_MAX_FRAMES, ge=1, le=1000)
    raw_overlay: bool = False
    display_mode: DisplayMode | None = None
    show_labels: bool = True
    show_masks: bool = True


def _lab(request: Request) -> LabContext:
    return request.app.state.lab  # type: ignore[no-any-return]


def build_lab_router() -> APIRouter:
    router = APIRouter(prefix="/api/lab")

    # ----- capabilities (step 1) -------------------------------------------------------
    @router.get("/capabilities")
    async def get_capabilities() -> dict[str, Any]:
        return build_capabilities()

    # ----- model picker (step 3) -------------------------------------------------------
    @router.get("/models")
    async def get_model_picker(request: Request) -> dict[str, Any]:
        pipeline_svc = request.app.state.pipeline_service
        return describe_models(pipeline_svc, models_dir=_lab(request).models_dir)

    # ----- profiles (step 2) ----------------------------------------------------------
    @router.get("/profiles")
    async def list_profiles(
        request: Request, q: str | None = Query(default=None, max_length=200)
    ) -> dict[str, Any]:
        lab = _lab(request)
        return {
            "profiles": lab.profiles.list_profiles(q),
            "default_id": lab.profiles.get_default_id(),
        }

    @router.get("/profiles/trash")
    async def list_profile_trash(request: Request) -> dict[str, Any]:
        return {"trash": _lab(request).profiles.list_trash()}

    @router.get("/profiles/diff")
    async def diff_profiles(
        request: Request,
        a: str = Query(max_length=120),
        b: str = Query(max_length=120),
    ) -> dict[str, Any]:
        rows = _call(lambda: _lab(request).profiles.diff(a, b))
        return {"a": a, "b": b, "changes": rows, "identical": not rows}

    @router.post("/profiles/import")
    async def import_profile(
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> dict[str, Any]:
        data = await _read_upload_with_limit(file, MAX_IMPORT_BYTES, "Profile")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="Profile file must be UTF-8 text.") from exc
        record = _call(lambda: _lab(request).profiles.import_text(text, file.filename))
        return record

    @router.post("/profiles/default")
    async def set_default_profile(request: Request, body: DefaultProfileRequest) -> dict[str, Any]:
        chosen = _call(lambda: _lab(request).profiles.set_default(body.id))
        return {"default_id": chosen}

    @router.post("/profiles/trash/{trash_id}/restore")
    async def restore_profile(request: Request, trash_id: str) -> dict[str, Any]:
        return _call(lambda: _lab(request).profiles.restore(trash_id))

    @router.post("/profiles")
    async def create_profile(request: Request, body: ProfileCreateRequest) -> dict[str, Any]:
        return _call(
            lambda: _lab(request).profiles.create(
                name=body.name,
                notes=body.notes,
                tags=body.tags,
                config=body.config,
                model_id=body.model_id,
            )
        )

    @router.get("/profiles/{profile_id}")
    async def get_profile(request: Request, profile_id: str) -> dict[str, Any]:
        record = _call(lambda: _lab(request).profiles.read(profile_id))
        return _lab(request).profiles.public(record, with_config=True)

    @router.put("/profiles/{profile_id}")
    async def update_profile(
        request: Request, profile_id: str, body: ProfileUpdateRequest
    ) -> dict[str, Any]:
        patch = body.model_dump(exclude_unset=True, exclude={"base_version"})
        return _call(
            lambda: _lab(request).profiles.update(
                profile_id, base_version=body.base_version, patch=patch
            )
        )

    @router.post("/profiles/{profile_id}/duplicate")
    async def duplicate_profile(
        request: Request, profile_id: str, body: ProfileDuplicateRequest | None = None
    ) -> dict[str, Any]:
        new_name = body.name if body is not None else None
        return _call(lambda: _lab(request).profiles.create_from_record(profile_id, name=new_name))

    @router.delete("/profiles/{profile_id}")
    async def delete_profile(
        request: Request, profile_id: str, confirm: bool = Query(default=False)
    ) -> dict[str, Any]:
        trash_id = _call(lambda: _lab(request).profiles.delete(profile_id, confirm=confirm))
        return {
            "deleted": profile_id,
            "trash_id": trash_id,
            "undo": f"/api/lab/profiles/trash/{trash_id}/restore",
        }

    @router.get("/profiles/{profile_id}/export")
    async def export_profile(request: Request, profile_id: str) -> Response:
        text = _call(lambda: _lab(request).profiles.export_yaml(profile_id))
        return Response(
            content=text,
            media_type="application/x-yaml",
            headers={"Content-Disposition": f'attachment; filename="{profile_id}.yaml"'},
        )

    # ----- live settings and apply (step 6) --------------------------------------------
    @router.get("/live/settings")
    async def get_live_settings(request: Request) -> dict[str, Any]:
        live = request.app.state.live_manager
        settings = default_settings(_lab(request), request.app.state.pipeline_service)
        return {**settings, "live": live.status(), "active_config": live.active_config()}

    @router.get("/live/status")
    async def get_lab_live_status(request: Request) -> dict[str, Any]:
        return request.app.state.live_manager.status()  # type: ignore[no-any-return]

    @router.post("/live/start")
    async def lab_live_start(request: Request, body: LiveSettingsRequest) -> dict[str, Any]:
        live = request.app.state.live_manager
        lab = _lab(request)

        def _start() -> dict[str, Any]:
            if body.pacing not in VALID_PACING:
                raise LabError(422, "pacing must be 'realtime' or 'fast'.")
            chosen_model = body.model_id or ""
            candidate = build_candidate(
                body.config,
                body.source,
                live,
                lab=lab,
                model_id=chosen_model or None,
                require_models_present=True,
            )
            try:
                live.start_with_config(
                    body.source,
                    chosen_model,
                    candidate,
                    loop_video=body.loop_video,
                    pacing=body.pacing,
                    raw_overlay=body.raw_overlay,
                    display_mode=body.display_mode,
                    show_labels=body.show_labels,
                    show_masks=body.show_masks,
                )
            except ModelBusyError:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not start: {exc}") from exc
            lab.current = {"model_id": chosen_model, "source": body.source, "config": candidate}
            return {**live.status(), "config": candidate}

        return _live_call(_start)

    @router.post("/live/apply")
    async def lab_live_apply(request: Request, body: LiveSettingsRequest) -> dict[str, Any]:
        live = request.app.state.live_manager
        return _live_call(
            lambda: apply_live_settings(
                live,
                _lab(request),
                source_spec=body.source,
                model_id=body.model_id or "",
                config_raw=body.config,
                pacing=body.pacing,
                loop_video=body.loop_video,
                raw_overlay=body.raw_overlay,
                display_mode=body.display_mode,
                show_labels=body.show_labels,
                show_masks=body.show_masks,
            )
        )

    @router.post("/live/stop")
    async def lab_live_stop(request: Request) -> dict[str, Any]:
        return request.app.state.live_manager.stop()  # type: ignore[no-any-return]

    @router.post("/live/pause")
    async def lab_live_pause(request: Request) -> dict[str, Any]:
        live = request.app.state.live_manager
        try:
            return live.pause()  # type: ignore[no-any-return]
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/live/resume")
    async def lab_live_resume(request: Request) -> dict[str, Any]:
        live = request.app.state.live_manager
        try:
            return live.resume()  # type: ignore[no-any-return]
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/live/step")
    async def lab_live_step(request: Request, body: StepRequest | None = None) -> dict[str, Any]:
        live = request.app.state.live_manager
        steps = body.steps if body is not None else 1
        try:
            return live.step(steps)  # type: ignore[no-any-return]
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/live/hold")
    async def lab_live_hold(request: Request) -> dict[str, Any]:
        live = request.app.state.live_manager
        try:
            return live.hold_frame(reason="manual")  # type: ignore[no-any-return]
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/live/release")
    async def lab_live_release(request: Request) -> dict[str, Any]:
        return request.app.state.live_manager.release_hold()  # type: ignore[no-any-return]

    @router.post("/live/auto-hold")
    async def lab_live_auto_hold(request: Request, body: AutoHoldRequest) -> dict[str, Any]:
        live = request.app.state.live_manager
        try:
            return live.set_auto_hold(  # type: ignore[no-any-return]
                mode=body.mode,
                min_streak=body.min_streak,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/live/overlay")
    async def lab_live_overlay(request: Request, body: OverlayModeRequest) -> dict[str, Any]:
        live = request.app.state.live_manager
        try:
            return live.set_display_options(  # type: ignore[no-any-return]
                display_mode=body.display_mode,
                show_labels=body.show_labels,
                show_masks=body.show_masks,
                raw_overlay=body.raw_overlay,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/live/thresholds")
    async def get_live_thresholds(request: Request) -> dict[str, Any]:
        live = request.app.state.live_manager
        lab = _lab(request)
        active = live.active_config() or (lab.current or {}).get("config") or validate_config({})
        det = active.get("detector") or {}
        post = active.get("postprocess") or {}
        conf = active.get("confidence") or {}
        guard = active.get("guard") or {}
        defaults = validate_config({})
        return {
            "values": {
                "detector_conf": det.get("conf"),
                "nms_iou": post.get("nms_iou"),
                "accept_threshold": conf.get("accept_threshold"),
                "tau_accept": guard.get("tau_accept"),
                "tau_reject": guard.get("tau_reject"),
                "min_hits": guard.get("min_hits"),
                "ema_alpha": guard.get("ema_alpha"),
                "guard_enabled": bool(guard.get("enabled", False)),
            },
            "defaults": {
                "detector_conf": (defaults.get("detector") or {}).get("conf", 0.25),
                "nms_iou": (defaults.get("postprocess") or {}).get("nms_iou", 0.6),
                "accept_threshold": (defaults.get("confidence") or {}).get(
                    "accept_threshold", 0.55
                ),
                "tau_accept": (defaults.get("guard") or {}).get("tau_accept", 0.55),
                "tau_reject": (defaults.get("guard") or {}).get("tau_reject", 0.35),
                "min_hits": (defaults.get("guard") or {}).get("min_hits", 2),
                "ema_alpha": (defaults.get("guard") or {}).get("ema_alpha", 0.6),
            },
            "display_mode": live.status().get("display_mode", "passed+uncertain"),
            "show_labels": live.status().get("show_labels", True),
            "show_masks": live.status().get("show_masks", True),
        }

    @router.post("/live/thresholds")
    async def post_live_thresholds(
        request: Request, body: ThresholdsUpdateRequest
    ) -> dict[str, Any]:
        live = request.app.state.live_manager
        lab = _lab(request)

        def _update() -> dict[str, Any]:
            base = live.active_config() or (lab.current or {}).get("config")
            if base is None:
                settings = default_settings(lab, request.app.state.pipeline_service)
                base = settings.get("config") or validate_config({})
            merged = dict(base)
            det = dict(merged.get("detector") or {})
            post = dict(merged.get("postprocess") or {})
            conf = dict(merged.get("confidence") or {})
            guard = dict(merged.get("guard") or {})

            if body.detector_conf is not None:
                det["conf"] = body.detector_conf
            if body.nms_iou is not None:
                post["nms_iou"] = body.nms_iou
            if body.accept_threshold is not None:
                conf["accept_threshold"] = body.accept_threshold
            if body.tau_accept is not None:
                guard["tau_accept"] = body.tau_accept
            if body.tau_reject is not None:
                guard["tau_reject"] = body.tau_reject
            if body.min_hits is not None:
                guard["min_hits"] = body.min_hits
            if body.ema_alpha is not None:
                guard["ema_alpha"] = body.ema_alpha
            if body.guard_enabled is not None:
                guard["enabled"] = body.guard_enabled

            merged["detector"] = det
            merged["postprocess"] = post
            merged["confidence"] = conf
            merged["guard"] = guard
            canonical = validate_config(merged)
            res = live.apply_thresholds_live(canonical)
            if lab.current is not None:
                lab.current = {**lab.current, "config": canonical}
            else:
                lab.current = {
                    "model_id": live.status().get("model_id") or "",
                    "source": live.status().get("source") or "camera:0",
                    "config": canonical,
                }
            return {**res, "config": canonical}

        return _live_call(_update)

    # ----- A/B compare (profile A vs B on image or clip, sequential) -------------------
    @router.post("/compare/image")
    async def lab_compare_image(
        request: Request,
        file: Annotated[UploadFile, File()],
        profile_a: Annotated[str, Form()],
        profile_b: Annotated[str, Form()],
        model_a: Annotated[str | None, Form()] = None,
        model_b: Annotated[str | None, Form()] = None,
        raw_overlay: Annotated[bool, Form()] = False,
        display_mode: Annotated[str | None, Form()] = None,
        show_labels: Annotated[bool, Form()] = True,
    ) -> dict[str, Any]:
        if display_mode is not None and display_mode not in VALID_DISPLAY_MODES:
            raise HTTPException(
                status_code=422,
                detail=f"display_mode must be one of {sorted(VALID_DISPLAY_MODES)}.",
            )
        data = await _read_upload_with_limit(file, MAX_IMAGE_UPLOAD_BYTES, "Image")
        return _live_call(
            lambda: compare_image_ab(
                data,
                lab=_lab(request),
                pipeline_svc=request.app.state.pipeline_service,
                profile_a=profile_a,
                profile_b=profile_b,
                model_a=model_a or None,
                model_b=model_b or None,
                raw_overlay=raw_overlay,
                display_mode=display_mode,  # type: ignore[arg-type]
                show_labels=show_labels,
            )
        )

    @router.post("/compare/clip")
    async def lab_compare_clip(request: Request, body: CompareClipRequest) -> dict[str, Any]:
        return _live_call(
            lambda: compare_clip_ab(
                body.clip_id,
                lab=_lab(request),
                pipeline_svc=request.app.state.pipeline_service,
                profile_a=body.profile_a,
                profile_b=body.profile_b,
                model_a=body.model_a or None,
                model_b=body.model_b or None,
                max_frames=body.max_frames,
                raw_overlay=body.raw_overlay,
                display_mode=body.display_mode,
                show_labels=body.show_labels,
                show_masks=body.show_masks,
            )
        )

    # ----- clips (step 4) --------------------------------------------------------------
    @router.get("/storage")
    async def get_storage(request: Request) -> dict[str, Any]:
        return _lab(request).clips.storage_summary()

    @router.put("/storage/quota")
    async def put_quota(request: Request, body: QuotaRequest) -> dict[str, Any]:
        clips = _lab(request).clips
        _call(lambda: clips.set_quota(int(body.quota_gb * 1024**3)))
        return clips.storage_summary()

    @router.get("/clips")
    async def list_clips(
        request: Request, q: str | None = Query(default=None, max_length=200)
    ) -> dict[str, Any]:
        return {"clips": _lab(request).clips.list_clips(q)}

    @router.get("/clips/trash")
    async def list_clip_trash(request: Request) -> dict[str, Any]:
        return {"trash": _lab(request).clips.list_trash()}

    @router.get("/clips/recording")
    async def get_recording_status(request: Request) -> dict[str, Any]:
        return _lab(request).clips.recording_status()

    @router.post("/clips/record/start")
    async def start_recording(request: Request, body: RecordStartRequest) -> dict[str, Any]:
        live = request.app.state.live_manager.status()
        live_camera = bool(live.get("active")) and str(live.get("source") or "").startswith(
            "camera"
        )
        return _call(
            lambda: _lab(request).clips.start_recording(
                device=body.device,
                max_seconds=body.max_seconds,
                name=body.name,
                width=body.width,
                height=body.height,
                fps=body.fps,
                live_uses_camera=live_camera,
            )
        )

    @router.post("/clips/record/stop")
    async def stop_recording(request: Request) -> dict[str, Any]:
        return _call(lambda: _lab(request).clips.stop_recording())

    @router.post("/clips/upload")
    async def upload_clip(
        request: Request,
        file: Annotated[UploadFile, File()],
        name: Annotated[str | None, Form()] = None,
        notes: Annotated[str | None, Form()] = None,
        tags: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        clips = _lab(request).clips
        dest = await _stream_upload(file, clips)
        tag_list = [t for t in (tags or "").split(",") if t.strip()]
        try:
            return _call(
                lambda: clips.create_from_file(
                    dest,
                    original_name=file.filename or "upload.mp4",
                    name=name,
                    notes=notes,
                    tags=tag_list,
                )
            )
        finally:
            dest.unlink(missing_ok=True)

    @router.get("/clips/{clip_id}")
    async def get_clip(request: Request, clip_id: str) -> dict[str, Any]:
        return _call(lambda: _lab(request).clips.get(clip_id))

    @router.patch("/clips/{clip_id}")
    async def patch_clip(request: Request, clip_id: str, body: ClipPatchRequest) -> dict[str, Any]:
        patch = body.model_dump(exclude_unset=True)
        return _call(lambda: _lab(request).clips.update(clip_id, patch))

    @router.delete("/clips/{clip_id}")
    async def delete_clip(
        request: Request, clip_id: str, confirm: bool = Query(default=False)
    ) -> dict[str, Any]:
        trash_id = _call(lambda: _lab(request).clips.trash(clip_id, confirm=confirm))
        return {
            "deleted": clip_id,
            "trash_id": trash_id,
            "undo": f"/api/lab/clips/trash/{trash_id}/restore",
        }

    @router.post("/clips/trash/{trash_id}/restore")
    async def restore_clip(request: Request, trash_id: str) -> dict[str, Any]:
        return _call(lambda: _lab(request).clips.restore(trash_id))

    @router.post("/clips/{clip_id}/trim")
    async def trim_clip(request: Request, clip_id: str, body: TrimRequest) -> dict[str, Any]:
        return _call(
            lambda: _lab(request).clips.trim(
                clip_id,
                start_frame=body.start_frame,
                end_frame=body.end_frame,
                name=body.name,
            )
        )

    @router.get("/clips/{clip_id}/thumbnail")
    async def clip_thumbnail(request: Request, clip_id: str) -> FileResponse:
        path = _call(lambda: _lab(request).clips.thumbnail_path(clip_id))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No thumbnail for this clip.")
        return FileResponse(str(path), media_type="image/jpeg")

    @router.get("/clips/{clip_id}/download")
    async def download_clip(request: Request, clip_id: str) -> FileResponse:
        path = _call(lambda: _lab(request).clips.raw_path(clip_id))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Raw clip file is missing.")
        return FileResponse(str(path), media_type="video/mp4", filename=f"{clip_id}.mp4")

    @router.post("/clips/{clip_id}/negatives")
    async def mark_negatives(
        request: Request, clip_id: str, body: NegativesRequest
    ) -> dict[str, Any]:
        meta = _call(
            lambda: _lab(request).clips.mark_negatives(clip_id, body.frames, replace=body.replace)
        )
        return {"clip_id": clip_id, "negative_frames": meta["negative_frames"]}

    @router.post("/clips/{clip_id}/negatives/export")
    async def export_negatives(request: Request, clip_id: str) -> dict[str, Any]:
        return _call(lambda: _lab(request).clips.export_negatives(clip_id))

    @router.post("/clips/{clip_id}/runs")
    async def start_clip_run(
        request: Request, clip_id: str, body: ClipRunRequest
    ) -> dict[str, Any]:
        lab = _lab(request)
        if (body.profile_id is None) == (body.config is None):
            raise HTTPException(status_code=422, detail="Give exactly one of profile_id or config.")

        def _start() -> dict[str, Any]:
            if body.profile_id is not None:
                record = lab.profiles.read(body.profile_id)
                if not record["valid"]:
                    raise LabError(422, f"Profile is not valid: {record['error']}")
                config = record["config"]
            else:
                config = validate_config(body.config)
            minfo = inspect_config_models(
                config, models_dir=lab.models_dir, repo_root=lab.profiles.repo_root
            )
            if minfo["model_status"] == "missing":
                raise LabError(400, "; ".join(minfo["missing_files"]))
            return lab.clips.start_run(
                clip_id,
                config=minfo["resolved_config"],
                profile_id=body.profile_id,
                pipeline_service=request.app.state.pipeline_service,
                display_mode=body.display_mode,
                show_labels=body.show_labels,
                show_masks=body.show_masks,
            )

        try:
            return _call(_start)
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/clips/{clip_id}/runs/{run_id}/{artifact}")
    async def clip_run_artifact(
        request: Request, clip_id: str, run_id: str, artifact: str
    ) -> FileResponse:
        if artifact not in {"results.jsonl", "overlay.mp4"} or not _RUN_ID_RE.fullmatch(run_id):
            raise HTTPException(status_code=404, detail="Unknown run artifact.")
        lab = _lab(request)
        meta = _call(lambda: lab.clips.get(clip_id))
        if not any(item.get("run_id") == run_id for item in meta.get("runs", [])):
            raise HTTPException(status_code=404, detail="Run not found for this clip.")
        path = _call(lambda: safe_child(lab.clips_dir, clip_id, "runs", run_id, artifact))
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Run artifact not ready yet.")
        media = "application/x-ndjson" if artifact.endswith(".jsonl") else "video/mp4"
        return FileResponse(str(path), media_type=media, filename=artifact)

    # ----- held-frame snapshots (hold phase) -------------------------------------------
    @router.get("/snapshots")
    async def list_snapshots(
        request: Request, q: str | None = Query(default=None, max_length=200)
    ) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        return {"snapshots": lab.snapshots.list_snapshots(q)}

    @router.get("/snapshots/trash")
    async def list_snapshot_trash(request: Request) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        return {"trash": lab.snapshots.list_trash()}

    @router.post("/snapshots/trash/{trash_id}/restore")
    async def restore_snapshot(request: Request, trash_id: str) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        return _call(lambda: lab.snapshots.restore(trash_id))  # type: ignore[union-attr]

    @router.post("/snapshots")
    async def create_snapshot(
        request: Request, body: SnapshotCreateRequest | None = None
    ) -> dict[str, Any]:
        req = body if body is not None else SnapshotCreateRequest()
        live = request.app.state.live_manager
        lab = _lab(request)
        assert lab.snapshots is not None

        def _save() -> dict[str, Any]:
            try:
                bundle = live.get_held_snapshot_data()
            except RuntimeError as exc:
                raise LabError(400, str(exc)) from exc
            return lab.snapshots.save_held_frame(  # type: ignore[union-attr]
                bundle,
                name=req.name,
                fmt=req.format,
                include_annotated=req.include_annotated,
                leaf_missed=req.leaf_missed,
                export_as_negative=req.export_as_negative,
                profile_id=req.profile_id,
                notes=req.notes,
                tags=req.tags,
                usage_fn=lab.clips.usage_bytes,
                quota_bytes=lab.clips.quota_bytes,
            )

        return _call(_save)

    @router.get("/snapshots/{snap_id}")
    async def get_snapshot(request: Request, snap_id: str) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        return _call(lambda: lab.snapshots.get(snap_id))  # type: ignore[union-attr]

    @router.patch("/snapshots/{snap_id}")
    async def patch_snapshot(
        request: Request, snap_id: str, body: SnapshotPatchRequest
    ) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        patch = body.model_dump(exclude_unset=True)
        return _call(lambda: lab.snapshots.update(snap_id, patch))  # type: ignore[union-attr]

    @router.delete("/snapshots/{snap_id}")
    async def delete_snapshot(
        request: Request, snap_id: str, confirm: bool = Query(default=False)
    ) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        trash_id = _call(lambda: lab.snapshots.trash(snap_id, confirm=confirm))  # type: ignore[union-attr]
        return {
            "deleted": snap_id,
            "trash_id": trash_id,
            "undo": f"/api/lab/snapshots/trash/{trash_id}/restore",
        }

    @router.get("/snapshots/{snap_id}/image")
    async def snapshot_image(
        request: Request,
        snap_id: str,
        kind: str = Query(default="raw"),
        download: bool = Query(default=False),
    ) -> FileResponse:
        lab = _lab(request)
        assert lab.snapshots is not None
        path = _call(lambda: lab.snapshots.image_path(snap_id, kind=kind))  # type: ignore[union-attr]
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Snapshot image file is missing.")
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        if download:
            return FileResponse(str(path), media_type=media, filename=f"{snap_id}_{path.name}")
        return FileResponse(str(path), media_type=media)

    @router.get("/snapshots/{snap_id}/sidecar")
    async def snapshot_sidecar(request: Request, snap_id: str) -> FileResponse:
        lab = _lab(request)
        assert lab.snapshots is not None
        path = _call(lambda: lab.snapshots.sidecar_path(snap_id))  # type: ignore[union-attr]
        return FileResponse(
            str(path),
            media_type="application/json",
            filename=f"{snap_id}.json",
        )

    @router.post("/snapshots/{snap_id}/negative")
    async def snapshot_export_negative(request: Request, snap_id: str) -> dict[str, Any]:
        lab = _lab(request)
        assert lab.snapshots is not None
        return _call(
            lambda: lab.snapshots.export_negative(  # type: ignore[union-attr]
                snap_id,
                usage_fn=lab.clips.usage_bytes,
                quota_bytes=lab.clips.quota_bytes,
            )
        )

    return router


async def _stream_upload(file: UploadFile, clips: ClipStore) -> Path:
    """Stream an upload to the staging folder with size and quota limits (no full read)."""
    clips.incoming_dir.mkdir(parents=True, exist_ok=True)
    dest = clips.incoming_dir / f"{uuid.uuid4().hex}.part"
    start_used = clips.usage_bytes()
    written = 0
    try:
        with dest.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                if start_used + written > clips.quota_bytes:
                    raise HTTPException(
                        status_code=507, detail="Upload refused: storage quota would be exceeded."
                    )
                fh.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest
