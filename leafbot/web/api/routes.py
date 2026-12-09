"""FastAPI REST and WebSocket endpoints for the Leafbot web application (P8.1)."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from leafbot.web.services.lab_models import describe_models
from leafbot.web.services.live_manager import LiveSessionManager
from leafbot.web.services.pipeline_service import (
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_VIDEO_UPLOAD_BYTES,
    ModelBusyError,
    PipelineService,
)
from leafbot.web.services.runs_service import RunsService


class SyncModelsRequest(BaseModel):
    source_root: str | None = None
    model_ids: list[str] | None = None


class LiveStartRequest(BaseModel):
    source: str
    model_id: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    max_frames: int | None = None
    loop_video: bool = True
    speed_multiplier: float = 1.0


class LiveRecordRequest(BaseModel):
    enabled: bool
    session_id: str | None = None


def _parse_overrides_form(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in overrides: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="overrides must be a JSON object.")
    return parsed


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} upload exceeds the {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def build_api_router() -> APIRouter:
    router = APIRouter()

    def _services(
        request: Request,
    ) -> tuple[PipelineService, Any, LiveSessionManager, RunsService]:
        state = request.app.state
        return (
            state.pipeline_service,
            state.job_queue,
            state.live_manager,
            state.runs_service,
        )

    @router.get("/api/models")
    async def list_models(
        request: Request,
        include_local: bool = Query(default=False),
    ) -> dict[str, Any]:
        pipeline_svc, _, _, runs_svc = _services(request)
        default_id = pipeline_svc.get_default_model_id()
        entries = pipeline_svc.list_eligible_models()
        models_out: list[dict[str, Any]] = []
        for entry in entries:
            item = entry.model_dump(mode="json")
            item["source"] = "registry"
            item["is_default"] = entry.id == default_id
            # Attach training curves & bench summary if synced under ARTIFACT_ROOT
            train_dir = pipeline_svc.store.train_run_dir(entry.run_id)
            item["has_training_curves"] = (train_dir / "results.csv").is_file()
            item["training_curves"] = (
                runs_svc._read_training_curves(train_dir) if item["has_training_curves"] else []
            )
            bench_file = pipeline_svc.store.eval_run_dir(f"val_{entry.run_id}") / "bench.json"
            item["bench"] = (
                json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.is_file() else None
            )
            models_out.append(item)

        lab = getattr(request.app.state, "lab", None)
        mdir = lab.models_dir if lab is not None else pipeline_svc.models_dir
        described = describe_models(pipeline_svc, models_dir=mdir)
        local_out: list[dict[str, Any]] = []
        for row in described["models"]:
            if row.get("source") != "models_dir":
                continue
            m50 = (row.get("measured") or {}).get("map_50")
            local_out.append(
                {
                    "id": row["id"],
                    "source": "models_dir",
                    "family": row.get("detector_type") or row.get("family") or "local",
                    "detector_type": row.get("detector_type"),
                    "weights": row.get("weights"),
                    "calibrator": row.get("calibrator"),
                    "size": row.get("precision") or "local",
                    "imgsz": row.get("input_size") or 640,
                    "license": row.get("license") or "check model README",
                    "sha256": "",
                    "val_metrics": {"map_50": m50} if m50 is not None else {},
                    "gpu_type": "local",
                    "train_time_s": 0.0,
                    "has_training_curves": False,
                    "training_curves": [],
                    "bench": (
                        {"fps": row["measured"]["fps"]}
                        if (row.get("measured") or {}).get("fps") is not None
                        else None
                    ),
                    "is_default": False,
                }
            )

        effective_default = default_id
        if include_local:
            combined = models_out + local_out
            if effective_default is None and local_out:
                effective_default = local_out[0]["id"]
                local_out[0]["is_default"] = True
            return {
                "models": combined,
                "local_models": local_out,
                "default_model_id": effective_default,
                "active_model_id": pipeline_svc.active_model_id,
                "registry_path": str(pipeline_svc.store.registry_path()),
            }

        return {
            "models": models_out,
            "local_models": local_out,
            "default_model_id": default_id,
            "active_model_id": pipeline_svc.active_model_id,
            "registry_path": str(pipeline_svc.store.registry_path()),
        }

    @router.post("/api/models/sync")
    async def sync_models_endpoint(
        request: Request,
        body: SyncModelsRequest | None = None,
    ) -> dict[str, Any]:
        pipeline_svc, _, _, _ = _services(request)
        req = body or SyncModelsRequest()
        src = req.source_root or str(pipeline_svc.store.root)
        try:
            synced = pipeline_svc.sync_from_source(src, model_ids=req.model_ids)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "synced_count": len(synced),
            "synced_ids": [m.id for m in synced],
            "source_root": src,
            "dest_root": str(pipeline_svc.store.root),
        }

    @router.post("/api/models/{model_id}/default")
    async def set_default_model(request: Request, model_id: str) -> dict[str, Any]:
        pipeline_svc, _, _, _ = _services(request)
        try:
            chosen = pipeline_svc.set_default_model_id(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"default_model_id": chosen}

    @router.get("/api/configs")
    async def get_configs(request: Request) -> dict[str, Any]:
        pipeline_svc, _, _, _ = _services(request)
        return pipeline_svc.get_available_configs()

    @router.post("/api/infer/image")
    async def infer_image_endpoint(
        request: Request,
        file: Annotated[list[UploadFile] | None, File()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
        model_id: Annotated[str | None, Form()] = None,
        overrides: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        pipeline_svc, _, _, _ = _services(request)
        uploads = [u for u in ((file or []) + (files or [])) if u is not None]
        if not uploads:
            raise HTTPException(status_code=422, detail="At least one image file is required.")

        chosen_model = model_id or pipeline_svc.get_default_model_id()
        if not chosen_model:
            raise HTTPException(
                status_code=400,
                detail="No eligible trained models in registry/models.yaml. Run models sync first.",
            )
        parsed_overrides = _parse_overrides_form(overrides)

        loop = asyncio.get_running_loop()
        results: list[dict[str, Any]] = []
        for upload in uploads:
            data = await _read_upload_with_limit(upload, MAX_IMAGE_UPLOAD_BYTES, "Image")
            fname = upload.filename or "upload.png"
            try:
                res = await loop.run_in_executor(
                    None,
                    pipeline_svc.infer_image,
                    data,
                    fname,
                    chosen_model,
                    parsed_overrides,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except OverflowError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ModelBusyError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            results.append(res)

        return {
            "model_id": chosen_model,
            "count": len(results),
            "results": results,
            # Convenience top-level fields for single-image callers
            "record": results[0]["record"],
            "overlay_url": results[0]["overlay_url"],
            "timings_ms": results[0]["timings_ms"],
        }

    @router.post("/api/compare")
    async def compare_endpoint(
        request: Request,
        model_a: Annotated[str, Form()],
        model_b: Annotated[str, Form()],
        file: Annotated[UploadFile | None, File()] = None,
        overrides_a: Annotated[str | None, Form()] = None,
        overrides_b: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        """Run the same image through Config A then Config B sequentially (1 resident model)."""
        pipeline_svc, _, _, _ = _services(request)
        if file is None:
            raise HTTPException(status_code=422, detail="An image file is required for compare.")

        data = await _read_upload_with_limit(file, MAX_IMAGE_UPLOAD_BYTES, "Compare image")
        fname = file.filename or "compare.png"
        ov_a = _parse_overrides_form(overrides_a)
        ov_b = _parse_overrides_form(overrides_b)

        loop = asyncio.get_running_loop()
        try:
            res_a = await loop.run_in_executor(
                None, pipeline_svc.infer_image, data, fname, model_a, ov_a
            )
            res_b = await loop.run_in_executor(
                None, pipeline_svc.infer_image, data, fname, model_b, ov_b
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"left": res_a, "right": res_b}

    @router.post("/api/jobs/video")
    async def submit_video_job(
        request: Request,
        file: Annotated[UploadFile, File()],
        model_id: Annotated[str | None, Form()] = None,
        overrides: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        pipeline_svc, job_queue, _, _ = _services(request)
        chosen_model = model_id or pipeline_svc.get_default_model_id()
        if not chosen_model:
            raise HTTPException(
                status_code=400,
                detail="No eligible trained models in registry/models.yaml.",
            )
        parsed_overrides = _parse_overrides_form(overrides)
        data = await _read_upload_with_limit(file, MAX_VIDEO_UPLOAD_BYTES, "Video")
        fname = file.filename or "upload.mp4"
        try:
            job = job_queue.submit(data, fname, chosen_model, overrides=parsed_overrides)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.job_id, "status": job.status}

    @router.get("/api/jobs")
    async def list_video_jobs(request: Request) -> dict[str, Any]:
        _, job_queue, _, _ = _services(request)
        return {"jobs": job_queue.list_jobs()}

    @router.get("/api/jobs/{job_id}")
    async def get_video_job(request: Request, job_id: str) -> dict[str, Any]:
        _, job_queue, _, _ = _services(request)
        try:
            job = job_queue.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return job.to_dict()

    @router.get("/api/jobs/{job_id}/video")
    async def get_video_job_mp4(request: Request, job_id: str) -> FileResponse:
        _, job_queue, _, _ = _services(request)
        try:
            job = job_queue.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if job.status != "done" or not job.video_path.is_file():
            raise HTTPException(status_code=404, detail="Result video is not ready yet.")
        return FileResponse(str(job.video_path), media_type="video/mp4", filename="overlay.mp4")

    @router.get("/api/jobs/{job_id}/results.jsonl")
    async def get_video_job_jsonl(request: Request, job_id: str) -> FileResponse:
        _, job_queue, _, _ = _services(request)
        try:
            job = job_queue.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if job.status != "done" or not job.jsonl_path.is_file():
            raise HTTPException(status_code=404, detail="Result JSONL is not ready yet.")
        return FileResponse(
            str(job.jsonl_path),
            media_type="application/x-ndjson",
            filename="results.jsonl",
        )

    @router.post("/api/live/start")
    async def live_start(request: Request, body: LiveStartRequest) -> dict[str, Any]:
        pipeline_svc, _, live_mgr, _ = _services(request)
        chosen_model = body.model_id or pipeline_svc.get_default_model_id()
        if not chosen_model:
            raise HTTPException(
                status_code=400,
                detail="No eligible trained models in registry/models.yaml.",
            )
        try:
            return live_mgr.start(
                body.source,
                chosen_model,
                overrides=body.overrides,
                max_frames=body.max_frames,
                loop_video=body.loop_video,
                speed_multiplier=body.speed_multiplier,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/live/stop")
    async def live_stop(request: Request) -> dict[str, Any]:
        _, _, live_mgr, _ = _services(request)
        return live_mgr.stop()

    @router.get("/api/live/status")
    async def live_status(request: Request) -> dict[str, Any]:
        _, _, live_mgr, _ = _services(request)
        return live_mgr.status()

    @router.get("/api/live/stream.mjpg")
    def live_mjpeg_stream(
        request: Request,
        max_frames: int | None = Query(default=None, ge=1),
    ) -> StreamingResponse:
        _, _, live_mgr, _ = _services(request)
        return StreamingResponse(
            live_mgr.iter_mjpeg(max_frames=max_frames),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @router.post("/api/live/record")
    async def live_record(request: Request, body: LiveRecordRequest) -> dict[str, Any]:
        _, _, live_mgr, _ = _services(request)
        try:
            return live_mgr.set_recording(body.enabled, session_id=body.session_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        live_mgr: LiveSessionManager = websocket.app.state.live_manager
        loop = asyncio.get_running_loop()
        q = live_mgr.subscribe_ws(loop)
        try:
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=1.0)
                    await websocket.send_json(payload)
                except TimeoutError:
                    if not live_mgr.status()["active"]:
                        await websocket.send_json({"type": "heartbeat", "active": False})
        except WebSocketDisconnect:
            pass
        finally:
            live_mgr.unsubscribe_ws(q)

    @router.get("/api/leaderboard")
    async def get_leaderboard(
        request: Request,
        stage: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _, _, _, runs_svc = _services(request)
        rows = runs_svc.get_leaderboard(stage=stage)
        return {"rows": rows, "count": len(rows)}

    @router.get("/api/runs/{run_id}")
    async def get_run_detail(request: Request, run_id: str) -> dict[str, Any]:
        _, _, _, runs_svc = _services(request)
        try:
            return runs_svc.get_run_detail(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/runs/{run_id}/asset/{asset_path:path}")
    async def get_run_asset(request: Request, run_id: str, asset_path: str) -> FileResponse:
        _, _, _, runs_svc = _services(request)
        try:
            target = runs_svc.resolve_run_asset(run_id, asset_path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(str(target))

    @router.get("/api/web-assets/{asset_path:path}")
    async def get_web_asset(request: Request, asset_path: str) -> FileResponse:
        pipeline_svc, _, _, _ = _services(request)
        base = (pipeline_svc.store.root / "runs" / "web").resolve()
        target = (base / asset_path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Web asset not found.")
        return FileResponse(str(target))

    return router
