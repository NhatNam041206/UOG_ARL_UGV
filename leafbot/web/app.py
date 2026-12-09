"""FastAPI application factory for the offline Leafbot Vision web UI (P8)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from leafbot.storage import ArtifactStore
from leafbot.web.api.lab_routes import build_lab_router, same_origin_violation
from leafbot.web.api.routes import build_api_router
from leafbot.web.services.clips_service import ClipStore
from leafbot.web.services.job_queue import VideoJobQueue
from leafbot.web.services.lab_context import DEFAULT_QUOTA_BYTES, LabContext
from leafbot.web.services.lab_live import resolve_lab_source
from leafbot.web.services.lab_models import resolve_models_dir
from leafbot.web.services.live_manager import LiveSessionManager
from leafbot.web.services.pipeline_service import PipelineService
from leafbot.web.services.profiles_service import ProfileStore
from leafbot.web.services.runs_service import RunsService
from leafbot.web.services.snapshots_service import SnapshotStore

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
TEMPLATES_DIR = WEB_DIR / "templates"
REPO_ROOT = WEB_DIR.parents[1]

PAGES: tuple[str, ...] = (
    "live",
    "image",
    "video",
    "compare",
    "leaderboard",
    "models",
    "lab",
)


def _render_page(page_name: str) -> str:
    html_path = TEMPLATES_DIR / f"{page_name}.html"
    if not html_path.is_file():
        raise FileNotFoundError(f"Page template missing: {html_path}")
    return html_path.read_text(encoding="utf-8")


def create_app(
    artifact_root: str | Path | None = None,
    *,
    configs_root: Path | None = None,
    providers: list[str] | None = None,
    cpu_only: bool | None = None,
    lab_root: Path | None = None,
    models_dir: Path | None = None,
    quota_bytes: int | None = None,
    capture_factory: Callable[[Any], Any] | None = None,
) -> FastAPI:
    """Create and configure the Leafbot Vision FastAPI application.

    `lab_root` holds the Lab's profiles/, clips/ and negatives/ (default: the repository root).
    `models_dir` resolves local `models/...` paths (default: `LEAFBOT_MODELS_DIR` or `models/`).
    `capture_factory` replaces `cv2.VideoCapture` for webcam recording; tests pass a synthetic
    source so that no camera is opened.
    """
    store = ArtifactStore(artifact_root)
    lab_base = Path(lab_root) if lab_root is not None else REPO_ROOT
    if quota_bytes is None:
        env_gb = os.environ.get("LEAFBOT_LAB_QUOTA_GB", "").strip()
        quota_bytes = int(float(env_gb) * 1024**3) if env_gb else DEFAULT_QUOTA_BYTES
    configs_base = configs_root if configs_root is not None else REPO_ROOT / "configs"
    resolved_models_dir = resolve_models_dir(models_dir, repo_root=lab_base)
    lab = LabContext(
        lab_root=lab_base,
        profiles=ProfileStore(lab_base, configs_base, models_dir=resolved_models_dir),
        clips=ClipStore(lab_base, quota_bytes=quota_bytes, capture_factory=capture_factory),
        snapshots=SnapshotStore(lab_base),
        models_dir=resolved_models_dir,
    )
    pipeline_service = PipelineService(
        store,
        configs_root=configs_root,
        providers=providers,
        cpu_only=cpu_only,
        models_dir=resolved_models_dir,
    )
    job_queue = VideoJobQueue(pipeline_service)
    live_manager = LiveSessionManager(pipeline_service, models_dir=resolved_models_dir)
    runs_service = RunsService(store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            live_manager.stop()
            lab.clips.shutdown()  # releases the webcam if a Lab recording is running
            lab.clips.wait_for_runs(timeout_s=10.0)
            job_queue.shutdown()
            pipeline_service.shutdown()

    app = FastAPI(
        title="Leafbot Vision",
        description="Offline perception web app for live inference, video jobs, and leaderboards.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.store = store
    app.state.pipeline_service = pipeline_service
    app.state.job_queue = job_queue
    app.state.live_manager = live_manager
    app.state.runs_service = runs_service
    app.state.lab = lab
    live_manager.source_resolver = lambda spec: resolve_lab_source(spec, lab)

    @app.middleware("http")
    async def _lab_same_origin(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.url.path.startswith("/api/lab/") and same_origin_violation(
            request.method, request.headers
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin state change refused."},
            )
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(build_api_router())
    app.include_router(build_lab_router())

    @app.get("/", include_in_schema=False)
    async def index() -> RedirectResponse:
        return RedirectResponse(url="/live", status_code=307)

    for page in PAGES:

        def _make_handler(name: str):  # type: ignore[no-untyped-def]
            async def _handler() -> HTMLResponse:
                return HTMLResponse(content=_render_page(name))

            _handler.__name__ = f"page_{name}"
            return _handler

        app.add_api_route(
            f"/{page}",
            _make_handler(page),
            methods=["GET"],
            response_class=HTMLResponse,
            include_in_schema=False,
        )

    return app
