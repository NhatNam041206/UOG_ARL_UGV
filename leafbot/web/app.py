"""FastAPI application factory for the offline Leafbot Vision web UI (P8)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from leafbot.storage import ArtifactStore
from leafbot.web.api.routes import build_api_router
from leafbot.web.services.job_queue import VideoJobQueue
from leafbot.web.services.live_manager import LiveSessionManager
from leafbot.web.services.pipeline_service import PipelineService
from leafbot.web.services.runs_service import RunsService

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
TEMPLATES_DIR = WEB_DIR / "templates"

PAGES: tuple[str, ...] = ("live", "image", "video", "compare", "leaderboard", "models")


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
) -> FastAPI:
    """Create and configure the Leafbot Vision FastAPI application."""
    store = ArtifactStore(artifact_root)
    pipeline_service = PipelineService(
        store,
        configs_root=configs_root,
        providers=providers,
        cpu_only=cpu_only,
    )
    job_queue = VideoJobQueue(pipeline_service)
    live_manager = LiveSessionManager(pipeline_service)
    runs_service = RunsService(store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            live_manager.stop()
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

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(build_api_router())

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
