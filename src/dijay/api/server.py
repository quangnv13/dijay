"""FastAPI application factory, WebSocket job progress streaming, and SPA static serving."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from dijay import __version__
from dijay.api.deps import get_api_settings
from dijay.api.events import (
    compute_project_snapshot,
    diff_project_snapshots,
    read_agent_activity,
)
from dijay.api.jobs import JobManager
from dijay.models import utc_now
from dijay.api.routes import (
    StageHub,
    builtin_samples_router,
    export_router,
    gpu_jobs_router,
    plan_router,
    previews_router,
    projects_router,
    samples_router,
    stage_router,
    tracks_router,
)

_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>dijay Web Studio</title>
</head>
<body style="background:#09090b;color:#f4f4f5;font-family:sans-serif;padding:2rem;">
  <h1>dijay Web Studio</h1>
  <p>Frontend bundle (<code>web/dist/</code>) has not been built yet. Run <code>cd web && npm run build</code>.</p>
</body>
</html>
"""


def _should_open_browser(open_browser: bool) -> bool:
    env_flag = os.environ.get("DIJAY_OPEN_BROWSER", "1").strip().lower()
    if env_flag in {"0", "false", "no", "off"}:
        return False
    return bool(open_browser)


def _find_web_dist_dir() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[3] / "web" / "dist",
        Path.cwd() / "web" / "dist",
    ]
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand
    return None


def _resolve_safe_subpath(base_dir: Path, raw_subpath: str) -> Path:
    if not raw_subpath or "\\" in raw_subpath or "\x00" in raw_subpath:
        raise HTTPException(status_code=400, detail="Invalid asset path")
    rel = Path(raw_subpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=403, detail="Forbidden path traversal")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise HTTPException(status_code=403, detail="Forbidden path traversal")
    return target


def create_app(
    open_browser: bool = True,
    projects_dir: Path | None = None,
    *,
    browser_url: str | None = None,
) -> FastAPI:
    """Create and configure the dijay FastAPI application."""
    target_url = browser_url or "http://127.0.0.1:8311/"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        existing_jm = getattr(app.state, "job_manager", None)
        if existing_jm is None or getattr(existing_jm, "_shutdown", False):
            app.state.job_manager = JobManager(max_workers=2)
        app.state.job_manager.attach_loop(asyncio.get_running_loop())
        timer: threading.Timer | None = None
        if _should_open_browser(open_browser):
            timer = threading.Timer(0.5, webbrowser.open, args=[target_url])
            timer.daemon = True
            timer.start()
        try:
            yield
        finally:
            if timer is not None:
                timer.cancel()
            app.state.job_manager.shutdown()

    app = FastAPI(
        title="dijay Studio API",
        version=__version__,
        description="Auto-DJ REST, WebSocket job progress, and HTTP Range audio streaming backend.",
        lifespan=lifespan,
    )
    app.state.projects_dir = Path(projects_dir) if projects_dir is not None else None
    app.state.job_manager = JobManager(max_workers=2)
    app.state.stage_hub = StageHub()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8311",
            "http://127.0.0.1:8311",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        cfg = get_api_settings(request)
        return {
            "status": "ok",
            "version": __version__,
            "projects_dir": str(cfg.projects_dir),
        }

    @app.websocket("/ws/jobs/{job_id}")
    async def ws_job_progress(websocket: WebSocket, job_id: str) -> None:
        job_manager: JobManager = websocket.app.state.job_manager
        job, past_events, queue = job_manager.subscribe_and_snapshot(job_id)

        if job is None:
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "error",
                    "job_id": job_id,
                    "status": "not_found",
                    "message": f"Unknown job '{job_id}'",
                }
            )
            await websocket.close(code=1008, reason="Unknown job")
            return

        await websocket.accept()
        try:
            for ev in past_events:
                await websocket.send_json(ev)
            if queue is None:
                await websocket.close(code=1000)
                return

            while True:
                ev = await queue.get()
                if ev is None:
                    await websocket.close(code=1000)
                    break
                await websocket.send_json(ev)
                if ev.get("status") in {"completed", "failed"}:
                    await websocket.close(code=1000)
                    break
        except WebSocketDisconnect:
            pass
        finally:
            if queue is not None:
                job_manager.unsubscribe(job_id, queue)

    @app.websocket("/ws/projects/{project_name}/events")
    async def ws_project_events(websocket: WebSocket, project_name: str) -> None:
        cfg = get_api_settings(websocket)
        clean_name = project_name.strip()
        if (
            not clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or "\x00" in clean_name
            or ".." in clean_name
        ):
            await websocket.close(code=1008, reason="Invalid project name")
            return

        paths = cfg.get_project_paths(clean_name)
        await websocket.accept()
        try:
            prev_snap = await asyncio.to_thread(compute_project_snapshot, paths.root)
            initial_activity = await asyncio.to_thread(read_agent_activity, paths.root)
            await websocket.send_json(
                {
                    "type": "connected",
                    "project": clean_name,
                    "activity": initial_activity,
                    "timestamp": utc_now().isoformat(),
                }
            )
            while True:
                await asyncio.sleep(0.4)
                curr_snap = await asyncio.to_thread(compute_project_snapshot, paths.root)
                scopes, activity_changed = diff_project_snapshots(prev_snap, curr_snap)
                if activity_changed:
                    activity = await asyncio.to_thread(read_agent_activity, paths.root)
                    await websocket.send_json(
                        {
                            "type": "agent_activity",
                            "project": clean_name,
                            "activity": activity,
                            "timestamp": utc_now().isoformat(),
                        }
                    )
                if scopes:
                    await websocket.send_json(
                        {
                            "type": "project_changed",
                            "project": clean_name,
                            "scopes": scopes,
                            "timestamp": utc_now().isoformat(),
                        }
                    )
                prev_snap = curr_snap
        except WebSocketDisconnect:
            pass
        except Exception:
            try:
                await websocket.close(code=1011)
            except Exception:
                pass

    async def _run_stage_ws(websocket: WebSocket, project_name: str | None) -> None:
        hub: StageHub = websocket.app.state.stage_hub
        role = (websocket.query_params.get("role") or "stage").strip().lower()
        client = await hub.connect(websocket, project_name=project_name, role=role)
        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    parsed = json.loads(raw_text)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    await hub.broadcast(client, raw_text, parsed)
        except WebSocketDisconnect:
            pass
        finally:
            hub.disconnect(websocket)

    @app.websocket("/ws/stage")
    async def ws_stage_global(websocket: WebSocket) -> None:
        await _run_stage_ws(websocket, project_name=None)

    @app.websocket("/ws/projects/{project_name}/stage")
    async def ws_stage_project(websocket: WebSocket, project_name: str) -> None:
        clean_name = project_name.strip()
        if (
            not clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or "\x00" in clean_name
            or ".." in clean_name
        ):
            await websocket.close(code=1008, reason="Invalid project name")
            return
        await _run_stage_ws(websocket, project_name=clean_name)

    # API routers
    app.include_router(projects_router)
    app.include_router(tracks_router)
    app.include_router(gpu_jobs_router)
    app.include_router(plan_router)
    app.include_router(previews_router)
    app.include_router(samples_router)
    app.include_router(builtin_samples_router)
    app.include_router(stage_router)
    app.include_router(export_router)

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    def serve_assets(asset_path: str) -> FileResponse:
        dist_dir = _find_web_dist_dir()
        if dist_dir is None:
            raise HTTPException(status_code=404, detail="Web UI assets not built")
        assets_dir = dist_dir / "assets"
        if not assets_dir.is_dir():
            raise HTTPException(status_code=404, detail="Web UI assets directory not found")
        target = _resolve_safe_subpath(assets_dir, asset_path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Asset not found: {asset_path}")
        return FileResponse(path=target)

    @app.get("/", include_in_schema=False)
    def serve_index() -> Any:
        dist_dir = _find_web_dist_dir()
        if dist_dir is not None:
            return FileResponse(path=dist_dir / "index.html", media_type="text/html")
        return HTMLResponse(content=_FALLBACK_HTML, status_code=200)

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str) -> Any:
        if (
            full_path == "api"
            or full_path.startswith("api/")
            or full_path == "ws"
            or full_path.startswith("ws/")
            or full_path == "assets"
            or full_path.startswith("assets/")
        ):
            raise HTTPException(status_code=404, detail="Not found")
        dist_dir = _find_web_dist_dir()
        if dist_dir is not None:
            try:
                candidate = _resolve_safe_subpath(dist_dir, full_path)
                if candidate.is_file():
                    return FileResponse(path=candidate)
            except HTTPException as exc:
                if exc.status_code in {400, 403}:
                    raise
            return FileResponse(path=dist_dir / "index.html", media_type="text/html")
        return HTMLResponse(content=_FALLBACK_HTML, status_code=200)

    return app
