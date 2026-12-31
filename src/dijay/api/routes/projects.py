"""Project CRUD & portable archive export/import routes (`/api/projects`)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from dijay.api.deps import get_api_settings, resolve_project, validate_safe_segment
from dijay.api.jobs import JobManager
from dijay.api.routes.export import _export_status_payload
from dijay.archive import (
    ArchiveConflictError,
    ArchiveError,
    ArchiveMode,
    NativePickerUnavailableError,
    estimate_archive_sizes,
    export_project_archive,
    format_bytes,
    import_project_archive,
    normalize_local_archive_path,
    pick_archive_file_native,
)
from dijay.config import ProjectPaths
from dijay.models import ProjectState, load_project, save_project

router = APIRouter(prefix="/api/projects", tags=["projects"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class CreateProjectRequest(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=120)


class ImportLocalArchiveRequest(BaseModel):
    archive_path: str = Field(..., min_length=1)
    project_name: str | None = None
    overwrite: bool = False
    auto_rename: bool = True


def _cleanup_temp_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _summarize_project(paths: ProjectPaths, state: ProjectState) -> dict[str, Any]:
    return {
        "project_name": state.project_name,
        "track_count": len(state.tracks),
        "has_mix_plan": paths.mix_plan_json.is_file(),
        "has_r3_report": paths.r3_filter_report_json.is_file(),
        "last_export": state.last_export.model_dump(mode="json") if state.last_export else None,
        "created_at": state.created_at.isoformat(),
        "updated_at": state.updated_at.isoformat(),
        "root": str(paths.root),
    }


@router.get("")
def list_projects(request: Request) -> dict[str, Any]:
    cfg = get_api_settings(request)
    projects: list[dict[str, Any]] = []
    if cfg.projects_dir.is_dir():
        for entry in sorted(cfg.projects_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            p_paths = ProjectPaths(root=entry)
            if not p_paths.project_json.is_file():
                continue
            try:
                state = load_project(p_paths.project_json)
                projects.append(_summarize_project(p_paths, state))
            except Exception:
                continue
    return {
        "projects_dir": str(cfg.projects_dir),
        "projects": projects,
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_project(request: Request, body: CreateProjectRequest) -> dict[str, Any]:
    cfg = get_api_settings(request)
    name = validate_safe_segment(body.project_name.strip(), label="project_name")
    base_resolved = cfg.projects_dir.resolve()
    cfg.projects_dir.mkdir(parents=True, exist_ok=True)
    proj_root = (cfg.projects_dir.resolve() / name).resolve()
    if not proj_root.is_relative_to(base_resolved) or proj_root == base_resolved:
        raise HTTPException(status_code=403, detail="Forbidden project path")
    paths = ProjectPaths(root=proj_root)
    if paths.project_json.is_file():
        raise HTTPException(status_code=409, detail=f"Project '{name}' already exists")
    paths.ensure_dirs()
    state = ProjectState(project_name=name)
    save_project(paths.project_json, state)
    return _summarize_project(paths, state)


@router.post("/import", status_code=status.HTTP_201_CREATED)
async def import_project(
    request: Request,
    file: UploadFile = File(...),
    project_name: str | None = Form(default=None),
    overwrite: bool = Form(default=False),
    auto_rename: bool = Form(default=False),
) -> dict[str, Any]:
    cfg = get_api_settings(request)
    filename = file.filename or "archive.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(
            status_code=400,
            detail="Archive file must be a .zip (or .dijay.zip) file.",
        )

    cleaned_target: str | None = None
    if project_name is not None and project_name.strip():
        cleaned_target = validate_safe_segment(project_name.strip(), label="project_name")

    tmp_dir = Path(tempfile.mkdtemp(prefix="dijay_upload_"))
    tmp_zip = tmp_dir / "upload.zip"
    try:
        with tmp_zip.open("wb") as dst:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                dst.write(chunk)

        result = import_project_archive(
            tmp_zip,
            cfg.projects_dir,
            target_project_name=cleaned_target,
            overwrite=overwrite,
            auto_rename=auto_rename,
        )
    except ArchiveConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
        _cleanup_temp_dir(tmp_dir)

    imported_paths = ProjectPaths(root=Path(result.root))
    imported_state = load_project(imported_paths.project_json)
    return {
        "import": result.model_dump(mode="json"),
        "project": _summarize_project(imported_paths, imported_state),
    }


def _resolve_local_zip_path(raw_path: str) -> Path:
    archive_path = normalize_local_archive_path(raw_path)
    if not archive_path.is_file():
        raise HTTPException(status_code=404, detail=f"Archive file not found: {archive_path}")
    if archive_path.suffix.lower() != ".zip":
        raise HTTPException(
            status_code=400,
            detail="Archive file must be a .zip (or .dijay.zip) file.",
        )
    return archive_path


@router.post("/archive/pick-local")
def pick_local_archive() -> dict[str, Any]:
    """Open a native OS file picker (Windows/macOS/Linux) and return the chosen .zip path."""
    try:
        chosen = pick_archive_file_native()
    except NativePickerUnavailableError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open file picker: {exc}") from exc

    if chosen is None:
        return {"cancelled": True, "path": None, "file_name": None, "size_bytes": None}

    resolved = chosen.expanduser()
    size_bytes: int | None = None
    try:
        if resolved.is_file():
            size_bytes = resolved.stat().st_size
    except OSError:
        size_bytes = None
    return {
        "cancelled": False,
        "path": str(resolved),
        "file_name": resolved.name,
        "size_bytes": size_bytes,
    }


@router.post("/import-local", status_code=status.HTTP_201_CREATED)
def import_local_project(
    request: Request,
    body: ImportLocalArchiveRequest,
) -> dict[str, Any]:
    """Extract a local .zip / .dijay.zip archive directly from disk without uploading or copying."""
    cfg = get_api_settings(request)
    try:
        archive_path = _resolve_local_zip_path(body.archive_path)
    except ArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cleaned_target: str | None = None
    if body.project_name is not None and body.project_name.strip():
        cleaned_target = validate_safe_segment(body.project_name.strip(), label="project_name")

    try:
        result = import_project_archive(
            archive_path,
            cfg.projects_dir,
            target_project_name=cleaned_target,
            overwrite=body.overwrite,
            auto_rename=body.auto_rename,
        )
    except ArchiveConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    imported_paths = ProjectPaths(root=Path(result.root))
    imported_state = load_project(imported_paths.project_json)
    return {
        "import": result.model_dump(mode="json"),
        "project": _summarize_project(imported_paths, imported_state),
    }


@router.post("/import-local/jobs", status_code=status.HTTP_202_ACCEPTED)
def start_local_import_job(
    request: Request,
    body: ImportLocalArchiveRequest,
) -> dict[str, Any]:
    """Start a background job to extract a local .dijay.zip directly from disk with WS progress."""
    cfg = get_api_settings(request)
    try:
        archive_path = _resolve_local_zip_path(body.archive_path)
    except ArchiveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cleaned_target: str | None = None
    if body.project_name is not None and body.project_name.strip():
        cleaned_target = validate_safe_segment(body.project_name.strip(), label="project_name")

    job_label = cleaned_target or archive_path.stem.replace(".dijay", "") or "import"
    job_manager: JobManager = request.app.state.job_manager

    def _run_import(emit_progress) -> dict[str, Any]:
        emit_progress(0.0, "preparing", f"Inspecting {archive_path.name}...")

        def _on_progress(
            done_files: int,
            total_files: int,
            done_bytes: int,
            total_bytes: int,
            cur_rel: str,
        ) -> None:
            if total_bytes > 0:
                pct = min(99.0, (done_bytes / total_bytes) * 100.0)
            elif total_files > 0:
                pct = min(99.0, (done_files / total_files) * 100.0)
            else:
                pct = 99.0
            msg = (
                f"{done_files}/{total_files} files • "
                f"{format_bytes(done_bytes)} / {format_bytes(total_bytes)} • {cur_rel}"
            )
            emit_progress(round(pct, 1), "extracting", msg)

        result = import_project_archive(
            archive_path,
            cfg.projects_dir,
            target_project_name=cleaned_target,
            overwrite=body.overwrite,
            auto_rename=body.auto_rename,
            progress_callback=_on_progress,
        )
        emit_progress(99.5, "finalizing", f"Finalizing {result.project_name}...")
        imported_paths = ProjectPaths(root=Path(result.root))
        imported_state = load_project(imported_paths.project_json)
        return {
            "import": result.model_dump(mode="json"),
            "project": _summarize_project(imported_paths, imported_state),
        }

    job = job_manager.submit(job_label, "import", _run_import)
    return job.to_summary()


@router.get("/{project_name}/archive/estimate")
def estimate_project_archive(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    est = estimate_archive_sizes(paths.root, state.project_name)
    return est.model_dump(mode="json")


def _build_archive_export_response(
    paths: ProjectPaths,
    state: ProjectState,
    mode: ArchiveMode,
) -> FileResponse:
    slug = state.project_name
    download_name = f"{slug}_{mode}.dijay.zip"
    tmp_dir = Path(tempfile.mkdtemp(prefix="dijay_export_"))
    tmp_zip = tmp_dir / download_name
    try:
        export_project_archive(paths.root, tmp_zip, mode=mode, project_name=slug)
    except ArchiveError as exc:
        _cleanup_temp_dir(tmp_dir)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _cleanup_temp_dir(tmp_dir)
        raise

    return FileResponse(
        path=tmp_zip,
        media_type="application/zip",
        filename=download_name,
        background=BackgroundTask(_cleanup_temp_dir, tmp_dir),
    )


@router.post("/{project_name}/archive/export/jobs", status_code=status.HTTP_202_ACCEPTED)
def start_archive_export_job(
    request: Request,
    project_name: str,
    mode: ArchiveMode = Query(default="lite"),
) -> dict[str, Any]:
    """Start a background job to build `<slug>_<mode>.dijay.zip` with live WS progress."""
    _cfg, paths, state = resolve_project(request, project_name)
    slug = state.project_name
    download_name = f"{slug}_{mode}.dijay.zip"
    job_manager: JobManager = request.app.state.job_manager

    def _run_export(emit_progress) -> dict[str, Any]:
        tmp_dir = Path(tempfile.mkdtemp(prefix="dijay_export_job_"))
        tmp_zip = tmp_dir / download_name
        try:
            emit_progress(0.0, "preparing", f"Preparing {slug} ({mode})...")

            def _on_progress(
                done_files: int,
                total_files: int,
                done_bytes: int,
                total_bytes: int,
                cur_rel: str,
            ) -> None:
                if total_bytes > 0:
                    pct = min(99.0, (done_bytes / total_bytes) * 100.0)
                elif total_files > 0:
                    pct = min(99.0, (done_files / total_files) * 100.0)
                else:
                    pct = 99.0
                msg = (
                    f"{done_files}/{total_files} files • "
                    f"{format_bytes(done_bytes)} / {format_bytes(total_bytes)} • {cur_rel}"
                )
                emit_progress(round(pct, 1), "archiving", msg)

            manifest = export_project_archive(
                paths.root,
                tmp_zip,
                mode=mode,
                project_name=slug,
                progress_callback=_on_progress,
            )
            archive_size = tmp_zip.stat().st_size if tmp_zip.exists() else manifest.total_bytes
        except Exception:
            _cleanup_temp_dir(tmp_dir)
            raise

        return {
            "tmp_dir": str(tmp_dir),
            "zip_path": str(tmp_zip),
            "download_name": download_name,
            "mode": mode,
            "file_count": manifest.file_count,
            "archive_bytes": archive_size,
        }

    job = job_manager.submit(slug, "export", _run_export)
    return job.to_summary()


@router.get("/{project_name}/archive/export/jobs/{job_id}/download")
def download_archive_export_job(
    request: Request,
    project_name: str,
    job_id: str,
) -> FileResponse:
    """Download a completed archive export job immediately without waiting to zip."""
    _cfg, _paths, state = resolve_project(request, project_name)
    job_manager: JobManager = request.app.state.job_manager
    job = job_manager.get(job_id)
    if job is None or job.project_name != state.project_name:
        raise HTTPException(status_code=404, detail="Export job not found")
    if job.status != "completed" or not isinstance(job.result, dict):
        raise HTTPException(status_code=409, detail="Export archive is not ready yet")

    zip_path = Path(str(job.result.get("zip_path", "")))
    tmp_dir = Path(str(job.result.get("tmp_dir", "")))
    download_name = str(job.result.get("download_name") or f"{state.project_name}.dijay.zip")
    if not zip_path.is_file():
        raise HTTPException(status_code=404, detail="Export archive expired or already downloaded")

    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=download_name,
        background=BackgroundTask(_cleanup_temp_dir, tmp_dir),
    )


@router.get("/{project_name}/archive/export")
def export_project_archive_endpoint(
    request: Request,
    project_name: str,
    mode: ArchiveMode = Query(default="lite"),
) -> FileResponse:
    _cfg, paths, state = resolve_project(request, project_name)
    return _build_archive_export_response(paths, state, mode)


@router.get("/{project_name}/export", response_model=None)
def export_project(
    request: Request,
    project_name: str,
    mode: ArchiveMode | None = Query(default=None),
) -> Response:
    _cfg, paths, state = resolve_project(request, project_name)
    if mode is None:
        return JSONResponse(_export_status_payload(state.project_name, paths, state))
    return _build_archive_export_response(paths, state, mode)


@router.get("/{project_name}")
def get_project_detail(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    summary = _summarize_project(paths, state)
    summary["schema_version"] = state.schema_version
    summary["mix_plan_path"] = state.mix_plan_path
    summary["track_ids"] = list(state.tracks.keys())
    return summary


@router.delete("/{project_name}")
def delete_project(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    shutil.rmtree(paths.root)
    return {"deleted": True, "project_name": state.project_name}
