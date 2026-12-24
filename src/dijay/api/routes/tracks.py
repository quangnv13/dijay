"""Track ingest, upload, forensic audit view, spectrogram, and dossier routes."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import yt_dlp

from dijay.api.deps import resolve_project, resolve_safe_child, validate_safe_segment
from dijay.config import ProjectPaths
from dijay.ingest.audit import audit_track
from dijay.ingest.decoder import decode_track
from dijay.ingest.downloader import (
    SUPPORTED_LOCAL_EXTS,
    UnsupportedSourceError,
    _detect_url_source,
    ingest_source,
)
from dijay.models import TrackDossier, TrackStatus, load_project, save_project

router = APIRouter(prefix="/api/projects/{project_name}/tracks", tags=["tracks"])


class AddTracksRequest(BaseModel):
    sources: list[str] = Field(..., min_length=1)
    cookies_file: str | None = None
    cookies_from_browser: str | None = None
    audit: bool = True
    decode: bool = True
    force_apollo: bool = False
    soft_declip: bool = False
    force: bool = False


def _build_track_view(paths: ProjectPaths, project_name: str, tid: str, rec: Any) -> dict[str, Any]:
    sha = rec.analysis_sha256 or rec.meta.sha256
    spec_path = paths.spectrogram_for(sha)
    dossier_path = paths.analysis_json_for(sha, "dossier")
    struct_path = paths.analysis_json_for(sha, "structure")
    harmony_path = paths.analysis_json_for(sha, "harmony")
    apollo_path = paths.apollo_wav_for(sha)
    stems_dir = paths.stems_dir_for(sha)

    has_spectrogram = spec_path.is_file()
    has_dossier = dossier_path.is_file()
    has_apollo = apollo_path.is_file()
    has_stems = stems_dir.is_dir() and all((stems_dir / f"{s}.wav").is_file() for s in ("drums", "bass", "vocals", "other"))

    bpm: float | None = None
    camelot: str | None = None
    musical_key: str | None = None
    energy_avg_db: float | None = None
    energy_peak_db: float | None = None

    if has_dossier:
        try:
            d = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
            bpm = d.bpm
            camelot = d.camelot
            musical_key = d.musical_key
            energy_avg_db = d.energy_avg_db
            energy_peak_db = d.energy_peak_db
        except Exception:
            pass
    else:
        if struct_path.is_file():
            try:
                s_doc = json.loads(struct_path.read_text(encoding="utf-8"))
                if s_doc.get("bpm") is not None:
                    bpm = float(s_doc["bpm"])
                if s_doc.get("energy_avg_db") is not None:
                    energy_avg_db = float(s_doc["energy_avg_db"])
                if s_doc.get("energy_peak_db") is not None:
                    energy_peak_db = float(s_doc["energy_peak_db"])
            except Exception:
                pass
        if harmony_path.is_file():
            try:
                h_doc = json.loads(harmony_path.read_text(encoding="utf-8"))
                camelot = h_doc.get("camelot")
                musical_key = h_doc.get("musical_key")
            except Exception:
                pass

    return {
        "track_id": tid,
        "title": rec.meta.title,
        "status": rec.status.value,
        "meta": rec.meta.model_dump(mode="json"),
        "audit": rec.audit.model_dump(mode="json") if rec.audit is not None else None,
        "excluded": rec.excluded,
        "exclude_reason": rec.exclude_reason,
        "has_apollo": has_apollo,
        "has_stems": has_stems,
        "has_dossier": has_dossier,
        "has_spectrogram": has_spectrogram,
        "spectrogram_url": (
            f"/api/projects/{project_name}/tracks/{tid}/spectrogram" if has_spectrogram else None
        ),
        "bpm": bpm,
        "camelot": camelot,
        "musical_key": musical_key,
        "energy_avg_db": energy_avg_db,
        "energy_peak_db": energy_peak_db,
        "warnings": list(rec.audit.warnings) if rec.audit is not None else [],
    }


@router.get("")
def list_tracks(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    tracks = [
        _build_track_view(paths, state.project_name, tid, rec)
        for tid, rec in state.tracks.items()
    ]
    return {
        "project_name": state.project_name,
        "track_count": len(tracks),
        "tracks": tracks,
    }


def _validate_api_source(src: str) -> None:
    if "://" in src:
        try:
            _detect_url_source(src)
        except UnsupportedSourceError as exc:
            raise HTTPException(status_code=422, detail="Source not supported") from exc
        return

    local_candidate = Path(src).expanduser()
    if not local_candidate.is_file():
        raise HTTPException(status_code=422, detail="Source not supported")
    if local_candidate.suffix.lower() not in SUPPORTED_LOCAL_EXTS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Source not supported: unsupported file extension '{local_candidate.suffix.lower()}'. "
                f"Supported: {sorted(SUPPORTED_LOCAL_EXTS)}"
            ),
        )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def add_tracks(request: Request, project_name: str, body: AddTracksRequest) -> dict[str, Any]:
    cfg, _paths, state = resolve_project(request, project_name)
    job_manager = request.app.state.job_manager

    sources = [s.strip() for s in body.sources if s and s.strip()]
    if not sources:
        raise HTTPException(status_code=400, detail="No valid sources provided")

    for src in sources:
        _validate_api_source(src)

    cookies_path = Path(body.cookies_file).expanduser() if body.cookies_file else None

    def _run(emit: Any) -> dict[str, Any]:
        total = len(sources)
        added_ids: list[str] = []
        for idx, src in enumerate(sources):
            base_pct = (idx / max(1, total)) * 90.0 + 5.0
            emit(base_pct, "ingest", f"Ingesting ({idx + 1}/{total}): {src}")
            try:
                meta = ingest_source(
                    project_name=state.project_name,
                    source=src,
                    settings=cfg,
                    cookies_file=cookies_path,
                    cookies_from_browser=body.cookies_from_browser,
                    force=body.force,
                )
            except (UnsupportedSourceError, yt_dlp.utils.YoutubeDLError) as exc:
                raise UnsupportedSourceError("Source not supported") from exc
            p_paths = cfg.get_project_paths(state.project_name)
            cur_state = load_project(p_paths.project_json)
            rec = cur_state.tracks[meta.track_id]

            if body.audit:
                emit(base_pct + 30.0 / max(1, total), "audit", f"Auditing {meta.title}")
                audit_res = audit_track(
                    paths=p_paths,
                    meta=meta,
                    settings=cfg,
                    force_apollo=body.force_apollo,
                    force=body.force,
                )
                rec.audit = audit_res
                rec.status = TrackStatus.AUDITED
                save_project(p_paths.project_json, cur_state)

            if body.decode:
                emit(base_pct + 60.0 / max(1, total), "decode", f"Decoding {meta.title} -> float32")
                dec_audit = decode_track(
                    paths=p_paths,
                    meta=meta,
                    audit=rec.audit,
                    settings=cfg,
                    declip=body.soft_declip,
                    force=body.force,
                )
                rec.audit = dec_audit
                rec.status = TrackStatus.DECODED
                save_project(p_paths.project_json, cur_state)

            added_ids.append(meta.track_id)

        return {"project_name": state.project_name, "track_ids": added_ids}

    job = job_manager.submit(state.project_name, "ingest", _run)
    return job.to_summary()


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_tracks(
    request: Request,
    project_name: str,
    files: list[UploadFile] = File(...),
    audit: bool = Form(True),
    decode: bool = Form(True),
    force_apollo: bool = Form(False),
    soft_declip: bool = Form(False),
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    staging_dir = paths.raw_dir / ".staging" / uuid.uuid4().hex[:8]
    staging_dir.mkdir(parents=True, exist_ok=True)

    staged_files: list[Path] = []
    try:
        for upload in files:
            raw_name = upload.filename or ""
            safe_name = validate_safe_segment(raw_name, label="filename")
            ext = Path(safe_name).suffix.lower()
            if ext not in SUPPORTED_LOCAL_EXTS:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Source not supported: unsupported file extension '{ext}' for '{safe_name}'. "
                        f"Supported: {sorted(SUPPORTED_LOCAL_EXTS)}"
                    ),
                )
            dest = resolve_safe_child(staging_dir, safe_name, label="filename")
            with dest.open("wb") as out_fh:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
            await upload.close()
            staged_files.append(dest)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        added_ids: list[str] = []
        total = len(staged_files)
        try:
            for idx, staged_path in enumerate(staged_files):
                base_pct = (idx / max(1, total)) * 90.0 + 5.0
                emit(base_pct, "ingest", f"Ingesting upload ({idx + 1}/{total}): {staged_path.name}")
                meta = ingest_source(
                    project_name=state.project_name,
                    source=str(staged_path),
                    settings=cfg,
                )
                cur_state = load_project(paths.project_json)
                rec = cur_state.tracks[meta.track_id]

                if audit:
                    emit(base_pct + 30.0 / max(1, total), "audit", f"Auditing {meta.title}")
                    audit_res = audit_track(
                        paths=paths,
                        meta=meta,
                        settings=cfg,
                        force_apollo=force_apollo,
                    )
                    rec.audit = audit_res
                    rec.status = TrackStatus.AUDITED
                    save_project(paths.project_json, cur_state)

                if decode:
                    emit(base_pct + 60.0 / max(1, total), "decode", f"Decoding {meta.title}")
                    dec_audit = decode_track(
                        paths=paths,
                        meta=meta,
                        audit=rec.audit,
                        settings=cfg,
                        declip=soft_declip,
                    )
                    rec.audit = dec_audit
                    rec.status = TrackStatus.DECODED
                    save_project(paths.project_json, cur_state)

                added_ids.append(meta.track_id)
            return {"project_name": state.project_name, "track_ids": added_ids}
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            parent_staging = paths.raw_dir / ".staging"
            if parent_staging.is_dir() and not any(parent_staging.iterdir()):
                parent_staging.rmdir()

    job = job_manager.submit(state.project_name, "ingest", _run)
    return job.to_summary()


@router.get("/{track_id}/spectrogram")
def get_spectrogram(request: Request, project_name: str, track_id: str) -> FileResponse:
    _cfg, paths, state = resolve_project(request, project_name)
    validate_safe_segment(track_id, label="track_id")
    rec = state.tracks.get(track_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
    sha = rec.analysis_sha256 or rec.meta.sha256
    spec_path = paths.spectrogram_for(sha)
    if not spec_path.is_file() and rec.audit and rec.audit.spectrogram_path:
        cand = Path(rec.audit.spectrogram_path)
        spec_path = cand if cand.is_absolute() else (paths.root / cand)
    if not spec_path.is_file():
        raise HTTPException(status_code=404, detail=f"Spectrogram not found for '{track_id}'")
    return FileResponse(path=spec_path, media_type="image/png")


@router.get("/{track_id}/dossier")
def get_dossier(request: Request, project_name: str, track_id: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    validate_safe_segment(track_id, label="track_id")
    rec = state.tracks.get(track_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
    sha = rec.analysis_sha256 or rec.meta.sha256
    dossier_path = paths.analysis_json_for(sha, "dossier")
    if not dossier_path.is_file():
        raise HTTPException(status_code=404, detail=f"Dossier not found for '{track_id}'")
    dossier = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
    return dossier.model_dump(mode="json")


@router.delete("/{track_id}")
def delete_track(request: Request, project_name: str, track_id: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    validate_safe_segment(track_id, label="track_id")
    if track_id not in state.tracks:
        raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
    del state.tracks[track_id]
    save_project(paths.project_json, state)
    return {"deleted": True, "track_id": track_id}
