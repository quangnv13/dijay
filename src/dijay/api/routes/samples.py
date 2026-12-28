"""Custom `.wav` DJ sampler upload, listing, deletion, and HTTP Range streaming routes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status

from dijay.api.deps import resolve_project, resolve_safe_child, validate_safe_segment
from dijay.api.streaming import stream_file_with_range
from dijay.mixer.sampler import BUILTIN_SAMPLES_DIR, list_builtin_sample_files

router = APIRouter(prefix="/api/projects/{project_name}/samples", tags=["samples"])
builtin_samples_router = APIRouter(prefix="/api/builtin-samples", tags=["samples"])


def _sample_metadata(encoded_proj: str, wav_path: Path) -> dict[str, Any]:
    fname = wav_path.name
    encoded_fname = quote(fname, safe="")
    info_sr: int | None = None
    info_channels: int | None = None
    info_duration: float | None = None
    try:
        info = sf.info(str(wav_path))
        info_sr = int(info.samplerate)
        info_channels = int(info.channels)
        info_duration = round(float(info.duration), 4)
    except Exception:
        pass
    return {
        "filename": fname,
        "wav_path": f"samples/{fname}",
        "size_bytes": wav_path.stat().st_size,
        "sample_rate_hz": info_sr,
        "channels": info_channels,
        "duration_sec": info_duration,
        "audio_url": f"/api/projects/{encoded_proj}/samples/{encoded_fname}/audio",
    }


@router.get("")
def list_samples(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    encoded_proj = quote(state.project_name, safe="")
    samples: list[dict[str, Any]] = []
    if paths.samples_dir.is_dir():
        for p in sorted(paths.samples_dir.iterdir(), key=lambda f: f.name.lower()):
            if not p.is_file() or p.suffix.lower() != ".wav":
                continue
            samples.append(_sample_metadata(encoded_proj, p))
    return {
        "project_name": state.project_name,
        "samples": samples,
    }


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_sample_wav(
    request: Request,
    project_name: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    raw_name = file.filename or ""
    safe_name = validate_safe_segment(raw_name, label="filename")
    if Path(safe_name).suffix.lower() != ".wav":
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported sample format '{Path(safe_name).suffix.lower()}'. Only '.wav' is allowed.",
        )

    paths.samples_dir.mkdir(parents=True, exist_ok=True)
    target = resolve_safe_child(paths.samples_dir, safe_name, label="filename")
    max_bytes = int(cfg.sampler_max_custom_wav_bytes)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(paths.samples_dir),
        prefix=f".{safe_name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Sample '{safe_name}' exceeds maximum allowed size of "
                            f"{max_bytes} bytes"
                        ),
                    )
                out_fh.write(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        await file.close()

        # Validate readable, non-empty, finite WAV audio before committing
        try:
            data, file_sr = sf.read(str(tmp_path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid WAV file '{safe_name}': {exc}",
            ) from exc

        if data.shape[0] <= 0 or file_sr <= 0:
            raise HTTPException(
                status_code=422,
                detail=f"Sample WAV '{safe_name}' contains 0 audio frames",
            )
        if not np.isfinite(data).all():
            raise HTTPException(
                status_code=422,
                detail=f"Sample WAV '{safe_name}' contains NaN or Inf values",
            )

        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    encoded_proj = quote(state.project_name, safe="")
    return _sample_metadata(encoded_proj, target)


@router.get("/{filename}/audio")
def stream_sample_audio(
    request: Request,
    project_name: str,
    filename: str,
    download: bool = False,
) -> Response:
    _cfg, paths, _state = resolve_project(request, project_name)
    target = resolve_safe_child(paths.samples_dir, filename, label="filename")
    if target.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail=f"Sample '{filename}' not found")
    return stream_file_with_range(request, target, media_type="audio/wav", download=download)


@router.delete("/{filename}")
def delete_sample(
    request: Request,
    project_name: str,
    filename: str,
) -> dict[str, Any]:
    _cfg, paths, _state = resolve_project(request, project_name)
    target = resolve_safe_child(paths.samples_dir, filename, label="filename")
    if target.suffix.lower() != ".wav" or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Sample '{filename}' not found")
    target.unlink()
    return {"deleted": True, "filename": target.name}


@builtin_samples_router.get("")
def list_builtin_samples() -> dict[str, Any]:
    """List built-in studio `.wav` samples shipped with dijay for Live Deck performance."""
    items: list[dict[str, Any]] = []
    for p in list_builtin_sample_files():
        encoded_fname = quote(p.name, safe="")
        info_sr: int | None = None
        info_channels: int | None = None
        info_duration: float | None = None
        try:
            info = sf.info(str(p))
            info_sr = int(info.samplerate)
            info_channels = int(info.channels)
            info_duration = round(float(info.duration), 4)
        except Exception:
            pass
        items.append(
            {
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "sample_rate_hz": info_sr,
                "channels": info_channels,
                "duration_sec": info_duration,
                "audio_url": f"/api/builtin-samples/{encoded_fname}/audio",
            }
        )
    return {"samples": items}


@builtin_samples_router.get("/{filename}/audio")
def stream_builtin_sample_audio(
    request: Request,
    filename: str,
    download: bool = False,
) -> Response:
    """Stream a built-in `.wav` sample with HTTP Range support."""
    target = resolve_safe_child(BUILTIN_SAMPLES_DIR, filename, label="filename")
    if target.suffix.lower() != ".wav" or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Built-in sample '{filename}' not found")
    return stream_file_with_range(request, target, media_type="audio/wav", download=download)
