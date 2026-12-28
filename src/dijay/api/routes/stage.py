"""Stage LED 3-Screen Visualizer config, logo management, and real-time WebSocket hub."""

from __future__ import annotations

import asyncio
import json
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, WebSocket, status
from fastapi.responses import FileResponse
from scipy.signal import butter, sosfiltfilt

from dijay.api.deps import get_api_settings, resolve_project, resolve_safe_child, validate_safe_segment

router = APIRouter(tags=["stage"])

ALLOWED_LOGO_EXTS: dict[str, str] = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
MAX_LOGO_BYTES = 10 * 1024 * 1024  # 10 MB

DEFAULT_STAGE_CONFIG: dict[str, Any] = {
    "aspectPreset": "fill",
    "customAspectW": 32,
    "customAspectH": 9,
    "stageAlignY": "center",
    "layoutPreset": "auditorium_25_50_25",
    "zones": {
        "left": {"x": 0, "y": 0, "w": 25, "h": 100},
        "center": {"x": 25, "y": 0, "w": 50, "h": 100},
        "right": {"x": 75, "y": 0, "w": 25, "h": 100},
    },
    "gapPct": 0.6,
    "style": "triple_rings",
    "paletteId": "cyber_neon",
    "customColors": {
        "primary": "#00f0ff",
        "secondary": "#ff00e5",
        "accent": "#ffd600",
    },
    "reactivity": 1.0,
    "depth": 1.0,
    "autoCycle": False,
    "autoCycleBars": 32,
    "logoPlacement": "center",
    "logoScale": 0.42,
    "logoPulse": 0.55,
    "logoGlow": 0.8,
    "eventTitle": "",
    "showNowPlaying": False,
    "showCalibration": False,
    "blackout": False,
    "audioSource": "sync",
    "demoBpm": 136,
    "syncOffsetMs": 35,
}

ENVELOPE_VERSION = 1
ENVELOPE_FPS = 60
_ENVELOPE_AUDIO_CANDIDATES = (
    "set_final_pa.wav",
    "set_final_youtube.wav",
    "set_final_archive.flac",
    "mix_unmastered_f32.wav",
    "set_final.mp3",
)


@dataclass
class _StageClient:
    websocket: WebSocket
    project_name: str | None
    role: str  # "deck" | "stage"


class StageHub:
    """In-memory real-time pub/sub hub bridging Live DJ Decks and Stage LED screens."""

    def __init__(self) -> None:
        self._clients: dict[int, _StageClient] = {}
        self._active_project: str | None = None
        self._last_state: dict[str, Any] | None = None

    @property
    def active_project(self) -> str | None:
        return self._active_project

    @property
    def connected_count(self) -> int:
        return len(self._clients)

    async def connect(
        self,
        websocket: WebSocket,
        project_name: str | None,
        role: str,
    ) -> _StageClient:
        await websocket.accept()
        client = _StageClient(
            websocket=websocket,
            project_name=project_name,
            role=role if role in {"deck", "stage"} else "stage",
        )
        self._clients[id(websocket)] = client
        if client.role == "deck" and project_name:
            self._active_project = project_name
        await websocket.send_json(
            {
                "type": "stage_connected",
                "active_project": self._active_project,
                "role": client.role,
                "stage_clients": sum(1 for c in self._clients.values() if c.role == "stage"),
                "deck_clients": sum(1 for c in self._clients.values() if c.role == "deck"),
            }
        )
        if client.role == "stage" and self._last_state is not None:
            try:
                await websocket.send_json(self._last_state)
            except Exception:
                pass
        return client

    def disconnect(self, websocket: WebSocket) -> None:
        removed = self._clients.pop(id(websocket), None)
        if removed is not None and removed.role == "deck":
            remaining_decks = [
                c.project_name
                for c in self._clients.values()
                if c.role == "deck" and c.project_name
            ]
            self._active_project = remaining_decks[-1] if remaining_decks else None

    async def broadcast(
        self,
        sender: _StageClient,
        raw_text: str,
        parsed: dict[str, Any],
    ) -> None:
        msg_type = parsed.get("type")
        msg_project = parsed.get("project") or sender.project_name

        if sender.role == "deck" and isinstance(msg_project, str) and msg_project:
            self._active_project = msg_project

        if msg_type == "stage_state":
            self._last_state = parsed

        targets: list[_StageClient] = []
        for cid, client in list(self._clients.items()):
            if cid == id(sender.websocket):
                continue
            # Telemetry flows from deck -> stage; commands/state flow both ways
            if msg_type == "telemetry" and client.role != "stage":
                continue
            # Global clients (project_name=None) receive everything; project-scoped clients match project
            if (
                client.project_name is not None
                and msg_project is not None
                and client.project_name != msg_project
            ):
                continue
            targets.append(client)

        if not targets:
            return

        async def _send_one(c: _StageClient) -> None:
            try:
                await c.websocket.send_text(raw_text)
            except Exception:
                self.disconnect(c.websocket)

        await asyncio.gather(*(_send_one(c) for c in targets), return_exceptions=True)


def _stage_dir_for_global(request: Request) -> Path:
    cfg = get_api_settings(request)
    stage_dir = (cfg.projects_dir.resolve() / "_stage_global").resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir


def _stage_dir_for_project(request: Request, project_name: str) -> tuple[Path, str]:
    _cfg, paths, state = resolve_project(request, project_name)
    stage_dir = (paths.root / "stage").resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir, state.project_name


def _find_logo_file(stage_dir: Path) -> Path | None:
    if not stage_dir.is_dir():
        return None
    for ext in ALLOWED_LOGO_EXTS:
        cand = stage_dir / f"logo{ext}"
        if cand.is_file():
            return cand
    return None


def _logo_url_for(project_name: str | None, logo_path: Path | None) -> str | None:
    if logo_path is None:
        return None
    mtime = int(logo_path.stat().st_mtime)
    if project_name is None:
        return f"/api/stage/logo?v={mtime}"
    encoded = quote(project_name, safe="")
    return f"/api/projects/{encoded}/stage/logo?v={mtime}"


def _read_config(stage_dir: Path, project_name: str | None) -> dict[str, Any]:
    cfg_path = stage_dir / "stage_config.json"
    merged = json.loads(json.dumps(DEFAULT_STAGE_CONFIG))
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged.update(loaded)
        except Exception:
            pass
    logo_path = _find_logo_file(stage_dir)
    return {
        "project_name": project_name,
        "config": merged,
        "logo_url": _logo_url_for(project_name, logo_path),
    }


def _write_config(stage_dir: Path, payload: dict[str, Any], project_name: str | None) -> dict[str, Any]:
    cfg_path = stage_dir / "stage_config.json"
    merged = json.loads(json.dumps(DEFAULT_STAGE_CONFIG))
    if cfg_path.is_file():
        try:
            existing = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                merged.update(existing)
        except Exception:
            pass
    if isinstance(payload.get("config"), dict):
        merged.update(payload["config"])
    else:
        merged.update(payload)

    fd, tmp_name = tempfile.mkstemp(dir=str(stage_dir), prefix=".stage_config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2, ensure_ascii=False)
        os.replace(str(tmp_path), str(cfg_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    logo_path = _find_logo_file(stage_dir)
    return {
        "project_name": project_name,
        "config": merged,
        "logo_url": _logo_url_for(project_name, logo_path),
    }


async def _handle_logo_upload(
    stage_dir: Path,
    file: UploadFile,
    project_name: str | None,
) -> dict[str, Any]:
    raw_name = file.filename or ""
    safe_name = validate_safe_segment(raw_name, label="filename")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_LOGO_EXTS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported logo format '{ext}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_LOGO_EXTS))}."
            ),
        )

    target = resolve_safe_child(stage_dir, f"logo{ext}", label="logo")
    fd, tmp_name = tempfile.mkstemp(dir=str(stage_dir), prefix=".logo.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out_fh:
            while True:
                chunk = await file.read(512 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_LOGO_BYTES:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Logo exceeds maximum allowed size of {MAX_LOGO_BYTES} bytes.",
                    )
                out_fh.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=422, detail="Uploaded logo file is empty.")

        # Remove any previous logo with a different extension
        for old_ext in ALLOWED_LOGO_EXTS:
            old_path = stage_dir / f"logo{old_ext}"
            if old_path.is_file() and old_path != target:
                try:
                    old_path.unlink()
                except OSError:
                    pass

        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "project_name": project_name,
        "logo_url": _logo_url_for(project_name, target),
        "size_bytes": total_bytes,
        "content_type": ALLOWED_LOGO_EXTS[ext],
    }


def _serve_logo(stage_dir: Path) -> FileResponse:
    logo_path = _find_logo_file(stage_dir)
    if logo_path is None:
        raise HTTPException(status_code=404, detail="Stage logo not found")
    media_type = ALLOWED_LOGO_EXTS.get(logo_path.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path=logo_path,
        media_type=media_type,
        headers={"Cache-Control": "no-cache"},
    )


def _delete_logo(stage_dir: Path) -> Response:
    for ext in ALLOWED_LOGO_EXTS:
        cand = stage_dir / f"logo{ext}"
        if cand.is_file():
            try:
                cand.unlink()
            except OSError:
                pass
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Global Stage endpoints (for standalone /stage route) ---

@router.get("/api/stage/config")
def get_global_stage_config(request: Request) -> dict[str, Any]:
    stage_dir = _stage_dir_for_global(request)
    hub: StageHub | None = getattr(request.app.state, "stage_hub", None)
    data = _read_config(stage_dir, None)
    data["active_project"] = hub.active_project if hub is not None else None
    return data


@router.put("/api/stage/config")
def put_global_stage_config(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    stage_dir = _stage_dir_for_global(request)
    return _write_config(stage_dir, payload, None)


@router.post("/api/stage/logo", status_code=status.HTTP_201_CREATED)
async def upload_global_stage_logo(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    stage_dir = _stage_dir_for_global(request)
    return await _handle_logo_upload(stage_dir, file, None)


@router.get("/api/stage/logo")
def get_global_stage_logo(request: Request) -> FileResponse:
    stage_dir = _stage_dir_for_global(request)
    return _serve_logo(stage_dir)


@router.delete("/api/stage/logo", status_code=status.HTTP_204_NO_CONTENT)
def delete_global_stage_logo(request: Request) -> Response:
    stage_dir = _stage_dir_for_global(request)
    return _delete_logo(stage_dir)


# --- Project-scoped Stage endpoints (for /:slug/stage route) ---

@router.get("/api/projects/{project_name}/stage/config")
def get_project_stage_config(request: Request, project_name: str) -> dict[str, Any]:
    stage_dir, canonical = _stage_dir_for_project(request, project_name)
    hub: StageHub | None = getattr(request.app.state, "stage_hub", None)
    data = _read_config(stage_dir, canonical)
    data["active_project"] = hub.active_project if hub is not None else None
    return data


@router.put("/api/projects/{project_name}/stage/config")
def put_project_stage_config(
    request: Request,
    project_name: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    stage_dir, canonical = _stage_dir_for_project(request, project_name)
    return _write_config(stage_dir, payload, canonical)


@router.post("/api/projects/{project_name}/stage/logo", status_code=status.HTTP_201_CREATED)
async def upload_project_stage_logo(
    request: Request,
    project_name: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    stage_dir, canonical = _stage_dir_for_project(request, project_name)
    return await _handle_logo_upload(stage_dir, file, canonical)


@router.get("/api/projects/{project_name}/stage/logo")
def get_project_stage_logo(request: Request, project_name: str) -> FileResponse:
    stage_dir, _canonical = _stage_dir_for_project(request, project_name)
    return _serve_logo(stage_dir)


@router.delete("/api/projects/{project_name}/stage/logo", status_code=status.HTTP_204_NO_CONTENT)
def delete_project_stage_logo(request: Request, project_name: str) -> Response:
    stage_dir, _canonical = _stage_dir_for_project(request, project_name)
    return _delete_logo(stage_dir)


def _find_master_audio_for_envelope(exports_dir: Path) -> Path | None:
    if not exports_dir.is_dir():
        return None
    for fname in _ENVELOPE_AUDIO_CANDIDATES:
        cand = exports_dir / fname
        if cand.is_file():
            return cand
    return None


def _compute_stage_envelope_bytes(audio_path: Path, fps: int = ENVELOPE_FPS) -> bytes:
    """Compute zero-phase 60fps [sub_bass, mid, high, kick] uint8 envelope from rendered master audio."""
    with sf.SoundFile(str(audio_path)) as f:
        sr = int(f.samplerate)
        total_frames = int(len(f))
        if total_frames <= 0 or sr <= 0:
            return struct.pack("<4sHHII", b"DJEV", ENVELOPE_VERSION, fps, 0, 0)

        decim = 2 if sr >= 40000 else 1
        work_sr = sr / decim
        # Read in chunks to keep peak memory modest even for 60-minute sets
        chunks: list[np.ndarray] = []
        block_size = 262144
        while True:
            block = f.read(block_size, dtype="float32", always_2d=True)
            if block.shape[0] == 0:
                break
            mono = block.mean(axis=1)
            if decim > 1:
                mono = mono[::decim]
            chunks.append(mono)

    if not chunks:
        return struct.pack("<4sHHII", b"DJEV", ENVELOPE_VERSION, fps, 0, 0)

    mono_audio = np.concatenate(chunks)
    n_samples = int(mono_audio.shape[0])
    duration_sec = n_samples / work_sr
    n_frames = max(1, int(np.ceil(duration_sec * fps)))

    nyq = work_sr * 0.5
    # Zero-phase Butterworth bandpass filters (0 ms group delay!)
    sos_bass = butter(4, [min(30.0, nyq * 0.2), min(105.0, nyq * 0.45)], btype="bandpass", fs=work_sr, output="sos")
    sos_mid = butter(4, [min(220.0, nyq * 0.3), min(2400.0, nyq * 0.7)], btype="bandpass", fs=work_sr, output="sos")
    hi_low = min(2600.0, nyq * 0.6)
    hi_high = min(9800.0, nyq * 0.92)
    sos_high = (
        butter(4, [hi_low, hi_high], btype="bandpass", fs=work_sr, output="sos")
        if hi_high > hi_low + 200.0
        else None
    )

    pad_len = min(n_samples - 1, 60)
    bass_sig = sosfiltfilt(sos_bass, mono_audio, padlen=pad_len) if n_samples > 32 else mono_audio
    mid_sig = sosfiltfilt(sos_mid, mono_audio, padlen=pad_len) if n_samples > 32 else np.zeros_like(mono_audio)
    high_sig = (
        sosfiltfilt(sos_high, mono_audio, padlen=pad_len)
        if (sos_high is not None and n_samples > 32)
        else np.zeros_like(mono_audio)
    )

    def _frame_rms(sig: np.ndarray) -> np.ndarray:
        sq = np.square(sig, dtype=np.float64)
        cs = np.concatenate(([0.0], np.cumsum(sq)))
        idx_start = np.floor(np.arange(n_frames, dtype=np.float64) * (work_sr / fps)).astype(np.int64)
        idx_end = np.minimum(
            n_samples,
            np.ceil((np.arange(n_frames, dtype=np.float64) + 1.0) * (work_sr / fps)).astype(np.int64),
        )
        counts = np.maximum(1, idx_end - idx_start)
        rms = np.sqrt(np.maximum(0.0, (cs[idx_end] - cs[idx_start]) / counts))
        # Robust normalization so loud PA Club & quiet Streaming sets both use full 0..1 range
        ref = float(np.percentile(rms, 98.5)) if rms.size > 16 else float(np.max(rms))
        if ref < 1e-5:
            return np.zeros(n_frames, dtype=np.float32)
        return np.clip(rms / ref, 0.0, 1.0).astype(np.float32)

    bass_env = _frame_rms(bass_sig)
    mid_env = _frame_rms(mid_sig)
    high_env = _frame_rms(high_sig)

    # Zero-phase kick onset peak detector on strict 30-105 Hz Sub-Bass envelope
    flux = np.maximum(0.0, np.diff(bass_env, prepend=bass_env[0]))
    kick_u8 = np.zeros(n_frames, dtype=np.uint8)
    min_gap = max(6, int(round(fps * 0.155)))  # ~155ms debounce (handles up to 190+ BPM cleanly)
    last_kick = -min_gap
    for i in range(n_frames):
        if i - last_kick < min_gap:
            continue
        if bass_env[i] < 0.36 or flux[i] < 0.065:
            continue
        lo = max(0, i - 2)
        hi = min(n_frames, i + 3)
        if flux[i] >= float(np.max(flux[lo:hi])) - 1e-6:
            kick_u8[i] = 255
            last_kick = i

    packed = np.empty((n_frames, 4), dtype=np.uint8)
    packed[:, 0] = np.clip(np.round(bass_env * 255.0), 0, 255).astype(np.uint8)
    packed[:, 1] = np.clip(np.round(mid_env * 255.0), 0, 255).astype(np.uint8)
    packed[:, 2] = np.clip(np.round(high_env * 255.0), 0, 255).astype(np.uint8)
    packed[:, 3] = kick_u8

    duration_ms = int(round(duration_sec * 1000.0))
    header = struct.pack("<4sHHII", b"DJEV", ENVELOPE_VERSION, fps, n_frames, duration_ms)
    return header + packed.tobytes()


@router.get("/api/projects/{project_name}/stage/envelope")
async def get_project_stage_envelope(request: Request, project_name: str) -> Response:
    """Return cached 60fps pre-analyzed zero-phase audio envelope for lookahead visual sync."""
    _cfg, paths, _state = resolve_project(request, project_name)
    audio_path = _find_master_audio_for_envelope(paths.exports_dir)
    if audio_path is None:
        raise HTTPException(
            status_code=404,
            detail="Rendered master audio not found for stage envelope analysis",
        )

    st = audio_path.stat()
    cache_dir = paths.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "stage_envelope.bin"
    meta_path = cache_dir / "stage_envelope_meta.json"
    expected_meta = {
        "version": ENVELOPE_VERSION,
        "fps": ENVELOPE_FPS,
        "source_name": audio_path.name,
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }

    cache_hit = False
    if bin_path.is_file() and meta_path.is_file():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_meta == expected_meta:
                cache_hit = True
        except Exception:
            cache_hit = False

    if not cache_hit:
        data = await asyncio.to_thread(_compute_stage_envelope_bytes, audio_path, ENVELOPE_FPS)
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), prefix=".stage_env.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(str(tmp_path), str(bin_path))
            meta_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    else:
        data = bin_path.read_bytes()

    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Stage-Envelope-Source": audio_path.name,
            "X-Stage-Envelope-Cache": "hit" if cache_hit else "miss",
        },
    )
