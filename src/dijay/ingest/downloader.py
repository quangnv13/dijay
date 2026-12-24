"""Stage 1 Downloader: Zero-reencode ingest via yt-dlp Python API and local file copy."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yt_dlp

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.models import (
    ProjectState,
    SourceType,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    atomic_write_json,
    load_project,
    save_project,
)

SUPPORTED_LOCAL_EXTS = {".wav", ".flac", ".aiff", ".aif", ".mp3"}

_SUPPORTED_URL_HOSTS = (
    ("soundcloud.com", SourceType.SOUNDCLOUD, "download/bestaudio"),
    ("on.soundcloud.com", SourceType.SOUNDCLOUD, "download/bestaudio"),
    ("music.youtube.com", SourceType.YOUTUBE, "774/141/251/bestaudio[format_id!*=drc]/bestaudio"),
    ("youtube.com", SourceType.YOUTUBE, "774/141/251/bestaudio[format_id!*=drc]/bestaudio"),
    ("youtu.be", SourceType.YOUTUBE, "774/141/251/bestaudio[format_id!*=drc]/bestaudio"),
)


class UnsupportedSourceError(ValueError):
    """Raised when an audio source URL or format is not supported."""

_EXTERNAL_LINK_RE = re.compile(
    r"https?://(?:[a-zA-Z0-9-]+\.)?"
    r"(?:drive\.google\.com|docs\.google\.com|mediafire\.com|hypeddit\.com|dropbox\.com|mega\.nz)"
    r"[^\s<>\"'\)\]]*",
    re.IGNORECASE,
)


def find_node_binary() -> str | None:
    """Locate the Node.js binary on PATH or inside common NVM installation directories."""
    which_node = shutil.which("node")
    if which_node:
        return which_node

    home = Path.home()
    candidates: list[Path] = []
    for pattern in (
        ".config/nvm/versions/node/*/bin/node",
        ".nvm/versions/node/*/bin/node",
    ):
        candidates.extend(home.glob(pattern))
    for fixed in (Path("/usr/local/bin/node"), Path("/usr/bin/node")):
        if fixed.exists():
            candidates.append(fixed)

    executable = [p for p in candidates if p.is_file() and os_access_exec(p)]
    if not executable:
        return None
    executable.sort(key=lambda p: str(p), reverse=True)
    return str(executable[0])


def os_access_exec(path: Path) -> bool:
    import os

    return os.access(path, os.X_OK)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_external_download_links(text: str) -> list[str]:
    """Extract external download links (GDrive, MediaFire, Hypeddit, Dropbox, Mega)."""
    if not text:
        return []
    seen: set[str] = set()
    links: list[str] = []
    for match in _EXTERNAL_LINK_RE.findall(text):
        cleaned = match.rstrip(".,;:!?)]}\"'")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            links.append(cleaned)
    return links


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")
    return cleaned or "track"


def _detect_url_source(url: str) -> tuple[SourceType, str]:
    parsed = urlparse((url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if scheme not in {"http", "https"} or not host:
        raise UnsupportedSourceError("Source not supported")
    for domain, source_type, fmt_selector in _SUPPORTED_URL_HOSTS:
        if host == domain or host.endswith(f".{domain}"):
            return source_type, fmt_selector
    raise UnsupportedSourceError("Source not supported")


def _load_raw_meta_map(raw_meta_json: Path) -> dict[str, TrackMeta]:
    if not raw_meta_json.exists():
        return {}
    raw = json.loads(raw_meta_json.read_text(encoding="utf-8"))
    return {k: TrackMeta.model_validate(v) for k, v in raw.items()}


def _save_raw_meta_map(raw_meta_json: Path, meta_map: dict[str, TrackMeta]) -> None:
    serializable = {k: v.model_dump(mode="json") for k, v in meta_map.items()}
    atomic_write_json(raw_meta_json, serializable)


def resolve_track_path(paths: ProjectPaths, stored_path: str) -> Path:
    """Resolve a stored relative (under project root) or absolute path."""
    p = Path(stored_path)
    if p.is_absolute():
        return p
    return paths.root / p


def _probe_basic_audio(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})
    br_raw = audio_stream.get("bit_rate") or fmt.get("bit_rate")
    dur_raw = fmt.get("duration") or audio_stream.get("duration")
    sr_raw = audio_stream.get("sample_rate")
    return {
        "acodec": audio_stream.get("codec_name"),
        "abr_kbps": (float(br_raw) / 1000.0) if br_raw else None,
        "asr_hz": int(sr_raw) if sr_raw else None,
        "duration_sec": float(dur_raw) if dur_raw else None,
    }


def _register_track(paths: ProjectPaths, meta: TrackMeta) -> None:
    meta_map = _load_raw_meta_map(paths.raw_meta_json)
    meta_map[meta.track_id] = meta
    _save_raw_meta_map(paths.raw_meta_json, meta_map)

    if paths.project_json.exists():
        state = load_project(paths.project_json)
    else:
        state = ProjectState(project_name=paths.root.name)

    existing = state.tracks.get(meta.track_id)
    if existing is None:
        state.tracks[meta.track_id] = TrackRecord(
            track_id=meta.track_id,
            status=TrackStatus.INGESTED,
            meta=meta,
        )
    else:
        existing.meta = meta
        if existing.audit is None:
            existing.status = TrackStatus.INGESTED
    save_project(paths.project_json, state)


def _ingest_local_file(
    paths: ProjectPaths,
    source_path: Path,
    force: bool = False,
) -> TrackMeta:
    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_LOCAL_EXTS:
        raise ValueError(
            f"Unsupported local audio extension '{ext}' for {source_path}. "
            f"Supported: {sorted(SUPPORTED_LOCAL_EXTS)}"
        )

    sha256 = compute_sha256(source_path)
    slug = _sanitize_id(source_path.stem)[:32]
    track_id = f"local_{slug}_{sha256[:8]}"
    dest_path = paths.raw_dir / f"{track_id}{ext}"

    meta_map = _load_raw_meta_map(paths.raw_meta_json)
    existing = meta_map.get(track_id)
    if (
        not force
        and existing is not None
        and dest_path.exists()
        and compute_sha256(dest_path) == existing.sha256 == sha256
    ):
        _register_track(paths, existing)
        return existing

    if force or not dest_path.exists() or compute_sha256(dest_path) != sha256:
        shutil.copy2(source_path, dest_path)

    probe = _probe_basic_audio(dest_path)
    meta = TrackMeta(
        track_id=track_id,
        source_url_or_path=str(source_path.resolve()),
        source_type=SourceType.LOCAL,
        extractor="local_file",
        format_id="local",
        acodec=probe.get("acodec"),
        abr_kbps=probe.get("abr_kbps"),
        asr_hz=probe.get("asr_hz"),
        original_ext=ext.lstrip("."),
        title=source_path.stem,
        uploader=None,
        duration_sec=probe.get("duration_sec"),
        sha256=sha256,
        raw_path=f"raw/{dest_path.name}",
        detected_external_download_links=[],
    )
    _register_track(paths, meta)
    return meta


def _build_ydl_opts(
    fmt_selector: str,
    out_template: str,
    settings: DijaySettings,
    node_path: str | None,
    cookies_file: Path | None,
    cookies_from_browser: str | None,
) -> dict[str, Any]:
    js_runtimes = dict(settings.yt_js_runtimes)
    if node_path:
        js_runtimes["node"] = {"path": node_path}
    elif "node" not in js_runtimes:
        js_runtimes["node"] = {}

    opts: dict[str, Any] = {
        "format": fmt_selector,
        "noplaylist": True,
        "nopostoverwrites": True,
        "overwrites": False,
        "postprocessors": [],
        "js_runtimes": js_runtimes,
        "remote_components": list(settings.yt_remote_components),
        "outtmpl": {"default": out_template},
        "retries": 3,
        "fragment_retries": 3,
        "quiet": True,
        "no_warnings": False,
    }
    effective_cookies_file = cookies_file or settings.yt_cookies_file
    effective_cookies_browser = cookies_from_browser or settings.yt_cookies_from_browser
    if effective_cookies_file is not None:
        opts["cookiefile"] = str(effective_cookies_file)
    if effective_cookies_browser:
        opts["cookiesfrombrowser"] = tuple(effective_cookies_browser.split(":"))
    return opts


def _resolve_track_id_from_info(info: dict[str, Any], source_type: SourceType) -> str:
    extractor = str(info.get("extractor_key") or info.get("extractor") or source_type.value)
    vid_id = str(info.get("id") or "unknown")
    ext_lower = extractor.lower()
    if "youtube" in ext_lower or source_type == SourceType.YOUTUBE:
        prefix = "yt"
    elif "soundcloud" in ext_lower or source_type == SourceType.SOUNDCLOUD:
        prefix = "sc"
    else:
        prefix = _sanitize_id(ext_lower)[:8]
    return f"{prefix}_{_sanitize_id(vid_id)}"


def _ingest_url(
    paths: ProjectPaths,
    url: str,
    settings: DijaySettings,
    cookies_file: Path | None = None,
    cookies_from_browser: str | None = None,
    force: bool = False,
) -> TrackMeta:
    source_type, fmt_selector = _detect_url_source(url)
    node_path = find_node_binary()

    # Step 1: Probe metadata without downloading to determine deterministic track_id
    probe_opts = _build_ydl_opts(
        fmt_selector=fmt_selector,
        out_template=str(paths.raw_dir / "%(id)s.%(ext)s"),
        settings=settings,
        node_path=node_path,
        cookies_file=cookies_file,
        cookies_from_browser=cookies_from_browser,
    )
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            probe_info = ydl.extract_info(url, download=False)
            if probe_info is None:
                raise UnsupportedSourceError("Source not supported")
            if "entries" in probe_info and probe_info.get("entries"):
                probe_info = next(iter(probe_info["entries"]), None)
                if probe_info is None:
                    raise UnsupportedSourceError("Source not supported")
    except yt_dlp.utils.YoutubeDLError as exc:
        raise UnsupportedSourceError("Source not supported") from exc

    track_id = _resolve_track_id_from_info(probe_info, source_type)

    meta_map = _load_raw_meta_map(paths.raw_meta_json)
    existing = meta_map.get(track_id)
    if not force and existing is not None:
        existing_file = resolve_track_path(paths, existing.raw_path)
        if existing_file.exists() and compute_sha256(existing_file) == existing.sha256:
            _register_track(paths, existing)
            return existing

    if force:
        for stale in paths.raw_dir.glob(f"{track_id}.*"):
            stale.unlink(missing_ok=True)

    # Step 2: Download original audio container without any lossy postprocessing
    dl_opts = _build_ydl_opts(
        fmt_selector=fmt_selector,
        out_template=str(paths.raw_dir / f"{track_id}.%(ext)s"),
        settings=settings,
        node_path=node_path,
        cookies_file=cookies_file,
        cookies_from_browser=cookies_from_browser,
    )
    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            dl_info = ydl.extract_info(url, download=True)
            if dl_info is None:
                raise UnsupportedSourceError("Source not supported")
            if "entries" in dl_info and dl_info.get("entries"):
                dl_info = next(iter(dl_info["entries"]), None)
                if dl_info is None:
                    raise UnsupportedSourceError("Source not supported")

            filepath_str: str | None = None
            req_dls = dl_info.get("requested_downloads") or []
            if req_dls and isinstance(req_dls[0], dict) and req_dls[0].get("filepath"):
                filepath_str = str(req_dls[0]["filepath"])
            elif dl_info.get("_filename"):
                filepath_str = str(dl_info["_filename"])
            else:
                filepath_str = ydl.prepare_filename(dl_info)
    except yt_dlp.utils.YoutubeDLError as exc:
        raise UnsupportedSourceError("Source not supported") from exc

    raw_file = Path(filepath_str)
    if not raw_file.exists():
        # Fallback glob in case yt-dlp resolved an extension slightly differently
        matches = [p for p in paths.raw_dir.glob(f"{track_id}.*") if not p.name.endswith(".part")]
        if not matches:
            raise FileNotFoundError(
                f"Downloaded raw file for {track_id} not found at {raw_file}"
            )
        raw_file = matches[0]

    sha256 = compute_sha256(raw_file)
    probe = _probe_basic_audio(raw_file)

    desc_text = "\n".join(
        part
        for part in (
            str(dl_info.get("description") or ""),
            str(probe_info.get("description") or ""),
        )
        if part
    )
    ext_links = extract_external_download_links(desc_text)

    abr_val = dl_info.get("abr") or probe_info.get("abr") or probe.get("abr_kbps")
    asr_val = dl_info.get("asr") or probe_info.get("asr") or probe.get("asr_hz")
    dur_val = dl_info.get("duration") or probe_info.get("duration") or probe.get("duration_sec")

    meta = TrackMeta(
        track_id=track_id,
        source_url_or_path=url,
        source_type=source_type,
        extractor=str(dl_info.get("extractor") or probe_info.get("extractor") or source_type.value),
        format_id=str(dl_info.get("format_id") or probe_info.get("format_id") or "") or None,
        acodec=str(dl_info.get("acodec") or probe.get("acodec") or "") or None,
        abr_kbps=float(abr_val) if abr_val is not None else None,
        asr_hz=int(asr_val) if asr_val is not None else None,
        original_ext=raw_file.suffix.lstrip(".").lower() or str(dl_info.get("ext") or "bin"),
        title=str(dl_info.get("title") or probe_info.get("title") or track_id),
        uploader=str(dl_info.get("uploader") or probe_info.get("uploader") or "") or None,
        duration_sec=float(dur_val) if dur_val is not None else None,
        sha256=sha256,
        raw_path=f"raw/{raw_file.name}",
        detected_external_download_links=ext_links,
    )
    _register_track(paths, meta)
    return meta


def ingest_source(
    project_name: str,
    source: str,
    settings: DijaySettings | None = None,
    cookies_file: Path | None = None,
    cookies_from_browser: str | None = None,
    force: bool = False,
) -> TrackMeta:
    """Ingest a single URL or local file into a project's raw/ directory."""
    cfg = settings or get_settings()
    paths = cfg.get_project_paths(project_name)
    paths.ensure_dirs()

    local_candidate = Path(source).expanduser()
    if "://" not in source and local_candidate.exists() and local_candidate.is_file():
        return _ingest_local_file(paths=paths, source_path=local_candidate, force=force)
    if "://" not in source and not local_candidate.exists():
        raise FileNotFoundError(f"Source path does not exist: {source}")
    return _ingest_url(
        paths=paths,
        url=source,
        settings=cfg,
        cookies_file=cookies_file,
        cookies_from_browser=cookies_from_browser,
        force=force,
    )


def ingest_sources(
    project_name: str,
    sources: list[str],
    settings: DijaySettings | None = None,
    cookies_file: Path | None = None,
    cookies_from_browser: str | None = None,
    force: bool = False,
) -> list[TrackMeta]:
    """Ingest multiple URLs or local files into a project."""
    cfg = settings or get_settings()
    results: list[TrackMeta] = []
    for src in sources:
        results.append(
            ingest_source(
                project_name=project_name,
                source=src,
                settings=cfg,
                cookies_file=cookies_file,
                cookies_from_browser=cookies_from_browser,
                force=force,
            )
        )
    return results
