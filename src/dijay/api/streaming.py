"""HTTP Range (200 / 206 Partial Content / 416 Range Not Satisfiable) file streaming."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from fastapi import HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

MIME_MAP: dict[str, str] = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".png": "image/png",
    ".json": "application/json",
    ".cue": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an HTTP Range header (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`)."""
    raw = range_header.strip()
    if not raw.lower().startswith("bytes="):
        raise ValueError(f"Unsupported Range unit: {range_header!r}")
    spec = raw[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        raise ValueError(f"Invalid or multi-part Range spec: {range_header!r}")

    if file_size <= 0:
        raise ValueError("Cannot satisfy range on empty file")

    start_s, end_s = spec.split("-", 1)
    start_s = start_s.strip()
    end_s = end_s.strip()

    if not start_s and not end_s:
        raise ValueError(f"Empty Range bounds: {range_header!r}")

    if not start_s:
        # Suffix byte range: bytes=-N
        suffix_len = int(end_s)
        if suffix_len <= 0:
            raise ValueError(f"Invalid suffix length: {range_header!r}")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else (file_size - 1)
        if start < 0 or start >= file_size:
            raise ValueError(f"Range start out of bounds: {start} >= {file_size}")
        end = min(end, file_size - 1)
        if end < start:
            raise ValueError(f"Range end < start: {end} < {start}")

    return start, end


def _iter_file_range(
    path: Path,
    start: int,
    length: int,
    chunk_size: int = 65536,
) -> Iterator[bytes]:
    remaining = length
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            to_read = min(chunk_size, remaining)
            chunk = fh.read(to_read)
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def stream_file_with_range(
    request: Request,
    file_path: Path,
    media_type: str | None = None,
    *,
    download: bool = False,
) -> Response:
    """Serve a file with Accept-Ranges and HTTP 200 / 206 / 416 handling."""
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path.name}")

    mime = media_type or MIME_MAP.get(file_path.suffix.lower(), "application/octet-stream")
    file_size = file_path.stat().st_size
    extra_headers: dict[str, str] = {"Accept-Ranges": "bytes"}
    if download:
        extra_headers["Content-Disposition"] = f'attachment; filename="{file_path.name}"'

    range_hdr = request.headers.get("range")
    if not range_hdr:
        return FileResponse(path=file_path, media_type=mime, headers=extra_headers)

    try:
        start, end = _parse_range_header(range_hdr, file_size)
    except ValueError:
        return Response(
            status_code=416,
            headers={
                "Content-Range": f"bytes */{file_size}",
                "Accept-Ranges": "bytes",
            },
        )

    length = end - start + 1
    headers = {
        **extra_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(length),
    }
    return StreamingResponse(
        _iter_file_range(file_path, start, length),
        status_code=206,
        media_type=mime,
        headers=headers,
    )
