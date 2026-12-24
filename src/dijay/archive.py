"""Portable project archive export/import (.zip / .dijay.zip) for dijay."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from dijay import __version__
from dijay.config import ProjectPaths
from dijay.models import (
    MixPlan,
    ProjectState,
    atomic_write_json,
    load_project,
    save_project,
)

ArchiveMode = Literal["lite", "working", "full"]

ARCHIVE_MANIFEST_NAME = "dijay_archive.json"
ARCHIVE_FORMAT = "dijay_project_archive"
ARCHIVE_FORMAT_VERSION = 1

# Extensions that are already compressed or huge PCM streams where deflate wastes CPU
_STORED_EXTENSIONS = frozenset(
    {
        ".wav",
        ".flac",
        ".mp3",
        ".m4a",
        ".aac",
        ".opus",
        ".ogg",
        ".webm",
        ".aif",
        ".aiff",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".zip",
        ".gz",
    }
)

# Safety limits against zip bombs on import
MAX_ARCHIVE_ENTRIES = 50_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024 * 1024  # 50 GiB
_UNIX_SYMLINK_MODE = 0o120000
_UNIX_FILE_TYPE_MASK = 0o170000


class ArchiveError(ValueError):
    """Base error raised for invalid or unsafe project archives."""


class ArchiveConflictError(ArchiveError):
    """Raised when importing into an existing project name without overwrite=True."""


class ArchiveManifest(BaseModel):
    """Metadata stored at the archive root as `dijay_archive.json`."""

    format: str = ARCHIVE_FORMAT
    format_version: int = ARCHIVE_FORMAT_VERSION
    dijay_version: str = __version__
    project_name: str
    mode: ArchiveMode = "lite"
    file_count: int = 0
    total_bytes: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ArchiveEstimate(BaseModel):
    """Estimated file count and uncompressed byte size for each archive mode."""

    project_name: str
    modes: dict[ArchiveMode, dict[str, int]]


class ArchiveImportResult(BaseModel):
    """Summary returned after importing a project archive."""

    project_name: str
    source_project_name: str | None = None
    mode: str = "unknown"
    files_extracted: int
    total_bytes: int
    overwrote: bool = False
    root: str


def _validate_slug(value: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or ".." in cleaned
        or Path(cleaned).is_absolute()
    ):
        raise ArchiveError(f"Invalid project name: {value!r}")
    return cleaned


def _should_skip_temp_or_os_junk(rel: Path) -> bool:
    for part in rel.parts:
        if part in {"__MACOSX", ".DS_Store", "Thumbs.db"}:
            return True
        if part.startswith(".") and part.endswith(".tmp"):
            return True
    return False


def _should_include_file(rel: Path, mode: ArchiveMode) -> bool:
    """Return True if a project-relative file belongs in the archive for `mode`."""
    if _should_skip_temp_or_os_junk(rel):
        return False
    parts = rel.parts
    if not parts:
        return False
    top = parts[0]

    if mode == "full":
        return True

    if mode == "working":
        return top not in {"previews", "exports"}

    # mode == "lite": metadata + untouched raw + custom samples + cache JSON/PNG (no heavy WAVs)
    if top in {"decoded", "previews", "exports"}:
        return False
    if top == "cache":
        # Keep audit.json, spectrogram.png, analysis/*.json; drop apollo.wav and stems/*.wav
        if "stems" in parts[1:]:
            return False
        if rel.name == "apollo.wav":
            return False
        if rel.suffix.lower() in {".wav", ".flac", ".aiff", ".aif"}:
            return False
    return True


def collect_project_files(project_root: Path, mode: ArchiveMode = "lite") -> list[tuple[Path, Path]]:
    """Return sorted list of (absolute_path, relative_path) files to include in an archive."""
    root = project_root.resolve()
    items: list[tuple[Path, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if _should_include_file(rel, mode):
            items.append((path, rel))
    items.sort(key=lambda pair: pair[1].as_posix())
    return items


def estimate_archive_sizes(project_root: Path, project_name: str) -> ArchiveEstimate:
    """Calculate file counts and total uncompressed bytes for lite/working/full modes."""
    root = project_root.resolve()
    all_files: list[tuple[Path, Path, int]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if _should_skip_temp_or_os_junk(rel):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        all_files.append((path, rel, size))

    modes: dict[ArchiveMode, dict[str, int]] = {}
    for mode in ("lite", "working", "full"):
        count = 0
        total = 0
        for _path, rel, size in all_files:
            if _should_include_file(rel, mode):
                count += 1
                total += size
        modes[mode] = {"file_count": count, "total_bytes": total}

    return ArchiveEstimate(project_name=project_name, modes=modes)


def _compression_for(rel: Path) -> int:
    if rel.suffix.lower() in _STORED_EXTENSIONS:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def export_project_archive(
    project_root: Path,
    output_zip_path: Path,
    *,
    mode: ArchiveMode = "lite",
    project_name: str | None = None,
    progress_callback: Callable[[int, int, int, int, str], None] | None = None,
) -> ArchiveManifest:
    """Pack a dijay project directory into a portable `.zip` archive.

    All files are stored under `<project_name>/...` with a root-level `dijay_archive.json`
    manifest. Writes atomically via a same-directory temp file.
    """
    root = project_root.resolve()
    project_json = root / "project.json"
    if not project_json.is_file():
        raise ArchiveError(f"Missing project.json in {root}")

    state = load_project(project_json)
    slug = _validate_slug(project_name or state.project_name or root.name)
    files = collect_project_files(root, mode=mode)
    file_sizes = [abs_path.stat().st_size for abs_path, _rel in files]
    total_bytes = sum(file_sizes)
    total_files = len(files)

    manifest = ArchiveManifest(
        project_name=slug,
        mode=mode,
        file_count=total_files,
        total_bytes=total_bytes,
    )

    output_zip_path = output_zip_path.resolve()
    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_zip_path.parent),
        prefix=f".{output_zip_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    done_bytes = 0
    last_emit_ts = 0.0
    chunk_size = 4 * 1024 * 1024  # 4 MiB chunks for smooth progress on large WAVs

    def _emit(done_files_count: int, cur_rel: str, *, force: bool = False) -> None:
        if progress_callback is None:
            return
        nonlocal last_emit_ts
        now = time.monotonic()
        if force or (now - last_emit_ts) >= 0.12:
            last_emit_ts = now
            progress_callback(done_files_count, total_files, done_bytes, total_bytes, cur_rel)

    try:
        with zipfile.ZipFile(tmp_path, mode="w", allowZip64=True) as zf:
            zf.writestr(
                ARCHIVE_MANIFEST_NAME,
                manifest.model_dump_json(indent=2) + "\n",
                compress_type=zipfile.ZIP_DEFLATED,
            )
            _emit(0, ARCHIVE_MANIFEST_NAME, force=True)
            for idx, (abs_path, rel) in enumerate(files):
                rel_posix = rel.as_posix()
                arcname = f"{slug}/{rel_posix}"
                comp = _compression_for(rel)
                stat = abs_path.stat()
                zinfo = zipfile.ZipInfo.from_file(abs_path, arcname=arcname)
                zinfo.compress_type = comp
                zinfo.file_size = stat.st_size
                with abs_path.open("rb") as src, zf.open(zinfo, mode="w", force_zip64=True) as dst:
                    while True:
                        buf = src.read(chunk_size)
                        if not buf:
                            break
                        dst.write(buf)
                        done_bytes += len(buf)
                        _emit(idx, rel_posix)
                _emit(idx + 1, rel_posix, force=(idx + 1 == total_files))
        os.replace(tmp_path, output_zip_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return manifest


def _is_symlink_info(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & _UNIX_FILE_TYPE_MASK
    return mode == _UNIX_SYMLINK_MODE


def _normalize_zip_entry(raw_name: str) -> Path:
    if not raw_name or "\\" in raw_name or "\x00" in raw_name:
        raise ArchiveError(f"Unsafe archive entry path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise ArchiveError(f"Absolute archive entry path forbidden: {raw_name!r}")
    rel = Path(raw_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ArchiveError(f"Path traversal in archive entry forbidden: {raw_name!r}")
    return rel


def _rewrite_project_path(
    value: str | None,
    *,
    old_slug: str | None,
    new_slug: str,
    new_root: Path,
    projects_dir_name: str = "projects",
) -> str | None:
    """Rewrite relative/absolute references pointing into the old project folder."""
    if not value:
        return value
    norm = value.replace("\\", "/")
    # Already project-relative (e.g., "raw/foo.webm", "decoded/foo.wav", "cache/...")
    if not norm.startswith("/") and not norm.startswith(f"{projects_dir_name}/"):
        if old_slug and norm.startswith(f"{old_slug}/"):
            sub = norm[len(old_slug) + 1 :]
            return f"{projects_dir_name}/{new_slug}/{sub}"
        return value

    # Pattern: projects/<old_slug>/<subpath>
    if norm.startswith(f"{projects_dir_name}/"):
        rest = norm[len(projects_dir_name) + 1 :]
        parts = rest.split("/", 1)
        if len(parts) == 2 and (old_slug is None or parts[0] == old_slug):
            return f"{projects_dir_name}/{new_slug}/{parts[1]}"
        return value

    # Absolute path containing /<old_slug>/<known_sub>/...
    if old_slug:
        marker = f"/{old_slug}/"
        idx = norm.rfind(marker)
        if idx != -1:
            sub = norm[idx + len(marker) :]
            candidate = new_root / sub
            if candidate.exists() or sub.startswith(
                ("raw/", "decoded/", "cache/", "samples/", "previews/", "exports/", "mix_plan.json")
            ):
                return str(candidate)
    return value


def _rewrite_imported_metadata(
    paths: ProjectPaths,
    *,
    old_slug: str | None,
    new_slug: str,
    projects_dir: Path,
) -> None:
    """Update project_name and internal path pointers after extraction."""
    state: ProjectState = load_project(paths.project_json)
    effective_old_slug = old_slug or state.project_name
    state.project_name = new_slug
    dir_name = projects_dir.name or "projects"

    if state.mix_plan_path:
        state.mix_plan_path = _rewrite_project_path(
            state.mix_plan_path,
            old_slug=effective_old_slug,
            new_slug=new_slug,
            new_root=paths.root,
            projects_dir_name=dir_name,
        )

    if state.last_export is not None:
        exp = state.last_export
        exp.project_name = new_slug
        for attr in (
            "pa_wav_path",
            "archive_flac_path",
            "mp3_320_path",
            "cue_path",
            "tracklist_path",
            "ab_pre_master_path",
            "ab_post_master_path",
        ):
            val = getattr(exp, attr)
            if val is not None:
                setattr(
                    exp,
                    attr,
                    _rewrite_project_path(
                        val,
                        old_slug=effective_old_slug,
                        new_slug=new_slug,
                        new_root=paths.root,
                        projects_dir_name=dir_name,
                    ),
                )

    for rec in state.tracks.values():
        rec.meta.raw_path = (
            _rewrite_project_path(
                rec.meta.raw_path,
                old_slug=effective_old_slug,
                new_slug=new_slug,
                new_root=paths.root,
                projects_dir_name=dir_name,
            )
            or rec.meta.raw_path
        )
        if rec.audit is not None:
            rec.audit.raw_path = (
                _rewrite_project_path(
                    rec.audit.raw_path,
                    old_slug=effective_old_slug,
                    new_slug=new_slug,
                    new_root=paths.root,
                    projects_dir_name=dir_name,
                )
                or rec.audit.raw_path
            )
            rec.audit.decoded_path = _rewrite_project_path(
                rec.audit.decoded_path,
                old_slug=effective_old_slug,
                new_slug=new_slug,
                new_root=paths.root,
                projects_dir_name=dir_name,
            )
            rec.audit.spectrogram_path = (
                _rewrite_project_path(
                    rec.audit.spectrogram_path,
                    old_slug=effective_old_slug,
                    new_slug=new_slug,
                    new_root=paths.root,
                    projects_dir_name=dir_name,
                )
                or rec.audit.spectrogram_path
            )

    save_project(paths.project_json, state)

    if paths.mix_plan_json.is_file():
        try:
            plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
            plan.project_name = new_slug
            atomic_write_json(paths.mix_plan_json, plan)
        except Exception:
            pass


def _find_unique_slug(projects_dir: Path, base_slug: str) -> str:
    candidate = base_slug
    counter = 2
    while (projects_dir / candidate).exists():
        candidate = f"{base_slug}_{counter}"
        counter += 1
    return candidate


def import_project_archive(
    archive_path: Path,
    projects_dir: Path,
    *,
    target_project_name: str | None = None,
    overwrite: bool = False,
    auto_rename: bool = False,
) -> ArchiveImportResult:
    """Safely inspect and extract a dijay project `.zip` archive into `projects_dir`.

    Supports both:
      - Standard dijay archives (`dijay_archive.json` + `<slug>/project.json`)
      - Manually zipped project folders (`<folder>/project.json` or root-level `project.json`)
    """
    archive_path = archive_path.resolve()
    if not archive_path.is_file():
        raise ArchiveError(f"Archive not found: {archive_path}")

    if not zipfile.is_zipfile(archive_path):
        raise ArchiveError("File is not a valid ZIP archive.")

    projects_dir = projects_dir.resolve()
    projects_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise ArchiveError(f"Archive has too many entries ({len(infos)} > {MAX_ARCHIVE_ENTRIES}).")

        total_uncompressed = 0
        manifest: ArchiveManifest | None = None
        project_json_entries: list[Path] = []
        valid_entries: list[tuple[zipfile.ZipInfo, Path]] = []

        for info in infos:
            if info.is_dir():
                continue
            if _is_symlink_info(info):
                raise ArchiveError(f"Archive contains forbidden symlink entry: {info.filename!r}")
            rel = _normalize_zip_entry(info.filename)
            if _should_skip_temp_or_os_junk(rel):
                continue
            total_uncompressed += max(0, info.file_size)
            if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ArchiveError("Archive exceeds maximum allowed uncompressed size.")
            if rel.as_posix() == ARCHIVE_MANIFEST_NAME:
                raw_manifest = zf.read(info).decode("utf-8")
                try:
                    data = json.loads(raw_manifest)
                    manifest = ArchiveManifest.model_validate(data)
                except Exception as exc:
                    raise ArchiveError(f"Invalid {ARCHIVE_MANIFEST_NAME}: {exc}") from exc
                continue
            if rel.name == "project.json" and len(rel.parts) <= 2:
                project_json_entries.append(rel)
            valid_entries.append((info, rel))

        if not project_json_entries:
            raise ArchiveError("Invalid dijay project archive: missing project.json.")

        # Prefer root-level project.json if present; otherwise single top-level folder
        root_pj = next((p for p in project_json_entries if len(p.parts) == 1), None)
        if root_pj is not None:
            strip_prefix: str | None = None
            source_slug = manifest.project_name if manifest else archive_path.stem.replace(".dijay", "")
        else:
            top_dirs = {p.parts[0] for p in project_json_entries}
            if len(top_dirs) != 1:
                raise ArchiveError(
                    f"Archive contains multiple project folders: {sorted(top_dirs)}"
                )
            strip_prefix = next(iter(top_dirs))
            source_slug = manifest.project_name if manifest else strip_prefix

        try:
            clean_source_slug = _validate_slug(source_slug)
        except ArchiveError:
            clean_source_slug = "imported_project"

        if target_project_name is not None and target_project_name.strip():
            dest_slug = _validate_slug(target_project_name)
        else:
            dest_slug = clean_source_slug

        dest_root = (projects_dir / dest_slug).resolve()
        if not dest_root.is_relative_to(projects_dir) or dest_root == projects_dir:
            raise ArchiveError("Forbidden destination project path.")

        overwrote = False
        if dest_root.exists():
            if auto_rename and target_project_name is None:
                dest_slug = _find_unique_slug(projects_dir, dest_slug)
                dest_root = (projects_dir / dest_slug).resolve()
            elif overwrite:
                overwrote = True
            else:
                raise ArchiveConflictError(
                    f"Project '{dest_slug}' already exists. Pass overwrite=True or choose a new name."
                )

        # Extract into a staging directory inside projects_dir so failures never leave partial data
        staging_dir = Path(tempfile.mkdtemp(dir=str(projects_dir), prefix=".dijay_import_"))
        files_extracted = 0
        extracted_bytes = 0
        try:
            for info, rel in valid_entries:
                if strip_prefix is not None:
                    if not rel.parts or rel.parts[0] != strip_prefix:
                        continue
                    sub_parts = rel.parts[1:]
                    if not sub_parts:
                        continue
                    target_rel = Path(*sub_parts)
                else:
                    target_rel = rel

                out_path = (staging_dir / target_rel).resolve()
                if not out_path.is_relative_to(staging_dir):
                    raise ArchiveError(f"Zip-Slip attempt blocked: {info.filename!r}")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, mode="r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                files_extracted += 1
                extracted_bytes += out_path.stat().st_size

            staging_paths = ProjectPaths(root=staging_dir)
            if not staging_paths.project_json.is_file():
                raise ArchiveError("Extracted archive is missing project.json.")

            # Ensure valid JSON before moving into place
            load_project(staging_paths.project_json)
            staging_paths.ensure_dirs()

            if overwrote and dest_root.exists():
                shutil.rmtree(dest_root)
            os.replace(staging_dir, dest_root)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    final_paths = ProjectPaths(root=dest_root)
    _rewrite_imported_metadata(
        final_paths,
        old_slug=strip_prefix or clean_source_slug,
        new_slug=dest_slug,
        projects_dir=projects_dir,
    )

    return ArchiveImportResult(
        project_name=dest_slug,
        source_project_name=manifest.project_name if manifest else strip_prefix,
        mode=manifest.mode if manifest else "unknown",
        files_extracted=files_extracted,
        total_bytes=extracted_bytes,
        overwrote=overwrote,
        root=str(dest_root),
    )


def format_bytes(num_bytes: int) -> str:
    """Human-readable byte size helper for CLI/logging."""
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"
