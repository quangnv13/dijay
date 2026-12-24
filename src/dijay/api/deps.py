"""Shared FastAPI dependencies, path-traversal guards, and project context helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.mixer.stretch import STEM_NAMES
from dijay.models import (
    MixPlan,
    ProjectState,
    TrackDossier,
    load_project,
)


def get_api_settings(request: Request) -> DijaySettings:
    """Return fresh settings, honoring app.state.projects_dir override when set."""
    cfg = get_settings()
    override = getattr(request.app.state, "projects_dir", None)
    if override is not None:
        cfg.projects_dir = Path(override)
    return cfg


def validate_safe_segment(value: str, label: str = "identifier") -> str:
    """Reject empty strings, path separators, null bytes, or parent traversal segments."""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or ".." in value
        or Path(value).is_absolute()
    ):
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return value


def resolve_safe_child(base_dir: Path, filename: str, label: str = "filename") -> Path:
    """Resolve a single child filename strictly inside base_dir."""
    validate_safe_segment(filename, label=label)
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise HTTPException(status_code=403, detail=f"Forbidden path traversal in {label}")
    return target


def resolve_project(
    request: Request,
    project_name: str,
) -> tuple[DijaySettings, ProjectPaths, ProjectState]:
    """Validate project_name safely and load its ProjectState (404 if missing)."""
    cfg = get_api_settings(request)
    validate_safe_segment(project_name, label="project_name")
    base_resolved = cfg.projects_dir.resolve()
    proj_root = (base_resolved / project_name).resolve()
    if not proj_root.is_relative_to(base_resolved) or proj_root == base_resolved:
        raise HTTPException(status_code=403, detail="Forbidden project path")
    paths = ProjectPaths(root=proj_root)
    if not paths.project_json.is_file():
        raise HTTPException(status_code=404, detail=f"Project '{project_name}' not found")
    state = load_project(paths.project_json)
    return cfg, paths, state


def load_all_dossiers_and_structures(
    paths: ProjectPaths,
    state: ProjectState,
) -> tuple[dict[str, TrackDossier], dict[str, dict[str, Any]]]:
    """Load all available TrackDossier and structure.json documents for a project."""
    dossiers: dict[str, TrackDossier] = {}
    structures: dict[str, dict[str, Any]] = {}
    for tid, rec in state.tracks.items():
        sha = rec.analysis_sha256 or rec.meta.sha256
        dp = paths.analysis_json_for(sha, "dossier")
        if dp.is_file():
            dossiers[tid] = TrackDossier.model_validate_json(dp.read_text(encoding="utf-8"))
        sp = paths.analysis_json_for(sha, "structure")
        if sp.is_file():
            structures[tid] = json.loads(sp.read_text(encoding="utf-8"))
    return dossiers, structures


def needs_full_render(paths: ProjectPaths, state: ProjectState) -> bool:
    """Return True if mix_unmastered_f32.wav or mix_timeline.json is missing or stale."""
    unm_wav = paths.exports_dir / "mix_unmastered_f32.wav"
    timeline_json = paths.exports_dir / "mix_timeline.json"
    if not paths.mix_plan_json.is_file():
        return False
    if not unm_wav.is_file() or not timeline_json.is_file():
        return True

    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    dep_mtimes: list[int] = [
        paths.mix_plan_json.stat().st_mtime_ns,
        paths.project_json.stat().st_mtime_ns if paths.project_json.is_file() else 0,
    ]
    for tid in plan.track_order:
        rec = state.tracks.get(tid)
        if rec is None:
            continue
        sha = rec.analysis_sha256 or rec.meta.sha256
        candidates = [
            paths.decoded_wav_for(tid),
            paths.apollo_wav_for(sha),
            paths.analysis_json_for(sha, "analysis"),
            paths.analysis_json_for(sha, "structure"),
            *[paths.stem_wav_for(sha, sname) for sname in STEM_NAMES],
        ]
        for p in candidates:
            if p.is_file():
                dep_mtimes.append(p.stat().st_mtime_ns)

    if paths.samples_dir.is_dir():
        for sample_wav in [
            p for p in paths.samples_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"
        ]:
            dep_mtimes.append(sample_wav.stat().st_mtime_ns)

    return unm_wav.stat().st_mtime_ns < max(dep_mtimes)
