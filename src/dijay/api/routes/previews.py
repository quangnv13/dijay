"""Transition preview rendering, HTTP 206/416 WAV streaming, QC, and plot routes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dijay.api.deps import resolve_project, resolve_safe_child, validate_safe_segment
from dijay.api.streaming import stream_file_with_range
from dijay.mixer.engine import render_transition_preview
from dijay.mixer.qc import run_qc_for_project
from dijay.models import MixPlan, PreviewMetadata, TransitionQCResult

router = APIRouter(prefix="/api/projects/{project_name}/previews", tags=["previews"])

_STEM_RE = re.compile(r"^noi_(\d{2})_(\d{2})$")


class RenderPreviewRequest(BaseModel):
    index: int | None = None
    all_transitions: bool = True
    run_qc: bool = True


def _resolve_preview_filename(preview_id: str, suffix: str) -> str:
    safe_id = validate_safe_segment(preview_id, label="preview_id")
    if safe_id.isdigit():
        idx = int(safe_id)
        if idx < 0:
            raise HTTPException(status_code=404, detail=f"Invalid preview index: {idx}")
        stem = f"noi_{idx + 1:02d}_{idx + 2:02d}"
        if suffix == "wav":
            return f"{stem}.wav"
        if suffix == "plot":
            return f"{stem}_plot.png"
    if suffix == "wav":
        return safe_id if safe_id.endswith(".wav") else f"{safe_id}.wav"
    if safe_id.endswith("_plot.png"):
        return safe_id
    if safe_id.endswith(".wav"):
        return f"{safe_id[:-4]}_plot.png"
    return f"{safe_id}_plot.png"


@router.get("")
def list_previews(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, _state = resolve_project(request, project_name)
    items: list[dict[str, Any]] = []
    if paths.previews_dir.is_dir():
        for wav_path in sorted(paths.previews_dir.glob("noi_*.wav")):
            stem = wav_path.stem
            meta_path = paths.previews_dir / f"{stem}.json"
            qc_path = paths.previews_dir / f"{stem}_qc.json"
            plot_path = paths.previews_dir / f"{stem}_plot.png"

            idx_guess = 0
            m = _STEM_RE.match(stem)
            if m:
                idx_guess = max(0, int(m.group(1)) - 1)

            meta_dict: dict[str, Any] | None = None
            if meta_path.is_file():
                try:
                    meta_obj = PreviewMetadata.model_validate_json(
                        meta_path.read_text(encoding="utf-8")
                    )
                    meta_dict = meta_obj.model_dump(mode="json")
                    idx_guess = meta_obj.index
                except Exception:
                    meta_dict = None

            qc_dict: dict[str, Any] | None = None
            if qc_path.is_file():
                try:
                    qc_obj = TransitionQCResult.model_validate_json(
                        qc_path.read_text(encoding="utf-8")
                    )
                    qc_dict = qc_obj.model_dump(mode="json")
                except Exception:
                    qc_dict = None

            items.append(
                {
                    "index": idx_guess,
                    "stem": stem,
                    "filename": wav_path.name,
                    "size_bytes": wav_path.stat().st_size,
                    "meta": meta_dict,
                    "qc": qc_dict,
                    "has_plot": plot_path.is_file(),
                    "audio_url": f"/api/projects/{project_name}/previews/{wav_path.name}/audio",
                    "plot_url": (
                        f"/api/projects/{project_name}/previews/{wav_path.name}/plot"
                        if plot_path.is_file()
                        else None
                    ),
                }
            )
    return {
        "project_name": project_name,
        "previews": items,
    }


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def trigger_render_previews(
    request: Request,
    project_name: str,
    body: RenderPreviewRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    if not paths.mix_plan_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"mix_plan.json not found for project '{project_name}'",
        )
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    if not plan.transitions:
        raise HTTPException(
            status_code=400,
            detail=f"Project '{project_name}' has no transitions to preview",
        )

    if body.index is not None:
        if body.index < 0 or body.index >= len(plan.transitions):
            raise HTTPException(
                status_code=404,
                detail=f"Transition index {body.index} out of range (0..{len(plan.transitions) - 1})",
            )
        indices = [body.index]
    elif body.all_transitions:
        indices = list(range(len(plan.transitions)))
    else:
        indices = [0]

    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        rendered: list[dict[str, Any]] = []
        total = len(indices)
        for pos, idx in enumerate(indices):
            pct = 10.0 + (pos / max(1, total)) * 85.0
            emit(
                pct,
                "preview",
                f"Rendering transition {idx + 1} ({pos + 1}/{total})...",
            )
            meta, qc_res = render_transition_preview(
                paths,
                plan,
                idx,
                state=state,
                settings=cfg,
                run_qc=body.run_qc,
            )
            rendered.append(
                {
                    **meta.model_dump(mode="json"),
                    "qc": qc_res.model_dump(mode="json") if qc_res is not None else None,
                }
            )
        return {"project_name": state.project_name, "previews": rendered}

    job = job_manager.submit(state.project_name, "preview", _run)
    return job.to_summary()


@router.get("/{preview_id}/audio")
def stream_preview_audio(
    request: Request,
    project_name: str,
    preview_id: str,
) -> Response:
    _cfg, paths, _state = resolve_project(request, project_name)
    filename = _resolve_preview_filename(preview_id, "wav")
    target = resolve_safe_child(paths.previews_dir, filename, label="preview_id")
    return stream_file_with_range(request, target, media_type="audio/wav")


@router.get("/{preview_id}/plot")
def get_preview_plot(
    request: Request,
    project_name: str,
    preview_id: str,
) -> FileResponse:
    _cfg, paths, _state = resolve_project(request, project_name)
    filename = _resolve_preview_filename(preview_id, "plot")
    target = resolve_safe_child(paths.previews_dir, filename, label="preview_id")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"QC plot '{filename}' not found")
    return FileResponse(path=target, media_type="image/png")


@router.post("/{index}/qc")
def run_preview_qc(
    request: Request,
    project_name: str,
    index: int,
) -> dict[str, Any]:
    cfg, paths, _state = resolve_project(request, project_name)
    if not paths.mix_plan_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"mix_plan.json not found for project '{project_name}'",
        )
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    if index < 0 or index >= len(plan.transitions):
        raise HTTPException(
            status_code=404,
            detail=f"Transition index {index} out of range (0..{max(0, len(plan.transitions) - 1)})",
        )
    results = run_qc_for_project(paths, index=index, settings=cfg)
    return results[0].model_dump(mode="json")
