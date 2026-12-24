"""Stage 2 (Apollo + Stems) & Stage 3 (Analysis) background job routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import AliasChoices, BaseModel, Field

from dijay.ai.apollo import detect_local_device
from dijay.ai.remote_gpu import (
    check_vast_availability,
    parse_ssh_command,
    run_enhance_pipeline,
    run_upscale_pipeline,
)
from dijay.analysis.dossier import analyze_project
from dijay.api.deps import get_api_settings, resolve_project

router = APIRouter(tags=["jobs"])


class VastCheckRequest(BaseModel):
    ssh_command: str | None = None
    vast_host: str | None = None
    vast_port: int | None = None
    vast_user: str | None = None
    vast_key: str | None = None
    probe_ssh: bool = True


class UpscaleJobRequest(BaseModel):
    mode: Literal["auto", "vast_ssh", "local", "local_cpu"] = "auto"
    local_device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    fallback_to_local: bool = True
    force_apollo: bool = False
    force: bool = False
    track_ids: list[str] | None = None
    ssh_command: str | None = None
    vast_host: str | None = None
    vast_port: int | None = None
    vast_user: str | None = None
    vast_key: str | None = None


class EnhanceJobRequest(BaseModel):
    mode: Literal["vast_ssh", "local", "local_cpu"] = "local"
    preset: Literal["pro_hybrid", "fast_demucs"] = "pro_hybrid"
    force_apollo: bool = False
    fallback_to_local: bool = False
    ssh_command: str | None = None
    vast_host: str | None = None
    vast_port: int | None = None
    vast_user: str | None = None
    vast_key: str | None = None
    run_analysis: bool = Field(
        default=True,
        validation_alias=AliasChoices("run_analysis", "run_analyze"),
    )
    bpm_min: float = 124.0
    bpm_max: float = 150.0
    force_analysis: bool = False


class AnalyzeJobRequest(BaseModel):
    mode: Literal["local_cpu", "local", "vast_ssh"] = "local_cpu"
    preset: Literal["pro_hybrid", "fast_demucs"] = "pro_hybrid"
    bpm_min: float = 124.0
    bpm_max: float = 150.0
    force: bool = False


def _resolve_ssh_fields(
    ssh_command: str | None,
    vast_host: str | None,
    vast_port: int | None,
    vast_user: str | None,
    vast_key: str | None,
) -> tuple[str | None, int | None, str | None, Path | None]:
    """Resolve SSH host/port/user/key from an explicit ssh_command or legacy fields."""
    if ssh_command and ssh_command.strip():
        parsed = parse_ssh_command(ssh_command)
        return parsed.host, parsed.port, parsed.user, parsed.key_path
    key_path = Path(vast_key).expanduser() if vast_key else None
    return vast_host, vast_port, vast_user, key_path


@router.post("/api/vast/check")
def check_vast_server(request: Request, body: VastCheckRequest) -> dict[str, Any]:
    """Check external GPU SSH server/key availability and report detected Local GPU/CPU fallback."""
    cfg = get_api_settings(request)
    local_dev, local_label = detect_local_device()
    try:
        eff_host, eff_port, eff_user, key_path = _resolve_ssh_fields(
            body.ssh_command,
            body.vast_host,
            body.vast_port,
            body.vast_user,
            body.vast_key,
        )
    except ValueError as exc:
        return {
            "available": False,
            "host": None,
            "port": cfg.vast_port,
            "user": cfg.vast_user,
            "key_path": None,
            "key_exists": False,
            "reason": str(exc),
            "local_device": local_dev,
            "local_device_label": local_label,
        }

    vast_status = check_vast_availability(
        vast_host=eff_host,
        vast_port=eff_port,
        vast_user=eff_user,
        vast_key=key_path,
        settings=cfg,
        probe_ssh=body.probe_ssh,
    )
    return {
        **vast_status.to_dict(),
        "local_device": local_dev,
        "local_device_label": local_label,
    }


@router.post(
    "/api/projects/{project_name}/jobs/upscale",
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_upscale_job(
    request: Request,
    project_name: str,
    body: UpscaleJobRequest,
) -> dict[str, Any]:
    cfg, _paths, state = resolve_project(request, project_name)
    eligible = [
        rec
        for rec in state.tracks.values()
        if not rec.excluded and rec.audit is not None and rec.audit.decoded_path is not None
    ]
    if not eligible:
        raise HTTPException(
            status_code=400,
            detail=f"No decoded tracks available in project '{project_name}'. Add/audit/decode tracks first.",
        )

    try:
        parsed_host, parsed_port, parsed_user, key_path = _resolve_ssh_fields(
            body.ssh_command,
            body.vast_host,
            body.vast_port,
            body.vast_user,
            body.vast_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    eff_host = parsed_host or cfg.vast_host
    if body.mode == "vast_ssh" and not body.fallback_to_local and not eff_host:
        raise HTTPException(
            status_code=422,
            detail="ssh_command or vast_host is required when mode='vast_ssh' and fallback_to_local=False",
        )

    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        emit(
            10.0,
            "upscale",
            f"Checking track quality & starting Apollo AI upscale ({body.mode})...",
        )

        def _log(msg: str) -> None:
            emit(50.0, "upscale", msg)

        summary = run_upscale_pipeline(
            project=state.project_name,
            track_ids=body.track_ids,
            mode=body.mode,
            force_apollo=body.force_apollo,
            force=body.force,
            fallback_to_local=body.fallback_to_local,
            local_device=body.local_device,
            vast_host=eff_host,
            vast_port=parsed_port,
            vast_user=parsed_user,
            vast_key=key_path,
            settings=cfg,
            log_fn=_log,
        )
        emit(
            100.0,
            "upscale",
            f"AI upscale complete ({summary.device_label}): "
            f"{len(summary.upscaled_tracks)} upscaled, "
            f"{len(summary.skipped_lossless_tracks)} lossless skipped.",
        )
        return summary.to_dict()

    job = job_manager.submit(state.project_name, "upscale", _run)
    return job.to_summary()


@router.post(
    "/api/projects/{project_name}/jobs/enhance",
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_enhance_job(
    request: Request,
    project_name: str,
    body: EnhanceJobRequest,
) -> dict[str, Any]:
    cfg, _paths, state = resolve_project(request, project_name)
    eligible = [
        rec
        for rec in state.tracks.values()
        if not rec.excluded and rec.audit is not None and rec.audit.decoded_path is not None
    ]
    if not eligible:
        raise HTTPException(
            status_code=400,
            detail=f"No decoded tracks available in project '{project_name}'. Add/audit/decode tracks first.",
        )

    try:
        parsed_host, parsed_port, parsed_user, key_path = _resolve_ssh_fields(
            body.ssh_command,
            body.vast_host,
            body.vast_port,
            body.vast_user,
            body.vast_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    eff_host = parsed_host or cfg.vast_host
    if body.mode == "vast_ssh" and not body.fallback_to_local and not eff_host:
        raise HTTPException(
            status_code=422,
            detail="ssh_command or vast_host is required when mode='vast_ssh'",
        )

    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        emit(
            15.0,
            "enhance",
            f"Running Stage 2 AI ({body.mode}, preset={body.preset}) for {len(eligible)} track(s)...",
        )
        updated_state = run_enhance_pipeline(
            project=state.project_name,
            mode=body.mode,
            preset=body.preset,
            force_apollo=body.force_apollo,
            vast_host=eff_host,
            vast_port=parsed_port,
            vast_user=parsed_user,
            vast_key=key_path,
            settings=cfg,
            fallback_to_local=body.fallback_to_local,
        )
        analyzed_ids: list[str] = []
        if body.run_analysis:
            emit(
                65.0,
                "analyze",
                "Running Stage 3 analysis (Harmony, Vocal Map, Dossier)...",
            )
            dossiers = analyze_project(
                project=state.project_name,
                mode=body.mode,
                preset=body.preset,
                bpm_min=body.bpm_min,
                bpm_max=body.bpm_max,
                force=body.force_analysis,
                settings=cfg,
            )
            analyzed_ids = list(dossiers.keys())
        return {
            "project_name": updated_state.project_name,
            "enhanced_tracks": [tid for tid, r in updated_state.tracks.items() if not r.excluded],
            "analyzed_tracks": analyzed_ids,
        }

    job = job_manager.submit(state.project_name, "enhance", _run)
    return job.to_summary()


@router.post(
    "/api/projects/{project_name}/jobs/analyze",
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_analyze_job(
    request: Request,
    project_name: str,
    body: AnalyzeJobRequest,
) -> dict[str, Any]:
    cfg, _paths, state = resolve_project(request, project_name)
    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        emit(20.0, "analyze", f"Analyzing tracks in '{state.project_name}'...")
        dossiers = analyze_project(
            project=state.project_name,
            mode=body.mode,
            preset=body.preset,
            bpm_min=body.bpm_min,
            bpm_max=body.bpm_max,
            force=body.force,
            settings=cfg,
        )
        return {
            "project_name": state.project_name,
            "analyzed_tracks": list(dossiers.keys()),
        }

    job = job_manager.submit(state.project_name, "analyze", _run)
    return job.to_summary()


@router.get("/api/projects/{project_name}/jobs")
def list_project_jobs(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, _paths, state = resolve_project(request, project_name)
    job_manager = request.app.state.job_manager
    return {
        "project_name": state.project_name,
        "jobs": job_manager.list_for_project(state.project_name),
    }


@router.get("/api/jobs/{job_id}")
def get_job_status(request: Request, job_id: str) -> dict[str, Any]:
    job_manager = request.app.state.job_manager
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job.to_detail()
