"""MixPlan, R3 outlier report, transition edit, and pair compatibility routes."""

from __future__ import annotations

from collections.abc import Callable
import inspect
import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from dijay.api.deps import (
    load_all_dossiers_and_structures,
    resolve_project,
    validate_safe_segment,
)
from dijay.mixer.sampler import validate_sample_wav_path
from dijay.models import (
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    MasteringProfile,
    MixPlan,
    PlannerMode,
    PlanSource,
    SamplerEventSpec,
    TrackBEntryMode,
    TransitionSpec,
    TransitionSuggestion,
    atomic_write_json,
    save_project,
    utc_now,
)
from dijay.planner.cue_selector import (
    build_transition_suggestions,
    check_pair_compatibility,
    compute_bpm_stretch_pct,
    select_transition_spec,
)
from dijay.planner.sequencer import (
    _total_bars_from_structure,
    build_mix_plan,
    compute_next_min_cue_out_bar,
    validate_mix_plan,
)

def _reject_bool_crossfader_beats(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError(
            f"crossfader_beats must be a finite number in (0, 64], got boolean {value!r}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"crossfader_beats must be finite and in (0, 64], got {value!r}"
        )
    return value


def _contains_nonfinite_float(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_contains_nonfinite_float(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nonfinite_float(v) for v in value)
    return False


def _sanitize_nonfinite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_nonfinite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_nonfinite(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_nonfinite(v) for v in value)
    return value


class _PlanRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Any]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                if _contains_nonfinite_float(exc.errors()):
                    return JSONResponse(
                        status_code=422,
                        content={"detail": jsonable_encoder(_sanitize_nonfinite(exc.errors()))},
                    )
                raise

        return handler


router = APIRouter(
    prefix="/api/projects/{project_name}",
    tags=["plan"],
    route_class=_PlanRoute,
)


class GeneratePlanRequest(BaseModel):
    mode: Literal["peak_party", "harmonic_smooth"] = "peak_party"
    exclude_outliers: bool = True
    mastering_profile: Literal["pa_club", "youtube"] = "pa_club"


class CheckPairRequest(BaseModel):
    track_a_id: str
    track_b_id: str


class ReorderPlanRequest(BaseModel):
    track_order: list[str] = Field(..., min_length=1)
    mode: Literal["peak_party", "harmonic_smooth"] | None = None
    mastering_profile: Literal["pa_club", "youtube"] | None = None


class TransitionPatchRequest(BaseModel):
    base_transition: str | None = None
    fx_overlays: list[str | dict[str, Any]] | None = None
    sampler_events: list[SamplerEventSpec] | None = None
    cue_out_bar: int | None = None
    cue_in_bar: int | None = None
    cue_out_shift_bars: int | None = None
    cue_in_shift_bars: int | None = None
    transition_bars: int | None = None
    target_bpm: float | None = None
    bpm_stretch_a_pct: float | None = None
    bpm_stretch_b_pct: float | None = None
    track_b_entry_mode: TrackBEntryMode | None = None
    crossfader_curve: CrossfaderCurve | None = None
    crossfader_speed: CrossfaderSpeed | None = None
    crossfader_beats: Annotated[
        float | None,
        BeforeValidator(_reject_bool_crossfader_beats),
    ] = Field(default=None, gt=0.0, le=64.0, allow_inf_nan=False)
    notes: str | None = None
    suggestions: list[dict[str, Any]] | None = None
    director_source: Literal["auto_script", "agent_director", "user_manual"] | None = None


class _StrictTransitionSuggestion(TransitionSuggestion):
    crossfader_beats: Annotated[
        float | None,
        BeforeValidator(_reject_bool_crossfader_beats),
    ] = Field(default=None, gt=0.0, le=64.0, allow_inf_nan=False)


class _StrictTransitionSpec(TransitionSpec):
    crossfader_beats: Annotated[
        float | None,
        BeforeValidator(_reject_bool_crossfader_beats),
    ] = Field(default=None, gt=0.0, le=64.0, allow_inf_nan=False)
    suggestions: list[_StrictTransitionSuggestion] = Field(default_factory=list)


class MixPlanPutRequest(MixPlan):
    transitions: list[_StrictTransitionSpec] = Field(default_factory=list)


class SamplerEventsPutRequest(BaseModel):
    sampler_events: list[SamplerEventSpec] = Field(default_factory=list, max_length=64)


def _validate_plan_for_api(
    plan: MixPlan,
    *,
    dossiers: dict[str, Any],
    cfg: Any,
    structures: dict[str, Any],
    project_root: Path,
) -> MixPlan:
    try:
        sig = inspect.signature(validate_mix_plan)
        if "project_root" in sig.parameters:
            validate_mix_plan(
                plan,
                dossiers=dossiers,
                settings=cfg,
                structures=structures,
                project_root=project_root,
            )
        else:
            validate_mix_plan(plan, dossiers=dossiers, settings=cfg, structures=structures)

        for tr in plan.transitions:
            for ev in tr.sampler_events:
                if ev.wav_path is not None:
                    validate_sample_wav_path(ev.wav_path, project_root=project_root)

        track_set = set(plan.track_order)
        for idx, ev in enumerate(plan.sampler_events):
            if ev.transition_index is not None:
                if ev.transition_index < 0 or ev.transition_index >= len(plan.transitions):
                    raise ValueError(
                        f"MixPlan.sampler_events[{idx}] transition_index={ev.transition_index} "
                        f"out of range (0..{max(0, len(plan.transitions) - 1)})"
                    )
            elif ev.track_id is not None and ev.track_id.strip():
                if ev.track_id not in track_set or ev.track_id not in dossiers:
                    raise ValueError(
                        f"MixPlan.sampler_events[{idx}] track_id '{ev.track_id}' not in track_order"
                    )
                total_bars = _total_bars_from_structure(
                    dossiers[ev.track_id], structures.get(ev.track_id)
                )
                if ev.bar < 1 or ev.bar > total_bars:
                    raise ValueError(
                        f"MixPlan.sampler_events[{idx}] bar={ev.bar} out of bounds [1, {total_bars}] "
                        f"for track '{ev.track_id}'"
                    )
            else:
                raise ValueError(
                    f"MixPlan.sampler_events[{idx}] must specify either 'transition_index' or 'track_id'"
                )
            if ev.wav_path is not None:
                validate_sample_wav_path(ev.wav_path, project_root=project_root)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return plan


def _enrich_plan_suggestions(
    plan: MixPlan,
    dossiers: dict[str, Any],
    structures: dict[str, Any],
) -> MixPlan:
    """Populate suggestions/hard_to_mix for any transition missing them (e.g., legacy mix_plan.json)."""
    updated_trs: list[TransitionSpec] = []
    changed = False
    for idx, tr in enumerate(plan.transitions):
        if tr.suggestions:
            updated_trs.append(tr)
            continue
        da = dossiers.get(tr.track_a_id)
        db = dossiers.get(tr.track_b_id)
        if da is None or db is None:
            updated_trs.append(tr)
            continue
        min_cue_out = 1
        if idx > 0:
            prev_tr = plan.transitions[idx - 1]
            if prev_tr.track_b_id == tr.track_a_id:
                min_cue_out = compute_next_min_cue_out_bar(prev_tr)
        bars_a = _total_bars_from_structure(da, structures.get(tr.track_a_id))
        bars_b = _total_bars_from_structure(db, structures.get(tr.track_b_id))
        suggs, hard, hard_reason = build_transition_suggestions(
            da,
            db,
            cue_out_bar=int(tr.cue_out_bar),
            cue_in_bar=int(tr.cue_in_bar),
            transition_bars=int(tr.transition_bars),
            min_cue_out_bar=min_cue_out,
            total_bars_a=bars_a,
            total_bars_b=bars_b,
            has_next_track=(idx < len(plan.transitions) - 1),
        )
        updated_trs.append(
            tr.model_copy(
                update={
                    "suggestions": suggs,
                    "hard_to_mix": hard,
                    "hard_to_mix_reason": hard_reason,
                }
            )
        )
        changed = True
    return plan.model_copy(update={"transitions": updated_trs}) if changed else plan


@router.get("/plan")
def get_mix_plan(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    if not paths.mix_plan_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"mix_plan.json not found for project '{project_name}'",
        )
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    dossiers, structures = load_all_dossiers_and_structures(paths, state)
    plan = _enrich_plan_suggestions(plan, dossiers, structures)
    return plan.model_dump(mode="json")


@router.get("/r3-report")
def get_r3_report(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, _state = resolve_project(request, project_name)
    if not paths.r3_filter_report_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"r3_filter_report.json not found for project '{project_name}'",
        )
    return json.loads(paths.r3_filter_report_json.read_text(encoding="utf-8"))


@router.post("/plan/generate")
def generate_mix_plan(
    request: Request,
    project_name: str,
    body: GeneratePlanRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    try:
        plan = build_mix_plan(
            project=state.project_name,
            mode=body.mode,
            exclude_outliers=body.exclude_outliers,
            mastering_profile=body.mastering_profile,
            settings=cfg,
            write_files=True,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    r3_report: dict[str, Any] | None = None
    if paths.r3_filter_report_json.is_file():
        r3_report = json.loads(paths.r3_filter_report_json.read_text(encoding="utf-8"))

    payload = plan.model_dump(mode="json")
    payload["r3_report"] = r3_report
    return payload


@router.post("/plan/check-pair")
def check_pair(
    request: Request,
    project_name: str,
    body: CheckPairRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    validate_safe_segment(body.track_a_id, label="track_a_id")
    validate_safe_segment(body.track_b_id, label="track_b_id")
    dossiers, _ = load_all_dossiers_and_structures(paths, state)
    if body.track_a_id not in dossiers:
        raise HTTPException(
            status_code=404,
            detail=f"Analyzed dossier not found for track '{body.track_a_id}'",
        )
    if body.track_b_id not in dossiers:
        raise HTTPException(
            status_code=404,
            detail=f"Analyzed dossier not found for track '{body.track_b_id}'",
        )
    return check_pair_compatibility(
        dossiers[body.track_a_id],
        dossiers[body.track_b_id],
        settings=cfg,
    )


@router.post("/plan/reorder")
def reorder_mix_plan(
    request: Request,
    project_name: str,
    body: ReorderPlanRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    dossiers, structures = load_all_dossiers_and_structures(paths, state)

    seen: set[str] = set()
    for tid in body.track_order:
        if tid in seen:
            raise HTTPException(status_code=422, detail=f"Duplicate track_id in track_order: '{tid}'")
        seen.add(tid)
        if tid not in dossiers:
            raise HTTPException(status_code=422, detail=f"Track '{tid}' has no analyzed dossier")

    existing_plan: MixPlan | None = None
    if paths.mix_plan_json.is_file():
        existing_plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))

    transitions: list[TransitionSpec] = []
    prev_combos: list[tuple[str, tuple[str, ...]]] = []
    min_cue_out_bar = 1
    ordered_ids = list(body.track_order)

    for idx in range(max(0, len(ordered_ids) - 1)):
        tid_a = ordered_ids[idx]
        tid_b = ordered_ids[idx + 1]
        da = dossiers[tid_a]
        db = dossiers[tid_b]
        bars_a = _total_bars_from_structure(da, structures.get(tid_a))
        bars_b = _total_bars_from_structure(db, structures.get(tid_b))
        try:
            spec = select_transition_spec(
                index=idx,
                dossier_a=da,
                dossier_b=db,
                prev_combos=prev_combos,
                min_cue_out_bar=min_cue_out_bar,
                total_bars_a=bars_a,
                total_bars_b=bars_b,
                has_next_track=(idx < len(ordered_ids) - 2),
                settings=cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        transitions.append(spec)
        prev_combos.append(
            (spec.base_transition.value, tuple(fx.fx_type.value for fx in spec.fx_overlays))
        )
        min_cue_out_bar = compute_next_min_cue_out_bar(spec)

    preserved_sampler_events = (
        [
            ev
            for ev in existing_plan.sampler_events
            if ev.transition_index is None and ev.track_id in seen
        ]
        if existing_plan is not None
        else []
    )
    updated = MixPlan(
        project_name=state.project_name,
        mode=PlannerMode(body.mode)
        if body.mode is not None
        else (existing_plan.mode if existing_plan else PlannerMode.PEAK_PARTY),
        track_order=ordered_ids,
        transitions=transitions,
        sampler_events=preserved_sampler_events,
        excluded_tracks=existing_plan.excluded_tracks if existing_plan else [],
        mastering_profile=MasteringProfile(body.mastering_profile)
        if body.mastering_profile is not None
        else (existing_plan.mastering_profile if existing_plan else MasteringProfile.PA_CLUB),
        reference_track_path=existing_plan.reference_track_path if existing_plan else None,
        created_at=existing_plan.created_at if existing_plan else utc_now(),
        updated_at=utc_now(),
    )
    _validate_plan_for_api(
        updated,
        dossiers=dossiers,
        cfg=cfg,
        structures=structures,
        project_root=paths.root,
    )

    atomic_write_json(paths.mix_plan_json, updated)
    state.mix_plan_path = str(paths.mix_plan_json)
    save_project(paths.project_json, state)
    return updated.model_dump(mode="json")


@router.put("/plan")
def put_mix_plan(request: Request, project_name: str, body: MixPlanPutRequest) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    dossiers, structures = load_all_dossiers_and_structures(paths, state)

    candidate = MixPlan.model_validate(
        {
            **body.model_dump(mode="python"),
            "project_name": body.project_name or state.project_name,
            "updated_at": utc_now(),
        }
    )
    if candidate.project_name != state.project_name:
        raise HTTPException(
            status_code=422,
            detail=f"Plan project_name '{candidate.project_name}' does not match '{state.project_name}'",
        )

    _validate_plan_for_api(
        candidate,
        dossiers=dossiers,
        cfg=cfg,
        structures=structures,
        project_root=paths.root,
    )

    atomic_write_json(paths.mix_plan_json, candidate)
    state.mix_plan_path = str(paths.mix_plan_json)
    save_project(paths.project_json, state)
    return candidate.model_dump(mode="json")


@router.put("/plan/sampler-events")
def put_mix_plan_sampler_events(
    request: Request,
    project_name: str,
    body: SamplerEventsPutRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    if not paths.mix_plan_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"mix_plan.json not found for project '{project_name}'",
        )
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    dossiers, structures = load_all_dossiers_and_structures(paths, state)

    next_plan_source = (
        PlanSource.USER_MANUAL
        if plan.plan_source == PlanSource.AUTO_SCRIPT
        else plan.plan_source
    )
    updated_plan = plan.model_copy(
        update={
            "sampler_events": list(body.sampler_events),
            "plan_source": next_plan_source,
            "updated_at": utc_now(),
        }
    )
    _validate_plan_for_api(
        updated_plan,
        dossiers=dossiers,
        cfg=cfg,
        structures=structures,
        project_root=paths.root,
    )

    atomic_write_json(paths.mix_plan_json, updated_plan)
    return {
        "updated": True,
        "sampler_events": [ev.model_dump(mode="json") for ev in updated_plan.sampler_events],
        "plan": updated_plan.model_dump(mode="json"),
    }


@router.patch("/plan/transitions/{index}")
def patch_transition(
    request: Request,
    project_name: str,
    index: int,
    body: TransitionPatchRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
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

    dossiers, structures = load_all_dossiers_and_structures(paths, state)
    current = plan.transitions[index]
    tr_dict = current.model_dump(mode="python")

    try:
        if body.base_transition is not None:
            tr_dict["base_transition"] = BaseTransitionType(body.base_transition)
        if body.fx_overlays is not None:
            tr_dict["fx_overlays"] = body.fx_overlays
        if body.sampler_events is not None:
            tr_dict["sampler_events"] = [ev.model_dump(mode="python") for ev in body.sampler_events]
        if body.cue_out_shift_bars is not None:
            tr_dict["cue_out_bar"] = int(current.cue_out_bar) + int(body.cue_out_shift_bars)
        elif body.cue_out_bar is not None:
            tr_dict["cue_out_bar"] = int(body.cue_out_bar)
        if body.cue_in_shift_bars is not None:
            tr_dict["cue_in_bar"] = int(current.cue_in_bar) + int(body.cue_in_shift_bars)
        elif body.cue_in_bar is not None:
            tr_dict["cue_in_bar"] = int(body.cue_in_bar)
        if body.transition_bars is not None:
            tr_dict["transition_bars"] = int(body.transition_bars)
        if body.target_bpm is not None:
            new_bpm = float(body.target_bpm)
            tr_dict["target_bpm"] = new_bpm
            if body.bpm_stretch_a_pct is None and current.track_a_id in dossiers:
                tr_dict["bpm_stretch_a_pct"] = compute_bpm_stretch_pct(
                    float(dossiers[current.track_a_id].bpm), new_bpm
                )
            if body.bpm_stretch_b_pct is None and current.track_b_id in dossiers:
                tr_dict["bpm_stretch_b_pct"] = compute_bpm_stretch_pct(
                    float(dossiers[current.track_b_id].bpm), new_bpm
                )
        if body.bpm_stretch_a_pct is not None:
            tr_dict["bpm_stretch_a_pct"] = float(body.bpm_stretch_a_pct)
        if body.bpm_stretch_b_pct is not None:
            tr_dict["bpm_stretch_b_pct"] = float(body.bpm_stretch_b_pct)
        if body.track_b_entry_mode is not None:
            tr_dict["track_b_entry_mode"] = TrackBEntryMode(body.track_b_entry_mode)
        if body.crossfader_curve is not None:
            tr_dict["crossfader_curve"] = CrossfaderCurve(body.crossfader_curve)
        if body.crossfader_speed is not None:
            tr_dict["crossfader_speed"] = CrossfaderSpeed(body.crossfader_speed)
        if "crossfader_beats" in body.model_fields_set:
            tr_dict["crossfader_beats"] = (
                float(body.crossfader_beats) if body.crossfader_beats is not None else None
            )
        if body.notes is not None:
            tr_dict["notes"] = body.notes
        if body.suggestions is not None:
            for s in body.suggestions:
                if isinstance(s, dict):
                    _reject_bool_crossfader_beats(s.get("crossfader_beats"))
            tr_dict["suggestions"] = body.suggestions
        tr_dict["director_source"] = (
            PlanSource(body.director_source)
            if body.director_source is not None
            else PlanSource.USER_MANUAL
        )

        updated_spec = TransitionSpec.model_validate(tr_dict)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    new_transitions = list(plan.transitions)
    new_transitions[index] = updated_spec
    next_plan_source = plan.plan_source
    if body.director_source == PlanSource.AGENT_DIRECTOR.value:
        next_plan_source = PlanSource.AGENT_DIRECTOR
    elif plan.plan_source == PlanSource.AUTO_SCRIPT:
        next_plan_source = PlanSource.USER_MANUAL

    updated_plan = plan.model_copy(
        update={
            "transitions": new_transitions,
            "plan_source": next_plan_source,
            "updated_at": utc_now(),
        }
    )

    _validate_plan_for_api(
        updated_plan,
        dossiers=dossiers,
        cfg=cfg,
        structures=structures,
        project_root=paths.root,
    )

    atomic_write_json(paths.mix_plan_json, updated_plan)
    return {
        "updated": True,
        "index": index,
        "transition": updated_plan.transitions[index].model_dump(mode="json"),
    }
