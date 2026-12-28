"""MCP Server (dijay-mcp) entrypoint using FastMCP over stdio (12 DJ Director & Sampler tools)."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Annotated, Any

import soundfile as sf
from mcp.server.fastmcp import FastMCP
from pydantic import BeforeValidator

from dijay.api.events import track_agent_activity
from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.mixer.stretch import STEM_NAMES
from dijay.models import (
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    FxOverlayType,
    MixPlan,
    PlanSource,
    ProjectState,
    SamplerAnchor,
    SamplerEventSpec,
    SamplerSoundType,
    TrackBEntryMode,
    TrackDossier,
    atomic_write_json,
    load_project,
    save_project,
    utc_now,
)
from dijay.planner.cue_selector import check_pair_compatibility, compute_bpm_stretch_pct
from dijay.planner.sequencer import build_mix_plan, validate_mix_plan

# Strictly isolate all Python logging to stderr so JSON-RPC stdout stays clean.
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
for _handler in logging.getLogger().handlers:
    if isinstance(_handler, logging.StreamHandler):
        _handler.setStream(sys.stderr)

logger = logging.getLogger("dijay.mcp")

mcp = FastMCP("dijay-mcp", log_level="WARNING")


def _reject_bool_crossfader_beats(
    value: Any,
    *,
    field_name: str = "crossfader_beats",
) -> Any:
    if isinstance(value, bool):
        raise ValueError(
            f"{field_name} must be a finite number in (0, 64], got boolean {value!r}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"{field_name} must be finite and in (0, 64], got {value!r}"
        )
    return value


def _silence_matchering() -> None:
    try:
        import matchering as mg  # type: ignore[import-untyped]

        mg.log(
            warning_handler=lambda msg: logger.debug("matchering: %s", msg),
            info_handler=None,
            debug_handler=None,
        )
    except Exception:
        pass


def _load_project_context(
    project: str,
) -> tuple[DijaySettings, ProjectPaths, ProjectState]:
    cfg = get_settings()
    paths = cfg.get_project_paths(project)
    if not paths.project_json.is_file():
        raise FileNotFoundError(f"Project '{project}' not found at {paths.project_json}")
    state = load_project(paths.project_json)
    return cfg, paths, state


def _load_dossier_for_track(
    paths: ProjectPaths,
    state: ProjectState,
    track_id: str,
) -> TrackDossier:
    if track_id not in state.tracks:
        raise KeyError(f"Track '{track_id}' not found in project '{state.project_name}'")
    rec = state.tracks[track_id]
    sha = rec.analysis_sha256 or rec.meta.sha256
    dossier_path = paths.analysis_json_for(sha, "dossier")
    if not dossier_path.is_file():
        raise FileNotFoundError(
            f"Track '{track_id}' has not been analyzed yet (missing {dossier_path})"
        )
    return TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))


def _load_all_dossiers_and_structures(
    paths: ProjectPaths,
    state: ProjectState,
) -> tuple[dict[str, TrackDossier], dict[str, dict[str, Any]]]:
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


@mcp.tool()
def dijay_list_tracks(project: str) -> dict[str, Any]:
    """List all tracks in a dijay project with BPM, Camelot key, energy, source tier, and warnings."""
    with contextlib.redirect_stdout(sys.stderr):
        _cfg, paths, state = _load_project_context(project)
        tracks: list[dict[str, Any]] = []
        for tid, rec in state.tracks.items():
            sha = rec.analysis_sha256 or rec.meta.sha256
            dossier_path = paths.analysis_json_for(sha, "dossier")
            struct_path = paths.analysis_json_for(sha, "structure")
            harmony_path = paths.analysis_json_for(sha, "harmony")

            bpm: float | None = None
            camelot: str | None = None
            musical_key: str | None = None
            energy_avg_db: float | None = None
            energy_peak_db: float | None = None
            has_dossier = dossier_path.is_file()

            if has_dossier:
                d = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
                bpm = d.bpm
                camelot = d.camelot
                musical_key = d.musical_key
                energy_avg_db = d.energy_avg_db
                energy_peak_db = d.energy_peak_db
            else:
                if struct_path.is_file():
                    s_doc = json.loads(struct_path.read_text(encoding="utf-8"))
                    bpm = float(s_doc["bpm"]) if s_doc.get("bpm") is not None else None
                    if s_doc.get("energy_avg_db") is not None:
                        energy_avg_db = float(s_doc["energy_avg_db"])
                    if s_doc.get("energy_peak_db") is not None:
                        energy_peak_db = float(s_doc["energy_peak_db"])
                if harmony_path.is_file():
                    h_doc = json.loads(harmony_path.read_text(encoding="utf-8"))
                    camelot = h_doc.get("camelot")
                    musical_key = h_doc.get("musical_key")

            tracks.append(
                {
                    "track_id": tid,
                    "title": rec.meta.title,
                    "status": rec.status.value,
                    "duration_sec": (
                        rec.audit.duration_sec if rec.audit is not None else rec.meta.duration_sec
                    ),
                    "source_tier": (
                        rec.audit.source_tier.value if rec.audit is not None else None
                    ),
                    "warnings": list(rec.audit.warnings) if rec.audit is not None else [],
                    "excluded": rec.excluded,
                    "exclude_reason": rec.exclude_reason,
                    "bpm": bpm,
                    "camelot": camelot,
                    "musical_key": musical_key,
                    "energy_avg_db": energy_avg_db,
                    "energy_peak_db": energy_peak_db,
                    "has_dossier": has_dossier,
                }
            )
        return {
            "project": state.project_name,
            "track_count": len(tracks),
            "tracks": tracks,
        }


@mcp.tool()
def dijay_get_track_dossier(project: str, track_id: str) -> dict[str, Any]:
    """Read the bar-indexed TrackDossier (segments, vocal map, hook words, entry/exit cues) for a track."""
    with contextlib.redirect_stdout(sys.stderr):
        _cfg, paths, state = _load_project_context(project)
        dossier = _load_dossier_for_track(paths, state, track_id)
        return dossier.model_dump(mode="json")


@mcp.tool()
def dijay_check_pair(project: str, track_a: str, track_b: str) -> dict[str, Any]:
    """Check Camelot harmonic compatibility, BPM stretch delta, vocal clash risk, and recommended transition for two tracks."""
    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, state = _load_project_context(project)
        dossier_a = _load_dossier_for_track(paths, state, track_a)
        dossier_b = _load_dossier_for_track(paths, state, track_b)
        return check_pair_compatibility(dossier_a, dossier_b, settings=cfg)


@mcp.tool()
def dijay_suggest_order(
    project: str,
    mode: str = "peak_party",
    exclude_outliers: bool = True,
) -> dict[str, Any]:
    """Compute a suggested setlist order and transition draft without modifying mix_plan.json on disk."""
    with contextlib.redirect_stdout(sys.stderr):
        cfg = get_settings()
        plan = build_mix_plan(
            project=project,
            mode=mode,
            exclude_outliers=exclude_outliers,
            settings=cfg,
            write_files=False,
        )
        return plan.model_dump(mode="json")


@mcp.tool()
def dijay_set_mix_plan(project: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically persist a full MixPlan JSON payload to mix_plan.json."""
    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_set_mix_plan",
            action="plan_save",
            message="Updating mix plan",
        ):
            dossiers, structures = _load_all_dossiers_and_structures(paths, state)
            payload = dict(plan)
            if not payload.get("project_name"):
                payload["project_name"] = state.project_name
            # Stamp Agent Director provenance unless explicitly provided
            payload.setdefault("plan_source", PlanSource.AGENT_DIRECTOR.value)
            if isinstance(payload.get("transitions"), list):
                stamped_trs: list[Any] = []
                for tr_idx, raw_tr in enumerate(payload["transitions"]):
                    if isinstance(raw_tr, dict):
                        _reject_bool_crossfader_beats(
                            raw_tr.get("crossfader_beats"),
                            field_name=f"transitions[{tr_idx}].crossfader_beats",
                        )
                        tr_copy = dict(raw_tr)
                        tr_copy.setdefault("director_source", PlanSource.AGENT_DIRECTOR.value)
                        if isinstance(tr_copy.get("suggestions"), list):
                            stamped_suggs: list[Any] = []
                            for sugg_idx, s in enumerate(tr_copy["suggestions"]):
                                if isinstance(s, dict):
                                    _reject_bool_crossfader_beats(
                                        s.get("crossfader_beats"),
                                        field_name=f"transitions[{tr_idx}].suggestions[{sugg_idx}].crossfader_beats",
                                    )
                                    stamped_suggs.append(
                                        {**s, "source": s.get("source") or PlanSource.AGENT_DIRECTOR.value}
                                    )
                                else:
                                    stamped_suggs.append(s)
                            tr_copy["suggestions"] = stamped_suggs
                        stamped_trs.append(tr_copy)
                    else:
                        stamped_trs.append(raw_tr)
                payload["transitions"] = stamped_trs
            mix_plan = MixPlan.model_validate(payload)
            validate_mix_plan(
                mix_plan,
                dossiers=dossiers,
                settings=cfg,
                structures=structures,
                project_root=paths.root,
            )
            mix_plan.updated_at = utc_now()
            atomic_write_json(paths.mix_plan_json, mix_plan)
            state.mix_plan_path = str(paths.mix_plan_json)
            save_project(paths.project_json, state)
            return {
                "saved": True,
                "mix_plan_path": str(paths.mix_plan_json),
                **mix_plan.model_dump(mode="json"),
            }


@mcp.tool()
def dijay_update_transition(
    project: str,
    index: int,
    base_transition: str | None = None,
    fx_overlays: list[str | dict[str, Any]] | None = None,
    cue_out_bar: int | None = None,
    cue_in_bar: int | None = None,
    cue_out_shift_bars: int | None = None,
    cue_in_shift_bars: int | None = None,
    transition_bars: int | None = None,
    target_bpm: float | None = None,
    notes: str | None = None,
    suggestions: list[dict[str, Any]] | None = None,
    sampler_events: list[dict[str, Any]] | None = None,
    track_b_entry_mode: str | None = None,
    crossfader_curve: str | None = None,
    crossfader_speed: str | None = None,
    crossfader_beats: Annotated[float | None, BeforeValidator(_reject_bool_crossfader_beats)] = None,
    clear_crossfader_beats: bool = False,
) -> dict[str, Any]:
    """Update a single transition in mix_plan.json after validating all safety invariants.

    Supports updating base_transition, fx_overlays, cue points/shifts, transition_bars,
    target_bpm, notes, suggestions, sampler_events, track_b_entry_mode
    (transition_start | cue_in_at_swap | start_zero_at_swap), crossfader_curve,
    crossfader_speed, crossfader_beats in (0, 64], and clear_crossfader_beats=True
    (mutually exclusive with crossfader_beats) to reset crossfader_beats to None.
    """
    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_update_transition",
            action="transition_update",
            message=f"Updating transition #{index + 1}",
            transition_index=index,
        ):
            if not paths.mix_plan_json.is_file():
                raise FileNotFoundError(
                    f"mix_plan.json not found for project '{project}' at {paths.mix_plan_json}"
                )
            plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
            if index < 0 or index >= len(plan.transitions):
                raise IndexError(
                    f"Transition index {index} out of range (0..{max(0, len(plan.transitions) - 1)})"
                )

            dossiers, structures = _load_all_dossiers_and_structures(paths, state)
            current = plan.transitions[index]
            tr_dict = current.model_dump(mode="python")

            if base_transition is not None:
                tr_dict["base_transition"] = BaseTransitionType(base_transition)
            if fx_overlays is not None:
                tr_dict["fx_overlays"] = fx_overlays
            if cue_out_shift_bars is not None:
                tr_dict["cue_out_bar"] = int(current.cue_out_bar) + int(cue_out_shift_bars)
            elif cue_out_bar is not None:
                tr_dict["cue_out_bar"] = int(cue_out_bar)
            if cue_in_shift_bars is not None:
                tr_dict["cue_in_bar"] = int(current.cue_in_bar) + int(cue_in_shift_bars)
            elif cue_in_bar is not None:
                tr_dict["cue_in_bar"] = int(cue_in_bar)
            if transition_bars is not None:
                tr_dict["transition_bars"] = int(transition_bars)
            if target_bpm is not None:
                new_bpm = float(target_bpm)
                tr_dict["target_bpm"] = new_bpm
                if current.track_a_id in dossiers:
                    tr_dict["bpm_stretch_a_pct"] = compute_bpm_stretch_pct(
                        float(dossiers[current.track_a_id].bpm), new_bpm
                    )
                if current.track_b_id in dossiers:
                    tr_dict["bpm_stretch_b_pct"] = compute_bpm_stretch_pct(
                        float(dossiers[current.track_b_id].bpm), new_bpm
                    )
            if notes is not None:
                tr_dict["notes"] = notes
            if suggestions is not None:
                validated_suggs: list[Any] = []
                for sugg_idx, s in enumerate(suggestions):
                    if isinstance(s, dict):
                        _reject_bool_crossfader_beats(
                            s.get("crossfader_beats"),
                            field_name=f"suggestions[{sugg_idx}].crossfader_beats",
                        )
                        validated_suggs.append(
                            {**s, "source": s.get("source") or PlanSource.AGENT_DIRECTOR.value}
                        )
                    else:
                        validated_suggs.append(s)
                tr_dict["suggestions"] = validated_suggs
            if sampler_events is not None:
                validated_evs = [SamplerEventSpec.model_validate(ev) for ev in sampler_events]
                tr_dict["sampler_events"] = [ev.model_dump(mode="python") for ev in validated_evs]
            if track_b_entry_mode is not None:
                tr_dict["track_b_entry_mode"] = TrackBEntryMode(track_b_entry_mode)
            if crossfader_curve is not None:
                tr_dict["crossfader_curve"] = CrossfaderCurve(crossfader_curve)
            if crossfader_speed is not None:
                tr_dict["crossfader_speed"] = CrossfaderSpeed(crossfader_speed)
            if clear_crossfader_beats and crossfader_beats is not None:
                raise ValueError(
                    "Cannot specify both crossfader_beats and clear_crossfader_beats=True"
                )
            if clear_crossfader_beats:
                tr_dict["crossfader_beats"] = None
            elif crossfader_beats is not None:
                if isinstance(crossfader_beats, bool):
                    raise ValueError(
                        f"crossfader_beats must be a finite number in (0, 64], got {crossfader_beats!r}"
                    )
                beats_val = float(crossfader_beats)
                if not math.isfinite(beats_val) or beats_val <= 0.0 or beats_val > 64.0:
                    raise ValueError(
                        f"crossfader_beats must be finite and in (0, 64], got {crossfader_beats!r}"
                    )
                tr_dict["crossfader_beats"] = beats_val
            tr_dict["director_source"] = PlanSource.AGENT_DIRECTOR

            new_transitions = list(plan.transitions)
            new_transitions[index] = type(current).model_validate(tr_dict)
            updated_plan = plan.model_copy(
                update={
                    "transitions": new_transitions,
                    "plan_source": PlanSource.AGENT_DIRECTOR,
                    "updated_at": utc_now(),
                }
            )
            validate_mix_plan(
                updated_plan,
                dossiers=dossiers,
                settings=cfg,
                structures=structures,
                project_root=paths.root,
            )
            atomic_write_json(paths.mix_plan_json, updated_plan)

            updated_tr = updated_plan.transitions[index]
            return {
                "updated": True,
                "index": index,
                "transition": updated_tr.model_dump(mode="json"),
            }


_BASE_TRANSITION_CATALOG: list[dict[str, str]] = [
    {
        "id": BaseTransitionType.BASS_SWAP.value,
        "label": "Bass Swap",
        "description": "Clean low-end swap on downbeat with phase-safe HPF/LPF crossover.",
    },
    {
        "id": BaseTransitionType.DROP_CUT.value,
        "label": "Drop Cut",
        "description": "High-impact hard cut straight into Track B's Drop on Beat 1.",
    },
    {
        "id": BaseTransitionType.VIRTUAL_EXTENDED_MIX.value,
        "label": "Virtual Extended Mix",
        "description": "Synthesizes clean drum outro/intro loop extensions for tight beatmixing.",
    },
    {
        "id": BaseTransitionType.VOCAL_BRIDGE_MASHUP.value,
        "label": "Vocal Bridge Mashup",
        "description": "Floats Track A vocals over Track B's instrumental drums and bass.",
    },
    {
        "id": BaseTransitionType.DROP_TO_BREAKDOWN.value,
        "label": "Drop to Breakdown",
        "description": "Drops Track A rhythm out smoothly into Track B's atmospheric breakdown.",
    },
]

_FX_OVERLAY_CATALOG: list[dict[str, Any]] = [
    {
        "id": FxOverlayType.FILTER_SWEEP.value,
        "category": "core",
        "label": "Filter Sweep",
        "description": "Smooth exponential HPF/LPF/BPF sweep with continuous float64 SOS.",
        "params": {
            "direction": {"type": "enum", "default": "hpf_up", "choices": ["hpf_up", "hpf_down", "lpf_down", "lpf_up", "bpf_up", "bpf_down"]},
            "fc_start": {"type": "float", "default": None, "min": 20.0, "max": 20000.0},
            "fc_end": {"type": "float", "default": None, "min": 20.0, "max": 20000.0},
            "q": {"type": "float", "default": 1.2, "min": 0.3, "max": 8.0},
            "block_size": {"type": "int", "default": 64, "min": 16, "max": 256},
        },
    },
    {
        "id": FxOverlayType.VOCAL_ECHO_OUT.value,
        "category": "core",
        "label": "Vocal Echo Out",
        "description": "Beat-synced stereo ping-pong delay + reverb tail on trailing vocal phrase.",
        "params": {
            "grab_beats": {"type": "float", "default": 1.5, "min": 0.25, "max": 4.0},
            "delay_beats": {"type": "float", "default": 0.75, "min": 0.125, "max": 2.0},
            "feedback": {"type": "float", "default": 0.55, "min": 0.0, "max": 0.88},
            "hpf_hz": {"type": "float", "default": 300.0, "min": 80.0, "max": 1200.0},
            "tail_beats": {"type": "float", "default": 6.0, "min": 1.0, "max": 16.0},
            "wet_level": {"type": "float", "default": 0.75, "min": 0.0, "max": 1.0},
        },
    },
    {
        "id": FxOverlayType.SPIRAL_OUT.value,
        "category": "core",
        "label": "Spiral Out",
        "description": "Pioneer DJM Spiral delay taps with progressive upward pitch shifts.",
        "params": {
            "grab_beats": {"type": "float", "default": 1.0, "min": 0.25, "max": 4.0},
            "delay_beats": {"type": "float", "default": 0.5, "min": 0.125, "max": 2.0},
            "feedback": {"type": "float", "default": 0.58, "min": 0.0, "max": 0.88},
            "pitch_step_semitones": {"type": "float", "default": 0.5, "min": -2.0, "max": 4.0},
            "num_taps": {"type": "int", "default": 6, "min": 1, "max": 12},
            "hpf_hz": {"type": "float", "default": 250.0, "min": 80.0, "max": 1200.0},
            "wet_mix": {"type": "float", "default": 0.70, "min": 0.0, "max": 1.0},
        },
    },
    {
        "id": FxOverlayType.LOOP_ROLL.value,
        "category": "core",
        "label": "Loop Roll",
        "description": "Beat-synced accelerating loop roll (1 -> 1/2 -> 1/4 -> 1/8) with HPF sweep.",
        "params": {
            "total_beats": {"type": "float", "default": 4.0, "min": 1.0, "max": 16.0},
            "subdivisions": {"type": "list[float]", "default": [1.0, 0.5, 0.25, 0.125]},
            "hpf_start_hz": {"type": "float", "default": 80.0, "min": 20.0, "max": 1000.0},
            "hpf_end_hz": {"type": "float", "default": 1800.0, "min": 200.0, "max": 8000.0},
            "anchor_beat": {"type": "float", "default": 0.0, "min": 0.0, "max": 16.0},
        },
    },
    {
        "id": FxOverlayType.TRANS_GATE.value,
        "category": "core",
        "label": "Trans Gate",
        "description": "Rhythmic trance gate chopper synced to beatgrid subdivisions.",
        "params": {
            "gate_beats": {"type": "float", "default": 4.0, "min": 1.0, "max": 16.0},
            "subdivision_beats": {"type": "float", "default": 0.5, "min": 0.125, "max": 2.0},
            "depth": {"type": "float", "default": 0.92, "min": 0.0, "max": 1.0},
            "duty_cycle": {"type": "float", "default": 0.5, "min": 0.15, "max": 0.85},
            "edge_ms": {"type": "float", "default": 6.0, "min": 2.0, "max": 20.0},
        },
    },
    {
        "id": FxOverlayType.RISER_BUILD.value,
        "category": "core",
        "label": "Riser Build",
        "description": "White-noise sweep uplifter with optional accelerating snare roll.",
        "params": {
            "include_snare_roll": {"type": "bool", "default": True},
            "level_db": {"type": "float", "default": -12.0, "min": -24.0, "max": -3.0},
        },
    },
    {
        "id": FxOverlayType.REVERB_WASH.value,
        "category": "core",
        "label": "Reverb Wash",
        "description": "Sweeping high-passed reverb wash before a crisp drop cut.",
        "params": {
            "wash_beats": {"type": "float", "default": 4.0, "min": 1.0, "max": 16.0},
            "wet_start": {"type": "float", "default": 0.10, "min": 0.0, "max": 1.0},
            "wet_end": {"type": "float", "default": 0.85, "min": 0.0, "max": 1.0},
            "hpf_end_hz": {"type": "float", "default": 600.0, "min": 100.0, "max": 2400.0},
            "room_size": {"type": "float", "default": 0.88, "min": 0.1, "max": 1.0},
        },
    },
    {
        "id": FxOverlayType.VINYL_BRAKE.value,
        "category": "core",
        "label": "Vinyl Brake",
        "description": "Turntable motor-off pitch & tempo deceleration into stop.",
        "params": {
            "duration_sec": {"type": "float", "default": 0.65, "min": 0.15, "max": 2.5},
            "curve_power": {"type": "float", "default": 1.6, "min": 0.8, "max": 4.0},
            "stop_fade_ms": {"type": "float", "default": 15.0, "min": 5.0, "max": 50.0},
        },
    },
    {
        "id": FxOverlayType.BACKSPIN.value,
        "category": "core",
        "label": "Backspin",
        "description": "High-speed reverse platter scrub fade-out.",
        "params": {
            "duration_sec": {"type": "float", "default": 0.45, "min": 0.15, "max": 2.0},
            "speed": {"type": "float", "default": 3.5, "min": 1.0, "max": 8.0},
            "fade_ms": {"type": "float", "default": 15.0, "min": 5.0, "max": 50.0},
        },
    },
    {
        "id": FxOverlayType.PITCH_RISER.value,
        "category": "buildup_release",
        "label": "Pitch Riser (Mobius Uplifter)",
        "description": "8-16 bar rising stereo supersaw & vocal loop uplifter.",
        "params": {
            "bars": {"type": "int", "default": 8, "min": 4, "max": 16},
            "mode": {"type": "enum", "default": "hybrid", "choices": ["synth", "vocal_loop", "hybrid"]},
            "start_hz": {"type": "float", "default": 110.0, "min": 55.0, "max": 880.0},
            "end_hz": {"type": "float", "default": 1760.0, "min": 440.0, "max": 6000.0},
            "pitch_semitones_end": {"type": "float", "default": 12.0, "min": 2.0, "max": 24.0},
            "detune_cents": {"type": "float", "default": 14.0, "min": 0.0, "max": 40.0},
            "level_db": {"type": "float", "default": -12.0, "min": -24.0, "max": -3.0},
        },
    },
    {
        "id": FxOverlayType.PITCHED_SNARE_ROLL.value,
        "category": "buildup_release",
        "label": "Pitched Snare Roll",
        "description": "Accelerating 1/4 -> 1/8 -> 1/16 snare build rising in pitch up to the Drop.",
        "params": {
            "roll_beats": {"type": "float", "default": 16.0, "min": 4.0, "max": 64.0},
            "subdivisions": {"type": "list[float]", "default": [1.0, 0.5, 0.25]},
            "start_pitch_semitones": {"type": "float", "default": 0.0, "min": -12.0, "max": 12.0},
            "end_pitch_semitones": {"type": "float", "default": 12.0, "min": 1.0, "max": 24.0},
            "level_db": {"type": "float", "default": -10.5, "min": -24.0, "max": -3.0},
            "final_1_32": {"type": "bool", "default": False},
        },
    },
    {
        "id": FxOverlayType.IMPACT_DOWNLIFTER.value,
        "category": "buildup_release",
        "label": "Impact + Downlifter",
        "description": "Sub-boom impact paired with exhaust noise downlifter landing on Beat 1 of Drop.",
        "params": {
            "downlifter_beats": {"type": "float", "default": 8.0, "min": 2.0, "max": 32.0},
            "boom_enabled": {"type": "bool", "default": True},
            "boom_start_hz": {"type": "float", "default": 85.0, "min": 50.0, "max": 150.0},
            "boom_end_hz": {"type": "float", "default": 32.0, "min": 24.0, "max": 55.0},
            "sweep_start_hz": {"type": "float", "default": 11000.0, "min": 4000.0, "max": 16000.0},
            "sweep_end_hz": {"type": "float", "default": 220.0, "min": 120.0, "max": 800.0},
            "level_db": {"type": "float", "default": -10.5, "min": -24.0, "max": -3.0},
        },
    },
    {
        "id": FxOverlayType.LONG_DUB_ECHO.value,
        "category": "dub_freeze",
        "label": "Long Dub Echo",
        "description": "2-4 bar high-feedback (0.75-0.85) stereo echo tail with progressive LPF.",
        "params": {
            "mode": {"type": "enum", "default": "both", "choices": ["full_mix", "vocals", "both"]},
            "grab_beats": {"type": "float", "default": 2.0, "min": 0.5, "max": 4.0},
            "delay_beats": {"type": "float", "default": 0.75, "min": 0.25, "max": 2.0},
            "feedback": {"type": "float", "default": 0.80, "min": 0.50, "max": 0.88},
            "tail_beats": {"type": "float", "default": 12.0, "min": 8.0, "max": 16.0},
            "hpf_start_hz": {"type": "float", "default": 260.0, "min": 220.0, "max": 600.0},
            "lpf_start_hz": {"type": "float", "default": 9000.0, "min": 3000.0, "max": 16000.0},
            "lpf_end_hz": {"type": "float", "default": 1100.0, "min": 400.0, "max": 4000.0},
            "wet_level": {"type": "float", "default": 0.70, "min": 0.2, "max": 1.0},
            "ping_pong": {"type": "bool", "default": True},
        },
    },
    {
        "id": FxOverlayType.ECHO_FREEZE.value,
        "category": "dub_freeze",
        "label": "Echo Freeze",
        "description": "Captures trailing syllable/note into a ringing tail cutting cleanly into Drop.",
        "params": {
            "target": {"type": "enum", "default": "both", "choices": ["vocals", "other", "both"]},
            "grab_beats": {"type": "float", "default": 0.75, "min": 0.25, "max": 2.0},
            "freeze_beats": {"type": "float", "default": 8.0, "min": 2.0, "max": 16.0},
            "delay_beats": {"type": "float", "default": 0.25, "min": 0.125, "max": 0.5},
            "feedback": {"type": "float", "default": 0.90, "min": 0.75, "max": 0.95},
            "hpf_hz": {"type": "float", "default": 280.0, "min": 150.0, "max": 800.0},
            "lpf_hz": {"type": "float", "default": 6500.0, "min": 2500.0, "max": 12000.0},
            "reverb_wet": {"type": "float", "default": 0.55, "min": 0.0, "max": 1.0},
            "cut_fade_ms": {"type": "float", "default": 10.0, "min": 5.0, "max": 20.0},
        },
    },
    {
        "id": FxOverlayType.FLANGER_PHASER.value,
        "category": "modulation_turntable",
        "label": "Flanger / Jet / Phaser",
        "description": "BPM-synced jet-plane comb/allpass modulation preserving sub-bass.",
        "params": {
            "mode": {"type": "enum", "default": "flanger", "choices": ["flanger", "jet", "phaser"]},
            "cycle_bars": {"type": "float", "default": 2.0, "min": 0.5, "max": 8.0},
            "rate_hz": {"type": "float", "default": None, "min": 0.05, "max": 8.0},
            "depth": {"type": "float", "default": 0.75, "min": 0.0, "max": 1.0},
            "feedback": {"type": "float", "default": 0.65, "min": -0.85, "max": 0.85},
            "centre_frequency_hz": {"type": "float", "default": 1200.0, "min": 200.0, "max": 4000.0},
            "mix": {"type": "float", "default": 0.65, "min": 0.0, "max": 1.0},
            "hpf_hz": {"type": "float", "default": 120.0, "min": 20.0, "max": 300.0},
        },
    },
    {
        "id": FxOverlayType.BITCRUSH.value,
        "category": "modulation_turntable",
        "label": "Bitcrush",
        "description": "Retro/EDM digital bit-depth reduction & sample-rate decimation sweep.",
        "params": {
            "bit_depth": {"type": "float", "default": 6.0, "min": 2.0, "max": 16.0},
            "downsample_factor": {"type": "float", "default": 4.0, "min": 1.0, "max": 24.0},
            "mix": {"type": "float", "default": 0.75, "min": 0.0, "max": 1.0},
            "sweep": {"type": "bool", "default": True},
        },
    },
    {
        "id": FxOverlayType.SCRATCH_TONE_PLAY.value,
        "category": "modulation_turntable",
        "label": "Scratch / Tone Play",
        "description": "Baby Scratch, Transform fader chops, or beat-synced Tone Play pitch jumps.",
        "params": {
            "mode": {"type": "enum", "default": "baby_scratch", "choices": ["baby_scratch", "transform", "tone_play", "combo"]},
            "scratch_beats": {"type": "float", "default": 4.0, "min": 1.0, "max": 16.0},
            "subdivision_beats": {"type": "float", "default": 0.5, "min": 0.125, "max": 2.0},
            "pitch_pattern": {"type": "list[float]", "default": [0.0, 2.0, 4.0, 7.0]},
            "speed_depth": {"type": "float", "default": 1.8, "min": 0.5, "max": 3.5},
        },
    },
]

_SAMPLER_CATALOG: list[dict[str, Any]] = [
    {"id": SamplerSoundType.AIRHORN.value, "label": "Airhorn", "built_in_dsp": True, "builtin_wav": None, "requires_wav_path": False, "supports_wav_override": True, "default_params": {"pattern": "triple"}},
    {"id": SamplerSoundType.REGGAE_HORN.value, "label": "Reggae Horn", "built_in_dsp": True, "builtin_wav": None, "requires_wav_path": False, "supports_wav_override": True, "default_params": {"pattern": "single"}},
    {"id": SamplerSoundType.SIREN.value, "label": "Siren (Kéo 4 WAV)", "built_in_dsp": False, "builtin_wav": "siren_riser_keo4.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {"variant": "default"}},
    {"id": SamplerSoundType.DUB_SIREN.value, "label": "Dub Siren (Jet Sweep WAV)", "built_in_dsp": False, "builtin_wav": "fx_jet_sweep_riu3.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {"variant": "default"}},
    {"id": SamplerSoundType.POLICE_SIREN.value, "label": "Police Siren (Wind Whistle WAV)", "built_in_dsp": False, "builtin_wav": "siren_wind_whistle.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {}},
    {"id": SamplerSoundType.LASER_ZAP.value, "label": "Sword Slash / Laser (WAV)", "built_in_dsp": False, "builtin_wav": "fx_sword_unsheathe.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {}},
    {"id": SamplerSoundType.REVERSE_CYMBAL_CRASH.value, "label": "Reverse Cymbal + Crash", "built_in_dsp": True, "builtin_wav": None, "requires_wav_path": False, "supports_wav_override": True, "default_params": {"pre_beats": 3.0, "crash_beats": 2.0}},
    {"id": SamplerSoundType.VOCAL_DROP.value, "label": "Vocal Drop (Are You Ready WAV)", "built_in_dsp": False, "builtin_wav": "vocal_are_you_ready.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {}},
    {"id": SamplerSoundType.HYPE_MC.value, "label": "Hype MC (Hey To Lên WAV)", "built_in_dsp": False, "builtin_wav": "mc_hey_to_len.wav", "requires_wav_path": False, "supports_wav_override": True, "default_params": {"variant": "default"}},
    {"id": SamplerSoundType.CUSTOM_WAV.value, "label": "Custom .WAV", "built_in_dsp": False, "builtin_wav": None, "requires_wav_path": True, "supports_wav_override": True, "default_params": {}},
]


_TRACK_B_ENTRY_MODE_CATALOG: list[dict[str, str]] = [
    {
        "id": TrackBEntryMode.AT_TRANSITION_START.value,
        "label": "At Transition Start (Legacy Blend)",
        "description": "Default mode: Track B begins at transition start; half-transition swaps or blends enter on the grid.",
    },
    {
        "id": TrackBEntryMode.CUE_IN_AT_SWAP.value,
        "label": "Cue In at Swap Point",
        "description": "Holds Track B silent until swap_sample, then starts Track B cleanly from cue_in_bar.",
    },
    {
        "id": TrackBEntryMode.START_ZERO_AT_SWAP.value,
        "label": "Start from 0.00s at Swap Point",
        "description": "Holds Track B silent until swap_sample, then starts Track B from 0.00s to preserve its full intro.",
    },
]

_CROSSFADER_CURVE_CATALOG: list[dict[str, str]] = [
    {
        "id": CrossfaderCurve.AUTO.value,
        "label": "Auto (Transition Default)",
        "description": "Uses the legacy curve for the selected base_transition unless overridden by speed/beats.",
    },
    {
        "id": CrossfaderCurve.SMOOTH_COSINE.value,
        "label": "Smooth Cosine",
        "description": "Gentle S-curve blend (0.5 * (1 +/- cos(pi * t))) for long atmospheric mixes.",
    },
    {
        "id": CrossfaderCurve.EQUAL_POWER.value,
        "label": "Equal Power",
        "description": "Constant-power cos/sin crossfade keeping perceived club energy steady.",
    },
    {
        "id": CrossfaderCurve.LINEAR.value,
        "label": "Linear",
        "description": "Straight 1 - t / t crossfade for predictable level balancing.",
    },
    {
        "id": CrossfaderCurve.FAST_SLAM.value,
        "label": "Fast Slam",
        "description": "Asymmetric hold followed by a steep late slam into Track B.",
    },
    {
        "id": CrossfaderCurve.SHARP_CUT.value,
        "label": "Sharp Cut",
        "description": "Near-step cut with a micro anti-click edge for instant flicks and drop cuts.",
    },
]

_CROSSFADER_SPEED_CATALOG: list[dict[str, str]] = [
    {
        "id": CrossfaderSpeed.AUTO.value,
        "label": "Auto",
        "description": "Default timing determined by the base transition or selected curve.",
    },
    {
        "id": CrossfaderSpeed.SLOW.value,
        "label": "Slow (Full Window)",
        "description": "Sweeps across the entire transition overlap window (100% of overlap_n).",
    },
    {
        "id": CrossfaderSpeed.MEDIUM.value,
        "label": "Medium (~8 Beats)",
        "description": "Balanced club crossfade spanning ~8 beats (2 bars) centered on swap_sample.",
    },
    {
        "id": CrossfaderSpeed.FAST.value,
        "label": "Fast (~2 Beats)",
        "description": "Snappy 2-beat crossfade centered around swap_sample.",
    },
    {
        "id": CrossfaderSpeed.SLAM.value,
        "label": "Slam (~0.5 Beat)",
        "description": "High-impact ~0.5-beat slam ending sharply at swap_sample.",
    },
    {
        "id": CrossfaderSpeed.INSTANT.value,
        "label": "Instant (~15 ms Flick)",
        "description": "Near-instantaneous ~15 ms crossfader flick ending at swap_sample.",
    },
]


@mcp.tool()
def dijay_list_fx_catalog() -> dict[str, Any]:
    """List Base Transitions, FX Overlays, Sampler Presets/Anchors, Track B Entry Modes, and Crossfader Curve/Speed schemas."""
    with contextlib.redirect_stdout(sys.stderr):
        return {
            "base_transitions": list(_BASE_TRANSITION_CATALOG),
            "fx_overlays": list(_FX_OVERLAY_CATALOG),
            "sampler_sounds": list(_SAMPLER_CATALOG),
            "sampler_anchors": [a.value for a in SamplerAnchor],
            "track_b_entry_modes": list(_TRACK_B_ENTRY_MODE_CATALOG),
            "crossfader_curves": list(_CROSSFADER_CURVE_CATALOG),
            "crossfader_speeds": list(_CROSSFADER_SPEED_CATALOG),
            "crossfader_beats": {
                "type": "float",
                "nullable": True,
                "default": None,
                "gt": 0.0,
                "le": 64.0,
                "bounds": "(0, 64]",
                "description": "Optional explicit crossfader sweep duration in beats (finite, 0 < beats <= 64).",
            },
        }


@mcp.tool()
def dijay_list_samples(project: str) -> dict[str, Any]:
    """List custom .wav one-shot sampler files in a project's samples/ directory with metadata."""
    with contextlib.redirect_stdout(sys.stderr):
        _cfg, paths, state = _load_project_context(project)
        samples: list[dict[str, Any]] = []
        if paths.samples_dir.is_dir():
            wav_files = sorted(
                (p for p in paths.samples_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
                key=lambda p: p.name.lower(),
            )
            for p in wav_files:
                entry: dict[str, Any] = {
                    "filename": p.name,
                    "wav_path": p.name,
                    "relative_path": f"samples/{p.name}",
                    "size_bytes": int(p.stat().st_size),
                }
                try:
                    info = sf.info(str(p))
                    entry["sample_rate"] = int(info.samplerate)
                    entry["channels"] = int(info.channels)
                    entry["frames"] = int(info.frames)
                    entry["duration_sec"] = round(float(info.duration), 4)
                    entry["subtype"] = str(info.subtype)
                    entry["readable"] = True
                except Exception as exc:
                    entry["readable"] = False
                    entry["error"] = str(exc)
                samples.append(entry)
        return {
            "project": state.project_name,
            "samples_dir": str(paths.samples_dir),
            "count": len(samples),
            "samples": samples,
        }


@mcp.tool()
def dijay_set_sampler_events(
    project: str,
    sampler_events: list[dict[str, Any]],
    transition_index: int | None = None,
) -> dict[str, Any]:
    """Validate and set beat-synced DJ sampler events on a single transition or on the full MixPlan."""
    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_set_sampler_events",
            action="sampler_update",
            message=(
                f"Updating sampler events on transition #{transition_index + 1}"
                if transition_index is not None
                else "Updating set-wide sampler events"
            ),
            transition_index=transition_index,
        ):
            if not paths.mix_plan_json.is_file():
                raise FileNotFoundError(
                    f"mix_plan.json not found for project '{project}' at {paths.mix_plan_json}"
                )
            plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
            dossiers, structures = _load_all_dossiers_and_structures(paths, state)
            validated_events = [SamplerEventSpec.model_validate(ev) for ev in sampler_events]

            if transition_index is not None:
                if transition_index < 0 or transition_index >= len(plan.transitions):
                    raise IndexError(
                        f"Transition index {transition_index} out of range (0..{max(0, len(plan.transitions) - 1)})"
                    )
                new_transitions = list(plan.transitions)
                cur_tr = new_transitions[transition_index]
                new_transitions[transition_index] = cur_tr.model_copy(
                    update={
                        "sampler_events": validated_events,
                        "director_source": PlanSource.AGENT_DIRECTOR,
                    }
                )
                updated_plan = plan.model_copy(
                    update={
                        "transitions": new_transitions,
                        "plan_source": PlanSource.AGENT_DIRECTOR,
                        "updated_at": utc_now(),
                    }
                )
            else:
                updated_plan = plan.model_copy(
                    update={
                        "sampler_events": validated_events,
                        "plan_source": PlanSource.AGENT_DIRECTOR,
                        "updated_at": utc_now(),
                    }
                )

            validate_mix_plan(
                updated_plan,
                dossiers=dossiers,
                settings=cfg,
                structures=structures,
                project_root=paths.root,
            )
            atomic_write_json(paths.mix_plan_json, updated_plan)
            return {
                "updated": True,
                "transition_index": transition_index,
                "sampler_events": [ev.model_dump(mode="json") for ev in validated_events],
                "mix_plan_path": str(paths.mix_plan_json),
            }


@mcp.tool()
def dijay_render_preview(
    project: str,
    index: int = 0,
    run_qc: bool = False,
) -> dict[str, Any]:
    """Render a 30-40s float32 preview WAV (previews/noi_XX_YY.wav) for one transition."""
    from dijay.mixer.engine import render_transition_preview

    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_render_preview",
            action="preview_render",
            message=f"Rendering preview #{index + 1}",
            transition_index=index,
        ):
            meta, qc_res = render_transition_preview(
                paths,
                transition_index=index,
                state=state,
                settings=cfg,
                run_qc=run_qc,
            )
            return {
                **meta.model_dump(mode="json"),
                "qc": qc_res.model_dump(mode="json") if qc_res is not None else None,
            }


@mcp.tool()
def dijay_qc_transition(project: str, index: int = 0) -> dict[str, Any]:
    """Run Automated Transition QC on a transition and emit metrics + transition_plot.png."""
    from dijay.mixer.qc import run_qc_for_project

    with contextlib.redirect_stdout(sys.stderr):
        cfg, paths, _state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_qc_transition",
            action="qc_check",
            message=f"Running Auto-QC on transition #{index + 1}",
            transition_index=index,
        ):
            results = run_qc_for_project(paths, index=index, settings=cfg)
            return results[0].model_dump(mode="json")


def _needs_full_render(paths: ProjectPaths, state: ProjectState) -> bool:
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
        for p in paths.samples_dir.iterdir():
            if p.is_file() and p.suffix.lower() == ".wav":
                dep_mtimes.append(p.stat().st_mtime_ns)

    return unm_wav.stat().st_mtime_ns < max(dep_mtimes)


@mcp.tool()
def dijay_render_master(
    project: str,
    profile: str | None = "pa_club",
    reference: str | None = None,
    mp3: bool = False,
    ab: bool = True,
    blend: float | None = None,
) -> dict[str, Any]:
    """Auto-render the unmastered full mix if missing or stale, then master & export WAV/FLAC/CUE/tracklist."""
    from dijay.master.exporter import master_and_export
    from dijay.mixer.engine import render_full_mix

    with contextlib.redirect_stdout(sys.stderr):
        _silence_matchering()
        cfg, paths, state = _load_project_context(project)
        with track_agent_activity(
            paths.root,
            tool="dijay_render_master",
            action="master_render",
            message=f"Rendering & mastering set ({profile or 'pa_club'})",
        ):
            if _needs_full_render(paths, state):
                render_full_mix(project=project, settings=cfg, state=state)
            manifest = master_and_export(
                project=project,
                profile=profile,
                reference=reference,
                mp3=mp3,
                ab=ab,
                blend=blend,
                settings=cfg,
            )
            return manifest.model_dump(mode="json")


def main() -> None:
    """Run the dijay MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
