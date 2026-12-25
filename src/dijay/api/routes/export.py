"""PA Mastering, Reference upload, Export job, and Range-streamed artifact routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status
from pydantic import AliasChoices, BaseModel, Field

from dijay.api.deps import (
    needs_full_render,
    resolve_project,
    resolve_safe_child,
    validate_safe_segment,
)
from dijay.api.streaming import stream_file_with_range
from dijay.ingest.downloader import SUPPORTED_LOCAL_EXTS
from dijay.master.exporter import master_and_export
from dijay.master.reference import MAX_REFERENCE_BLEND, MIN_REFERENCE_BLEND
from dijay.mixer.engine import render_full_mix
from dijay.mixer.transitions import (
    compute_swap_sample,
    compute_transition_grid,
    resolve_crossfader_window,
)
from dijay.models import (
    CrossfaderCurve,
    CrossfaderSpeed,
    ExportManifest,
    MixPlan,
    TrackBEntryMode,
    TrackDossier,
)

router = APIRouter(prefix="/api/projects/{project_name}", tags=["export"])


class ExportRequest(BaseModel):
    profile: Literal["pa_club", "youtube"] | None = None
    reference: str | None = Field(
        default=None,
        validation_alias=AliasChoices("reference", "reference_path"),
    )
    blend: float | None = None
    mp3: bool = False
    ab: bool = True
    force_render: bool = False


def _export_status_payload(project_name: str, paths: Any, state: Any) -> dict[str, Any]:
    manifest_dict: dict[str, Any] | None = None
    manifest_path = paths.exports_dir / "export_manifest.json"
    if manifest_path.is_file():
        try:
            manifest_dict = ExportManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            ).model_dump(mode="json")
        except Exception:
            manifest_dict = None
    elif state.last_export is not None:
        manifest_dict = state.last_export.model_dump(mode="json")

    tracklist_path = paths.exports_dir / "tracklist.txt"
    cue_path = paths.exports_dir / "set_final.cue"
    tracklist_text = (
        tracklist_path.read_text(encoding="utf-8") if tracklist_path.is_file() else None
    )
    cue_text = cue_path.read_text(encoding="utf-8") if cue_path.is_file() else None

    files: list[dict[str, Any]] = []
    if paths.exports_dir.is_dir():
        for p in sorted(paths.exports_dir.iterdir(), key=lambda f: f.name.lower()):
            if not p.is_file():
                continue
            files.append(
                {
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "url": f"/api/projects/{project_name}/exports/{p.name}",
                }
            )

    return {
        "project_name": state.project_name,
        "manifest": manifest_dict,
        "tracklist_text": tracklist_text,
        "cue_text": cue_text,
        "files": files,
    }


@router.get("/export")
def get_export_status(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    return _export_status_payload(project_name, paths, state)


@router.get("/exports")
def list_exports(request: Request, project_name: str) -> dict[str, Any]:
    _cfg, paths, state = resolve_project(request, project_name)
    return _export_status_payload(project_name, paths, state)


@router.post("/export/reference", status_code=status.HTTP_201_CREATED)
async def upload_reference_wav(
    request: Request,
    project_name: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    _cfg, paths, _state = resolve_project(request, project_name)
    raw_name = file.filename or ""
    safe_name = validate_safe_segment(raw_name, label="filename")
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_LOCAL_EXTS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported reference audio format '{ext}'. Supported: {sorted(SUPPORTED_LOCAL_EXTS)}",
        )
    ref_dir = paths.root / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    target = resolve_safe_child(ref_dir, safe_name, label="filename")
    with target.open("wb") as out_fh:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out_fh.write(chunk)
    await file.close()
    return {
        "filename": safe_name,
        "reference_path": f"references/{safe_name}",
    }


def _resolve_reference_path(paths: Any, ref_str: str | None) -> Path | None:
    if not ref_str:
        return None
    if "\x00" in ref_str or "\\" in ref_str:
        raise HTTPException(status_code=400, detail="Invalid reference path")
    p = Path(ref_str)
    if p.is_absolute():
        resolved = p.resolve()
        root_resolved = paths.root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise HTTPException(status_code=403, detail="Reference path outside project root")
    else:
        if ".." in p.parts:
            raise HTTPException(status_code=403, detail="Forbidden traversal in reference path")
        resolved = (paths.root / p).resolve()
        if not resolved.is_relative_to(paths.root.resolve()):
            raise HTTPException(status_code=403, detail="Forbidden reference path")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Reference file not found: {ref_str}")
    return resolved


@router.post("/export", status_code=status.HTTP_202_ACCEPTED)
async def trigger_export(
    request: Request,
    project_name: str,
    body: ExportRequest,
) -> dict[str, Any]:
    cfg, paths, state = resolve_project(request, project_name)
    if not paths.mix_plan_json.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"mix_plan.json not found for project '{project_name}'",
        )
    if body.blend is not None and not (
        MIN_REFERENCE_BLEND <= float(body.blend) <= MAX_REFERENCE_BLEND
    ):
        raise HTTPException(
            status_code=422,
            detail=f"blend must be in [{MIN_REFERENCE_BLEND}, {MAX_REFERENCE_BLEND}], got {body.blend}",
        )

    ref_path = _resolve_reference_path(paths, body.reference)
    job_manager = request.app.state.job_manager

    def _run(emit: Any) -> dict[str, Any]:
        if body.force_render or needs_full_render(paths, state):
            emit(15.0, "render", f"Rendering full float32 mix for '{state.project_name}'...")
            render_full_mix(project=state.project_name, settings=cfg, state=state)

        emit(65.0, "master", f"Mastering & exporting ({body.profile or 'default'})...")
        manifest = master_and_export(
            project=state.project_name,
            profile=body.profile,
            reference=ref_path,
            mp3=body.mp3,
            ab=body.ab,
            blend=body.blend,
            settings=cfg,
        )
        return manifest.model_dump(mode="json")

    job = job_manager.submit(state.project_name, "export", _run)
    return job.to_summary()


@router.get("/exports/{filename}")
def stream_export_artifact(
    request: Request,
    project_name: str,
    filename: str,
    download: bool = False,
) -> Response:
    _cfg, paths, _state = resolve_project(request, project_name)
    target = resolve_safe_child(paths.exports_dir, filename, label="filename")
    return stream_file_with_range(request, target, download=download)


_LIVE_AUDIO_CANDIDATES: list[tuple[str, str]] = [
    ("set_final_pa.wav", "PA Master (WAV)"),
    ("set_final_youtube.wav", "Streaming / Video Master (WAV)"),
    ("set_final_archive.flac", "Archive Master (FLAC 24-bit)"),
    ("set_final_320.mp3", "Master MP3 320k"),
    ("mix_unmastered_f32.wav", "Unmastered Full Mix (F32)"),
]


def _extract_track_harmony(paths: Any, rec: Any) -> tuple[str | None, str | None]:
    sha = rec.analysis_sha256 or rec.meta.sha256
    dossier_path = paths.analysis_json_for(sha, "dossier")
    if dossier_path.is_file():
        try:
            d = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
            return d.camelot, d.musical_key
        except Exception:
            pass
    harmony_path = paths.analysis_json_for(sha, "harmony")
    if harmony_path.is_file():
        try:
            h = json.loads(harmony_path.read_text(encoding="utf-8"))
            return h.get("camelot"), h.get("musical_key")
        except Exception:
            pass
    return None, None


def _extract_track_bpm(paths: Any, rec: Any) -> float | None:
    sha = rec.analysis_sha256 or rec.meta.sha256
    dossier_path = paths.analysis_json_for(sha, "dossier")
    if dossier_path.is_file():
        try:
            d = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
            if float(d.bpm) > 0.0:
                return float(d.bpm)
        except Exception:
            pass
    struct_path = paths.analysis_json_for(sha, "structure")
    if struct_path.is_file():
        try:
            s = json.loads(struct_path.read_text(encoding="utf-8"))
            if s.get("bpm") is not None and float(s["bpm"]) > 0.0:
                return float(s["bpm"])
        except Exception:
            pass
    return None


def _resolve_enum(enum_cls: Any, *candidates: Any, default: Any) -> Any:
    for cand in candidates:
        if cand is None:
            continue
        if isinstance(cand, enum_cls):
            return cand
        try:
            return enum_cls(cand)
        except Exception:
            continue
    return default


@router.get("/live")
def get_live_deck(request: Request, project_name: str) -> dict[str, Any]:
    """Return enriched timeline, transitions, and playable audio sources for the Live DJ Deck."""
    _cfg, paths, state = resolve_project(request, project_name)
    encoded_proj = quote(state.project_name, safe="")

    audio_sources: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    if paths.exports_dir.is_dir():
        for fname, label in _LIVE_AUDIO_CANDIDATES:
            p = paths.exports_dir / fname
            if p.is_file():
                seen_files.add(fname)
                audio_sources.append(
                    {
                        "filename": fname,
                        "label": label,
                        "url": f"/api/projects/{encoded_proj}/exports/{quote(fname, safe='')}",
                        "size_bytes": p.stat().st_size,
                    }
                )

    manifest_dict: dict[str, Any] | None = None
    manifest_path = paths.exports_dir / "export_manifest.json"
    if manifest_path.is_file():
        try:
            manifest_dict = ExportManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            ).model_dump(mode="json")
        except Exception:
            manifest_dict = None
    elif state.last_export is not None:
        manifest_dict = state.last_export.model_dump(mode="json")

    timeline_path = paths.exports_dir / "mix_timeline.json"
    raw_timeline: dict[str, Any] | None = None
    if timeline_path.is_file():
        try:
            raw_timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
        except Exception:
            raw_timeline = None

    if not audio_sources:
        return {
            "project_name": state.project_name,
            "ready": False,
            "reason": "Set is not rendered or mastered yet. Open Master & Export to render the full set before launching the Live DJ Deck.",
            "audio_url": None,
            "audio_sources": [],
            "duration_sec": 0.0,
            "profile": manifest_dict.get("profile") if manifest_dict else None,
            "integrated_lufs": manifest_dict.get("integrated_lufs") if manifest_dict else None,
            "true_peak_dbtp": manifest_dict.get("true_peak_dbtp") if manifest_dict else None,
            "timeline": [],
            "transitions": [],
            "sampler_events": [],
        }

    harmony_cache: dict[str, tuple[str | None, str | None]] = {}
    bpm_cache: dict[str, float | None] = {}
    for tid, rec in state.tracks.items():
        harmony_cache[tid] = _extract_track_harmony(paths, rec)
        bpm_cache[tid] = _extract_track_bpm(paths, rec)

    mix_plan: MixPlan | None = None
    if paths.mix_plan_json.is_file():
        try:
            mix_plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
        except Exception:
            mix_plan = None

    raw_tracks_raw = raw_timeline.get("tracks", []) if isinstance(raw_timeline, dict) else []
    raw_tracks = (
        [item for item in raw_tracks_raw if isinstance(item, dict)]
        if isinstance(raw_tracks_raw, list)
        else []
    )
    duration_sec = float(raw_timeline.get("duration_sec", 0.0)) if isinstance(raw_timeline, dict) else 0.0
    sr_raw = raw_timeline.get("sample_rate") if isinstance(raw_timeline, dict) else None
    sr = int(sr_raw) if isinstance(sr_raw, (int, float)) and int(sr_raw) > 0 else int(_cfg.sample_rate)

    timeline: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_tracks):
        tid = str(item.get("track_id", ""))
        camelot, musical_key = harmony_cache.get(tid, (None, None))
        entry_sec = float(item.get("entry_sec", 0.0))
        solo_start_sec = float(item.get("solo_start_sec", entry_sec))
        end_sec = float(item.get("end_sec", solo_start_sec))
        if end_sec > duration_sec:
            duration_sec = end_sec
        raw_bpm = item.get("bpm")
        track_bpm = (
            float(raw_bpm)
            if isinstance(raw_bpm, (int, float)) and float(raw_bpm) > 0.0
            else float(bpm_cache.get(tid) or 136.0)
        )
        timeline.append(
            {
                "index": idx,
                "track_id": tid,
                "title": str(item.get("title") or tid),
                "bpm": track_bpm,
                "camelot": camelot,
                "musical_key": musical_key,
                "deck": "A" if idx % 2 == 0 else "B",
                "entry_sec": entry_sec,
                "solo_start_sec": solo_start_sec,
                "end_sec": end_sec,
            }
        )

    plan_by_pair: dict[tuple[str, str], Any] = {}
    plan_by_idx: dict[int, Any] = {}
    if mix_plan is not None:
        for tr in mix_plan.transitions:
            plan_by_pair[(tr.track_a_id, tr.track_b_id)] = tr
            plan_by_idx[tr.index] = tr

    raw_transitions = raw_timeline.get("transitions", []) if isinstance(raw_timeline, dict) else []
    timeline_tr_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    timeline_tr_by_idx: dict[int, dict[str, Any]] = {}
    if isinstance(raw_transitions, list):
        for tr_pos, raw_tr_item in enumerate(raw_transitions):
            if not isinstance(raw_tr_item, dict):
                continue
            ta = raw_tr_item.get("track_a_id")
            tb = raw_tr_item.get("track_b_id")
            if ta is not None and tb is not None:
                timeline_tr_by_pair[(str(ta), str(tb))] = raw_tr_item
            raw_tr_idx = raw_tr_item.get("index")
            tr_idx = int(raw_tr_idx) if isinstance(raw_tr_idx, (int, float)) else tr_pos
            timeline_tr_by_idx[tr_idx] = raw_tr_item

    transitions: list[dict[str, Any]] = []
    for idx in range(max(0, len(timeline) - 1)):
        cur_t = timeline[idx]
        nxt_t = timeline[idx + 1]
        spec = plan_by_pair.get((cur_t["track_id"], nxt_t["track_id"])) or plan_by_idx.get(idx)
        raw_tr = (
            timeline_tr_by_pair.get((cur_t["track_id"], nxt_t["track_id"]))
            or timeline_tr_by_idx.get(idx)
        )
        nxt_raw = raw_tracks[idx + 1] if idx + 1 < len(raw_tracks) else {}

        if raw_tr is not None and raw_tr.get("start_sec") is not None:
            start_sec = float(raw_tr["start_sec"])
        else:
            start_sec = float(nxt_t["entry_sec"])

        if raw_tr is not None and raw_tr.get("end_sec") is not None:
            end_sec = float(raw_tr["end_sec"])
        else:
            end_sec = max(float(nxt_t["solo_start_sec"]), float(cur_t["end_sec"]))

        if end_sec <= start_sec + 0.25:
            end_sec = min(duration_sec, start_sec + 8.0)

        fx_overlays: list[dict[str, Any]] = []
        sampler_events: list[dict[str, Any]] = []
        base_transition = "bass_swap"
        target_bpm = float(nxt_t["bpm"])
        transition_bars = 8
        cue_in_bar = 1
        camelot_distance = None
        notes = ""

        if spec is not None:
            base_transition = spec.base_transition.value
            fx_overlays = [
                {"fx_type": fx.fx_type.value, "params": dict(fx.params)}
                for fx in spec.fx_overlays
            ]
            sampler_events = [ev.model_dump(mode="json") for ev in spec.sampler_events]
            target_bpm = float(spec.target_bpm)
            transition_bars = int(spec.transition_bars)
            cue_in_bar = int(spec.cue_in_bar)
            camelot_distance = spec.camelot_distance
            notes = spec.notes

        entry_mode = _resolve_enum(
            TrackBEntryMode,
            raw_tr.get("track_b_entry_mode") if raw_tr is not None else None,
            nxt_raw.get("track_b_entry_mode"),
            spec.track_b_entry_mode if spec is not None else None,
            default=TrackBEntryMode.AT_TRANSITION_START,
        )
        cf_curve = _resolve_enum(
            CrossfaderCurve,
            raw_tr.get("crossfader_curve") if raw_tr is not None else None,
            spec.crossfader_curve if spec is not None else None,
            default=CrossfaderCurve.AUTO,
        )
        cf_speed = _resolve_enum(
            CrossfaderSpeed,
            raw_tr.get("crossfader_speed") if raw_tr is not None else None,
            spec.crossfader_speed if spec is not None else None,
            default=CrossfaderSpeed.AUTO,
        )

        cf_beats: float | None
        if raw_tr is not None and "crossfader_beats" in raw_tr:
            cf_beats = (
                float(raw_tr["crossfader_beats"])
                if raw_tr["crossfader_beats"] is not None
                else None
            )
        elif spec is not None:
            cf_beats = float(spec.crossfader_beats) if spec.crossfader_beats is not None else None
        else:
            cf_beats = None

        safe_bpm = target_bpm if target_bpm > 0.0 else 136.0
        safe_bars = max(1, transition_bars)
        overlap_n, beat_n, _, downbeat_samples = compute_transition_grid(safe_bpm, safe_bars, sr=sr)
        swap_sample = compute_swap_sample(overlap_n, downbeat_samples)

        if raw_tr is not None and raw_tr.get("swap_sec") is not None:
            swap_sec = float(raw_tr["swap_sec"])
        elif nxt_raw.get("swap_sec") is not None:
            swap_sec = float(nxt_raw["swap_sec"])
        else:
            swap_sec = min(end_sec, max(start_sec, start_sec + (swap_sample / float(sr))))

        xf_start_sec: float | None
        xf_end_sec: float | None
        if raw_tr is not None and "xf_start_sec" in raw_tr and "xf_end_sec" in raw_tr:
            xf_start_sec = (
                float(raw_tr["xf_start_sec"]) if raw_tr["xf_start_sec"] is not None else None
            )
            xf_end_sec = float(raw_tr["xf_end_sec"]) if raw_tr["xf_end_sec"] is not None else None
        elif "xf_start_sec" in nxt_raw and "xf_end_sec" in nxt_raw:
            xf_start_sec = (
                float(nxt_raw["xf_start_sec"]) if nxt_raw["xf_start_sec"] is not None else None
            )
            xf_end_sec = float(nxt_raw["xf_end_sec"]) if nxt_raw["xf_end_sec"] is not None else None
        elif (
            cf_curve == CrossfaderCurve.AUTO
            and cf_speed == CrossfaderSpeed.AUTO
            and cf_beats is None
        ):
            xf_start_sec = None
            xf_end_sec = None
        else:
            fade_ms = float(getattr(_cfg, "micro_fade_ms", 10.0))
            fade_n = min(
                max(16, int(round(fade_ms * sr / 1000.0))),
                max(16, swap_sample // 3),
                max(16, (overlap_n - swap_sample) // 3),
            )
            xf_s, xf_e, _ = resolve_crossfader_window(
                overlap_n=overlap_n,
                swap_sample=swap_sample,
                beat_n=beat_n,
                fade_n=fade_n,
                curve=cf_curve,
                speed=cf_speed,
                crossfader_beats=cf_beats,
            )
            xf_start_sec = min(end_sec, max(start_sec, start_sec + (xf_s / float(sr))))
            xf_end_sec = min(end_sec, max(xf_start_sec, start_sec + (xf_e / float(sr))))

        transitions.append(
            {
                "index": idx,
                "track_a_id": cur_t["track_id"],
                "track_b_id": nxt_t["track_id"],
                "track_a_title": cur_t["title"],
                "track_b_title": nxt_t["title"],
                "from_deck": cur_t["deck"],
                "to_deck": nxt_t["deck"],
                "start_sec": round(start_sec, 4),
                "swap_sec": round(swap_sec, 4),
                "end_sec": round(end_sec, 4),
                "cue_in_bar": cue_in_bar,
                "track_b_entry_mode": entry_mode.value,
                "crossfader_curve": cf_curve.value,
                "crossfader_speed": cf_speed.value,
                "crossfader_beats": cf_beats,
                "xf_start_sec": round(xf_start_sec, 4) if xf_start_sec is not None else None,
                "xf_end_sec": round(xf_end_sec, 4) if xf_end_sec is not None else None,
                "base_transition": base_transition,
                "fx_overlays": fx_overlays,
                "sampler_events": sampler_events,
                "target_bpm": target_bpm,
                "transition_bars": transition_bars,
                "camelot_distance": camelot_distance,
                "notes": notes,
            }
        )

    return {
        "project_name": state.project_name,
        "ready": True,
        "reason": None,
        "audio_url": audio_sources[0]["url"],
        "audio_sources": audio_sources,
        "duration_sec": round(duration_sec, 4),
        "profile": manifest_dict.get("profile") if manifest_dict else None,
        "integrated_lufs": manifest_dict.get("integrated_lufs") if manifest_dict else None,
        "true_peak_dbtp": manifest_dict.get("true_peak_dbtp") if manifest_dict else None,
        "timeline": timeline,
        "transitions": transitions,
        "sampler_events": [ev.model_dump(mode="json") for ev in mix_plan.sampler_events]
        if mix_plan is not None
        else [],
    }
