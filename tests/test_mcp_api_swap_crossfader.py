"""Tests for Milestone M2: MCP Server & FastAPI Routes for R2 (Track B Entry at swap_sample) and R3 (Crossfader Curve/Speed)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from dijay import SAMPLE_RATE
from dijay.analysis.dossier import analyze_project
from dijay.api.routes.plan import _enrich_plan_suggestions
from dijay.api.server import create_app
from dijay.config import DijaySettings, ProjectPaths
from dijay.ingest.audit import audit_track
from dijay.ingest.decoder import decode_track
from dijay.ingest.downloader import compute_sha256
from dijay.mcp.server import (
    _needs_full_render,
    dijay_check_pair,
    dijay_list_fx_catalog,
    dijay_qc_transition,
    dijay_render_master,
    dijay_render_preview,
    dijay_set_mix_plan,
    dijay_set_sampler_events,
    dijay_suggest_order,
    dijay_update_transition,
)
from dijay.mixer.transitions import (
    compute_swap_sample,
    compute_transition_grid,
    resolve_crossfader_window,
)
from dijay.models import (
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    CueCandidate,
    FxOverlayType,
    MixPlan,
    PlannerMode,
    ProjectState,
    SamplerAnchor,
    SamplerSoundType,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackAudit,
    TrackBEntryMode,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    atomic_write_json,
    save_project,
)
from dijay.planner.sequencer import build_mix_plan
from tests.e2e import conftest as e2e_conftest
from tests.e2e import synth_audio


def _synth_stereo_audio(
    duration_sec: float = 4.0, sr: int = SAMPLE_RATE, freq_hz: float = 110.0
) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_period = 60.0 / 136.0
    beat_phase = np.mod(t, beat_period)
    kick = (
        0.45
        * np.exp(-beat_phase * 25.0)
        * np.sin(2.0 * np.pi * (55.0 + 80.0 * np.exp(-beat_phase * 40.0)) * beat_phase)
    )
    tone = 0.22 * np.sin(2.0 * np.pi * freq_hz * t) + 0.12 * np.sin(2.0 * np.pi * 1000.0 * t)
    mono = (kick + tone).astype(np.float32)
    return np.stack([mono, mono], axis=0)


def _make_analyzed_project(
    projects_dir: Path,
    project_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    settings = DijaySettings(projects_dir=projects_dir)
    paths = settings.get_project_paths(project_name)
    paths.ensure_dirs()
    records: dict[str, TrackRecord] = {}
    info: dict[str, dict[str, Any]] = {}

    for spec in specs:
        res = synth_audio.generate_synthetic_track(spec)
        raw_wav = paths.raw_dir / f"{spec.track_id}.wav"
        sf.write(str(raw_wav), res.mix.T, res.sample_rate, subtype="FLOAT")
        sha = compute_sha256(raw_wav)
        meta = TrackMeta(
            track_id=spec.track_id,
            source_url_or_path=str(raw_wav),
            source_type=SourceType.LOCAL,
            extractor="local_file",
            original_ext="wav",
            title=spec.track_id,
            duration_sec=res.duration_sec,
            sha256=sha,
            raw_path=f"raw/{spec.track_id}.wav",
        )
        audit = audit_track(paths=paths, meta=meta, settings=settings)
        audit = decode_track(paths=paths, meta=meta, audit=audit, settings=settings)
        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sbuf in res.stems.items():
            sf.write(str(stems_dir / f"{sname}.wav"), sbuf.T, res.sample_rate, subtype="FLOAT")
        records[spec.track_id] = TrackRecord(
            track_id=spec.track_id,
            status=TrackStatus.DECODED,
            meta=meta,
            audit=audit,
        )
        info[spec.track_id] = {"sha256": sha, "result": res}

    save_project(paths.project_json, ProjectState(project_name=project_name, tracks=records))
    analyze_project(project_name, mode="local_cpu", projects_dir=projects_dir)
    return paths.root, info


def _seed_api_project(
    projects_dir: Path,
    project_name: str,
    *,
    num_tracks: int = 3,
    bpm_list: list[float] | None = None,
    cue_out_bars: list[int] | None = None,
    cue_in_bars: list[int] | None = None,
    transition_bars: int = 8,
    bars: int = 32,
) -> tuple[ProjectPaths, MixPlan, dict[str, dict[str, Any]]]:
    cfg = DijaySettings(projects_dir=projects_dir)
    paths = cfg.get_project_paths(project_name)
    paths.ensure_dirs()

    tracks: dict[str, TrackRecord] = {}
    dossiers: dict[str, TrackDossier] = {}
    structures: dict[str, dict[str, Any]] = {}
    track_ids: list[str] = []

    for i in range(num_tracks):
        tid = f"t{i}"
        track_ids.append(tid)
        bpm = float(bpm_list[i]) if bpm_list and i < len(bpm_list) else 136.0 + i * 0.5
        bar_sec = 4.0 * 60.0 / bpm
        audio = _synth_stereo_audio(duration_sec=4.0, freq_hz=110.0 + 30.0 * i)
        raw_path = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw_path), audio.T, SAMPLE_RATE, subtype="FLOAT")
        sha = compute_sha256(raw_path)

        decoded_path = paths.decoded_wav_for(tid)
        sf.write(str(decoded_path), (audio * 0.5).T, SAMPLE_RATE, subtype="FLOAT")
        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname in ("drums", "bass", "vocals", "other"):
            sf.write(str(stems_dir / f"{sname}.wav"), (audio * 0.25).T, SAMPLE_RATE, subtype="FLOAT")

        camelot = ["8A", "9A", "10A", "11A"][i % 4]
        dossier = TrackDossier(
            track_id=tid,
            title=f"Track {i + 1}",
            bpm=bpm,
            raw_bpm=bpm,
            camelot=camelot,
            musical_key="A minor",
            key_strength=0.88,
            duration_sec=round(bars * bar_sec, 4),
            energy_avg_db=-13.5,
            energy_peak_db=-7.5,
            source_tier=SourceTier.LOSSLESS_VERIFIED,
            segments=[
                SegmentInfo(
                    label="intro",
                    start_sec=0.0,
                    end_sec=8 * bar_sec,
                    start_bar=1,
                    end_bar=8,
                    kick_bass_energy=0.2,
                    vocal_density=0.7 if i == 1 else 0.0,
                ),
                SegmentInfo(
                    label="drop",
                    start_sec=8 * bar_sec,
                    end_sec=24 * bar_sec,
                    start_bar=9,
                    end_bar=24,
                    kick_bass_energy=0.95,
                    vocal_density=0.0,
                ),
                SegmentInfo(
                    label="outro",
                    start_sec=24 * bar_sec,
                    end_sec=bars * bar_sec,
                    start_bar=25,
                    end_bar=bars,
                    kick_bass_energy=0.35,
                    vocal_density=0.0,
                ),
            ],
            clean_exit_cues=[
                CueCandidate(
                    bar=25,
                    time_sec=round(24 * bar_sec, 4),
                    segment_label="outro",
                    vocal_active=False,
                    score=0.9,
                    reason="Clean outro downbeat",
                )
            ],
            clean_entry_cues=[
                CueCandidate(
                    bar=1,
                    time_sec=0.0,
                    segment_label="intro",
                    vocal_active=False,
                    score=0.95,
                    reason="Clean intro bar 1",
                )
            ],
        )
        dossiers[tid] = dossier
        dossier_path = paths.analysis_json_for(sha, "dossier")
        dossier_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dossier_path, dossier)

        structure_doc = {
            "track_id": tid,
            "bpm": bpm,
            "beats": [round(k * bar_sec / 4.0, 4) for k in range(bars * 4)],
            "downbeats": [round(k * bar_sec, 4) for k in range(bars)],
            "segments": [
                {"label": s.label, "start": s.start_sec, "end": s.end_sec} for s in dossier.segments
            ],
        }
        structures[tid] = structure_doc
        atomic_write_json(paths.analysis_json_for(sha, "structure"), structure_doc)

        meta = TrackMeta(
            track_id=tid,
            source_url_or_path=str(raw_path),
            source_type=SourceType.LOCAL,
            extractor="local_file",
            original_ext="wav",
            title=f"Track {i + 1}",
            duration_sec=dossier.duration_sec,
            sha256=sha,
            raw_path=f"raw/{tid}.wav",
        )
        audit = TrackAudit(
            track_id=tid,
            sha256=sha,
            source_type=SourceType.LOCAL,
            source_tier=SourceTier.LOSSLESS_VERIFIED,
            needs_apollo=False,
            codec="pcm_f32le",
            container_ext="wav",
            sample_rate_hz=SAMPLE_RATE,
            channels=2,
            duration_sec=dossier.duration_sec,
            spectral_cutoff_hz=20000.0,
            integrated_lufs=-13.0,
            true_peak_dbtp=-1.0,
            headroom_gain_db=-3.0,
            decoded_true_peak_dbtp=-4.0,
            decoded_sample_rate_hz=SAMPLE_RATE,
            decoded_subtype="FLOAT",
            raw_path=f"raw/{tid}.wav",
            decoded_path=f"decoded/{tid}.wav",
            spectrogram_path=f"cache/{sha}/spectrogram.png",
        )
        tracks[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=meta,
            audit=audit,
            analysis_sha256=sha,
        )

    transitions: list[TransitionSpec] = []
    for idx in range(num_tracks - 1):
        co = cue_out_bars[idx] if cue_out_bars and idx < len(cue_out_bars) else 24
        ci = cue_in_bars[idx] if cue_in_bars and idx < len(cue_in_bars) else 1
        target_bpm = dossiers[track_ids[idx + 1]].bpm
        transitions.append(
            TransitionSpec(
                index=idx,
                track_a_id=track_ids[idx],
                track_b_id=track_ids[idx + 1],
                base_transition=(
                    BaseTransitionType.BASS_SWAP
                    if idx % 2 == 0
                    else BaseTransitionType.VIRTUAL_EXTENDED_MIX
                ),
                fx_overlays=[FxOverlayType.FILTER_SWEEP],
                cue_out_bar=co,
                cue_in_bar=ci,
                transition_bars=transition_bars,
                target_bpm=target_bpm,
                bpm_stretch_a_pct=round(
                    (target_bpm - dossiers[track_ids[idx]].bpm)
                    / dossiers[track_ids[idx]].bpm
                    * 100.0,
                    2,
                ),
                bpm_stretch_b_pct=0.0,
                camelot_distance=1,
            )
        )

    plan = MixPlan(
        project_name=project_name,
        mode=PlannerMode.PEAK_PARTY,
        track_order=track_ids,
        transitions=transitions,
    )
    atomic_write_json(paths.mix_plan_json, plan)
    save_project(
        paths.project_json,
        ProjectState(
            project_name=project_name,
            tracks=tracks,
            mix_plan_path=str(paths.mix_plan_json),
        ),
    )
    return paths, plan, structures


# ---------------------------------------------------------------------------
# 1. MCP Server R2/R3 Tests
# ---------------------------------------------------------------------------


def test_mcp_catalog_check_pair_and_suggest_order_r2_r3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cat = dijay_list_fx_catalog()
    # Existing 4 keys intact
    assert {b["id"] for b in cat["base_transitions"]} == {b.value for b in BaseTransitionType}
    assert {f["id"] for f in cat["fx_overlays"]} == {f.value for f in FxOverlayType}
    assert {s["id"] for s in cat["sampler_sounds"]} == {s.value for s in SamplerSoundType}
    assert cat["sampler_anchors"] == [a.value for a in SamplerAnchor]

    # New R2/R3 catalog keys
    assert {m["id"] for m in cat["track_b_entry_modes"]} == {m.value for m in TrackBEntryMode}
    assert len(cat["track_b_entry_modes"]) == 3
    for entry in cat["track_b_entry_modes"]:
        assert entry["label"] and entry["description"]

    assert {c["id"] for c in cat["crossfader_curves"]} == {c.value for c in CrossfaderCurve}
    assert len(cat["crossfader_curves"]) == 6
    for entry in cat["crossfader_curves"]:
        assert entry["label"] and entry["description"]

    assert {s["id"] for s in cat["crossfader_speeds"]} == {s.value for s in CrossfaderSpeed}
    assert len(cat["crossfader_speeds"]) == 6
    for entry in cat["crossfader_speeds"]:
        assert entry["label"] and entry["description"]

    assert cat["crossfader_beats"]["gt"] == 0.0
    assert cat["crossfader_beats"]["le"] == 64.0
    assert cat["crossfader_beats"]["bounds"] == "(0, 64]"

    projects_dir = tmp_path / "projects"
    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_dir))
    paths, _plan, _ = _seed_api_project(projects_dir, "mcp_pair_proj", num_tracks=2)

    pair = dijay_check_pair("mcp_pair_proj", "t0", "t1")
    assert pair["recommended_track_b_entry_mode"] in {m.value for m in TrackBEntryMode}
    assert pair["recommended_crossfader_curve"] in {c.value for c in CrossfaderCurve}
    assert pair["recommended_crossfader_speed"] in {s.value for s in CrossfaderSpeed}
    assert "recommended_crossfader_beats" in pair
    assert any("vocal" in r.lower() or "start_zero_at_swap" in r.lower() or "cue_in_at_swap" in r.lower() for r in pair["reasons"])

    suggested = dijay_suggest_order("mcp_pair_proj", mode="peak_party")
    assert len(suggested["transitions"]) == 1
    tr0 = suggested["transitions"][0]
    assert tr0["track_b_entry_mode"] == TrackBEntryMode.AT_TRANSITION_START.value
    assert tr0["crossfader_curve"] == CrossfaderCurve.AUTO.value
    assert tr0["crossfader_speed"] == CrossfaderSpeed.AUTO.value
    assert tr0["crossfader_beats"] is None
    sugg_ids = {s["id"] for s in tr0["suggestions"]}
    assert {"swap_cue_in_entry", "cold_start_0s"}.issubset(sugg_ids)


def test_mcp_update_transition_set_mix_plan_and_sampler_preservation_r2_r3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    projects_dir = tmp_path / "projects"
    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_dir))
    paths, plan, _ = _seed_api_project(
        projects_dir,
        "mcp_r2_r3_proj",
        num_tracks=3,
        cue_out_bars=[20, 20],
        cue_in_bars=[1, 1],
        transition_bars=8,
    )

    # 1. Valid R2/R3 update via dijay_update_transition
    upd = dijay_update_transition(
        "mcp_r2_r3_proj",
        index=0,
        track_b_entry_mode="cue_in_at_swap",
        crossfader_curve="fast_slam",
        crossfader_speed="slam",
        crossfader_beats=2.0,
    )
    assert upd["updated"] is True
    tr0 = upd["transition"]
    assert tr0["track_b_entry_mode"] == "cue_in_at_swap"
    assert tr0["crossfader_curve"] == "fast_slam"
    assert tr0["crossfader_speed"] == "slam"
    assert tr0["crossfader_beats"] == pytest.approx(2.0)

    # 2. Omitted R2/R3 params preserve existing values
    upd_notes = dijay_update_transition("mcp_r2_r3_proj", index=0, notes="Preserve R2/R3")
    tr0_after = upd_notes["transition"]
    assert tr0_after["track_b_entry_mode"] == "cue_in_at_swap"
    assert tr0_after["crossfader_curve"] == "fast_slam"
    assert tr0_after["crossfader_speed"] == "slam"
    assert tr0_after["crossfader_beats"] == pytest.approx(2.0)

    # 3. dijay_set_sampler_events preserves R2/R3 fields
    ev_res = dijay_set_sampler_events(
        "mcp_r2_r3_proj",
        sampler_events=[{"sound": "airhorn", "anchor": "swap", "beat_offset": 0.0}],
        transition_index=0,
    )
    assert ev_res["updated"] is True
    persisted = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    assert persisted.transitions[0].track_b_entry_mode == TrackBEntryMode.CUE_IN_AT_SWAP
    assert persisted.transitions[0].crossfader_curve == CrossfaderCurve.FAST_SLAM
    assert persisted.transitions[0].crossfader_speed == CrossfaderSpeed.SLAM
    assert persisted.transitions[0].crossfader_beats == pytest.approx(2.0)

    # 4. clear_crossfader_beats=True resets crossfader_beats to None
    upd_clear = dijay_update_transition(
        "mcp_r2_r3_proj",
        index=0,
        clear_crossfader_beats=True,
    )
    assert upd_clear["transition"]["crossfader_beats"] is None
    assert upd_clear["transition"]["crossfader_curve"] == "fast_slam"

    # 5. Atomic rejection on invalid inputs & middle-track overlap
    before_bytes = paths.mix_plan_json.read_bytes()

    with pytest.raises(ValueError):
        dijay_update_transition("mcp_r2_r3_proj", index=0, track_b_entry_mode="invalid_mode")
    assert paths.mix_plan_json.read_bytes() == before_bytes

    with pytest.raises(ValueError):
        dijay_update_transition("mcp_r2_r3_proj", index=0, crossfader_curve="bad_curve")
    assert paths.mix_plan_json.read_bytes() == before_bytes

    with pytest.raises(ValueError):
        dijay_update_transition("mcp_r2_r3_proj", index=0, crossfader_speed="warp_9")
    assert paths.mix_plan_json.read_bytes() == before_bytes

    for bad_beats in (0.0, -1.0, 64.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            dijay_update_transition("mcp_r2_r3_proj", index=0, crossfader_beats=bad_beats)
        assert paths.mix_plan_json.read_bytes() == before_bytes

    with pytest.raises(ValueError):
        dijay_update_transition(
            "mcp_r2_r3_proj",
            index=0,
            crossfader_beats=4.0,
            clear_crossfader_beats=True,
        )
    assert paths.mix_plan_json.read_bytes() == before_bytes

    # Middle-track overlap violation under cue_in_at_swap (tr0 cue_in_bar=1, 4 post-swap bars -> min_out=5)
    with pytest.raises(ValueError, match="overlaps"):
        dijay_update_transition("mcp_r2_r3_proj", index=1, cue_out_bar=4)
    assert paths.mix_plan_json.read_bytes() == before_bytes

    # Under start_zero_at_swap with structures.downbeats: cue_out_bar=3 (< 4 post-swap bars) overlaps!
    upd_sz = dijay_update_transition(
        "mcp_r2_r3_proj",
        index=0,
        track_b_entry_mode="start_zero_at_swap",
        cue_in_bar=10,
    )
    assert upd_sz["transition"]["track_b_entry_mode"] == "start_zero_at_swap"
    before_sz = paths.mix_plan_json.read_bytes()
    with pytest.raises(ValueError, match="overlaps"):
        dijay_update_transition("mcp_r2_r3_proj", index=1, cue_out_bar=3)
    assert paths.mix_plan_json.read_bytes() == before_sz

    # dijay_set_mix_plan rejects overlap & invalid R2/R3 (including bool crossfader_beats) atomically
    bad_plan_dict = json.loads(paths.mix_plan_json.read_text(encoding="utf-8"))
    bad_plan_dict["transitions"][1]["cue_out_bar"] = 3
    with pytest.raises(ValueError, match="overlaps"):
        dijay_set_mix_plan("mcp_r2_r3_proj", bad_plan_dict)
    assert paths.mix_plan_json.read_bytes() == before_sz

    for bad_bool in (True, False):
        bool_plan_dict = json.loads(paths.mix_plan_json.read_text(encoding="utf-8"))
        bool_plan_dict["transitions"][0]["crossfader_beats"] = bad_bool
        with pytest.raises(ValueError, match="boolean"):
            dijay_set_mix_plan("mcp_r2_r3_proj", bool_plan_dict)
        assert paths.mix_plan_json.read_bytes() == before_sz

    sugg_bool_plan = json.loads(paths.mix_plan_json.read_text(encoding="utf-8"))
    sugg_bool_plan["transitions"][0]["suggestions"] = [
        {"id": "s_bad", "base_transition": "bass_swap", "crossfader_beats": True}
    ]
    with pytest.raises(ValueError, match="boolean"):
        dijay_set_mix_plan("mcp_r2_r3_proj", sugg_bool_plan)
    assert paths.mix_plan_json.read_bytes() == before_sz

    # dijay_set_mix_plan round-trips valid R2/R3 fields
    good_plan_dict = json.loads(paths.mix_plan_json.read_text(encoding="utf-8"))
    good_plan_dict["transitions"][0]["crossfader_curve"] = "sharp_cut"
    good_plan_dict["transitions"][0]["crossfader_speed"] = "instant"
    saved = dijay_set_mix_plan("mcp_r2_r3_proj", good_plan_dict)
    assert saved["saved"] is True
    assert saved["transitions"][0]["crossfader_curve"] == "sharp_cut"
    assert saved["transitions"][0]["crossfader_speed"] == "instant"


def test_mcp_preview_qc_render_master_and_stdio_r2_r3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    projects_dir = tmp_path / "projects"
    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_dir))

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="m_a", bpm=134.0, bars=32, camelot="8A", seed=201),
        synth_audio.SyntheticTrackSpec(track_id="m_b", bpm=136.0, bars=32, camelot="9A", seed=202),
    ]
    proj_dir, _ = _make_analyzed_project(projects_dir, "mcp_audio_r2_r3", specs)
    plan = build_mix_plan("mcp_audio_r2_r3", mode="peak_party", projects_dir=projects_dir)
    assert len(plan.transitions) == 1

    # 1. cue_in_at_swap + fast_slam + slam -> preview & QC pass
    upd1 = dijay_update_transition(
        "mcp_audio_r2_r3",
        index=0,
        base_transition="bass_swap",
        track_b_entry_mode="cue_in_at_swap",
        crossfader_curve="fast_slam",
        crossfader_speed="slam",
    )
    assert upd1["transition"]["track_b_entry_mode"] == "cue_in_at_swap"

    prev1 = dijay_render_preview("mcp_audio_r2_r3", index=0)
    assert prev1["track_b_entry_mode"] == "cue_in_at_swap"
    assert prev1["swap_sec"] is not None
    assert prev1["xf_start_sec"] is not None and prev1["xf_end_sec"] is not None
    assert prev1["xf_start_sec"] < prev1["xf_end_sec"] <= prev1["swap_sec"]

    qc1 = dijay_qc_transition("mcp_audio_r2_r3", index=0)
    assert qc1["passed"] is True, qc1

    # 2. start_zero_at_swap + sharp_cut + instant -> preview & QC pass
    dijay_update_transition(
        "mcp_audio_r2_r3",
        index=0,
        track_b_entry_mode="start_zero_at_swap",
        crossfader_curve="sharp_cut",
        crossfader_speed="instant",
    )
    prev2 = dijay_render_preview("mcp_audio_r2_r3", index=0)
    assert prev2["track_b_entry_mode"] == "start_zero_at_swap"
    qc2 = dijay_qc_transition("mcp_audio_r2_r3", index=0)
    assert qc2["passed"] is True, qc2

    # 3. dijay_render_master + staleness check after R2/R3 update
    mast1 = dijay_render_master("mcp_audio_r2_r3", profile="pa_club", ab=False)
    assert Path(mast1["pa_wav_path"]).is_file()
    timeline_doc = json.loads((proj_dir / "exports" / "mix_timeline.json").read_text(encoding="utf-8"))
    assert timeline_doc["transitions"][0]["track_b_entry_mode"] == "start_zero_at_swap"
    assert timeline_doc["transitions"][0]["crossfader_curve"] == "sharp_cut"
    assert timeline_doc["transitions"][0]["crossfader_speed"] == "instant"
    assert timeline_doc["transitions"][0]["xf_start_sec"] is not None

    cfg = DijaySettings(projects_dir=projects_dir)
    paths = cfg.get_project_paths("mcp_audio_r2_r3")
    state = ProjectState.model_validate_json(paths.project_json.read_text(encoding="utf-8"))
    unm_wav = proj_dir / "exports" / "mix_unmastered_f32.wav"
    m1 = unm_wav.stat().st_mtime_ns

    time.sleep(0.02)
    dijay_update_transition(
        "mcp_audio_r2_r3",
        index=0,
        crossfader_curve="equal_power",
        crossfader_speed="medium",
        crossfader_beats=6.0,
    )
    assert _needs_full_render(paths, state) is True
    mast2 = dijay_render_master("mcp_audio_r2_r3", profile="pa_club", ab=False)
    assert Path(mast2["pa_wav_path"]).is_file()
    assert unm_wav.stat().st_mtime_ns > m1
    timeline_doc2 = json.loads((proj_dir / "exports" / "mix_timeline.json").read_text(encoding="utf-8"))
    assert timeline_doc2["transitions"][0]["crossfader_curve"] == "equal_power"
    assert timeline_doc2["transitions"][0]["crossfader_speed"] == "medium"
    assert timeline_doc2["transitions"][0]["crossfader_beats"] == pytest.approx(6.0)

    # 4. Stdio DijayMCPClient schema & round-trip
    env = {
        **os.environ,
        "DIJAY_PROJECTS_DIR": str(projects_dir),
        "DIJAY_OPEN_BROWSER": "0",
    }
    params = e2e_conftest.mcp_stdio_params(env)
    with e2e_conftest.DijayMCPClient(params, timeout=90.0) as client:
        t_upd = client.require_tool("dijay_update_transition")
        props = t_upd.get("inputSchema", {}).get("properties", {})
        for key in (
            "track_b_entry_mode",
            "crossfader_curve",
            "crossfader_speed",
            "crossfader_beats",
            "clear_crossfader_beats",
        ):
            assert key in props, f"Missing {key} in dijay_update_transition inputSchema"

        r_cat = client.call_tool("dijay_list_fx_catalog", {})
        assert not r_cat.is_error
        assert len(r_cat.data["track_b_entry_modes"]) == 3
        assert len(r_cat.data["crossfader_curves"]) == 6
        assert len(r_cat.data["crossfader_speeds"]) == 6

        r_upd = client.call_tool(
            "dijay_update_transition",
            {
                "project": "mcp_audio_r2_r3",
                "index": 0,
                "track_b_entry_mode": "cue_in_at_swap",
                "crossfader_curve": "smooth_cosine",
                "crossfader_speed": "slow",
                "clear_crossfader_beats": True,
            },
        )
        assert not r_upd.is_error
        assert r_upd.data["transition"]["track_b_entry_mode"] == "cue_in_at_swap"
        assert r_upd.data["transition"]["crossfader_curve"] == "smooth_cosine"
        assert r_upd.data["transition"]["crossfader_speed"] == "slow"
        assert r_upd.data["transition"]["crossfader_beats"] is None

        r_bad = client.call_tool(
            "dijay_update_transition",
            {
                "project": "mcp_audio_r2_r3",
                "index": 0,
                "crossfader_beats": 0.0,
            },
        )
        assert r_bad.is_error

        plan_bytes_before_stdio = paths.mix_plan_json.read_bytes()
        for bad_bool in (True, False):
            r_bool = client.call_tool(
                "dijay_update_transition",
                {
                    "project": "mcp_audio_r2_r3",
                    "index": 0,
                    "crossfader_beats": bad_bool,
                },
            )
            assert r_bool.is_error, f"Expected is_error=True for crossfader_beats={bad_bool!r}"
            assert paths.mix_plan_json.read_bytes() == plan_bytes_before_stdio

            bad_plan = json.loads(plan_bytes_before_stdio.decode("utf-8"))
            bad_plan["transitions"][0]["crossfader_beats"] = bad_bool
            r_set_bool = client.call_tool(
                "dijay_set_mix_plan",
                {
                    "project": "mcp_audio_r2_r3",
                    "plan": bad_plan,
                },
            )
            assert r_set_bool.is_error, (
                f"Expected is_error=True for dijay_set_mix_plan crossfader_beats={bad_bool!r}"
            )
            assert paths.mix_plan_json.read_bytes() == plan_bytes_before_stdio


# ---------------------------------------------------------------------------
# 2. FastAPI Plan Routes R2/R3 Tests
# ---------------------------------------------------------------------------


def test_api_plan_patch_get_put_check_pair_and_422_atomicity_r2_r3(tmp_path: Path) -> None:
    paths, plan, structures = _seed_api_project(
        tmp_path,
        "api_plan_r2_r3",
        num_tracks=3,
        cue_out_bars=[20, 20],
        cue_in_bars=[1, 1],
        transition_bars=8,
    )
    app = create_app(open_browser=False, projects_dir=tmp_path)

    # Verify _enrich_plan_suggestions respects compute_next_min_cue_out_bar for at_swap
    plan_at_swap = plan.model_copy(
        update={
            "transitions": [
                plan.transitions[0].model_copy(
                    update={"track_b_entry_mode": TrackBEntryMode.CUE_IN_AT_SWAP}
                ),
                plan.transitions[1],
            ]
        }
    )
    from dijay.api.deps import load_all_dossiers_and_structures
    from dijay.models import load_project

    st = load_project(paths.project_json)
    dossiers, loaded_structs = load_all_dossiers_and_structures(paths, st)
    enriched = _enrich_plan_suggestions(plan_at_swap, dossiers, loaded_structs)
    sugg_ids = {s.id for s in enriched.transitions[0].suggestions}
    assert {"swap_cue_in_entry", "cold_start_0s"}.issubset(sugg_ids)

    with TestClient(app) as client:
        # 1. GET /plan returns R2/R3 defaults + enriched suggestions
        r_get = client.get("/api/projects/api_plan_r2_r3/plan")
        assert r_get.status_code == 200
        g_data = r_get.json()
        assert g_data["transitions"][0]["track_b_entry_mode"] == "transition_start"
        assert g_data["transitions"][0]["crossfader_curve"] == "auto"
        assert g_data["transitions"][0]["crossfader_speed"] == "auto"
        assert g_data["transitions"][0]["crossfader_beats"] is None
        assert {"swap_cue_in_entry", "cold_start_0s"}.issubset(
            {s["id"] for s in g_data["transitions"][0]["suggestions"]}
        )

        # 2. POST /plan/check-pair returns R2/R3 recommendations
        r_pair = client.post(
            "/api/projects/api_plan_r2_r3/plan/check-pair",
            json={"track_a_id": "t0", "track_b_id": "t1"},
        )
        assert r_pair.status_code == 200
        pair_data = r_pair.json()
        assert pair_data["recommended_track_b_entry_mode"] in {m.value for m in TrackBEntryMode}
        assert pair_data["recommended_crossfader_curve"] in {c.value for c in CrossfaderCurve}
        assert pair_data["recommended_crossfader_speed"] in {s.value for s in CrossfaderSpeed}
        assert "recommended_crossfader_beats" in pair_data

        # 3. PATCH /plan/transitions/0 valid R2/R3 update
        r_p1 = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={
                "track_b_entry_mode": "cue_in_at_swap",
                "crossfader_curve": "fast_slam",
                "crossfader_speed": "slam",
                "crossfader_beats": 1.5,
            },
        )
        assert r_p1.status_code == 200
        tr0 = r_p1.json()["transition"]
        assert tr0["track_b_entry_mode"] == "cue_in_at_swap"
        assert tr0["crossfader_curve"] == "fast_slam"
        assert tr0["crossfader_speed"] == "slam"
        assert tr0["crossfader_beats"] == pytest.approx(1.5)

        # 4. Partial PATCH omitting crossfader_beats preserves 1.5
        r_p2 = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"notes": "Partial patch"},
        )
        assert r_p2.status_code == 200
        assert r_p2.json()["transition"]["crossfader_beats"] == pytest.approx(1.5)

        # 5. Explicit {"crossfader_beats": null} clears crossfader_beats to None
        r_p3 = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"crossfader_beats": None},
        )
        assert r_p3.status_code == 200
        assert r_p3.json()["transition"]["crossfader_beats"] is None
        assert r_p3.json()["transition"]["crossfader_curve"] == "fast_slam"

        # 6. PUT /plan round-trips R2/R3 fields
        put_payload = client.get("/api/projects/api_plan_r2_r3/plan").json()
        put_payload["transitions"][0]["crossfader_curve"] = "sharp_cut"
        put_payload["transitions"][0]["crossfader_speed"] = "instant"
        r_put = client.put("/api/projects/api_plan_r2_r3/plan", json=put_payload)
        assert r_put.status_code == 200
        assert r_put.json()["transitions"][0]["crossfader_curve"] == "sharp_cut"
        assert r_put.json()["transitions"][0]["crossfader_speed"] == "instant"

        # 7. 422 atomicity checks
        before_bytes = paths.mix_plan_json.read_bytes()

        for bad_body in (
            {"track_b_entry_mode": "invalid_entry"},
            {"crossfader_curve": "invalid_curve"},
            {"crossfader_speed": "invalid_speed"},
            {"crossfader_beats": 0},
            {"crossfader_beats": -1.5},
            {"crossfader_beats": 65.0},
            {"crossfader_beats": True},
            {"crossfader_beats": False},
            {
                "suggestions": [
                    {"id": "s_bad", "base_transition": "bass_swap", "crossfader_beats": True}
                ]
            },
        ):
            r_bad = client.patch(
                "/api/projects/api_plan_r2_r3/plan/transitions/0",
                json=bad_body,
            )
            assert r_bad.status_code == 422, f"Expected 422 for {bad_body}, got {r_bad.status_code}"
            assert paths.mix_plan_json.read_bytes() == before_bytes

        # Non-standard raw JSON NaN/Infinity/-Infinity returns 422 (never 500) and stays atomic
        for raw_nonfinite in (
            b'{"crossfader_beats": NaN}',
            b'{"crossfader_beats": Infinity}',
            b'{"crossfader_beats": -Infinity}',
        ):
            r_nf = client.patch(
                "/api/projects/api_plan_r2_r3/plan/transitions/0",
                content=raw_nonfinite,
                headers={"content-type": "application/json"},
            )
            assert r_nf.status_code == 422, f"Expected 422 for {raw_nonfinite!r}, got {r_nf.status_code}"
            assert paths.mix_plan_json.read_bytes() == before_bytes

        # PUT /plan rejects boolean crossfader_beats atomically with 422
        for bad_bool in (True, False):
            bad_put_payload = json.loads(before_bytes.decode("utf-8"))
            bad_put_payload["transitions"][0]["crossfader_beats"] = bad_bool
            r_bad_put = client.put("/api/projects/api_plan_r2_r3/plan", json=bad_put_payload)
            assert r_bad_put.status_code == 422, (
                f"Expected 422 for PUT crossfader_beats={bad_bool!r}, got {r_bad_put.status_code}"
            )
            assert paths.mix_plan_json.read_bytes() == before_bytes

        # Re-verify explicit {"crossfader_beats": null} clears after a numeric set
        r_set_num = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"crossfader_beats": 3.0},
        )
        assert r_set_num.status_code == 200
        assert r_set_num.json()["transition"]["crossfader_beats"] == pytest.approx(3.0)
        r_clr_null = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"crossfader_beats": None},
        )
        assert r_clr_null.status_code == 200
        assert r_clr_null.json()["transition"]["crossfader_beats"] is None
        before_bytes = paths.mix_plan_json.read_bytes()

        # Middle-track overlap under cue_in_at_swap (tr0 cue_in=1 + 4 post_swap = 5)
        r_ov_cue = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/1",
            json={"cue_out_bar": 4},
        )
        assert r_ov_cue.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Middle-track overlap under transition_start (cue_in=1 + 8 = 9)
        r_switch_ts = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"track_b_entry_mode": "transition_start"},
        )
        assert r_switch_ts.status_code == 200
        before_ts = paths.mix_plan_json.read_bytes()
        r_ov_ts = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/1",
            json={"cue_out_bar": 8},
        )
        assert r_ov_ts.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_ts

        # Middle-track overlap under start_zero_at_swap with structures.downbeats
        r_switch_sz = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/0",
            json={"track_b_entry_mode": "start_zero_at_swap", "cue_in_bar": 10},
        )
        assert r_switch_sz.status_code == 200
        before_sz = paths.mix_plan_json.read_bytes()
        r_ov_sz = client.patch(
            "/api/projects/api_plan_r2_r3/plan/transitions/1",
            json={"cue_out_bar": 3},
        )
        assert r_ov_sz.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_sz

        # POST /plan/reorder returns valid R2/R3 defaults and honors compute_next_min_cue_out_bar
        r_reord = client.post(
            "/api/projects/api_plan_r2_r3/plan/reorder",
            json={"track_order": ["t0", "t1", "t2"]},
        )
        assert r_reord.status_code == 200
        reord_trs = r_reord.json()["transitions"]
        assert len(reord_trs) == 2
        assert reord_trs[0]["track_b_entry_mode"] == "transition_start"
        assert reord_trs[0]["crossfader_curve"] == "auto"
        assert reord_trs[0]["crossfader_speed"] == "auto"


# ---------------------------------------------------------------------------
# 3. FastAPI Live Deck Route (`GET /api/projects/{project}/live`) Tests
# ---------------------------------------------------------------------------


def test_api_live_deck_m1_timeline_and_legacy_fallbacks(tmp_path: Path) -> None:
    paths, _plan, _ = _seed_api_project(tmp_path, "live_r2_r3", num_tracks=2)
    wav = _synth_stereo_audio(duration_sec=1.5)
    sf.write(str(paths.exports_dir / "set_final_pa.wav"), wav.T, SAMPLE_RATE, subtype="PCM_16")
    app = create_app(open_browser=False, projects_dir=tmp_path)

    with TestClient(app) as client:
        # Case A: M1 mix_timeline.json with "transitions" (at_swap + slam + crossfader_beats)
        client.patch(
            "/api/projects/live_r2_r3/plan/transitions/0",
            json={
                "cue_in_bar": 5,
                "track_b_entry_mode": "cue_in_at_swap",
                "crossfader_curve": "fast_slam",
                "crossfader_speed": "slam",
                "crossfader_beats": 1.0,
            },
        )
        atomic_write_json(
            paths.exports_dir / "mix_timeline.json",
            {
                "project_name": "live_r2_r3",
                "sample_rate": SAMPLE_RATE,
                "duration_sec": 120.0,
                "tracks": [
                    {
                        "index": 0,
                        "track_id": "t0",
                        "title": "Track 1",
                        "bpm": 136.0,
                        "entry_sec": 0.0,
                        "solo_start_sec": 0.0,
                        "end_sec": 57.0221,
                    },
                    {
                        "index": 1,
                        "track_id": "t1",
                        "title": "Track 2",
                        "bpm": 136.5,
                        "entry_sec": 50.0,
                        "solo_start_sec": 64.0659,
                        "end_sec": 120.0,
                        "swap_sec": 57.0221,
                        "xf_start_sec": 56.5825,
                        "xf_end_sec": 57.0221,
                        "track_b_entry_mode": "cue_in_at_swap",
                    },
                ],
                "transitions": [
                    {
                        "index": 0,
                        "track_a_id": "t0",
                        "track_b_id": "t1",
                        "start_sec": 50.0,
                        "swap_sec": 57.0221,
                        "end_sec": 64.0659,
                        "xf_start_sec": 56.5825,
                        "xf_end_sec": 57.0221,
                        "track_b_entry_mode": "cue_in_at_swap",
                        "crossfader_curve": "fast_slam",
                        "crossfader_speed": "slam",
                        "crossfader_beats": 1.0,
                        "resolved_crossfader_curve": "fast_slam",
                    }
                ],
            },
        )
        r_m1 = client.get("/api/projects/live_r2_r3/live")
        assert r_m1.status_code == 200
        tr_m1 = r_m1.json()["transitions"][0]
        assert tr_m1["cue_in_bar"] == 5
        assert tr_m1["swap_sec"] == pytest.approx(57.0221)
        assert tr_m1["xf_start_sec"] == pytest.approx(56.5825)
        assert tr_m1["xf_end_sec"] == pytest.approx(57.0221)
        assert tr_m1["track_b_entry_mode"] == "cue_in_at_swap"
        assert tr_m1["crossfader_curve"] == "fast_slam"
        assert tr_m1["crossfader_speed"] == "slam"
        assert tr_m1["crossfader_beats"] == pytest.approx(1.0)

        # Case B: M1 mix_timeline.json with AUTO/AUTO/None keeps xf_start_sec=None, xf_end_sec=None
        client.patch(
            "/api/projects/live_r2_r3/plan/transitions/0",
            json={
                "track_b_entry_mode": "transition_start",
                "crossfader_curve": "auto",
                "crossfader_speed": "auto",
                "crossfader_beats": None,
            },
        )
        atomic_write_json(
            paths.exports_dir / "mix_timeline.json",
            {
                "project_name": "live_r2_r3",
                "sample_rate": SAMPLE_RATE,
                "duration_sec": 120.0,
                "tracks": [
                    {
                        "index": 0,
                        "track_id": "t0",
                        "title": "Track 1",
                        "bpm": 136.0,
                        "entry_sec": 0.0,
                        "solo_start_sec": 0.0,
                        "end_sec": 57.0221,
                    },
                    {
                        "index": 1,
                        "track_id": "t1",
                        "title": "Track 2",
                        "bpm": 136.5,
                        "entry_sec": 50.0,
                        "solo_start_sec": 64.0659,
                        "end_sec": 120.0,
                        "swap_sec": 57.0221,
                        "xf_start_sec": None,
                        "xf_end_sec": None,
                        "track_b_entry_mode": "transition_start",
                    },
                ],
                "transitions": [
                    {
                        "index": 0,
                        "track_a_id": "t0",
                        "track_b_id": "t1",
                        "start_sec": 50.0,
                        "swap_sec": 57.0221,
                        "end_sec": 64.0659,
                        "xf_start_sec": None,
                        "xf_end_sec": None,
                        "track_b_entry_mode": "transition_start",
                        "crossfader_curve": "auto",
                        "crossfader_speed": "auto",
                        "crossfader_beats": None,
                        "resolved_crossfader_curve": None,
                    }
                ],
            },
        )
        r_m1_auto = client.get("/api/projects/live_r2_r3/live")
        assert r_m1_auto.status_code == 200
        tr_auto = r_m1_auto.json()["transitions"][0]
        assert tr_auto["swap_sec"] == pytest.approx(57.0221)
        assert tr_auto["xf_start_sec"] is None
        assert tr_auto["xf_end_sec"] is None
        assert tr_auto["track_b_entry_mode"] == "transition_start"

        # Case C: Pre-M1 legacy mix_timeline.json (no "transitions") + legacy mix_plan.json
        legacy_plan_dict = json.loads(paths.mix_plan_json.read_text(encoding="utf-8"))
        for key in ("track_b_entry_mode", "crossfader_curve", "crossfader_speed", "crossfader_beats"):
            legacy_plan_dict["transitions"][0].pop(key, None)
        paths.mix_plan_json.write_text(json.dumps(legacy_plan_dict, indent=2), encoding="utf-8")

        overlap_n, beat_n, _, downbeats = compute_transition_grid(136.5, 8, sr=SAMPLE_RATE)
        swap_sample = compute_swap_sample(overlap_n, downbeats)
        expected_swap_sec = round(50.0 + swap_sample / float(SAMPLE_RATE), 4)

        atomic_write_json(
            paths.exports_dir / "mix_timeline.json",
            {
                "project_name": "live_r2_r3",
                "sample_rate": SAMPLE_RATE,
                "duration_sec": 120.0,
                "tracks": [
                    {
                        "index": 0,
                        "track_id": "t0",
                        "title": "Track 1",
                        "entry_sec": 0.0,
                        "solo_start_sec": 0.0,
                        "end_sec": 57.0221,
                    },
                    {
                        "index": 1,
                        "track_id": "t1",
                        "title": "Track 2",
                        "entry_sec": 50.0,
                        "solo_start_sec": 64.0659,
                        "end_sec": 120.0,
                    },
                ],
            },
        )
        r_leg = client.get("/api/projects/live_r2_r3/live")
        assert r_leg.status_code == 200
        live_leg = r_leg.json()
        # Track BPM falls back to dossier BPM (136.0 / 136.5) when absent in legacy mix_timeline.json
        assert live_leg["timeline"][0]["bpm"] == pytest.approx(136.0)
        assert live_leg["timeline"][1]["bpm"] == pytest.approx(136.5)
        tr_leg = live_leg["transitions"][0]
        assert tr_leg["track_b_entry_mode"] == "transition_start"
        assert tr_leg["crossfader_curve"] == "auto"
        assert tr_leg["crossfader_speed"] == "auto"
        assert tr_leg["crossfader_beats"] is None
        assert tr_leg["xf_start_sec"] is None
        assert tr_leg["xf_end_sec"] is None
        assert tr_leg["swap_sec"] == pytest.approx(expected_swap_sec, abs=1e-4)

        # Case D: Pre-M1 legacy mix_timeline.json + non-AUTO mix_plan.json -> deterministic M1 helper fallback
        client.patch(
            "/api/projects/live_r2_r3/plan/transitions/0",
            json={
                "track_b_entry_mode": "start_zero_at_swap",
                "crossfader_curve": "sharp_cut",
                "crossfader_speed": "instant",
            },
        )
        fade_n = min(
            max(16, int(round(10.0 * SAMPLE_RATE / 1000.0))),
            max(16, swap_sample // 3),
            max(16, (overlap_n - swap_sample) // 3),
        )
        xf_s, xf_e, _ = resolve_crossfader_window(
            overlap_n,
            swap_sample,
            beat_n,
            fade_n,
            CrossfaderCurve.SHARP_CUT,
            CrossfaderSpeed.INSTANT,
            None,
        )
        r_leg_nonauto = client.get("/api/projects/live_r2_r3/live")
        assert r_leg_nonauto.status_code == 200
        tr_na = r_leg_nonauto.json()["transitions"][0]
        assert tr_na["track_b_entry_mode"] == "start_zero_at_swap"
        assert tr_na["crossfader_curve"] == "sharp_cut"
        assert tr_na["crossfader_speed"] == "instant"
        assert tr_na["swap_sec"] == pytest.approx(expected_swap_sec, abs=1e-4)
        assert tr_na["xf_start_sec"] == pytest.approx(
            round(50.0 + xf_s / float(SAMPLE_RATE), 4), abs=1e-4
        )
        assert tr_na["xf_end_sec"] == pytest.approx(
            round(50.0 + xf_e / float(SAMPLE_RATE), 4), abs=1e-4
        )
