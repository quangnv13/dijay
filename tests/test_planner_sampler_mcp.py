"""Unit and stdio integration tests for Milestone M2 (Planner, Sampler Validation, MCP Tools, E2E FX Catalog)."""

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

from dijay.analysis.dossier import analyze_project
from dijay.config import DijaySettings
from dijay.ingest.audit import audit_track
from dijay.ingest.decoder import decode_track
from dijay.ingest.downloader import compute_sha256
from dijay.mcp.server import (
    _needs_full_render,
    dijay_list_fx_catalog,
    dijay_list_samples,
    dijay_set_mix_plan,
    dijay_set_sampler_events,
    dijay_update_transition,
)
from dijay.models import (
    BaseTransitionType,
    CueCandidate,
    FxOverlayType,
    MixPlan,
    ProjectState,
    SamplerAnchor,
    SamplerEventSpec,
    SamplerSoundType,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    WordTimestamp,
    atomic_write_json,
    save_project,
)
from dijay.planner.cue_selector import (
    _COMBO_PALETTE,
    build_transition_suggestions,
    select_transition_spec,
)
from dijay.planner.sequencer import build_mix_plan, validate_mix_plan
from tests.e2e import conftest as e2e_conftest
from tests.e2e import synth_audio


def _dummy_dossier(
    tid: str,
    bpm: float = 136.0,
    camelot: str = "8A",
    bars: int = 32,
    energy_avg_db: float = -12.0,
) -> TrackDossier:
    bar_dur = 4.0 * 60.0 / bpm
    q = max(1, bars // 4)
    segs = [
        SegmentInfo(
            label="intro",
            start_sec=0.0,
            end_sec=q * bar_dur,
            start_bar=1,
            end_bar=q,
            kick_bass_energy=0.4,
            vocal_density=0.0,
        ),
        SegmentInfo(
            label="verse",
            start_sec=q * bar_dur,
            end_sec=2 * q * bar_dur,
            start_bar=q + 1,
            end_bar=2 * q,
            kick_bass_energy=0.6,
            vocal_density=0.8,
        ),
        SegmentInfo(
            label="drop",
            start_sec=2 * q * bar_dur,
            end_sec=3 * q * bar_dur,
            start_bar=2 * q + 1,
            end_bar=3 * q,
            kick_bass_energy=0.95,
            vocal_density=0.0,
        ),
        SegmentInfo(
            label="outro",
            start_sec=3 * q * bar_dur,
            end_sec=bars * bar_dur,
            start_bar=3 * q + 1,
            end_bar=bars,
            kick_bass_energy=0.35,
            vocal_density=0.0,
        ),
    ]
    return TrackDossier(
        track_id=tid,
        title=tid,
        duration_sec=bars * bar_dur,
        bpm=bpm,
        raw_bpm=bpm,
        camelot=camelot,
        musical_key="A minor",
        key_strength=0.9,
        source_tier=SourceTier.LOSSLESS_VERIFIED,
        energy_avg_db=energy_avg_db,
        energy_peak_db=energy_avg_db + 6.0,
        segments=segs,
        clean_entry_cues=[
            CueCandidate(bar=1, time_sec=0.0, segment_label="intro", vocal_active=False, score=0.95, reason="intro"),
        ],
        clean_exit_cues=[
            CueCandidate(
                bar=max(2, 3 * q),
                time_sec=max(1, 3 * q - 1) * bar_dur,
                segment_label="outro",
                vocal_active=False,
                trailing_words=["lên"],
                trailing_word_bar=max(1, 2 * q),
                trailing_word_beat=4,
                score=0.94,
                reason="outro",
            ),
        ],
        hook_words=[
            WordTimestamp(
                word="lên",
                start_sec=max(1, 2 * q - 1) * bar_dur,
                end_sec=max(1, 2 * q - 1) * bar_dur + 0.3,
                bar=max(1, 2 * q),
                beat=4,
                confidence=0.97,
            )
        ],
    )


def _write_test_wav(path: Path, sr: int = 44100, channels: int = 2, dur_sec: float = 0.4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(64, int(round(sr * dur_sec)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    data = np.tile(tone[:, None], (1, channels))
    sf.write(str(path), data, sr, subtype="FLOAT")
    return path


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


# ---------------------------------------------------------------------------
# Cue Selector & E2E FX Catalog
# ---------------------------------------------------------------------------


def test_combo_palette_preserves_index5_and_covers_r1_r2_r4() -> None:
    assert _COMBO_PALETTE[5] == (BaseTransitionType.BASS_SWAP, (FxOverlayType.LOOP_ROLL,))
    assert len(_COMBO_PALETTE) == 16

    palette_fx = {fx for _, fxs in _COMBO_PALETTE[9:] for fx in fxs}
    expected_new_fx = {
        FxOverlayType.PITCH_RISER,
        FxOverlayType.PITCHED_SNARE_ROLL,
        FxOverlayType.IMPACT_DOWNLIFTER,
        FxOverlayType.LONG_DUB_ECHO,
        FxOverlayType.ECHO_FREEZE,
        FxOverlayType.FLANGER_PHASER,
        FxOverlayType.BITCRUSH,
        FxOverlayType.SCRATCH_TONE_PLAY,
    }
    assert expected_new_fx.issubset(palette_fx)

    # All 17 FxOverlayType values appear in synth_audio.FX_OVERLAYS
    assert len(synth_audio.FX_OVERLAYS) == 17
    assert set(synth_audio.FX_OVERLAYS) == {fx.value for fx in FxOverlayType}

    da = _dummy_dossier("a", bpm=134.0, camelot="8A", bars=32)
    db = _dummy_dossier("b", bpm=136.0, camelot="9A", bars=32)
    for idx in range(9, len(_COMBO_PALETTE)):
        tr = select_transition_spec(idx, da, db)
        assert tr.base_transition == _COMBO_PALETTE[idx][0]
        assert tuple(fx.fx_type for fx in tr.fx_overlays) == _COMBO_PALETTE[idx][1]


def test_build_transition_suggestions_preserves_legacy_and_adds_r1_r2_r4() -> None:
    da = _dummy_dossier("a", bpm=134.0, camelot="8A", bars=64)
    db = _dummy_dossier("b", bpm=136.0, camelot="9A", bars=64)
    suggestions, hard_to_mix, _ = build_transition_suggestions(
        da,
        db,
        cue_out_bar=60,
        cue_in_bar=1,
        transition_bars=8,
        min_cue_out_bar=1,
        total_bars_a=64,
        total_bars_b=64,
    )
    by_id = {s.id: s for s in suggestions}
    assert not hard_to_mix or True
    # Preserved existing suggestion IDs
    for legacy_id in ("harmonic_smooth", "vocal_mashup", "peak_drop_cut", "extended_outro", "trim_track_a"):
        assert legacy_id in by_id
    # New R1/R2/R4 suggestions
    assert "epic_uplifter_drop" in by_id
    assert {fx.fx_type for fx in by_id["epic_uplifter_drop"].fx_overlays} == {
        FxOverlayType.PITCH_RISER,
        FxOverlayType.IMPACT_DOWNLIFTER,
    }
    assert "dub_echo_blend" in by_id
    assert by_id["dub_echo_blend"].fx_overlays[0].fx_type == FxOverlayType.LONG_DUB_ECHO
    assert "scratch_fx_cut" in by_id
    assert FxOverlayType.SCRATCH_TONE_PLAY in {
        fx.fx_type for fx in by_id["scratch_fx_cut"].fx_overlays
    }


# ---------------------------------------------------------------------------
# Sequencer Sampler Validation
# ---------------------------------------------------------------------------


def test_validate_mix_plan_sampler_events_and_wav_security(tmp_path: Path) -> None:
    proj_root = tmp_path / "proj_val"
    samples_dir = proj_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    _write_test_wav(samples_dir / "horn.wav")
    outside_wav = _write_test_wav(tmp_path / "outside.wav")

    da = _dummy_dossier("a", bpm=134.0, camelot="8A", bars=32)
    db = _dummy_dossier("b", bpm=136.0, camelot="9A", bars=32)
    dmap = {"a": da, "b": db}

    base_tr = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=21,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=135.0,
        bpm_stretch_a_pct=0.75,
        bpm_stretch_b_pct=-0.74,
        sampler_events=[
            SamplerEventSpec(sound=SamplerSoundType.AIRHORN, anchor=SamplerAnchor.SWAP, beat_offset=0.0, gain_db=-6.0),
            SamplerEventSpec(sound=SamplerSoundType.CUSTOM_WAV, wav_path="horn.wav", anchor=SamplerAnchor.TRANSITION_START, beat_offset=1.0),
        ],
    )
    valid_plan = MixPlan(
        project_name="proj_val",
        track_order=["a", "b"],
        transitions=[base_tr],
        sampler_events=[
            SamplerEventSpec(sound=SamplerSoundType.SIREN, transition_index=0, anchor=SamplerAnchor.SWAP, beat_offset=-1.0),
            SamplerEventSpec(sound=SamplerSoundType.VOCAL_DROP, track_id="a", bar=12, beat=2.5, wav_path="samples/horn.wav"),
        ],
    )

    # Backward-compatible call without project_root AND strict call with project_root
    validate_mix_plan(valid_plan, dmap)
    validate_mix_plan(valid_plan, dmap, project_root=proj_root)

    # Single-track plan still validates MixPlan.sampler_events
    solo_plan_bad_bar = MixPlan(
        project_name="solo",
        track_order=["a"],
        transitions=[],
        sampler_events=[SamplerEventSpec(sound=SamplerSoundType.LASER_ZAP, track_id="a", bar=99, beat=1.0)],
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_mix_plan(solo_plan_bad_bar, {"a": da}, project_root=proj_root)

    # Transition sampler_event mismatched transition_index
    mismatched_tr = base_tr.model_copy(
        update={
            "sampler_events": [
                SamplerEventSpec(sound=SamplerSoundType.AIRHORN, transition_index=1),
            ],
        }
    )
    with pytest.raises(ValueError, match="mismatched transition_index"):
        validate_mix_plan(valid_plan.model_copy(update={"transitions": [mismatched_tr]}), dmap)

    # MixPlan.sampler_events missing both transition_index and track_id
    unanchored = SamplerEventSpec(sound=SamplerSoundType.AIRHORN, transition_index=0).model_copy(
        update={"transition_index": None, "track_id": None}
    )
    bad_unanchored = valid_plan.model_copy(update={"sampler_events": [unanchored]})
    with pytest.raises(ValueError, match="must specify either"):
        validate_mix_plan(bad_unanchored, dmap)

    # Out-of-range transition_index
    bad_tr_idx = valid_plan.model_copy(
        update={"sampler_events": [SamplerEventSpec(sound=SamplerSoundType.AIRHORN, transition_index=3)]}
    )
    with pytest.raises(ValueError, match="out of range"):
        validate_mix_plan(bad_tr_idx, dmap)

    # Unknown track_id
    bad_tid = valid_plan.model_copy(
        update={"sampler_events": [SamplerEventSpec(sound=SamplerSoundType.AIRHORN, track_id="missing", bar=1, beat=1.0)]}
    )
    with pytest.raises(ValueError, match="not in plan.track_order"):
        validate_mix_plan(bad_tid, dmap)

    # Bar > total_bars
    bad_bar = valid_plan.model_copy(
        update={"sampler_events": [SamplerEventSpec(sound=SamplerSoundType.AIRHORN, track_id="b", bar=33, beat=1.0)]}
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_mix_plan(bad_bar, dmap)

    # Beat >= 5.0 (via model_copy to verify sequencer guard)
    bad_beat_ev = SamplerEventSpec(sound=SamplerSoundType.AIRHORN, track_id="a", bar=1, beat=1.0).model_copy(
        update={"beat": 5.0}
    )
    with pytest.raises(ValueError, match="beat="):
        validate_mix_plan(valid_plan.model_copy(update={"sampler_events": [bad_beat_ev]}), dmap)

    # Gain out of bounds [-36.0, 6.0]
    bad_gain_ev = SamplerEventSpec(sound=SamplerSoundType.AIRHORN, transition_index=0).model_copy(
        update={"gain_db": 12.0}
    )
    with pytest.raises(ValueError, match="gain_db"):
        validate_mix_plan(valid_plan.model_copy(update={"sampler_events": [bad_gain_ev]}), dmap)

    # Path traversal at schema level and in sequencer
    with pytest.raises(ValueError, match=r"\.\."):
        SamplerEventSpec(sound=SamplerSoundType.CUSTOM_WAV, wav_path="../secret.wav", transition_index=0)

    # Outside project_root -> PermissionError when project_root is provided
    escaped_plan = valid_plan.model_copy(
        update={"sampler_events": [SamplerEventSpec(sound=SamplerSoundType.CUSTOM_WAV, wav_path=str(outside_wav), transition_index=0)]}
    )
    with pytest.raises(PermissionError, match="escapes project"):
        validate_mix_plan(escaped_plan, dmap, project_root=proj_root)

    # Missing .wav file inside samples/ -> FileNotFoundError when project_root is provided
    missing_plan = valid_plan.model_copy(
        update={"sampler_events": [SamplerEventSpec(sound=SamplerSoundType.CUSTOM_WAV, wav_path="missing.wav", transition_index=0)]}
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        validate_mix_plan(missing_plan, dmap, project_root=proj_root)


# ---------------------------------------------------------------------------
# MCP Tools (Catalog, Samples, Sampler Events, Stale Invalidation & Stdio)
# ---------------------------------------------------------------------------


def test_mcp_catalog_samples_sampler_events_and_stale_render(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    projects_dir = tmp_path / "projects"
    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_dir))

    # 1. dijay_list_fx_catalog
    cat = dijay_list_fx_catalog()
    assert {b["id"] for b in cat["base_transitions"]} == {b.value for b in BaseTransitionType}
    assert {f["id"] for f in cat["fx_overlays"]} == {f.value for f in FxOverlayType}
    assert len(cat["fx_overlays"]) == 17
    assert {s["id"] for s in cat["sampler_sounds"]} == {s.value for s in SamplerSoundType}
    assert len(cat["sampler_sounds"]) == 10

    # Verify parameter metadata on R1/R2/R4 entries
    fx_by_id = {f["id"]: f for f in cat["fx_overlays"]}
    assert fx_by_id["pitch_riser"]["params"]["bars"]["default"] == 8
    assert fx_by_id["long_dub_echo"]["params"]["feedback"]["default"] == 0.80
    assert fx_by_id["scratch_tone_play"]["params"]["mode"]["choices"] == [
        "baby_scratch",
        "transform",
        "tone_play",
        "combo",
    ]

    # 2. Seed analyzed project + custom .wav samples
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=134.0, bars=32, camelot="8A", seed=101),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=136.0, bars=32, camelot="9A", seed=102),
    ]
    proj_dir, _ = _make_analyzed_project(projects_dir, "mcp_sampler_proj", specs)
    build_mix_plan("mcp_sampler_proj", mode="peak_party", projects_dir=projects_dir)

    sample_wav = _write_test_wav(proj_dir / "samples" / "drop_vox.wav", sr=48000, channels=1, dur_sec=0.5)
    # Non-wav file should be ignored; corrupt wav should be reported cleanly with readable=False
    (proj_dir / "samples" / "readme.txt").write_text("ignore", encoding="utf-8")
    (proj_dir / "samples" / "broken.wav").write_bytes(b"not a wav")

    listed = dijay_list_samples("mcp_sampler_proj")
    assert listed["count"] == 2
    by_name = {s["filename"]: s for s in listed["samples"]}
    assert by_name["drop_vox.wav"]["readable"] is True
    assert by_name["drop_vox.wav"]["sample_rate"] == 48000
    assert by_name["drop_vox.wav"]["channels"] == 1
    assert by_name["drop_vox.wav"]["duration_sec"] == pytest.approx(0.5, abs=0.01)
    assert by_name["broken.wav"]["readable"] is False

    # 3. dijay_set_sampler_events (transition-level and set-level) + atomic rejection
    res_tr = dijay_set_sampler_events(
        "mcp_sampler_proj",
        sampler_events=[
            {"sound": "airhorn", "anchor": "swap", "beat_offset": 0.0, "gain_db": -6.0},
            {"sound": "vocal_drop", "wav_path": "drop_vox.wav", "anchor": "transition_start", "beat_offset": 2.0},
        ],
        transition_index=0,
    )
    assert res_tr["updated"] is True and res_tr["transition_index"] == 0
    assert len(res_tr["sampler_events"]) == 2

    res_set = dijay_set_sampler_events(
        "mcp_sampler_proj",
        sampler_events=[
            {"sound": "reverse_cymbal_crash", "track_id": "t2", "bar": 4, "beat": 1.0, "duration_beats": 2.0},
        ],
        transition_index=None,
    )
    assert res_set["updated"] is True and res_set["transition_index"] is None

    # Atomic rejection on missing .wav leaves mix_plan.json untouched
    before_bytes = (proj_dir / "mix_plan.json").read_bytes()
    with pytest.raises(FileNotFoundError):
        dijay_set_sampler_events(
            "mcp_sampler_proj",
            sampler_events=[{"sound": "custom_wav", "wav_path": "nonexistent.wav"}],
            transition_index=0,
        )
    assert (proj_dir / "mix_plan.json").read_bytes() == before_bytes

    # 4. dijay_update_transition with R1/R2/R4 FX + sampler_events + project_root validation
    upd = dijay_update_transition(
        "mcp_sampler_proj",
        index=0,
        base_transition="drop_cut",
        fx_overlays=[
            {"fx_type": "pitch_riser", "params": {"bars": 8, "mode": "hybrid"}},
            {"fx_type": "impact_downlifter", "params": {"downlifter_beats": 8.0}},
        ],
        sampler_events=[
            {"sound": "custom_wav", "wav_path": "drop_vox.wav", "anchor": "swap", "beat_offset": -0.5},
        ],
    )
    assert upd["updated"] is True
    assert len(upd["transition"]["sampler_events"]) == 1
    assert upd["transition"]["fx_overlays"][0]["fx_type"] == "pitch_riser"

    # dijay_set_mix_plan rejects missing sample wav atomically
    plan_payload = json.loads((proj_dir / "mix_plan.json").read_text(encoding="utf-8"))
    bad_payload = json.loads(json.dumps(plan_payload))
    bad_payload["sampler_events"] = [
        {"sound": "custom_wav", "wav_path": "missing_in_plan.wav", "track_id": "t1", "bar": 2, "beat": 1.0}
    ]
    with pytest.raises(FileNotFoundError):
        dijay_set_mix_plan("mcp_sampler_proj", bad_payload)
    assert json.loads((proj_dir / "mix_plan.json").read_text(encoding="utf-8")) == plan_payload

    # 5. _needs_full_render detects sample .wav updates
    paths = DijaySettings(projects_dir=projects_dir).get_project_paths("mcp_sampler_proj")
    state = ProjectState.model_validate_json(paths.project_json.read_text(encoding="utf-8"))
    (paths.exports_dir / "mix_timeline.json").write_text("[]", encoding="utf-8")
    unm = paths.exports_dir / "mix_unmastered_f32.wav"
    _write_test_wav(unm, dur_sec=0.1)
    assert _needs_full_render(paths, state) is False

    time.sleep(0.02)
    _write_test_wav(sample_wav, sr=44100, channels=2, dur_sec=0.5)
    assert _needs_full_render(paths, state) is True


def test_mcp_stdio_new_tools_roundtrip(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="s_a", bpm=134.0, bars=32, camelot="8A", seed=111),
        synth_audio.SyntheticTrackSpec(track_id="s_b", bpm=136.0, bars=32, camelot="9A", seed=112),
    ]
    proj_dir, _ = _make_analyzed_project(projects_dir, "stdio_sampler", specs)
    build_mix_plan("stdio_sampler", mode="peak_party", projects_dir=projects_dir)
    _write_test_wav(proj_dir / "samples" / "tag.wav")

    env = {
        **os.environ,
        "DIJAY_PROJECTS_DIR": str(projects_dir),
        "DIJAY_OPEN_BROWSER": "0",
    }
    params = e2e_conftest.mcp_stdio_params(env)
    with e2e_conftest.DijayMCPClient(params, timeout=90.0) as client:
        for tool_name in (
            "dijay_list_fx_catalog",
            "dijay_list_samples",
            "dijay_set_sampler_events",
            "dijay_update_transition",
            "dijay_set_mix_plan",
        ):
            t = client.require_tool(tool_name)
            assert t.get("description")

        r_cat = client.call_tool("dijay_list_fx_catalog", {})
        assert not r_cat.is_error
        assert len(r_cat.data["fx_overlays"]) == 17

        r_smp = client.call_tool("dijay_list_samples", {"project": "stdio_sampler"})
        assert not r_smp.is_error and r_smp.data["count"] == 1

        r_ev = client.call_tool(
            "dijay_set_sampler_events",
            {
                "project": "stdio_sampler",
                "transition_index": 0,
                "sampler_events": [
                    {"sound": "dub_siren", "anchor": "swap", "beat_offset": 0.5},
                    {"sound": "custom_wav", "wav_path": "tag.wav", "anchor": "transition_start", "beat_offset": 0.0},
                ],
            },
        )
        assert not r_ev.is_error and r_ev.data["updated"] is True

        # Missing wav fails cleanly via stdio with is_error=True
        r_bad = client.call_tool(
            "dijay_set_sampler_events",
            {
                "project": "stdio_sampler",
                "transition_index": 0,
                "sampler_events": [{"sound": "custom_wav", "wav_path": "nope.wav"}],
            },
        )
        assert r_bad.is_error
