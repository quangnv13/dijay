"""Unit & integration tests for Track B Entry at swap_sample (R2) and Crossfader Curve/Speed (R3)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from dijay.config import DijaySettings
from dijay.ingest.downloader import compute_sha256
from dijay.master.exporter import resolve_track_timings
from dijay.mixer import (
    compute_swap_sample,
    compute_transition_grid,
    crossfader_curves,
    resolve_crossfader_window,
)
from dijay.mixer.engine import (
    build_preview_context_with_buses,
    render_full_mix,
    render_transition_preview,
)
from dijay.mixer.qc import qc_transition, run_qc_for_project
from dijay.mixer.transitions import render_transition
from dijay.models import (
    BarEnergyInfo,
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    CueCandidate,
    FxOverlaySpec,
    FxOverlayType,
    MixPlan,
    PreviewMetadata,
    ProjectState,
    SamplerAnchor,
    SamplerEventSpec,
    SamplerSoundType,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackAnalysis,
    TrackAudit,
    TrackBEntryMode,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    TransitionSuggestion,
    atomic_write_json,
    save_project,
)
from dijay.planner.cue_selector import (
    _COMBO_PALETTE,
    build_transition_suggestions,
    check_pair_compatibility,
    select_transition_spec,
)
from dijay.planner.sequencer import (
    compute_next_min_cue_out_bar,
    compute_post_swap_bars,
    validate_mix_plan,
)

SR = 44100


def _dominant_freq_hz(mono: np.ndarray, sr: int = SR) -> float:
    if mono.size < 64 or float(np.max(np.abs(mono))) <= 1e-6:
        return 0.0
    win = np.hanning(mono.size)
    spec = np.abs(np.fft.rfft(mono.astype(np.float64) * win))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def _make_click_track(bpm: float, beats: int, sr: int = SR, shift_ms: float = 0.0) -> np.ndarray:
    beat_sec = 60.0 / bpm
    n = int(round(beats * beat_sec * sr))
    mono = np.zeros(n, dtype=np.float64)
    rad = 64
    idx_w = np.arange(-rad, rad + 1, dtype=np.float64)
    pulse = 0.75 * np.exp(-0.5 * (idx_w / 14.0) ** 2) * np.cos(2.0 * np.pi * 1200.0 * (idx_w / sr))
    shift_s = int(round(shift_ms * sr / 1000.0))
    for k in range(beats):
        c = int(round(k * beat_sec * sr)) + shift_s
        lo = max(0, c - rad)
        hi = min(n, c + rad + 1)
        if hi > lo:
            p0 = lo - (c - rad)
            p1 = p0 + (hi - lo)
            mono[lo:hi] += pulse[p0:p1]
    return np.stack([mono, mono], axis=0).astype(np.float32)


def _make_synth_stems(
    bpm: float,
    bars: int,
    *,
    bass_hz: float = 55.0,
    pad_hz: float = 440.0,
    vocal_hz: float = 520.0,
    vocal_bars: set[int] | None = None,
    shift_ms: float = 0.0,
    scale: float = 0.55,
    sr: int = SR,
) -> dict[str, np.ndarray]:
    beat_sec = 60.0 / bpm
    total_beats = bars * 4
    n = int(round(total_beats * beat_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr

    drums_mono = _make_click_track(bpm, total_beats, sr=sr, shift_ms=shift_ms)[0].astype(np.float64) * 0.40
    kick_len = int(0.11 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick = 0.25 * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk / 0.02))) * np.exp(-tk / 0.04)
    shift_s = int(round(shift_ms * sr / 1000.0))
    for k in range(total_beats):
        s = int(round(k * beat_sec * sr)) + shift_s
        if s < 0:
            continue
        e = min(n, s + kick_len)
        if e > s:
            drums_mono[s:e] += kick[: e - s]

    bass_mono = 0.30 * np.sin(2.0 * np.pi * bass_hz * t)
    other_l = 0.14 * np.sin(2.0 * np.pi * pad_hz * t) + 0.05 * np.sin(2.0 * np.pi * (2.0 * pad_hz) * t)
    other_r = 0.14 * np.sin(2.0 * np.pi * (pad_hz + 1.0) * t) + 0.05 * np.sin(2.0 * np.pi * (2.0 * pad_hz) * t)

    vox_mono = np.zeros(n, dtype=np.float64)
    if vocal_bars:
        bar_n = int(round(4.0 * beat_sec * sr))
        for b in vocal_bars:
            s = max(0, (b - 1) * bar_n)
            e = min(n, b * bar_n)
            if e > s:
                tv = np.arange(e - s, dtype=np.float64) / sr
                vox_mono[s:e] = 0.22 * np.sin(2.0 * np.pi * vocal_hz * tv)

    return {
        "drums": np.stack([drums_mono, drums_mono], axis=0).astype(np.float32) * np.float32(scale),
        "bass": np.stack([bass_mono, bass_mono], axis=0).astype(np.float32) * np.float32(scale),
        "vocals": np.stack([vox_mono, vox_mono], axis=0).astype(np.float32) * np.float32(scale),
        "other": np.stack([other_l, other_r], axis=0).astype(np.float32) * np.float32(scale),
    }


def _dummy_dossier(
    track_id: str,
    bpm: float = 136.0,
    camelot: str = "8A",
    bars: int = 32,
    *,
    bar1_quiet: bool = False,
    vocal_entry: bool = False,
) -> TrackDossier:
    bar_dur = 4.0 * 60.0 / bpm
    segs = [
        SegmentInfo(
            label="break" if bar1_quiet else "intro",
            start_sec=0.0,
            end_sec=4 * bar_dur,
            start_bar=1,
            end_bar=4,
            kick_bass_energy=0.15 if bar1_quiet else 0.70,
            vocal_density=0.85 if (bar1_quiet or vocal_entry) else 0.0,
        ),
        SegmentInfo(
            label="drop",
            start_sec=4 * bar_dur,
            end_sec=bars * bar_dur,
            start_bar=5,
            end_bar=bars,
            kick_bass_energy=0.92,
            vocal_density=0.0,
        ),
    ]
    return TrackDossier(
        track_id=track_id,
        title=f"Track {track_id}",
        duration_sec=bars * bar_dur,
        bpm=bpm,
        raw_bpm=bpm,
        camelot=camelot,
        musical_key="A minor",
        key_strength=0.85,
        source_tier=SourceTier.LOSSLESS_VERIFIED,
        energy_avg_db=-9.0,
        energy_peak_db=-2.0,
        segments=segs,
        clean_entry_cues=[
            CueCandidate(
                bar=1,
                time_sec=0.0,
                segment_label="break" if bar1_quiet else "intro",
                vocal_active=vocal_entry,
                score=0.90,
                reason="bar 1",
            ),
            CueCandidate(
                bar=5,
                time_sec=4 * bar_dur,
                segment_label="drop",
                vocal_active=False,
                score=0.95,
                reason="bar 5 drop",
            ),
        ],
        clean_exit_cues=[
            CueCandidate(
                bar=max(1, bars - 12),
                time_sec=max(0, bars - 13) * bar_dur,
                segment_label="drop",
                vocal_active=False,
                score=0.94,
                reason="clean exit",
            ),
            CueCandidate(
                bar=max(1, bars - 8),
                time_sec=max(0, bars - 9) * bar_dur,
                segment_label="drop",
                vocal_active=False,
                score=0.92,
                reason="late exit",
            ),
        ],
    )


def _seed_synthetic_project(
    tmp_path: Path,
    project_name: str,
    tracks_cfg: list[dict[str, Any]],
) -> tuple[DijaySettings, Any, ProjectState]:
    cfg = DijaySettings(projects_dir=tmp_path / "projects")
    paths = cfg.get_project_paths(project_name)
    paths.ensure_dirs()
    records: dict[str, TrackRecord] = {}

    for tcfg in tracks_cfg:
        tid = tcfg["track_id"]
        bpm = float(tcfg["bpm"])
        stems = tcfg["stems"]
        downbeats = tcfg.get("downbeats")
        beats = tcfg.get("beats")
        n = stems["drums"].shape[1]
        dur_sec = n / float(SR)

        raw_path = paths.raw_dir / f"{tid}.wav"
        decoded_path = paths.decoded_wav_for(tid)
        mix_buf = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        sf.write(str(raw_path), mix_buf.T, SR, subtype="FLOAT")
        sf.write(str(decoded_path), mix_buf.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw_path)

        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sarr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, sname)), sarr.T, SR, subtype="FLOAT")

        beat_sec = 60.0 / bpm
        if beats is None:
            total_beats = max(4, int(round(dur_sec / beat_sec)))
            beats = [round(k * beat_sec, 6) for k in range(total_beats)]
        if downbeats is None:
            downbeats = [beats[k] for k in range(0, len(beats), 4)]

        bar_dur = 4.0 * beat_sec
        bars_list = [
            BarEnergyInfo(
                bar=b_idx + 1,
                start_sec=downbeats[b_idx],
                end_sec=(
                    downbeats[b_idx + 1]
                    if b_idx + 1 < len(downbeats)
                    else downbeats[b_idx] + bar_dur
                ),
                drums_bass_rms_db=-10.0,
                vocal_rms_db=-60.0,
                is_vocal_active=False,
                segment_label="drop",
            )
            for b_idx in range(len(downbeats))
        ]

        analysis = TrackAnalysis(
            track_id=tid,
            sha256=sha,
            raw_bpm=bpm,
            bpm=bpm,
            beats=beats,
            downbeats=downbeats,
            segments=[
                SegmentInfo(
                    label="drop",
                    start_sec=0.0,
                    end_sec=dur_sec,
                    start_bar=1,
                    end_bar=max(1, len(downbeats)),
                    kick_bass_energy=0.85,
                )
            ],
            musical_key="A minor",
            camelot=tcfg.get("camelot", "8A"),
            key_strength=0.9,
            energy_avg_db=-9.0,
            energy_peak_db=-2.0,
            bars=bars_list,
            stems_dir=str(stems_dir),
        )
        atomic_write_json(paths.analysis_json_for(sha, "analysis"), analysis)
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "bpm": bpm,
                "raw_bpm": bpm,
                "beats": beats,
                "downbeats": downbeats,
                "bars": [
                    {
                        "bar": b.bar,
                        "start_sec": b.start_sec,
                        "end_sec": b.end_sec,
                        "drums_bass_rms_db": b.drums_bass_rms_db,
                        "vocal_rms_db": b.vocal_rms_db,
                        "is_vocal_active": b.is_vocal_active,
                        "segment_label": b.segment_label,
                    }
                    for b in bars_list
                ],
                "segments": [s.model_dump(mode="json") for s in analysis.segments],
            },
        )
        atomic_write_json(
            paths.analysis_json_for(sha, "harmony"),
            {"camelot": tcfg.get("camelot", "8A"), "musical_key": "A minor", "key_strength": 0.9},
        )

        spec_path = paths.spectrogram_for(tid)
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_bytes(b"PNG")

        records[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.READY,
            meta=TrackMeta(
                track_id=tid,
                source_url_or_path=str(raw_path),
                source_type=SourceType.LOCAL,
                extractor="local",
                original_ext=".wav",
                title=f"Title {tid}",
                duration_sec=dur_sec,
                sha256=sha,
                raw_path=str(raw_path),
            ),
            audit=TrackAudit(
                track_id=tid,
                sha256=sha,
                source_type=SourceType.LOCAL,
                source_tier=SourceTier.LOSSLESS_VERIFIED,
                needs_apollo=False,
                codec="pcm_f32le",
                container_ext=".wav",
                sample_rate_hz=SR,
                channels=2,
                bit_depth=32,
                duration_sec=dur_sec,
                spectral_cutoff_hz=22000.0,
                integrated_lufs=-10.0,
                true_peak_dbtp=-4.0,
                raw_path=str(raw_path),
                decoded_path=str(decoded_path),
                spectrogram_path=str(spec_path),
            ),
            analysis_sha256=sha,
        )

    state = ProjectState(project_name=project_name, tracks=records)
    save_project(paths.project_json, state)
    return cfg, paths, state


# ---------------------------------------------------------------------------
# Pillar A — Schema & Legacy Backward Compatibility
# ---------------------------------------------------------------------------


def test_r2_r3_schema_defaults_and_legacy_deserialization() -> None:
    legacy_payload = {
        "project_name": "legacy_set",
        "track_order": ["a", "b"],
        "transitions": [
            {
                "index": 0,
                "track_a_id": "a",
                "track_b_id": "b",
                "base_transition": "bass_swap",
                "fx_overlays": ["filter_sweep"],
                "cue_out_bar": 9,
                "cue_in_bar": 1,
                "transition_bars": 8,
                "target_bpm": 136.0,
            }
        ],
    }
    plan = MixPlan.model_validate_json(json.dumps(legacy_payload))
    tr = plan.transitions[0]
    assert tr.track_b_entry_mode == TrackBEntryMode.AT_TRANSITION_START
    assert tr.crossfader_curve == CrossfaderCurve.AUTO
    assert tr.crossfader_speed == CrossfaderSpeed.AUTO
    assert tr.crossfader_beats is None

    # Invalid enum values and crossfader_beats bounds rejected
    with pytest.raises(ValidationError):
        TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=1,
            cue_in_bar=1,
            target_bpm=136.0,
            track_b_entry_mode="bad_mode",  # type: ignore[arg-type]
        )
    for bad_beats in (0.0, -1.0, 64.5):
        with pytest.raises(ValidationError):
            TransitionSpec(
                index=0,
                track_a_id="a",
                track_b_id="b",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=1,
                cue_in_bar=1,
                target_bpm=136.0,
                crossfader_beats=bad_beats,
            )

    sug = TransitionSuggestion(
        id="test",
        label="Test",
        base_transition=BaseTransitionType.DROP_CUT,
    )
    assert sug.track_b_entry_mode is None
    assert sug.crossfader_curve is None
    assert sug.crossfader_speed is None
    assert sug.crossfader_beats is None

    sug_explicit = TransitionSuggestion(
        id="test2",
        label="Test2",
        base_transition=BaseTransitionType.DROP_CUT,
        track_b_entry_mode=TrackBEntryMode.START_ZERO_AT_SWAP,
        crossfader_curve=CrossfaderCurve.FAST_SLAM,
        crossfader_speed=CrossfaderSpeed.SLAM,
        crossfader_beats=1.0,
    )
    assert sug_explicit.track_b_entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP
    assert sug_explicit.crossfader_curve == CrossfaderCurve.FAST_SLAM

    legacy_preview = PreviewMetadata.model_validate_json(
        json.dumps(
            {
                "index": 0,
                "track_a_id": "a",
                "track_b_id": "b",
                "duration_sec": 20.0,
                "transition_start_sec": 6.0,
                "transition_end_sec": 14.0,
                "downbeat_times_sec": [6.0, 8.0],
                "wav_path": "previews/noi_01_02.wav",
            }
        )
    )
    assert legacy_preview.swap_sec is None
    assert legacy_preview.track_b_entry_mode is None


@pytest.mark.parametrize("base_type", list(BaseTransitionType))
def test_legacy_default_dsp_bit_for_bit_parity(
    base_type: BaseTransitionType, tmp_path: Path
) -> None:
    bpm = 136.0
    sa = _make_synth_stems(bpm, 8, vocal_bars={2, 3})
    sb = _make_synth_stems(bpm, 8, vocal_bars={6, 7})

    spec_implicit = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=base_type,
        fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP)],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    spec_explicit = spec_implicit.model_copy(
        update={
            "track_b_entry_mode": TrackBEntryMode.AT_TRANSITION_START,
            "crossfader_curve": CrossfaderCurve.AUTO,
            "crossfader_speed": CrossfaderSpeed.AUTO,
            "crossfader_beats": None,
        }
    )

    r1 = render_transition(sa, sb, spec_implicit, sr=SR, already_stretched=True)
    r2 = render_transition(sa, sb, spec_explicit, sr=SR, already_stretched=True)
    assert np.array_equal(r1.mixed, r2.mixed)
    assert np.array_equal(r1.bus_a, r2.bus_a)
    assert np.array_equal(r1.bus_b, r2.bus_b)
    assert np.array_equal(r1.vocals_a, r2.vocals_a)
    assert np.array_equal(r1.vocals_b, r2.vocals_b)
    assert r1.xf_start_sample is None and r1.xf_end_sample is None

    if base_type == BaseTransitionType.BASS_SWAP:
        sa_full = _make_synth_stems(bpm, 16, vocal_bars={2})
        sb_full = _make_synth_stems(bpm, 16, vocal_bars={10})
        cfg, paths, state = _seed_synthetic_project(
            tmp_path,
            "legacy_parity",
            [
                {"track_id": "a", "bpm": bpm, "stems": sa_full},
                {"track_id": "b", "bpm": bpm, "stems": sb_full},
            ],
        )
        plan_a = MixPlan(project_name="legacy_parity", track_order=["a", "b"], transitions=[spec_implicit])
        plan_b = MixPlan(project_name="legacy_parity", track_order=["a", "b"], transitions=[spec_explicit])
        ctx_a = build_preview_context_with_buses(paths, state, plan_a, 0, settings=cfg)
        ctx_b = build_preview_context_with_buses(paths, state, plan_b, 0, settings=cfg)
        assert np.array_equal(ctx_a["preview_audio"], ctx_b["preview_audio"])

        res_fa = render_full_mix(paths, mix_plan=plan_a, output=tmp_path / "m1.wav", settings=cfg, state=state)
        res_fb = render_full_mix(paths, mix_plan=plan_b, output=tmp_path / "m2.wav", settings=cfg, state=state)
        w1, _ = sf.read(str(res_fa.output_wav), dtype="float32", always_2d=True)
        w2, _ = sf.read(str(res_fb.output_wav), dtype="float32", always_2d=True)
        assert np.array_equal(w1, w2)


# ---------------------------------------------------------------------------
# Pillar B — R2 Track B Entry at swap_sample
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_type", list(BaseTransitionType))
def test_r2_cue_in_at_swap_silence_and_exact_bar_start(base_type: BaseTransitionType) -> None:
    bpm = 136.0
    sa = _make_synth_stems(bpm, 8, pad_hz=440.0, vocal_bars={2, 3})
    sb = _make_synth_stems(bpm, 8, pad_hz=660.0, vocal_hz=780.0, vocal_bars=set(range(1, 9)))

    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=base_type,
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        track_b_entry_mode=TrackBEntryMode.CUE_IN_AT_SWAP,
    )
    res = render_transition(sa, sb, spec, sr=SR, already_stretched=True)

    sw = res.swap_sample
    assert float(np.max(np.abs(res.bus_b[:, :sw]))) == 0.0
    assert float(np.max(np.abs(res.vocals_b[:, :sw]))) == 0.0
    assert res.drums_b is not None
    assert float(np.max(np.abs(res.drums_b[:, :sw]))) == 0.0

    # Immediately after anti-click edge at swap_sample, all Track B stems (incl. drums/vocals) are active
    post_start = sw + 120
    assert float(np.sqrt(np.mean(res.bus_b[:, post_start:] ** 2))) > 0.05
    assert float(np.sqrt(np.mean(res.vocals_b[:, post_start:] ** 2))) > 0.03
    assert float(np.sqrt(np.mean(res.drums_b[:, post_start:] ** 2))) > 0.01
    assert abs(_dominant_freq_hz(res.vocals_b[0, post_start : post_start + 4096]) - 780.0) < 25.0


def test_r2_start_zero_at_swap_preserves_pre_downbeat_intro(tmp_path: Path) -> None:
    """Synthesize a Thu-Cuoi-style Track B with unaligned 0.00s..6.0s intro before downbeats[0]."""
    bpm = 140.0
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    total_bars = 16
    n_b = int(round((6.0 + total_bars * bar_sec) * SR))
    t_b = np.arange(n_b, dtype=np.float64) / SR

    # 0.00s..6.00s: unaligned 440 Hz vocal/piano intro (0.35s leading silence + soft tone, no drums)
    lead_sil = int(0.35 * SR)
    intro_end = int(6.0 * SR)
    drums_b = np.zeros((2, n_b), dtype=np.float32)
    bass_b = np.zeros((2, n_b), dtype=np.float32)
    vox_b = np.zeros((2, n_b), dtype=np.float32)
    other_b = np.zeros((2, n_b), dtype=np.float32)

    other_b[:, lead_sil:intro_end] = (
        0.08 * np.sin(2.0 * np.pi * 440.0 * t_b[lead_sil:intro_end])
    ).astype(np.float32)
    vox_b[:, lead_sil:intro_end] = (
        0.06 * np.sin(2.0 * np.pi * 587.33 * t_b[lead_sil:intro_end])
    ).astype(np.float32)

    # After 6.00s (downbeats[0]): distinct 880 Hz drop + drums + bass
    tail_stems = _make_synth_stems(bpm, total_bars, pad_hz=880.0, bass_hz=60.0)
    copy_n = min(n_b - intro_end, tail_stems["drums"].shape[1])
    drums_b[:, intro_end : intro_end + copy_n] = tail_stems["drums"][:, :copy_n]
    bass_b[:, intro_end : intro_end + copy_n] = tail_stems["bass"][:, :copy_n]
    other_b[:, intro_end : intro_end + copy_n] = tail_stems["other"][:, :copy_n]

    beats_b = [round(6.0 + k * beat_sec, 6) for k in range(total_bars * 4)]
    downbeats_b = [beats_b[k] for k in range(0, len(beats_b), 4)]

    stems_a = _make_synth_stems(bpm, 20, pad_hz=330.0)
    cfg, paths, state = _seed_synthetic_project(
        tmp_path,
        "thu_cuoi_case",
        [
            {"track_id": "a", "bpm": bpm, "stems": stems_a},
            {
                "track_id": "b",
                "bpm": bpm,
                "stems": {"drums": drums_b, "bass": bass_b, "vocals": vox_b, "other": other_b},
                "beats": beats_b,
                "downbeats": downbeats_b,
            },
        ],
    )
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_TO_BREAKDOWN,
        fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.REVERB_WASH)],
        cue_out_bar=9,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        track_b_entry_mode=TrackBEntryMode.START_ZERO_AT_SWAP,
    )
    plan = MixPlan(project_name="thu_cuoi_case", track_order=["a", "b"], transitions=[spec])
    ctx = build_preview_context_with_buses(paths, state, plan, 0, settings=cfg)

    sw = ctx["swap_sample"]
    t_start_s = int(round(ctx["transition_start_sec"] * SR))
    # Track B must be silent during [transition_start, swap_sample)
    assert float(np.max(np.abs(ctx["bus_b"][:, t_start_s:sw]))) == 0.0
    # Immediately after 0.35s leading silence post-swap, 440 Hz opening must be preserved (NOT skipped to 6.00s 880 Hz!)
    probe_s = sw + int(0.60 * SR)
    freq_other = _dominant_freq_hz(ctx["bus_b"][0, probe_s : probe_s + 4096] - ctx["vocals_b"][0, probe_s : probe_s + 4096])
    freq_vox = _dominant_freq_hz(ctx["vocals_b"][0, probe_s : probe_s + 4096])
    assert abs(freq_other - 440.0) < 25.0
    assert abs(freq_vox - 587.33) < 25.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "entry_mode",
    [TrackBEntryMode.CUE_IN_AT_SWAP, TrackBEntryMode.START_ZERO_AT_SWAP],
)
def test_r2_preview_vs_full_mix_parity_and_solo_continuity(
    entry_mode: TrackBEntryMode, tmp_path: Path
) -> None:
    bpm_a = 136.0
    bpm_b = 134.0  # rate_b != 1.0
    target_bpm = 136.0
    sa = _make_synth_stems(bpm_a, 24, pad_hz=310.0)

    # Encode distinct bar tones into Track B so any bar-skip/duplication is caught
    bars_b = 24
    sb = _make_synth_stems(bpm_b, bars_b, pad_hz=440.0)
    bar_n_b = int(round((4.0 * 60.0 / bpm_b) * SR))
    for b_idx in range(bars_b):
        s0 = b_idx * bar_n_b
        s1 = min(sb["other"].shape[1], (b_idx + 1) * bar_n_b)
        tb = np.arange(s1 - s0, dtype=np.float64) / SR
        freq = 300.0 + b_idx * 40.0
        tone = (0.12 * np.sin(2.0 * np.pi * freq * tb)).astype(np.float32)
        sb["other"][:, s0:s1] = np.stack([tone, tone], axis=0)

    sc = _make_synth_stems(136.0, 20, pad_hz=500.0)
    cfg, paths, state = _seed_synthetic_project(
        tmp_path,
        f"parity_{entry_mode.value}",
        [
            {"track_id": "a", "bpm": bpm_a, "stems": sa},
            {"track_id": "b", "bpm": bpm_b, "stems": sb},
            {"track_id": "c", "bpm": 136.0, "stems": sc},
        ],
    )

    cue_in_b = 5 if entry_mode == TrackBEntryMode.CUE_IN_AT_SWAP else 1
    # Middle track B uses bars 5..8 (4 post-swap bars) or 1..4 -> cue_out_bar=13 is safely after solo start
    spec0 = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=9,
        cue_in_bar=cue_in_b,
        transition_bars=8,
        target_bpm=target_bpm,
        track_b_entry_mode=entry_mode,
        crossfader_curve=CrossfaderCurve.EQUAL_POWER,
        crossfader_speed=CrossfaderSpeed.MEDIUM,
    )
    spec1 = TransitionSpec(
        index=1,
        track_a_id="b",
        track_b_id="c",
        base_transition=BaseTransitionType.DROP_CUT,
        cue_out_bar=13,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=136.0,
    )
    # Place a Track B sampler event right inside the active post-swap window (bar 6 for cue_in=5, bar 2 for start_zero=1)
    ev_bar = cue_in_b + 1
    plan = MixPlan(
        project_name=f"parity_{entry_mode.value}",
        track_order=["a", "b", "c"],
        transitions=[spec0, spec1],
        sampler_events=[
            SamplerEventSpec(
                sound=SamplerSoundType.AIRHORN,
                track_id="b",
                bar=ev_bar,
                beat=1.0,
                gain_db=-9.0,
            )
        ],
    )

    ctx = build_preview_context_with_buses(paths, state, plan, 0, settings=cfg)
    meta, _ = render_transition_preview(paths, mix_plan=plan, transition_index=0, state=state, settings=cfg, run_qc=False)
    assert meta.swap_sec is not None
    assert meta.track_b_entry_mode == entry_mode
    assert meta.xf_start_sec is not None and meta.xf_end_sec is not None

    res = render_full_mix(paths, mix_plan=plan, settings=cfg, state=state)
    full_audio_t, _ = sf.read(str(res.output_wav), dtype="float32", always_2d=True)
    full_audio = full_audio_t.T

    tl = json.loads(res.timeline_json.read_text(encoding="utf-8"))
    assert "transitions" in tl and len(tl["transitions"]) == 2
    t0_meta = tl["transitions"][0]
    assert t0_meta["track_b_entry_mode"] == entry_mode.value
    assert abs(t0_meta["swap_sec"] - (t0_meta["start_sec"] + (ctx["swap_sample"] / SR - ctx["transition_start_sec"]))) < 0.01

    # Compare Track B solo head (starting right after transition 0 ends) between preview and full_mix
    from dijay.mixer.fx import butter_hpf_f64

    solo_s = int(round(tl["tracks"][1]["solo_start_sec"] * SR))
    prev_t_end_s = int(round(ctx["transition_end_sec"] * SR))
    cmp_n = min(SR, ctx["preview_audio"].shape[1] - prev_t_end_s - 256, full_audio.shape[1] - solo_s - 256)
    assert cmp_n > SR // 2
    # Check seam continuity in full_mix right across solo_s (no click / discontinuity)
    seam_diff = float(np.max(np.abs(np.diff(full_audio[:, solo_s - 8 : solo_s + 8], axis=1))))
    assert seam_diff < 0.25
    # Verify solo bar frequency in full_mix matches preview post_b (4 bars after start_bar)
    # High-pass >200 Hz to isolate per-bar tone from 55 Hz bass
    expected_solo_bar = cue_in_b + 4
    expected_freq = 300.0 + (expected_solo_bar - 1) * 40.0
    prev_hp = butter_hpf_f64(ctx["preview_audio"][:, prev_t_end_s : prev_t_end_s + 8192], 200.0, sr=SR)
    full_hp = butter_hpf_f64(full_audio[:, solo_s : solo_s + 8192], 200.0, sr=SR)
    freq_prev = _dominant_freq_hz(prev_hp[0, 1024:5120])
    freq_full = _dominant_freq_hz(full_hp[0, 1024:5120])
    assert abs(freq_prev - expected_freq) < 25.0
    assert abs(freq_full - expected_freq) < 25.0

    # Verify transition audio parity between preview and full_mix (pyrubberband chunk lengths differ slightly
    # due to 10s preview post-context vs 60ms overlap tail, so > 0.985 proves exact window alignment)
    full_t_start_approx = int(round(t0_meta["start_sec"] * SR))
    prev_t_start_s = int(round(ctx["transition_start_sec"] * SR))
    trans_len = prev_t_end_s - prev_t_start_s
    seg_prev_core = ctx["preview_audio"][0, prev_t_start_s + 2048 : prev_t_start_s + trans_len - 2048]
    best_corr = max(
        float(
            np.corrcoef(
                seg_prev_core,
                full_audio[0, full_t_start_approx + shift + 2048 : full_t_start_approx + shift + trans_len - 2048],
            )[0, 1]
        )
        for shift in range(-6, 7)
    )
    assert best_corr > 0.985

    # Verify Track B MixPlan.sampler_events (AIRHORN at ev_bar = cue_in_b + 1, i.e., 4 beats after swap)
    # produced real energy above the dry bus_a + bus_b at swap + 4 beats in preview_audio,
    # and did NOT fire pre-swap!
    beat_n_out = int(round((60.0 / target_bpm) * SR))
    sw_prev = int(ctx["swap_sample"])
    dry_mix_prev = ctx["bus_a"] + ctx["bus_b"]
    delta_prev = ctx["preview_audio"] - dry_mix_prev
    pre_swap_delta = float(np.max(np.abs(delta_prev[:, prev_t_start_s + 256 : sw_prev - 256])))
    hit_s = sw_prev + 4 * beat_n_out
    post_swap_hit_rms = float(np.sqrt(np.mean(delta_prev[:, hit_s : hit_s + 2048] ** 2)))
    assert pre_swap_delta < 1e-4
    assert post_swap_hit_rms > 0.02

    # Verify exporter Priority 3 agrees with mix_timeline.json when timeline sidecar is absent
    timings_tl = resolve_track_timings(paths, state, plan, res.duration_sec)
    res.timeline_json.unlink()
    timings_p3 = resolve_track_timings(paths, state, plan, res.duration_sec)
    assert abs(timings_p3[1].start_sec - timings_tl[1].start_sec) < 0.05
    assert abs(timings_p3[2].start_sec - timings_tl[2].start_sec) < 0.05


def test_r2_short_track_b_eof_does_not_crash(tmp_path: Path) -> None:
    bpm = 136.0
    sa = _make_synth_stems(bpm, 16)
    sb_short = _make_synth_stems(bpm, 2)  # shorter than post-swap 4 bars
    cfg, paths, state = _seed_synthetic_project(
        tmp_path,
        "short_b",
        [
            {"track_id": "a", "bpm": bpm, "stems": sa},
            {"track_id": "b", "bpm": bpm, "stems": sb_short},
        ],
    )
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        cue_out_bar=5,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        track_b_entry_mode=TrackBEntryMode.CUE_IN_AT_SWAP,
    )
    plan = MixPlan(project_name="short_b", track_order=["a", "b"], transitions=[spec])
    ctx = build_preview_context_with_buses(paths, state, plan, 0, settings=cfg)
    assert np.isfinite(ctx["preview_audio"]).all()
    res = render_full_mix(paths, mix_plan=plan, settings=cfg, state=state)
    assert res.duration_sec > 0.0


def test_r2_mode_aware_auto_qc(tmp_path: Path) -> None:
    bpm = 140.0
    beat_sec = 60.0 / bpm
    bar_n = int(round(4.0 * beat_sec * SR))
    sa = _make_synth_stems(bpm, 16, scale=0.55)

    # 1) Positive: CUE_IN_AT_SWAP beat-1 downbeat passes < 5 ms (2 ms anti-click edge)
    sb_ok = _make_synth_stems(bpm, 16, scale=0.55)
    spec_cue = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        track_b_entry_mode=TrackBEntryMode.CUE_IN_AT_SWAP,
    )
    res_cue = render_transition(
        {k: v[:, : 8 * bar_n] for k, v in sa.items()},
        {k: v[:, : 8 * bar_n] for k, v in sb_ok.items()},
        spec_cue,
        sr=SR,
        already_stretched=True,
    )
    qc_cue = qc_transition(
        preview_audio=res_cue.mixed,
        spec=spec_cue,
        transition_start_sec=0.0,
        transition_end_sec=res_cue.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res_cue.downbeat_samples],
        sr=SR,
        bus_a=res_cue.bus_a,
        bus_b=res_cue.bus_b,
        beat_align_bus_a=res_cue.beat_align_bus_a,
        drums_a=res_cue.drums_a,
        drums_b=res_cue.drums_b,
        vocals_a=res_cue.vocals_a,
        vocals_b=res_cue.vocals_b,
        swap_sample=res_cue.swap_sample,
        beat_times_sec=[s / float(SR) for s in res_cue.beat_samples],
        save_plot=False,
    )
    assert qc_cue.passed is True, qc_cue.issues
    assert qc_cue.beat_offset_ms < 5.0

    # 2) Positive: START_ZERO_AT_SWAP with quiet/unaligned Thu-Cuoi-style 0.00s intro passes QC
    n_intro = 8 * bar_n
    t_i = np.arange(n_intro, dtype=np.float64) / SR
    lead_sil = int(0.35 * SR)
    sb_intro = {
        "drums": np.zeros((2, n_intro), dtype=np.float32),
        "bass": np.zeros((2, n_intro), dtype=np.float32),
        "vocals": np.zeros((2, n_intro), dtype=np.float32),
        "other": np.zeros((2, n_intro), dtype=np.float32),
    }
    sb_intro["other"][:, lead_sil:] = (0.06 * np.sin(2.0 * np.pi * 440.0 * t_i[lead_sil:])).astype(np.float32)
    sb_intro["vocals"][:, lead_sil:] = (0.04 * np.sin(2.0 * np.pi * 580.0 * t_i[lead_sil:])).astype(np.float32)
    # Build preview context with pre/post margins to exercise full measure_energy_dip_db
    pre_a = (sa["drums"] + sa["bass"] + sa["vocals"] + sa["other"])[:, : 4 * bar_n]
    post_b = (sb_ok["drums"] + sb_ok["bass"] + sb_ok["vocals"] + sb_ok["other"])[:, : 4 * bar_n]
    spec_sz = spec_cue.model_copy(
        update={
            "base_transition": BaseTransitionType.DROP_TO_BREAKDOWN,
            "track_b_entry_mode": TrackBEntryMode.START_ZERO_AT_SWAP,
        }
    )
    res_sz = render_transition(
        {k: v[:, : 8 * bar_n] for k, v in sa.items()},
        sb_intro,
        spec_sz,
        sr=SR,
        already_stretched=True,
    )
    pre_n = pre_a.shape[1]
    post_n = post_b.shape[1]
    zeros_pre = np.zeros((2, pre_n), dtype=np.float32)
    zeros_post = np.zeros((2, post_n), dtype=np.float32)
    preview_sz = np.concatenate([pre_a, res_sz.mixed, post_b], axis=1)
    qc_sz = qc_transition(
        preview_audio=preview_sz,
        spec=spec_sz,
        transition_start_sec=pre_n / float(SR),
        transition_end_sec=(pre_n + res_sz.mixed.shape[1]) / float(SR),
        downbeat_times_sec=[(pre_n + s) / float(SR) for s in res_sz.downbeat_samples],
        sr=SR,
        bus_a=np.concatenate([pre_a, res_sz.bus_a, zeros_post], axis=1),
        bus_b=np.concatenate([zeros_pre, res_sz.bus_b, post_b], axis=1),
        drums_a=np.concatenate([sa["drums"][:, :pre_n], res_sz.drums_a, zeros_post], axis=1),
        drums_b=np.concatenate([zeros_pre, res_sz.drums_b, sb_ok["drums"][:, :post_n]], axis=1),
        vocals_a=np.concatenate([sa["vocals"][:, :pre_n], res_sz.vocals_a, zeros_post], axis=1),
        vocals_b=np.concatenate([zeros_pre, res_sz.vocals_b, sb_ok["vocals"][:, :post_n]], axis=1),
        swap_sample=pre_n + res_sz.swap_sample,
        beat_times_sec=[(pre_n + s) / float(SR) for s in res_sz.beat_samples],
        save_plot=False,
    )
    assert qc_sz.passed is True, qc_sz.issues

    # 3) Negative: Track A misaligned by +25 ms in START_ZERO_AT_SWAP STILL fails beat_offset_ms
    sa_drift = _make_synth_stems(bpm, 8, shift_ms=25.0, scale=0.55)
    res_drift = render_transition(sa_drift, sb_intro, spec_sz, sr=SR, already_stretched=True)
    qc_drift = qc_transition(
        preview_audio=res_drift.mixed,
        spec=spec_sz,
        transition_start_sec=0.0,
        transition_end_sec=res_drift.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res_drift.downbeat_samples],
        sr=SR,
        bus_a=res_drift.bus_a,
        bus_b=res_drift.bus_b,
        drums_a=res_drift.drums_a,
        drums_b=res_drift.drums_b,
        vocals_a=res_drift.vocals_a,
        vocals_b=res_drift.vocals_b,
        swap_sample=res_drift.swap_sample,
        beat_times_sec=[s / float(SR) for s in res_drift.beat_samples],
        save_plot=False,
    )
    assert qc_drift.passed is False
    assert qc_drift.beat_offset_ms >= 5.0

    # 4) Negative: Pre-swap Track A dropout (-20 dB) STILL fails QC
    sa_drop = {k: v[:, : 8 * bar_n].copy() for k, v in sa.items()}
    for arr in sa_drop.values():
        arr[:, 2 * bar_n : 4 * bar_n] *= 0.05
    res_drop = render_transition(sa_drop, sb_intro, spec_sz, sr=SR, already_stretched=True)
    qc_drop = qc_transition(
        preview_audio=np.concatenate([pre_a, res_drop.mixed, post_b], axis=1),
        spec=spec_sz,
        transition_start_sec=pre_n / float(SR),
        transition_end_sec=(pre_n + res_drop.mixed.shape[1]) / float(SR),
        downbeat_times_sec=[(pre_n + s) / float(SR) for s in res_drop.downbeat_samples],
        sr=SR,
        bus_a=np.concatenate([pre_a, res_drop.bus_a, zeros_post], axis=1),
        bus_b=np.concatenate([zeros_pre, res_drop.bus_b, post_b], axis=1),
        drums_a=np.concatenate([sa["drums"][:, :pre_n], res_drop.drums_a, zeros_post], axis=1),
        drums_b=np.concatenate([zeros_pre, res_drop.drums_b, sb_ok["drums"][:, :post_n]], axis=1),
        vocals_a=np.concatenate([sa["vocals"][:, :pre_n], res_drop.vocals_a, zeros_post], axis=1),
        vocals_b=np.concatenate([zeros_pre, res_drop.vocals_b, sb_ok["vocals"][:, :post_n]], axis=1),
        swap_sample=pre_n + res_drop.swap_sample,
        beat_times_sec=[(pre_n + s) / float(SR) for s in res_drop.beat_samples],
        save_plot=False,
    )
    assert qc_drop.passed is False
    assert any("Pre-swap" in iss for iss in qc_drop.issues)

    # 5) Negative: Silent Track B after swap_sample STILL fails QC
    silent_b = {k: np.zeros_like(v) for k, v in sb_intro.items()}
    res_sil = render_transition(
        {k: v[:, : 8 * bar_n] for k, v in sa.items()},
        silent_b,
        spec_sz,
        sr=SR,
        already_stretched=True,
    )
    qc_sil = qc_transition(
        preview_audio=res_sil.mixed,
        spec=spec_sz,
        transition_start_sec=0.0,
        transition_end_sec=res_sil.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res_sil.downbeat_samples],
        sr=SR,
        bus_a=res_sil.bus_a,
        bus_b=res_sil.bus_b,
        drums_a=res_sil.drums_a,
        drums_b=res_sil.drums_b,
        vocals_a=res_sil.vocals_a,
        vocals_b=res_sil.vocals_b,
        swap_sample=res_sil.swap_sample,
        beat_times_sec=[s / float(SR) for s in res_sil.beat_samples],
        save_plot=False,
    )
    assert qc_sil.passed is False
    assert any("silent" in iss.lower() for iss in qc_sil.issues)

    # 6) Negative: True peak > 0 dBTP fails QC
    hot_mix = res_cue.mixed.copy()
    hot_mix[:, 100:200] = 1.25
    qc_hot = qc_transition(
        preview_audio=hot_mix,
        spec=spec_cue,
        transition_start_sec=0.0,
        transition_end_sec=hot_mix.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res_cue.downbeat_samples],
        sr=SR,
        bus_a=res_cue.bus_a,
        bus_b=res_cue.bus_b,
        drums_a=res_cue.drums_a,
        drums_b=res_cue.drums_b,
        vocals_a=res_cue.vocals_a,
        vocals_b=res_cue.vocals_b,
        swap_sample=res_cue.swap_sample,
        beat_times_sec=[s / float(SR) for s in res_cue.beat_samples],
        save_plot=False,
    )
    assert qc_hot.passed is False
    assert qc_hot.true_peak_dbtp > 0.0

    # 7) WAV-only fallback in run_qc_for_project preserves swap_sec from PreviewMetadata
    cfg_w, paths_w, state_w = _seed_synthetic_project(
        tmp_path,
        "wav_fallback_qc",
        [
            {"track_id": "a", "bpm": bpm, "stems": sa},
            {"track_id": "b", "bpm": bpm, "stems": sb_ok},
        ],
    )
    plan_w = MixPlan(
        project_name="wav_fallback_qc",
        track_order=["a", "b"],
        transitions=[spec_cue.model_copy(update={"cue_out_bar": 5, "cue_in_bar": 1})],
    )
    atomic_write_json(paths_w.mix_plan_json, plan_w)
    meta_w, _ = render_transition_preview(paths_w, mix_plan=plan_w, transition_index=0, state=state_w, settings=cfg_w, run_qc=False)
    assert meta_w.swap_sec is not None
    # Delete stems so run_qc_for_project hits WAV-only fallback
    for rec in state_w.tracks.values():
        sha = rec.analysis_sha256 or rec.meta.sha256
        for sname in ("drums", "bass", "vocals", "other"):
            paths_w.stem_wav_for(sha, sname).unlink(missing_ok=True)
        paths_w.decoded_wav_for(rec.track_id).unlink(missing_ok=True)
    qc_list = run_qc_for_project(paths_w, index=0, settings=cfg_w)
    assert len(qc_list) == 1 and qc_list[0].passed is True


# ---------------------------------------------------------------------------
# Pillar C — R3 Crossfader Curves & Speeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "curve",
    [
        CrossfaderCurve.SMOOTH_COSINE,
        CrossfaderCurve.EQUAL_POWER,
        CrossfaderCurve.LINEAR,
        CrossfaderCurve.FAST_SLAM,
        CrossfaderCurve.SHARP_CUT,
        CrossfaderCurve.AUTO,
    ],
)
@pytest.mark.parametrize("n_samples", [16, 64, 441, 44100])
def test_r3_crossfader_curves_bounds_and_anti_click(
    curve: CrossfaderCurve, n_samples: int
) -> None:
    c_out, c_in = crossfader_curves(n_samples, curve)
    assert c_out.dtype == np.float32 and c_in.dtype == np.float32
    assert c_out.shape == (n_samples,) and c_in.shape == (n_samples,)
    assert np.isfinite(c_out).all() and np.isfinite(c_in).all()
    assert float(np.min(c_out)) >= 0.0 and float(np.max(c_out)) <= 1.0
    assert float(np.min(c_in)) >= 0.0 and float(np.max(c_in)) <= 1.0
    assert abs(float(c_out[0]) - 1.0) < 1e-5 and abs(float(c_out[-1])) < 1e-5
    assert abs(float(c_in[0])) < 1e-5 and abs(float(c_in[-1]) - 1.0) < 1e-5
    assert np.all(np.diff(c_out) <= 1e-6)
    assert np.all(np.diff(c_in) >= -1e-6)

    mid_power = float(c_out[n_samples // 2] ** 2 + c_in[n_samples // 2] ** 2)
    assert mid_power >= 0.49
    if curve in (CrossfaderCurve.EQUAL_POWER, CrossfaderCurve.FAST_SLAM, CrossfaderCurve.SHARP_CUT, CrossfaderCurve.AUTO):
        assert abs(mid_power - 1.0) < 0.05

    if n_samples >= 44100:
        max_step = float(max(np.max(np.abs(np.diff(c_out))), np.max(np.abs(np.diff(c_in)))))
        assert max_step < 0.05  # smooth anti-click edge even on SHARP_CUT


def _measure_active_xf_samples(env: np.ndarray) -> int:
    # Measure width where bus_b rises from 5% to 95% of its post-transition RMS
    win = 64
    sq = np.mean(env.astype(np.float64) ** 2, axis=0)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    rms = np.sqrt(np.convolve(sq, kernel, mode="same"))
    ref = float(np.median(rms[-max(win, env.shape[1] // 8) :]))
    if ref <= 1e-6:
        return 0
    above_05 = np.flatnonzero(rms >= 0.15 * ref)
    above_95 = np.flatnonzero(rms >= 0.90 * ref)
    if above_05.size == 0 or above_95.size == 0:
        return 0
    return max(0, int(above_95[0]) - int(above_05[0]))


def test_r3_crossfader_speed_duration_ordering_and_custom_beats() -> None:
    bpm = 136.0
    sa = _make_synth_stems(bpm, 8, pad_hz=440.0)
    sb = _make_synth_stems(bpm, 8, pad_hz=660.0)

    overlap_n, beat_n, _, downbeats = compute_transition_grid(bpm, 8, sr=SR)
    sw = compute_swap_sample(overlap_n, downbeats)
    fade_n = 441

    widths_win: dict[CrossfaderSpeed, int] = {}
    widths_bus: dict[CrossfaderSpeed, int] = {}
    for sp in (
        CrossfaderSpeed.SLOW,
        CrossfaderSpeed.MEDIUM,
        CrossfaderSpeed.FAST,
        CrossfaderSpeed.SLAM,
        CrossfaderSpeed.INSTANT,
    ):
        xs, xe, _ = resolve_crossfader_window(
            overlap_n, sw, beat_n, fade_n, CrossfaderCurve.AUTO, sp, None
        )
        widths_win[sp] = xe - xs
        spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.DROP_CUT,
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=8,
            target_bpm=bpm,
            crossfader_speed=sp,
        )
        res = render_transition(sa, sb, spec, sr=SR, already_stretched=True)
        widths_bus[sp] = _measure_active_xf_samples(res.bus_b)

    assert (
        widths_win[CrossfaderSpeed.SLOW]
        > widths_win[CrossfaderSpeed.MEDIUM]
        > widths_win[CrossfaderSpeed.FAST]
        > widths_win[CrossfaderSpeed.SLAM]
        > widths_win[CrossfaderSpeed.INSTANT]
    )
    assert widths_win[CrossfaderSpeed.INSTANT] <= int(0.030 * SR)
    assert widths_win[CrossfaderSpeed.SLOW] >= int(0.60 * overlap_n)
    assert widths_bus[CrossfaderSpeed.SLOW] > widths_bus[CrossfaderSpeed.MEDIUM] > widths_bus[CrossfaderSpeed.FAST] > widths_bus[CrossfaderSpeed.INSTANT]

    # Custom crossfader_beats override
    xs1, xe1, _ = resolve_crossfader_window(
        overlap_n, sw, beat_n, fade_n, CrossfaderCurve.LINEAR, CrossfaderSpeed.AUTO, 1.0
    )
    xs12, xe12, _ = resolve_crossfader_window(
        overlap_n, sw, beat_n, fade_n, CrossfaderCurve.LINEAR, CrossfaderSpeed.AUTO, 12.0
    )
    assert abs((xe1 - xs1) - beat_n) <= 4
    assert abs((xe12 - xs12) - 12 * beat_n) <= 4

    # Pre-swap FILTER_SWEEP & REVERB_WASH remain audible when xf_end <= swap_sample (INSTANT on BASS_SWAP)
    spec_fx = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[
            FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "hpf_up"}),
            FxOverlaySpec(fx_type=FxOverlayType.REVERB_WASH, params={"wet_end": 0.9}),
        ],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        crossfader_speed=CrossfaderSpeed.INSTANT,
    )
    spec_no_fx = spec_fx.model_copy(update={"fx_overlays": []})
    r_fx = render_transition(sa, sb, spec_fx, sr=SR, already_stretched=True)
    r_dry = render_transition(sa, sb, spec_no_fx, sr=SR, already_stretched=True)
    assert r_fx.xf_end_sample is not None and r_fx.xf_end_sample <= r_fx.swap_sample
    pre_diff_rms = float(np.sqrt(np.mean((r_fx.bus_a[:, : r_fx.swap_sample] - r_dry.bus_a[:, : r_fx.swap_sample]) ** 2)))
    assert pre_diff_rms > 0.01


@pytest.mark.parametrize(
    ("base_type", "curve", "speed"),
    [
        (BaseTransitionType.BASS_SWAP, CrossfaderCurve.SMOOTH_COSINE, CrossfaderSpeed.SLOW),
        (BaseTransitionType.BASS_SWAP, CrossfaderCurve.EQUAL_POWER, CrossfaderSpeed.MEDIUM),
        (BaseTransitionType.BASS_SWAP, CrossfaderCurve.LINEAR, CrossfaderSpeed.FAST),
        (BaseTransitionType.BASS_SWAP, CrossfaderCurve.FAST_SLAM, CrossfaderSpeed.SLAM),
        (BaseTransitionType.BASS_SWAP, CrossfaderCurve.SHARP_CUT, CrossfaderSpeed.INSTANT),
        (BaseTransitionType.DROP_CUT, CrossfaderCurve.SHARP_CUT, CrossfaderSpeed.INSTANT),
        (BaseTransitionType.VIRTUAL_EXTENDED_MIX, CrossfaderCurve.EQUAL_POWER, CrossfaderSpeed.MEDIUM),
        (BaseTransitionType.DROP_TO_BREAKDOWN, CrossfaderCurve.EQUAL_POWER, CrossfaderSpeed.SLOW),
    ],
)
def test_r3_all_curves_speeds_pass_qc_and_bass_swap_attenuation(
    base_type: BaseTransitionType,
    curve: CrossfaderCurve,
    speed: CrossfaderSpeed,
) -> None:
    bpm = 136.0
    sa = _make_synth_stems(bpm, 8, scale=0.55)
    sb = _make_synth_stems(bpm, 8, scale=0.55)
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=base_type,
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
        crossfader_curve=curve,
        crossfader_speed=speed,
    )
    res = render_transition(sa, sb, spec, sr=SR, already_stretched=True)
    qc = qc_transition(
        preview_audio=res.mixed,
        spec=spec,
        transition_start_sec=0.0,
        transition_end_sec=res.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
        sr=SR,
        bus_a=res.bus_a,
        bus_b=res.bus_b,
        beat_align_bus_a=res.beat_align_bus_a,
        drums_a=res.drums_a,
        drums_b=res.drums_b,
        vocals_a=res.vocals_a,
        vocals_b=res.vocals_b,
        swap_sample=res.swap_sample,
        beat_times_sec=[s / float(SR) for s in res.beat_samples],
        save_plot=False,
    )
    assert qc.passed is True, qc.issues
    assert qc.bass_clash_db <= -12.0
    assert qc.true_peak_dbtp <= 0.0
    if base_type == BaseTransitionType.BASS_SWAP:
        assert qc.bass_swap_attenuation_db is not None and qc.bass_swap_attenuation_db >= 30.0


# ---------------------------------------------------------------------------
# Pillar D — Planner Validation & Suggestions
# ---------------------------------------------------------------------------


def test_sequencer_validate_mix_plan_at_swap_middle_track_overlap() -> None:
    assert compute_post_swap_bars(8) == 4
    assert compute_post_swap_bars(1) == 1

    da = _dummy_dossier("a", bpm=136.0, bars=32)
    db = _dummy_dossier("b", bpm=136.0, bars=32)
    dc = _dummy_dossier("c", bpm=136.0, bars=32)
    dmap = {"a": da, "b": db, "c": dc}

    def _plan_with(mode: TrackBEntryMode, cue_in_0: int, cue_out_1: int) -> MixPlan:
        return MixPlan(
            project_name="val_swap",
            track_order=["a", "b", "c"],
            transitions=[
                TransitionSpec(
                    index=0,
                    track_a_id="a",
                    track_b_id="b",
                    base_transition=BaseTransitionType.DROP_CUT,
                    cue_out_bar=9,
                    cue_in_bar=cue_in_0,
                    transition_bars=8,
                    target_bpm=136.0,
                    track_b_entry_mode=mode,
                ),
                TransitionSpec(
                    index=1,
                    track_a_id="b",
                    track_b_id="c",
                    base_transition=BaseTransitionType.BASS_SWAP,
                    cue_out_bar=cue_out_1,
                    cue_in_bar=1,
                    transition_bars=8,
                    target_bpm=136.0,
                ),
            ],
        )

    assert compute_next_min_cue_out_bar(_plan_with(TrackBEntryMode.CUE_IN_AT_SWAP, 1, 5).transitions[0]) == 5
    validate_mix_plan(_plan_with(TrackBEntryMode.CUE_IN_AT_SWAP, 1, 5), dmap)
    with pytest.raises(ValueError, match="overlaps"):
        validate_mix_plan(_plan_with(TrackBEntryMode.CUE_IN_AT_SWAP, 1, 4), dmap)

    validate_mix_plan(_plan_with(TrackBEntryMode.START_ZERO_AT_SWAP, 9, 5), dmap)
    with pytest.raises(ValueError, match="overlaps"):
        validate_mix_plan(_plan_with(TrackBEntryMode.START_ZERO_AT_SWAP, 9, 4), dmap)

    # Thu Cuoi structure case: downbeats[0] = 6.85s at 143 BPM -> bar 1 already > post_swap_in_sec (6.713s)
    db_tc = _dummy_dossier("b", bpm=143.0, bars=32)
    bar_sec_tc = 4.0 * 60.0 / 143.0
    st_tc = {"b": {"downbeats": [6.85 + k * bar_sec_tc for k in range(32)]}}
    validate_mix_plan(_plan_with(TrackBEntryMode.START_ZERO_AT_SWAP, 1, 1), {"a": da, "b": db_tc, "c": dc}, structures=st_tc)

    # Legacy AT_TRANSITION_START still rejects bar 8 when cue_in=1, transition_bars=8
    with pytest.raises(ValueError, match="overlaps"):
        validate_mix_plan(_plan_with(TrackBEntryMode.AT_TRANSITION_START, 1, 8), dmap)


def test_cue_selector_r2_r3_suggestions_and_pair_compatibility() -> None:
    assert _COMBO_PALETTE[5] == (BaseTransitionType.BASS_SWAP, (FxOverlayType.LOOP_ROLL,))

    da = _dummy_dossier("a", bpm=136.0, camelot="8A", bars=64)
    db_harm = _dummy_dossier("b", bpm=136.0, camelot="8A", bars=64)
    db_clash = _dummy_dossier("b2", bpm=136.0, camelot="3B", bars=64, bar1_quiet=True, vocal_entry=True)

    suggestions, _, _ = build_transition_suggestions(
        da,
        db_clash,
        cue_out_bar=52,
        cue_in_bar=5,
        transition_bars=8,
        min_cue_out_bar=1,
        total_bars_a=64,
        total_bars_b=64,
    )
    by_id = {s.id: s for s in suggestions}
    for req_id in (
        "breakdown_wash",
        "peak_drop_cut",
        "extended_outro",
        "epic_uplifter_drop",
        "dub_echo_blend",
        "scratch_fx_cut",
        "swap_cue_in_entry",
        "cold_start_0s",
    ):
        assert req_id in by_id
    assert by_id["swap_cue_in_entry"].track_b_entry_mode == TrackBEntryMode.CUE_IN_AT_SWAP
    assert by_id["cold_start_0s"].track_b_entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP
    assert by_id["cold_start_0s"].cue_in_bar == 1
    assert by_id["peak_drop_cut"].crossfader_curve == CrossfaderCurve.SHARP_CUT
    assert by_id["peak_drop_cut"].crossfader_speed == CrossfaderSpeed.INSTANT

    # select_transition_spec keeps backward-compatible AUTO defaults while check_pair_compatibility
    # exposes contrasting pair-aware crossfader recommendations
    spec_harm = select_transition_spec(0, da, db_harm)
    spec_clash = select_transition_spec(0, da, db_clash)
    assert spec_harm.track_b_entry_mode == TrackBEntryMode.AT_TRANSITION_START
    assert spec_harm.crossfader_curve == CrossfaderCurve.AUTO
    assert spec_harm.crossfader_speed == CrossfaderSpeed.AUTO
    assert spec_clash.crossfader_curve == CrossfaderCurve.AUTO

    comp_harm = check_pair_compatibility(da, db_harm)
    comp_clash = check_pair_compatibility(da, db_clash)
    assert comp_harm["recommended_track_b_entry_mode"] == TrackBEntryMode.AT_TRANSITION_START.value
    assert comp_harm["recommended_crossfader_curve"] == CrossfaderCurve.EQUAL_POWER.value
    assert comp_harm["recommended_crossfader_speed"] == CrossfaderSpeed.SLOW.value
    assert comp_clash["recommended_crossfader_curve"] == CrossfaderCurve.FAST_SLAM.value
    assert comp_clash["recommended_crossfader_speed"] == CrossfaderSpeed.FAST.value
    assert any("start_zero_at_swap" in r for r in comp_clash["reasons"])
