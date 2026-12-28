"""Comprehensive tests for Milestone M1: Schema, DSP FX (R1/R2/R4) & DJ Sampler (R3)."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from scipy.signal import butter, sosfilt

from dijay.config import DijaySettings
from dijay.ingest.downloader import compute_sha256
from dijay.mixer import (
    BUILT_IN_SAMPLER_SOUNDS,
    apply_bitcrush,
    apply_echo_freeze,
    apply_flanger_phaser,
    apply_fx_overlay,
    apply_impact_downlifter,
    apply_long_dub_echo,
    apply_pitch_riser,
    apply_pitched_snare_roll,
    apply_scratch_tone_play,
    generate_impact_downlifter,
    generate_pitch_riser,
    generate_pitched_snare_roll,
    load_custom_wav_sample,
    mix_sampler_events_into_buffer,
    qc_transition,
    render_full_mix,
    render_sampler_event,
    render_transition,
    render_transition_preview,
    run_qc_for_project,
    synthesize_sampler_sound,
    validate_sample_wav_path,
)
from dijay.mixer.engine import build_preview_context_with_buses
from dijay.models import (
    BaseTransitionType,
    FxOverlaySpec,
    FxOverlayType,
    MixPlan,
    ProjectState,
    SamplerAnchor,
    SamplerEventSpec,
    SamplerSoundType,
    SourceType,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    TransitionSuggestion,
    atomic_write_json,
    save_project,
)

SR = 44100


def _make_click_track(bpm: float, beats: int, sr: int = SR) -> np.ndarray:
    beat_sec = 60.0 / bpm
    n = int(round(beats * beat_sec * sr))
    mono = np.zeros(n, dtype=np.float64)
    rad = 64
    idx_w = np.arange(-rad, rad + 1, dtype=np.float64)
    pulse = 0.75 * np.exp(-0.5 * (idx_w / 14.0) ** 2) * np.cos(2.0 * np.pi * 1200.0 * (idx_w / sr))
    for k in range(beats):
        c = int(round(k * beat_sec * sr))
        lo = max(0, c - rad)
        hi = min(n, c + rad + 1)
        if hi > lo:
            p0 = lo - (c - rad)
            mono[lo:hi] += pulse[p0 : p0 + (hi - lo)]
    return np.stack([mono, mono], axis=0).astype(np.float32)


def _make_synth_stems(
    bpm: float,
    bars: int,
    *,
    bass_hz: float = 55.0,
    pad_hz: float = 440.0,
    vocal_hz: float = 520.0,
    vocal_bars: set[int] | None = None,
    sr: int = SR,
) -> dict[str, np.ndarray]:
    beat_sec = 60.0 / bpm
    total_beats = bars * 4
    n = int(round(total_beats * beat_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr

    drums_mono = _make_click_track(bpm, total_beats, sr=sr)[0].astype(np.float64) * 0.40
    kick_len = int(0.11 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick = 0.25 * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk / 0.02))) * np.exp(-tk / 0.04)
    for k in range(total_beats):
        s = int(round(k * beat_sec * sr))
        e = min(n, s + kick_len)
        drums_mono[s:e] += kick[: e - s]

    bass_mono = 0.30 * np.sin(2.0 * np.pi * bass_hz * t)
    other_l = 0.14 * np.sin(2.0 * np.pi * pad_hz * t) + 0.06 * np.sin(2.0 * np.pi * 2.0 * pad_hz * t)
    other_r = 0.14 * np.sin(2.0 * np.pi * (pad_hz * 1.002) * t + 0.2) + 0.06 * np.sin(
        2.0 * np.pi * 2.0 * pad_hz * t
    )

    vox_mono = np.zeros(n, dtype=np.float64)
    if vocal_bars:
        bar_n = int(round(4.0 * beat_sec * sr))
        fn = min(441, bar_n // 8)
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
        for b in sorted(vocal_bars):
            s = max(0, (b - 1) * bar_n)
            e = min(n, b * bar_n)
            if e <= s:
                continue
            tv = np.arange(e - s, dtype=np.float64) / sr
            sig = 0.24 * np.sin(2.0 * np.pi * vocal_hz * tv) + 0.10 * np.sin(
                2.0 * np.pi * 1.5 * vocal_hz * tv
            )
            if e - s > 2 * fn:
                sig[:fn] *= ramp
                sig[-fn:] *= ramp[::-1]
            vox_mono[s:e] = sig

    return {
        "drums": np.stack([drums_mono, drums_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "bass": np.stack([bass_mono, bass_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "vocals": np.stack([vox_mono, vox_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "other": np.stack([other_l, other_r], axis=0).astype(np.float32) * np.float32(0.55),
    }


def _band_rms_db(audio: np.ndarray, low_hz: float, high_hz: float, sr: int = SR) -> float:
    sos = butter(4, [low_hz, high_hz], btype="band", fs=sr, output="sos")
    bp = sosfilt(sos, audio.astype(np.float64), axis=1)
    rms = float(np.sqrt(np.mean(bp * bp)))
    return float(20.0 * math.log10(max(rms, 1e-6)))


def _spectral_centroid_hz(audio: np.ndarray, sr: int = SR) -> float:
    mono = 0.5 * (audio[0].astype(np.float64) + audio[1].astype(np.float64))
    if mono.size == 0:
        return 0.0
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    denom = float(np.sum(mag))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(freqs * mag) / denom)


# ---------------------------------------------------------------------------
# 1. Schema, Config & Legacy MixPlan Backward Compatibility
# ---------------------------------------------------------------------------


def test_config_and_schema_extensions_and_legacy_compat(tmp_path: Path) -> None:
    cfg = DijaySettings(projects_dir=tmp_path / "projects")
    assert cfg.sampler_default_gain_db == -6.0
    assert cfg.sampler_max_custom_wav_bytes == 50 * 1024 * 1024

    paths = cfg.get_project_paths("demo_proj")
    paths.ensure_dirs()
    assert paths.samples_dir == paths.root / "samples"
    assert paths.samples_dir.is_dir()
    assert paths.sample_wav_for("drop.wav") == paths.samples_dir / "drop.wav"

    # 17 FxOverlayType values (9 legacy + 8 new R1/R2/R4)
    assert len(FxOverlayType) == 17
    for expected in (
        "pitch_riser",
        "pitched_snare_roll",
        "impact_downlifter",
        "long_dub_echo",
        "echo_freeze",
        "flanger_phaser",
        "bitcrush",
        "scratch_tone_play",
    ):
        assert FxOverlayType(expected).value == expected

    # max_length=2 invariant preserved on TransitionSpec & TransitionSuggestion
    with pytest.raises(ValidationError):
        TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            fx_overlays=[
                FxOverlaySpec(fx_type=FxOverlayType.PITCH_RISER),
                FxOverlaySpec(fx_type=FxOverlayType.IMPACT_DOWNLIFTER),
                FxOverlaySpec(fx_type=FxOverlayType.BITCRUSH),
            ],
            cue_out_bar=1,
            cue_in_bar=1,
            target_bpm=136.0,
        )
    with pytest.raises(ValidationError):
        TransitionSuggestion(
            id="s1",
            label="too many",
            base_transition=BaseTransitionType.BASS_SWAP,
            fx_overlays=[
                FxOverlaySpec(fx_type=FxOverlayType.PITCH_RISER),
                FxOverlaySpec(fx_type=FxOverlayType.ECHO_FREEZE),
                FxOverlaySpec(fx_type=FxOverlayType.BITCRUSH),
            ],
        )

    # 10 SamplerSoundType values + 3 SamplerAnchor values
    assert len(SamplerSoundType) == 10
    assert len(SamplerAnchor) == 3

    # CUSTOM_WAV requires wav_path; built-in presets do not
    with pytest.raises(ValidationError, match="wav_path"):
        SamplerEventSpec(sound=SamplerSoundType.CUSTOM_WAV)
    ok_preset = SamplerEventSpec(sound=SamplerSoundType.AIRHORN)
    assert ok_preset.wav_path is None
    ok_override = SamplerEventSpec(sound=SamplerSoundType.VOCAL_DROP, wav_path="dj_tag.wav")
    assert ok_override.wav_path == "dj_tag.wav"

    # Syntax / path-traversal checks in SamplerEventSpec
    for bad_path in ("", "../secret.wav", "samples/../../etc.wav", "sub\\tag.wav", "tag\x00.wav", "tag.mp3"):
        with pytest.raises(ValidationError):
            SamplerEventSpec(sound=SamplerSoundType.VOCAL_DROP, wav_path=bad_path)

    # TransitionSpec.sampler_events max_length=8 & transition_index consistency
    with pytest.raises(ValidationError):
        TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=1,
            cue_in_bar=1,
            target_bpm=136.0,
            sampler_events=[SamplerEventSpec(sound=SamplerSoundType.AIRHORN) for _ in range(9)],
        )
    with pytest.raises(ValidationError, match="mismatched"):
        TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=1,
            cue_in_bar=1,
            target_bpm=136.0,
            sampler_events=[SamplerEventSpec(sound=SamplerSoundType.AIRHORN, transition_index=2)],
        )

    # MixPlan.sampler_events requires transition_index or track_id
    with pytest.raises(ValidationError, match="transition_index"):
        MixPlan(
            project_name="p",
            track_order=["a", "b"],
            sampler_events=[SamplerEventSpec(sound=SamplerSoundType.SIREN)],
        )

    # Legacy mix_plan.json backward compatibility (no sampler_events fields anywhere)
    legacy_payload = {
        "project_name": "legacy_set",
        "track_order": ["t1", "t2"],
        "transitions": [
            {
                "index": 0,
                "track_a_id": "t1",
                "track_b_id": "t2",
                "base_transition": "bass_swap",
                "fx_overlays": ["filter_sweep"],
                "cue_out_bar": 9,
                "cue_in_bar": 1,
                "transition_bars": 8,
                "target_bpm": 136.0,
            }
        ],
    }
    legacy_plan = MixPlan.model_validate_json(json.dumps(legacy_payload))
    assert legacy_plan.sampler_events == []
    assert legacy_plan.transitions[0].sampler_events == []
    assert legacy_plan.transitions[0].fx_overlays[0].fx_type == FxOverlayType.FILTER_SWEEP


# ---------------------------------------------------------------------------
# 2. R1, R2, R4 Standalone DSP Signatures & Stem Dispatcher
# ---------------------------------------------------------------------------


def test_r1_dsp_pitch_riser_snare_roll_and_impact_downlifter() -> None:
    bpm = 136.0
    beat_n = int(round((60.0 / bpm) * SR))

    # 1. Pitch Riser: spectral centroid & RMS climb cleanly from first quarter to last quarter
    riser = generate_pitch_riser(16 * beat_n, sr=SR, bpm=bpm, bars=4, start_hz=110.0, end_hz=1760.0)
    assert riser.shape == (2, 16 * beat_n)
    assert riser.dtype == np.float32
    assert np.isfinite(riser).all()
    assert _spectral_centroid_hz(riser[:, -4 * beat_n :]) > _spectral_centroid_hz(riser[:, : 4 * beat_n]) + 300.0

    # apply_pitch_riser hybrid & vocal_loop modes
    t = np.arange(8 * beat_n, dtype=np.float64) / SR
    tone = np.stack([0.3 * np.sin(2.0 * np.pi * 440.0 * t)] * 2).astype(np.float32)
    for mode in ("synth", "vocal_loop", "hybrid"):
        out_pr = apply_pitch_riser(tone, sr=SR, bpm=bpm, bars=2, mode=mode)
        assert out_pr.shape == tone.shape and out_pr.dtype == np.float32 and np.isfinite(out_pr).all()

    # 2. Pitched Snare Roll: accelerating hits + rising pitch from early to late
    roll = generate_pitched_snare_roll(
        16 * beat_n, sr=SR, bpm=bpm, start_pitch_semitones=0.0, end_pitch_semitones=12.0, final_1_32=True
    )
    assert roll.shape == (2, 16 * beat_n) and roll.dtype == np.float32 and np.isfinite(roll).all()
    assert _spectral_centroid_hz(roll[:, -2 * beat_n :]) > _spectral_centroid_hz(roll[:, : 4 * beat_n])
    out_roll = apply_pitched_snare_roll(tone, sr=SR, bpm=bpm)
    assert out_roll.shape == tone.shape and np.isfinite(out_roll).all()

    # 3. Impact + Downlifter: boom energy in first 0.35s + HF exhaust decay
    dl = generate_impact_downlifter(8 * beat_n, sr=SR, bpm=bpm, boom_enabled=True)
    assert dl.shape == (2, 8 * beat_n) and dl.dtype == np.float32 and np.isfinite(dl).all()
    sub_early = _band_rms_db(dl[:, : int(0.35 * SR)], 25.0, 110.0)
    sub_late = _band_rms_db(dl[:, -2 * beat_n :], 25.0, 110.0)
    assert sub_early > sub_late + 15.0
    out_dl = apply_impact_downlifter(tone, sr=SR, bpm=bpm, downlifter_beats=4.0)
    assert out_dl.shape == tone.shape and np.isfinite(out_dl).all()


def test_r2_and_r4_dsp_signatures_and_stem_isolation() -> None:
    bpm = 136.0
    beat_n = int(round((60.0 / bpm) * SR))
    t = np.arange(8 * beat_n, dtype=np.float64) / SR
    rich = np.stack(
        [
            0.35 * np.sin(2.0 * np.pi * 60.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 3200.0 * t)
        ]
        * 2
    ).astype(np.float32)

    # 1. Long Dub Echo (2-4 bars, fb=0.80, >=260 Hz 6th-order HPF): <120Hz strongly cut, tail progressively darkens
    dub = apply_long_dub_echo(rich, sr=SR, bpm=bpm, feedback=0.80, tail_beats=12.0, extend_tail=True)
    expected_tail_n = int(round(12.0 * (60.0 / bpm) * SR))
    assert dub.shape == (2, rich.shape[1] + expected_tail_n)
    assert dub.dtype == np.float32 and np.isfinite(dub).all()
    tail_only = dub[:, rich.shape[1] :]
    sub_in = _band_rms_db(rich, 25.0, 120.0)
    sub_tail = _band_rms_db(tail_only, 25.0, 120.0)
    assert sub_in - sub_tail > 35.0
    assert _spectral_centroid_hz(tail_only[:, : 4 * beat_n]) > _spectral_centroid_hz(tail_only[:, -4 * beat_n :])

    # 2. Echo Freeze: sustained tail + clean cut fade at end
    frz = apply_echo_freeze(rich, sr=SR, bpm=bpm, grab_beats=0.75, freeze_beats=8.0, extend_tail=True)
    expected_frz_n = int(round(8.0 * (60.0 / bpm) * SR))
    assert frz.shape == (2, rich.shape[1] + expected_frz_n)
    assert frz.dtype == np.float32 and np.isfinite(frz).all()
    frz_tail = frz[:, rich.shape[1] :]
    assert float(np.sqrt(np.mean(frz_tail[:, 2 * beat_n : 5 * beat_n] ** 2))) > 0.01
    assert float(np.max(np.abs(frz_tail[:, -32:]))) < 0.03

    # 3. Flanger / Jet / Phaser
    for mode in ("flanger", "jet", "phaser"):
        fl = apply_flanger_phaser(rich, sr=SR, bpm=bpm, mode=mode)
        assert fl.shape == rich.shape and fl.dtype == np.float32 and np.isfinite(fl).all()
        assert float(np.max(np.abs(fl - rich))) > 0.01

    # 4. Bitcrush (sweep=True & False)
    for sw in (True, False):
        bc = apply_bitcrush(rich, sr=SR, bpm=bpm, bit_depth=5.0, downsample_factor=6.0, sweep=sw)
        assert bc.shape == rich.shape and bc.dtype == np.float32 and np.isfinite(bc).all()
        assert float(np.max(np.abs(bc - rich))) > 0.02

    # 5. Scratch / Tone Play (all 4 modes)
    for sc_mode in ("baby_scratch", "transform", "tone_play", "combo"):
        sc = apply_scratch_tone_play(rich, sr=SR, bpm=bpm, mode=sc_mode, scratch_beats=4.0)
        assert sc.shape == rich.shape and sc.dtype == np.float32 and np.isfinite(sc).all()

    # 6. Stem-dict dispatcher leaves 'bass' untouched for FLANGER_PHASER / BITCRUSH / SCRATCH_TONE_PLAY
    stems = _make_synth_stems(bpm, bars=2)
    for fx_t in (FxOverlayType.FLANGER_PHASER, FxOverlayType.BITCRUSH, FxOverlayType.SCRATCH_TONE_PLAY):
        out_stems = apply_fx_overlay(stems, FxOverlaySpec(fx_type=fx_t), bpm=bpm, sr=SR)
        assert isinstance(out_stems, dict)
        np.testing.assert_array_equal(out_stems["bass"], stems["bass"])


# ---------------------------------------------------------------------------
# 3. All 8 New FX Overlays in Composable Transitions + Automated QC
# ---------------------------------------------------------------------------


_NEW_FX_PARAMS: list[tuple[FxOverlayType, dict[str, object]]] = [
    (FxOverlayType.PITCH_RISER, {"bars": 4, "mode": "hybrid"}),
    (FxOverlayType.PITCHED_SNARE_ROLL, {"bars": 4, "final_1_32": True}),
    (FxOverlayType.IMPACT_DOWNLIFTER, {"downlifter_beats": 8.0, "boom_enabled": True}),
    (FxOverlayType.LONG_DUB_ECHO, {"mode": "full_mix", "feedback": 0.82, "tail_beats": 12.0}),
    (FxOverlayType.ECHO_FREEZE, {"target": "both", "freeze_beats": 6.0}),
    (FxOverlayType.FLANGER_PHASER, {"mode": "jet"}),
    (FxOverlayType.BITCRUSH, {"bit_depth": 6.0, "downsample_factor": 4.0, "sweep": True}),
    (FxOverlayType.SCRATCH_TONE_PLAY, {"mode": "combo", "scratch_beats": 4.0}),
]


@pytest.mark.parametrize(("fx_type", "params"), _NEW_FX_PARAMS)
def test_all_eight_new_fx_in_render_transition_and_qc(
    fx_type: FxOverlayType, params: dict[str, object]
) -> None:
    bpm = 136.0
    stems_a = _make_synth_stems(bpm, bars=8, bass_hz=55.0, pad_hz=440.0, vocal_bars={2, 3, 4})
    stems_b = _make_synth_stems(bpm, bars=8, bass_hz=60.0, pad_hz=523.25, vocal_bars={6, 7})

    # Standalone apply_fx_overlay check
    bus_4b = (stems_a["drums"] + stems_a["bass"] + stems_a["other"] + stems_a["vocals"])[
        :, : int(round(4 * (60.0 / bpm) * SR))
    ]
    out_fx = apply_fx_overlay(bus_4b, FxOverlaySpec(fx_type=fx_type, params=params), bpm=bpm, sr=SR)
    assert out_fx.shape == bus_4b.shape and out_fx.dtype == np.float32 and np.isfinite(out_fx).all()

    # Transition render + QC
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[FxOverlaySpec(fx_type=fx_type, params=params)],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    res = render_transition(stems_a, stems_b, spec, bpm_a=bpm, bpm_b=bpm, sr=SR)

    assert res.mixed.dtype == np.float32
    assert res.mixed.shape[0] == 2
    assert np.isfinite(res.mixed).all()
    assert float(np.max(np.abs(res.mixed))) <= 1.0
    assert float(np.max(np.abs(np.diff(res.mixed, axis=1)))) < 0.35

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
    assert qc.bass_swap_attenuation_db is not None and qc.bass_swap_attenuation_db >= 30.0
    assert qc.bass_clash_db <= -12.0
    assert qc.beat_offset_ms < 5.0
    assert qc.true_peak_dbtp <= 0.0
    assert qc.passed is True, f"{fx_type.value} failed QC: {qc.issues}"


# ---------------------------------------------------------------------------
# 4. R3 DJ Sampler: All 10 Sounds, Custom .wav Resampling/Pitch/Security
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sound", BUILT_IN_SAMPLER_SOUNDS)
def test_r3_all_built_in_sampler_sounds(sound: SamplerSoundType) -> None:
    buf = synthesize_sampler_sound(sound, sr=SR, bpm=136.0)
    assert buf.ndim == 2 and buf.shape[0] == 2 and buf.shape[1] > 100
    assert buf.dtype == np.float32
    assert np.isfinite(buf).all()
    peak = float(np.max(np.abs(buf)))
    assert 0.05 < peak <= 0.71
    # Cosine micro-fades guarantee click-free edges
    assert float(np.max(np.abs(buf[:, 0]))) < 0.02
    assert float(np.max(np.abs(buf[:, -1]))) < 0.02


def test_r3_builtin_real_wav_samples_and_dsp_fallback() -> None:
    from dijay.mixer.sampler import (
        BUILTIN_PRESET_WAVS,
        get_builtin_sample_path,
        list_builtin_sample_files,
    )

    files = list_builtin_sample_files()
    assert len(files) >= 8
    for sound, fname in BUILTIN_PRESET_WAVS.items():
        path = get_builtin_sample_path(sound)
        assert path is not None and path.name == fname and path.is_file()
        real_buf = synthesize_sampler_sound(sound, sr=SR, bpm=136.0)
        dsp_buf = synthesize_sampler_sound(
            sound, sr=SR, bpm=136.0, params={"use_dsp_fallback": True}
        )
        assert real_buf.shape[0] == 2 and dsp_buf.shape[0] == 2
        assert real_buf.shape != dsp_buf.shape or not np.allclose(real_buf, dsp_buf)

    # Variant selection ("short" hey & "buildup" keo gio)
    short_hey = get_builtin_sample_path(SamplerSoundType.HYPE_MC, {"variant": "short"})
    buildup = get_builtin_sample_path(SamplerSoundType.SIREN, {"variant": "buildup"})
    assert short_hey is not None and short_hey.name == "vocal_hey_short.wav"
    assert buildup is not None and buildup.name == "fx_club_buildup_keogio.wav"


def test_r3_reverse_cymbal_alignment_custom_wav_pitch_and_security(tmp_path: Path) -> None:
    proj_root = tmp_path / "proj"
    samples_dir = proj_root / "samples"
    samples_dir.mkdir(parents=True)

    # 1. Reverse cymbal crash pre-roll aligns impact right on target beat
    bpm = 136.0
    beat_n = int(round((60.0 / bpm) * SR))
    rev_ev = SamplerEventSpec(sound=SamplerSoundType.REVERSE_CYMBAL_CRASH, duration_beats=2.0, gain_db=-3.0)
    rev_buf, trig_off = render_sampler_event(rev_ev, sr=SR, bpm=bpm)
    assert trig_off == pytest.approx(2 * beat_n, abs=4)

    target_beat_idx = 4 * beat_n
    host = np.zeros((2, 10 * beat_n), dtype=np.float32)
    mixed, warns = mix_sampler_events_into_buffer(host, [(target_beat_idx, rev_ev)], sr=SR, bpm=bpm)
    assert not warns
    assert np.isfinite(mixed).all()
    # Swell exists before target_beat_idx; impact crash peaks right after target_beat_idx
    pre_rms = float(np.sqrt(np.mean(mixed[:, 2 * beat_n : target_beat_idx] ** 2)))
    post_rms = float(np.sqrt(np.mean(mixed[:, target_beat_idx : target_beat_idx + beat_n // 2] ** 2)))
    assert pre_rms > 0.01 and post_rms > pre_rms

    # 2. Custom mono 48 kHz WAV -> resampled to 44100 Hz stereo float32 + clamped <= 0.707
    sr_48 = 48000
    t48 = np.arange(int(0.5 * sr_48), dtype=np.float32) / float(sr_48)
    mono_hot = (0.98 * np.sin(2.0 * np.pi * 880.0 * t48)).astype(np.float32)
    wav_48 = samples_dir / "vocal_tag_48k.wav"
    sf.write(str(wav_48), mono_hot, sr_48, subtype="FLOAT")

    loaded = load_custom_wav_sample("vocal_tag_48k.wav", sr=SR, project_root=proj_root)
    assert loaded.shape == (2, pytest.approx(int(0.5 * SR), abs=4))
    assert loaded.dtype == np.float32
    assert float(np.max(np.abs(loaded))) <= 0.708
    np.testing.assert_allclose(loaded[0], loaded[1], atol=1e-5)

    # 4-channel WAV -> truncated to stereo
    wav_4ch = samples_dir / "quad.wav"
    sf.write(str(wav_4ch), np.ones((22050, 4), dtype=np.float32) * 0.25, SR, subtype="FLOAT")
    loaded_4ch = load_custom_wav_sample("samples/quad.wav", sr=SR, project_root=proj_root)
    assert loaded_4ch.shape[0] == 2

    # Built-in VOCAL_DROP with wav_path override loads custom WAV; without wav_path synthesizes
    ev_vox_custom = SamplerEventSpec(
        sound=SamplerSoundType.VOCAL_DROP, wav_path="vocal_tag_48k.wav", pitch_semitones=4.0, gain_db=0.0
    )
    buf_custom, off_custom = render_sampler_event(ev_vox_custom, sr=SR, bpm=bpm, project_root=proj_root)
    assert off_custom == 0
    assert buf_custom.shape[0] == 2 and np.isfinite(buf_custom).all()
    assert float(np.max(np.abs(buf_custom))) <= 0.708

    # Path-traversal & outside-directory rejection
    outside = tmp_path / "outside.wav"
    sf.write(str(outside), np.zeros((4410, 2), dtype=np.float32), SR)
    with pytest.raises(PermissionError):
        validate_sample_wav_path(outside, project_root=proj_root)
    with pytest.raises(ValueError):
        validate_sample_wav_path("../outside.wav", project_root=proj_root)
    with pytest.raises(FileNotFoundError):
        validate_sample_wav_path("does_not_exist.wav", project_root=proj_root)

    # Symlink escaping project_root rejected
    escape_link = samples_dir / "escape.wav"
    escape_link.symlink_to(outside)
    with pytest.raises(PermissionError):
        validate_sample_wav_path("escape.wav", project_root=proj_root)

    # Truncation head/tail micro-fades & peak ceiling 0.96
    loud_host = np.ones((2, beat_n), dtype=np.float32) * 0.85
    ev_long = SamplerEventSpec(sound=SamplerSoundType.SIREN, gain_db=0.0, duration_beats=4.0)
    capped, c_warns = mix_sampler_events_into_buffer(
        loud_host, [(-beat_n // 2, ev_long)], sr=SR, bpm=bpm, peak_ceiling=0.96
    )
    assert float(np.max(np.abs(capped))) <= 0.9601
    assert c_warns

    # TransitionSpec.sampler_events with beatgrid snapping + QC
    stems_a = _make_synth_stems(bpm, bars=8)
    stems_b = _make_synth_stems(bpm, bars=8, bass_hz=60.0, pad_hz=523.25)
    tr_spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.PITCH_RISER, params={"bars": 4})],
        sampler_events=[
            SamplerEventSpec(
                sound=SamplerSoundType.AIRHORN,
                anchor=SamplerAnchor.SWAP,
                beat_offset=-0.03,  # snaps to 0.0 (snap_subdivision=0.25)
                gain_db=-9.0,
            ),
            SamplerEventSpec(
                sound=SamplerSoundType.CUSTOM_WAV,
                wav_path="vocal_tag_48k.wav",
                anchor=SamplerAnchor.SWAP,
                beat_offset=-2.0,
                gain_db=-6.0,
            ),
        ],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    res = render_transition(stems_a, stems_b, tr_spec, bpm_a=bpm, bpm_b=bpm, sr=SR, project_root=proj_root)
    assert res.beat_align_bus_a is not None
    qc = qc_transition(
        res.mixed,
        tr_spec,
        0.0,
        res.mixed.shape[1] / float(SR),
        [s / float(SR) for s in res.downbeat_samples],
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


# ---------------------------------------------------------------------------
# 5. Full-Set Streaming Chunk-Boundary Pre-Roll, Preview & QC Cache Invalidation
# ---------------------------------------------------------------------------


def test_full_mix_chunk_boundary_preroll_preview_and_qc_sample_mtime(tmp_path: Path) -> None:
    bpm = 136.0
    bars = 16
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    proj_name = "sampler_stream_proj"
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()

    # Custom DJ drop wav in samples/
    t_s = np.arange(int(0.4 * SR), dtype=np.float32) / float(SR)
    custom_tone = np.stack([0.6 * np.sin(2.0 * np.pi * 1500.0 * t_s)] * 2, axis=1)
    sample_file = paths.sample_wav_for("hype_drop.wav")
    sf.write(str(sample_file), custom_tone, SR, subtype="FLOAT")

    records: dict[str, TrackRecord] = {}
    for idx, tid in enumerate(("t1", "t2")):
        stems = _make_synth_stems(bpm, bars, bass_hz=55.0 + idx * 5.0, pad_hz=440.0 + idx * 60.0)
        mix = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        raw_wav = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw_wav), mix.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw_wav)
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")

        downbeats = [round(b * bar_dur, 6) for b in range(bars)]
        beats = [round(k * beat_sec, 6) for k in range(bars * 4)]
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": beats,
                "downbeats": downbeats,
                "segments": [
                    {"label": "drop", "start_sec": 0.0, "end_sec": bars * bar_dur, "start_bar": 0, "end_bar": bars}
                ],
                "bar_energy": [
                    {"bar": b, "label": "drop", "drums_bass_energy": 0.8, "vocal_active": False}
                    for b in range(bars)
                ],
            },
        )
        records[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=TrackMeta(
                track_id=tid,
                source_url_or_path=str(raw_wav),
                source_type=SourceType.LOCAL,
                extractor="local_file",
                original_ext="wav",
                title=f"Track {idx + 1}",
                duration_sec=bars * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )

    state = ProjectState(project_name=proj_name, tracks=records)
    save_project(paths.project_json, state)

    # Plan with BOTH transition_index (negative beat_offset + reverse_cymbal pre-roll)
    # and track/bar/beat MixPlan.sampler_events
    plan = MixPlan(
        project_name=proj_name,
        track_order=["t1", "t2"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t1",
                track_b_id="t2",
                base_transition=BaseTransitionType.BASS_SWAP,
                fx_overlays=[
                    FxOverlaySpec(fx_type=FxOverlayType.PITCH_RISER, params={"bars": 4}),
                    FxOverlaySpec(fx_type=FxOverlayType.IMPACT_DOWNLIFTER, params={"downlifter_beats": 4.0}),
                ],
                cue_out_bar=9,
                cue_in_bar=1,
                transition_bars=4,
                target_bpm=bpm,
            )
        ],
        sampler_events=[
            SamplerEventSpec(
                sound=SamplerSoundType.REVERSE_CYMBAL_CRASH,
                transition_index=0,
                anchor=SamplerAnchor.TRANSITION_START,
                beat_offset=-1.0,  # pre-roll extends ~4 beats BEFORE transition_start across chunk seam!
                duration_beats=3.0,
                gain_db=-3.0,
            ),
            SamplerEventSpec(
                sound=SamplerSoundType.CUSTOM_WAV,
                wav_path="hype_drop.wav",
                track_id="t1",
                bar=6,
                beat=1.0,
                gain_db=-3.0,
            ),
        ],
    )
    atomic_write_json(paths.mix_plan_json, plan)

    # Render full mix with tiny chunk_sec=2.0 to force multiple chunk flushes across solo->transition
    full_res = render_full_mix(paths, plan, settings=settings, state=state, chunk_sec=2.0)
    assert full_res.output_wav.is_file()
    full_buf, full_sr = sf.read(str(full_res.output_wav), dtype="float32", always_2d=True)
    assert full_sr == SR and full_buf.shape[1] == 2
    full_2xn = full_buf.T
    assert np.isfinite(full_2xn).all()
    assert float(np.max(np.abs(full_2xn))) <= 0.98

    # Compare against baseline without MixPlan.sampler_events to verify exact energy injection
    plan_no_samp = plan.model_copy(update={"sampler_events": []})
    base_wav = tmp_path / "base_mix.wav"
    render_full_mix(paths, plan_no_samp, output=base_wav, settings=settings, state=state, chunk_sec=2.0)
    base_buf, _ = sf.read(str(base_wav), dtype="float32", always_2d=True)
    diff = full_2xn - base_buf.T

    # 1. Track/bar/beat custom_wav at t1 bar 6 beat 1.0 (~5 * bar_dur) injected accurately
    bar6_samp = int(round(5.0 * bar_dur * SR))
    assert float(np.max(np.abs(diff[:, bar6_samp : bar6_samp + int(0.3 * SR)]))) > 0.15

    # 2. Reverse cymbal pre-roll before transition start (bar 9 = 8 * bar_dur) crosses solo chunk boundary!
    tr0_start = int(round(8.0 * bar_dur * SR))
    assert float(np.max(np.abs(diff[:, tr0_start - int(2.5 * beat_sec * SR) : tr0_start]))) > 0.03

    # Preview context + render_transition_preview also inject MixPlan.sampler_events
    ctx = build_preview_context_with_buses(paths, state, plan, 0, settings=settings)
    assert np.isfinite(ctx["preview_audio"]).all()
    _, qc_res = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert qc_res is not None and qc_res.passed is True, qc_res.issues

    # Touching a sample WAV in samples/ invalidates QC cache in run_qc_for_project
    qc_json = paths.previews_dir / "noi_01_02_qc.json"
    old_mtime = qc_json.stat().st_mtime_ns
    time.sleep(0.02)
    now_ns = time.time_ns()
    os.utime(sample_file, ns=(now_ns, now_ns))
    qcs = run_qc_for_project(paths, index=0, settings=settings)
    assert len(qcs) == 1 and qcs[0].passed is True
    assert qc_json.stat().st_mtime_ns > old_mtime
