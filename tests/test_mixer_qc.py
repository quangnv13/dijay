"""Gate 4 unit and integration tests for dijay M4 (stretch, fx, transitions, qc, engine, CLI)."""

from __future__ import annotations

import json
import logging
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt
from typer.testing import CliRunner

from dijay.cli import app as cli_app
from dijay.config import DijaySettings
from dijay.ingest.downloader import compute_sha256
from dijay.mixer.engine import (
    _StreamingWavWriter,
    build_preview_context_with_buses,
    get_track_num_samples,
    load_track_analysis,
    load_track_stems,
    render_full_mix,
    render_previews,
    render_transition_preview,
)
from dijay.mixer.fx import (
    apply_backspin,
    apply_filter_sweep,
    apply_fx_overlay,
    apply_loop_roll,
    apply_reverb_wash,
    apply_spiral_out,
    apply_trans_gate,
    apply_vinyl_brake,
    apply_vocal_echo_out,
    generate_riser_build,
)
from dijay.mixer.qc import qc_transition, run_qc_for_project
from dijay.mixer.stretch import (
    StretchLimitError,
    ramp_bpm_segment,
    ramp_bpm_stems,
    time_stretch_audio,
    validate_bpm_stretch,
)
from dijay.mixer.transitions import StemSet, render_transition
from dijay.models import (
    BaseTransitionType,
    FxOverlaySpec,
    FxOverlayType,
    MixPlan,
    PreviewMetadata,
    ProjectState,
    SourceType,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionQCResult,
    TransitionSpec,
    atomic_write_json,
    save_project,
)

SR = 44100


def _ffprobe_audio(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(proc.stdout)["streams"]
    return next(s for s in streams if s["codec_type"] == "audio")


def _make_click_track(bpm: float, beats: int, sr: int = SR, shift_ms: float = 0.0) -> np.ndarray:
    """Synthesize symmetric Gaussian-windowed 1.2 kHz clicks centered on beat grid."""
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
    sr: int = SR,
) -> dict[str, np.ndarray]:
    """Build realistic 4-stem `(2, N)` float32 synthetic EDM track."""
    beat_sec = 60.0 / bpm
    total_beats = bars * 4
    n = int(round(total_beats * beat_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # Drums: transient Gaussian beat click + 90 Hz kick body
    drums_mono = _make_click_track(bpm, total_beats, sr=sr)[0].astype(np.float64) * 0.40
    kick_len = int(0.11 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick = 0.25 * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk / 0.02))) * np.exp(-tk / 0.04)
    for k in range(total_beats):
        s = int(round(k * beat_sec * sr))
        e = min(n, s + kick_len)
        drums_mono[s:e] += kick[: e - s]

    # Bass: steady sub wave
    bass_mono = 0.30 * np.sin(2.0 * np.pi * bass_hz * t)

    # Other: stereo synth pad
    other_l = 0.14 * np.sin(2.0 * np.pi * pad_hz * t) + 0.06 * np.sin(2.0 * np.pi * 2.0 * pad_hz * t)
    other_r = 0.14 * np.sin(2.0 * np.pi * (pad_hz * 1.002) * t + 0.2) + 0.06 * np.sin(
        2.0 * np.pi * 2.0 * pad_hz * t
    )

    # Vocals: active only in requested 1-based bars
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


# ---------------------------------------------------------------------------
# Gate 4 Test 1: Stretch Guard, Float32 Preservation & Click Alignment
# ---------------------------------------------------------------------------


def test_bpm_stretch_guard_and_click_alignment(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(StretchLimitError):
        validate_bpm_stretch(130.0, 139.0)  # +6.92% > 6%

    with pytest.raises(ValueError):
        validate_bpm_stretch(140.0, 130.0)  # -7.14% > 6%

    with caplog.at_level(logging.WARNING):
        pct, warns = validate_bpm_stretch(130.0, 136.8)  # +5.23% >= 5%
    assert 5.0 <= pct <= 6.0
    assert len(warns) == 1
    assert any("warning threshold" in rec.message for rec in caplog.records)

    # Preserve > 1.0 float32 peaks through rubberband FLOAT WAV path (not PCM_16!)
    t = np.arange(SR, dtype=np.float64) / SR
    hot_sine = np.stack([1.25 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)
    stretched_hot = time_stretch_audio(hot_sine, sr=SR, rate=136.0 / 134.0)
    assert stretched_hot.dtype == np.float32
    assert stretched_hot.shape[0] == 2
    assert float(np.max(np.abs(stretched_hot))) > 1.05

    # 134 -> 138 BPM click-track smooth ramp: beat alignment < 5 ms & stem parity
    clicks = _make_click_track(134.0, beats=16, sr=SR)
    res = ramp_bpm_segment(clicks, sr=SR, source_bpm=134.0, bpm_start=134.0, bpm_end=138.0)
    assert res.audio.dtype == np.float32
    assert res.audio.shape[0] == 2
    assert np.isfinite(res.audio).all()

    from dijay.mixer.qc import measure_beat_offset_ms

    offset_ms = measure_beat_offset_ms(res.audio, res.beat_times_sec, sr=SR)
    assert offset_ms < 5.0, f"Expected beat_offset_ms < 5.0 ms, got {offset_ms:.3f} ms"

    # 4-stem ramp sample parity
    stems = _make_synth_stems(134.0, bars=4)
    ramped_stems, _, _ = ramp_bpm_stems(
        stems, sr=SR, source_bpm=134.0, bpm_start=134.0, bpm_end=138.0
    )
    lengths = {v.shape for v in ramped_stems.values()}
    assert len(lengths) == 1
    assert ramped_stems["drums"].dtype == np.float32


# ---------------------------------------------------------------------------
# Gate 4 Test 2: Bass Swap > 30 dB Attenuation & Zero Artifacts
# ---------------------------------------------------------------------------


def test_bass_swap_attenuation_and_zero_artifacts() -> None:
    stems_a = _make_synth_stems(136.0, bars=8, bass_hz=55.0, pad_hz=440.0, vocal_bars={1, 2})
    stems_b = _make_synth_stems(136.0, bars=8, bass_hz=60.0, pad_hz=523.25, vocal_bars={6, 7})

    spec = TransitionSpec(
        index=0,
        track_a_id="track_a",
        track_b_id="track_b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=136.0,
    )
    res = render_transition(stems_a, stems_b, spec, bpm_a=136.0, bpm_b=136.0, sr=SR)

    assert res.mixed.dtype == np.float32
    assert res.mixed.shape[0] == 2
    assert np.isfinite(res.mixed).all()
    assert float(np.max(np.abs(res.mixed))) <= 1.0

    # Verify zero sample-jump click spikes
    max_step = float(np.max(np.abs(np.diff(res.mixed, axis=1))))
    assert max_step < 0.25

    qc = qc_transition(
        preview_audio=res.mixed,
        spec=spec,
        transition_start_sec=0.0,
        transition_end_sec=res.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
        sr=SR,
        bus_a=res.bus_a,
        bus_b=res.bus_b,
        vocals_a=res.vocals_a,
        vocals_b=res.vocals_b,
        swap_sample=res.swap_sample,
        beat_times_sec=[s / float(SR) for s in res.beat_samples],
        save_plot=False,
    )
    assert qc.bass_swap_attenuation_db is not None
    assert qc.bass_swap_attenuation_db > 30.0
    assert qc.bass_clash_db < -12.0
    assert qc.beat_offset_ms < 5.0
    assert qc.vocal_clash_score < 0.25
    assert qc.true_peak_dbtp <= 0.0
    assert qc.passed is True, f"QC unexpectedly failed: {qc.issues}"


# ---------------------------------------------------------------------------
# Gate 4 Test 3: All 5 Base Transitions + All 9 FX Overlays
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_type", list(BaseTransitionType))
def test_all_five_base_transitions(base_type: BaseTransitionType) -> None:
    stems_a = _make_synth_stems(136.0, bars=8, bass_hz=55.0, pad_hz=440.0, vocal_bars={1, 2, 3})
    stems_b = _make_synth_stems(136.0, bars=8, bass_hz=60.0, pad_hz=523.25, vocal_bars={6, 7, 8})
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=base_type,
        fx_overlays=[],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=136.0,
    )
    res = render_transition(stems_a, stems_b, spec, bpm_a=136.0, bpm_b=136.0, sr=SR)
    assert res.mixed.dtype == np.float32
    assert res.mixed.shape[0] == 2
    assert np.isfinite(res.mixed).all()
    assert float(np.max(np.abs(res.mixed))) <= 1.0
    assert float(np.max(np.abs(np.diff(res.mixed, axis=1)))) < 0.30


@pytest.mark.parametrize("fx_type", list(FxOverlayType))
def test_all_nine_fx_overlays_in_transitions_and_standalone(fx_type: FxOverlayType) -> None:
    stems_a = _make_synth_stems(136.0, bars=8, bass_hz=55.0, pad_hz=440.0, vocal_bars={2, 3, 4})
    stems_b = _make_synth_stems(136.0, bars=8, bass_hz=60.0, pad_hz=523.25, vocal_bars={6, 7})

    # Standalone FX dispatcher check on 4-beat bus
    bus_4b = (stems_a["drums"] + stems_a["bass"] + stems_a["other"] + stems_a["vocals"])[
        :, : int(round(4 * (60.0 / 136.0) * SR))
    ]
    out_fx = apply_fx_overlay(bus_4b, FxOverlaySpec(fx_type=fx_type), bpm=136.0, sr=SR)
    assert isinstance(out_fx, np.ndarray)
    assert out_fx.dtype == np.float32
    assert out_fx.shape == bus_4b.shape
    assert np.isfinite(out_fx).all()

    # Composable transition check
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[FxOverlaySpec(fx_type=fx_type)],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=136.0,
    )
    res = render_transition(stems_a, stems_b, spec, bpm_a=136.0, bpm_b=136.0, sr=SR)
    assert res.mixed.dtype == np.float32
    assert res.mixed.shape[0] == 2
    assert np.isfinite(res.mixed).all()
    assert float(np.max(np.abs(res.mixed))) <= 1.0


def test_fx_dsp_signatures() -> None:
    bpm = 136.0
    beat_n = int(round((60.0 / bpm) * SR))

    # 1. riser_build: HF energy >3kHz rises strongly from first half to second half
    riser = generate_riser_build(8 * beat_n, sr=SR, bpm=bpm, include_snare_roll=True)
    hf_early = _band_rms_db(riser[:, : 4 * beat_n], 3000.0, 12000.0)
    hf_late = _band_rms_db(riser[:, 4 * beat_n :], 3000.0, 12000.0)
    assert hf_late > hf_early + 8.0

    # 2. filter_sweep (hpf_up): low-end energy (<200 Hz) drops significantly by end
    t = np.arange(4 * beat_n, dtype=np.float64) / SR
    broad = np.stack([0.4 * np.sin(2.0 * np.pi * 80.0 * t) + 0.3 * np.sin(2.0 * np.pi * 1500.0 * t)] * 2).astype(
        np.float32
    )
    swept = apply_filter_sweep(broad, sr=SR, bpm=bpm, direction="hpf_up", fc_start=30.0, fc_end=2200.0)
    low_start = _band_rms_db(swept[:, :beat_n], 30.0, 200.0)
    low_end = _band_rms_db(swept[:, -beat_n:], 30.0, 200.0)
    assert low_start - low_end > 18.0

    # 3. trans_gate: periodic modulation creates high peak-to-valley RMS contrast across 1/8 beat halves
    tone = np.stack([0.5 * np.sin(2.0 * np.pi * 660.0 * t)] * 2).astype(np.float32)
    gated = apply_trans_gate(tone, sr=SR, bpm=bpm, subdivision_beats=0.5, depth=0.95)
    half_period = int(round(0.25 * (60.0 / bpm) * SR))
    on_rms = float(np.sqrt(np.mean(gated[:, 200 : half_period - 200] ** 2)))
    off_rms = float(np.sqrt(np.mean(gated[:, half_period + 200 : 2 * half_period - 200] ** 2)))
    assert on_rms / max(off_rms, 1e-6) > 8.0

    # 4. loop_roll & vocal_echo_out & spiral_out & reverb_wash & vinyl_brake & backspin
    rolled = apply_loop_roll(broad, sr=SR, bpm=bpm, total_beats=4.0)
    assert rolled.shape == (2, 4 * beat_n) and np.isfinite(rolled).all()
    echoed = apply_vocal_echo_out(tone, sr=SR, bpm=bpm, extend_tail=True)
    assert echoed.shape[1] > tone.shape[1] and float(np.max(np.abs(echoed[:, tone.shape[1] :]))) > 0.01
    spiraled = apply_spiral_out(tone, sr=SR, bpm=bpm, extend_tail=True)
    assert spiraled.shape[1] > tone.shape[1] and float(np.max(np.abs(spiraled[:, tone.shape[1] :]))) > 0.005
    washed = apply_reverb_wash(tone, sr=SR, bpm=bpm)
    assert washed.shape == tone.shape and float(np.max(np.abs(washed[:, -64:]))) < 0.05
    braked = apply_vinyl_brake(tone, sr=SR, duration_sec=0.5)
    assert braked.shape == (2, int(0.5 * SR)) and float(np.max(np.abs(braked[:, -64:]))) < 0.05
    spun = apply_backspin(tone, sr=SR, duration_sec=0.45)
    assert spun.shape == (2, int(0.45 * SR)) and np.isfinite(spun).all()


# ---------------------------------------------------------------------------
# Gate 4 Test 4: QC Negative Tests (Bass Clash, Vocal Clash, Beat Drift, Dip/Clip)
# ---------------------------------------------------------------------------


def test_qc_detects_bass_clash_vocal_clash_misalignment_and_dip() -> None:
    bpm = 136.0
    bars = 8
    beat_sec = 60.0 / bpm
    n = int(round(bars * 4 * beat_sec * SR))
    downbeats = [k * 4 * beat_sec for k in range(bars)]
    beats = [k * beat_sec for k in range(bars * 4)]

    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0, vocal_bars={1, 2, 3, 4, 5, 6})
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25, vocal_bars={2, 3, 4, 5, 6, 7})

    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=bars,
        target_bpm=bpm,
    )

    # 1. Deliberate Bass Clash (sum A + B unswapped)
    bus_a_raw = stems_a["drums"] + stems_a["bass"] + stems_a["other"]
    bus_b_raw = stems_b["drums"] + stems_b["bass"] + stems_b["other"]
    qc_bass = qc_transition(
        (bus_a_raw + bus_b_raw).astype(np.float32),
        spec,
        0.0,
        n / float(SR),
        downbeats,
        sr=SR,
        bus_a=bus_a_raw,
        bus_b=bus_b_raw,
        vocals_a=np.zeros_like(bus_a_raw),
        vocals_b=np.zeros_like(bus_b_raw),
        swap_sample=n // 2,
        beat_times_sec=beats,
        save_plot=False,
    )
    assert qc_bass.passed is False
    assert qc_bass.bass_clash_db > -12.0
    assert any("bass" in msg.lower() for msg in qc_bass.issues)

    # 2. Deliberate Vocal Clash (both vocals singing simultaneously in bars 2-6)
    qc_vox = qc_transition(
        (stems_a["vocals"] + stems_b["vocals"]).astype(np.float32),
        spec.model_copy(update={"base_transition": BaseTransitionType.DROP_CUT}),
        0.0,
        n / float(SR),
        downbeats,
        sr=SR,
        vocals_a=stems_a["vocals"],
        vocals_b=stems_b["vocals"],
        beat_times_sec=beats,
        save_plot=False,
    )
    assert qc_vox.passed is False
    assert qc_vox.vocal_clash_score > 0.30
    assert any("vocal" in msg.lower() for msg in qc_vox.issues)

    # 3. Deliberate Beat Misalignment (+22 ms shift on clicks)
    clicks_a = _make_click_track(bpm, bars * 4, sr=SR, shift_ms=0.0)
    clicks_b = _make_click_track(bpm, bars * 4, sr=SR, shift_ms=22.0)
    qc_beat = qc_transition(
        (clicks_a + clicks_b).astype(np.float32) * 0.5,
        spec.model_copy(update={"base_transition": BaseTransitionType.DROP_CUT}),
        0.0,
        n / float(SR),
        downbeats,
        sr=SR,
        bus_a=clicks_a,
        bus_b=clicks_b,
        beat_times_sec=beats,
        save_plot=False,
    )
    assert qc_beat.passed is False
    assert qc_beat.beat_offset_ms >= 15.0
    assert any("beat" in msg.lower() for msg in qc_beat.issues)

    # 4. Deliberate Energy Dip + Clipping (> 0 dBTP)
    bar_n = int(round(4 * beat_sec * SR))
    dipped = (stems_a["drums"] + stems_a["bass"] + stems_a["other"]).copy()
    dipped[:, 3 * bar_n : 5 * bar_n] *= 0.05  # -26 dB dropout in middle
    dipped[:, 1000:1200] = 1.35  # deliberate clipping peak
    qc_dip = qc_transition(
        dipped,
        spec.model_copy(update={"base_transition": BaseTransitionType.DROP_CUT}),
        0.0,
        n / float(SR),
        downbeats,
        sr=SR,
        beat_times_sec=beats,
        save_plot=False,
    )
    assert qc_dip.passed is False
    assert qc_dip.energy_dip_db > 6.0
    assert qc_dip.true_peak_dbtp > 0.0
    assert any("energy" in msg.lower() for msg in qc_dip.issues)
    assert any("clipping" in msg.lower() for msg in qc_dip.issues)


# ---------------------------------------------------------------------------
# Gate 4 Test 5: Preview, Plot PNG, Streaming Full Mix & CLI Smoke Test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_preview_plot_full_mix_streaming_and_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    projects_root = tmp_path / "projects"
    proj_name = "gate4_proj"
    settings = DijaySettings(projects_dir=projects_root)
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()

    track_specs = [
        ("t1", 132.0, 24, {5, 6, 7, 8}, {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}),
        ("t2", 136.0, 24, {10, 11, 12, 13}, {1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24}),
        ("t3", 138.0, 24, {10, 11, 12, 13}, {1, 2, 3, 4, 5, 6, 7, 8}),
    ]

    records: dict[str, TrackRecord] = {}
    for idx, (tid, bpm, bars, v_bars, quiet_bars) in enumerate(track_specs):
        stems = _make_synth_stems(
            bpm, bars, bass_hz=55.0 + idx * 3.0, pad_hz=440.0 + idx * 55.0, vocal_bars=v_bars
        )
        raw_wav = paths.raw_dir / f"{tid}.wav"
        mix = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        sf.write(str(raw_wav), mix.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw_wav)

        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")

        # Write 0-based structure.json (verifying compatibility with M2/E2E structure format)
        beat_sec = 60.0 / bpm
        bar_dur = 4.0 * beat_sec
        downbeats = [round(b * bar_dur, 6) for b in range(bars)]
        beats = [round(k * beat_sec, 6) for k in range(bars * 4)]
        bar_energy = [
            {
                "bar": b,
                "label": "drop" if b in quiet_bars else "verse",
                "drums_bass_energy": 0.85 if b in quiet_bars else 0.50,
                "vocal_active": (b + 1) in v_bars,
            }
            for b in range(bars)
        ]
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": beats,
                "downbeats": downbeats,
                "segments": [
                    {"label": "intro", "start_sec": 0.0, "end_sec": 8 * bar_dur, "start_bar": 0, "end_bar": 8},
                    {"label": "drop", "start_sec": 8 * bar_dur, "end_sec": bars * bar_dur, "start_bar": 8, "end_bar": bars},
                ],
                "bar_energy": bar_energy,
            },
        )

        meta = TrackMeta(
            track_id=tid,
            source_url_or_path=str(raw_wav),
            source_type=SourceType.LOCAL,
            extractor="local_file",
            original_ext="wav",
            title=f"Synth Track {idx + 1}",
            duration_sec=bars * bar_dur,
            sha256=sha,
            raw_path=f"raw/{tid}.wav",
        )
        records[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=meta,
            analysis_sha256=sha,
        )

    state = ProjectState(project_name=proj_name, tracks=records)
    save_project(paths.project_json, state)

    plan = MixPlan(
        project_name=proj_name,
        track_order=["t1", "t2", "t3"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t1",
                track_b_id="t2",
                base_transition=BaseTransitionType.BASS_SWAP,
                fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP)],
                cue_out_bar=15,
                cue_in_bar=1,
                transition_bars=8,
                target_bpm=134.0,
                bpm_stretch_a_pct=((134.0 - 132.0) / 132.0) * 100.0,
                bpm_stretch_b_pct=((134.0 - 136.0) / 136.0) * 100.0,
            ),
            TransitionSpec(
                index=1,
                track_a_id="t2",
                track_b_id="t3",
                base_transition=BaseTransitionType.DROP_CUT,
                fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD)],
                cue_out_bar=17,
                cue_in_bar=1,
                transition_bars=8,
                target_bpm=137.0,
                bpm_stretch_a_pct=((137.0 - 136.0) / 136.0) * 100.0,
                bpm_stretch_b_pct=((137.0 - 138.0) / 138.0) * 100.0,
            ),
        ],
    )
    atomic_write_json(paths.mix_plan_json, plan)

    # Direct API: load_track_stems slice & load_track_analysis
    ana1 = load_track_analysis(paths, state, "t1")
    assert ana1.bpm == 132.0
    sliced = load_track_stems(paths, state, "t1", start_sample=SR, num_samples=SR)
    assert sliced["drums"].shape == (2, SR)

    # Direct preview + QC
    p_meta, p_qc = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert p_qc is not None
    assert p_qc.passed is True, f"Preview QC failed: {p_qc.issues}"
    assert p_qc.bass_swap_attenuation_db is not None and p_qc.bass_swap_attenuation_db > 30.0

    wav_01 = paths.previews_dir / "noi_01_02.wav"
    meta_01 = paths.previews_dir / "noi_01_02.json"
    qc_01 = paths.previews_dir / "noi_01_02_qc.json"
    plot_01 = paths.previews_dir / "noi_01_02_plot.png"

    for p in (wav_01, meta_01, qc_01, plot_01):
        assert p.exists(), f"Missing expected preview artifact: {p}"

    probe_01 = _ffprobe_audio(wav_01)
    assert probe_01["codec_name"] == "pcm_f32le"
    assert int(probe_01["sample_rate"]) == SR
    assert int(probe_01["channels"]) == 2
    assert p_meta.duration_sec > 25.0
    assert plot_01.read_bytes()[:4] == b"\x89PNG"
    assert plot_01.stat().st_size > 10_000

    # CLI smoke test (`dijay preview` + `dijay render`)
    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_root))
    runner = CliRunner()

    res_prev = runner.invoke(cli_app, ["preview", proj_name])
    assert res_prev.exit_code == 0, res_prev.output
    assert (paths.previews_dir / "noi_02_03.wav").exists()
    assert (paths.previews_dir / "noi_02_03_qc.json").exists()
    assert (paths.previews_dir / "noi_02_03_plot.png").exists()

    qc_loaded = TransitionQCResult.model_validate_json(
        (paths.previews_dir / "noi_02_03_qc.json").read_text(encoding="utf-8")
    )
    assert qc_loaded.passed is True, qc_loaded.issues
    assert PreviewMetadata.model_validate_json(meta_01.read_text(encoding="utf-8")).index == 0

    res_ren = runner.invoke(cli_app, ["render", proj_name])
    assert res_ren.exit_code == 0, res_ren.output

    full_wav = paths.exports_dir / "mix_unmastered_f32.wav"
    timeline_json = paths.exports_dir / "mix_timeline.json"
    assert full_wav.exists()
    assert timeline_json.exists()

    probe_full = _ffprobe_audio(full_wav)
    assert probe_full["codec_name"] == "pcm_f32le"
    assert int(probe_full["sample_rate"]) == SR
    assert int(probe_full["channels"]) == 2

    tl = json.loads(timeline_json.read_text(encoding="utf-8"))
    assert len(tl["tracks"]) == 3
    assert tl["tracks"][0]["entry_sec"] == 0.0
    assert tl["tracks"][1]["entry_sec"] > tl["tracks"][0]["entry_sec"]
    assert tl["tracks"][2]["entry_sec"] > tl["tracks"][1]["entry_sec"]
    assert tl["duration_sec"] > 40.0

    # Also test standalone render_previews & run_qc_for_project & render_full_mix API
    metas = render_previews(proj_name, index=0, settings=settings, run_qc=False)
    assert len(metas) == 1
    qcs = run_qc_for_project(proj_name, index=0, settings=settings)
    assert len(qcs) == 1 and qcs[0].passed is True

    # Test short-tail Track A clamp safety (cue_out_bar near end of track)
    short_plan = plan.model_copy(
        update={
            "transitions": [
                plan.transitions[0].model_copy(update={"cue_out_bar": 22}),
                plan.transitions[1],
            ]
        }
    )
    full_res = render_full_mix(paths, short_plan, output=tmp_path / "short_mix.wav", settings=settings)
    assert full_res.output_wav.exists()
    assert full_res.track_count == 3


# ---------------------------------------------------------------------------
# Gate 4 Test 6: Validation Guards (Missing/Zero Stems, OOB Cues, Params)
# ---------------------------------------------------------------------------


def _seed_two_track_project(tmp_path: Path, *, bars: int = 16, bpm: float = 136.0) -> tuple[DijaySettings, Any, ProjectState, MixPlan, dict[str, str]]:
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("val_proj")
    paths.ensure_dirs()
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec
    downbeats = [round(b * bar_dur, 6) for b in range(bars)]
    beats = [round(k * beat_sec, 6) for k in range(bars * 4)]

    records: dict[str, TrackRecord] = {}
    shas: dict[str, str] = {}
    for idx, tid in enumerate(("t1", "t2")):
        stems = _make_synth_stems(bpm, bars, bass_hz=55.0 + idx * 4.0, pad_hz=440.0 + idx * 55.0)
        mix = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        raw_wav = paths.raw_dir / f"{tid}.wav"
        dec_wav = paths.decoded_wav_for(tid)
        sf.write(str(raw_wav), mix.T, SR, subtype="FLOAT")
        sf.write(str(dec_wav), mix.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw_wav)
        shas[tid] = sha
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": beats,
                "downbeats": downbeats,
                "segments": [{"label": "drop", "start_sec": 0.0, "end_sec": bars * bar_dur, "start_bar": 0, "end_bar": bars}],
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
                title=tid,
                duration_sec=bars * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )

    state = ProjectState(project_name="val_proj", tracks=records)
    save_project(paths.project_json, state)
    plan = MixPlan(
        project_name="val_proj",
        track_order=["t1", "t2"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t1",
                track_b_id="t2",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=9,
                cue_in_bar=1,
                transition_bars=4,
                target_bpm=bpm,
            )
        ],
    )
    atomic_write_json(paths.mix_plan_json, plan)
    return settings, paths, state, plan, shas


def test_missing_partial_and_zero_length_stems_rejected(tmp_path: Path) -> None:
    settings, paths, state, plan, shas = _seed_two_track_project(tmp_path)

    # 1. Partial stems: remove bass.wav while decoded WAV still exists -> must NOT fall back!
    paths.stem_wav_for(shas["t1"], "bass").unlink()
    with pytest.raises(FileNotFoundError, match="bass"):
        get_track_num_samples(paths, state, "t1")
    with pytest.raises(FileNotFoundError, match="bass"):
        load_track_stems(paths, state, "t1")
    with pytest.raises(FileNotFoundError, match="bass"):
        render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=False)

    # 2. All stems removed while status is ANALYZED -> still rejected (no fallback)
    for name in ("drums", "vocals", "other"):
        paths.stem_wav_for(shas["t1"], name).unlink()
    with pytest.raises(FileNotFoundError):
        load_track_stems(paths, state, "t1")

    # 3. Zero-frame WAV stem on t2 -> ValueError
    zero_drums = paths.stem_wav_for(shas["t2"], "drums")
    sf.write(str(zero_drums), np.zeros((0, 2), dtype=np.float32), SR, subtype="FLOAT")
    with pytest.raises(ValueError, match="0 frames"):
        get_track_num_samples(paths, state, "t2")
    with pytest.raises(ValueError, match="0 frames"):
        load_track_stems(paths, state, "t2", start_sample=0, num_samples=1024)

    # 4. render_transition direct validation: empty stems & non-positive BPM/bars
    empty_stems = {k: np.zeros((2, 0), dtype=np.float32) for k in ("drums", "bass", "vocals", "other")}
    valid_stems = _make_synth_stems(136.0, bars=4)
    spec = plan.transitions[0]
    with pytest.raises(ValueError, match="non-zero length"):
        render_transition(empty_stems, valid_stems, spec, bpm_a=136.0, bpm_b=136.0, sr=SR)
    with pytest.raises(ValueError, match="bpm_a"):
        render_transition(valid_stems, valid_stems, spec, bpm_a=0.0, bpm_b=136.0, sr=SR)
    bad_spec = TransitionSpec.model_construct(
        index=0,
        track_a_id="t1",
        track_b_id="t2",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=0,
        target_bpm=136.0,
    )
    with pytest.raises(ValueError, match="transition_bars"):
        render_transition(valid_stems, valid_stems, bad_spec, bpm_a=136.0, bpm_b=136.0, sr=SR)


def test_out_of_bounds_cue_bars_rejected(tmp_path: Path) -> None:
    settings, paths, state, plan, _ = _seed_two_track_project(tmp_path, bars=16, bpm=136.0)

    oob_out_plan = plan.model_copy(
        update={"transitions": [plan.transitions[0].model_copy(update={"cue_out_bar": 999})]}
    )
    with pytest.raises(ValueError, match="out of bounds"):
        build_preview_context_with_buses(paths, state, oob_out_plan, 0, settings=settings)
    with pytest.raises(ValueError, match="out of bounds"):
        render_full_mix(paths, oob_out_plan, output=tmp_path / "oob_out.wav", settings=settings)

    oob_in_plan = plan.model_copy(
        update={"transitions": [plan.transitions[0].model_copy(update={"cue_in_bar": 17})]}
    )
    with pytest.raises(ValueError, match="out of bounds"):
        build_preview_context_with_buses(paths, state, oob_in_plan, 0, settings=settings)
    with pytest.raises(ValueError, match="out of bounds"):
        render_full_mix(paths, oob_in_plan, output=tmp_path / "oob_in.wav", settings=settings)


def test_streaming_wav_writer_exact_sample_parity_and_beat_alignment(tmp_path: Path) -> None:
    from dijay.mixer.engine import _blend_head_with_overlap
    from dijay.mixer.qc import measure_beat_offset_ms

    # 1. Direct _StreamingWavWriter lossless multi-chunk parity & empty-chunk handling
    wav_path = tmp_path / "stream_parity.wav"
    fade_n = 441  # 10 ms at 44100 Hz
    bpm = 136.0
    total_beats = 16
    clicks = _make_click_track(bpm, total_beats, sr=SR)
    clicks_mod = clicks.copy()
    cut1 = clicks.shape[1] // 3
    cut2 = (2 * clicks.shape[1]) // 3
    seg1 = clicks_mod[:, :cut1]
    seg2 = clicks_mod[:, cut1:cut2]
    seg3 = clicks_mod[:, cut2:]

    with sf.SoundFile(str(wav_path), mode="w", samplerate=SR, channels=2, subtype="FLOAT") as f_out:
        writer = _StreamingWavWriter(f_out, fade_n=fade_n, sr=SR)
        writer.write_segment(seg1)
        writer.write_segment(seg2)
        writer.write_segment(np.zeros((2, 0), dtype=np.float32))
        writer.write_segment(seg3)
        expected_sec = clicks.shape[1] / float(SR)
        assert writer.current_sec == pytest.approx(expected_sec, abs=1e-6)
        writer.flush()
        assert writer.frames_written == clicks.shape[1]

    written_data, out_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    assert out_sr == SR
    out_buf = np.ascontiguousarray(written_data.T, dtype=np.float32)
    assert out_buf.shape == clicks.shape
    assert float(np.max(np.abs(out_buf - clicks_mod))) < 1e-6

    # Verify _blend_head_with_overlap smooths a deliberate +0.18 step using real continuation audio
    prev_tail = clicks_mod[:, cut1 - fade_n : cut1]
    cont_tail = clicks_mod[:, cut1 : cut1 + fade_n]
    stepped_head = clicks_mod[:, cut1 : cut1 + 2 * fade_n] + np.float32(0.18)
    blended = _blend_head_with_overlap(stepped_head, cont_tail, equal_power=False)
    assert float(np.max(np.abs(blended[:, 0] - prev_tail[:, -1]))) <= 0.0316
    assert float(np.max(np.abs(np.diff(blended, axis=1)))) <= 0.0316

    # Verify beat alignment remains < 5 ms across all chunks (no -10ms/seam drift)
    beat_times = [k * (60.0 / bpm) for k in range(total_beats)]
    offset_ms = measure_beat_offset_ms(out_buf, beat_times, sr=SR)
    assert offset_ms < 5.0, f"Expected < 5.0 ms across streaming seams, got {offset_ms:.3f} ms"

    # 2. End-to-end render_full_mix with small chunk_sec=1.5 forcing many solo chunks
    settings, paths, state, plan, _ = _seed_two_track_project(tmp_path / "full_parity", bars=16, bpm=136.0)
    full_res = render_full_mix(
        paths,
        plan,
        output=tmp_path / "full_chunked.wav",
        settings=settings,
        state=state,
        chunk_sec=1.5,
    )
    full_data, _ = sf.read(str(full_res.output_wav), dtype="float32", always_2d=True)
    full_buf = np.ascontiguousarray(full_data.T, dtype=np.float32)
    # Track 1 solo (8 bars) + transition (4 bars) + Track 2 solo (12 bars) = 24 bars exact
    expected_frames = int(round(8 * 4 * (60.0 / 136.0) * SR)) + int(
        round(4 * 4 * (60.0 / 136.0) * SR)
    ) + (
        int(round(16 * 4 * (60.0 / 136.0) * SR)) - int(round(4 * 4 * (60.0 / 136.0) * SR))
    )
    assert abs(full_buf.shape[1] - expected_frames) <= 4
    full_beats = [k * (60.0 / 136.0) for k in range(1, 23 * 4)]
    assert measure_beat_offset_ms(full_buf, full_beats, sr=SR) < 5.0


def test_measure_bass_clash_db_asymmetric_levels_and_breakdown_guard() -> None:
    from dijay.mixer.qc import measure_bass_clash_db

    bpm = 136.0
    beat_sec = 60.0 / bpm
    beat_n = int(round(beat_sec * SR))
    pre_n = 8 * beat_n
    trans_n = 8 * beat_n
    post_n = 8 * beat_n
    total_n = pre_n + trans_n + post_n
    t = np.arange(total_n, dtype=np.float64) / SR

    # 1. Asymmetric clash: Track A pre-transition sub (0.80 @ 55 Hz) is ~15 dB louder than
    # Track B chorus sub (0.14 @ 60 Hz). During transition [pre_n, pre_n + trans_n),
    # Track A retains 0.40 bleed while Track B is at 100% of its own sub reference.
    sub_a = np.zeros(total_n, dtype=np.float64)
    sub_a[:pre_n] = 0.80 * np.sin(2.0 * np.pi * 55.0 * t[:pre_n])
    sub_a[pre_n : pre_n + trans_n] = 0.40 * np.sin(2.0 * np.pi * 55.0 * t[pre_n : pre_n + trans_n])

    sub_b = np.zeros(total_n, dtype=np.float64)
    sub_b[pre_n:] = 0.14 * np.sin(2.0 * np.pi * 60.0 * t[pre_n:])

    clash_db = measure_bass_clash_db(
        np.stack([sub_a, sub_a], axis=0).astype(np.float32),
        np.stack([sub_b, sub_b], axis=0).astype(np.float32),
        pre_n,
        pre_n + trans_n,
        bpm=bpm,
        sr=SR,
    )
    assert clash_db > -12.0, f"Expected asymmetric sub-bass clash > -12 dB, got {clash_db:.2f} dB"

    # 2. Clean drop_to_breakdown: Track B has only tiny <120 Hz pad leakage (> 22 dB below A)
    sub_b_bd = np.zeros(total_n, dtype=np.float64)
    sub_b_bd[pre_n:] = 0.006 * np.sin(2.0 * np.pi * 100.0 * t[pre_n:])
    bd_clash_db = measure_bass_clash_db(
        np.stack([sub_a, sub_a], axis=0).astype(np.float32),
        np.stack([sub_b_bd, sub_b_bd], axis=0).astype(np.float32),
        pre_n,
        pre_n + trans_n,
        bpm=bpm,
        sr=SR,
    )
    assert bd_clash_db <= -20.0, f"Expected clean breakdown <= -20 dB, got {bd_clash_db:.2f} dB"

    # 3. Empty candidate guard: silent Track B returns -120.0 dB
    silent_b = np.zeros((2, total_n), dtype=np.float32)
    assert (
        measure_bass_clash_db(
            np.stack([sub_a, sub_a], axis=0).astype(np.float32),
            silent_b,
            pre_n,
            pre_n + trans_n,
            bpm=bpm,
            sr=SR,
        )
        == -120.0
    )


def test_fade_tail_false_preserves_track_b_continuity_and_rejects_overlap(tmp_path: Path) -> None:
    from dijay.mixer.stretch import _align_length, stretch_stems_to_bpm

    # 1. Direct _align_length / stretch_stems_to_bpm fade_tail=False preserves continuing tail energy
    t = np.arange(SR, dtype=np.float64) / SR
    tone = np.stack([0.5 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0).astype(np.float32)
    trimmed_faded = _align_length(tone, SR - 100, sr=SR, fade_tail=True)
    trimmed_cont = _align_length(tone, SR - 100, sr=SR, fade_tail=False)
    assert float(np.sqrt(np.mean(trimmed_faded[:, -64:] ** 2))) < 0.08
    assert float(np.sqrt(np.mean(trimmed_cont[:, -64:] ** 2))) > 0.25

    stems_tone = {k: tone.copy() for k in ("drums", "bass", "vocals", "other")}
    target_trim = int(round(SR * (134.0 / 136.0))) - 200
    stretched_cont, _ = stretch_stems_to_bpm(
        stems_tone, SR, 134.0, 136.0, target_frames=target_trim, fade_tail=False
    )
    assert stretched_cont["bass"].shape == (2, target_trim)
    assert float(np.sqrt(np.mean(stretched_cont["bass"][:, -128:] ** 2))) > 0.20

    # 2. End-to-end render_full_mix with stretched Track B preserves seam continuity (no zero-notch)
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("cont_proj")
    paths.ensure_dirs()
    bars = 16
    specs = [("t1", 134.0), ("t2", 136.0), ("t3", 138.0)]
    records: dict[str, TrackRecord] = {}
    for idx, (tid, bpm) in enumerate(specs):
        stems = _make_synth_stems(bpm, bars, bass_hz=55.0 + idx * 3.0, pad_hz=440.0 + idx * 40.0)
        # Keep steady 220 Hz tone in 'other' on t2 so a 5 ms zero-fade would be immediately visible
        if tid == "t2":
            n_t2 = stems["other"].shape[1]
            tt = np.arange(n_t2, dtype=np.float64) / SR
            steady = np.stack([0.35 * np.sin(2.0 * np.pi * 220.0 * tt)] * 2, axis=0).astype(np.float32)
            stems["other"] = steady
        mix = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        raw_wav = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw_wav), mix.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw_wav)
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")
        beat_sec = 60.0 / bpm
        bar_dur = 4.0 * beat_sec
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": [round(k * beat_sec, 6) for k in range(bars * 4)],
                "downbeats": [round(b * bar_dur, 6) for b in range(bars)],
                "segments": [{"label": "drop", "start_sec": 0.0, "end_sec": bars * bar_dur, "start_bar": 0, "end_bar": bars}],
                "bar_energy": [{"bar": b, "label": "drop", "drums_bass_energy": 0.8, "vocal_active": False} for b in range(bars)],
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
                title=tid,
                duration_sec=bars * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )

    state = ProjectState(project_name="cont_proj", tracks=records)
    save_project(paths.project_json, state)
    plan = MixPlan(
        project_name="cont_proj",
        track_order=["t1", "t2", "t3"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t1",
                track_b_id="t2",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=9,
                cue_in_bar=1,
                transition_bars=4,
                target_bpm=134.0,
            ),
            TransitionSpec(
                index=1,
                track_a_id="t2",
                track_b_id="t3",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=11,
                cue_in_bar=1,
                transition_bars=4,
                target_bpm=138.0,
            ),
        ],
    )
    full_res = render_full_mix(paths, plan, output=tmp_path / "cont_mix.wav", settings=settings, state=state)
    full_data, _ = sf.read(str(full_res.output_wav), dtype="float32", always_2d=True)
    full_buf = np.ascontiguousarray(full_data.T, dtype=np.float32)

    seam_sample = int(round(float(full_res.timeline[1]["solo_start_sec"]) * SR))
    win_100ms = int(round(0.100 * SR))
    pre_seam_rms = float(np.sqrt(np.mean(full_buf[:, seam_sample - win_100ms : seam_sample] ** 2)))
    ctx_rms = float(np.sqrt(np.mean(full_buf[:, seam_sample - SR : seam_sample + SR] ** 2)))
    assert pre_seam_rms > 0.50 * ctx_rms, (
        f"Track B transition tail faded before solo seam: pre_seam_rms={pre_seam_rms:.4f}, ctx={ctx_rms:.4f}"
    )
    assert float(np.max(np.abs(np.diff(full_buf[:, seam_sample - 1024 : seam_sample + 1024], axis=1)))) < 0.25

    # 3. Overlapping transitions on the same track must raise ValueError cleanly
    overlap_plan = plan.model_copy(
        update={
            "transitions": [
                plan.transitions[0],
                plan.transitions[1].model_copy(update={"cue_out_bar": 3}),
            ]
        }
    )
    with pytest.raises(ValueError, match="Overlapping transitions"):
        render_full_mix(paths, overlap_plan, output=tmp_path / "overlap_mix.wav", settings=settings, state=state)


@pytest.mark.parametrize("fx_type", [FxOverlayType.VINYL_BRAKE, FxOverlayType.BACKSPIN])
def test_vinyl_brake_and_backspin_preserve_pre_fx_vocals_head(fx_type: FxOverlayType) -> None:
    bpm = 136.0
    bars = 8
    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0, vocal_bars={1, 2, 3, 4, 5, 6})
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25, vocal_bars={6, 7, 8})
    # Zero out Track A's instruments so bus_a == vocals_a across the pre-swap vocal region
    zero_a = np.zeros_like(stems_a["drums"])
    stems_a_vox_only = {
        "drums": zero_a.copy(),
        "bass": zero_a.copy(),
        "other": zero_a.copy(),
        "vocals": stems_a["vocals"],
    }

    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        fx_overlays=[FxOverlaySpec(fx_type=fx_type, params={"duration_sec": 0.30})],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=bars,
        target_bpm=bpm,
    )
    res = render_transition(stems_a_vox_only, stems_b, spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
    fx_n = int(round(0.30 * SR))
    s0 = res.swap_sample - fx_n
    fade_n = int(round(0.010 * SR))

    # Both bus_a and vocals_a must share the exact pre_fx_vocals_head crossfade and remain click-free at s0
    assert np.allclose(res.bus_a[:, s0 : s0 + fade_n], res.vocals_a[:, s0 : s0 + fade_n], atol=1e-6)
    assert float(np.max(np.abs(res.vocals_a[:, s0] - res.vocals_a[:, s0 - 1]))) < 0.05
    assert float(np.max(np.abs(res.bus_a[:, s0] - res.bus_a[:, s0 - 1]))) < 0.05

    # Also verify LOOP_ROLL supports anchor_beat and anchor_bar parameters cleanly
    for params in ({"anchor_beat": 1.0}, {"anchor_bar": 1}):
        lr_spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.LOOP_ROLL, params=params)],
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=bars,
            target_bpm=bpm,
        )
        lr_res = render_transition(stems_a, stems_b, lr_spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
        assert lr_res.mixed.dtype == np.float32 and np.isfinite(lr_res.mixed).all()


# ---------------------------------------------------------------------------
# Gate 4 Iteration 2 Regression Tests
# ---------------------------------------------------------------------------


def test_riser_build_qc_beat_alignment_and_snare_snap() -> None:
    from dijay.mixer.fx import _synthesize_snare_hit
    from dijay.mixer.qc import _onset_envelope

    # 1. Snare transient peaks tightly near t=0 (< 2.0 ms) rather than +3.5 ms causal lag
    snare = _synthesize_snare_hit(sr=SR)
    pad = np.zeros((2, SR), dtype=np.float32)
    pad[:, SR // 2 : SR // 2 + len(snare)] = snare.astype(np.float32)
    env = _onset_envelope(pad, sr=SR)
    env_peak_ms = (int(np.argmax(env)) - (SR // 2)) * 1000.0 / float(SR)
    assert abs(env_peak_ms) < 2.0, f"Expected snare onset < 2.0 ms, got {env_peak_ms:.3f} ms"

    # 2. BASS_SWAP + RISER_BUILD (with or without snare roll) passes Auto-QC beat alignment
    bpm = 136.0
    bars = 4
    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0)
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)
    # Attenuate drums so track transients are realistic relative to riser noise
    stems_a["drums"] = (stems_a["drums"] * np.float32(0.35)).astype(np.float32)

    for params in ({}, {"include_snare_roll": False, "level_db": -9.0}):
        spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=BaseTransitionType.BASS_SWAP,
            fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD, params=params)],
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=bars,
            target_bpm=bpm,
        )
        res = render_transition(stems_a, stems_b, spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
        assert res.beat_align_bus_a is not None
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
            vocals_a=res.vocals_a,
            vocals_b=res.vocals_b,
            swap_sample=res.swap_sample,
            beat_times_sec=[s / float(SR) for s in res.beat_samples],
            save_plot=False,
        )
        assert qc.passed is True, f"Riser QC failed for {params}: {qc.issues}"
        assert qc.beat_offset_ms < 5.0
        assert qc.bass_swap_attenuation_db is not None and qc.bass_swap_attenuation_db > 30.0

    # 3. Direct qc_transition without beat_align_bus_a also passes on default RISER_BUILD
    def_spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD)],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=bars,
        target_bpm=bpm,
    )
    def_res = render_transition(stems_a, stems_b, def_spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
    direct_qc = qc_transition(
        preview_audio=def_res.mixed,
        spec=def_spec,
        transition_start_sec=0.0,
        transition_end_sec=def_res.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in def_res.downbeat_samples],
        sr=SR,
        bus_a=def_res.bus_a,
        bus_b=def_res.bus_b,
        vocals_a=def_res.vocals_a,
        vocals_b=def_res.vocals_b,
        swap_sample=def_res.swap_sample,
        beat_times_sec=[s / float(SR) for s in def_res.beat_samples],
        save_plot=False,
    )
    assert direct_qc.passed is True, f"Direct riser QC failed: {direct_qc.issues}"


def test_no_tail_dry_back_before_swap_sample() -> None:
    bpm = 136.0
    bars = 8
    beat_sec = 60.0 / bpm
    n = int(round(bars * 4 * beat_sec * SR))
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * t)] * 2, axis=0).astype(np.float32)
    zeros = np.zeros_like(tone)
    stems_a = {"drums": zeros.copy(), "bass": zeros.copy(), "vocals": tone.copy(), "other": tone.copy()}
    stems_b = {"drums": zeros.copy(), "bass": zeros.copy(), "vocals": zeros.copy(), "other": zeros.copy()}

    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    cases = [
        (BaseTransitionType.DROP_TO_BREAKDOWN, FxOverlayType.REVERB_WASH, {"hpf_end_hz": 2000.0}),
        (BaseTransitionType.BASS_SWAP, FxOverlayType.TRANS_GATE, {"depth": 1.0, "duty_cycle": 0.25}),
        (
            BaseTransitionType.DROP_TO_BREAKDOWN,
            FxOverlayType.FILTER_SWEEP,
            {"direction": "hpf_up", "fc_start": 30.0, "fc_end": 5000.0},
        ),
        (
            BaseTransitionType.BASS_SWAP,
            FxOverlayType.LOOP_ROLL,
            {"hpf_start_hz": 2000.0, "hpf_end_hz": 5000.0},
        ),
    ]
    for base_tr, fx_type, params in cases:
        spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=base_tr,
            fx_overlays=[FxOverlaySpec(fx_type=fx_type, params=params)],
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=bars,
            target_bpm=bpm,
        )
        res = render_transition(stems_a, stems_b, spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
        sw = res.swap_sample
        tail_rms = _rms(res.bus_a[:, sw - 88 : sw])
        post_rms = _rms(res.bus_a[:, sw : sw + 441])
        max_step = float(np.max(np.abs(np.diff(res.bus_a[:, sw - 100 : sw + 100], axis=1))))
        assert tail_rms < 0.015, f"{base_tr.value}+{fx_type.value} tail dry-back spike: {tail_rms:.5f}"
        assert post_rms < 0.015, f"{base_tr.value}+{fx_type.value} post-swap dry return: {post_rms:.5f}"
        assert max_step < 0.05, f"{base_tr.value}+{fx_type.value} step click at swap: {max_step:.5f}"


def test_streaming_writer_no_dip_on_3khz_and_track_b_seam(tmp_path: Path) -> None:
    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    # 1. Direct _StreamingWavWriter on continuous 3 kHz sine must be bit-exact (no DC mid dip)
    t3 = np.arange(SR, dtype=np.float64) / SR
    sine3k = np.stack([0.4 * np.sin(2.0 * np.pi * 3000.0 * t3)] * 2, axis=0).astype(np.float32)
    wp = tmp_path / "direct_3k.wav"
    with sf.SoundFile(str(wp), mode="w", samplerate=SR, channels=2, subtype="FLOAT") as f_out:
        writer = _StreamingWavWriter(f_out, fade_n=441, sr=SR)
        writer.write_segment(sine3k[:, : SR // 2])
        writer.write_segment(sine3k[:, SR // 2 :])
        writer.flush()
    out_data, _ = sf.read(str(wp), dtype="float32", always_2d=True)
    out_buf = np.ascontiguousarray(out_data.T, dtype=np.float32)
    assert float(np.max(np.abs(out_buf - sine3k))) < 1e-6
    assert _rms(out_buf[:, SR // 2 - 441 : SR // 2 + 441]) == pytest.approx(
        _rms(sine3k[:, SR // 2 - 441 : SR // 2 + 441]), abs=1e-5
    )

    # 2. render_full_mix with chunk_sec=1.0 on 3 kHz Track 1 + stretched Track 2 (139.64 -> 136 BPM)
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("seam_proj")
    paths.ensure_dirs()
    bars = 16
    recs: dict[str, TrackRecord] = {}
    for tid, bpm, freq in (("t1", 136.0, 3000.0), ("t2", 139.64, 440.0)):
        beat_sec = 60.0 / bpm
        bar_dur = 4.0 * beat_sec
        n = int(round(bars * bar_dur * SR))
        tt = np.arange(n, dtype=np.float64) / SR
        tone = np.stack([0.3 * np.sin(2.0 * np.pi * freq * tt)] * 2, axis=0).astype(np.float32)
        z = np.zeros_like(tone)
        stems = {"drums": z.copy(), "bass": z.copy(), "vocals": z.copy(), "other": tone}
        raw = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw), tone.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw)
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": [round(k * beat_sec, 6) for k in range(bars * 4)],
                "downbeats": [round(b * bar_dur, 6) for b in range(bars)],
                "segments": [{"label": "drop", "start_sec": 0.0, "end_sec": bars * bar_dur, "start_bar": 0, "end_bar": bars}],
                "bar_energy": [{"bar": b, "label": "drop", "drums_bass_energy": 0.8, "vocal_active": False} for b in range(bars)],
            },
        )
        recs[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=TrackMeta(
                track_id=tid,
                source_url_or_path=str(raw),
                source_type=SourceType.LOCAL,
                extractor="local_file",
                original_ext="wav",
                title=tid,
                duration_sec=bars * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )
    state = ProjectState(project_name="seam_proj", tracks=recs)
    save_project(paths.project_json, state)
    plan = MixPlan(
        project_name="seam_proj",
        track_order=["t1", "t2"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t1",
                track_b_id="t2",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=9,
                cue_in_bar=1,
                transition_bars=4,
                target_bpm=136.0,
            )
        ],
    )
    res = render_full_mix(paths, plan, output=tmp_path / "seam_mix.wav", settings=settings, state=state, chunk_sec=1.0)
    mix_data, _ = sf.read(str(res.output_wav), dtype="float32", always_2d=True)
    mix_buf = np.ascontiguousarray(mix_data.T, dtype=np.float32)

    expected_rms = 0.3 / math.sqrt(2.0)
    assert _rms(mix_buf[:, SR - 220 : SR + 220]) > 0.95 * expected_rms
    assert _rms(mix_buf[:, 2 * SR - 220 : 2 * SR + 220]) > 0.95 * expected_rms

    seam_sample = int(round(res.timeline[1]["solo_start_sec"] * SR))
    rms_before = _rms(mix_buf[:, seam_sample - 2000 : seam_sample - 500])
    rms_tail_5ms = _rms(mix_buf[:, seam_sample - 220 : seam_sample])
    rms_head_5ms = _rms(mix_buf[:, seam_sample : seam_sample + 220])
    assert rms_tail_5ms > 0.85 * rms_before
    assert rms_head_5ms > 0.85 * rms_before


@pytest.mark.parametrize("fx_type", [FxOverlayType.VINYL_BRAKE, FxOverlayType.BACKSPIN])
def test_vinyl_brake_and_backspin_short_s0_entry_crossfade(fx_type: FxOverlayType) -> None:
    bpm = 136.0
    bars = 1
    n = int(round(bars * 4 * (60.0 / bpm) * SR))
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * t)] * 2, axis=0).astype(np.float32)
    zeros = np.zeros_like(tone)
    stems_a = {"drums": zeros.copy(), "bass": zeros.copy(), "vocals": tone.copy(), "other": tone.copy()}
    stems_b = {"drums": zeros.copy(), "bass": zeros.copy(), "vocals": zeros.copy(), "other": zeros.copy()}

    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        fx_overlays=[FxOverlaySpec(fx_type=fx_type, params={"duration_sec": 0.878})],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=bars,
        target_bpm=bpm,
    )
    res = render_transition(stems_a, stems_b, spec, bpm_a=bpm, bpm_b=bpm, sr=SR)
    assert float(np.max(np.abs(np.diff(res.bus_a[0, : res.swap_sample])))) < 0.10
    assert float(np.max(np.abs(np.diff(res.vocals_a[0, : res.swap_sample])))) < 0.06


def test_ramp_bpm_stems_fade_tail_false_and_qc_mtime_invalidation(tmp_path: Path) -> None:
    from dijay.mixer.stretch import time_stretch_timemap

    # 1. time_stretch_timemap & ramp_bpm_stems with fade_tail=False preserve tail energy
    t = np.arange(SR, dtype=np.float64) / SR
    tone = np.stack([0.4 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0).astype(np.float32)
    tm_out = time_stretch_timemap(
        tone,
        in_anchor_frames=[SR // 2, SR],
        out_anchor_frames=[SR // 2 - 100, SR - 200],
        total_out_frames=SR - 200,
        sr=SR,
        fade_tail=False,
    )
    assert tm_out.shape == (2, SR - 200)
    assert float(np.sqrt(np.mean(tm_out[:, -64:] ** 2))) > 0.15

    stems = {k: tone.copy() for k in ("drums", "bass", "vocals", "other")}
    ramped, _, _ = ramp_bpm_stems(
        stems, sr=SR, source_bpm=132.0, bpm_start=132.0, bpm_end=136.0, fade_tail=False
    )
    assert float(np.sqrt(np.mean(ramped["other"][:, -64:] ** 2))) > 0.15

    # 2. run_qc_for_project invalidates stale *_qc.json when stem WAV mtime updates
    settings, paths, state, plan, shas = _seed_two_track_project(tmp_path, bars=16, bpm=136.0)
    render_previews(paths, index=0, settings=settings, run_qc=False)
    qc_first = run_qc_for_project(paths, index=0, settings=settings)
    assert len(qc_first) == 1 and qc_first[0].passed is True

    qc_path = paths.previews_dir / "noi_01_02_qc.json"
    mtime_before = qc_path.stat().st_mtime_ns

    # Rewrite Track A's bass stem with a newer mtime (causing clash or just newer timestamp)
    import time

    time.sleep(0.02)
    bass_p = paths.stem_wav_for(shas["t1"], "bass")
    b_data, b_sr = sf.read(str(bass_p), dtype="float32", always_2d=True)
    sf.write(str(bass_p), (b_data * np.float32(0.95)).astype(np.float32), b_sr, subtype="FLOAT")

    qc_second = run_qc_for_project(paths, index=0, settings=settings)
    assert len(qc_second) == 1
    assert qc_path.stat().st_mtime_ns > mtime_before


# ---------------------------------------------------------------------------
# Gate 4 Iteration 3 Regression Tests (Pure Lossless Writer & Real-Audio Seams)
# ---------------------------------------------------------------------------


def _seed_custom_other_project(
    tmp_path: Path,
    proj_name: str,
    track_specs: list[tuple[str, float, int, np.ndarray]],
    transitions: list[TransitionSpec],
) -> tuple[DijaySettings, Any, ProjectState, MixPlan]:
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()
    records: dict[str, TrackRecord] = {}
    for tid, bpm, bars, other_buf in track_specs:
        beat_sec = 60.0 / bpm
        bar_dur = 4.0 * beat_sec
        z = np.zeros_like(other_buf)
        stems = {"drums": z.copy(), "bass": z.copy(), "vocals": z.copy(), "other": other_buf}
        raw = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw), other_buf.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw)
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": bpm,
                "bpm": bpm,
                "beats": [round(k * beat_sec, 6) for k in range(bars * 4)],
                "downbeats": [round(b * bar_dur, 6) for b in range(bars)],
                "segments": [
                    {
                        "label": "drop",
                        "start_sec": 0.0,
                        "end_sec": bars * bar_dur,
                        "start_bar": 0,
                        "end_bar": bars,
                    }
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
                source_url_or_path=str(raw),
                source_type=SourceType.LOCAL,
                extractor="local_file",
                original_ext="wav",
                title=tid,
                duration_sec=bars * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )
    state = ProjectState(project_name=proj_name, tracks=records)
    save_project(paths.project_json, state)
    plan = MixPlan(
        project_name=proj_name,
        track_order=[t[0] for t in track_specs],
        transitions=transitions,
    )
    atomic_write_json(paths.mix_plan_json, plan)
    return settings, paths, state, plan


def test_streaming_writer_lossless_hf_hihat_and_steep_transient(tmp_path: Path) -> None:
    # 1. 15 kHz continuous sine across chunk boundary: bit-exact (< 1e-6)
    t = np.arange(SR, dtype=np.float64) / SR
    sine15k = np.stack([0.4 * np.sin(2.0 * np.pi * 15000.0 * t)] * 2, axis=0).astype(np.float32)

    # 2. 8-16 kHz Butterworth bandpass hi-hat noise across chunk boundary: bit-exact (< 1e-6)
    rng = np.random.default_rng(12345)
    noise = rng.standard_normal((2, SR))
    sos_hi = butter(4, [8000.0, 16000.0], btype="band", fs=SR, output="sos")
    hihat = np.ascontiguousarray(sosfilt(sos_hi, noise, axis=1) * 0.4, dtype=np.float32)

    # 3. Steep t=0 percussive transient (zeros -> 0.5 * cos(...)): bit-exact (< 1e-6)
    tt = np.arange(4096, dtype=np.float64) / SR
    burst = np.stack([0.5 * np.cos(2.0 * np.pi * 1200.0 * tt) * np.exp(-tt / 0.02)] * 2, axis=0).astype(
        np.float32
    )
    zeros = np.zeros((2, 4096), dtype=np.float32)
    transient_full = np.concatenate([zeros, burst], axis=1)

    cases = [
        ("sine15k", sine15k, SR // 2),
        ("hihat", hihat, SR // 2),
        ("transient", transient_full, 4096),
    ]
    for name, buf, cut in cases:
        wp = tmp_path / f"{name}.wav"
        with sf.SoundFile(str(wp), mode="w", samplerate=SR, channels=2, subtype="FLOAT") as f_out:
            writer = _StreamingWavWriter(f_out, fade_n=441, sr=SR)
            writer.write_segment(buf[:, :cut])
            writer.write_segment(buf[:, cut:])
            writer.flush()
        out_data, _ = sf.read(str(wp), dtype="float32", always_2d=True)
        out_buf = np.ascontiguousarray(out_data.T, dtype=np.float32)
        max_diff = float(np.max(np.abs(out_buf - buf)))
        assert max_diff < 1e-6, f"{name} max_diff={max_diff}"
        if name == "transient":
            assert abs(float(out_buf[0, 4096]) - 0.5) < 1e-6


@pytest.mark.parametrize("freq_hz", [10000.0, 15000.0])
def test_render_full_mix_unstretched_hf_continuity_across_cue_out(
    tmp_path: Path, freq_hz: float
) -> None:
    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    bpm = 136.0
    bars = 12
    beat_sec = 60.0 / bpm
    n = int(round(bars * 4 * beat_sec * SR))
    t = np.arange(n, dtype=np.float64) / SR
    tone = np.stack([0.4 * np.sin(2.0 * np.pi * freq_hz * t)] * 2, axis=0).astype(np.float32)
    z = np.zeros_like(tone)
    specs = [("t1", bpm, bars, tone.copy()), ("t2", bpm, bars, z.copy())]
    transitions = [
        TransitionSpec(
            index=0,
            track_a_id="t1",
            track_b_id="t2",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=5,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=bpm,
        )
    ]
    settings, paths, state, plan = _seed_custom_other_project(
        tmp_path, f"hf_{int(freq_hz)}", specs, transitions
    )
    res = render_full_mix(
        paths, plan, output=tmp_path / f"hf_{int(freq_hz)}.wav", settings=settings, state=state
    )
    data, _ = sf.read(str(res.output_wav), dtype="float32", always_2d=True)
    buf = np.ascontiguousarray(data.T, dtype=np.float32)

    cue_idx = int(round(4 * 4 * beat_sec * SR))
    pre_rms = _rms(buf[:, cue_idx - 2205 : cue_idx - 220])
    seam_rms = _rms(buf[:, cue_idx - 220 : cue_idx + 220])
    post_rms = _rms(buf[:, cue_idx + 220 : cue_idx + 2205])
    dip_pre_db = abs(20.0 * math.log10(max(seam_rms, 1e-9) / max(pre_rms, 1e-9)))
    dip_post_db = abs(20.0 * math.log10(max(seam_rms, 1e-9) / max(post_rms, 1e-9)))
    assert dip_pre_db < 0.05, f"{freq_hz} Hz seam dip vs pre={dip_pre_db:.3f} dB"
    assert dip_post_db < 0.05, f"{freq_hz} Hz seam dip vs post={dip_post_db:.3f} dB"


def test_render_full_mix_out_ramp_to_transition_continuity(tmp_path: Path) -> None:
    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    bars = 28
    bpms = [("ta", 130.0), ("tb", 136.0), ("tc", 132.0)]
    transitions = [
        TransitionSpec(
            index=0,
            track_a_id="ta",
            track_b_id="tb",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=21,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=133.0,
        ),
        TransitionSpec(
            index=1,
            track_a_id="tb",
            track_b_id="tc",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=21,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=134.0,
        ),
    ]

    # 1. 500 Hz continuous sine across ta=130 -> 133 -> tb=136 -> 134 -> tc=132
    specs_sine: list[tuple[str, float, int, np.ndarray]] = []
    for tid, bpm in bpms:
        n = int(round(bars * 4 * (60.0 / bpm) * SR))
        t = np.arange(n, dtype=np.float64) / SR
        tone = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * t)] * 2, axis=0).astype(np.float32)
        specs_sine.append((tid, bpm, bars, tone))

    settings_s, paths_s, state_s, plan_s = _seed_custom_other_project(
        tmp_path / "sine", "ramp_sine", specs_sine, transitions
    )
    res_s = render_full_mix(
        paths_s, plan_s, output=tmp_path / "ramp_sine.wav", settings=settings_s, state=state_s
    )
    data_s, _ = sf.read(str(res_s.output_wav), dtype="float32", always_2d=True)
    buf_s = np.ascontiguousarray(data_s.T, dtype=np.float32)

    for idx_t in (1, 2):
        entry_c = int(round(float(res_s.timeline[idx_t]["entry_sec"]) * SR))
        pre_e = _rms(buf_s[:, entry_c - 2205 : entry_c - 220])
        post_e = _rms(buf_s[:, entry_c + 220 : entry_c + 2205])
        seam_e = _rms(buf_s[:, entry_c - 220 : entry_c + 220])
        diff_e_db = abs(20.0 * math.log10(max(seam_e, 1e-9) / max(0.5 * (pre_e + post_e), 1e-9)))
        assert diff_e_db < 0.2, f"500 Hz track {idx_t} entry_sec (out_ramp->trans): diff={diff_e_db:.3f} dB"

        solo_c = int(round(float(res_s.timeline[idx_t]["solo_start_sec"]) * SR))
        pre_s = _rms(buf_s[:, solo_c - 2205 : solo_c - 220])
        post_s = _rms(buf_s[:, solo_c + 220 : solo_c + 2205])
        seam_s = _rms(buf_s[:, solo_c - 220 : solo_c + 220])
        diff_s_db = abs(20.0 * math.log10(max(seam_s, 1e-9) / max(0.5 * (pre_s + post_s), 1e-9)))
        assert diff_s_db < 2.0, f"500 Hz track {idx_t} solo_start_sec: diff={diff_s_db:.3f} dB"

    # 2. 200-4000 Hz broadband bandpass noise across the same 3-track BPM ramp chain
    rng = np.random.default_rng(42)
    sos_bp = butter(4, [200.0, 4000.0], btype="band", fs=SR, output="sos")
    specs_noise: list[tuple[str, float, int, np.ndarray]] = []
    for tid, bpm in bpms:
        n = int(round(bars * 4 * (60.0 / bpm) * SR))
        raw_n = rng.standard_normal((2, n))
        bp = np.ascontiguousarray(sosfilt(sos_bp, raw_n, axis=1) * 0.35, dtype=np.float32)
        specs_noise.append((tid, bpm, bars, bp))

    settings_n, paths_n, state_n, plan_n = _seed_custom_other_project(
        tmp_path / "noise", "ramp_noise", specs_noise, transitions
    )
    res_n = render_full_mix(
        paths_n, plan_n, output=tmp_path / "ramp_noise.wav", settings=settings_n, state=state_n
    )
    data_n, _ = sf.read(str(res_n.output_wav), dtype="float32", always_2d=True)
    buf_n = np.ascontiguousarray(data_n.T, dtype=np.float32)

    for idx_t in (1, 2):
        for key in ("entry_sec", "solo_start_sec"):
            center = int(round(float(res_n.timeline[idx_t][key]) * SR))
            pre_rms = _rms(buf_n[:, center - 4410 : center - 220])
            post_rms = _rms(buf_n[:, center + 220 : center + 4410])
            seam_rms = _rms(buf_n[:, center - 220 : center + 220])
            ref_rms = 0.5 * (pre_rms + post_rms)
            diff_db = abs(20.0 * math.log10(max(seam_rms, 1e-9) / max(ref_rms, 1e-9)))
            assert diff_db < 1.0, f"noise track {idx_t} {key}: diff={diff_db:.3f} dB"
            assert seam_rms > 0.85 * min(pre_rms, post_rms)


def test_render_full_mix_edge_cases_zero_solo_and_micro_bpm_delta(tmp_path: Path) -> None:
    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    # 1. total_in == 0 on middle track (cue_in_bar=1, transition_bars=4, cue_out_bar=5)
    bars = 12
    specs_zero: list[tuple[str, float, int, np.ndarray]] = []
    for tid, bpm in (("z1", 134.0), ("z2", 136.0), ("z3", 138.0)):
        n = int(round(bars * 4 * (60.0 / bpm) * SR))
        t = np.arange(n, dtype=np.float64) / SR
        tone = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * t)] * 2, axis=0).astype(np.float32)
        specs_zero.append((tid, bpm, bars, tone))

    tr_zero = [
        TransitionSpec(
            index=0,
            track_a_id="z1",
            track_b_id="z2",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=5,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=136.0,
        ),
        TransitionSpec(
            index=1,
            track_a_id="z2",
            track_b_id="z3",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=5,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=137.0,
        ),
    ]
    settings_z, paths_z, state_z, plan_z = _seed_custom_other_project(
        tmp_path / "zero_solo", "zero_solo", specs_zero, tr_zero
    )
    res_z = render_full_mix(
        paths_z, plan_z, output=tmp_path / "zero_solo.wav", settings=settings_z, state=state_z
    )
    data_z, _ = sf.read(str(res_z.output_wav), dtype="float32", always_2d=True)
    buf_z = np.ascontiguousarray(data_z.T, dtype=np.float32)
    entry_2 = int(round(float(res_z.timeline[2]["entry_sec"]) * SR))
    assert float(np.max(np.abs(buf_z[:, entry_2] - buf_z[:, entry_2 - 1]))) < 0.05
    seam_z = _rms(buf_z[:, entry_2 - 220 : entry_2 + 220])
    ref_z = _rms(buf_z[:, entry_2 - 2205 : entry_2 - 220])
    assert seam_z > 0.85 * ref_z
    assert abs(20.0 * math.log10(max(seam_z, 1e-9) / max(ref_z, 1e-9))) < 1.5

    # 2. 0 < |bpm_out - native_bpm| < 0.05 (136.0 -> 136.03 BPM)
    n_m = int(round(bars * 4 * (60.0 / 136.0) * SR))
    tm = np.arange(n_m, dtype=np.float64) / SR
    tone_m = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * tm)] * 2, axis=0).astype(np.float32)
    specs_micro = [("m1", 136.0, bars, tone_m), ("m2", 136.03, bars, tone_m.copy())]
    tr_micro = [
        TransitionSpec(
            index=0,
            track_a_id="m1",
            track_b_id="m2",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=5,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=136.03,
        )
    ]
    settings_m, paths_m, state_m, plan_m = _seed_custom_other_project(
        tmp_path / "micro_bpm", "micro_bpm", specs_micro, tr_micro
    )
    res_m = render_full_mix(
        paths_m, plan_m, output=tmp_path / "micro_bpm.wav", settings=settings_m, state=state_m
    )
    data_m, _ = sf.read(str(res_m.output_wav), dtype="float32", always_2d=True)
    buf_m = np.ascontiguousarray(data_m.T, dtype=np.float32)
    entry_m = int(round(float(res_m.timeline[1]["entry_sec"]) * SR))
    seam_m = _rms(buf_m[:, entry_m - 220 : entry_m + 220])
    ref_m = _rms(buf_m[:, entry_m - 2205 : entry_m - 220])
    assert seam_m > 0.85 * ref_m
    assert abs(20.0 * math.log10(max(seam_m, 1e-9) / max(ref_m, 1e-9))) < 1.5
    assert float(np.max(np.abs(buf_m[:, entry_m] - buf_m[:, entry_m - 1]))) < 0.05

    # 3. rate_a == 1.0 with hot peak (> 0.98) triggering peak guard inside render_transition
    hot_m = np.stack([0.65 * np.sin(2.0 * np.pi * 500.0 * tm)] * 2, axis=0).astype(np.float32)
    specs_hot = [("h1", 136.0, bars, hot_m), ("h2", 136.0, bars, hot_m.copy())]
    tr_hot = [
        TransitionSpec(
            index=0,
            track_a_id="h1",
            track_b_id="h2",
            base_transition=BaseTransitionType.BASS_SWAP,
            cue_out_bar=5,
            cue_in_bar=1,
            transition_bars=4,
            target_bpm=136.0,
        )
    ]
    settings_h, paths_h, state_h, plan_h = _seed_custom_other_project(
        tmp_path / "hot_peak", "hot_peak", specs_hot, tr_hot
    )
    res_h = render_full_mix(
        paths_h, plan_h, output=tmp_path / "hot_peak.wav", settings=settings_h, state=state_h
    )
    data_h, _ = sf.read(str(res_h.output_wav), dtype="float32", always_2d=True)
    buf_h = np.ascontiguousarray(data_h.T, dtype=np.float32)
    entry_h = int(round(float(res_h.timeline[1]["entry_sec"]) * SR))
    assert float(np.max(np.abs(buf_h[:, entry_h] - buf_h[:, entry_h - 1]))) < 0.05


# ---------------------------------------------------------------------------
# M4_BEATMATCH Regression Tests (Real-World Beatmatching & QC Guards)
# ---------------------------------------------------------------------------


def _seed_beatmatch_project(
    tmp_path: Path,
    proj_name: str,
    tracks_cfg: list[dict[str, Any]],
    transitions: list[TransitionSpec],
) -> tuple[DijaySettings, Any, ProjectState, MixPlan, dict[str, str]]:
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()
    records: dict[str, TrackRecord] = {}
    shas: dict[str, str] = {}
    for cfg in tracks_cfg:
        tid = cfg["track_id"]
        stems = cfg["stems"]
        mix = (stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"]).astype(np.float32)
        raw = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw), mix.T, SR, subtype="FLOAT")
        sha = compute_sha256(raw)
        shas[tid] = sha
        paths.stems_dir_for(sha).mkdir(parents=True, exist_ok=True)
        for s_name, arr in stems.items():
            sf.write(str(paths.stem_wav_for(sha, s_name)), arr.T, SR, subtype="FLOAT")
        bars_count = len(cfg["downbeats"])
        dur_sec = mix.shape[1] / float(SR)
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {
                "track_id": tid,
                "raw_bpm": cfg["declared_bpm"],
                "bpm": cfg["declared_bpm"],
                "beats": cfg["beats"],
                "downbeats": cfg["downbeats"],
                "segments": [
                    {
                        "label": "drop",
                        "start_sec": 0.0,
                        "end_sec": dur_sec,
                        "start_bar": 0,
                        "end_bar": bars_count,
                    }
                ],
                "bar_energy": [
                    {"bar": b, "label": "drop", "drums_bass_energy": 0.8, "vocal_active": False}
                    for b in range(bars_count)
                ],
            },
        )
        records[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=TrackMeta(
                track_id=tid,
                source_url_or_path=str(raw),
                source_type=SourceType.LOCAL,
                extractor="local_file",
                original_ext="wav",
                title=tid,
                duration_sec=dur_sec,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
            analysis_sha256=sha,
        )
    state = ProjectState(project_name=proj_name, tracks=records)
    save_project(paths.project_json, state)
    plan = MixPlan(
        project_name=proj_name,
        track_order=[c["track_id"] for c in tracks_cfg],
        transitions=transitions,
    )
    atomic_write_json(paths.mix_plan_json, plan)
    return settings, paths, state, plan, shas


@pytest.mark.slow
def test_realworld_integer_rounded_bpm_10ms_grid_and_beatless_intro(tmp_path: Path) -> None:
    from dijay.analysis.structure import _refine_fractional_bpm
    from dijay.mixer.qc import measure_beat_offset_ms

    # 1. structure._refine_fractional_bpm recovers fractional BPM from 10 ms-quantized beats
    #    while leaving true 140.000 BPM untouched.
    for true_bpm, decl_bpm, expect_close in (
        (135.0, 136.0, True),
        (142.45, 143.0, True),
        (140.0, 140.0, False),
    ):
        q_beats = [round(k * (60.0 / true_bpm), 2) for k in range(256)]
        refined = _refine_fractional_bpm(q_beats, decl_bpm)
        if expect_close:
            assert abs(refined - true_bpm) < 0.05
        else:
            assert refined == 140.0

    # 2. End-to-end preview + full mix with integer-rounded BPMs, 10 ms quantized grids,
    #    systematic phase lag, and a 4-bar beatless intro on Track B.
    bars_a, bars_b = 20, 20
    true_a, decl_a, lag_a_ms = 135.0, 136.0, 4.0
    true_b, decl_b, lag_b_ms = 142.45, 143.0, 7.0

    stems_a = _make_synth_stems(true_a, bars_a, bass_hz=55.0, pad_hz=440.0)
    stems_a["drums"] = _make_click_track(true_a, bars_a * 4, sr=SR, shift_ms=lag_a_ms) * np.float32(0.45)

    stems_b = _make_synth_stems(true_b, bars_b, bass_hz=60.0, pad_hz=523.25)
    stems_b["drums"] = _make_click_track(true_b, bars_b * 4, sr=SR, shift_ms=lag_b_ms) * np.float32(0.45)
    # Silence drums & bass in Track B's 4-bar intro while keeping pad; shift downbeat[0] -14 ms (within 22 ms bound)
    intro_n = int(round(4 * 4 * (60.0 / true_b) * SR))
    stems_b["drums"][:, :intro_n] = 0.0
    stems_b["bass"][:, :intro_n] = 0.0

    beat_a = 60.0 / true_a
    beat_b = 60.0 / true_b
    beats_a_10ms = [round(k * beat_a, 2) for k in range(bars_a * 4)]
    downbeats_a_10ms = [round(b * 4 * beat_a, 2) for b in range(bars_a)]
    beats_b_10ms = [round(k * beat_b, 2) for k in range(bars_b * 4)]
    downbeats_b_10ms = [round(b * 4 * beat_b, 2) for b in range(bars_b)]
    downbeats_b_10ms[0] = round(max(0.0, downbeats_b_10ms[0] + (lag_b_ms - 18.0) / 1000.0), 2)

    target_bpm = 138.0
    tr = TransitionSpec(
        index=0,
        track_a_id="ta",
        track_b_id="tb",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=9,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=target_bpm,
    )
    settings, paths, state, plan, _ = _seed_beatmatch_project(
        tmp_path,
        "int_bpm_proj",
        [
            {
                "track_id": "ta",
                "stems": stems_a,
                "declared_bpm": decl_a,
                "beats": beats_a_10ms,
                "downbeats": downbeats_a_10ms,
            },
            {
                "track_id": "tb",
                "stems": stems_b,
                "declared_bpm": decl_b,
                "beats": beats_b_10ms,
                "downbeats": downbeats_b_10ms,
            },
        ],
        [tr],
    )

    _, qc = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert qc is not None
    assert qc.beat_offset_ms < 5.0, f"Expected < 5.0 ms, got {qc.beat_offset_ms:.3f} ms"
    assert qc.passed is True, f"Unexpected QC failure: {qc.issues}"

    full_res = render_full_mix(paths, plan, output=tmp_path / "int_bpm_full.wav", settings=settings, state=state)
    full_data, _ = sf.read(str(full_res.output_wav), dtype="float32", always_2d=True)
    full_buf = np.ascontiguousarray(full_data.T, dtype=np.float32)

    # Check transition + Track B post-intro beat alignment in render_full_mix
    entry_sec = float(full_res.timeline[1]["entry_sec"])
    solo_sec = float(full_res.timeline[1]["solo_start_sec"])
    b_out_sec = 60.0 / target_bpm
    trans_beats = [entry_sec + k * b_out_sec for k in range(1, 32)]
    # Isolate Track B solo post-intro beats to confirm calibrated rate_b & cue_in_b match seamlessly
    assert measure_beat_offset_ms(full_buf, trans_beats, sr=SR) < 5.0
    assert solo_sec > entry_sec


def test_realworld_midtrack_break_drift_preview_and_full_mix_parity(tmp_path: Path) -> None:
    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    true_a, decl_a = 135.5, 136.0
    true_b, decl_b = 138.0, 138.0
    bars_a, bars_b = 24, 16
    beat_a = 60.0 / true_a
    beat_b = 60.0 / true_b
    jump_sec = 0.300

    # Track A: bars 1..8 steady, bars 9..12 beatless break, bars 13..24 shifted +300 ms
    n_a = int(round((bars_a * 4 * beat_a + jump_sec) * SR))
    t_a = np.arange(n_a, dtype=np.float64) / SR
    rad = 64
    idx_w = np.arange(-rad, rad + 1, dtype=np.float64)
    pulse = 0.45 * 0.75 * np.exp(-0.5 * (idx_w / 14.0) ** 2) * np.cos(2.0 * np.pi * 1200.0 * (idx_w / SR))
    drums_a_m = np.zeros(n_a, dtype=np.float64)
    beats_a: list[float] = []
    downbeats_a: list[float] = []
    for b_idx in range(bars_a * 4):
        bar0 = b_idx // 4
        bt = b_idx * beat_a + (jump_sec if bar0 >= 12 else 0.0)
        beats_a.append(round(bt, 2))
        if b_idx % 4 == 0:
            downbeats_a.append(round(bt, 2))
        if 8 <= bar0 < 12:
            continue
        c = int(round(bt * SR))
        if rad <= c < n_a - rad - 1:
            drums_a_m[c - rad : c + rad + 1] += pulse
    stems_a = {
        "drums": np.stack([drums_a_m, drums_a_m], axis=0).astype(np.float32),
        "bass": np.stack([0.16 * np.sin(2.0 * np.pi * 55.0 * t_a)] * 2, axis=0).astype(np.float32),
        "vocals": np.zeros((2, n_a), dtype=np.float32),
        "other": np.stack([0.10 * np.sin(2.0 * np.pi * 440.0 * t_a)] * 2, axis=0).astype(np.float32),
    }

    stems_b = _make_synth_stems(true_b, bars_b, bass_hz=60.0, pad_hz=523.25)
    beats_b = [round(k * beat_b, 2) for k in range(bars_b * 4)]
    downbeats_b = [round(b * 4 * beat_b, 2) for b in range(bars_b)]

    tr = TransitionSpec(
        index=0,
        track_a_id="ta",
        track_b_id="tb",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=15,
        cue_in_bar=1,
        transition_bars=4,
        target_bpm=138.0,
    )
    settings, paths, state, plan, _ = _seed_beatmatch_project(
        tmp_path,
        "break_drift_proj",
        [
            {"track_id": "ta", "stems": stems_a, "declared_bpm": decl_a, "beats": beats_a, "downbeats": downbeats_a},
            {"track_id": "tb", "stems": stems_b, "declared_bpm": decl_b, "beats": beats_b, "downbeats": downbeats_b},
        ],
        [tr],
    )

    _, qc = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert qc is not None
    assert qc.beat_offset_ms < 5.0, f"Expected < 5.0 ms across post-break phrase, got {qc.beat_offset_ms:.3f} ms"
    assert qc.passed is True, qc.issues

    full_res = render_full_mix(paths, plan, output=tmp_path / "break_drift.wav", settings=settings, state=state)
    full_data, _ = sf.read(str(full_res.output_wav), dtype="float32", always_2d=True)
    full_buf = np.ascontiguousarray(full_data.T, dtype=np.float32)

    # Verify analytical frame parity (<= 4 samples) using calibrated cue & BPM and smooth seam continuity
    from dijay.mixer.engine import _calibrate_cue_and_bpm, load_track_analysis
    from dijay.mixer.stretch import _compute_ramp_anchors

    ana_a = load_track_analysis(paths, state, "ta")
    ana_b = load_track_analysis(paths, state, "tb")
    cal_cue_out, cal_bpm_a = _calibrate_cue_and_bpm(
        paths, state, "ta", ana_a, tr.cue_out_bar, stems_a["drums"].shape[1], tr.transition_bars, SR, label="cue_out_bar"
    )
    cal_cue_in, cal_bpm_b = _calibrate_cue_and_bpm(
        paths, state, "tb", ana_b, tr.cue_in_bar, stems_b["drums"].shape[1], tr.transition_bars, SR, label="cue_in_bar"
    )
    ramp_bars_n = int(round(4.0 * 4.0 * (60.0 / cal_bpm_a) * SR))
    solo_frames_no_ramp = max(0, cal_cue_out - ramp_bars_n)
    _, _, ramp_out_frames, _ = _compute_ramp_anchors(ramp_bars_n, SR, cal_bpm_a, cal_bpm_a, 138.0, None)
    b_rem_frames = stems_b["drums"].shape[1] - cal_cue_in
    overlap_out_n = max(64, int(round(tr.transition_bars * 4 * 60.0 / 138.0 * SR)))
    trans_in_b = max(64, int(round(overlap_out_n * (138.0 / cal_bpm_b))))
    solo_in_b = max(0, b_rem_frames - trans_in_b)
    _, _, ramp_in_b_frames, _ = _compute_ramp_anchors(
        min(int(round(4.0 * 4.0 * (60.0 / cal_bpm_b) * SR)), solo_in_b // 3),
        SR,
        cal_bpm_b,
        138.0,
        cal_bpm_b,
        None,
    ) if abs(138.0 - cal_bpm_b) >= 0.05 else (None, None, 0, None)
    expected_frames = (
        solo_frames_no_ramp
        + ramp_out_frames
        + overlap_out_n
        + (ramp_in_b_frames if abs(138.0 - cal_bpm_b) >= 0.05 else 0)
        + (solo_in_b - (min(int(round(4.0 * 4.0 * (60.0 / cal_bpm_b) * SR)), solo_in_b // 3) if abs(138.0 - cal_bpm_b) >= 0.05 else 0))
    )
    assert abs(full_buf.shape[1] - expected_frames) <= 4

    for key in ("entry_sec", "solo_start_sec"):
        c = int(round(float(full_res.timeline[1][key]) * SR))
        assert float(np.max(np.abs(np.diff(full_buf[:, c - 256 : c + 256], axis=1)))) < 0.25
        pre_r = _rms(full_buf[:, c - 2205 : c - 220])
        post_r = _rms(full_buf[:, c + 220 : c + 2205])
        seam_r = _rms(full_buf[:, c - 220 : c + 220])
        assert abs(20.0 * math.log10(max(seam_r, 1e-9) / max(0.5 * (pre_r + post_r), 1e-9))) < 1.5


def test_genuine_25ms_misalignment_regression_guard(tmp_path: Path) -> None:
    bpm = 136.0
    bars = 16
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec

    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0)
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)

    beats_a = [round(k * beat_sec, 6) for k in range(bars * 4)]
    downbeats_a = [round(b * bar_dur, 6) for b in range(bars)]
    beats_b = list(beats_a)
    # Shift Track B declared downbeats by +25 ms while keeping drums.wav unshifted (> 12 ms active snap guard)
    downbeats_b_shifted = [round(b * bar_dur + 0.025, 6) for b in range(bars)]

    tr = TransitionSpec(
        index=0,
        track_a_id="ta",
        track_b_id="tb",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=9,
        cue_in_bar=5,
        transition_bars=4,
        target_bpm=bpm,
    )
    settings, paths, state, plan, _ = _seed_beatmatch_project(
        tmp_path,
        "misaligned_25ms",
        [
            {"track_id": "ta", "stems": stems_a, "declared_bpm": bpm, "beats": beats_a, "downbeats": downbeats_a},
            {"track_id": "tb", "stems": stems_b, "declared_bpm": bpm, "beats": beats_b, "downbeats": downbeats_b_shifted},
        ],
        [tr],
    )

    _, qc_prev = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert qc_prev is not None
    assert qc_prev.beat_offset_ms >= 20.0
    assert qc_prev.passed is False
    assert any("beat" in msg.lower() for msg in qc_prev.issues)

    # Also verify direct qc_transition with explicit +25 ms shifted drums_b
    clicks_a = _make_click_track(bpm, 4 * 4, sr=SR, shift_ms=0.0)
    clicks_b = _make_click_track(bpm, 4 * 4, sr=SR, shift_ms=25.0)
    qc_direct = qc_transition(
        (clicks_a + clicks_b).astype(np.float32) * 0.5,
        tr.model_copy(update={"base_transition": BaseTransitionType.DROP_CUT}),
        0.0,
        clicks_a.shape[1] / float(SR),
        [k * bar_dur for k in range(4)],
        sr=SR,
        bus_a=clicks_a,
        bus_b=clicks_b,
        drums_a=clicks_a,
        drums_b=clicks_b,
        beat_times_sec=[k * beat_sec for k in range(16)],
        save_plot=False,
    )
    assert qc_direct.beat_offset_ms >= 20.0
    assert qc_direct.passed is False


def test_turnaround_kickless_beat_and_demucs_bleed_robustness(tmp_path: Path) -> None:
    bpm = 136.0
    bars = 20
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec
    beat_n = int(round(beat_sec * SR))
    bar_n = int(round(bar_dur * SR))

    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0)
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)

    # Track A turnaround at cue_out_bar + 3 (beat 15 of transition): silent drum except -28 dB bleed + off-beat +42 ms pluck in `other`
    cue_out_bar = 9
    turnaround_s = (cue_out_bar - 1) * bar_n + 15 * beat_n
    stems_a["drums"][:, turnaround_s - 200 : turnaround_s + beat_n - 200] *= np.float32(0.04)
    rad = 64
    idx_w = np.arange(-rad, rad + 1, dtype=np.float64)
    pluck = (0.35 * np.exp(-0.5 * (idx_w / 14.0) ** 2) * np.cos(2.0 * np.pi * 1800.0 * (idx_w / SR))).astype(np.float32)
    off_a = turnaround_s + int(round(0.042 * SR))
    stems_a["other"][:, off_a - rad : off_a + rad + 1] += pluck

    # Track B 2-bar melodic intro at cue_in_bar=1: -28 dB drum bleed + off-beat +40 ms arpeggio in `other`
    intro_n = 2 * bar_n
    stems_b["drums"][:, :intro_n] *= np.float32(0.04)
    for k in range(8):
        off_b = k * beat_n + int(round(0.040 * SR))
        if off_b + rad + 1 < intro_n:
            stems_b["other"][:, off_b - rad : off_b + rad + 1] += pluck

    beats = [round(k * beat_sec, 6) for k in range(bars * 4)]
    downbeats = [round(b * bar_dur, 6) for b in range(bars)]
    tr = TransitionSpec(
        index=0,
        track_a_id="ta",
        track_b_id="tb",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=cue_out_bar,
        cue_in_bar=1,
        transition_bars=4,
        target_bpm=bpm,
    )
    settings, paths, state, plan, _ = _seed_beatmatch_project(
        tmp_path,
        "turnaround_bleed",
        [
            {"track_id": "ta", "stems": stems_a, "declared_bpm": bpm, "beats": beats, "downbeats": downbeats},
            {"track_id": "tb", "stems": stems_b, "declared_bpm": bpm, "beats": beats, "downbeats": downbeats},
        ],
        [tr],
    )

    ctx = build_preview_context_with_buses(paths, state, plan, 0, settings=settings)
    qc = qc_transition(
        preview_audio=ctx["preview_audio"],
        spec=tr,
        transition_start_sec=ctx["transition_start_sec"],
        transition_end_sec=ctx["transition_end_sec"],
        downbeat_times_sec=ctx["downbeat_times_sec"],
        sr=SR,
        bus_a=ctx["bus_a"],
        bus_b=ctx["bus_b"],
        beat_align_bus_a=ctx.get("beat_align_bus_a"),
        drums_a=ctx.get("drums_a"),
        drums_b=ctx.get("drums_b"),
        vocals_a=ctx["vocals_a"],
        vocals_b=ctx["vocals_b"],
        swap_sample=ctx["swap_sample"],
        beat_times_sec=ctx["beat_times_sec"],
        save_plot=False,
    )
    assert qc.beat_offset_ms < 5.0, f"Turnaround/melodic bleed false positive: {qc.beat_offset_ms:.3f} ms"
    assert qc.passed is True, qc.issues


def test_empty_offsets_no_silent_pass_and_bus_fallback() -> None:
    bpm = 136.0
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec
    pre_bars, trans_bars, post_bars = 4, 4, 4
    total_bars = pre_bars + trans_bars + post_bars
    n = int(round(total_bars * bar_dur * SR))
    t0_s = int(round(pre_bars * bar_dur * SR))
    t1_s = int(round((pre_bars + trans_bars) * bar_dur * SR))

    # 1. Drums present in pre_a/post_b margins so max(abs(drums)) > 1e-5, but silent in transition
    #    span; bus_b carries +25 ms shifted rhythmic transients in transition span.
    clicks_full = _make_click_track(bpm, total_bars * 4, sr=SR, shift_ms=0.0)
    clicks_b_shift = _make_click_track(bpm, total_bars * 4, sr=SR, shift_ms=25.0)

    drums_a = clicks_full.copy()
    drums_a[:, t0_s:] = 0.0
    drums_b = clicks_b_shift.copy()
    drums_b[:, :t1_s] = 0.0

    bus_a = clicks_full.copy()
    bus_a[:, t1_s:] = 0.0
    bus_b = clicks_b_shift.copy()
    bus_b[:, :t0_s] = 0.0

    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        cue_out_bar=5,
        cue_in_bar=1,
        transition_bars=trans_bars,
        target_bpm=bpm,
    )
    trans_beats = [(pre_bars * 4 + k) * beat_sec for k in range(trans_bars * 4)]
    trans_dbs = [(pre_bars + b) * bar_dur for b in range(trans_bars)]
    qc_fallback = qc_transition(
        preview_audio=(bus_a + bus_b).astype(np.float32) * np.float32(0.5),
        spec=spec,
        transition_start_sec=t0_s / float(SR),
        transition_end_sec=t1_s / float(SR),
        downbeat_times_sec=trans_dbs,
        sr=SR,
        bus_a=bus_a,
        bus_b=bus_b,
        drums_a=drums_a,
        drums_b=drums_b,
        swap_sample=(t0_s + t1_s) // 2,
        beat_times_sec=trans_beats,
        save_plot=False,
    )
    assert qc_fallback.beat_offset_ms >= 20.0
    assert qc_fallback.passed is False
    assert any("beat" in msg.lower() for msg in qc_fallback.issues)

    # 2. Non-silent transition audio yielding 0 active beats (e.g. steady drone with out-of-window
    #    peaks) must NEVER silently pass at 0.0 ms — must flag insufficient beat evidence.
    t = np.arange(n, dtype=np.float64) / SR
    steady_mid = np.stack([0.02 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)
    margin_gap = int(round(0.10 * SR))
    steady_mid[:, : t0_s - margin_gap] = clicks_full[:, : t0_s - margin_gap]
    steady_mid[:, t1_s + margin_gap :] = clicks_full[:, t1_s + margin_gap :]
    zeros = np.zeros_like(steady_mid)
    qc_empty = qc_transition(
        preview_audio=steady_mid,
        spec=spec,
        transition_start_sec=t0_s / float(SR),
        transition_end_sec=t1_s / float(SR),
        downbeat_times_sec=trans_dbs,
        sr=SR,
        bus_a=steady_mid,
        bus_b=steady_mid,
        drums_a=zeros,
        drums_b=zeros,
        swap_sample=(t0_s + t1_s) // 2,
        beat_times_sec=trans_beats,
        save_plot=False,
    )
    assert qc_empty.passed is False
    assert any("insufficient beat evidence" in msg.lower() for msg in qc_empty.issues)


def test_drumless_intro_16ms_20ms_not_snapped_away(tmp_path: Path) -> None:
    from dijay.mixer.stretch import estimate_drum_beatgrid_and_bpm

    bpm = 136.0
    bars = 12
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec

    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0)
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)
    # Silence drums & bass in Track B's 4-bar break (bars 5..8, 0-based bars 4..7)
    s_brk0 = int(round(4 * bar_dur * SR))
    s_brk1 = int(round(8 * bar_dur * SR))
    stems_b["drums"][:, s_brk0:s_brk1] = 0.0
    stems_b["bass"][:, s_brk0:s_brk1] = 0.0

    beats = [round(k * beat_sec, 6) for k in range(bars * 4)]
    downbeats = [round(b * bar_dur, 6) for b in range(bars)]

    # 1. Direct beatgrid estimator must NOT snap away ±16 ms or ±20 ms on drumless break/intro
    cue_brk = 4.0 * bar_dur
    for shift_ms in (16.0, -16.0, 20.0, -20.0):
        al_cue, _ = estimate_drum_beatgrid_and_bpm(
            stems_b["drums"],
            beats,
            bpm,
            cue_brk + shift_ms / 1000.0,
            4,
            sr=SR,
        )
        assert abs(al_cue - (cue_brk + shift_ms / 1000.0)) < 0.002, (
            f"Drumless break snapped away {shift_ms:+.1f} ms shift!"
        )

    # 2. End-to-end preview + QC on 4-bar drumless intro with +16 ms downbeat shift must fail QC
    stems_intro = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)
    intro_n = int(round(4 * bar_dur * SR))
    stems_intro["drums"][:, :intro_n] = 0.0
    stems_intro["bass"][:, :intro_n] = 0.0
    downbeats_shifted = [round(b * bar_dur + 0.016, 6) for b in range(bars)]

    tr = TransitionSpec(
        index=0,
        track_a_id="ta",
        track_b_id="tb",
        base_transition=BaseTransitionType.BASS_SWAP,
        cue_out_bar=5,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    settings, paths, state, plan, _ = _seed_beatmatch_project(
        tmp_path,
        "drumless_16ms",
        [
            {"track_id": "ta", "stems": stems_a, "declared_bpm": bpm, "beats": beats, "downbeats": downbeats},
            {"track_id": "tb", "stems": stems_intro, "declared_bpm": bpm, "beats": beats, "downbeats": downbeats_shifted},
        ],
        [tr],
    )
    _, qc = render_transition_preview(paths, plan, 0, state=state, settings=settings, run_qc=True)
    assert qc is not None
    assert qc.beat_offset_ms >= 15.0, f"Expected >= 15 ms, got {qc.beat_offset_ms:.3f} ms"
    assert qc.passed is False


def test_filter_sweep_lpf_down_aligned_passes() -> None:
    bpm = 136.0
    bars = 4
    beat_sec = 60.0 / bpm
    bar_dur = 4.0 * beat_sec
    stems_a = _make_synth_stems(bpm, bars, bass_hz=55.0, pad_hz=440.0)
    stems_b = _make_synth_stems(bpm, bars, bass_hz=60.0, pad_hz=523.25)

    for base, fx_list in (
        (
            BaseTransitionType.DROP_CUT,
            [FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "lpf_down"})],
        ),
        (
            BaseTransitionType.BASS_SWAP,
            [
                FxOverlaySpec(fx_type=FxOverlayType.LOOP_ROLL),
                FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "lpf_down"}),
            ],
        ),
    ):
        spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=base,
            fx_overlays=fx_list,
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=bars,
            target_bpm=bpm,
        )
        res = render_transition(stems_a, stems_b, spec, sr=SR, already_stretched=True)
        qc = qc_transition(
            preview_audio=res.mixed,
            spec=spec,
            transition_start_sec=0.0,
            transition_end_sec=res.mixed.shape[1] / float(SR),
            downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
            sr=SR,
            bus_a=res.bus_a,
            bus_b=res.bus_b,
            drums_a=res.drums_a,
            drums_b=res.drums_b,
            vocals_a=res.vocals_a,
            vocals_b=res.vocals_b,
            swap_sample=res.swap_sample,
            beat_times_sec=[s / float(SR) for s in res.beat_samples],
            save_plot=False,
        )
        assert qc.beat_offset_ms < 5.0, f"lpf_down false offset {qc.beat_offset_ms:.3f} ms for {base}"
        assert qc.passed is True, f"lpf_down unexpectedly failed: {qc.issues}"

    # Verify misaligned Track B (+25 ms) under lpf_down still fails QC
    shift = int(round(0.025 * SR))
    stems_b_mis = {k: np.roll(v, shift, axis=1) for k, v in stems_b.items()}
    spec_mis = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "lpf_down"})],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=bars,
        target_bpm=bpm,
    )
    res_mis = render_transition(stems_a, stems_b_mis, spec_mis, sr=SR, already_stretched=True)
    qc_mis = qc_transition(
        preview_audio=res_mis.mixed,
        spec=spec_mis,
        transition_start_sec=0.0,
        transition_end_sec=res_mis.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res_mis.downbeat_samples],
        sr=SR,
        bus_a=res_mis.bus_a,
        bus_b=res_mis.bus_b,
        drums_a=res_mis.drums_a,
        drums_b=res_mis.drums_b,
        vocals_a=res_mis.vocals_a,
        vocals_b=res_mis.vocals_b,
        swap_sample=res_mis.swap_sample,
        beat_times_sec=[s / float(SR) for s in res_mis.beat_samples],
        save_plot=False,
    )
    assert qc_mis.beat_offset_ms >= 20.0
    assert qc_mis.passed is False


def test_misaligned_other_stem_kicks_caught() -> None:
    bpm = 136.0
    bars = 4
    beat_sec = 60.0 / bpm
    n = int(round(bars * 4 * beat_sec * SR))
    clicks = _make_click_track(bpm, bars * 4, sr=SR, shift_ms=0.0) * np.float32(0.45)
    shift = int(round(0.025 * SR))

    stems_a = {
        "drums": clicks.copy(),
        "bass": np.zeros((2, n), dtype=np.float32),
        "vocals": np.zeros((2, n), dtype=np.float32),
        "other": np.zeros((2, n), dtype=np.float32),
    }
    stems_b = {
        "drums": clicks.copy(),
        "bass": np.zeros((2, n), dtype=np.float32),
        "vocals": np.zeros((2, n), dtype=np.float32),
        "other": np.roll(clicks, shift, axis=1),
    }

    for base, fx_list in (
        (
            BaseTransitionType.BASS_SWAP,
            [
                FxOverlaySpec(fx_type=FxOverlayType.LOOP_ROLL),
                FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "hpf_up"}),
            ],
        ),
        (
            BaseTransitionType.BASS_SWAP,
            [
                FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD),
                FxOverlaySpec(fx_type=FxOverlayType.LOOP_ROLL),
            ],
        ),
        (
            BaseTransitionType.DROP_CUT,
            [FxOverlaySpec(fx_type=FxOverlayType.VINYL_BRAKE)],
        ),
    ):
        spec = TransitionSpec(
            index=0,
            track_a_id="a",
            track_b_id="b",
            base_transition=base,
            fx_overlays=fx_list,
            cue_out_bar=1,
            cue_in_bar=1,
            transition_bars=bars,
            target_bpm=bpm,
        )
        res = render_transition(stems_a, stems_b, spec, sr=SR, already_stretched=True)
        qc = qc_transition(
            preview_audio=res.mixed,
            spec=spec,
            transition_start_sec=0.0,
            transition_end_sec=res.mixed.shape[1] / float(SR),
            downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
            sr=SR,
            bus_a=res.bus_a,
            bus_b=res.bus_b,
            drums_a=res.drums_a,
            drums_b=res.drums_b,
            vocals_a=res.vocals_a,
            vocals_b=res.vocals_b,
            swap_sample=res.swap_sample,
            beat_times_sec=[s / float(SR) for s in res.beat_samples],
            save_plot=False,
        )
        assert qc.beat_offset_ms >= 15.0, (
            f"Misaligned non-drum kicks masked ({qc.beat_offset_ms:.3f} ms) for {base}/{fx_list}"
        )
        assert qc.passed is False
