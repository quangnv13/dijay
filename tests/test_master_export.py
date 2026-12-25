"""Gate 5 unit and integration tests for dijay M5 (stem_dsp, pa_master, reference, exporter, CLI)."""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from scipy.signal import resample_poly
from typer.testing import CliRunner

from dijay import SAMPLE_RATE
from dijay.cli import app as cli_app
from dijay.config import DijaySettings
from dijay.master import (
    DEFAULT_REFERENCE_BLEND,
    MAX_REFERENCE_BLEND,
    MIN_REFERENCE_BLEND,
    ExportTrackTiming,
    apply_reference_mastering,
    build_cue_sheet,
    build_tracklist_text,
    enhance_stems,
    export_ab_comparison,
    format_cue_timestamp,
    format_tracklist_timestamp,
    master_and_export,
    master_audio,
    master_wav_streaming,
    measure_lufs_2xn,
    measure_true_peak_2xn_dbtp,
    process_bass_stem,
    process_drums_stem,
    process_vocals_stem,
    resolve_track_timings,
    true_peak_limit,
    write_wav_pcm16_tpdf,
)
from dijay.master.pa_master import _measure_wav_lufs_and_tp_streaming
from dijay.models import (
    BaseTransitionType,
    MasteringProfile,
    MixPlan,
    ProjectState,
    SourceTier,
    SourceType,
    TrackAudit,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    atomic_write_json,
    load_project,
    save_project,
)
from tests.e2e.conftest import parse_cue_file, parse_tracklist_file


def _ffprobe_audio(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    stream = next(s for s in payload["streams"] if s["codec_type"] == "audio")
    stream["_format_tags"] = (payload.get("format") or {}).get("tags") or {}
    return stream


def _synth_vinahouse_mix(
    duration_sec: float = 6.0,
    sr: int = SAMPLE_RATE,
    *,
    include_20hz_rumble: bool = True,
    target_amp: float = 0.28,
) -> np.ndarray:
    """Deterministic `(2, N)` float32 Vinahouse-like synthetic mix with kick, sub, harsh, air."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # 136 BPM four-on-the-floor kick + 55 Hz sub + 1 kHz body + 3.2 kHz harsh + 8 kHz air
    beat_period = 60.0 / 136.0
    beat_phase = np.mod(t, beat_period)
    kick_env = np.exp(-beat_phase * 28.0)
    kick_freq = 52.0 + 95.0 * np.exp(-beat_phase * 45.0)
    kick = 0.55 * kick_env * np.sin(2.0 * np.pi * kick_freq * beat_phase)

    sub_55 = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    body_1k = 0.16 * np.sin(2.0 * np.pi * 1000.0 * t)
    harsh_3k2 = 0.14 * np.sin(2.0 * np.pi * 3200.0 * t)
    air_8k = 0.12 * np.sin(2.0 * np.pi * 8000.0 * t)
    rumble_20 = (0.35 * np.sin(2.0 * np.pi * 20.0 * t)) if include_20hz_rumble else 0.0

    mono = kick + sub_55 + body_1k + harsh_3k2 + air_8k + rumble_20
    # Slight stereo width on highs
    left = mono + 0.03 * np.sin(2.0 * np.pi * 6500.0 * t)
    right = mono - 0.03 * np.sin(2.0 * np.pi * 6500.0 * t)

    stereo = np.stack([left, right], axis=0)
    peak = float(np.max(np.abs(stereo))) + 1e-12
    stereo = (stereo / peak) * float(target_amp)
    return stereo.astype(np.float32)


def _tone_magnitude_db(signal_1d: np.ndarray, freq_hz: float, sr: int = SAMPLE_RATE) -> float:
    """Measure steady-state narrowband DFT magnitude (dB) at `freq_hz` over the last 75% of buffer."""
    start = signal_1d.shape[0] // 4
    seg = signal_1d[start:].astype(np.float64)
    n = seg.shape[0]
    w = np.hanning(n)
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = np.exp(-2j * np.pi * freq_hz * t)
    amp = 2.0 * float(np.abs(np.sum(seg * w * tone))) / max(1e-12, float(np.sum(w)))
    return float(20.0 * math.log10(max(amp, 1e-12)))


def test_pa_master_club_lufs_true_peak_and_sub_rumble_cut() -> None:
    dry = _synth_vinahouse_mix(duration_sec=6.0, include_20hz_rumble=True, target_amp=0.25)

    # First check direct -10 LUFS input (zero confounding gain boost) AND normal low-level input
    dry_at_10 = dry * np.float32(10.0 ** ((-10.0 - measure_lufs_2xn(dry, SAMPLE_RATE)) / 20.0))
    master_from_10 = master_audio(dry_at_10, SAMPLE_RATE, profile=MasteringProfile.PA_CLUB)
    lufs_from_10 = measure_lufs_2xn(master_from_10, SAMPLE_RATE)
    tp_from_10 = measure_true_peak_2xn_dbtp(master_from_10, oversample=4)
    assert -10.5 <= lufs_from_10 <= -9.5
    assert tp_from_10 <= -0.95

    # Compare 20 Hz attenuation relative to 1000 Hz passband AND LUFS-matched pre vs post
    pre_20_db = _tone_magnitude_db(dry_at_10[0], 20.0)
    pre_1k_db = _tone_magnitude_db(dry_at_10[0], 1000.0)
    post_20_db = _tone_magnitude_db(master_from_10[0], 20.0)
    post_1k_db = _tone_magnitude_db(master_from_10[0], 1000.0)

    rel_cut_db = (pre_20_db - pre_1k_db) - (post_20_db - post_1k_db)
    abs_cut_db = pre_20_db - post_20_db
    assert rel_cut_db >= 12.0
    assert abs_cut_db >= 12.0

    # Also verify low-level (-20 LUFS) input is cleanly boosted to pa_club target
    mastered, metrics = master_audio(
        dry, SAMPLE_RATE, profile="pa_club", return_metrics=True
    )
    assert mastered.shape == dry.shape
    assert mastered.dtype == np.float32
    assert np.all(np.isfinite(mastered))
    assert -10.5 <= metrics.post_lufs <= -9.5
    assert metrics.post_true_peak_dbtp <= -0.95

    # Independent pyloudnorm + 4x scipy check
    meter = pyln.Meter(SAMPLE_RATE)
    indep_lufs = float(meter.integrated_loudness(mastered.T.astype(np.float64)))
    indep_up = resample_poly(mastered.astype(np.float64), 4, 1, axis=1)
    indep_tp = 20.0 * math.log10(float(np.max(np.abs(indep_up))))
    assert -10.5 <= indep_lufs <= -9.5
    assert indep_tp <= -0.95


def test_pa_master_youtube_profile_targets() -> None:
    dry = _synth_vinahouse_mix(duration_sec=5.0, include_20hz_rumble=True, target_amp=0.35)
    mastered = master_audio(dry, SAMPLE_RATE, profile=MasteringProfile.YOUTUBE)

    assert mastered.shape == dry.shape
    assert mastered.dtype == np.float32
    assert np.all(np.isfinite(mastered))

    lufs = measure_lufs_2xn(mastered, SAMPLE_RATE)
    tp = measure_true_peak_2xn_dbtp(mastered, oversample=4)
    assert -14.5 <= lufs <= -13.5
    assert tp <= -0.95


def test_pa_master_edge_cases_and_65s_chunk_continuity(tmp_path: Path) -> None:
    # 1. Empty N=0
    empty = np.zeros((2, 0), dtype=np.float32)
    out_empty, m_empty = master_audio(empty, SAMPLE_RATE, return_metrics=True)
    assert out_empty.shape == (2, 0)
    assert out_empty.dtype == np.float32
    assert m_empty.iterations == 0

    # 2. Pure silence
    silence = np.zeros((2, SAMPLE_RATE * 2), dtype=np.float32)
    out_sil = master_audio(silence, SAMPLE_RATE, profile="pa_club")
    assert out_sil.shape == silence.shape
    assert float(np.max(np.abs(out_sil))) == 0.0

    # 3. Short < 0.4s clip (0.20s) + NaN/Inf sanitization
    short_clip = _synth_vinahouse_mix(duration_sec=0.20, include_20hz_rumble=False)
    short_clip[0, 10] = np.nan
    short_clip[1, 20] = np.inf
    out_short = master_audio(short_clip, SAMPLE_RATE, profile="youtube")
    assert out_short.shape == short_clip.shape
    assert np.all(np.isfinite(out_short))
    assert measure_true_peak_2xn_dbtp(out_short, oversample=4) <= -0.95

    # 4. 65s continuous signal crossing the 60s chunk boundary -> exact chunk-vs-single parity
    from dijay.master import pa_master as _pa_mod

    long_mix = _synth_vinahouse_mix(duration_sec=65.0, include_20hz_rumble=True, target_amp=0.25)
    mastered_long = master_audio(long_mix, SAMPLE_RATE, profile="pa_club")
    assert mastered_long.shape == long_mix.shape
    assert -10.5 <= measure_lufs_2xn(mastered_long, SAMPLE_RATE) <= -9.5
    assert measure_true_peak_2xn_dbtp(mastered_long, oversample=4) <= -0.95

    old_chunk = _pa_mod._CHUNK_SAMPLES
    try:
        _pa_mod._CHUNK_SAMPLES = SAMPLE_RATE * 70
        mastered_single = master_audio(long_mix, SAMPLE_RATE, profile="pa_club")
    finally:
        _pa_mod._CHUNK_SAMPLES = old_chunk

    seam = SAMPLE_RATE * 60
    seam_parity_err = float(
        np.max(np.abs(mastered_long[:, seam - 512 : seam + 512] - mastered_single[:, seam - 512 : seam + 512]))
    )
    assert seam_parity_err < 1e-4

    # 5. Streaming WAV helper parity
    in_wav = tmp_path / "in_f32.wav"
    out_wav = tmp_path / "out_f32.wav"
    sf.write(str(in_wav), long_mix[:, : SAMPLE_RATE * 4].T, SAMPLE_RATE, subtype="FLOAT")
    s_metrics = master_wav_streaming(in_wav, out_wav, profile="pa_club")
    assert out_wav.is_file()
    assert -10.5 <= s_metrics.post_lufs <= -9.5
    assert s_metrics.post_true_peak_dbtp <= -0.95


def test_stem_dsp_micro_enhancement_preserves_shape_and_headroom() -> None:
    sr = SAMPLE_RATE
    n = sr * 65  # 65s to test multi-chunk continuity on stems too
    t = np.arange(n, dtype=np.float64) / float(sr)

    bass_mono = 0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.30 * np.sin(2.0 * np.pi * 18.0 * t)
    bass = np.stack([bass_mono, bass_mono], axis=0).astype(np.float32)

    beat_phase = np.mod(t, 60.0 / 136.0)
    drums_mono = 0.45 * np.exp(-beat_phase * 35.0) * np.sin(2.0 * np.pi * 90.0 * beat_phase)
    drums = np.stack([drums_mono, drums_mono], axis=0).astype(np.float32)

    vocals_mono = 0.30 * np.sin(2.0 * np.pi * 3100.0 * t) + 0.15 * np.sin(2.0 * np.pi * 35.0 * t)
    vocals = np.stack([vocals_mono, vocals_mono], axis=0).astype(np.float32)

    other = (0.15 * np.stack([np.sin(2.0 * np.pi * 440.0 * t), np.sin(2.0 * np.pi * 440.0 * t)], axis=0)).astype(np.float32)

    stems = {"drums": drums, "bass": bass, "vocals": vocals, "other": other}
    enhanced = enhance_stems(stems, sr=sr, drums_punch=True, max_peak_dbtp=-1.0)

    assert set(enhanced.keys()) == set(stems.keys())
    for k, arr in enhanced.items():
        assert arr.shape == (2, n)
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert measure_true_peak_2xn_dbtp(arr, oversample=4) <= -0.95

    # Verify 18 Hz rumble attenuated on bass stem (>= 14 dB) and 60s seam clean
    pre_18_db = _tone_magnitude_db(bass[0, : sr * 6], 18.0)
    post_18_db = _tone_magnitude_db(enhanced["bass"][0, : sr * 6], 18.0)
    assert (pre_18_db - post_18_db) >= 14.0

    seam = sr * 60
    bass_seam_jump = float(np.max(np.abs(np.diff(enhanced["bass"][:, seam - 128 : seam + 128], axis=1))))
    assert bass_seam_jump < 0.05

    # Verify NaN/Inf, empty, and direct stem processor edges
    bass_nan = bass[:, :sr].copy()
    bass_nan[0, 5] = np.nan
    assert np.all(np.isfinite(process_bass_stem(bass_nan, sr)))
    assert process_drums_stem(np.zeros((2, 0), dtype=np.float32), sr).shape == (2, 0)
    assert process_vocals_stem(np.zeros((2, sr), dtype=np.float32), sr).shape == (2, sr)


def test_reference_matchering_blend_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sr = SAMPLE_RATE
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Dry: midrange heavy, weak sub and highs
    dry_m = (
        0.05 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 800.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 10000.0 * t)
    )
    dry = np.stack([dry_m, dry_m * 0.95], axis=0).astype(np.float32)

    # Reference: strong sub + strong air
    ref_m = (
        0.35 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 800.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 10000.0 * t)
    )
    ref_wav = tmp_path / "ref_master.wav"
    sf.write(str(ref_wav), np.stack([ref_m, ref_m], axis=1).astype(np.float32), sr, subtype="PCM_24")

    with pytest.raises(ValueError):
        apply_reference_mastering(dry, ref_wav, blend=0.20)
    with pytest.raises(ValueError):
        apply_reference_mastering(dry, ref_wav, blend=0.70)

    clamped = apply_reference_mastering(dry, ref_wav, blend=0.90, clamp_blend=True)
    blend_60 = apply_reference_mastering(dry, ref_wav, blend=MAX_REFERENCE_BLEND)
    np.testing.assert_allclose(clamped, blend_60, atol=1e-5)

    blend_30 = apply_reference_mastering(dry, ref_wav, blend=MIN_REFERENCE_BLEND)
    blend_45 = apply_reference_mastering(dry, ref_wav, blend=DEFAULT_REFERENCE_BLEND)

    # Check stdout was never polluted by Matchering
    captured = capsys.readouterr()
    assert captured.out == ""

    for buf in (blend_30, blend_45, blend_60):
        assert buf.shape == dry.shape
        assert buf.dtype == np.float32
        assert np.all(np.isfinite(buf))
        assert measure_true_peak_2xn_dbtp(buf, oversample=4) <= -0.95

    # Higher blend moves output monotonically further from dry toward wet match
    dist_30 = float(np.linalg.norm(blend_30 - dry))
    dist_45 = float(np.linalg.norm(blend_45 - dry))
    dist_60 = float(np.linalg.norm(blend_60 - dry))
    assert 0.0 < dist_30 < dist_45 < dist_60

    # Short & silent fallback without crashing
    short_dry = dry[:, :2048]
    assert np.allclose(apply_reference_mastering(short_dry, ref_wav), short_dry)
    silent_dry = np.zeros((2, sr), dtype=np.float32)
    assert np.allclose(apply_reference_mastering(silent_dry, ref_wav), silent_dry)


def test_exporter_formats_cue_tracklist_mp3_and_ab_12lufs(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    proj_name = "gate5_set"
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()

    # Create 3 synthetic tracks in ProjectState + MixPlan over a 25s unmastered mix
    tracks: dict[str, TrackRecord] = {}
    for i, (tid, title, bpm, cam, dur) in enumerate(
        [
            ("t_01", "Vietmix Intro Energy", 132.0, "8A", 9.0),
            ("t_02", "Vinahouse Drop Peak", 136.0, "9A", 10.0),
            ("t_03", "Club Anthem Finale", 138.0, "10A", 10.0),
        ]
    ):
        sha = f"{i+1}" * 64
        meta = TrackMeta(
            track_id=tid,
            source_url_or_path=f"/tmp/{tid}.wav",
            source_type=SourceType.LOCAL,
            extractor="local_file",
            original_ext="wav",
            title=title,
            uploader="DJ Tester",
            duration_sec=dur,
            sha256=sha,
            raw_path=f"raw/{tid}.wav",
        )
        audit = TrackAudit(
            track_id=tid,
            sha256=sha,
            source_type=SourceType.LOCAL,
            source_tier=SourceTier.LOSSLESS_VERIFIED,
            needs_apollo=False,
            codec="pcm_s24le",
            container_ext="wav",
            sample_rate_hz=sr,
            channels=2,
            duration_sec=dur,
            spectral_cutoff_hz=21000.0,
            integrated_lufs=-12.0,
            true_peak_dbtp=-1.0,
            raw_path=f"raw/{tid}.wav",
            spectrogram_path=f"cache/{sha}/spectrogram.png",
        )
        tracks[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=meta,
            audit=audit,
            analysis_sha256=sha,
        )
        paths.analysis_dir_for(sha).mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            paths.analysis_json_for(sha, "structure"),
            {"bpm": bpm, "downbeats": [b * (4.0 * 60.0 / bpm) for b in range(8)]},
        )
        atomic_write_json(paths.analysis_json_for(sha, "harmony"), {"camelot": cam})

    mix_plan = MixPlan(
        project_name=proj_name,
        track_order=["t_01", "t_02", "t_03"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="t_01",
                track_b_id="t_02",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=5,
                cue_in_bar=1,
                transition_bars=2,
                target_bpm=134.0,
            ),
            TransitionSpec(
                index=1,
                track_a_id="t_02",
                track_b_id="t_03",
                base_transition=BaseTransitionType.DROP_CUT,
                cue_out_bar=6,
                cue_in_bar=1,
                transition_bars=2,
                target_bpm=137.0,
            ),
        ],
    )
    atomic_write_json(paths.mix_plan_json, mix_plan)
    state = ProjectState(
        project_name=proj_name,
        tracks=tracks,
        mix_plan_path=str(paths.mix_plan_json),
    )
    save_project(paths.project_json, state)

    # Create 25s unmastered float32 mix at ~ -18 LUFS with dynamic burst in middle
    unmastered = _synth_vinahouse_mix(duration_sec=25.0, include_20hz_rumble=True, target_amp=0.14)
    mix_wav = paths.exports_dir / "mix_unmastered_f32.wav"
    sf.write(str(mix_wav), unmastered.T, sr, subtype="FLOAT", format="WAV")

    manifest = master_and_export(
        project=proj_name,
        profile=MasteringProfile.PA_CLUB,
        mp3=True,
        ab=True,
        settings=settings,
    )

    assert manifest.profile == MasteringProfile.PA_CLUB
    assert -10.5 <= manifest.integrated_lufs <= -9.5
    assert manifest.true_peak_dbtp <= -0.95
    assert (paths.exports_dir / "export_manifest.json").is_file()

    reloaded_state = load_project(paths.project_json)
    assert reloaded_state.last_export is not None
    assert reloaded_state.last_export.pa_wav_path == manifest.pa_wav_path

    # 1. set_final_pa.wav (16-bit 44.1kHz PCM + PA loudness & TP)
    pa_wav = Path(manifest.pa_wav_path)
    assert pa_wav.is_file()
    pa_info = sf.info(str(pa_wav))
    assert pa_info.samplerate == 44100
    assert pa_info.channels == 2
    assert pa_info.subtype == "PCM_16"
    pa_probe = _ffprobe_audio(pa_wav)
    assert pa_probe["codec_name"] == "pcm_s16le"
    pa_data, _ = sf.read(str(pa_wav), dtype="float32", always_2d=True)
    assert -10.5 <= measure_lufs_2xn(pa_data.T, sr) <= -9.5
    assert measure_true_peak_2xn_dbtp(pa_data.T, oversample=4) <= -0.95

    # 2. set_final_archive.flac (24-bit 44.1kHz FLAC + tags)
    flac_path = Path(manifest.archive_flac_path)
    assert flac_path.is_file()
    flac_probe = _ffprobe_audio(flac_path)
    assert flac_probe["codec_name"] == "flac"
    assert int(flac_probe["sample_rate"]) == 44100
    assert int(flac_probe["channels"]) == 2
    assert str(flac_probe.get("bits_per_raw_sample")) == "24"
    assert flac_probe["_format_tags"].get("TITLE") or flac_probe["_format_tags"].get("title")

    # 3. set_final.mp3 (320 kbps CBR)
    assert manifest.mp3_320_path is not None
    mp3_path = Path(manifest.mp3_320_path)
    assert mp3_path.is_file()
    mp3_probe = _ffprobe_audio(mp3_path)
    assert mp3_probe["codec_name"] == "mp3"
    assert int(mp3_probe["bit_rate"]) == 320000

    # 4. set_final.cue (valid 75fps MM:SS:FF, monotonic, matches tracks)
    cue_entries = parse_cue_file(manifest.cue_path)
    assert len(cue_entries) == 3
    assert cue_entries[0]["start_sec"] == 0.0
    assert cue_entries[0]["title"] == "Vietmix Intro Energy"
    assert cue_entries[1]["start_sec"] > cue_entries[0]["start_sec"]
    assert cue_entries[2]["start_sec"] > cue_entries[1]["start_sec"]

    # 5. tracklist.txt
    tl_entries = parse_tracklist_file(manifest.tracklist_path)
    assert len(tl_entries) == 3
    assert "Vietmix Intro Energy" in tl_entries[0]["label"]
    assert "BPM" in tl_entries[0]["label"]

    # Verify hour formatting & 75fps CUE helper directly
    assert format_cue_timestamp(61.5) == "01:01:38" or format_cue_timestamp(61.5) == "01:01:37"
    assert format_tracklist_timestamp(3665.0) == "1:01:05"
    long_tl = build_tracklist_text(
        [ExportTrackTiming("a", "Intro", 0.0), ExportTrackTiming("b", "Peak", 3665.0)],
        total_duration_sec=4000.0,
    )
    assert "0:00:00 - Intro" in long_tl
    assert "1:01:05 - Peak" in long_tl
    cue_raw = build_cue_sheet("set_final_pa.wav", "Set", [ExportTrackTiming("a", 'Track "A"', 0.0)])
    assert 'TITLE "Track \'A\'"' in cue_raw

    # 6. -12.0 ± 0.3 LUFS A/B comparison WAVs (20.0s, <= -0.95 dBTP)
    assert manifest.ab_pre_master_path is not None
    assert manifest.ab_post_master_path is not None
    for ab_p in (Path(manifest.ab_pre_master_path), Path(manifest.ab_post_master_path)):
        assert ab_p.is_file()
        ab_info = sf.info(str(ab_p))
        assert ab_info.samplerate == 44100
        assert ab_info.subtype == "PCM_24"
        assert ab_info.frames == pytest.approx(20.0 * sr, abs=2)
        ab_buf, _ = sf.read(str(ab_p), dtype="float32", always_2d=True)
        ab_lufs = measure_lufs_2xn(ab_buf.T, sr)
        ab_tp = measure_true_peak_2xn_dbtp(ab_buf.T, oversample=4)
        assert -12.3 <= ab_lufs <= -11.7
        assert ab_tp <= -0.95


def test_ab_short_clip_graceful_and_cli_master(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sr = SAMPLE_RATE
    short_pre = _synth_vinahouse_mix(duration_sec=3.0, include_20hz_rumble=False, target_amp=0.18)
    short_post = master_audio(short_pre, sr, profile="pa_club")

    pre_ab = tmp_path / "ab_pre.wav"
    post_ab = tmp_path / "ab_post.wav"
    export_ab_comparison(short_pre, short_post, pre_ab, post_ab, sr)

    for p in (pre_ab, post_ab):
        info = sf.info(str(p))
        assert info.frames == sr * 3
        data, _ = sf.read(str(p), dtype="float32", always_2d=True)
        assert -12.3 <= measure_lufs_2xn(data.T, sr) <= -11.7
        assert measure_true_peak_2xn_dbtp(data.T, oversample=4) <= -0.95

    # CLI `dijay master` invocation with isolated DIJAY_PROJECTS_DIR
    projects_dir = tmp_path / "cli_projects"
    proj_name = "cli_yt_proj"
    settings = DijaySettings(projects_dir=projects_dir)
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()
    save_project(paths.project_json, ProjectState(project_name=proj_name))
    mix = _synth_vinahouse_mix(duration_sec=5.0, include_20hz_rumble=True, target_amp=0.25)
    sf.write(str(paths.exports_dir / "mix_unmastered_f32.wav"), mix.T, sr, subtype="FLOAT")

    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(projects_dir))
    runner = CliRunner()
    res = runner.invoke(cli_app, ["master", proj_name, "--profile", "youtube", "--no-ab"])
    assert res.exit_code == 0, res.output

    yt_wav = paths.exports_dir / "set_final_pa.wav"
    assert yt_wav.is_file()
    yt_data, _ = sf.read(str(yt_wav), dtype="float32", always_2d=True)
    assert -14.5 <= measure_lufs_2xn(yt_data.T, sr) <= -13.5
    assert measure_true_peak_2xn_dbtp(yt_data.T, oversample=4) <= -0.95
    assert not (paths.exports_dir / "ab_pre_master_12lufs.wav").exists()


def test_cli_master_error_paths_and_projects_dir_override(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    projects_dir = tmp_path / "cli_err_projects"
    runner = CliRunner()

    def _assert_clean_fail(args: list[str]) -> None:
        res = runner.invoke(cli_app, args)
        combined = res.output
        assert res.exit_code != 0
        assert "traceback (most recent call last)" not in combined.lower(), combined
        assert "not yet implemented" not in combined.lower(), combined

    # 1. Missing mix_plan.json & missing mix_unmastered_f32.wav
    p_missing = DijaySettings(projects_dir=projects_dir).get_project_paths("missing_proj")
    p_missing.ensure_dirs()
    save_project(p_missing.project_json, ProjectState(project_name="missing_proj"))
    _assert_clean_fail(["master", "missing_proj", "--projects-dir", str(projects_dir)])

    # Seed valid project for remaining error checks
    settings = DijaySettings(projects_dir=projects_dir)
    paths = settings.get_project_paths("err_proj")
    paths.ensure_dirs()
    mix = _synth_vinahouse_mix(duration_sec=4.0, include_20hz_rumble=False, target_amp=0.25)
    sf.write(str(paths.exports_dir / "mix_unmastered_f32.wav"), mix.T, sr, subtype="FLOAT")
    atomic_write_json(
        paths.mix_plan_json,
        MixPlan(project_name="err_proj", mastering_profile=MasteringProfile.YOUTUBE),
    )
    save_project(
        paths.project_json,
        ProjectState(project_name="err_proj", mix_plan_path=str(paths.mix_plan_json)),
    )

    # 2. Unknown profile
    _assert_clean_fail(
        ["master", "err_proj", "--profile", "stadium_9000", "--projects-dir", str(projects_dir)]
    )
    assert not (paths.exports_dir / "set_final_pa.wav").exists()

    # 3. Invalid blend
    _assert_clean_fail(
        ["master", "err_proj", "--blend", "0.95", "--projects-dir", str(projects_dir)]
    )

    # 4. Missing reference WAV & corrupt reference WAV
    _assert_clean_fail(
        [
            "master",
            "err_proj",
            "--reference",
            str(tmp_path / "does_not_exist.wav"),
            "--projects-dir",
            str(projects_dir),
        ]
    )
    corrupt_ref = tmp_path / "corrupt_ref.wav"
    corrupt_ref.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    _assert_clean_fail(
        [
            "master",
            "err_proj",
            "--reference",
            str(corrupt_ref),
            "--projects-dir",
            str(projects_dir),
        ]
    )

    # 5. Unwritable exports directory (non-root)
    if os.geteuid() != 0:
        paths.exports_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            _assert_clean_fail(
                ["master", "err_proj", "--profile", "pa_club", "--projects-dir", str(projects_dir)]
            )
        finally:
            paths.exports_dir.chmod(stat.S_IRWXU)

    # 6. Omitting --profile honors mix_plan.mastering_profile ("youtube") via --projects-dir
    res_ok = runner.invoke(
        cli_app,
        ["master", "err_proj", "--no-ab", "--projects-dir", str(projects_dir)],
    )
    assert res_ok.exit_code == 0, res_ok.output
    out_buf, _ = sf.read(str(paths.exports_dir / "set_final_pa.wav"), dtype="float32", always_2d=True)
    assert -14.5 <= measure_lufs_2xn(out_buf.T, sr) <= -13.5


def test_true_peak_boundary_parity_with_ffmpeg_ebur128(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    t = np.arange(sr, dtype=np.float64) / float(sr)
    x = 0.70 * np.sin(2.0 * np.pi * (sr / 4.0) * t + math.pi / 4.0)
    buf = np.stack([x, x], axis=0).astype(np.float32)

    limited = true_peak_limit(buf, sr=sr, ceiling_dbtp=-1.0, gain_db=6.0)
    tp_internal = measure_true_peak_2xn_dbtp(limited, oversample=4)
    assert tp_internal <= -0.95

    wav_path = tmp_path / "tp_boundary_probe.wav"
    sf.write(str(wav_path), limited.T, sr, subtype="FLOAT")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(wav_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    peak_lines = [ln for ln in proc.stderr.splitlines() if "Peak:" in ln]
    assert peak_lines, proc.stderr
    ffmpeg_peak_dbfs = float(peak_lines[-1].split("Peak:")[-1].strip().split()[0])
    assert ffmpeg_peak_dbfs <= -0.95


def test_loudness_convergence_quiet_and_isp_burst_inputs() -> None:
    sr = SAMPLE_RATE

    # 1. Ultra-quiet -42.0 LUFS input with 20 Hz rumble -> converges to pa_club [-10.5, -9.5]
    dry = _synth_vinahouse_mix(duration_sec=6.0, include_20hz_rumble=True, target_amp=0.25)
    cur_lufs = measure_lufs_2xn(dry, sr)
    quiet_42 = (dry * np.float32(10.0 ** ((-42.0 - cur_lufs) / 20.0))).astype(np.float32)
    m_q, met_q = master_audio(quiet_42, sr, profile="pa_club", return_metrics=True)
    assert -10.5 <= met_q.post_lufs <= -9.5
    assert met_q.post_true_peak_dbtp <= -0.95
    assert met_q.sub_25hz_attenuation_db is not None and met_q.sub_25hz_attenuation_db >= 10.0
    assert -10.5 <= measure_lufs_2xn(m_q, sr) <= -9.5

    # 2. -12.25 LUFS ISP-burst input (sub-linear compression regime, negligible < 25 Hz energy)
    t4 = np.arange(sr * 4, dtype=np.float64) / float(sr)
    burst = 0.15 * np.sin(2.0 * np.pi * 100.0 * t4)
    for k in range(16):
        idx = k * (sr // 4)
        burst[idx : idx + 400] += 0.70 * np.sin(
            2.0 * np.pi * (sr / 4.0) * (np.arange(400, dtype=np.float64) / float(sr)) + math.pi / 4.0
        )
    burst_2xn = np.stack([burst, burst], axis=0).astype(np.float32)
    b_lufs = measure_lufs_2xn(burst_2xn, sr)
    burst_12 = (burst_2xn * np.float32(10.0 ** ((-12.25 - b_lufs) / 20.0))).astype(np.float32)

    m_b, met_b = master_audio(burst_12, sr, profile="pa_club", return_metrics=True)
    assert -10.5 <= met_b.post_lufs <= -9.5
    assert met_b.post_true_peak_dbtp <= -0.95
    assert met_b.sub_25hz_attenuation_db == 0.0
    assert measure_true_peak_2xn_dbtp(m_b, oversample=4) <= -0.95


@pytest.mark.slow
def test_streaming_over_20min_true_peak_and_master_and_export(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    proj_name = "long_20m_set"
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()

    mix_wav = paths.exports_dir / "mix_unmastered_f32.wav"
    t_1s = np.arange(sr, dtype=np.float64) / float(sr)
    tone_1s = (0.10 * np.sin(2.0 * np.pi * 200.0 * t_1s)).astype(np.float32)
    tone_nx2 = np.stack([tone_1s, tone_1s], axis=1)

    try:
        # 20m05s WAV with a 0.98 impulse at 44100 * 60 + 10 (just inside chunk 1 edge)
        with sf.SoundFile(str(mix_wav), mode="w", samplerate=sr, channels=2, subtype="FLOAT") as fh:
            for sec in range(60 * 20 + 5):
                blk = tone_nx2.copy()
                if sec == 60:
                    blk[10, :] = 0.98
                fh.write(blk)

        # 1. Verify _measure_wav_lufs_and_tp_streaming catches chunk-seam impulse
        _, raw_tp = _measure_wav_lufs_and_tp_streaming(mix_wav)
        assert raw_tp >= -0.3

        # 2. Verify full streaming master_and_export (WAV + FLAC + A/B) and cleanup
        manifest = master_and_export(
            project=proj_name,
            profile="pa_club",
            mp3=False,
            ab=True,
            settings=settings,
        )
        assert -10.5 <= manifest.integrated_lufs <= -9.5
        assert manifest.true_peak_dbtp <= -0.95
        assert Path(manifest.pa_wav_path).is_file()
        assert Path(manifest.archive_flac_path).is_file()
        assert list(paths.exports_dir.glob(".mastered_tmp_*")) == []

        assert manifest.ab_pre_master_path is not None and manifest.ab_post_master_path is not None
        for ab_p in (Path(manifest.ab_pre_master_path), Path(manifest.ab_post_master_path)):
            ab_buf, _ = sf.read(str(ab_p), dtype="float32", always_2d=True)
            assert -12.3 <= measure_lufs_2xn(ab_buf.T, sr) <= -11.7
            assert measure_true_peak_2xn_dbtp(ab_buf.T, oversample=4) <= -0.95
    finally:
        for p in paths.exports_dir.glob("*"):
            p.unlink(missing_ok=True)


@pytest.mark.slow
def test_m4_mix_timeline_cue_parity_priority2_priority3_and_sanitization(tmp_path: Path) -> None:
    from dijay.mixer.engine import render_full_mix
    from tests.e2e import synth_audio
    from tests.e2e.test_tier1_mixer_master_api import create_models_compliant_project, make_transition

    pdir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=132.0, bars=24, camelot="8A", seed=301),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=24, camelot="9A", seed=302),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=140.0, bars=24, camelot="10A", seed=303),
    ]
    transitions = [
        make_transition(
            0, "t0", "t1", "bass_swap",
            cue_out_bar=15, cue_in_bar=3, transition_bars=4,
            target_bpm=136.0, bpm_a=132.0, bpm_b=136.0,
        ),
        make_transition(
            1, "t1", "t2", "drop_cut",
            cue_out_bar=16, cue_in_bar=2, transition_bars=4,
            target_bpm=140.0, bpm_a=136.0, bpm_b=140.0,
        ),
    ]
    create_models_compliant_project(pdir, "m4_m5_parity", specs, transitions=transitions)
    settings = DijaySettings(projects_dir=pdir)
    full_res = render_full_mix("m4_m5_parity", settings=settings)

    manifest = master_and_export("m4_m5_parity", profile="pa_club", ab=False, settings=settings)
    cue_entries = parse_cue_file(manifest.cue_path)
    assert len(cue_entries) == len(full_res.timeline) == 3
    for m4_trk, cue_trk in zip(full_res.timeline, cue_entries):
        assert abs(cue_trk["start_sec"] - m4_trk["entry_sec"]) < 0.02

    # Check Camelot enrichment from harmony.json into tracklist.txt
    tl_text = Path(manifest.tracklist_path).read_text(encoding="utf-8")
    assert "8A" in tl_text and "9A" in tl_text and "10A" in tl_text

    # Delete mix_timeline.json -> Priority 3 fallback must also closely match M4 entry_sec
    full_res.timeline_json.unlink()
    paths = settings.get_project_paths("m4_m5_parity")
    state = load_project(paths.project_json)
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    p3_timings = resolve_track_timings(paths, state, plan, full_res.duration_sec)
    for m4_trk, p3_trk in zip(full_res.timeline, p3_timings):
        assert abs(p3_trk.start_sec - m4_trk["entry_sec"]) < 0.05
        assert p3_trk.camelot is not None

    # Sanitization of \r and \n in build_tracklist_text
    sanitized_tl = build_tracklist_text(
        [ExportTrackTiming("t0", "Line1\r\nLine2\nLine3", 0.0, bpm=136.0, camelot="8A")]
    )
    assert sanitized_tl.count("\n") == 1
    assert "\r" not in sanitized_tl
    assert "Line1  Line2 Line3" in sanitized_tl or "Line1 Line2 Line3" in sanitized_tl


def test_master_and_export_with_48khz_mono_reference_and_relative_plan_path(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    proj_name = "ref_48k_mono"
    paths = settings.get_project_paths(proj_name)
    paths.ensure_dirs()

    mix = _synth_vinahouse_mix(duration_sec=5.0, include_20hz_rumble=True, target_amp=0.18)
    sf.write(str(paths.exports_dir / "mix_unmastered_f32.wav"), mix.T, sr, subtype="FLOAT")

    # 48 kHz mono reference stored inside project root and referenced relatively in MixPlan
    ref_sr = 48000
    t_ref = np.arange(ref_sr * 3, dtype=np.float64) / float(ref_sr)
    ref_mono = (
        0.30 * np.sin(2.0 * np.pi * 55.0 * t_ref)
        + 0.22 * np.sin(2.0 * np.pi * 800.0 * t_ref)
        + 0.20 * np.sin(2.0 * np.pi * 10000.0 * t_ref)
    ).astype(np.float32)
    ref_rel = "ref_48k_mono.wav"
    sf.write(str(paths.root / ref_rel), ref_mono[:, None], ref_sr, subtype="PCM_24")

    atomic_write_json(
        paths.mix_plan_json,
        MixPlan(
            project_name=proj_name,
            mastering_profile=MasteringProfile.PA_CLUB,
            reference_track_path=ref_rel,
        ),
    )
    save_project(
        paths.project_json,
        ProjectState(project_name=proj_name, mix_plan_path=str(paths.mix_plan_json)),
    )

    manifest = master_and_export(project=proj_name, ab=False, settings=settings)
    assert -10.5 <= manifest.integrated_lufs <= -9.5
    assert manifest.true_peak_dbtp <= -0.95


def test_tpdf_dither_noise_floor_and_decorrelation(tmp_path: Path) -> None:
    sr = SAMPLE_RATE
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)

    # 1. -70 dBFS 1 kHz sine: verify quantization noise floor & L/R decorrelation
    amp = 10.0 ** (-70.0 / 20.0)
    sine = (amp * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    buf = np.stack([sine, sine], axis=0)
    wav_sine = tmp_path / "tpdf_sine.wav"
    write_wav_pcm16_tpdf(wav_sine, buf, sample_rate=sr, seed=42)

    q_data, _ = sf.read(str(wav_sine), dtype="float32", always_2d=True)
    err = q_data.T.astype(np.float64) - buf.astype(np.float64)
    err_rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(err * err))))
    assert -100.0 <= err_rms_db <= -93.0
    corr = float(np.corrcoef(err[0], err[1])[0, 1])
    assert abs(corr) < 0.05

    # 2. Pure silence: verify {-1, 0, +1} LSB triangular histogram and ~0 DC bias
    sil = np.zeros((2, sr), dtype=np.float32)
    wav_sil = tmp_path / "tpdf_sil.wav"
    write_wav_pcm16_tpdf(wav_sil, sil, sample_rate=sr, seed=7)
    sil_i16, _ = sf.read(str(wav_sil), dtype="int16", always_2d=True)
    vals = set(np.unique(sil_i16).tolist())
    assert vals.issubset({-1, 0, 1})
    assert abs(float(np.mean(sil_i16))) < 0.02
