"""Deterministic E1 infrastructure & synthetic audio smoke tests.

Must pass cleanly both before and after M1–M6 exist, and both with and without
numpy/scipy/soundfile installed in the Python 3.11 test runner.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest  # noqa: E402
from tests.e2e import synth_audio  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


def test_pytest_markers_registered(pytestconfig: pytest.Config) -> None:
    marker_defs = "\n".join(pytestconfig.getini("markers"))
    for name in ("e2e", "tier1", "tier2", "tier3", "tier4", "network"):
        assert f"{name}:" in marker_defs or name in marker_defs


def test_isolated_projects_dir_and_env(
    tmp_path: Path,
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    assert dijay_projects_dir.is_dir()
    assert dijay_projects_dir.is_relative_to(tmp_path)
    assert not dijay_projects_dir.is_relative_to(repo_root / "projects")
    assert dijay_env["DIJAY_PROJECTS_DIR"] == str(dijay_projects_dir)
    assert dijay_env["DIJAY_OPEN_BROWSER"] == "0"
    if os.environ.get("DIJAY_ALLOW_VAST_ENV") != "1":
        assert not any(k.startswith("DIJAY_VAST_") for k in dijay_env)


def test_wav_f32_and_i16_headers(tmp_path: Path) -> None:
    n_frames = synth_audio.SAMPLE_RATE  # 1 second
    # Build deterministic 1 kHz stereo sine without requiring numpy
    if synth_audio.has_numpy():
        import numpy as np

        t = np.arange(n_frames, dtype=np.float64) / synth_audio.SAMPLE_RATE
        sig = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        buf = np.vstack([sig, -sig])
    else:
        from array import array

        w = 2.0 * math.pi * 1000.0 / synth_audio.SAMPLE_RATE
        left = array("f", (0.5 * math.sin(w * i) for i in range(n_frames)))
        right = array("f", (-v for v in left))
        buf = [left, right]

    f32_path = synth_audio.write_wav_f32(tmp_path / "tone_f32.wav", buf)
    i16_path = synth_audio.write_wav_i16(tmp_path / "tone_i16.wav", buf)

    f32_info = synth_audio.inspect_wav_header(f32_path)
    assert f32_info.audio_format == 3
    assert f32_info.channels == 2
    assert f32_info.sample_rate == 44100
    assert f32_info.bits_per_sample == 32
    assert f32_info.num_frames == n_frames
    assert f32_info.data_bytes == n_frames * 8

    i16_info = synth_audio.inspect_wav_header(i16_path)
    assert i16_info.audio_format == 1
    assert i16_info.channels == 2
    assert i16_info.sample_rate == 44100
    assert i16_info.bits_per_sample == 16
    assert i16_info.num_frames == n_frames
    assert i16_info.data_bytes == n_frames * 4

    rt_f32, sr_f32 = synth_audio.read_wav_f32(f32_path)
    assert sr_f32 == 44100
    assert synth_audio.buffer_num_frames(rt_f32) == n_frames
    max_err_f32 = max(abs(float(rt_f32[0][i]) - float(buf[0][i])) for i in range(0, n_frames, 97))
    assert max_err_f32 < 1e-6

    rt_i16, sr_i16 = synth_audio.read_wav_f32(i16_path)
    assert sr_i16 == 44100
    max_err_i16 = max(abs(float(rt_i16[0][i]) - float(buf[0][i])) for i in range(0, n_frames, 97))
    assert max_err_i16 < 1e-4

    if synth_audio.has_ffmpeg():
        probe = synth_audio.ffprobe_json(f32_path)
        astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        assert astream["codec_name"] == "pcm_f32le"
        assert int(astream["sample_rate"]) == 44100
        assert int(astream["channels"]) == 2


@pytest.mark.parametrize("bpm", [128.0, 134.0, 138.0, 95.0, 69.0])
def test_vinahouse_beatgrid_and_stem_parity(bpm: float) -> None:
    spec = synth_audio.SyntheticTrackSpec(track_id=f"t_{int(bpm)}", bpm=bpm, bars=8, seed=7)
    res = synth_audio.generate_synthetic_track(spec)

    if bpm <= 80.0:
        assert res.effective_bpm == pytest.approx(bpm * 2.0)
    else:
        assert res.effective_bpm == pytest.approx(bpm)

    assert len(res.downbeat_samples) == 8
    bar_dur = 4.0 * 60.0 / res.effective_bpm
    for bar_idx, db_time in enumerate(res.downbeat_times_sec):
        assert db_time == pytest.approx(bar_idx * bar_dur, abs=1.0 / synth_audio.SAMPLE_RATE)

    offsets_ms = synth_audio.detect_impulse_peaks_ms(res.mix, res.beat_times_sec)
    assert len(offsets_ms) == len(res.beat_times_sec)
    assert max(abs(o) for o in offsets_ms) < 1.0

    expected_n = res.num_samples
    assert synth_audio.buffer_num_frames(res.mix) == expected_n
    assert set(res.stems.keys()) == {"drums", "bass", "vocals", "other"}
    for stem_buf in res.stems.values():
        assert synth_audio.buffer_num_frames(stem_buf) == expected_n

    # Exact sample-level sum parity: mix == drums + bass + vocals + other
    d, b, v, o = res.stems["drums"], res.stems["bass"], res.stems["vocals"], res.stems["other"]
    max_diff = 0.0
    step = 1 if expected_n < 100000 else 17
    for ch in (0, 1):
        for i in range(0, expected_n, step):
            summed = float(d[ch][i]) + float(b[ch][i]) + float(v[ch][i]) + float(o[ch][i])
            diff = abs(float(res.mix[ch][i]) - summed)
            if diff > max_diff:
                max_diff = diff
    assert max_diff < 1e-5


def test_spectral_energy_tiers_lossless_vs_lossy() -> None:
    lossless = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="ll", bpm=136.0, bars=4, high_freq_mode="lossless")
    )
    high320 = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="h320", bpm=136.0, bars=4, high_freq_mode="high_320")
    )
    lossy = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="lossy", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited")
    )

    def _drop_bounds(res: synth_audio.SyntheticTrackResult) -> tuple[float, float]:
        seg = next(s for s in res.segments if s["label"] == "drop")
        return float(seg["start"]), float(seg["end"])

    ll_s, ll_e = _drop_bounds(lossless)
    h_s, h_e = _drop_bounds(high320)
    lo_s, lo_e = _drop_bounds(lossy)

    ll_roll = synth_audio.spectral_rolloff_hz(lossless.mix, 0.995, start_sec=ll_s, end_sec=ll_e)
    ll_hf_ratio = synth_audio.band_energy_ratio(lossless.mix, 19000.0, 22050.0, start_sec=ll_s, end_sec=ll_e)
    assert ll_roll >= 20500.0
    assert ll_hf_ratio > 1e-4

    h_roll = synth_audio.spectral_rolloff_hz(high320.mix, 0.995, start_sec=h_s, end_sec=h_e)
    assert 19000.0 <= h_roll < 20000.0

    lo_roll = synth_audio.spectral_rolloff_hz(lossy.mix, 0.995, start_sec=lo_s, end_sec=lo_e)
    lo_hf_ratio = synth_audio.band_energy_ratio(lossy.mix, 16500.0, 22050.0, start_sec=lo_s, end_sec=lo_e)
    assert lo_roll < 16000.0
    assert lo_hf_ratio < 1e-6


def test_subbass_and_vocal_phrase_separation() -> None:
    res = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="sep", bpm=136.0, bars=16, camelot="8A")
    )
    bar_dur = 4.0 * 60.0 / res.effective_bpm
    drop_seg = next(s for s in res.segments if s["label"] == "drop")
    intro_seg = next(s for s in res.segments if s["label"] == "intro")
    outro_seg = next(s for s in res.segments if s["label"] == "outro")

    # Bass stem: >90% energy in [35, 120] Hz during drop, silent in intro & outro
    bass_drop_ratio = synth_audio.band_energy_ratio(
        res.stems["bass"], 35.0, 120.0, start_sec=drop_seg["start"] + 0.05, end_sec=drop_seg["end"] - 0.05
    )
    assert bass_drop_ratio > 0.90
    _, bass_intro_rms = synth_audio.measure_peak_rms_dbfs(
        res.stems["bass"], start_sec=intro_seg["start"], end_sec=intro_seg["end"]
    )
    _, bass_outro_rms = synth_audio.measure_peak_rms_dbfs(
        res.stems["bass"], start_sec=outro_seg["start"], end_sec=outro_seg["end"]
    )
    assert math.isinf(bass_intro_rms) and bass_intro_rms < 0
    assert math.isinf(bass_outro_rms) and bass_outro_rms < 0

    # Vocals stem: >90% energy in [300, 3000] Hz in active bars, exact 0.0 in quiet bars
    act_bar = res.vocal_active_bars[0]
    vocal_act_ratio = synth_audio.band_energy_ratio(
        res.stems["vocals"],
        300.0,
        3000.0,
        start_sec=act_bar * bar_dur + 0.02,
        end_sec=(act_bar + 1) * bar_dur - 0.2,
    )
    assert vocal_act_ratio > 0.90

    for qb in res.vocal_quiet_bars:
        peak_db, rms_db = synth_audio.measure_peak_rms_dbfs(
            res.stems["vocals"], start_sec=qb * bar_dur, end_sec=(qb + 1) * bar_dur
        )
        assert math.isinf(peak_db) and peak_db < 0
        assert math.isinf(rms_db) and rms_db < 0


def test_pathological_fixtures(tmp_path: Path) -> None:
    # 1. +3.5 dBTP hot clipped float32 WAV
    hot_path = synth_audio.generate_hot_clipped_f32(tmp_path / "hot.wav", true_peak_dbtp=3.5)
    hot_buf, _ = synth_audio.read_wav_f32(hot_path)
    peak_amp = max(abs(float(hot_buf[0][i])) for i in range(synth_audio.buffer_num_frames(hot_buf)))
    assert peak_amp == pytest.approx(10.0 ** (3.5 / 20.0), abs=0.02)
    if synth_audio.has_ffmpeg():
        _, tp_db = e2e_conftest.measure_lufs_dbtp(hot_path)
        assert tp_db >= 3.3

    # 2. Hard-clipped flat-top (>= 16 consecutive identical ±1.0 samples)
    flat_path = synth_audio.generate_hard_clipped_flat_top(tmp_path / "flattop.wav", consecutive_samples=16)
    flat_buf, _ = synth_audio.read_wav_f32(flat_path)
    run_len = 0
    max_run = 0
    prev_val: float | None = None
    for i in range(synth_audio.buffer_num_frames(flat_buf)):
        v = float(flat_buf[0][i])
        if abs(v) >= 0.9999 and prev_val is not None and abs(v - prev_val) < 1e-6:
            run_len += 1
            if run_len > max_run:
                max_run = run_len
        else:
            run_len = 1
        prev_val = v
    assert max_run >= 16

    # 3. 0-byte empty file
    empty_path = synth_audio.generate_empty_file(tmp_path / "empty.wav")
    assert empty_path.stat().st_size == 0
    with pytest.raises(ValueError):
        synth_audio.inspect_wav_header(empty_path)

    # 4. Corrupt header files
    for mode in ("truncated_riff", "garbage"):
        bad_path = synth_audio.generate_corrupt_header_file(tmp_path / f"corrupt_{mode}.wav", mode=mode)
        assert bad_path.stat().st_size > 0
        with pytest.raises(ValueError):
            synth_audio.inspect_wav_header(bad_path)

    # 5. Pure silence track
    sil_path = synth_audio.generate_silence_track(tmp_path / "silence.wav", duration_sec=2.0)
    sil_buf, _ = synth_audio.read_wav_f32(sil_path)
    pk_db, rms_db = synth_audio.measure_peak_rms_dbfs(sil_buf)
    assert math.isinf(pk_db) and pk_db < 0
    assert math.isinf(rms_db) and rms_db < 0


def test_synthetic_project_and_json_builders(dijay_projects_dir: Path) -> None:
    proj = synth_audio.create_synthetic_project(
        dijay_projects_dir,
        project_name="smoke_set",
        include_outlier=True,
    )
    p_dir: Path = proj["project_dir"]
    assert (p_dir / "project.json").is_file()
    assert (p_dir / "mix_plan.json").is_file()
    for sub in ("raw", "decoded", "cache", "previews", "exports"):
        assert (p_dir / sub).is_dir()

    project_state = json.loads((p_dir / "project.json").read_text(encoding="utf-8"))
    assert len(project_state["tracks"]) == 4
    for t_entry in project_state["tracks"]:
        sha = t_entry["sha256"]
        c_dir = p_dir / "cache" / sha
        assert (c_dir / "audit.json").is_file()
        for stem in ("drums", "bass", "vocals", "other"):
            assert (c_dir / "stems" / f"{stem}.wav").is_file()
        for a_file in ("structure.json", "harmony.json", "vocal_map.json", "lyrics.json", "dossier.json"):
            assert (c_dir / "analysis" / a_file).is_file()

    mix_plan = json.loads((p_dir / "mix_plan.json").read_text(encoding="utf-8"))
    assert mix_plan["mode"] == "peak_party"
    assert len(mix_plan["track_order"]) == 3
    assert len(mix_plan["transitions"]) == 2
    assert any(ex["track_id"] == "track_outlier_95" for ex in mix_plan["excluded_tracks"])

    for tr in mix_plan["transitions"]:
        assert tr["base_transition"] in synth_audio.BASE_TRANSITIONS
        assert 0 <= len(tr["fx_overlays"]) <= 2
        assert all(fx in synth_audio.FX_OVERLAYS for fx in tr["fx_overlays"])
        assert abs(tr["stretch_pct_a"]) <= 6.0
        assert abs(tr["stretch_pct_b"]) <= 6.0


def test_optional_ffmpeg_containers(tmp_path: Path) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    out = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="container_src", bpm=134.0, bars=4),
        write_stems=False,
    )
    src_wav: Path = out["track_path"]

    targets = [
        ("flac", tmp_path / "out.flac", "flac"),
        ("webm", tmp_path / "out.webm", "opus"),
        ("mp3", tmp_path / "out.mp3", "mp3"),
    ]
    for codec_arg, dst_path, expected_codec in targets:
        synth_audio.transcode_with_ffmpeg(src_wav, dst_path, codec=codec_arg)
        assert dst_path.is_file() and dst_path.stat().st_size > 0
        probe = synth_audio.ffprobe_json(dst_path)
        astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        assert astream["codec_name"] == expected_codec


def test_harness_helpers_graceful_behavior(dijay_env: dict[str, str]) -> None:
    port = e2e_conftest.find_free_port()
    assert isinstance(port, int) and port > 1024

    cmd = e2e_conftest.find_dijay_cmd()
    assert cmd is None or (isinstance(cmd, list) and len(cmd) >= 1)

    if cmd is None:
        with pytest.raises(FileNotFoundError):
            e2e_conftest.run_dijay_cli(["--help"], dijay_env, timeout=10.0)
    else:
        proc = e2e_conftest.run_dijay_cli(["--help"], dijay_env, timeout=15.0)
        assert isinstance(proc, subprocess.CompletedProcess)

    mcp_params = e2e_conftest.mcp_stdio_params(dijay_env)
    assert isinstance(mcp_params["command"], str) and mcp_params["command"]
    assert isinstance(mcp_params["args"], list)
    assert mcp_params["env"]["DIJAY_PROJECTS_DIR"] == dijay_env["DIJAY_PROJECTS_DIR"]
