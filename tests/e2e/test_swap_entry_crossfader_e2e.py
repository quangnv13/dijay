"""Opaque-box Tier 1 E2E tests for R2 (Track B Entry at swap_sample) and R3 (Crossfader Curve/Speed).

Zero private `dijay.*` imports; exercises MCP (`dijay-mcp`), CLI (`dijay`),
FastAPI REST (`dijay serve`), preview/QC, full-mix render/export, and `/live`.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import signal as sp_signal

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest
from tests.e2e import synth_audio

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


# ---------------------------------------------------------------------------
# Local Opaque-Box Helpers (Audio, Fixtures, Harnesses)
# ---------------------------------------------------------------------------


@contextmanager
def _open_live_server(
    repo_root: Path,
    dijay_env: dict[str, str],
    startup_timeout: float = 15.0,
) -> Iterator[e2e_conftest.DijayLiveServer]:
    with e2e_conftest.DijayLiveServer(
        repo_root, dijay_env, startup_timeout=startup_timeout
    ) as srv:
        yield srv


def _write_minimal_png(path: Path, width: int = 32, height: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + (b"\x10\x20\x40\xff" * width) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)
    return path


def _add_tone_f32(
    buf: np.ndarray,
    sr: int,
    start_sample: int,
    end_sample: int,
    freq_hz: float,
    amp: float,
    fade_ms: float = 15.0,
) -> None:
    s = max(0, start_sample)
    e = min(buf.shape[1], end_sample)
    if e <= s:
        return
    n = e - s
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = amp * np.sin(2.0 * np.pi * freq_hz * t)
    fn = min(n // 2, max(1, round(fade_ms * sr / 1000.0)))
    if fn > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn, dtype=np.float64) / float(fn - 1)))
        tone[:fn] *= ramp
        tone[-fn:] *= ramp[::-1]
    tone_f32 = tone.astype(np.float32)
    buf[0, s:e] += tone_f32
    buf[1, s:e] += tone_f32


def _welch_band_db(
    audio_2xn: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    f_lo: float,
    f_hi: float,
    nperseg: int = 16384,
) -> float:
    n = audio_2xn.shape[1]
    s = max(0, min(n, round(start_sec * sr)))
    e = max(s, min(n, round(end_sec * sr)))
    if e - s < 64:
        return -240.0
    mono = 0.5 * (audio_2xn[0, s:e].astype(np.float64) + audio_2xn[1, s:e].astype(np.float64))
    seg_len = min(nperseg, len(mono))
    freqs, psd = sp_signal.welch(mono, fs=sr, nperseg=seg_len, window="hann")
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return -240.0
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    pwr = float(np.sum(psd[mask]) * df)
    return 10.0 * math.log10(pwr) if pwr > 1e-24 else -240.0


def _measure_band_rise_width_sec(
    audio_2xn: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    f_lo: float,
    f_hi: float,
    *,
    win_ms: float = 10.0,
    hop_ms: float = 2.0,
) -> float:
    """Measure 10% -> 90% RMS rise duration (seconds) for an isolated frequency band."""
    n = audio_2xn.shape[1]
    s_idx = max(0, min(n, round(t_start * sr)))
    e_idx = max(s_idx + 1, min(n, round(t_end * sr)))
    pad = round(0.25 * sr)
    p_s = max(0, s_idx - pad)
    p_e = min(n, e_idx + pad)

    mono_ctx = 0.5 * (
        audio_2xn[0, p_s:p_e].astype(np.float64) + audio_2xn[1, p_s:p_e].astype(np.float64)
    )
    sos = sp_signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
    filtered_ctx = sp_signal.sosfiltfilt(sos, mono_ctx)
    seg = filtered_ctx[s_idx - p_s : e_idx - p_s]

    win_n = max(16, round(win_ms * sr / 1000.0))
    hop_n = max(4, round(hop_ms * sr / 1000.0))
    if len(seg) <= win_n:
        return 0.0

    sq = seg * seg
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(seg) - win_n + 1, hop_n)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win_n] - csum[starts]) / float(win_n)))

    head_count = max(1, len(rms) // 12)
    tail_count = max(1, len(rms) // 10)
    rms_min = float(np.percentile(rms[:head_count], 25))
    rms_max = float(np.percentile(rms[-tail_count:], 50))
    span = rms_max - rms_min
    assert span > 1e-4, f"Target band [{f_lo}, {f_hi}] Hz did not rise cleanly (span={span})"

    lo_thr = rms_min + 0.10 * span
    hi_thr = rms_min + 0.90 * span
    idx_10 = next((i for i, v in enumerate(rms) if v >= lo_thr), 0)
    idx_90 = next((i for i in range(idx_10, len(rms)) if v_at(rms, i) >= hi_thr), len(rms) - 1)
    return max(0.0, (idx_90 - idx_10) * hop_n / float(sr))


def v_at(arr: np.ndarray, idx: int) -> float:
    return float(arr[idx])


def _build_bar_labels(res: synth_audio.SyntheticTrackResult) -> list[str]:
    n_bars = len(res.downbeat_times_sec)
    labels = ["verse"] * n_bars
    for seg in res.segments:
        for b in range(int(seg["start_bar"]), min(n_bars, int(seg["end_bar"]))):
            labels[b] = str(seg["label"])
    return labels


def _create_intro_and_toned_project(
    projects_dir: Path,
    project_name: str,
    *,
    include_b_intro: bool = True,
    bpm: float = 136.0,
) -> dict[str, Any]:
    """Build a 2-track models-compliant project with spectrally isolated mid-high markers.

    Marker frequencies sit inside [12000, 17000] Hz where synthetic 8A/7A tracks have
    <-130 dB floor and >48 dB attenuation from QC's 1-6 kHz onset bandpass:
      - Track A (`ta`, 8A, bars 17..28): 12000 Hz
      - Track B (`tb`, 7A):
          * 0.00s pre-downbeat 4.0s intro (`[0, 4.0s)`): 13000 Hz (when `include_b_intro=True`)
          * Bar 1: 14000 Hz
          * Bars 5..8 (`cue_in_bar=5`): 17000 Hz
          * Bars 17..24 (`cue_in_bar=17` drop): 17000 Hz
    """
    p_dir = Path(projects_dir) / project_name
    for sub in ("raw", "decoded", "cache", "previews", "exports"):
        (p_dir / sub).mkdir(parents=True, exist_ok=True)

    now_iso = "2026-12-25T16:00:00Z"
    spec_a = synth_audio.SyntheticTrackSpec(track_id="ta", bpm=bpm, bars=32, camelot="8A", seed=801)
    spec_b = synth_audio.SyntheticTrackSpec(track_id="tb", bpm=bpm, bars=32, camelot="7A", seed=802)

    res_a = synth_audio.generate_synthetic_track(spec_a)
    res_b = synth_audio.generate_synthetic_track(spec_b)
    sr = res_a.sample_rate
    bar_dur = 4.0 * 60.0 / bpm
    bar_n = round(bar_dur * sr)

    # Track A isolated marker on bars 17..28 (0-based 16..28)
    _add_tone_f32(res_a.stems["other"], sr, 16 * bar_n, 28 * bar_n, 12000.0, 0.14)
    res_a.mix = (
        res_a.stems["drums"]
        + res_a.stems["bass"]
        + res_a.stems["vocals"]
        + res_a.stems["other"]
    ).astype(np.float32)

    # Track B body isolated markers (Bar 1 -> 14000 Hz, Bar 5..8 -> 17000 Hz, Drop 17..24 -> 17000 Hz)
    _add_tone_f32(res_b.stems["other"], sr, 0, bar_n, 14000.0, 0.16)
    _add_tone_f32(res_b.stems["other"], sr, 4 * bar_n, 8 * bar_n, 17000.0, 0.18)
    _add_tone_f32(res_b.stems["other"], sr, 16 * bar_n, 24 * bar_n, 17000.0, 0.18)

    intro_sec = 4.0 if include_b_intro else 0.0
    intro_n = round(intro_sec * sr)
    if intro_n > 0:
        shifted_stems: dict[str, np.ndarray] = {}
        for sname, sbuf in res_b.stems.items():
            padded = np.zeros((2, intro_n + sbuf.shape[1]), dtype=np.float32)
            padded[:, intro_n:] = sbuf
            shifted_stems[sname] = padded
        _add_tone_f32(shifted_stems["other"], sr, 0, intro_n, 13000.0, 0.18)
        res_b.stems = shifted_stems
        res_b.num_samples = intro_n + res_b.num_samples
        res_b.duration_sec = res_b.num_samples / float(sr)
        res_b.beat_samples = [intro_n + s for s in res_b.beat_samples]
        res_b.beat_times_sec = [intro_sec + t for t in res_b.beat_times_sec]
        res_b.downbeat_samples = [intro_n + s for s in res_b.downbeat_samples]
        res_b.downbeat_times_sec = [intro_sec + t for t in res_b.downbeat_times_sec]
        res_b.segments = [
            {
                **seg,
                "start": round(intro_sec + float(seg["start"]), 6),
                "end": round(intro_sec + float(seg["end"]), 6),
            }
            for seg in res_b.segments
        ]
    res_b.mix = (
        res_b.stems["drums"]
        + res_b.stems["bass"]
        + res_b.stems["vocals"]
        + res_b.stems["other"]
    ).astype(np.float32)

    vi_words = ("lên", "bay", "đêm", "nay", "quẩy", "hết", "mình", "nhé")
    raw_meta_dict: dict[str, dict[str, Any]] = {}
    tracks_dict: dict[str, dict[str, Any]] = {}
    results_by_id = {"ta": res_a, "tb": res_b}

    for spec, res, shift_sec in ((spec_a, res_a, 0.0), (spec_b, res_b, intro_sec)):
        raw_rel = f"raw/{spec.track_id}.wav"
        dec_rel = f"decoded/{spec.track_id}.wav"
        raw_path = p_dir / raw_rel
        dec_path = p_dir / dec_rel
        synth_audio.write_wav_f32(raw_path, res.mix, sample_rate=sr)
        synth_audio.write_wav_f32(dec_path, res.mix, sample_rate=sr)
        sha = synth_audio.sha256_file(raw_path)

        meta = {
            "track_id": spec.track_id,
            "source_url_or_path": f"https://example.invalid/track/{spec.track_id}",
            "source_type": "youtube",
            "extractor": "youtube",
            "format_id": "251",
            "acodec": "pcm_f32le",
            "abr_kbps": 1411.0,
            "asr_hz": sr,
            "original_ext": "wav",
            "title": f"Synth {spec.track_id}",
            "uploader": "SyntheticDJ",
            "duration_sec": round(res.duration_sec, 4),
            "sha256": sha,
            "raw_path": raw_rel,
            "detected_external_download_links": [],
            "ingested_at": now_iso,
        }
        raw_meta_dict[spec.track_id] = meta

        cache_dir = p_dir / "cache" / sha
        stems_dir = cache_dir / "stems"
        analysis_dir = cache_dir / "analysis"
        stems_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        spec_png_rel = f"cache/{sha}/spectrogram.png"
        _write_minimal_png(p_dir / spec_png_rel)
        for sname, sbuf in res.stems.items():
            synth_audio.write_wav_f32(stems_dir / f"{sname}.wav", sbuf, sample_rate=sr)

        audit = {
            "track_id": spec.track_id,
            "sha256": sha,
            "source_type": "youtube",
            "source_tier": "lossless_verified",
            "needs_apollo": False,
            "force_apollo": False,
            "codec": "pcm_f32le",
            "container_ext": "wav",
            "format_id": "251",
            "sample_rate_hz": sr,
            "channels": 2,
            "bit_depth": 32,
            "bitrate_kbps": 2822.4,
            "duration_sec": round(res.duration_sec, 4),
            "spectral_cutoff_hz": 21100.0,
            "integrated_lufs": -10.5,
            "lra_lu": 4.5,
            "true_peak_dbtp": -4.0,
            "hard_clip_ratio": 0.0,
            "hard_clip_events": 0,
            "hard_clip_samples": 0,
            "warning_clipping": False,
            "warning_fake_lossless": False,
            "warning_fake_320": False,
            "warnings": [],
            "headroom_gain_db": -1.0,
            "decoded_true_peak_dbtp": -4.0,
            "decoded_sample_rate_hz": sr,
            "decoded_subtype": "FLOAT",
            "raw_path": raw_rel,
            "decoded_path": dec_rel,
            "spectrogram_path": spec_png_rel,
            "audited_at": now_iso,
        }
        (cache_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

        key_name, scale, _ = synth_audio.CAMELOT_TO_KEY.get(spec.camelot, ("A", "minor", 55.0))
        musical_key = f"{key_name} {scale}"
        bar_labels = _build_bar_labels(res)
        beat_dur = 60.0 / bpm
        active_set = set(res.vocal_active_bars)

        segments_models = []
        for seg in res.segments:
            lbl = str(seg["label"])
            segments_models.append(
                {
                    "label": lbl,
                    "start_sec": float(seg["start"]),
                    "end_sec": float(seg["end"]),
                    "start_bar": int(seg["start_bar"]) + 1,
                    "end_bar": max(int(seg["start_bar"]) + 1, int(seg["end_bar"])),
                    "kick_bass_energy": 0.9 if lbl == "drop" else (0.75 if lbl == "chorus" else 0.35),
                    "vocal_density": 0.9 if lbl in ("verse", "chorus") else 0.0,
                }
            )

        bars_models = []
        for b_idx in range(len(bar_labels)):
            lbl = bar_labels[b_idx]
            is_act = b_idx in active_set
            bars_models.append(
                {
                    "bar": b_idx + 1,
                    "start_sec": round(shift_sec + b_idx * bar_dur, 6),
                    "end_sec": round(min(res.duration_sec, shift_sec + (b_idx + 1) * bar_dur), 6),
                    "drums_bass_rms_db": -8.0 if lbl in ("drop", "chorus") else -18.0,
                    "vocal_rms_db": -12.0 if is_act else -80.0,
                    "is_vocal_active": is_act,
                    "segment_label": lbl,
                }
            )

        words_models = []
        w_idx = 0
        for b_idx in res.vocal_active_bars:
            for beat_in_bar in range(1, 5):
                t0 = shift_sec + b_idx * bar_dur + (beat_in_bar - 1) * beat_dur
                t1 = min(res.duration_sec, t0 + beat_dur * 0.65)
                words_models.append(
                    {
                        "word": vi_words[w_idx % len(vi_words)],
                        "start_sec": round(t0, 4),
                        "end_sec": round(t1, 4),
                        "bar": b_idx + 1,
                        "beat": beat_in_bar,
                        "confidence": 0.96,
                    }
                )
                w_idx += 1

        vocal_beat_rms_db = [
            -12.0 if (b_idx // 4) in active_set else -80.0
            for b_idx in range(len(bar_labels) * 4)
        ]

        structure_data = {
            "track_id": spec.track_id,
            "sha256": sha,
            "raw_bpm": float(spec.bpm),
            "bpm": float(res.effective_bpm),
            "bpm_normalized_factor": 1.0,
            "beats": [round(t, 6) for t in res.beat_times_sec],
            "downbeats": [round(t, 6) for t in res.downbeat_times_sec],
            "segments": segments_models,
            "musical_key": musical_key,
            "camelot": spec.camelot,
            "key_strength": 0.9,
            "energy_avg_db": -12.5,
            "energy_peak_db": -7.5,
            "bars": bars_models,
            "vocal_beat_rms_db": vocal_beat_rms_db,
            "words": words_models,
            "apollo_applied": False,
            "stem_preset": "pro_hybrid",
            "stems_dir": str(stems_dir),
            "analyzed_at": now_iso,
        }
        (analysis_dir / "structure.json").write_text(
            json.dumps(structure_data, indent=2), encoding="utf-8"
        )
        (analysis_dir / "harmony.json").write_text(
            json.dumps(
                {
                    "track_id": spec.track_id,
                    "musical_key": musical_key,
                    "camelot": spec.camelot,
                    "key_strength": 0.9,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (analysis_dir / "vocal_map.json").write_text(
            json.dumps(
                {
                    "track_id": spec.track_id,
                    "vocal_beat_rms_db": vocal_beat_rms_db,
                    "vocal_active_bars": [b + 1 for b in res.vocal_active_bars],
                    "vocal_quiet_bars": [b + 1 for b in res.vocal_quiet_bars],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (analysis_dir / "lyrics.json").write_text(
            json.dumps(
                {"track_id": spec.track_id, "language": "vi", "words": words_models},
                indent=2,
            ),
            encoding="utf-8",
        )

        entry_cues = [
            {
                "bar": b + 1,
                "time_sec": round(res.downbeat_times_sec[b], 6),
                "segment_label": bar_labels[b],
                "vocal_active": b in active_set,
                "trailing_words": [],
                "score": 0.92,
                "reason": "vocal-quiet downbeat",
            }
            for b in sorted({0, 4, 16, *res.vocal_quiet_bars})
            if b < len(res.downbeat_times_sec)
        ]
        exit_cues = [
            {
                "bar": b + 1,
                "time_sec": round(res.downbeat_times_sec[b], 6),
                "segment_label": bar_labels[b],
                "vocal_active": b in active_set,
                "trailing_words": [],
                "score": 0.92,
                "reason": "clean exit downbeat",
            }
            for b in reversed(res.vocal_quiet_bars)
            if b < len(res.downbeat_times_sec)
        ]
        dossier = {
            "track_id": spec.track_id,
            "title": meta["title"],
            "duration_sec": round(res.duration_sec, 4),
            "bpm": float(res.effective_bpm),
            "raw_bpm": float(spec.bpm),
            "camelot": spec.camelot,
            "musical_key": musical_key,
            "key_strength": 0.9,
            "source_tier": "lossless_verified",
            "energy_avg_db": -12.5,
            "energy_peak_db": -7.5,
            "warnings": [],
            "segments": segments_models,
            "clean_entry_cues": entry_cues[:8],
            "clean_exit_cues": exit_cues[:8],
            "hook_words": words_models[:4],
            "vocal_summary": "Synthetic phrase structure",
        }
        (analysis_dir / "dossier.json").write_text(
            json.dumps(dossier, indent=2), encoding="utf-8"
        )

        tracks_dict[spec.track_id] = {
            "track_id": spec.track_id,
            "status": "analyzed",
            "meta": meta,
            "audit": audit,
            "analysis_sha256": sha,
            "excluded": False,
            "exclude_reason": None,
        }

    (p_dir / "raw" / "track_meta.json").write_text(
        json.dumps(raw_meta_dict, indent=2), encoding="utf-8"
    )
    project_state = {
        "schema_version": "1.0",
        "project_name": project_name,
        "created_at": now_iso,
        "updated_at": now_iso,
        "tracks": tracks_dict,
        "mix_plan_path": None,
        "last_export": None,
    }
    (p_dir / "project.json").write_text(json.dumps(project_state, indent=2), encoding="utf-8")
    return {"project_dir": p_dir, "results": results_by_id}


def _build_schema_args(tool_schema: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    return {k: v for k, v in candidates.items() if k in props}


# ---------------------------------------------------------------------------
# E2E Tests: R2, R3, and Legacy Backward Compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry_mode,cue_in_bar,expected_hz,unexpected_hzs",
    [
        ("start_zero_at_swap", 5, 13000.0, (14000.0, 17000.0)),
        ("cue_in_at_swap", 5, 17000.0, (13000.0, 14000.0)),
    ],
)
def test_e2e_r2_cue_in_at_swap_and_start_zero_at_swap_full_pipeline(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
    entry_mode: str,
    cue_in_bar: int,
    expected_hz: float,
    unexpected_hzs: tuple[float, float],
) -> None:
    """R2 opaque-box E2E: Track B stays silent pre-swap and starts at 0.00s or cue_in_bar at swap_sample."""
    proj_name = f"e2e_r2_{entry_mode}"
    created = _create_intro_and_toned_project(
        dijay_projects_dir, proj_name, include_b_intro=True, bpm=136.0
    )
    proj_dir: Path = created["project_dir"]

    with e2e_conftest.DijayMCPClient(
        e2e_conftest.mcp_stdio_params(dijay_env), timeout=120.0
    ) as client:
        t_set = client.require_tool("dijay_set_mix_plan")
        t_upd = client.require_tool("dijay_update_transition")
        t_prev = client.require_tool("dijay_render_preview")
        t_qc = client.require_tool("dijay_qc_transition")
        t_mast = client.require_tool("dijay_render_master")

        plan_payload = {
            "project_name": proj_name,
            "mode": "peak_party",
            "track_order": ["ta", "tb"],
            "transitions": [
                {
                    "index": 0,
                    "track_a_id": "ta",
                    "track_b_id": "tb",
                    "base_transition": "bass_swap",
                    "fx_overlays": [],
                    "cue_out_bar": 21,
                    "cue_in_bar": cue_in_bar,
                    "transition_bars": 4,
                    "target_bpm": 136.0,
                    "bpm_stretch_a_pct": 0.0,
                    "bpm_stretch_b_pct": 0.0,
                    "camelot_distance": 1,
                    "track_b_entry_mode": "transition_start",
                    "notes": "R2 E2E test",
                }
            ],
            "excluded_tracks": [],
            "mastering_profile": "pa_club",
        }
        r_set = client.call_tool(
            "dijay_set_mix_plan",
            _build_schema_args(t_set, {"project": proj_name, "plan": plan_payload, "mix_plan": plan_payload}),
        )
        assert not r_set.is_error, r_set.text

        r_upd = client.call_tool(
            "dijay_update_transition",
            _build_schema_args(
                t_upd,
                {
                    "project": proj_name,
                    "index": 0,
                    "track_b_entry_mode": entry_mode,
                    "cue_in_bar": cue_in_bar,
                },
            ),
        )
        assert not r_upd.is_error, r_upd.text
        assert r_upd.data["transition"]["track_b_entry_mode"] == entry_mode

        r_prev = client.call_tool(
            "dijay_render_preview",
            _build_schema_args(t_prev, {"project": proj_name, "index": 0, "run_qc": False}),
        )
        assert not r_prev.is_error, r_prev.text

        r_qc = client.call_tool(
            "dijay_qc_transition",
            _build_schema_args(t_qc, {"project": proj_name, "index": 0}),
        )
        assert not r_qc.is_error, r_qc.text
        qc = r_qc.data
        assert qc["passed"] is True, f"Auto-QC failed for {entry_mode}: {qc['issues']}"
        assert qc["issues"] == []
        assert qc["beat_offset_ms"] < 5.0
        assert qc["true_peak_dbtp"] <= 0.0
        assert qc["bass_swap_attenuation_db"] >= 30.0

        r_mast = client.call_tool(
            "dijay_render_master",
            _build_schema_args(t_mast, {"project": proj_name, "profile": "pa_club"}),
        )
        assert not r_mast.is_error, r_mast.text

    # Verify Preview WAV + Metadata + QC Plot
    prev_wav_path = proj_dir / "previews" / "noi_01_02.wav"
    prev_meta_path = proj_dir / "previews" / "noi_01_02.json"
    plot_path = proj_dir / "previews" / "noi_01_02_plot.png"
    assert prev_wav_path.is_file() and prev_meta_path.is_file() and plot_path.is_file()
    assert e2e_conftest.read_png_size(plot_path)[0] >= 400

    prev_meta = json.loads(prev_meta_path.read_text(encoding="utf-8"))
    assert prev_meta["track_b_entry_mode"] == entry_mode
    prev_buf, prev_sr, prev_sub = e2e_conftest.read_wav_f32(prev_wav_path)
    assert prev_sr == 44100 and prev_sub == "FLOAT"
    e2e_conftest.assert_no_nan_inf(prev_buf)

    p_start = float(prev_meta["transition_start_sec"])
    p_end = float(prev_meta["transition_end_sec"])
    p_swap = float(prev_meta["swap_sec"])

    # Pre-swap: Track B must be strictly silent (< -55 dB across all Track B marker bands)
    for hz in (expected_hz, *unexpected_hzs):
        pre_db = _welch_band_db(prev_buf, prev_sr, p_start + 0.1, p_swap - 0.1, hz - 60.0, hz + 60.0)
        assert pre_db < -55.0, f"{entry_mode} preview pre-swap {hz} Hz leaked: {pre_db:.2f} dB"

    # Post-swap: expected entry band must play strongly and dominate unexpected bands
    post_exp_db = _welch_band_db(
        prev_buf, prev_sr, p_swap + 0.05, min(p_swap + 1.5, p_end - 0.05), expected_hz - 60.0, expected_hz + 60.0
    )
    assert post_exp_db > -26.0, f"{entry_mode} preview post-swap {expected_hz} Hz too quiet: {post_exp_db:.2f} dB"
    for unexp_hz in unexpected_hzs:
        post_unexp_db = _welch_band_db(
            prev_buf, prev_sr, p_swap + 0.05, min(p_swap + 1.5, p_end - 0.05), unexp_hz - 60.0, unexp_hz + 60.0
        )
        assert post_exp_db - post_unexp_db >= 20.0, (
            f"{entry_mode} expected {expected_hz} Hz ({post_exp_db:.2f} dB) did not dominate "
            f"{unexp_hz} Hz ({post_unexp_db:.2f} dB)"
        )
    assert e2e_conftest.max_boundary_discontinuity(prev_buf, round(p_swap * prev_sr), window=64) < 0.35

    # Verify Full Unmastered Mix & Sample-Level Parity with Preview Transition Slice
    full_wav_path = proj_dir / "exports" / "mix_unmastered_f32.wav"
    timeline_path = proj_dir / "exports" / "mix_timeline.json"
    assert full_wav_path.is_file() and timeline_path.is_file()
    full_buf, full_sr, _ = e2e_conftest.read_wav_f32(full_wav_path)
    e2e_conftest.assert_no_nan_inf(full_buf)
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    tr_tl = timeline["transitions"][0]
    f_start = float(tr_tl["start_sec"])
    f_swap = float(tr_tl["swap_sec"])
    f_end = float(tr_tl["end_sec"])

    # Exact transition slice parity between preview and full mix (allowing +/-6 samples for 4-decimal JSON timestamp rounding)
    n_trans = min(
        round((p_end - p_start) * prev_sr),
        round((f_end - f_start) * full_sr),
    )
    p_s0 = round(p_start * prev_sr)
    f_s0 = round(f_start * full_sr)
    core_lo = 2048
    core_hi = n_trans - 2048
    assert core_hi > core_lo + 4096
    prev_core = prev_buf[:, p_s0 + core_lo : p_s0 + core_hi]
    best_diff = min(
        float(
            np.max(
                np.abs(
                    prev_core
                    - full_buf[:, f_s0 + shift + core_lo : f_s0 + shift + core_hi]
                )
            )
        )
        for shift in range(-6, 7)
        if f_s0 + shift + core_lo >= 0 and f_s0 + shift + core_hi <= full_buf.shape[1]
    )
    assert best_diff < 1e-4, f"{entry_mode} preview vs full-mix transition slice diff={best_diff}"

    for hz in (expected_hz, *unexpected_hzs):
        f_pre_db = _welch_band_db(full_buf, full_sr, f_start + 0.1, f_swap - 0.1, hz - 60.0, hz + 60.0)
        assert f_pre_db < -55.0, f"{entry_mode} full-mix pre-swap {hz} Hz leaked: {f_pre_db:.2f} dB"
    f_post_exp_db = _welch_band_db(
        full_buf, full_sr, f_swap + 0.05, min(f_swap + 1.5, f_end - 0.05), expected_hz - 60.0, expected_hz + 60.0
    )
    assert f_post_exp_db > -26.0
    assert e2e_conftest.max_boundary_discontinuity(full_buf, round(f_swap * full_sr), window=64) < 0.35

    # Verify REST API (`GET /live` and `PATCH /plan/transitions/0`)
    with _open_live_server(repo_root, dijay_env) as srv:
        live_resp = srv.request("GET", f"/api/projects/{proj_name}/live")
        assert live_resp.status_code == 200, live_resp.text
        live = live_resp.json()
        assert live["ready"] is True
        live_tr = live["transitions"][0]
        assert live_tr["track_b_entry_mode"] == entry_mode
        assert live_tr["cue_in_bar"] == cue_in_bar
        assert live_tr["swap_sec"] == pytest.approx(f_swap, abs=0.01)

        # Round-trip REST PATCH on transition 0
        patch_resp = srv.request(
            "PATCH",
            f"/api/projects/{proj_name}/plan/transitions/0",
            json_body={"track_b_entry_mode": entry_mode, "cue_in_bar": cue_in_bar},
        )
        assert patch_resp.status_code == 200, patch_resp.text
        assert patch_resp.json()["transition"]["track_b_entry_mode"] == entry_mode


def test_e2e_r3_crossfader_curves_and_speeds_audio_qc_and_live_sync(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    """R3 opaque-box E2E: slow vs slam vs instant crossfader curves produce distinct envelope widths & sync /live."""
    configs = [
        ("smooth_cosine", "slow"),
        ("fast_slam", "slam"),
        ("sharp_cut", "instant"),
    ]
    prev_widths: dict[str, float] = {}
    full_widths: dict[str, float] = {}
    live_xf_spans: dict[str, float] = {}

    for curve, speed in configs:
        proj_name = f"e2e_r3_{speed}"
        created = _create_intro_and_toned_project(
            dijay_projects_dir, proj_name, include_b_intro=False, bpm=136.0
        )
        proj_dir: Path = created["project_dir"]

        with e2e_conftest.DijayMCPClient(
            e2e_conftest.mcp_stdio_params(dijay_env), timeout=120.0
        ) as client:
            t_set = client.require_tool("dijay_set_mix_plan")
            t_upd = client.require_tool("dijay_update_transition")
            t_prev = client.require_tool("dijay_render_preview")
            t_qc = client.require_tool("dijay_qc_transition")
            t_mast = client.require_tool("dijay_render_master")

            plan_payload = {
                "project_name": proj_name,
                "mode": "peak_party",
                "track_order": ["ta", "tb"],
                "transitions": [
                    {
                        "index": 0,
                        "track_a_id": "ta",
                        "track_b_id": "tb",
                        "base_transition": "bass_swap",
                        "fx_overlays": [],
                        "cue_out_bar": 21,
                        "cue_in_bar": 17,
                        "transition_bars": 8,
                        "target_bpm": 136.0,
                        "bpm_stretch_a_pct": 0.0,
                        "bpm_stretch_b_pct": 0.0,
                        "camelot_distance": 1,
                        "notes": f"R3 {curve}/{speed}",
                    }
                ],
                "excluded_tracks": [],
                "mastering_profile": "pa_club",
            }
            r_set = client.call_tool(
                "dijay_set_mix_plan",
                _build_schema_args(t_set, {"project": proj_name, "plan": plan_payload, "mix_plan": plan_payload}),
            )
            assert not r_set.is_error, r_set.text

            r_upd = client.call_tool(
                "dijay_update_transition",
                _build_schema_args(
                    t_upd,
                    {
                        "project": proj_name,
                        "index": 0,
                        "crossfader_curve": curve,
                        "crossfader_speed": speed,
                    },
                ),
            )
            assert not r_upd.is_error, r_upd.text
            assert r_upd.data["transition"]["crossfader_curve"] == curve
            assert r_upd.data["transition"]["crossfader_speed"] == speed

            r_prev = client.call_tool(
                "dijay_render_preview",
                _build_schema_args(t_prev, {"project": proj_name, "index": 0, "run_qc": False}),
            )
            assert not r_prev.is_error, r_prev.text

            r_qc = client.call_tool(
                "dijay_qc_transition",
                _build_schema_args(t_qc, {"project": proj_name, "index": 0}),
            )
            assert not r_qc.is_error, r_qc.text
            qc = r_qc.data
            assert qc["passed"] is True, f"R3 Auto-QC failed ({curve}/{speed}): {qc['issues']}"
            assert qc["bass_swap_attenuation_db"] >= 30.0
            assert qc["beat_offset_ms"] < 5.0

            r_mast = client.call_tool(
                "dijay_render_master",
                _build_schema_args(t_mast, {"project": proj_name, "profile": "pa_club"}),
            )
            assert not r_mast.is_error, r_mast.text

        prev_meta = json.loads((proj_dir / "previews" / "noi_01_02.json").read_text(encoding="utf-8"))
        prev_buf, prev_sr, _ = e2e_conftest.read_wav_f32(proj_dir / "previews" / "noi_01_02.wav")
        prev_widths[speed] = _measure_band_rise_width_sec(
            prev_buf,
            prev_sr,
            float(prev_meta["transition_start_sec"]),
            float(prev_meta["transition_end_sec"]),
            16920.0,
            17080.0,
        )

        timeline = json.loads((proj_dir / "exports" / "mix_timeline.json").read_text(encoding="utf-8"))
        tr_tl = timeline["transitions"][0]
        full_buf, full_sr, _ = e2e_conftest.read_wav_f32(proj_dir / "exports" / "mix_unmastered_f32.wav")
        full_widths[speed] = _measure_band_rise_width_sec(
            full_buf,
            full_sr,
            float(tr_tl["start_sec"]),
            float(tr_tl["end_sec"]),
            16920.0,
            17080.0,
        )

        with _open_live_server(repo_root, dijay_env) as srv:
            live_resp = srv.request("GET", f"/api/projects/{proj_name}/live")
            assert live_resp.status_code == 200, live_resp.text
            live = live_resp.json()
            assert live["ready"] is True
            ltr = live["transitions"][0]
            assert ltr["crossfader_curve"] == curve
            assert ltr["crossfader_speed"] == speed
            assert ltr["xf_start_sec"] is not None and ltr["xf_end_sec"] is not None
            xf_span = float(ltr["xf_end_sec"]) - float(ltr["xf_start_sec"])
            live_xf_spans[speed] = xf_span
            if speed in ("slam", "instant"):
                assert abs(float(ltr["xf_end_sec"]) - float(ltr["swap_sec"])) < 0.02

            if speed == "slam":
                # Also exercise REST PATCH round-trip on crossfader curve/speed
                patch_resp = srv.request(
                    "PATCH",
                    f"/api/projects/{proj_name}/plan/transitions/0",
                    json_body={"crossfader_curve": "fast_slam", "crossfader_speed": "slam"},
                )
                assert patch_resp.status_code == 200, patch_resp.text
                assert patch_resp.json()["transition"]["crossfader_speed"] == "slam"

    for widths, label in ((prev_widths, "preview"), (full_widths, "full_mix")):
        assert widths["slow"] > 4.0, f"{label} slow width too narrow: {widths}"
        assert widths["slam"] < 0.8, f"{label} slam width too wide: {widths}"
        assert widths["instant"] < 0.15, f"{label} instant width too wide: {widths}"
        assert widths["slow"] / max(1e-6, widths["slam"]) >= 5.0, f"{label}: {widths}"
        assert widths["slam"] > widths["instant"], f"{label}: {widths}"

    assert live_xf_spans["slow"] > 12.0
    assert live_xf_spans["slam"] < 0.5
    assert live_xf_spans["instant"] < 0.05
    assert live_xf_spans["slow"] > live_xf_spans["slam"] > live_xf_spans["instant"]


def test_e2e_legacy_mix_plan_backward_compatibility(
    repo_root: Path,
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    """Backward compatibility: legacy mix_plan.json omitting R2/R3 fields runs end-to-end via CLI and /live."""
    proj_name = "legacy_compat"
    created = _create_intro_and_toned_project(
        dijay_projects_dir, proj_name, include_b_intro=False, bpm=136.0
    )
    proj_dir: Path = created["project_dir"]

    # Write a legacy mix_plan.json without track_b_entry_mode, crossfader_curve, crossfader_speed, crossfader_beats
    legacy_plan_path = proj_dir / "mix_plan.json"
    legacy_plan = {
        "project_name": proj_name,
        "mode": "peak_party",
        "track_order": ["ta", "tb"],
        "transitions": [
            {
                "index": 0,
                "track_a_id": "ta",
                "track_b_id": "tb",
                "base_transition": "bass_swap",
                "fx_overlays": [],
                "cue_out_bar": 21,
                "cue_in_bar": 17,
                "transition_bars": 4,
                "target_bpm": 136.0,
                "bpm_stretch_a_pct": 0.0,
                "bpm_stretch_b_pct": 0.0,
                "camelot_distance": 1,
                "notes": "legacy plan",
            }
        ],
        "excluded_tracks": [],
        "mastering_profile": "pa_club",
        "reference_track_path": None,
        "created_at": "2026-12-20T00:00:00Z",
        "updated_at": "2026-12-20T00:00:00Z",
    }
    legacy_plan_path.write_text(json.dumps(legacy_plan, indent=2), encoding="utf-8")

    project_state = json.loads((proj_dir / "project.json").read_text(encoding="utf-8"))
    project_state["mix_plan_path"] = str(legacy_plan_path)
    (proj_dir / "project.json").write_text(json.dumps(project_state, indent=2), encoding="utf-8")

    dijay_cli.run(["preview", proj_name, "--index", "0", "--single", "--qc"], check=True)
    dijay_cli.run(["render", proj_name], check=True)
    dijay_cli.run(["master", proj_name, "--profile", "pa_club"], check=True)

    qc = json.loads((proj_dir / "previews" / "noi_01_02_qc.json").read_text(encoding="utf-8"))
    assert qc["passed"] is True, f"Legacy QC failed: {qc['issues']}"

    prev_meta = json.loads((proj_dir / "previews" / "noi_01_02.json").read_text(encoding="utf-8"))
    assert prev_meta["track_b_entry_mode"] == "transition_start"
    assert prev_meta["xf_start_sec"] is None
    assert prev_meta["xf_end_sec"] is None

    pa_wav = proj_dir / "exports" / "set_final_pa.wav"
    flac_path = proj_dir / "exports" / "set_final_archive.flac"
    cue_path = proj_dir / "exports" / "set_final.cue"
    txt_path = proj_dir / "exports" / "tracklist.txt"
    assert pa_wav.is_file() and flac_path.is_file() and cue_path.is_file() and txt_path.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5, f"Unexpected PA LUFS: {lufs}"
    assert dbtp <= -0.95, f"Unexpected PA true peak: {dbtp}"

    with _open_live_server(repo_root, dijay_env) as srv:
        live_resp = srv.request("GET", f"/api/projects/{proj_name}/live")
        assert live_resp.status_code == 200, live_resp.text
        live = live_resp.json()
        assert live["ready"] is True
        ltr = live["transitions"][0]
        assert ltr["track_b_entry_mode"] == "transition_start"
        assert ltr["crossfader_curve"] == "auto"
        assert ltr["crossfader_speed"] == "auto"
        assert ltr["crossfader_beats"] is None
        assert ltr["xf_start_sec"] is None
        assert ltr["xf_end_sec"] is None
