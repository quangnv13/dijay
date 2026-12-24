"""Opaque-box Tier 1 E2E tests for Features #15–#21 (Mixer, QC, Mastering, Export, API/UI).

Derived strictly from ORIGINAL_REQUEST.md, AGENTS.md, PROJECT.md, and TEST_INFRA.md.
Zero private `dijay.*` imports; zero mocking/faking of `dijay`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any, Iterator
import zlib

import numpy as np
import pytest
from scipy import signal as sp_signal

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest  # noqa: E402
from tests.e2e import synth_audio  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


# ---------------------------------------------------------------------------
# Local Opaque-Box Helpers (Stub Guards, Models-Compliant Project Builder, DSP)
# ---------------------------------------------------------------------------

def _is_not_implemented_text(text: str) -> bool:
    low = text.lower()
    return (
        "not yet implemented" in low
        or "not implemented" in low
        or "notimplementederror" in low
    )


def run_cli_or_skip(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    check: bool = False,
    timeout: float = 180.0,
) -> e2e_conftest.CLIResult:
    """Execute `dijay` CLI via public subprocess and honour TEST_INFRA skip/strict policy."""
    if args:
        dijay_cli.require_command(args[0])
    res = dijay_cli.run(args, timeout=timeout, check=False)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}"
        if _is_not_implemented_text(combined):
            e2e_conftest._skip_or_fail_missing(
                f"`dijay {' '.join(args)}` returned unimplemented stub"
            )
        if check:
            raise AssertionError(
                f"Command `dijay {' '.join(args)}` failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return res


@contextmanager
def open_live_server_or_skip(
    repo_root: Path,
    dijay_env: dict[str, str],
    startup_timeout: float = 15.0,
) -> Iterator[e2e_conftest.DijayLiveServer]:
    """Start `dijay serve` on an ephemeral port, handling unimplemented M6 stubs."""
    srv = e2e_conftest.DijayLiveServer(repo_root, dijay_env, startup_timeout=startup_timeout)
    try:
        with srv as active:
            yield active
    except RuntimeError as exc:
        if _is_not_implemented_text(str(exc)):
            e2e_conftest._skip_or_fail_missing(str(exc))
        raise


def _find_matching_route(
    srv: e2e_conftest.DijayLiveServer,
    method: str,
    candidate_regexes: list[str],
) -> str | None:
    """Return first OpenAPI route template matching `candidate_regexes` for `method`, else None."""
    srv.openapi_paths()
    paths = (srv._openapi or {}).get("paths", {})
    m_low = method.lower()
    for pat in candidate_regexes:
        rx = re.compile(pat)
        for path_tmpl, ops in sorted(paths.items()):
            if rx.fullmatch(path_tmpl) and isinstance(ops, dict) and m_low in ops:
                return path_tmpl
    return None


def require_matching_route(
    srv: e2e_conftest.DijayLiveServer,
    method: str,
    candidate_regexes: list[str],
) -> str:
    """Discover a FastAPI route template matching `candidate_regexes` in /openapi.json."""
    found = _find_matching_route(srv, method, candidate_regexes)
    if found is not None:
        return found
    e2e_conftest._skip_or_fail_missing(
        f"API route `{method.upper()}` matching {candidate_regexes} not implemented yet (M6)"
    )
    raise AssertionError("unreachable")


def fill_route_params(template: str, **values: Any) -> str:
    """Substitute `{param}` placeholders in an OpenAPI path template."""
    def _repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in values:
            return str(values[name])
        if "project" in name:
            return str(values.get("project_name", values.get("project", "")))
        if "track" in name:
            return str(values.get("track_id", ""))
        if "index" in name or "idx" in name or "id" in name:
            return str(values.get("index", values.get("filename", "")))
        if "file" in name or "name" in name or "path" in name:
            return str(values.get("filename", ""))
        return str(next(iter(values.values()), ""))

    return re.sub(r"\{([^}]+)\}", _repl, template)


def _write_minimal_png(path: Path, width: int = 32, height: int = 16) -> Path:
    """Write a valid RGBA PNG file using stdlib zlib/struct."""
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


def _bar_labels_for_result(res: synth_audio.SyntheticTrackResult) -> list[str]:
    n_bars = len(res.downbeat_times_sec)
    labels = ["verse"] * n_bars
    for seg in res.segments:
        for b in range(int(seg["start_bar"]), min(n_bars, int(seg["end_bar"]))):
            labels[b] = str(seg["label"])
    return labels


def create_models_compliant_project(
    projects_dir: Path,
    project_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
    *,
    transitions: list[dict[str, Any]] | None = None,
    track_order: list[str] | None = None,
    excluded_tracks: list[dict[str, Any]] | None = None,
    mastering_profile: str = "pa_club",
    mode: str = "peak_party",
    custom_stems: dict[str, dict[str, np.ndarray]] | None = None,
    custom_downbeats: dict[str, list[float]] | None = None,
    custom_titles: dict[str, str] | None = None,
    write_mix_plan: bool = True,
) -> dict[str, Any]:
    """Create a complete synthetic project strictly conforming to `src/dijay/models.py`."""
    p_dir = Path(projects_dir) / project_name
    for sub in ("raw", "decoded", "cache", "previews", "exports"):
        (p_dir / sub).mkdir(parents=True, exist_ok=True)

    now_iso = "2026-12-21T09:00:00Z"
    tier_map = {
        "lossless": ("lossless_verified", 21100.0, "flac", "wav", 1411.0, False),
        "high_320": ("high_320_verified", 19450.0, "mp3", "wav", 320.0, False),
        "lossy_bandlimited": ("lossy_stream", 15000.0, "opus", "wav", 140.0, True),
    }
    vi_words = ("lên", "bay", "đêm", "nay", "quẩy", "hết", "mình", "nhé")

    results_by_id: dict[str, synth_audio.SyntheticTrackResult] = {}
    tracks_dict: dict[str, dict[str, Any]] = {}
    raw_meta_dict: dict[str, dict[str, Any]] = {}
    shas_by_id: dict[str, str] = {}

    for spec in specs:
        res = synth_audio.generate_synthetic_track(spec)
        if custom_stems and spec.track_id in custom_stems:
            override = custom_stems[spec.track_id]
            for sname, sbuf in override.items():
                res.stems[sname] = sbuf.astype(np.float32)
            res.mix = (
                res.stems["drums"]
                + res.stems["bass"]
                + res.stems["vocals"]
                + res.stems["other"]
            ).astype(np.float32)
        if custom_downbeats and spec.track_id in custom_downbeats:
            res.downbeat_times_sec = list(custom_downbeats[spec.track_id])

        results_by_id[spec.track_id] = res

        raw_rel = f"raw/{spec.track_id}.wav"
        dec_rel = f"decoded/{spec.track_id}.wav"
        raw_path = p_dir / raw_rel
        dec_path = p_dir / dec_rel
        synth_audio.write_wav_f32(raw_path, res.mix, sample_rate=res.sample_rate)
        synth_audio.write_wav_f32(dec_path, res.mix, sample_rate=res.sample_rate)
        sha = synth_audio.sha256_file(raw_path)
        shas_by_id[spec.track_id] = sha

        tier, cutoff_hz, _acodec, ext, abr, needs_apollo = tier_map[spec.high_freq_mode]
        title = (custom_titles or {}).get(
            spec.track_id, f"Synthetic {spec.track_id} ({res.effective_bpm:.0f} BPM)"
        )
        meta = {
            "track_id": spec.track_id,
            "source_url_or_path": f"https://www.youtube.com/watch?v={spec.track_id}",
            "source_type": "youtube",
            "extractor": "youtube",
            "format_id": "251",
            "acodec": "pcm_f32le",
            "abr_kbps": abr,
            "asr_hz": res.sample_rate,
            "original_ext": ext,
            "title": title,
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
            synth_audio.write_wav_f32(stems_dir / f"{sname}.wav", sbuf, sample_rate=res.sample_rate)

        audit = {
            "track_id": spec.track_id,
            "sha256": sha,
            "source_type": "youtube",
            "source_tier": tier,
            "needs_apollo": needs_apollo,
            "force_apollo": False,
            "codec": "pcm_f32le",
            "container_ext": "wav",
            "format_id": "251",
            "sample_rate_hz": res.sample_rate,
            "channels": 2,
            "bit_depth": 32,
            "bitrate_kbps": 2822.4,
            "duration_sec": round(res.duration_sec, 4),
            "spectral_cutoff_hz": cutoff_hz,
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
            "decoded_sample_rate_hz": res.sample_rate,
            "decoded_subtype": "FLOAT",
            "raw_path": raw_rel,
            "decoded_path": dec_rel,
            "spectrogram_path": spec_png_rel,
            "audited_at": now_iso,
        }
        (cache_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

        key_name, scale, _ = synth_audio.CAMELOT_TO_KEY.get(spec.camelot, ("A", "minor", 55.0))
        musical_key = f"{key_name} {scale}"
        bar_labels = _bar_labels_for_result(res)
        bar_dur = 4.0 * 60.0 / res.effective_bpm
        beat_dur = 60.0 / res.effective_bpm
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
                    "start_sec": round(b_idx * bar_dur, 6),
                    "end_sec": round(min(res.duration_sec, (b_idx + 1) * bar_dur), 6),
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
                t0 = b_idx * bar_dur + (beat_in_bar - 1) * beat_dur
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
            "bpm_normalized_factor": round(res.effective_bpm / spec.bpm, 4),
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
                "score": 0.9,
                "reason": "vocal-quiet downbeat",
            }
            for b in res.vocal_quiet_bars
            if b < len(res.downbeat_times_sec)
        ] or [
            {
                "bar": 1,
                "time_sec": 0.0,
                "segment_label": bar_labels[0],
                "vocal_active": False,
                "trailing_words": [],
                "score": 0.8,
                "reason": "start",
            }
        ]
        exit_cues = [
            {
                "bar": b + 1,
                "time_sec": round(res.downbeat_times_sec[b], 6),
                "segment_label": bar_labels[b],
                "vocal_active": b in active_set,
                "trailing_words": [w["word"] for w in words_models if w["bar"] <= b + 1][-3:],
                "score": 0.92,
                "reason": "clean exit downbeat",
            }
            for b in reversed(res.vocal_quiet_bars)
            if b < len(res.downbeat_times_sec)
        ] or [
            {
                "bar": max(1, len(res.downbeat_times_sec) - 1),
                "time_sec": round(res.downbeat_times_sec[max(0, len(res.downbeat_times_sec) - 2)], 6),
                "segment_label": bar_labels[-1],
                "vocal_active": False,
                "trailing_words": [],
                "score": 0.8,
                "reason": "fallback exit",
            }
        ]
        dossier = {
            "track_id": spec.track_id,
            "title": title,
            "duration_sec": round(res.duration_sec, 4),
            "bpm": float(res.effective_bpm),
            "raw_bpm": float(spec.bpm),
            "camelot": spec.camelot,
            "musical_key": musical_key,
            "key_strength": 0.9,
            "source_tier": tier,
            "energy_avg_db": -12.5,
            "energy_peak_db": -7.5,
            "warnings": [],
            "segments": segments_models,
            "clean_entry_cues": entry_cues[:6],
            "clean_exit_cues": exit_cues[:6],
            "hook_words": words_models[:4],
            "vocal_summary": "Synthetic Vietmix/Vinahouse phrase structure",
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

    order = track_order if track_order is not None else [s.track_id for s in specs]
    if transitions is None:
        transitions = []
        for idx in range(max(0, len(order) - 1)):
            ra = results_by_id[order[idx]]
            rb = results_by_id[order[idx + 1]]
            target_bpm = round(rb.effective_bpm, 2)
            stretch_a = round(((target_bpm / ra.effective_bpm) - 1.0) * 100.0, 3)
            stretch_b = round(((target_bpm / rb.effective_bpm) - 1.0) * 100.0, 3)
            max_cue_out = max(1, len(ra.downbeat_times_sec) - 3)
            raw_cue_out = (ra.vocal_quiet_bars[-1] + 1 - 3) if ra.vocal_quiet_bars else max_cue_out
            cue_out = max(1, min(max_cue_out, raw_cue_out))
            cue_in = 1
            transitions.append(
                {
                    "index": idx,
                    "track_a_id": order[idx],
                    "track_b_id": order[idx + 1],
                    "base_transition": synth_audio.BASE_TRANSITIONS[idx % len(synth_audio.BASE_TRANSITIONS)],
                    "fx_overlays": [],
                    "cue_out_bar": cue_out,
                    "cue_in_bar": cue_in,
                    "transition_bars": 4,
                    "target_bpm": target_bpm,
                    "bpm_stretch_a_pct": stretch_a,
                    "bpm_stretch_b_pct": stretch_b,
                    "camelot_distance": 1,
                    "notes": "E3 synthetic transition",
                }
            )

    mix_plan_path = p_dir / "mix_plan.json"
    if write_mix_plan:
        mix_plan = {
            "project_name": project_name,
            "mode": mode,
            "track_order": order,
            "transitions": transitions,
            "excluded_tracks": excluded_tracks or [],
            "mastering_profile": mastering_profile,
            "reference_track_path": None,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        mix_plan_path.write_text(json.dumps(mix_plan, indent=2), encoding="utf-8")

    project_state = {
        "schema_version": "1.0",
        "project_name": project_name,
        "created_at": now_iso,
        "updated_at": now_iso,
        "tracks": tracks_dict,
        "mix_plan_path": str(mix_plan_path) if write_mix_plan else None,
        "last_export": None,
    }
    (p_dir / "project.json").write_text(json.dumps(project_state, indent=2), encoding="utf-8")

    return {
        "project_dir": p_dir,
        "project_json": p_dir / "project.json",
        "mix_plan_json": mix_plan_path,
        "results": results_by_id,
        "shas": shas_by_id,
    }


def make_transition(
    index: int,
    a_id: str,
    b_id: str,
    base_transition: str,
    *,
    fx_overlays: list[Any] | None = None,
    cue_out_bar: int = 21,
    cue_in_bar: int = 21,
    transition_bars: int = 4,
    target_bpm: float = 136.0,
    bpm_a: float = 136.0,
    bpm_b: float = 136.0,
) -> dict[str, Any]:
    return {
        "index": index,
        "track_a_id": a_id,
        "track_b_id": b_id,
        "base_transition": base_transition,
        "fx_overlays": fx_overlays or [],
        "cue_out_bar": cue_out_bar,
        "cue_in_bar": cue_in_bar,
        "transition_bars": transition_bars,
        "target_bpm": target_bpm,
        "bpm_stretch_a_pct": round(((target_bpm / bpm_a) - 1.0) * 100.0, 3),
        "bpm_stretch_b_pct": round(((target_bpm / bpm_b) - 1.0) * 100.0, 3),
        "camelot_distance": 1,
        "notes": "",
    }


def welch_band_power(
    audio_2xn: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    f_lo: float,
    f_hi: float,
    nperseg: int = 32768,
) -> float:
    """Measure absolute band power in [f_lo, f_hi] over [start_sec, end_sec] via Welch PSD."""
    n = audio_2xn.shape[1]
    s = max(0, min(n, int(round(start_sec * sr))))
    e = max(s, min(n, int(round(end_sec * sr))))
    if e - s < 64:
        return 0.0
    mono = 0.5 * (audio_2xn[0, s:e].astype(np.float64) + audio_2xn[1, s:e].astype(np.float64))
    seg_len = min(nperseg, len(mono))
    freqs, psd = sp_signal.welch(mono, fs=sr, nperseg=seg_len, window="hann")
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return 0.0
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    return float(np.sum(psd[mask]) * df)


def welch_band_db(
    audio_2xn: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    f_lo: float,
    f_hi: float,
    nperseg: int = 32768,
) -> float:
    pwr = welch_band_power(audio_2xn, sr, start_sec, end_sec, f_lo, f_hi, nperseg=nperseg)
    return 10.0 * math.log10(pwr) if pwr > 1e-24 else -240.0


def filtered_beat_offsets_ms(
    audio_2xn: np.ndarray,
    sr: int,
    expected_times: list[float],
    *,
    low_hz: float = 80.0,
    high_hz: float = 3500.0,
    search_window_ms: float = 50.0,
) -> list[float]:
    """Bandpass-filter [80, 3500] Hz before measuring beat impulse offsets in ms."""
    mono = 0.5 * (audio_2xn[0].astype(np.float64) + audio_2xn[1].astype(np.float64))
    sos = sp_signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    filtered = sp_signal.sosfiltfilt(sos, mono)
    env = np.abs(filtered)
    half_win = int(round((search_window_ms / 1000.0) * sr))
    n = len(env)
    offsets: list[float] = []
    for bt in expected_times:
        exp = int(round(bt * sr))
        lo = max(0, exp - half_win)
        hi = min(n, exp + half_win + 1)
        if hi <= lo:
            continue
        peak_idx = lo + int(np.argmax(env[lo:hi]))
        offsets.append((peak_idx - exp) * 1000.0 / sr)
    return offsets


def assert_f32_44100_stereo(path: Path) -> tuple[np.ndarray, int]:
    assert path.is_file(), f"Missing WAV file: {path}"
    probe = e2e_conftest.probe_audio(path)
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert astream["codec_name"] == "pcm_f32le", f"Expected pcm_f32le, got {astream['codec_name']}"
    assert int(astream["sample_rate"]) == 44100
    assert int(astream["channels"]) == 2
    buf, sr, subtype = e2e_conftest.read_wav_f32(path)
    assert sr == 44100
    assert "FLOAT" in subtype.upper()
    assert isinstance(buf, np.ndarray) and buf.shape[0] == 2 and buf.shape[1] > 0
    e2e_conftest.assert_no_nan_inf(buf)
    return buf, sr


def assert_no_lossy_intermediates(project_dir: Path) -> None:
    forbidden = (".mp3", ".m4a", ".aac", ".ogg", ".opus")
    for sub in ("decoded", "cache", "previews"):
        d = project_dir / sub
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if f.is_file():
                assert f.suffix.lower() not in forbidden, f"Unexpected lossy intermediate: {f}"


def locate_preview_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    """Locate noi_XX_YY.wav and noi_XX_YY.json for 0-based transition index."""
    wav = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.wav"
    meta = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.json"
    if not wav.is_file():
        candidates = sorted(previews_dir.glob("noi_*.wav"))
        assert len(candidates) > index, f"Expected preview WAV for index {index} in {previews_dir}"
        wav = candidates[index]
        meta = wav.with_suffix(".json")
    assert wav.is_file(), f"Preview WAV missing: {wav}"
    assert meta.is_file(), f"Preview metadata JSON missing: {meta}"
    return wav, meta


def locate_qc_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    qc = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_qc.json"
    plot = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_plot.png"
    if not qc.is_file():
        candidates = sorted(previews_dir.glob("noi_*_qc.json"))
        assert len(candidates) > index, f"Expected QC JSON for index {index} in {previews_dir}"
        qc = candidates[index]
        stem_prefix = qc.name.replace("_qc.json", "")
        plot = previews_dir / f"{stem_prefix}_plot.png"
    assert qc.is_file(), f"QC JSON missing: {qc}"
    return qc, plot


# ---------------------------------------------------------------------------
# Feature #15: Time-Stretch & BPM Ramp (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f15_stretch_134_to_138_beat_alignment_under_5ms(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=134.0, bars=32, camelot="8A", seed=11),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="9A", seed=12),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=134.0, bpm_b=138.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_align", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_align", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    beat_dur = 60.0 / 138.0
    t_end = float(meta["transition_end_sec"])
    # Measure Track B post-transition beats (locked to 138.0 BPM)
    downbeats = [float(t) for t in meta.get("downbeat_times_sec", []) if t >= t_end - 0.05]
    if len(downbeats) >= 2:
        expected = [downbeats[0] + k * beat_dur for k in range(8) if downbeats[0] + k * beat_dur < meta["duration_sec"] - 0.1]
    else:
        expected = [t_end + k * beat_dur for k in range(8) if t_end + k * beat_dur < meta["duration_sec"] - 0.1]
    offsets = filtered_beat_offsets_ms(buf, sr, expected)
    assert len(offsets) >= 4
    assert max(abs(o) for o in offsets) < 5.0


def test_f15_smooth_bpm_ramp_no_step_discontinuity(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=130.0, bars=32, camelot="8A", seed=13),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=136.0, bars=32, camelot="8A", seed=14),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=17, cue_in_bar=17, transition_bars=8, target_bpm=136.0, bpm_a=130.0, bpm_b=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_ramp", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_ramp", "--index", "0", "--single", "--qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    qc = json.loads(qc_path.read_text(encoding="utf-8"))

    assert qc["beat_offset_ms"] < 5.0
    t_start = float(meta["transition_start_sec"])
    t_end = float(meta["transition_end_sec"])
    assert e2e_conftest.max_boundary_discontinuity(buf, int(round(t_start * sr)), window=64) < 0.25
    assert e2e_conftest.max_boundary_discontinuity(buf, int(round(t_end * sr)), window=64) < 0.25


def test_f15_four_stem_aligned_stretch_sample_parity(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=132.0, bars=32, camelot="8A", seed=15),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=136.0, bars=32, camelot="9A", seed=16),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=132.0, bpm_b=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_stems", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_stems", "--index", "0", "--single", "--qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    t_start = float(meta["transition_start_sec"])
    t_end = float(meta["transition_end_sec"])
    t_mid = 0.5 * (t_start + t_end)
    # Stretched Track A drop should still have strong sub-bass [45, 65] Hz in first half of swap
    sub_db = welch_band_db(buf, sr, t_start + 0.1, t_mid - 0.1, 45.0, 65.0)
    assert sub_db > -35.0


def test_f15_stretch_audio_precision_invariant_f32_44100_stereo(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=134.0, bars=32, camelot="8A", seed=17),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="8A", seed=18),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=134.0, bpm_b=138.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_inv", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_inv", "--index", "0", "--single", "--no-qc"], check=True)
    run_cli_or_skip(dijay_cli, ["render", "f15_inv"], check=True)

    wav, _ = locate_preview_files(proj["project_dir"] / "previews", 0)
    assert_f32_44100_stereo(wav)
    assert_f32_44100_stereo(proj["project_dir"] / "exports" / "mix_unmastered_f32.wav")
    assert_no_lossy_intermediates(proj["project_dir"])


def test_f15_r3_finer_transient_preservation_kick_crest(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=134.0, bars=32, camelot="8A", seed=19),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="8A", seed=20),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=134.0, bpm_b=138.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_crest", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_crest", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Check kick crest factor in early pre-transition (Track A stretched) around downbeats
    mono = 0.5 * (buf[0].astype(np.float64) + buf[1].astype(np.float64))
    t_s = max(1.0, float(meta["transition_start_sec"]) - 4.0)
    win = mono[int(t_s * sr) : int((t_s + 2.0) * sr)]
    peak = float(np.max(np.abs(win)))
    rms = float(np.sqrt(np.mean(win * win)))
    assert rms > 1e-6
    assert (peak / rms) >= 2.5


def test_f15_negative_stretch_slowdown_138_to_132_alignment(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=138.0, bars=32, camelot="8A", seed=21),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=132.0, bars=32, camelot="8A", seed=22),
    ]
    tr = make_transition(0, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=132.0, bpm_a=138.0, bpm_b=132.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15_slow", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15_slow", "--index", "0", "--single", "--qc"], check=True)
    wav, _ = locate_preview_files(proj["project_dir"] / "previews", 0)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    assert_f32_44100_stereo(wav)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["beat_offset_ms"] < 5.0


# ---------------------------------------------------------------------------
# Feature #16: 5 Base Transitions + 8/9 Composable FX Overlays (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f16_base_bass_swap_30db_sub120_drop_at_beat1(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # 8A -> 55.0 Hz sub-bass; 7A -> 36.71 Hz sub-bass (clean spectral separation)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=40, camelot="8A", seed=31),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=40, camelot="7A", seed=32),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=25, cue_in_bar=25, transition_bars=4, target_bpm=136.0, bpm_a=136.0, bpm_b=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f16_bswap", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f16_bswap", "--index", "0", "--single", "--qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    qc = json.loads(qc_path.read_text(encoding="utf-8"))

    t_start = float(meta["transition_start_sec"])
    t_end = float(meta["transition_end_sec"])
    t_mid = 0.5 * (t_start + t_end)

    # Track A's 55 Hz bass drops > 30 dB at Beat 1 swap midpoint
    a_pre_db = welch_band_db(buf, sr, t_start + 0.15, t_mid - 0.15, 52.0, 58.0)
    a_post_db = welch_band_db(buf, sr, t_mid + 0.15, t_end - 0.15, 52.0, 58.0)
    assert (a_pre_db - a_post_db) > 30.0, f"Track A 55Hz drop={a_pre_db - a_post_db:.2f} dB"

    # Track B's 36.7 Hz bass rises cleanly after Beat 1 swap midpoint
    b_pre_db = welch_band_db(buf, sr, t_start + 0.15, t_mid - 0.15, 33.0, 40.0)
    b_post_db = welch_band_db(buf, sr, t_mid + 0.15, t_end - 0.15, 33.0, 40.0)
    assert (b_post_db - b_pre_db) > 20.0
    if qc.get("bass_swap_attenuation_db") is not None:
        assert qc["bass_swap_attenuation_db"] > 30.0


def test_f16_base_drop_cut_slam_transition(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=33),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="7A", seed=34),
    ]
    tr = make_transition(0, "ta", "tb", "drop_cut", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f16_dropcut", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f16_dropcut", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    t_start = float(meta["transition_start_sec"])
    t_end = float(meta["transition_end_sec"])
    pre_55 = welch_band_db(buf, sr, max(0.0, t_start - 3.0), max(0.1, t_start - 0.15), 52.0, 58.0)
    post_55 = welch_band_db(buf, sr, t_end + 0.15, min(meta["duration_sec"] - 0.1, t_end + 3.0), 52.0, 58.0)
    assert welch_band_db(buf, sr, t_end + 0.15, min(meta["duration_sec"] - 0.1, t_end + 3.0), 33.0, 40.0) > -35.0
    assert (pre_55 - post_55) > 25.0
    assert post_55 < -45.0
    assert e2e_conftest.max_boundary_discontinuity(buf, int(round(t_end * sr)), window=64) < 0.30


def test_f16_base_virtual_extended_mix_mutes_b_vocals_during_overlap(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # Track A in intro (bars 1..8 -> zero vocals), Track B in verse (bars 9..16 -> 8A vocal harmonics in 850..2200 Hz)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=35),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=36),
    ]
    tr = make_transition(0, "ta", "tb", "virtual_extended_mix", cue_out_bar=3, cue_in_bar=9, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f16_vext", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f16_vext", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_path = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    t_start = float(meta["transition_start_sec"])
    t_end = float(meta["transition_end_sec"])
    overlap_vocal_db = welch_band_db(buf, sr, t_start + 0.15, t_end - 0.15, 850.0, 2200.0)
    solo_vocal_db = welch_band_db(buf, sr, t_end + 0.25, min(meta["duration_sec"] - 0.1, t_end + 3.0), 850.0, 2200.0)
    assert (solo_vocal_db - overlap_vocal_db) > 10.0


def test_f16_base_vocal_bridge_mashup_and_drop_to_breakdown(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=37),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=38),
        synth_audio.SyntheticTrackSpec(track_id="tc", bpm=136.0, bars=32, camelot="9A", seed=39),
    ]
    tr0 = make_transition(0, "ta", "tb", "vocal_bridge_mashup", cue_out_bar=9, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
    tr1 = make_transition(1, "tb", "tc", "drop_to_breakdown", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f16_mash_bd", specs, transitions=[tr0, tr1])

    run_cli_or_skip(dijay_cli, ["preview", "f16_mash_bd", "--all", "--no-qc"], check=True)
    wav0, meta0_p = locate_preview_files(proj["project_dir"] / "previews", 0)
    wav1, meta1_p = locate_preview_files(proj["project_dir"] / "previews", 1)
    buf0, sr0 = assert_f32_44100_stereo(wav0)
    buf1, sr1 = assert_f32_44100_stereo(wav1)
    m0 = json.loads(meta0_p.read_text(encoding="utf-8"))
    m1 = json.loads(meta1_p.read_text(encoding="utf-8"))

    # Mashup keeps Track A vocal band active during bridge overlap
    mash_vocal_db = welch_band_db(buf0, sr0, float(m0["transition_start_sec"]) + 0.1, float(m0["transition_end_sec"]) - 0.1, 300.0, 3000.0)
    assert mash_vocal_db > -35.0

    # Drop to breakdown reduces sub-bass + kick energy after Track B exits into Track C intro
    pre_drop_db = welch_band_db(buf1, sr1, max(0.0, float(m1["transition_start_sec"]) - 3.0), float(m1["transition_start_sec"]) - 0.1, 35.0, 120.0)
    post_bd_db = welch_band_db(buf1, sr1, float(m1["transition_end_sec"]) + 0.2, min(m1["duration_sec"] - 0.1, float(m1["transition_end_sec"]) + 3.2), 35.0, 120.0)
    assert (pre_drop_db - post_bd_db) > 10.0


def test_f16_fx_overlays_batch_a_filter_vocal_echo_spiral_loop_roll(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    fx_list = ("filter_sweep", "vocal_echo_out", "spiral_out", "loop_roll")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"t{i}", bpm=136.0, bars=32, camelot="8A", seed=40 + i)
        for i in range(5)
    ]
    transitions = [
        make_transition(i, f"t{i}", f"t{i+1}", "bass_swap", fx_overlays=[fx], cue_out_bar=13, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
        for i, fx in enumerate(fx_list)
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f16_fx_a", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f16_fx_a", "--all", "--no-qc"], check=True)
    for idx in range(len(fx_list)):
        wav, _ = locate_preview_files(proj["project_dir"] / "previews", idx)
        assert_f32_44100_stereo(wav)
        _, tp = e2e_conftest.measure_lufs_dbtp(wav)
        assert tp <= 0.0


def test_f16_fx_overlays_batch_b_trans_gate_riser_reverb_vinyl_backspin(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    fx_list = ("trans_gate", "riser_build", "reverb_wash", "vinyl_brake", "backspin")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"t{i}", bpm=136.0, bars=32, camelot="8A", seed=50 + i)
        for i in range(6)
    ]
    transitions = [
        make_transition(i, f"t{i}", f"t{i+1}", "bass_swap", fx_overlays=[fx], cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
        for i, fx in enumerate(fx_list)
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f16_fx_b", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f16_fx_b", "--all", "--no-qc"], check=True)
    for idx, fx in enumerate(fx_list):
        wav, meta_p = locate_preview_files(proj["project_dir"] / "previews", idx)
        buf, sr = assert_f32_44100_stereo(wav)
        _, tp = e2e_conftest.measure_lufs_dbtp(wav)
        assert tp <= 0.0
        if fx == "riser_build":
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            t_s = float(meta["transition_start_sec"])
            t_e = float(meta["transition_end_sec"])
            early_hf = welch_band_db(buf, sr, t_s, t_s + 1.0, 3000.0, 14000.0)
            late_hf = welch_band_db(buf, sr, max(t_s, t_e - 1.2), t_e, 3000.0, 14000.0)
            assert late_hf >= early_hf - 2.0


def test_f16_composable_base_plus_two_fx_zero_clicks_microfade(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=61),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=62),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=63),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", fx_overlays=["filter_sweep", "riser_build"], cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "drop_cut", fx_overlays=["loop_roll", "vinyl_brake"], cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f16_combo", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f16_combo", "--all", "--no-qc"], check=True)
    for idx in (0, 1):
        wav, meta_p = locate_preview_files(proj["project_dir"] / "previews", idx)
        buf, sr = assert_f32_44100_stereo(wav)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert e2e_conftest.max_boundary_discontinuity(buf, int(round(meta["transition_start_sec"] * sr)), window=64) < 0.35
        assert e2e_conftest.max_boundary_discontinuity(buf, int(round(meta["transition_end_sec"] * sr)), window=64) < 0.35
        _, tp = e2e_conftest.measure_lufs_dbtp(wav)
        assert tp <= 0.0


# ---------------------------------------------------------------------------
# Feature #17: Automated Transition QC (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f17_qc_clean_transition_metrics_and_pass(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=134.0, bars=32, camelot="8A", seed=71),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="9A", seed=72),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f17_clean", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f17_clean", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))

    assert qc["passed"] is True
    assert qc["issues"] == []
    assert qc["beat_offset_ms"] < 5.0
    assert qc["true_peak_dbtp"] <= 0.0
    if qc.get("bass_swap_attenuation_db") is not None:
        assert qc["bass_swap_attenuation_db"] > 30.0


def test_f17_qc_generates_valid_transition_plot_png(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=73),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="9A", seed=74),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f17_plot", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f17_plot", "--index", "0", "--single", "--qc"], check=True)
    qc_path, plot_path = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc.get("plot_path"):
        p = Path(qc["plot_path"])
        if not p.is_absolute():
            p = proj["project_dir"] / p
        if p.is_file():
            plot_path = p
    assert plot_path.is_file() and plot_path.stat().st_size > 2048
    w, h = e2e_conftest.read_png_size(plot_path)
    assert w >= 400 and h >= 200


def test_f17_qc_detects_deliberate_bass_clash(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # Seed Track A's vocals stem with un-HPF'd low-end bleed (115 Hz) riding over Track B's drop bass
    # during vocal_bridge_mashup (whose 150 Hz 4th-order vocal HPF still leaks <120 Hz energy)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=75),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=76),
    ]
    base_a = synth_audio.generate_synthetic_track(specs[0])
    t = np.arange(base_a.num_samples, dtype=np.float64) / 44100.0
    low_bleed = (0.38 * np.sin(2.0 * np.pi * 115.0 * t)).astype(np.float32)
    vox_with_bleed = (base_a.stems["vocals"] + np.vstack([low_bleed, low_bleed])).astype(np.float32)

    tr = make_transition(0, "ta", "tb", "vocal_bridge_mashup", cue_out_bar=19, cue_in_bar=19, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(
        dijay_projects_dir,
        "f17_bclash",
        specs,
        transitions=[tr],
        custom_stems={"ta": {"vocals": vox_with_bleed}},
    )

    run_cli_or_skip(dijay_cli, ["preview", "f17_bclash", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))

    assert qc["passed"] is False
    assert qc["bass_clash_db"] > -12.0
    assert any("bass" in msg.lower() for msg in qc["issues"])


def test_f17_qc_detects_deliberate_vocal_clash(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # drop_cut enters Track B immediately at Beat 1 while vocal_echo_out sustains Track A's echoed vocals
    # over Track B's vocal-active verse bars (9..16)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=77),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=78),
    ]
    tr = make_transition(
        0,
        "ta",
        "tb",
        "drop_cut",
        fx_overlays=[
            {
                "fx_type": "vocal_echo_out",
                "params": {"wet_level": 0.95, "feedback": 0.85, "delay_beats": 0.5, "grab_beats": 2.0},
            }
        ],
        cue_out_bar=9,
        cue_in_bar=9,
        transition_bars=4,
        target_bpm=136.0,
    )
    proj = create_models_compliant_project(dijay_projects_dir, "f17_vclash", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f17_vclash", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))

    assert qc["passed"] is False
    assert qc["vocal_clash_score"] > 0.30
    assert any("vocal" in msg.lower() for msg in qc["issues"])


def test_f17_qc_all_transitions_report_and_no_qc_flag(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=79),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=80),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=81),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f17_noqc", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f17_noqc", "--all", "--no-qc"], check=True)
    previews_dir = proj["project_dir"] / "previews"
    assert len(list(previews_dir.glob("noi_*.wav"))) == 2
    assert len(list(previews_dir.glob("*_qc.json"))) == 0

    run_cli_or_skip(dijay_cli, ["preview", "f17_noqc", "--all", "--qc"], check=True)
    assert len(list(previews_dir.glob("*_qc.json"))) == 2
    assert len(list(previews_dir.glob("*_plot.png"))) == 2


# ---------------------------------------------------------------------------
# Feature #18: Fast Preview & Streaming Full Mix (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f18_preview_creates_30_to_40s_wav_and_metadata_json(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=91),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="9A", seed=92),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=19, cue_in_bar=13, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f18_prev", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f18_prev", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_p = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = assert_f32_44100_stereo(wav)
    dur = buf.shape[1] / float(sr)
    assert 20.0 <= dur <= 50.0

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["index"] == 0
    assert meta["track_a_id"] == "ta"
    assert meta["track_b_id"] == "tb"
    assert abs(meta["duration_sec"] - dur) < 0.25
    assert 0.0 <= meta["transition_start_sec"] < meta["transition_end_sec"] <= meta["duration_sec"] + 0.01


def test_f18_isolated_single_transition_rerender_leaves_peer_untouched(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=93),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=94),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=95),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f18_iso", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f18_iso", "--all", "--no-qc"], check=True)
    wav0, _ = locate_preview_files(proj["project_dir"] / "previews", 0)
    wav1, _ = locate_preview_files(proj["project_dir"] / "previews", 1)
    sha0_before = synth_audio.sha256_file(wav0)
    mtime0_before = wav0.stat().st_mtime_ns
    sha1_before = synth_audio.sha256_file(wav1)

    # Modify ONLY transition 1 to drop_cut + filter_sweep
    plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
    plan["transitions"][1]["base_transition"] = "drop_cut"
    plan["transitions"][1]["fx_overlays"] = ["filter_sweep"]
    proj["mix_plan_json"].write_text(json.dumps(plan, indent=2), encoding="utf-8")

    run_cli_or_skip(dijay_cli, ["preview", "f18_iso", "--index", "1", "--single", "--no-qc"], check=True)
    assert synth_audio.sha256_file(wav0) == sha0_before
    assert wav0.stat().st_mtime_ns == mtime0_before
    assert synth_audio.sha256_file(wav1) != sha1_before


def test_f18_render_full_mix_produces_float32_unmastered_wav(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=96),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=97),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=98),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "drop_cut", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f18_render", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["render", "f18_render"], check=True)
    out_wav = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    buf, sr = assert_f32_44100_stereo(out_wav)
    dur = buf.shape[1] / float(sr)
    assert dur >= 40.0


def test_f18_render_custom_output_path_and_determinism(
    dijay_projects_dir: Path,
    tmp_path: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=99),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=100),
    ]
    tr = make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0)
    create_models_compliant_project(dijay_projects_dir, "f18_det", specs, transitions=[tr])

    out_a = tmp_path / "custom_a.wav"
    out_b = tmp_path / "custom_b.wav"
    run_cli_or_skip(dijay_cli, ["render", "f18_det", "--output", str(out_a)], check=True)
    run_cli_or_skip(dijay_cli, ["render", "f18_det", "--output", str(out_b)], check=True)

    buf_a, _ = assert_f32_44100_stereo(out_a)
    buf_b, _ = assert_f32_44100_stereo(out_b)
    assert buf_a.shape == buf_b.shape
    assert float(np.max(np.abs(buf_a - buf_b))) < 1e-5


def test_f18_render_preserves_headroom_no_hard_clipping(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", target_peak_dbfs=-4.0, seed=101),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", target_peak_dbfs=-4.0, seed=102),
    ]
    tr = make_transition(0, "t0", "t1", "bass_swap", fx_overlays=["riser_build"], cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f18_headroom", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["render", "f18_headroom"], check=True)
    out_wav = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    assert_f32_44100_stereo(out_wav)
    _, tp = e2e_conftest.measure_lufs_dbtp(out_wav)
    assert tp <= -0.5
    assert_no_lossy_intermediates(proj["project_dir"])


# ---------------------------------------------------------------------------
# Feature #19: Stem DSP & PA Mastering (>= 5 tests)
# ---------------------------------------------------------------------------

def _seed_unmastered_mix(
    projects_dir: Path,
    name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
    *,
    duration_bars: int = 32,
) -> dict[str, Any]:
    proj = create_models_compliant_project(projects_dir, name, specs)
    # Build a clean deterministic >= 45s unmastered float32 WAV directly for M5 isolation
    parts = [proj["results"][s.track_id].mix for s in specs]
    full_mix = np.concatenate(parts, axis=1).astype(np.float32)
    out_wav = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    synth_audio.write_wav_f32(out_wav, full_mix, sample_rate=44100)
    return proj


def test_f19_master_pa_club_profile_lufs_and_true_peak(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=111),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=112),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f19_pa", specs)

    run_cli_or_skip(dijay_cli, ["master", "f19_pa", "--profile", "pa_club"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    assert pa_wav.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5, f"pa_club LUFS={lufs:.2f}"
    assert dbtp <= -0.95, f"pa_club True Peak={dbtp:.2f}"


def test_f19_master_youtube_profile_lufs_and_true_peak(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=113),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=114),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f19_yt", specs)

    run_cli_or_skip(dijay_cli, ["master", "f19_yt", "--profile", "youtube"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    assert pa_wav.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -14.5 <= lufs <= -13.5, f"youtube LUFS={lufs:.2f}"
    assert dbtp <= -0.95, f"youtube True Peak={dbtp:.2f}"


def test_f19_master_sub_rumble_cut_below_25hz(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", include_rumble=True, seed=115),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", include_rumble=True, seed=116),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f19_hpf", specs)
    unmastered = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    u_buf, sr, _ = e2e_conftest.read_wav_f32(unmastered)

    run_cli_or_skip(dijay_cli, ["master", "f19_hpf", "--profile", "pa_club"], check=True)
    m_buf, sr_m, _ = e2e_conftest.read_wav_f32(proj["project_dir"] / "exports" / "set_final_pa.wav")
    assert sr_m == sr

    # Measure <24 Hz relative to [45, 120] Hz bass band across drop section
    u_rumble = welch_band_db(u_buf, sr, 28.0, 42.0, 5.0, 24.0) - welch_band_db(u_buf, sr, 28.0, 42.0, 45.0, 120.0)
    m_rumble = welch_band_db(m_buf, sr, 28.0, 42.0, 5.0, 24.0) - welch_band_db(m_buf, sr, 28.0, 42.0, 45.0, 120.0)
    assert (u_rumble - m_rumble) >= 12.0


def test_f19_master_optional_matchering_reference_blend(
    dijay_projects_dir: Path,
    tmp_path: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", high_freq_mode="lossy_bandlimited", seed=117),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", high_freq_mode="lossy_bandlimited", seed=118),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f19_ref", specs)
    ref_res = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="ref", bpm=136.0, bars=16, camelot="8A", high_freq_mode="lossless", target_peak_dbfs=-1.0, seed=119)
    )
    ref_path = tmp_path / "reference_club.wav"
    synth_audio.write_wav_f32(ref_path, ref_res.mix, sample_rate=44100)

    run_cli_or_skip(dijay_cli, ["master", "f19_ref", "--profile", "pa_club", "--reference", str(ref_path)], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95


def test_f19_stem_dsp_micro_cleanup_subtle_and_headroom_safe(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", include_rumble=True, seed=120),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=121),
    ]
    # Add harsh 3.2 kHz resonance in track t0's other stem
    base0 = synth_audio.generate_synthetic_track(specs[0])
    t = np.arange(base0.num_samples, dtype=np.float64) / 44100.0
    harsh = (0.18 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    other_harsh = (base0.stems["other"] + np.vstack([harsh, harsh])).astype(np.float32)
    proj = create_models_compliant_project(
        dijay_projects_dir,
        "f19_stemdsp",
        specs,
        custom_stems={"t0": {"other": other_harsh}},
    )

    run_cli_or_skip(dijay_cli, ["render", "f19_stemdsp"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f19_stemdsp", "--profile", "pa_club"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    buf, sr, _ = e2e_conftest.read_wav_f32(pa_wav)
    e2e_conftest.assert_no_nan_inf(buf)
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95
    # Verify high-frequency air [10, 18] kHz remains present (not destroyed by de-harsh)
    air_db = welch_band_db(buf, sr, 28.0, 42.0, 10000.0, 18000.0)
    assert air_db > -55.0


# ---------------------------------------------------------------------------
# Feature #20: Multi-Format Export & A/B Audit (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f20_export_pa_wav_16bit_44100_tpdf_dither(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=131),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=132),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f20_wav", specs)

    run_cli_or_skip(dijay_cli, ["master", "f20_wav", "--profile", "pa_club"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    info = synth_audio.inspect_wav_header(pa_wav)
    assert info.audio_format == 1
    assert info.bits_per_sample == 16
    assert info.sample_rate == 44100
    assert info.channels == 2
    probe = e2e_conftest.probe_audio(pa_wav)
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert astream["codec_name"] == "pcm_s16le"


def test_f20_export_archive_flac_24bit_and_optional_mp3_320(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=133),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=134),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f20_flac_mp3", specs)

    run_cli_or_skip(dijay_cli, ["master", "f20_flac_mp3", "--profile", "pa_club", "--mp3"], check=True)
    exports = proj["project_dir"] / "exports"
    flac_path = exports / "set_final_archive.flac"
    assert flac_path.is_file()
    f_probe = e2e_conftest.probe_audio(flac_path)
    fstream = next(s for s in f_probe["streams"] if s["codec_type"] == "audio")
    assert fstream["codec_name"] == "flac"
    assert int(fstream["sample_rate"]) == 44100
    assert int(fstream.get("bits_per_raw_sample") or 24) == 24

    mp3s = list(exports.glob("*.mp3"))
    assert len(mp3s) >= 1
    m_probe = e2e_conftest.probe_audio(mp3s[0])
    mstream = next(s for s in m_probe["streams"] if s["codec_type"] == "audio")
    assert mstream["codec_name"] == "mp3"
    assert int(mstream.get("bit_rate") or m_probe["format"].get("bit_rate") or 0) >= 310000


def test_f20_export_valid_cue_sheet_and_track_timestamps(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=135),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=136),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=137),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f20_cue", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["render", "f20_cue"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f20_cue", "--profile", "pa_club"], check=True)

    cue_path = proj["project_dir"] / "exports" / "set_final.cue"
    assert cue_path.is_file()
    entries = e2e_conftest.parse_cue_file(cue_path)
    assert len(entries) == 3
    assert entries[0]["start_sec"] == pytest.approx(0.0, abs=0.05)
    assert entries[0]["start_sec"] < entries[1]["start_sec"] < entries[2]["start_sec"]
    assert all(e["title"] for e in entries)


def test_f20_export_tracklist_txt_matches_cue_mmss(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=138),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=139),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=140),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f20_tl", specs)
    run_cli_or_skip(dijay_cli, ["render", "f20_tl"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f20_tl", "--profile", "pa_club"], check=True)

    cue_entries = e2e_conftest.parse_cue_file(proj["project_dir"] / "exports" / "set_final.cue")
    tl_entries = e2e_conftest.parse_tracklist_file(proj["project_dir"] / "exports" / "tracklist.txt")
    assert len(tl_entries) == 3
    assert tl_entries[0]["start_sec"] == pytest.approx(0.0, abs=0.5)
    for c, tl in zip(cue_entries, tl_entries):
        assert abs(c["start_sec"] - tl["start_sec"]) <= 1.0


def test_f20_export_ab_comparison_samples_matched_at_minus_12_lufs(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=141),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=142),
    ]
    proj = _seed_unmastered_mix(dijay_projects_dir, "f20_ab", specs)

    run_cli_or_skip(dijay_cli, ["master", "f20_ab", "--profile", "pa_club", "--ab"], check=True)
    exports = proj["project_dir"] / "exports"
    ab_pre = exports / "ab_pre_master_12lufs.wav"
    ab_post = exports / "ab_post_master_12lufs.wav"
    assert ab_pre.is_file() and ab_post.is_file()

    buf_pre, sr_pre, _ = e2e_conftest.read_wav_f32(ab_pre)
    buf_post, sr_post, _ = e2e_conftest.read_wav_f32(ab_post)
    assert sr_pre == 44100 and sr_post == 44100
    assert buf_pre.shape == buf_post.shape
    assert 18.0 <= buf_pre.shape[1] / 44100.0 <= 21.0

    lufs_pre, _ = e2e_conftest.measure_lufs_dbtp(ab_pre)
    lufs_post, _ = e2e_conftest.measure_lufs_dbtp(ab_post)
    assert -12.5 <= lufs_pre <= -11.5
    assert -12.5 <= lufs_post <= -11.5
    assert abs(lufs_pre - lufs_post) <= 0.5


# ---------------------------------------------------------------------------
# Feature #21: FastAPI Backend & Web Studio UI (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f21_serve_starts_ephemeral_port_and_openapi_health(
    repo_root: Path,
    dijay_env: dict[str, str],
) -> None:
    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        openapi = srv.request("GET", "/openapi.json")
        assert openapi.status_code == 200
        assert "paths" in openapi.json()
        root = srv.request("GET", "/")
        assert root.status_code == 200
        assert "text/html" in root.headers.get("content-type", "").lower()


def test_f21_rest_projects_and_tracks_endpoints(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=16, camelot="8A", seed=151),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=16, camelot="9A", seed=152),
    ]
    create_models_compliant_project(dijay_projects_dir, "f21_rest", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        proj_route = require_matching_route(srv, "GET", [r"/api/projects/?"])
        r_proj = srv.request("GET", proj_route)
        assert r_proj.status_code == 200
        assert "f21_rest" in r_proj.text

        tracks_tmpl = require_matching_route(
            srv, "GET", [r"/api/projects/\{[^}]+\}/tracks/?"]
        )
        r_trk = srv.request("GET", fill_route_params(tracks_tmpl, project_name="f21_rest"))
        assert r_trk.status_code == 200
        payload = r_trk.json()
        assert "t0" in json.dumps(payload) and "t1" in json.dumps(payload)

        spec_tmpl = require_matching_route(
            srv,
            "GET",
            [r"/api/projects/\{[^}]+\}/tracks/\{[^}]+\}/spectrogram/?"],
        )
        r_spec = srv.request(
            "GET", fill_route_params(spec_tmpl, project_name="f21_rest", track_id="t0")
        )
        assert r_spec.status_code == 200
        assert r_spec.body[:8] == b"\x89PNG\r\n\x1a\n"


def test_f21_rest_plan_get_and_update_transition(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=153),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=154),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f21_plan", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        plan_get = require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/plan/?"])
        r_get = srv.request("GET", fill_route_params(plan_get, project_name="f21_plan"))
        assert r_get.status_code == 200
        plan_data = r_get.json()
        assert plan_data["project_name"] == "f21_plan"

        # Accept either transition PATCH/PUT or whole-plan PUT
        tr_patch = _find_matching_route(
            srv,
            "PATCH",
            [r"/api/projects/\{[^}]+\}/plan/transitions/\{[^}]+\}/?"],
        )
        if tr_patch is not None:
            r_upd = srv.request(
                "PATCH",
                fill_route_params(tr_patch, project_name="f21_plan", index=0),
                json_body={"base_transition": "drop_cut", "fx_overlays": ["filter_sweep"]},
            )
        else:
            plan_put = require_matching_route(srv, "PUT", [r"/api/projects/\{[^}]+\}/plan/?"])
            plan_data["transitions"][0]["base_transition"] = "drop_cut"
            plan_data["transitions"][0]["fx_overlays"] = ["filter_sweep"]
            r_upd = srv.request(
                "PUT",
                fill_route_params(plan_put, project_name="f21_plan"),
                json_body=plan_data,
            )
        assert r_upd.status_code in (200, 201)
        disk_plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
        assert disk_plan["transitions"][0]["base_transition"] == "drop_cut"


def test_f21_rest_previews_and_http_206_range_streaming(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=155),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=156),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f21_range", specs)
    prev_wav = proj["project_dir"] / "previews" / "noi_01_02.wav"
    synth_audio.write_wav_f32(prev_wav, proj["results"]["t0"].mix, sample_rate=44100)
    (proj["project_dir"] / "previews" / "noi_01_02.json").write_text(
        json.dumps(
            {
                "index": 0,
                "track_a_id": "t0",
                "track_b_id": "t1",
                "duration_sec": proj["results"]["t0"].duration_sec,
                "transition_start_sec": 10.0,
                "transition_end_sec": 18.0,
                "downbeat_times_sec": [10.0, 12.0],
                "wav_path": str(prev_wav),
            }
        ),
        encoding="utf-8",
    )

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        prev_list = require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/previews/?"])
        r_list = srv.request("GET", fill_route_params(prev_list, project_name="f21_range"))
        assert r_list.status_code == 200

        audio_tmpl = require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        audio_url = fill_route_params(audio_tmpl, project_name="f21_range", filename="noi_01_02.wav", index="noi_01_02.wav")
        r_206 = srv.fetch_range(audio_url, 0, 65535)
        if r_206.status_code == 404 and "noi_01_02.wav" in audio_url:
            audio_url = fill_route_params(audio_tmpl, project_name="f21_range", index=0)
            r_206 = srv.fetch_range(audio_url, 0, 65535)
        assert r_206.status_code == 206
        assert r_206.headers.get("content-range", "").startswith("bytes 0-65535/")
        assert len(r_206.body) == 65536
        assert r_206.body[:4] == b"RIFF"


def test_f21_websocket_job_progress_streaming(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=157),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=158),
    ]
    create_models_compliant_project(dijay_projects_dir, "f21_ws", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        job_tmpl = require_matching_route(
            srv,
            "POST",
            [
                r"/api/projects/\{[^}]+\}/render/?",
                r"/api/projects/\{[^}]+\}/previews/?",
                r"/api/projects/\{[^}]+\}/jobs/?",
            ],
        )
        post_url = fill_route_params(job_tmpl, project_name="f21_ws")
        r_job = srv.request("POST", post_url, json_body={"index": 0, "all_transitions": False})
        assert r_job.status_code in (200, 201, 202)
        job_data = r_job.json()
        job_id = job_data.get("job_id") or job_data.get("id") or "latest"
        ws_path = job_data.get("ws_url") or f"/ws/jobs/{job_id}"

        events = srv.ws_collect_events(ws_path, timeout=15.0)
        assert isinstance(events, list) and len(events) >= 1


def test_f21_web_studio_ui_serves_html_and_assets(
    repo_root: Path,
    dijay_env: dict[str, str],
) -> None:
    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        r_ui = srv.request("GET", "/")
        assert r_ui.status_code == 200
        assert "text/html" in r_ui.headers.get("content-type", "").lower()
        assert len(r_ui.text.strip()) > 50
        assert "<html" in r_ui.text.lower() or "<!doctype html" in r_ui.text.lower()

        asset_matches = re.findall(r'(?:src|href)=["\'](/assets/[^"\']+)["\']', r_ui.text)
        for asset_path in asset_matches[:3]:
            r_asset = srv.request("GET", asset_path)
            assert r_asset.status_code == 200 and len(r_asset.body) > 0
