"""Opaque-box Tier 4 Real-World Workloads & Feature #22 Tier 1 E2E Tests.

Derived strictly from ORIGINAL_REQUEST.md, AGENTS.md, PROJECT.md, and TEST_INFRA.md.
Zero private `dijay.*` imports; zero mocking/faking of `dijay`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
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

pytestmark = [pytest.mark.e2e]

EIGHT_YOUTUBE_URLS: tuple[str, ...] = (
    "https://www.youtube.com/watch?v=MjE3Yxrv5NY&list=LL&index=2",
    "https://www.youtube.com/watch?v=XwBa5tUBZvE",
    "https://www.youtube.com/watch?v=4H6lnWddaUk",
    "https://www.youtube.com/watch?v=jqf_PMAcMrc",
    "https://www.youtube.com/watch?v=CWrdJ1Yalz8",
    "https://www.youtube.com/watch?v=A2jn_O7JKjI",
    "https://www.youtube.com/watch?v=DXRwhieJMkc",
    "https://www.youtube.com/watch?v=exMOKY9eR2o",
)

MCP_TOOL_NAMES: tuple[str, ...] = (
    "dijay_list_tracks",
    "dijay_get_track_dossier",
    "dijay_check_pair",
    "dijay_suggest_order",
    "dijay_set_mix_plan",
    "dijay_update_transition",
    "dijay_render_preview",
    "dijay_qc_transition",
    "dijay_render_master",
)

_MISSING_GPU_DEP_MARKERS: tuple[str, ...] = (
    "no module named 'huggingface_hub'",
    "no module named 'torch'",
    "no module named 'torchaudio'",
    "no module named 'demucs'",
    "no module named 'audio_separator'",
    "no module named 'allin1'",
    "no module named 'faster_whisper'",
    "no module named 'einops'",
    "no module named 'omegaconf'",
    "no module named 'ml_collections'",
    "no module named 'natten'",
    "no module named 'madmom'",
)


# ---------------------------------------------------------------------------
# Local Opaque-Box Helpers (Stub/GPU Guards, Project Builders, DSP Oracles)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _is_unavailable_text(text: str) -> bool:
    low = text.lower()
    return (
        "is not available in this environment" in low
        or "not yet implemented" in low
        or "not implemented" in low
        or "notimplementederror" in low
        or any(marker in low for marker in _MISSING_GPU_DEP_MARKERS)
    )


def run_cli_or_skip(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = False,
    timeout: float = 240.0,
) -> e2e_conftest.CLIResult:
    """Invoke `dijay` CLI via public subprocess and apply TEST_INFRA skip/strict policy."""
    if args:
        dijay_cli.require_command(args[0])
    res = dijay_cli.run(args, env=env, timeout=timeout, check=False)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}"
        if _is_unavailable_text(combined):
            e2e_conftest._skip_or_fail_missing(
                f"`dijay {' '.join(args)}` unavailable/unimplemented: {res.stderr.strip()}"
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
    """Start `dijay serve` on an ephemeral port, gating unimplemented M6 stubs."""
    srv = e2e_conftest.DijayLiveServer(repo_root, dijay_env, startup_timeout=startup_timeout)
    try:
        with srv as active:
            yield active
    except RuntimeError as exc:
        if _is_unavailable_text(str(exc)):
            e2e_conftest._skip_or_fail_missing(str(exc))
        raise


def _find_matching_route(
    srv: e2e_conftest.DijayLiveServer,
    method: str,
    candidate_regexes: list[str],
) -> str | None:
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
    found = _find_matching_route(srv, method, candidate_regexes)
    if found is not None:
        return found
    e2e_conftest._skip_or_fail_missing(
        f"API route `{method.upper()}` matching {candidate_regexes} not implemented yet (M6)"
    )
    raise AssertionError("unreachable")


def fill_route_params(template: str, **values: Any) -> str:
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


def _build_schema_args(tool_schema: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    if not props:
        return candidates
    return {k: v for k, v in candidates.items() if k in props}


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


def _bar_labels_for_result(res: synth_audio.SyntheticTrackResult) -> list[str]:
    n_bars = len(res.downbeat_times_sec)
    labels = ["verse"] * n_bars
    for seg in res.segments:
        for b in range(int(seg["start_bar"]), min(n_bars, int(seg["end_bar"]))):
            labels[b] = str(seg["label"])
    return labels


def make_transition(
    index: int,
    a_id: str,
    b_id: str,
    base_transition: str,
    *,
    fx_overlays: list[Any] | None = None,
    cue_out_bar: int = 21,
    cue_in_bar: int = 1,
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
    write_mix_plan: bool = True,
) -> dict[str, Any]:
    """Create a complete synthetic project strictly conforming to `models.py` schemas."""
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
            for sname, sbuf in custom_stems[spec.track_id].items():
                res.stems[sname] = sbuf.astype(np.float32)
            res.mix = (
                res.stems["drums"]
                + res.stems["bass"]
                + res.stems["vocals"]
                + res.stems["other"]
            ).astype(np.float32)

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
        title = f"Synthetic {spec.track_id} ({res.effective_bpm:.0f} BPM)"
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
        _write_json(cache_dir / "audit.json", audit)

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
            "energy_avg_db": -14.5 + (res.effective_bpm - 128.0) * 0.25,
            "energy_peak_db": -7.5 + (res.effective_bpm - 128.0) * 0.25,
            "bars": bars_models,
            "vocal_beat_rms_db": vocal_beat_rms_db,
            "words": words_models,
            "apollo_applied": False,
            "stem_preset": "pro_hybrid",
            "stems_dir": str(stems_dir),
            "analyzed_at": now_iso,
        }
        _write_json(analysis_dir / "structure.json", structure_data)
        _write_json(
            analysis_dir / "harmony.json",
            {
                "track_id": spec.track_id,
                "musical_key": musical_key,
                "camelot": spec.camelot,
                "key_strength": 0.9,
            },
        )
        _write_json(
            analysis_dir / "vocal_map.json",
            {
                "track_id": spec.track_id,
                "vocal_beat_rms_db": vocal_beat_rms_db,
                "vocal_active_bars": [b + 1 for b in res.vocal_active_bars],
                "vocal_quiet_bars": [b + 1 for b in res.vocal_quiet_bars],
            },
        )
        _write_json(
            analysis_dir / "lyrics.json",
            {"track_id": spec.track_id, "language": "vi", "words": words_models},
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
            "energy_avg_db": structure_data["energy_avg_db"],
            "energy_peak_db": structure_data["energy_peak_db"],
            "warnings": [],
            "segments": segments_models,
            "clean_entry_cues": entry_cues[:6],
            "clean_exit_cues": exit_cues[:6],
            "hook_words": words_models[:4],
            "vocal_summary": "Synthetic Vietmix/Vinahouse phrase structure",
        }
        _write_json(analysis_dir / "dossier.json", dossier)

        tracks_dict[spec.track_id] = {
            "track_id": spec.track_id,
            "status": "analyzed",
            "meta": meta,
            "audit": audit,
            "analysis_sha256": sha,
            "excluded": False,
            "exclude_reason": None,
        }

    _write_json(p_dir / "raw" / "track_meta.json", raw_meta_dict)

    order = track_order if track_order is not None else [s.track_id for s in specs]
    if transitions is None:
        transitions = []
        for idx in range(max(0, len(order) - 1)):
            ra = results_by_id[order[idx]]
            rb = results_by_id[order[idx + 1]]
            target_bpm = round(rb.effective_bpm, 2)
            cue_out = max(1, min(len(ra.downbeat_times_sec) - 4, 21))
            transitions.append(
                make_transition(
                    idx,
                    order[idx],
                    order[idx + 1],
                    "bass_swap" if idx % 2 == 0 else "drop_cut",
                    cue_out_bar=cue_out,
                    cue_in_bar=1,
                    transition_bars=4,
                    target_bpm=target_bpm,
                    bpm_a=ra.effective_bpm,
                    bpm_b=rb.effective_bpm,
                )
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
        _write_json(mix_plan_path, mix_plan)

    project_state = {
        "schema_version": "1.0",
        "project_name": project_name,
        "created_at": now_iso,
        "updated_at": now_iso,
        "tracks": tracks_dict,
        "mix_plan_path": str(mix_plan_path) if write_mix_plan else None,
        "last_export": None,
    }
    _write_json(p_dir / "project.json", project_state)

    return {
        "project_dir": p_dir,
        "project_json": p_dir / "project.json",
        "mix_plan_json": mix_plan_path,
        "results": results_by_id,
        "shas": shas_by_id,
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
# Feature #22 Tier 1 Tests: Real-World 8-URL Validation & R3 Filter (>= 5)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f22_r3_clustering_and_filter_report_schema(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="vh_128", bpm=128.0, bars=16, camelot="8A", seed=501),
        synth_audio.SyntheticTrackSpec(track_id="vh_130", bpm=130.0, bars=16, camelot="9A", seed=502),
        synth_audio.SyntheticTrackSpec(track_id="vh_134", bpm=134.0, bars=16, camelot="10A", seed=503),
        synth_audio.SyntheticTrackSpec(track_id="vh_136", bpm=136.0, bars=16, camelot="10B", seed=504),
        synth_audio.SyntheticTrackSpec(track_id="vh_138", bpm=138.0, bars=16, camelot="11A", seed=505),
        synth_audio.SyntheticTrackSpec(track_id="out_ballad_92", bpm=92.0, bars=16, camelot="8A", seed=506),
        synth_audio.SyntheticTrackSpec(track_id="out_deep_115", bpm=115.0, bars=16, camelot="5A", seed=507),
        synth_audio.SyntheticTrackSpec(track_id="out_hard_158", bpm=158.0, bars=16, camelot="6A", seed=508),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22_r3_8", specs, write_mix_plan=False)

    run_cli_or_skip(dijay_cli, ["plan", "f22_r3_8", "--mode", "peak_party", "--exclude-outliers"], check=True)

    plan = _load_json(proj["mix_plan_json"])
    kept_expected = {"vh_128", "vh_130", "vh_134", "vh_136", "vh_138"}
    outliers_expected = {"out_ballad_92", "out_deep_115", "out_hard_158"}

    assert set(plan["track_order"]).issubset(kept_expected)
    assert len(plan["track_order"]) >= 4
    assert set(plan["track_order"]).isdisjoint(outliers_expected)

    excluded_map = {ex["track_id"]: ex for ex in plan["excluded_tracks"]}
    assert outliers_expected.issubset(excluded_map.keys())
    for oid in outliers_expected:
        assert excluded_map[oid].get("reason")
        assert excluded_map[oid].get("bpm") is not None

    for tr in plan["transitions"]:
        assert abs(float(tr["bpm_stretch_a_pct"])) <= 6.0
        assert abs(float(tr["bpm_stretch_b_pct"])) <= 6.0

    r3_json = proj["project_dir"] / "r3_filter_report.json"
    r3_md = proj["project_dir"] / "r3_filter_report.md"
    assert r3_json.is_file() or r3_md.is_file()
    if r3_json.is_file():
        report = _load_json(r3_json)
        rep_text = json.dumps(report)
        for oid in outliers_expected:
            assert oid in rep_text
    if r3_md.is_file():
        md_text = r3_md.read_text(encoding="utf-8")
        assert len(md_text.strip()) > 30
        for oid in outliers_expected:
            assert oid in md_text


@pytest.mark.tier1
def test_f22_eight_track_ingest_audit_and_float32_decode(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "eight_sources"
    src_dir.mkdir(parents=True, exist_ok=True)
    source_paths: list[str] = []

    # 2 lossless WAVs
    for idx in (1, 2):
        out = synth_audio.write_synthetic_track(
            src_dir,
            synth_audio.SyntheticTrackSpec(track_id=f"ll_{idx}", bpm=134.0 + idx, bars=4, high_freq_mode="lossless", seed=600 + idx),
            write_stems=False,
        )
        source_paths.append(str(out["track_path"]))

    # 2 high-320 tracks (MP3 320k when ffmpeg present, else high_320 WAV)
    for idx in (3, 4):
        out = synth_audio.write_synthetic_track(
            src_dir,
            synth_audio.SyntheticTrackSpec(track_id=f"h320_{idx}", bpm=134.0 + idx, bars=4, high_freq_mode="high_320", seed=600 + idx),
            write_stems=False,
        )
        if synth_audio.has_ffmpeg():
            mp3_p = synth_audio.transcode_with_ffmpeg(out["track_path"], src_dir / f"h320_{idx}.mp3", "mp3", bitrate="320k")
            source_paths.append(str(mp3_p))
        else:
            source_paths.append(str(out["track_path"]))

    # 2 lossy bandlimited tracks (15 kHz cutoff)
    for idx in (5, 6):
        out = synth_audio.write_synthetic_track(
            src_dir,
            synth_audio.SyntheticTrackSpec(track_id=f"lossy_{idx}", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited", seed=600 + idx),
            write_stems=False,
        )
        source_paths.append(str(out["track_path"]))

    # 2 hot/clipped tracks (+3.5 dBTP and hard flat-top)
    hot_p = synth_audio.generate_hot_clipped_f32(src_dir / "hot_7.wav", true_peak_dbtp=3.5, duration_sec=2.0)
    flat_p = synth_audio.generate_hard_clipped_flat_top(src_dir / "flat_8.wav", consecutive_samples=16, duration_sec=2.0)
    source_paths.extend([str(hot_p), str(flat_p)])

    assert len(source_paths) == 8
    dijay_cli.run(["init", "f22_eight_ingest"], check=True)
    dijay_cli.run(["add", "f22_eight_ingest", *source_paths], check=True)

    proj_dir = dijay_projects_dir / "f22_eight_ingest"
    state = _load_json(proj_dir / "project.json")
    meta_map = _load_json(proj_dir / "raw" / "track_meta.json")
    assert len(state["tracks"]) == 8
    assert len(meta_map) == 8

    tiers_seen: set[str] = set()
    clip_warns = 0
    for tid, rec in state["tracks"].items():
        sha = rec["meta"]["sha256"]
        audit = _load_json(proj_dir / "cache" / sha / "audit.json")
        tiers_seen.add(audit["source_tier"])
        if audit["warning_clipping"]:
            clip_warns += 1

        png_path = proj_dir / "cache" / sha / "spectrogram.png"
        assert png_path.is_file()
        w, h = e2e_conftest.read_png_size(png_path)
        assert w >= 1280 and h >= 720

        dec_path = proj_dir / "decoded" / f"{tid}.wav"
        buf, sr = assert_f32_44100_stereo(dec_path)
        assert buf.shape[1] > sr
        assert float(audit["decoded_true_peak_dbtp"]) <= -3.95
        _, meas_tp = e2e_conftest.measure_lufs_dbtp(dec_path)
        assert meas_tp <= -3.9

    assert "lossless_verified" in tiers_seen
    assert "lossy_stream" in tiers_seen
    assert clip_warns >= 2
    assert_no_lossy_intermediates(proj_dir)


@pytest.mark.tier1
def test_f22_offline_pilot_8tracks_raw_audit_decode_integrity(repo_root: Path) -> None:
    pilot_dir = repo_root / "projects" / "pilot_8tracks"
    proj_json = pilot_dir / "project.json"
    meta_json = pilot_dir / "raw" / "track_meta.json"
    if not pilot_dir.is_dir() or not proj_json.is_file() or not meta_json.is_file():
        e2e_conftest._skip_or_fail_missing("projects/pilot_8tracks not present on disk for offline F22 check")

    state = _load_json(proj_json)
    meta_map = _load_json(meta_json)
    tracks = state.get("tracks", {})
    assert len(tracks) == 8, f"Expected 8 tracks in pilot_8tracks, found {len(tracks)}"
    assert len(meta_map) == 8

    for tid, rec in tracks.items():
        meta = rec["meta"]
        sha = meta["sha256"]
        assert meta["source_type"] == "youtube"
        fmt_id = str(meta.get("format_id", ""))
        assert "drc" not in fmt_id.lower(), f"DRC format detected in {tid}: {fmt_id}"

        raw_path = pilot_dir / meta["raw_path"]
        assert raw_path.is_file(), f"Missing raw container for {tid}"

        audit_path = pilot_dir / "cache" / sha / "audit.json"
        spec_path = pilot_dir / "cache" / sha / "spectrogram.png"
        assert audit_path.is_file(), f"Missing audit.json for {tid}"
        assert spec_path.is_file(), f"Missing spectrogram.png for {tid}"
        w, h = e2e_conftest.read_png_size(spec_path)
        assert w >= 1280 and h >= 720

        audit = _load_json(audit_path)
        assert float(audit["decoded_true_peak_dbtp"]) <= -3.9
        assert int(audit["decoded_sample_rate_hz"]) == 44100
        assert "FLOAT" in str(audit["decoded_subtype"]).upper()

        dec_path = pilot_dir / "decoded" / f"{tid}.wav"
        assert dec_path.is_file(), f"Missing decoded WAV for {tid}"
        hdr = synth_audio.inspect_wav_header(dec_path)
        assert hdr.sample_rate == 44100
        assert hdr.channels == 2
        assert hdr.bits_per_sample == 32
        probe = e2e_conftest.probe_audio(dec_path)
        astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        assert astream["codec_name"] == "pcm_f32le"


@pytest.mark.tier1
def test_f22_cluster_previews_and_qc_all_pass(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="c1", bpm=130.0, bars=32, camelot="8A", seed=621),
        synth_audio.SyntheticTrackSpec(track_id="c2", bpm=132.0, bars=32, camelot="9A", seed=622),
        synth_audio.SyntheticTrackSpec(track_id="c3", bpm=136.0, bars=32, camelot="10A", seed=623),
        synth_audio.SyntheticTrackSpec(track_id="c4", bpm=138.0, bars=32, camelot="10B", seed=624),
    ]
    transitions = [
        make_transition(0, "c1", "c2", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=132.0, bpm_a=130.0, bpm_b=132.0),
        make_transition(1, "c2", "c3", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0, bpm_a=132.0, bpm_b=136.0),
        make_transition(2, "c3", "c4", "bass_swap", fx_overlays=["filter_sweep"], cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22_cluster_qc", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["preview", "f22_cluster_qc", "--all", "--qc"], check=True)
    previews_dir = proj["project_dir"] / "previews"

    for idx in range(3):
        wav, meta_p = locate_preview_files(previews_dir, idx)
        buf, sr = assert_f32_44100_stereo(wav)
        dur = buf.shape[1] / float(sr)
        assert 20.0 <= dur <= 50.0
        meta = _load_json(meta_p)
        assert meta["index"] == idx

        qc_p, plot_p = locate_qc_files(previews_dir, idx)
        qc = _load_json(qc_p)
        assert qc["passed"] is True, f"Transition {idx} failed QC: {qc}"
        assert qc["issues"] == []
        assert qc["beat_offset_ms"] < 5.0
        assert qc["true_peak_dbtp"] <= 0.0
        assert plot_p.is_file() and e2e_conftest.read_png_size(plot_p)[0] >= 400


@pytest.mark.tier1
def test_f22_cluster_pa_master_and_export_artifacts(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="m1", bpm=130.0, bars=32, camelot="8A", seed=631),
        synth_audio.SyntheticTrackSpec(track_id="m2", bpm=132.0, bars=32, camelot="9A", seed=632),
        synth_audio.SyntheticTrackSpec(track_id="m3", bpm=136.0, bars=32, camelot="10A", seed=633),
        synth_audio.SyntheticTrackSpec(track_id="m4", bpm=138.0, bars=32, camelot="10B", seed=634),
    ]
    transitions = [
        make_transition(0, "m1", "m2", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=132.0, bpm_a=130.0, bpm_b=132.0),
        make_transition(1, "m2", "m3", "drop_cut", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0, bpm_a=132.0, bpm_b=136.0),
        make_transition(2, "m3", "m4", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22_cluster_exp", specs, transitions=transitions)

    run_cli_or_skip(dijay_cli, ["render", "f22_cluster_exp"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f22_cluster_exp", "--profile", "pa_club", "--ab"], check=True)

    exports = proj["project_dir"] / "exports"
    pa_wav = exports / "set_final_pa.wav"
    flac_path = exports / "set_final_archive.flac"
    cue_path = exports / "set_final.cue"
    tl_path = exports / "tracklist.txt"
    ab_pre = exports / "ab_pre_master_12lufs.wav"
    ab_post = exports / "ab_post_master_12lufs.wav"

    for p in (pa_wav, flac_path, cue_path, tl_path, ab_pre, ab_post):
        assert p.is_file(), f"Missing export artifact: {p}"

    hdr = synth_audio.inspect_wav_header(pa_wav)
    assert hdr.audio_format == 1 and hdr.bits_per_sample == 16 and hdr.sample_rate == 44100 and hdr.channels == 2
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5, f"pa_club LUFS={lufs:.2f}"
    assert dbtp <= -0.95, f"pa_club True Peak={dbtp:.2f}"

    f_probe = e2e_conftest.probe_audio(flac_path)
    fstream = next(s for s in f_probe["streams"] if s["codec_type"] == "audio")
    assert fstream["codec_name"] == "flac" and int(fstream["sample_rate"]) == 44100

    cue_entries = e2e_conftest.parse_cue_file(cue_path)
    tl_entries = e2e_conftest.parse_tracklist_file(tl_path)
    assert len(cue_entries) == 4 and len(tl_entries) == 4
    assert cue_entries[0]["start_sec"] == pytest.approx(0.0, abs=0.05)

    lufs_pre, _ = e2e_conftest.measure_lufs_dbtp(ab_pre)
    lufs_post, _ = e2e_conftest.measure_lufs_dbtp(ab_post)
    assert -12.5 <= lufs_pre <= -11.5
    assert -12.5 <= lufs_post <= -11.5
    assert abs(lufs_pre - lufs_post) <= 0.5


# ---------------------------------------------------------------------------
# Tier 4 Real-World Application Scenarios (>= 8 non-network scenarios)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_tier4_scenario1_end_to_end_local_nonstop_club_set(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    """Scenario 1: 4 synthetic Vietmix/Vinahouse tracks (130-138 BPM) full CLI pipeline."""
    src_dir = tmp_path / "s1_src"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="s1_t1", bpm=130.0, bars=32, camelot="8A", seed=701),
        synth_audio.SyntheticTrackSpec(track_id="s1_t2", bpm=132.0, bars=32, camelot="9A", seed=702),
        synth_audio.SyntheticTrackSpec(track_id="s1_t3", bpm=136.0, bars=32, camelot="10A", seed=703),
        synth_audio.SyntheticTrackSpec(track_id="s1_t4", bpm=138.0, bars=32, camelot="10B", seed=704),
    ]
    wavs = [
        str(synth_audio.write_synthetic_track(src_dir, sp, write_stems=False)["track_path"])
        for sp in specs
    ]

    dijay_cli.run(["init", "t4_s1_club"], check=True)
    dijay_cli.run(["add", "t4_s1_club", *wavs], check=True)
    dijay_cli.run(["audit", "t4_s1_club"], check=True)

    proj_dir = dijay_projects_dir / "t4_s1_club"
    state = _load_json(proj_dir / "project.json")
    assert len(state["tracks"]) == 4
    for tid in state["tracks"]:
        assert_f32_44100_stereo(proj_dir / "decoded" / f"{tid}.wav")

    run_cli_or_skip(dijay_cli, ["enhance", "t4_s1_club", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True, timeout=300.0)
    run_cli_or_skip(dijay_cli, ["analyze", "t4_s1_club", "--mode", "local_cpu"], check=True, timeout=300.0)
    run_cli_or_skip(dijay_cli, ["plan", "t4_s1_club", "--mode", "peak_party"], check=True)
    run_cli_or_skip(dijay_cli, ["preview", "t4_s1_club", "--all", "--qc"], check=True)
    run_cli_or_skip(dijay_cli, ["render", "t4_s1_club"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "t4_s1_club", "--profile", "pa_club", "--ab"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    assert len(plan["track_order"]) == 4
    assert len(plan["transitions"]) == 3

    previews_dir = proj_dir / "previews"
    for idx in range(3):
        locate_preview_files(previews_dir, idx)
        qc_p, _ = locate_qc_files(previews_dir, idx)
        qc = _load_json(qc_p)
        assert qc["passed"] is True
        assert qc["beat_offset_ms"] < 5.0

    exports = proj_dir / "exports"
    assert_f32_44100_stereo(exports / "mix_unmastered_f32.wav")
    pa_wav = exports / "set_final_pa.wav"
    assert pa_wav.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95
    assert (exports / "set_final_archive.flac").is_file()
    assert len(e2e_conftest.parse_cue_file(exports / "set_final.cue")) == 4
    assert len(e2e_conftest.parse_tracklist_file(exports / "tracklist.txt")) == 4
    assert_no_lossy_intermediates(proj_dir)


@pytest.mark.tier4
def test_tier4_scenario2_mixed_quality_forensic_restoration_and_headroom_rescue(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    """Scenario 2: Lossless WAV + 15kHz fake-320 + +3.5 dBTP clipped -> audit, rescue, Apollo/stems."""
    src_dir = tmp_path / "s2_src"
    ll_out = synth_audio.write_synthetic_track(
        src_dir,
        synth_audio.SyntheticTrackSpec(track_id="s2_lossless", bpm=136.0, bars=4, high_freq_mode="lossless", seed=711),
        write_stems=False,
    )
    fake_out = synth_audio.write_synthetic_track(
        src_dir,
        synth_audio.SyntheticTrackSpec(track_id="s2_fake320", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited", seed=712),
        write_stems=False,
    )
    fake_src = (
        synth_audio.transcode_with_ffmpeg(fake_out["track_path"], src_dir / "s2_fake320.mp3", "mp3", bitrate="320k")
        if synth_audio.has_ffmpeg()
        else fake_out["track_path"]
    )
    hot_wav = synth_audio.generate_hot_clipped_f32(src_dir / "s2_hot35.wav", true_peak_dbtp=3.5, duration_sec=4.0)

    dijay_cli.run(["init", "t4_s2_forensic"], check=True)
    dijay_cli.run(["add", "t4_s2_forensic", str(ll_out["track_path"]), str(fake_src), str(hot_wav)], check=True)

    proj_dir = dijay_projects_dir / "t4_s2_forensic"
    state = _load_json(proj_dir / "project.json")
    assert len(state["tracks"]) == 3

    by_title = {rec["meta"]["title"]: (tid, rec) for tid, rec in state["tracks"].items()}
    ll_tid, ll_rec = next((tid, rec) for title, (tid, rec) in by_title.items() if "s2_lossless" in title)
    fk_tid, fk_rec = next((tid, rec) for title, (tid, rec) in by_title.items() if "s2_fake320" in title)
    ht_tid, ht_rec = next((tid, rec) for title, (tid, rec) in by_title.items() if "s2_hot35" in title)

    assert ll_rec["audit"]["source_tier"] == "lossless_verified"
    assert ll_rec["audit"]["needs_apollo"] is False
    assert ll_rec["audit"]["spectral_cutoff_hz"] >= 20500.0

    assert fk_rec["audit"]["source_tier"] == "lossy_stream"
    assert fk_rec["audit"]["needs_apollo"] is True
    assert fk_rec["audit"]["spectral_cutoff_hz"] < 19000.0

    assert ht_rec["audit"]["warning_clipping"] is True
    assert ht_rec["audit"]["true_peak_dbtp"] > 2.0

    for tid in (ll_tid, fk_tid, ht_tid):
        dec_wav = proj_dir / "decoded" / f"{tid}.wav"
        assert_f32_44100_stereo(dec_wav)
        _, tp = e2e_conftest.measure_lufs_dbtp(dec_wav)
        assert tp <= -3.9

    run_cli_or_skip(dijay_cli, ["enhance", "t4_s2_forensic", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True, timeout=300.0)

    ll_sha = ll_rec["meta"]["sha256"]
    fk_sha = fk_rec["meta"]["sha256"]
    assert not (proj_dir / "cache" / ll_sha / "apollo.wav").exists()
    assert (proj_dir / "cache" / fk_sha / "apollo.wav").is_file()

    for tid, rec in state["tracks"].items():
        sha = rec["meta"]["sha256"]
        dec_buf, _ = assert_f32_44100_stereo(proj_dir / "decoded" / f"{tid}.wav")
        for stem in ("drums", "bass", "vocals", "other"):
            s_buf, _ = assert_f32_44100_stereo(proj_dir / "cache" / sha / "stems" / f"{stem}.wav")
            assert s_buf.shape == dec_buf.shape


@pytest.mark.tier4
def test_tier4_scenario3_r3_outlier_filtering_and_peak_party_bpm_clustering(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    """Scenario 3: 4 club tracks (130..138 BPM) + 116 Deephouse + 156 Hardstyle -> R3 filter + plan + QC."""
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="club_130", bpm=130.0, bars=32, camelot="8A", seed=721),
        synth_audio.SyntheticTrackSpec(track_id="club_132", bpm=132.0, bars=32, camelot="9A", seed=722),
        synth_audio.SyntheticTrackSpec(track_id="club_136", bpm=136.0, bars=32, camelot="10A", seed=723),
        synth_audio.SyntheticTrackSpec(track_id="club_138", bpm=138.0, bars=32, camelot="11A", seed=724),
        synth_audio.SyntheticTrackSpec(track_id="deep_116", bpm=116.0, bars=32, camelot="5A", seed=725),
        synth_audio.SyntheticTrackSpec(track_id="hard_156", bpm=156.0, bars=32, camelot="6A", seed=726),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "t4_s3_r3", specs, write_mix_plan=False)

    run_cli_or_skip(dijay_cli, ["plan", "t4_s3_r3", "--mode", "peak_party", "--exclude-outliers"], check=True)
    plan = _load_json(proj["mix_plan_json"])

    assert set(plan["track_order"]) == {"club_130", "club_132", "club_136", "club_138"}
    excluded_ids = {ex["track_id"] for ex in plan["excluded_tracks"]}
    assert {"deep_116", "hard_156"}.issubset(excluded_ids)
    for ex in plan["excluded_tracks"]:
        assert ex.get("reason")
        assert ex.get("bpm") is not None

    for tr in plan["transitions"]:
        assert abs(float(tr["bpm_stretch_a_pct"])) <= 6.0
        assert abs(float(tr["bpm_stretch_b_pct"])) <= 6.0

    assert (proj["project_dir"] / "r3_filter_report.json").is_file() or (proj["project_dir"] / "r3_filter_report.md").is_file()

    run_cli_or_skip(dijay_cli, ["preview", "t4_s3_r3", "--all", "--qc"], check=True)
    for idx in range(len(plan["transitions"])):
        qc_p, _ = locate_qc_files(proj["project_dir"] / "previews", idx)
        qc = _load_json(qc_p)
        assert qc["passed"] is True


@pytest.mark.tier4
def test_tier4_scenario4_mcp_director_workflow_with_clash_remediation(
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    """Scenario 4: 9-tool dijay-mcp loop: inspect -> deliberate clash -> QC detect -> remediate -> re-QC pass -> master."""
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="d_a", bpm=134.0, bars=32, camelot="8A", seed=731),
        synth_audio.SyntheticTrackSpec(track_id="d_b", bpm=136.0, bars=32, camelot="9A", seed=732),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "t4_s4_mcp", specs, write_mix_plan=False)

    with e2e_conftest.DijayMCPClient(e2e_conftest.mcp_stdio_params(dijay_env), timeout=120.0) as client:
        tools = {name: client.require_tool(name) for name in MCP_TOOL_NAMES}

        r_list = client.call_tool("dijay_list_tracks", _build_schema_args(tools["dijay_list_tracks"], {"project": "t4_s4_mcp"}))
        assert not r_list.is_error, r_list.text
        assert "d_a" in r_list.text and "d_b" in r_list.text

        r_dos = client.call_tool("dijay_get_track_dossier", _build_schema_args(tools["dijay_get_track_dossier"], {"project": "t4_s4_mcp", "track_id": "d_a"}))
        assert not r_dos.is_error, r_dos.text
        assert isinstance(r_dos.data, dict) and "segments" in r_dos.data

        pair_props = tools["dijay_check_pair"].get("inputSchema", {}).get("properties", {})
        pair_args: dict[str, Any] = {"project": "t4_s4_mcp"}
        if "track_a" in pair_props and "track_b" in pair_props:
            pair_args["track_a"] = "d_a"
            pair_args["track_b"] = "d_b"
        else:
            pair_args["track_a_id"] = "d_a"
            pair_args["track_b_id"] = "d_b"
        r_pair = client.call_tool("dijay_check_pair", pair_args)
        assert not r_pair.is_error, r_pair.text

        r_ord = client.call_tool("dijay_suggest_order", _build_schema_args(tools["dijay_suggest_order"], {"project": "t4_s4_mcp", "mode": "peak_party"}))
        assert not r_ord.is_error, r_ord.text

        # Submit deliberate vocal-clashing transition across vocal-active verse bars (9..12)
        clashing_plan = {
            "project_name": "t4_s4_mcp",
            "mode": "peak_party",
            "track_order": ["d_a", "d_b"],
            "transitions": [
                {
                    "index": 0,
                    "track_a_id": "d_a",
                    "track_b_id": "d_b",
                    "base_transition": "drop_cut",
                    "fx_overlays": [
                        {
                            "fx_type": "vocal_echo_out",
                            "params": {"wet_level": 0.95, "feedback": 0.85, "delay_beats": 0.5, "grab_beats": 2.0},
                        }
                    ],
                    "cue_out_bar": 9,
                    "cue_in_bar": 9,
                    "transition_bars": 4,
                    "target_bpm": 136.0,
                    "bpm_stretch_a_pct": 1.493,
                    "bpm_stretch_b_pct": 0.0,
                }
            ],
            "excluded_tracks": [],
        }
        set_props = tools["dijay_set_mix_plan"].get("inputSchema", {}).get("properties", {})
        set_args: dict[str, Any] = {"project": "t4_s4_mcp"}
        set_args["plan" if "plan" in set_props else "mix_plan"] = clashing_plan
        r_set = client.call_tool("dijay_set_mix_plan", set_args)
        assert not r_set.is_error, r_set.text

        r_prev_bad = client.call_tool("dijay_render_preview", _build_schema_args(tools["dijay_render_preview"], {"project": "t4_s4_mcp", "index": 0}))
        assert not r_prev_bad.is_error, r_prev_bad.text
        r_qc_bad = client.call_tool("dijay_qc_transition", _build_schema_args(tools["dijay_qc_transition"], {"project": "t4_s4_mcp", "index": 0}))
        assert not r_qc_bad.is_error, r_qc_bad.text
        assert isinstance(r_qc_bad.data, dict) and r_qc_bad.data["passed"] is False

        # Remediate via dijay_update_transition onto vocal-quiet downbeat cues
        upd_args = _build_schema_args(
            tools["dijay_update_transition"],
            {
                "project": "t4_s4_mcp",
                "index": 0,
                "transition_index": 0,
                "base_transition": "bass_swap",
                "fx_overlays": [],
                "cue_out_bar": 21,
                "cue_in_bar": 21,
                "transition_bars": 4,
            },
        )
        r_upd = client.call_tool("dijay_update_transition", upd_args)
        assert not r_upd.is_error, r_upd.text

        r_prev_ok = client.call_tool("dijay_render_preview", _build_schema_args(tools["dijay_render_preview"], {"project": "t4_s4_mcp", "index": 0}))
        assert not r_prev_ok.is_error, r_prev_ok.text
        r_qc_ok = client.call_tool("dijay_qc_transition", _build_schema_args(tools["dijay_qc_transition"], {"project": "t4_s4_mcp", "index": 0}))
        assert not r_qc_ok.is_error, r_qc_ok.text
        assert r_qc_ok.data["passed"] is True
        assert r_qc_ok.data["beat_offset_ms"] < 5.0

        r_mast = client.call_tool("dijay_render_master", _build_schema_args(tools["dijay_render_master"], {"project": "t4_s4_mcp", "profile": "pa_club"}))
        assert not r_mast.is_error, r_mast.text

    exports = proj["project_dir"] / "exports"
    pa_wav = exports / "set_final_pa.wav"
    assert pa_wav.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95
    assert (exports / "set_final.cue").is_file()
    assert (exports / "tracklist.txt").is_file()


@pytest.mark.tier4
def test_tier4_scenario5_web_studio_api_ws_range_and_youtube_export(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    """Scenario 5: `dijay serve` REST + WebSocket progress + HTTP 206 Range + isolated PATCH/re-render + youtube export."""
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="w0", bpm=132.0, bars=32, camelot="8A", seed=741),
        synth_audio.SyntheticTrackSpec(track_id="w1", bpm=134.0, bars=32, camelot="9A", seed=742),
        synth_audio.SyntheticTrackSpec(track_id="w2", bpm=136.0, bars=32, camelot="10A", seed=743),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "t4_s5_web", specs)

    # Seed initial previews for both transitions so Range & isolated delta can be verified
    for idx in (0, 1):
        wav_p = proj["project_dir"] / "previews" / f"noi_{idx + 1:02d}_{idx + 2:02d}.wav"
        synth_audio.write_wav_f32(wav_p, proj["results"][f"w{idx}"].mix, sample_rate=44100)
        _write_json(
            proj["project_dir"] / "previews" / f"noi_{idx + 1:02d}_{idx + 2:02d}.json",
            {
                "index": idx,
                "track_a_id": f"w{idx}",
                "track_b_id": f"w{idx + 1}",
                "duration_sec": proj["results"][f"w{idx}"].duration_sec,
                "transition_start_sec": 10.0,
                "transition_end_sec": 18.0,
                "downbeat_times_sec": [10.0, 12.0],
                "wav_path": str(wav_p),
            },
        )
    peer_wav = proj["project_dir"] / "previews" / "noi_02_03.wav"
    peer_sha_before = synth_audio.sha256_file(peer_wav)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        r_ui = srv.request("GET", "/")
        assert r_ui.status_code == 200
        assert "text/html" in r_ui.headers.get("content-type", "").lower()

        proj_route = require_matching_route(srv, "GET", [r"/api/projects/?"])
        assert "t4_s5_web" in srv.request("GET", proj_route).text

        tracks_tmpl = require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/tracks/?"])
        r_trks = srv.request("GET", fill_route_params(tracks_tmpl, project_name="t4_s5_web"))
        assert r_trks.status_code == 200 and "w0" in r_trks.text

        # HTTP 206 Range streaming
        audio_tmpl = require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        audio_url = fill_route_params(audio_tmpl, project_name="t4_s5_web", filename="noi_01_02.wav", index="noi_01_02.wav")
        r_206 = srv.fetch_range(audio_url, 0, 65535)
        if r_206.status_code == 404:
            audio_url = fill_route_params(audio_tmpl, project_name="t4_s5_web", index=0)
            r_206 = srv.fetch_range(audio_url, 0, 65535)
        assert r_206.status_code == 206
        assert r_206.body[:4] == b"RIFF"

        # PATCH/PUT transition 0
        tr_patch = _find_matching_route(srv, "PATCH", [r"/api/projects/\{[^}]+\}/plan/transitions/\{[^}]+\}/?"])
        if tr_patch is not None:
            r_upd = srv.request(
                "PATCH",
                fill_route_params(tr_patch, project_name="t4_s5_web", index=0),
                json_body={"base_transition": "drop_cut", "fx_overlays": ["filter_sweep"]},
            )
        else:
            plan_put = require_matching_route(srv, "PUT", [r"/api/projects/\{[^}]+\}/plan/?"])
            plan_data = _load_json(proj["mix_plan_json"])
            plan_data["transitions"][0]["base_transition"] = "drop_cut"
            plan_data["transitions"][0]["fx_overlays"] = ["filter_sweep"]
            r_upd = srv.request("PUT", fill_route_params(plan_put, project_name="t4_s5_web"), json_body=plan_data)
        assert r_upd.status_code in (200, 201)

        # Isolated preview re-render via API + WS progress
        prev_post = require_matching_route(
            srv,
            "POST",
            [
                r"/api/projects/\{[^}]+\}/previews/?",
                r"/api/projects/\{[^}]+\}/render/?",
                r"/api/projects/\{[^}]+\}/jobs/?",
            ],
        )
        r_job = srv.request(
            "POST",
            fill_route_params(prev_post, project_name="t4_s5_web"),
            json_body={"index": 0, "all_transitions": False},
        )
        assert r_job.status_code in (200, 201, 202)
        job_data = r_job.json()
        ws_path = job_data.get("ws_url") or f"/ws/jobs/{job_data.get('job_id') or job_data.get('id') or 'latest'}"
        events = srv.ws_collect_events(ws_path, timeout=30.0)
        assert isinstance(events, list) and len(events) >= 1

        # Peer preview untouched while transition 0 updated
        assert synth_audio.sha256_file(peer_wav) == peer_sha_before

        # Full render + YouTube -14 LUFS export via API
        exp_post = require_matching_route(
            srv,
            "POST",
            [
                r"/api/projects/\{[^}]+\}/export/?",
                r"/api/projects/\{[^}]+\}/master/?",
            ],
        )
        r_exp = srv.request(
            "POST",
            fill_route_params(exp_post, project_name="t4_s5_web"),
            json_body={"profile": "youtube"},
            timeout=180.0,
        )
        assert r_exp.status_code in (200, 201, 202)
        if isinstance(r_exp.json(), dict) and (r_exp.json().get("ws_url") or r_exp.json().get("job_id")):
            ej = r_exp.json()
            e_ws = ej.get("ws_url") or f"/ws/jobs/{ej.get('job_id')}"
            srv.ws_collect_events(e_ws, timeout=180.0)

    yt_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    assert yt_wav.is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(yt_wav)
    assert -14.5 <= lufs <= -13.5
    assert dbtp <= -0.95


@pytest.mark.tier4
def test_tier4_scenario6_reference_mastering_ab_fairness_and_cue_sync(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
    tmp_path: Path,
) -> None:
    """Scenario 6: 3-track render -> Matchering reference PA master -> -12 LUFS A/B, <100ms CUE/tracklist sync, <25Hz cut."""
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="r0", bpm=132.0, bars=32, camelot="8A", include_rumble=True, seed=751),
        synth_audio.SyntheticTrackSpec(track_id="r1", bpm=134.0, bars=32, camelot="9A", seed=752),
        synth_audio.SyntheticTrackSpec(track_id="r2", bpm=136.0, bars=32, camelot="10A", seed=753),
    ]
    transitions = [
        make_transition(0, "r0", "r1", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=134.0, bpm_a=132.0, bpm_b=134.0),
        make_transition(1, "r1", "r2", "drop_cut", cue_out_bar=21, cue_in_bar=1, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "t4_s6_ref", specs, transitions=transitions)

    ref_res = synth_audio.generate_synthetic_track(
        synth_audio.SyntheticTrackSpec(track_id="club_ref", bpm=136.0, bars=16, camelot="8A", high_freq_mode="lossless", target_peak_dbfs=-1.0, seed=759)
    )
    ref_wav = tmp_path / "vinahouse_reference.wav"
    synth_audio.write_wav_f32(ref_wav, ref_res.mix, sample_rate=44100)

    run_cli_or_skip(dijay_cli, ["render", "t4_s6_ref"], check=True)
    unmastered_wav = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    u_buf, sr = assert_f32_44100_stereo(unmastered_wav)

    run_cli_or_skip(
        dijay_cli,
        ["master", "t4_s6_ref", "--profile", "pa_club", "--reference", str(ref_wav), "--ab"],
        check=True,
        timeout=240.0,
    )

    exports = proj["project_dir"] / "exports"
    pa_wav = exports / "set_final_pa.wav"
    flac_path = exports / "set_final_archive.flac"
    cue_path = exports / "set_final.cue"
    tl_path = exports / "tracklist.txt"
    ab_pre = exports / "ab_pre_master_12lufs.wav"
    ab_post = exports / "ab_post_master_12lufs.wav"
    timeline_path = exports / "mix_timeline.json"

    for p in (pa_wav, flac_path, cue_path, tl_path, ab_pre, ab_post, timeline_path):
        assert p.is_file(), f"Missing export file: {p}"

    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5, f"pa_club LUFS={lufs:.2f}"
    assert dbtp <= -0.95, f"pa_club True Peak={dbtp:.2f}"

    # Verify <25 Hz rumble attenuation across Track 0's active drop region (29s..42s)
    m_buf, sr_m, _ = e2e_conftest.read_wav_f32(pa_wav)
    assert sr_m == sr
    u_rumble = welch_band_db(u_buf, sr, 29.0, 42.0, 5.0, 24.0) - welch_band_db(u_buf, sr, 29.0, 42.0, 45.0, 120.0)
    m_rumble = welch_band_db(m_buf, sr_m, 29.0, 42.0, 5.0, 24.0) - welch_band_db(m_buf, sr_m, 29.0, 42.0, 45.0, 120.0)
    assert (u_rumble - m_rumble) >= 12.0, f"Insufficient sub-rumble cut: {u_rumble:.2f} -> {m_rumble:.2f}"

    # Verify -12 LUFS A/B comparison parity
    lufs_pre, _ = e2e_conftest.measure_lufs_dbtp(ab_pre)
    lufs_post, _ = e2e_conftest.measure_lufs_dbtp(ab_post)
    assert -12.5 <= lufs_pre <= -11.5
    assert -12.5 <= lufs_post <= -11.5
    assert abs(lufs_pre - lufs_post) <= 0.5

    # Verify <100 ms alignment between mix_timeline.json and set_final.cue, and tracklist.txt sync
    timeline = _load_json(timeline_path)
    tl_tracks = timeline.get("tracks") or timeline.get("timings") or []
    cue_entries = e2e_conftest.parse_cue_file(cue_path)
    tl_entries = e2e_conftest.parse_tracklist_file(tl_path)
    assert len(cue_entries) == 3 and len(tl_entries) == 3
    if len(tl_tracks) == 3:
        for t_rec, c_rec in zip(tl_tracks, cue_entries):
            t_start = float(t_rec.get("entry_sec", t_rec.get("start_sec", 0.0)))
            assert abs(t_start - float(c_rec["start_sec"])) < 0.100
    for c_rec, txt_rec in zip(cue_entries, tl_entries):
        assert abs(float(c_rec["start_sec"]) - float(txt_rec["start_sec"])) <= 1.0


@pytest.mark.tier4
def test_tier4_scenario7_sha256_cache_idempotency_and_incremental_delta(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    """Scenario 7: Re-running add/audit/enhance skips cached tracks by mtime; adding new track computes only delta."""
    src_dir = tmp_path / "s7_src"
    t1 = synth_audio.write_synthetic_track(
        src_dir, synth_audio.SyntheticTrackSpec(track_id="inc_a", bpm=134.0, bars=4, seed=761), write_stems=False
    )
    t2 = synth_audio.write_synthetic_track(
        src_dir, synth_audio.SyntheticTrackSpec(track_id="inc_b", bpm=136.0, bars=4, seed=762), write_stems=False
    )
    t3 = synth_audio.write_synthetic_track(
        src_dir, synth_audio.SyntheticTrackSpec(track_id="inc_c", bpm=138.0, bars=4, seed=763), write_stems=False
    )

    dijay_cli.run(["init", "t4_s7_cache"], check=True)
    dijay_cli.run(["add", "t4_s7_cache", str(t1["track_path"]), str(t2["track_path"])], check=True)
    proj_dir = dijay_projects_dir / "t4_s7_cache"
    state1 = _load_json(proj_dir / "project.json")
    assert len(state1["tracks"]) == 2

    tracked_mtimes: dict[str, tuple[int, int, int]] = {}
    for tid, rec in state1["tracks"].items():
        sha = rec["meta"]["sha256"]
        raw_p = proj_dir / rec["meta"]["raw_path"]
        dec_p = proj_dir / "decoded" / f"{tid}.wav"
        png_p = proj_dir / "cache" / sha / "spectrogram.png"
        tracked_mtimes[tid] = (raw_p.stat().st_mtime_ns, dec_p.stat().st_mtime_ns, png_p.stat().st_mtime_ns)

    # Re-run add & audit on identical tracks -> heavy cached artifacts (raw, decoded WAV, spectrogram PNG) keep exact mtimes
    dijay_cli.run(["add", "t4_s7_cache", str(t1["track_path"]), str(t2["track_path"])], check=True)
    dijay_cli.run(["audit", "t4_s7_cache"], check=True)
    for tid, rec in state1["tracks"].items():
        sha = rec["meta"]["sha256"]
        raw_p = proj_dir / rec["meta"]["raw_path"]
        dec_p = proj_dir / "decoded" / f"{tid}.wav"
        png_p = proj_dir / "cache" / sha / "spectrogram.png"
        assert (raw_p.stat().st_mtime_ns, dec_p.stat().st_mtime_ns, png_p.stat().st_mtime_ns) == tracked_mtimes[tid]

    # Add 3rd track -> only t3 computed; t1/t2 raw, decoded, spectrogram untouched
    dijay_cli.run(["add", "t4_s7_cache", str(t3["track_path"])], check=True)
    state2 = _load_json(proj_dir / "project.json")
    assert len(state2["tracks"]) == 3
    for tid in state1["tracks"]:
        sha = state1["tracks"][tid]["meta"]["sha256"]
        raw_p = proj_dir / state1["tracks"][tid]["meta"]["raw_path"]
        dec_p = proj_dir / "decoded" / f"{tid}.wav"
        png_p = proj_dir / "cache" / sha / "spectrogram.png"
        assert (raw_p.stat().st_mtime_ns, dec_p.stat().st_mtime_ns, png_p.stat().st_mtime_ns) == tracked_mtimes[tid]

    # Verify M2 enhance cache idempotency & delta when [gpu] deps are installed
    run_cli_or_skip(dijay_cli, ["enhance", "t4_s7_cache", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True, timeout=300.0)
    sha1 = state2["tracks"][next(tid for tid, r in state2["tracks"].items() if "inc_a" in r["meta"]["title"])]["meta"]["sha256"]
    drums1 = proj_dir / "cache" / sha1 / "stems" / "drums.wav"
    assert drums1.is_file()
    m_stems1 = drums1.stat().st_mtime_ns

    run_cli_or_skip(dijay_cli, ["enhance", "t4_s7_cache", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True, timeout=300.0)
    assert drums1.stat().st_mtime_ns == m_stems1


@pytest.mark.tier4
def test_tier4_scenario8_real_world_8url_pilot_validation_and_r3_report(repo_root: Path) -> None:
    """Scenario 8: Offline verification of projects/pilot_8tracks (M1/M2 Vast.ai cache + M3/M5 R3 report, QC, previews, exports)."""
    pilot_dir = repo_root / "projects" / "pilot_8tracks"
    proj_json = pilot_dir / "project.json"
    if not pilot_dir.is_dir() or not proj_json.is_file():
        e2e_conftest._skip_or_fail_missing("projects/pilot_8tracks not present on disk")

    state = _load_json(proj_json)
    tracks = state.get("tracks", {})
    assert len(tracks) == 8

    # Verify M1 + M2 Vast.ai synced cache across all 8 tracks
    for tid, rec in tracks.items():
        sha = rec["meta"]["sha256"]
        assert "drc" not in str(rec["meta"].get("format_id", "")).lower()
        assert (pilot_dir / "decoded" / f"{tid}.wav").is_file()
        c_dir = pilot_dir / "cache" / sha
        assert (c_dir / "audit.json").is_file()
        if rec["audit"].get("needs_apollo"):
            if not (c_dir / "apollo.wav").is_file():
                e2e_conftest._skip_or_fail_missing(f"pilot_8tracks missing M2 apollo.wav for {tid}")
        for stem in ("drums", "bass", "vocals", "other"):
            if not (c_dir / "stems" / f"{stem}.wav").is_file():
                e2e_conftest._skip_or_fail_missing(f"pilot_8tracks missing M2 stem {stem}.wav for {tid}")
        for ana in ("structure.json", "lyrics.json"):
            ap = c_dir / "analysis" / ana
            if not ap.is_file():
                e2e_conftest._skip_or_fail_missing(f"pilot_8tracks missing M2 analysis/{ana} for {tid}")
            assert isinstance(_load_json(ap), dict)

    # Verify M3/M5 pilot run artifacts (gate cleanly before M3/M5 pilot execution completes)
    r3_json = pilot_dir / "r3_filter_report.json"
    r3_md = pilot_dir / "r3_filter_report.md"
    mix_plan_path = pilot_dir / "mix_plan.json"
    if not (r3_json.is_file() or r3_md.is_file()) or not mix_plan_path.is_file():
        e2e_conftest._skip_or_fail_missing(
            "projects/pilot_8tracks missing M3 r3_filter_report / mix_plan.json (pilot M3/M5 run pending)"
        )

    plan = _load_json(mix_plan_path)
    kept = plan.get("track_order", [])
    excluded = plan.get("excluded_tracks", [])
    assert len(kept) >= 2
    assert len(kept) + len(excluded) == 8
    for ex in excluded:
        assert ex.get("reason")
    for tr in plan.get("transitions", []):
        assert abs(float(tr["bpm_stretch_a_pct"])) <= 6.0
        assert abs(float(tr["bpm_stretch_b_pct"])) <= 6.0

    previews_dir = pilot_dir / "previews"
    n_trans = len(plan.get("transitions", []))
    for idx in range(n_trans):
        wav, _ = locate_preview_files(previews_dir, idx)
        assert_f32_44100_stereo(wav)
        qc_p, plot_p = locate_qc_files(previews_dir, idx)
        qc = _load_json(qc_p)
        assert qc["passed"] is True, f"Pilot transition {idx} failed QC: {qc}"
        assert qc["beat_offset_ms"] < 5.0
        assert plot_p.is_file() and e2e_conftest.read_png_size(plot_p)[0] >= 400

    exports = pilot_dir / "exports"
    pa_wav = exports / "set_final_pa.wav"
    flac_path = exports / "set_final_archive.flac"
    cue_path = exports / "set_final.cue"
    tl_path = exports / "tracklist.txt"
    for p in (pa_wav, flac_path, cue_path, tl_path):
        if not p.is_file():
            e2e_conftest._skip_or_fail_missing(f"projects/pilot_8tracks missing M5 export {p.name}")

    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95
    assert len(e2e_conftest.parse_cue_file(cue_path)) == len(kept)
    assert len(e2e_conftest.parse_tracklist_file(tl_path)) == len(kept)


@pytest.mark.tier4
@pytest.mark.network
def test_tier4_scenario8_network_live_8_urls_no_drc() -> None:
    """Opt-in network check: verify all 8 real-world YouTube URLs resolve to audio-only non-DRC streams."""
    if os.environ.get("DIJAY_E2E_RUN_NETWORK", "0").strip() != "1":
        pytest.skip("Set DIJAY_E2E_RUN_NETWORK=1 to probe live 8 YouTube URLs")
    import yt_dlp  # type: ignore[import-not-found]

    ydl_opts = {
        "format": "774/141/251/bestaudio[format_id!*=drc]/bestaudio",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {}},
        "remote_components": ["ejs:github"],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in EIGHT_YOUTUBE_URLS:
            info = ydl.extract_info(url, download=False)
            assert info is not None
            fmt_id = str(info.get("format_id", ""))
            assert "drc" not in fmt_id.lower(), f"DRC format selected for {url}: {fmt_id}"
            assert info.get("vcodec", "none") in ("none", None)
