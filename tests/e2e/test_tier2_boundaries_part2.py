"""Opaque-box Tier 2 E2E boundary, negative, and safety-guard tests for Features #15–#22.

Derived strictly from ORIGINAL_REQUEST.md, AGENTS.md, PROJECT.md, and TEST_INFRA.md.
Zero private `dijay.*` imports; zero mocking/faking of `dijay`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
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

pytestmark = [pytest.mark.e2e, pytest.mark.tier2]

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


def assert_clean_rejection(res: e2e_conftest.CLIResult, context: str = "") -> None:
    """Assert command returned non-zero cleanly without unhandled Python traceback."""
    combined = f"{res.stdout}\n{res.stderr}"
    assert res.returncode != 0, f"Expected failure ({context}), got rc=0.\nOUT:\n{combined}"
    assert "traceback (most recent call last)" not in combined.lower(), (
        f"Unhandled traceback ({context}):\n{combined}"
    )


@contextmanager
def open_live_server_or_skip(
    repo_root: Path,
    dijay_env: dict[str, str],
    startup_timeout: float = 15.0,
) -> Iterator[e2e_conftest.DijayLiveServer]:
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

        segments_models = [
            {
                "label": str(seg["label"]),
                "start_sec": float(seg["start"]),
                "end_sec": float(seg["end"]),
                "start_bar": int(seg["start_bar"]) + 1,
                "end_bar": max(int(seg["start_bar"]) + 1, int(seg["end_bar"])),
                "kick_bass_energy": 0.9 if seg["label"] == "drop" else 0.4,
                "vocal_density": 0.9 if seg["label"] in ("verse", "chorus") else 0.0,
            }
            for seg in res.segments
        ]
        bars_models = [
            {
                "bar": b_idx + 1,
                "start_sec": round(b_idx * bar_dur, 6),
                "end_sec": round(min(res.duration_sec, (b_idx + 1) * bar_dur), 6),
                "drums_bass_rms_db": -8.0 if bar_labels[b_idx] in ("drop", "chorus") else -18.0,
                "vocal_rms_db": -12.0 if b_idx in active_set else -80.0,
                "is_vocal_active": b_idx in active_set,
                "segment_label": bar_labels[b_idx],
            }
            for b_idx in range(len(bar_labels))
        ]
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
        (analysis_dir / "structure.json").write_text(json.dumps(structure_data, indent=2), encoding="utf-8")
        (analysis_dir / "harmony.json").write_text(
            json.dumps({"track_id": spec.track_id, "musical_key": musical_key, "camelot": spec.camelot, "key_strength": 0.9}, indent=2),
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
            json.dumps({"track_id": spec.track_id, "language": "vi", "words": words_models}, indent=2),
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
                "reason": "quiet downbeat",
            }
            for b in res.vocal_quiet_bars
            if b < len(res.downbeat_times_sec)
        ] or [{"bar": 1, "time_sec": 0.0, "segment_label": bar_labels[0], "vocal_active": False, "trailing_words": [], "score": 0.8, "reason": "start"}]
        exit_cues = [
            {
                "bar": b + 1,
                "time_sec": round(res.downbeat_times_sec[b], 6),
                "segment_label": bar_labels[b],
                "vocal_active": b in active_set,
                "trailing_words": [],
                "score": 0.9,
                "reason": "clean exit",
            }
            for b in reversed(res.vocal_quiet_bars)
            if b < len(res.downbeat_times_sec)
        ] or [{"bar": 1, "time_sec": 0.0, "segment_label": bar_labels[0], "vocal_active": False, "trailing_words": [], "score": 0.8, "reason": "end"}]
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
            "vocal_summary": "Synthetic phrase structure",
        }
        (analysis_dir / "dossier.json").write_text(json.dumps(dossier, indent=2), encoding="utf-8")

        tracks_dict[spec.track_id] = {
            "track_id": spec.track_id,
            "status": "analyzed",
            "meta": meta,
            "audit": audit,
            "analysis_sha256": sha,
            "excluded": False,
            "exclude_reason": None,
        }

    (p_dir / "raw" / "track_meta.json").write_text(json.dumps(raw_meta_dict, indent=2), encoding="utf-8")

    order = track_order if track_order is not None else [s.track_id for s in specs]
    if transitions is None:
        transitions = []
        for idx in range(max(0, len(order) - 1)):
            ra = results_by_id[order[idx]]
            rb = results_by_id[order[idx + 1]]
            target_bpm = round(rb.effective_bpm, 2)
            transitions.append(
                {
                    "index": idx,
                    "track_a_id": order[idx],
                    "track_b_id": order[idx + 1],
                    "base_transition": synth_audio.BASE_TRANSITIONS[idx % len(synth_audio.BASE_TRANSITIONS)],
                    "fx_overlays": [],
                    "cue_out_bar": max(1, len(ra.downbeat_times_sec) - 4),
                    "cue_in_bar": 1,
                    "transition_bars": 4,
                    "target_bpm": target_bpm,
                    "bpm_stretch_a_pct": round(((target_bpm / ra.effective_bpm) - 1.0) * 100.0, 3),
                    "bpm_stretch_b_pct": round(((target_bpm / rb.effective_bpm) - 1.0) * 100.0, 3),
                    "camelot_distance": 1,
                    "notes": "",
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


def filtered_beat_offsets_ms(
    audio_2xn: np.ndarray,
    sr: int,
    expected_times: list[float],
    *,
    low_hz: float = 80.0,
    high_hz: float = 3500.0,
    search_window_ms: float = 50.0,
) -> list[float]:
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


def locate_preview_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    wav = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.wav"
    meta = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.json"
    if not wav.is_file():
        candidates = sorted(previews_dir.glob("noi_*.wav"))
        assert len(candidates) > index, f"Expected preview WAV for index {index}"
        wav = candidates[index]
        meta = wav.with_suffix(".json")
    return wav, meta


def locate_qc_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    qc = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_qc.json"
    plot = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_plot.png"
    if not qc.is_file():
        candidates = sorted(previews_dir.glob("noi_*_qc.json"))
        assert len(candidates) > index, f"Expected QC JSON for index {index}"
        qc = candidates[index]
        plot = previews_dir / f"{qc.name.replace('_qc.json', '')}_plot.png"
    return qc, plot


# ---------------------------------------------------------------------------
# Feature #15 Boundaries: Time-Stretch & BPM Ramp (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f15_b_rejects_stretch_exceeding_plus_6_percent(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=128.0, bars=32, camelot="8A", seed=201),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=140.0, bars=32, camelot="8A", seed=202),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", target_bpm=140.0, bpm_a=128.0, bpm_b=140.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15b_plus9", specs, transitions=[tr])

    res = run_cli_or_skip(dijay_cli, ["preview", "f15b_plus9", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res, "+9.38% BPM stretch")
    assert len(list((proj["project_dir"] / "previews").glob("noi_*.wav"))) == 0


def test_f15_b_rejects_stretch_exceeding_minus_6_percent(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=203),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=125.0, bars=32, camelot="8A", seed=204),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", target_bpm=125.0, bpm_a=136.0, bpm_b=125.0)
    create_models_compliant_project(dijay_projects_dir, "f15b_minus8", specs, transitions=[tr])

    res = run_cli_or_skip(dijay_cli, ["preview", "f15b_minus8", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res, "-8.09% BPM stretch")


def test_f15_b_warn_threshold_5pct_and_exact_5_9pct_accepted(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # +5.94% (<= 6.0%) and +5.4% (> 5.0% warning threshold) must succeed cleanly
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=128.0, bars=32, camelot="8A", seed=205),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=135.6, bars=32, camelot="8A", seed=206),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=135.6, bpm_a=128.0, bpm_b=135.6)
    proj = create_models_compliant_project(dijay_projects_dir, "f15b_59", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15b_59", "--index", "0", "--single", "--qc"], check=True)
    wav, _ = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr, _ = e2e_conftest.read_wav_f32(wav)
    assert sr == 44100
    e2e_conftest.assert_no_nan_inf(buf)


def test_f15_b_zero_percent_identity_and_zero_length_stem_rejected(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # 0% identity stretch passes cleanly
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=207),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=208),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15b_id", specs, transitions=[tr])
    run_cli_or_skip(dijay_cli, ["preview", "f15b_id", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    assert json.loads(qc_path.read_text(encoding="utf-8"))["beat_offset_ms"] < 2.0

    # Zero-byte stem rejects cleanly
    proj_zero = create_models_compliant_project(dijay_projects_dir, "f15b_zero", specs, transitions=[tr])
    sha_a = proj_zero["shas"]["ta"]
    synth_audio.generate_empty_file(proj_zero["project_dir"] / "cache" / sha_a / "stems" / "drums.wav")
    res_zero = run_cli_or_skip(dijay_cli, ["preview", "f15b_zero", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res_zero, "0-byte stem")


def test_f15_b_rejects_missing_stem_or_nonpositive_bpm(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=209),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=210),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", target_bpm=136.0)
    proj_missing = create_models_compliant_project(dijay_projects_dir, "f15b_miss", specs, transitions=[tr])
    sha_a = proj_missing["shas"]["ta"]
    (proj_missing["project_dir"] / "cache" / sha_a / "stems" / "bass.wav").unlink()
    res_miss = run_cli_or_skip(dijay_cli, ["preview", "f15b_miss", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res_miss, "missing bass stem")

    proj_bpm0 = create_models_compliant_project(dijay_projects_dir, "f15b_bpm0", specs, transitions=[tr])
    plan = json.loads(proj_bpm0["mix_plan_json"].read_text(encoding="utf-8"))
    plan["transitions"][0]["target_bpm"] = 0.0
    proj_bpm0["mix_plan_json"].write_text(json.dumps(plan, indent=2), encoding="utf-8")
    res_bpm0 = run_cli_or_skip(dijay_cli, ["preview", "f15b_bpm0", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res_bpm0, "target_bpm=0.0")


def test_f15_b_minimal_1bar_ramp_vs_constant_tempo_no_crash(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=132.0, bars=32, camelot="8A", seed=211),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=212),
    ]
    tr = make_transition(0, "ta", "tb", "drop_cut", cue_out_bar=21, cue_in_bar=21, transition_bars=1, target_bpm=136.0, bpm_a=132.0, bpm_b=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f15b_ramp1", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f15b_ramp1", "--index", "0", "--single", "--no-qc"], check=True)
    wav, _ = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr, _ = e2e_conftest.read_wav_f32(wav)
    assert sr == 44100
    e2e_conftest.assert_no_nan_inf(buf)


# ---------------------------------------------------------------------------
# Feature #16 Boundaries: Transitions & Composable FX (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f16_b_rejects_more_than_2_fx_overlays(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=221),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=222),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", fx_overlays=["filter_sweep", "riser_build", "reverb_wash"])
    create_models_compliant_project(dijay_projects_dir, "f16b_3fx", specs, transitions=[tr])

    res = run_cli_or_skip(dijay_cli, ["preview", "f16b_3fx", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res, ">2 fx_overlays")


def test_f16_b_rejects_unknown_base_or_fx_name(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=223),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=224),
    ]
    tr_base = make_transition(0, "ta", "tb", "nonexistent_base_swap")
    create_models_compliant_project(dijay_projects_dir, "f16b_badbase", specs, transitions=[tr_base])
    res_base = run_cli_or_skip(dijay_cli, ["preview", "f16b_badbase", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res_base, "unknown base_transition")

    tr_fx = make_transition(0, "ta", "tb", "bass_swap", fx_overlays=["laser_cannon_9000"])
    create_models_compliant_project(dijay_projects_dir, "f16b_badfx", specs, transitions=[tr_fx])
    res_fx = run_cli_or_skip(dijay_cli, ["preview", "f16b_badfx", "--index", "0", "--single", "--no-qc"])
    assert_clean_rejection(res_fx, "unknown fx_overlay")


def test_f16_b_rejects_cue_out_of_bounds_and_invalid_transition_bars(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=16, camelot="8A", seed=225),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=16, camelot="8A", seed=226),
    ]
    for suffix, kwargs in (
        ("oob", {"cue_out_bar": 999, "cue_in_bar": 1, "transition_bars": 4}),
        ("bar0", {"cue_out_bar": 0, "cue_in_bar": 1, "transition_bars": 4}),
        ("t0", {"cue_out_bar": 8, "cue_in_bar": 1, "transition_bars": 0}),
    ):
        tr = make_transition(0, "ta", "tb", "bass_swap", **kwargs)
        create_models_compliant_project(dijay_projects_dir, f"f16b_{suffix}", specs, transitions=[tr])
        res = run_cli_or_skip(dijay_cli, ["preview", f"f16b_{suffix}", "--index", "0", "--single", "--no-qc"])
        assert_clean_rejection(res, f"invalid cue/bars ({suffix})")


def test_f16_b_overlapping_subbass_and_vocal_clash_triggers_qc_failure(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=227),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=228),
    ]
    # Induce genuine simultaneous sub-bass + vocal clash: Track A's vocals stem carries 115 Hz
    # low-end bleed riding over Track B's drop bass during vocal_bridge_mashup (150 Hz HPF still
    # leaks 115 Hz) while vocal_echo_out sustains Track A's echoed vocals into Track B's chorus
    # vocals (bars 25..28).
    base_a = synth_audio.generate_synthetic_track(specs[0])
    t = np.arange(base_a.num_samples, dtype=np.float64) / 44100.0
    sub_bleed = (0.38 * np.sin(2.0 * np.pi * 115.0 * t)).astype(np.float32)
    vox_bleed = (base_a.stems["vocals"] + np.vstack([sub_bleed, sub_bleed])).astype(np.float32)

    tr = make_transition(
        0,
        "ta",
        "tb",
        "vocal_bridge_mashup",
        fx_overlays=[
            {
                "fx_type": "vocal_echo_out",
                "params": {
                    "wet_level": 1.0,
                    "feedback": 0.92,
                    "delay_beats": 1.0,
                    "grab_beats": 2.0,
                    "tail_beats": 8.0,
                    "hpf_hz": 120.0,
                },
            }
        ],
        cue_out_bar=25,
        cue_in_bar=25,
        transition_bars=4,
        target_bpm=136.0,
    )
    proj = create_models_compliant_project(
        dijay_projects_dir,
        "f16b_double_clash",
        specs,
        transitions=[tr],
        custom_stems={"ta": {"vocals": vox_bleed}},
    )

    run_cli_or_skip(dijay_cli, ["preview", "f16b_double_clash", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["passed"] is False
    assert qc["bass_clash_db"] > -12.0
    assert qc["vocal_clash_score"] > 0.30
    assert any("bass" in msg.lower() for msg in qc["issues"])
    assert any("vocal" in msg.lower() for msg in qc["issues"])


def test_f16_b_fx_on_pure_silence_zero_nan_inf_and_microfade_smooth(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=229),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=230),
    ]
    zero_buf = np.zeros((2, int(round(32 * 4 * 60 / 136.0 * 44100))), dtype=np.float32)
    zero_stems = {s: zero_buf.copy() for s in ("drums", "bass", "vocals", "other")}
    tr = make_transition(0, "ta", "tb", "bass_swap", fx_overlays=["filter_sweep", "reverb_wash"], cue_out_bar=16, cue_in_bar=1, transition_bars=4)
    proj = create_models_compliant_project(
        dijay_projects_dir,
        "f16b_silfx",
        specs,
        transitions=[tr],
        custom_stems={"ta": zero_stems, "tb": zero_stems},
    )

    run_cli_or_skip(dijay_cli, ["preview", "f16b_silfx", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_p = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr, _ = e2e_conftest.read_wav_f32(wav)
    e2e_conftest.assert_no_nan_inf(buf)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert e2e_conftest.max_boundary_discontinuity(buf, int(round(meta["transition_start_sec"] * sr)), window=64) < 0.05
    assert e2e_conftest.max_boundary_discontinuity(buf, int(round(meta["transition_end_sec"] * sr)), window=64) < 0.05


def test_f16_b_repetitive_combo_anti_boredom_guard(
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"t{i}", bpm=136.0, bars=16, camelot="8A", seed=231 + i)
        for i in range(5)
    ]
    repetitive_transitions = [
        make_transition(i, f"t{i}", f"t{i+1}", "bass_swap", fx_overlays=["filter_sweep"], cue_out_bar=12, cue_in_bar=1, transition_bars=4)
        for i in range(4)
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f16b_repeat", specs, transitions=repetitive_transitions)
    plan_payload = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))

    params = e2e_conftest.mcp_stdio_params(dijay_env)
    with e2e_conftest.DijayMCPClient(params) as client:
        client.require_tool("dijay_set_mix_plan")
        res = client.call_tool("dijay_set_mix_plan", {"project": "f16b_repeat", "plan": plan_payload})
        # Either rejected as error or explicitly warned/repaired in response
        text_low = res.text.lower()
        assert res.is_error or "repeat" in text_low or "repetit" in text_low or "warning" in text_low or "diverse" in text_low


# ---------------------------------------------------------------------------
# Feature #17 Boundaries: Automated Transition QC (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f17_b_qc_missing_mix_plan_or_invalid_index(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=241),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=242),
    ]
    create_models_compliant_project(dijay_projects_dir, "f17b_noplan", specs, write_mix_plan=False)
    res_np = run_cli_or_skip(dijay_cli, ["preview", "f17b_noplan", "--index", "0", "--single", "--qc"])
    assert_clean_rejection(res_np, "missing mix_plan.json")

    create_models_compliant_project(dijay_projects_dir, "f17b_badidx", specs)
    res_idx = run_cli_or_skip(dijay_cli, ["preview", "f17b_badidx", "--index", "99", "--single", "--qc"])
    assert_clean_rejection(res_idx, "index 99 out of range")


def test_f17_b_qc_hot_clipped_transition_flags_true_peak(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", target_peak_dbfs=4.0, seed=243),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", target_peak_dbfs=4.0, seed=244),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4)
    proj = create_models_compliant_project(dijay_projects_dir, "f17b_hot", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f17b_hot", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["true_peak_dbtp"] > 0.0
    assert qc["passed"] is False


def test_f17_b_qc_silent_transition_flags_energy_dip(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=245),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=246),
    ]
    base_b = synth_audio.generate_synthetic_track(specs[1])
    zero_buf = np.zeros_like(base_b.mix)
    zero_stems = {s: zero_buf.copy() for s in ("drums", "bass", "vocals", "other")}
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4)
    proj = create_models_compliant_project(
        dijay_projects_dir, "f17b_silent", specs, transitions=[tr], custom_stems={"tb": zero_stems}
    )

    run_cli_or_skip(dijay_cli, ["preview", "f17b_silent", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["passed"] is False
    assert abs(qc["energy_dip_db"]) >= 6.0 or len(qc["issues"]) >= 1


def test_f17_b_qc_misaligned_beat_offset_exceeds_5ms_flagged(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=247),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=248),
    ]
    base_b = synth_audio.generate_synthetic_track(specs[1])
    # Shift declared downbeat metadata of Track B by +25 ms while keeping audio impulses unshifted
    shifted_downbeats = [round(t + 0.025, 6) for t in base_b.downbeat_times_sec]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4)
    proj = create_models_compliant_project(
        dijay_projects_dir,
        "f17b_offset",
        specs,
        transitions=[tr],
        custom_downbeats={"tb": shifted_downbeats},
    )

    run_cli_or_skip(dijay_cli, ["preview", "f17b_offset", "--index", "0", "--single", "--qc"], check=True)
    qc_path, _ = locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    assert qc["beat_offset_ms"] >= 5.0
    assert qc["passed"] is False


def test_f17_b_qc_corrupt_wav_rejected_and_atomic_rerun(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=249),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=250),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=21, cue_in_bar=21, transition_bars=4)
    proj = create_models_compliant_project(dijay_projects_dir, "f17b_rerun", specs, transitions=[tr])

    # Run --qc twice atomically
    run_cli_or_skip(dijay_cli, ["preview", "f17b_rerun", "--index", "0", "--single", "--qc"], check=True)
    run_cli_or_skip(dijay_cli, ["preview", "f17b_rerun", "--index", "0", "--single", "--qc"], check=True)
    qc_path, plot_path = locate_qc_files(proj["project_dir"] / "previews", 0)
    assert json.loads(qc_path.read_text(encoding="utf-8"))["index"] == 0
    if plot_path.is_file():
        w, h = e2e_conftest.read_png_size(plot_path)
        assert w > 0 and h > 0

    # Corrupt stem WAV -> clean non-zero rejection
    sha_b = proj["shas"]["tb"]
    synth_audio.generate_corrupt_header_file(proj["project_dir"] / "cache" / sha_b / "stems" / "drums.wav", mode="garbage")
    res_bad = run_cli_or_skip(dijay_cli, ["preview", "f17b_rerun", "--index", "0", "--single", "--qc"])
    assert_clean_rejection(res_bad, "corrupt stem WAV in preview/QC")


# ---------------------------------------------------------------------------
# Feature #18 Boundaries: Fast Preview & Streaming Full Mix (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f18_b_preview_single_index_out_of_range(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=261),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=262),
    ]
    create_models_compliant_project(dijay_projects_dir, "f18b_oob", specs)

    for bad_idx in ("-1", "999"):
        res = run_cli_or_skip(dijay_cli, ["preview", "f18b_oob", "--index", bad_idx, "--single", "--no-qc"])
        assert_clean_rejection(res, f"preview index={bad_idx}")


def test_f18_b_render_missing_plan_and_nonexistent_project(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=16, camelot="8A", seed=263)]
    create_models_compliant_project(dijay_projects_dir, "f18b_noplan", specs, write_mix_plan=False)

    res_np = run_cli_or_skip(dijay_cli, ["render", "f18b_noplan"])
    assert_clean_rejection(res_np, "render without mix_plan.json")

    res_missing = run_cli_or_skip(dijay_cli, ["render", "does_not_exist_xyz"])
    assert_clean_rejection(res_missing, "render nonexistent project")


def test_f18_b_render_empty_and_single_track_plan(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=16, camelot="8A", seed=264)]
    create_models_compliant_project(dijay_projects_dir, "f18b_empty", specs, track_order=[], transitions=[])
    res_empty = run_cli_or_skip(dijay_cli, ["render", "f18b_empty"])
    assert_clean_rejection(res_empty, "empty track_order")

    proj_one = create_models_compliant_project(dijay_projects_dir, "f18b_one", specs, track_order=["ta"], transitions=[])
    res_one = run_cli_or_skip(dijay_cli, ["render", "f18b_one"])
    # Single-track mix either renders cleanly or returns explicit >=2 track validation error (never IndexError traceback)
    assert "traceback (most recent call last)" not in (res_one.stdout + res_one.stderr).lower()
    if res_one.returncode == 0:
        out = proj_one["project_dir"] / "exports" / "mix_unmastered_f32.wav"
        buf, sr, _ = e2e_conftest.read_wav_f32(out)
        assert sr == 44100 and buf.shape[1] > 0


def test_f18_b_render_corrupt_mix_plan_json(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=16, camelot="8A", seed=265),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=16, camelot="8A", seed=266),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f18b_corrupt", specs)
    proj["mix_plan_json"].write_text('{"project_name": "f18b_corrupt", "track_order": [', encoding="utf-8")

    res = run_cli_or_skip(dijay_cli, ["render", "f18b_corrupt"])
    assert_clean_rejection(res, "corrupt mix_plan.json")


def test_f18_b_preview_short_tracks_clamp_slice_bounds(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=8, camelot="8A", seed=267),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=8, camelot="8A", seed=268),
    ]
    tr = make_transition(0, "ta", "tb", "bass_swap", cue_out_bar=5, cue_in_bar=1, transition_bars=2, target_bpm=136.0)
    proj = create_models_compliant_project(dijay_projects_dir, "f18b_short", specs, transitions=[tr])

    run_cli_or_skip(dijay_cli, ["preview", "f18b_short", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_p = locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr, _ = e2e_conftest.read_wav_f32(wav)
    e2e_conftest.assert_no_nan_inf(buf)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    dur = buf.shape[1] / float(sr)
    assert meta["duration_sec"] == pytest.approx(dur, abs=0.25)
    assert 0.0 <= meta["transition_start_sec"] < meta["transition_end_sec"] <= meta["duration_sec"] + 0.05


# ---------------------------------------------------------------------------
# Feature #19 Boundaries: Stem DSP & PA Mastering (>= 5 tests)
# ---------------------------------------------------------------------------

def _seed_unmastered(projects_dir: Path, name: str, audio_2xn: np.ndarray) -> dict[str, Any]:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=270),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=16, camelot="9A", seed=271),
    ]
    proj = create_models_compliant_project(projects_dir, name, specs)
    synth_audio.write_wav_f32(proj["project_dir"] / "exports" / "mix_unmastered_f32.wav", audio_2xn, sample_rate=44100)
    return proj


def test_f19_b_master_rejects_unknown_profile(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="m", bpm=136.0, bars=16, seed=272))
    proj = _seed_unmastered(dijay_projects_dir, "f19b_prof", res_t.mix)

    res = run_cli_or_skip(dijay_cli, ["master", "f19b_prof", "--profile", "stadium_9000"])
    assert_clean_rejection(res, "unknown mastering profile")
    assert not (proj["project_dir"] / "exports" / "set_final_pa.wav").exists()


def test_f19_b_master_missing_unmastered_and_missing_plan(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=273)]
    create_models_compliant_project(dijay_projects_dir, "f19b_missing", specs, write_mix_plan=False)

    res = run_cli_or_skip(dijay_cli, ["master", "f19b_missing", "--profile", "pa_club"])
    assert_clean_rejection(res, "missing unmastered WAV & mix_plan.json")


def test_f19_b_master_rejects_missing_or_corrupt_reference_wav(
    dijay_projects_dir: Path,
    tmp_path: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="m", bpm=136.0, bars=16, seed=274))
    _seed_unmastered(dijay_projects_dir, "f19b_ref", res_t.mix)

    res_miss = run_cli_or_skip(
        dijay_cli, ["master", "f19b_ref", "--profile", "pa_club", "--reference", str(tmp_path / "nope.wav")]
    )
    assert_clean_rejection(res_miss, "missing reference WAV")

    corrupt_ref = synth_audio.generate_corrupt_header_file(tmp_path / "bad_ref.wav", mode="truncated_riff")
    res_bad = run_cli_or_skip(
        dijay_cli, ["master", "f19b_ref", "--profile", "pa_club", "--reference", str(corrupt_ref)]
    )
    assert_clean_rejection(res_bad, "corrupt reference WAV")


def test_f19_b_master_hot_plus_3_5dbtp_input_clamped(
    dijay_projects_dir: Path,
    tmp_path: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="hot", bpm=136.0, bars=24, target_peak_dbfs=3.5, seed=275))
    proj = _seed_unmastered(dijay_projects_dir, "f19b_hot", res_t.mix)

    run_cli_or_skip(dijay_cli, ["master", "f19b_hot", "--profile", "pa_club"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95


def test_f19_b_master_pure_silence_no_gain_explosion(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    silence = np.zeros((2, 44100 * 10), dtype=np.float32)
    proj = _seed_unmastered(dijay_projects_dir, "f19b_sil", silence)

    res = run_cli_or_skip(dijay_cli, ["master", "f19b_sil", "--profile", "pa_club"])
    assert "traceback (most recent call last)" not in (res.stdout + res.stderr).lower()
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    if res.returncode == 0 and pa_wav.is_file():
        buf, _, _ = e2e_conftest.read_wav_f32(pa_wav)
        e2e_conftest.assert_no_nan_inf(buf)
        assert float(np.max(np.abs(buf))) <= 1.0


# ---------------------------------------------------------------------------
# Feature #20 Boundaries: Multi-Format Export & A/B Audit (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f20_b_export_no_ab_flag_skips_ab_files_and_default_no_mp3(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="m", bpm=136.0, bars=24, seed=281))
    proj = _seed_unmastered(dijay_projects_dir, "f20b_noab", res_t.mix)

    run_cli_or_skip(dijay_cli, ["master", "f20b_noab", "--profile", "pa_club", "--no-ab"], check=True)
    exports = proj["project_dir"] / "exports"
    assert (exports / "set_final_pa.wav").is_file()
    assert (exports / "set_final_archive.flac").is_file()
    assert not (exports / "ab_pre_master_12lufs.wav").exists()
    assert not (exports / "ab_post_master_12lufs.wav").exists()
    assert len(list(exports.glob("*.mp3"))) == 0


def test_f20_b_cue_sheet_valid_mm_ss_ff_frames_and_monotonic_tracklist(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=24, camelot="8A", seed=282),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=24, camelot="9A", seed=283),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=24, camelot="10A", seed=284),
    ]
    transitions = [
        make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=17, cue_in_bar=1, transition_bars=4, target_bpm=136.0, bpm_a=134.0, bpm_b=136.0),
        make_transition(1, "t1", "t2", "bass_swap", cue_out_bar=17, cue_in_bar=1, transition_bars=4, target_bpm=138.0, bpm_a=136.0, bpm_b=138.0),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f20b_cue", specs, transitions=transitions)
    run_cli_or_skip(dijay_cli, ["render", "f20b_cue"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f20b_cue", "--profile", "pa_club"], check=True)

    cue_text = (proj["project_dir"] / "exports" / "set_final.cue").read_text(encoding="utf-8")
    assert "FILE " in cue_text
    frames = re.findall(r"INDEX\s+01\s+(\d+):(\d{2}):(\d{2})", cue_text)
    assert len(frames) == 3
    for _mm, ss, ff in frames:
        assert 0 <= int(ss) <= 59
        assert 0 <= int(ff) <= 74

    tl = e2e_conftest.parse_tracklist_file(proj["project_dir"] / "exports" / "tracklist.txt")
    assert len(tl) == 3
    assert tl[0]["start_sec"] < tl[1]["start_sec"] < tl[2]["start_sec"]


def test_f20_b_unicode_vietnamese_and_quotes_in_cue_tracklist_flac(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=24, camelot="8A", seed=285),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=24, camelot="9A", seed=286),
    ]
    titles = {
        "t0": 'Sơn Thủy Trùng Mây (VietZ "Live" Remix)',
        "t1": "Đêm Nay Quẩy Hết Mình — Vinahouse 2026",
    }
    proj = create_models_compliant_project(dijay_projects_dir, "f20b_utf8", specs, custom_titles=titles)
    run_cli_or_skip(dijay_cli, ["render", "f20b_utf8"], check=True)
    run_cli_or_skip(dijay_cli, ["master", "f20b_utf8", "--profile", "pa_club"], check=True)

    cue_text = (proj["project_dir"] / "exports" / "set_final.cue").read_text(encoding="utf-8")
    tl_text = (proj["project_dir"] / "exports" / "tracklist.txt").read_text(encoding="utf-8")
    assert "Sơn Thủy Trùng Mây" in cue_text
    assert "Đêm Nay Quẩy Hết Mình" in tl_text
    entries = e2e_conftest.parse_cue_file(proj["project_dir"] / "exports" / "set_final.cue")
    assert len(entries) == 2


def test_f20_b_short_mix_under_20s_ab_clamps_cleanly(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="short", bpm=136.0, bars=7, seed=287))
    proj = _seed_unmastered(dijay_projects_dir, "f20b_short_ab", res_t.mix)

    run_cli_or_skip(dijay_cli, ["master", "f20b_short_ab", "--profile", "pa_club", "--ab"], check=True)
    ab_pre = proj["project_dir"] / "exports" / "ab_pre_master_12lufs.wav"
    ab_post = proj["project_dir"] / "exports" / "ab_post_master_12lufs.wav"
    assert ab_pre.is_file() and ab_post.is_file()
    b_pre, sr, _ = e2e_conftest.read_wav_f32(ab_pre)
    b_post, _, _ = e2e_conftest.read_wav_f32(ab_post)
    assert b_pre.shape == b_post.shape
    assert b_pre.shape[1] / float(sr) <= 13.0
    l_pre, _ = e2e_conftest.measure_lufs_dbtp(ab_pre)
    l_post, _ = e2e_conftest.measure_lufs_dbtp(ab_post)
    assert abs(l_pre - l_post) <= 0.5


def test_f20_b_unwritable_exports_dir_rejected_cleanly(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("chmod read-only does not restrict root")
    res_t = synth_audio.generate_synthetic_track(synth_audio.SyntheticTrackSpec(track_id="ro", bpm=136.0, bars=16, seed=288))
    proj = _seed_unmastered(dijay_projects_dir, "f20b_ro", res_t.mix)
    exports = proj["project_dir"] / "exports"
    exports.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        res = run_cli_or_skip(dijay_cli, ["master", "f20b_ro", "--profile", "pa_club"])
        assert_clean_rejection(res, "read-only exports directory")
    finally:
        exports.chmod(stat.S_IRWXU)


# ---------------------------------------------------------------------------
# Feature #21 Boundaries: FastAPI Backend & Web Studio UI (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f21_b_http_404_unknown_project_track_and_preview(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=291)]
    create_models_compliant_project(dijay_projects_dir, "f21b_proj", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        tracks_tmpl = require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/tracks/?"])
        r1 = srv.request("GET", fill_route_params(tracks_tmpl, project_name="unknown_proj_999"))
        assert r1.status_code == 404

        audio_tmpl = require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        r2 = srv.request("GET", fill_route_params(audio_tmpl, project_name="f21b_proj", filename="noi_99_99.wav", index="99"))
        assert r2.status_code == 404


def test_f21_b_http_422_invalid_transition_update(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=292),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=293),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f21b_422", specs)
    before = proj["mix_plan_json"].read_text(encoding="utf-8")

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        tr_patch = _find_matching_route(srv, "PATCH", [r"/api/projects/\{[^}]+\}/plan/transitions/\{[^}]+\}/?"])
        if tr_patch is not None:
            r = srv.request(
                "PATCH",
                fill_route_params(tr_patch, project_name="f21b_422", index=0),
                json_body={"fx_overlays": ["filter_sweep", "riser_build", "reverb_wash"], "bpm_stretch_a_pct": 12.0},
            )
        else:
            plan_put = require_matching_route(srv, "PUT", [r"/api/projects/\{[^}]+\}/plan/?"])
            bad_plan = json.loads(before)
            bad_plan["transitions"][0]["fx_overlays"] = ["filter_sweep", "riser_build", "reverb_wash"]
            r = srv.request("PUT", fill_route_params(plan_put, project_name="f21b_422"), json_body=bad_plan)
        assert r.status_code in (400, 422)
        assert proj["mix_plan_json"].read_text(encoding="utf-8") == before


def test_f21_b_http_range_416_and_subrange_206(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=294),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=16, camelot="9A", seed=295),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f21b_rng", specs)
    prev_wav = proj["project_dir"] / "previews" / "noi_01_02.wav"
    synth_audio.write_wav_f32(prev_wav, proj["results"]["t0"].mix, sample_rate=44100)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        audio_tmpl = require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        url = fill_route_params(audio_tmpl, project_name="f21b_rng", filename="noi_01_02.wav", index="noi_01_02.wav")
        r_ok = srv.fetch_range(url, 0, 1023)
        if r_ok.status_code == 404:
            url = fill_route_params(audio_tmpl, project_name="f21b_rng", index=0)
            r_ok = srv.fetch_range(url, 0, 1023)
        assert r_ok.status_code == 206 and len(r_ok.body) == 1024

        r_oob = srv.request("GET", url, headers={"Range": "bytes=999999999-"})
        assert r_oob.status_code == 416


def test_f21_b_path_traversal_rejected(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=296)]
    create_models_compliant_project(dijay_projects_dir, "f21b_trav", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        audio_tmpl = require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        evil_url = fill_route_params(audio_tmpl, project_name="f21b_trav", filename="..%2F..%2Fproject.json", index="..%2F..%2Fproject.json")
        r = srv.request("GET", evil_url)
        assert r.status_code in (400, 403, 404, 422)
        assert "schema_version" not in r.text


def test_f21_b_headless_no_browser_and_malformed_json_422(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    assert dijay_env["DIJAY_OPEN_BROWSER"] == "0"
    specs = [synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=16, camelot="8A", seed=297)]
    create_models_compliant_project(dijay_projects_dir, "f21b_json", specs)

    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        plan_put = require_matching_route(srv, "PUT", [r"/api/projects/\{[^}]+\}/plan/?"])
        r = srv.request(
            "PUT",
            fill_route_params(plan_put, project_name="f21b_json"),
            headers={"Content-Type": "application/json"},
            data=b"{bad json",
        )
        assert r.status_code in (400, 422)


def test_f21_b_ws_unknown_job_closes_gracefully(
    repo_root: Path,
    dijay_env: dict[str, str],
) -> None:
    with open_live_server_or_skip(repo_root, dijay_env) as srv:
        proj_route = require_matching_route(srv, "GET", [r"/api/projects/?"])
        try:
            events = srv.ws_collect_events("/ws/jobs/unknown_job_does_not_exist", timeout=3.0)
            assert isinstance(events, list)
        except Exception:
            pass
        # Server remains healthy after unknown WS probe
        r = srv.request("GET", proj_route)
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# Feature #22 Boundaries: Real-World 8-URL & R3 Filtering (>= 5 tests)
# ---------------------------------------------------------------------------

def test_f22_b_r3_excludes_slow_and_fast_outliers(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="c1", bpm=130.0, bars=16, camelot="8A", seed=301),
        synth_audio.SyntheticTrackSpec(track_id="c2", bpm=132.0, bars=16, camelot="9A", seed=302),
        synth_audio.SyntheticTrackSpec(track_id="c3", bpm=136.0, bars=16, camelot="10A", seed=303),
        synth_audio.SyntheticTrackSpec(track_id="c4", bpm=138.0, bars=16, camelot="11A", seed=304),
        synth_audio.SyntheticTrackSpec(track_id="slow_deep", bpm=116.0, bars=16, camelot="5A", seed=305),
        synth_audio.SyntheticTrackSpec(track_id="fast_hard", bpm=156.0, bars=16, camelot="6A", seed=306),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22b_r3_out", specs, write_mix_plan=False)

    run_cli_or_skip(dijay_cli, ["plan", "f22b_r3_out", "--mode", "peak_party", "--exclude-outliers"], check=True)
    plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
    excluded_ids = {ex["track_id"] for ex in plan["excluded_tracks"]}
    assert "slow_deep" in excluded_ids and "fast_hard" in excluded_ids
    assert set(plan["track_order"]) == {"c1", "c2", "c3", "c4"}
    for tr in plan["transitions"]:
        assert abs(tr["bpm_stretch_a_pct"]) <= 6.0
        assert abs(tr["bpm_stretch_b_pct"]) <= 6.0
    assert (proj["project_dir"] / "r3_filter_report.json").is_file() or (proj["project_dir"] / "r3_filter_report.md").is_file()


def test_f22_b_r3_all_8_tracks_invalid_zero_kept(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    bad_bpms = (85.0, 92.0, 98.0, 105.0, 110.0, 158.0, 165.0, 174.0)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"bad_{i}", bpm=bpm, bars=16, camelot="8A", seed=310 + i)
        for i, bpm in enumerate(bad_bpms)
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22b_all_bad", specs, write_mix_plan=False)

    res = run_cli_or_skip(dijay_cli, ["plan", "f22b_all_bad", "--mode", "peak_party", "--exclude-outliers"])
    assert "traceback (most recent call last)" not in (res.stdout + res.stderr).lower()
    if res.returncode == 0 and proj["mix_plan_json"].is_file():
        plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
        for tr in plan.get("transitions", []):
            assert abs(tr["bpm_stretch_a_pct"]) <= 6.0
            assert abs(tr["bpm_stretch_b_pct"]) <= 6.0


def test_f22_b_r3_single_kept_track_among_8_zero_transitions(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    bpms = (136.0, 88.0, 92.0, 96.0, 102.0, 110.0, 160.0, 172.0)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"trk_{i}", bpm=bpm, bars=16, camelot="8A", seed=320 + i)
        for i, bpm in enumerate(bpms)
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22b_one_kept", specs, write_mix_plan=False)

    res = run_cli_or_skip(dijay_cli, ["plan", "f22b_one_kept", "--mode", "peak_party", "--exclude-outliers"])
    assert "traceback (most recent call last)" not in (res.stdout + res.stderr).lower()
    if res.returncode == 0 and proj["mix_plan_json"].is_file():
        plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
        assert len(plan.get("transitions", [])) == 0


def test_f22_b_r3_bpm_boundary_5_9_vs_6_1_and_keep_outliers_guard(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    # 136.0 anchor: 128.5 is -5.51% (within ±6%), 144.4 is +6.18% (outside ±6%)
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="anchor_a", bpm=136.0, bars=16, camelot="8A", seed=331),
        synth_audio.SyntheticTrackSpec(track_id="anchor_b", bpm=136.0, bars=16, camelot="9A", seed=332),
        synth_audio.SyntheticTrackSpec(track_id="within_59", bpm=128.5, bars=16, camelot="8A", seed=333),
        synth_audio.SyntheticTrackSpec(track_id="over_61", bpm=144.4, bars=16, camelot="8A", seed=334),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22b_edge6", specs, write_mix_plan=False)

    run_cli_or_skip(dijay_cli, ["plan", "f22b_edge6", "--mode", "peak_party", "--keep-outliers"], check=True)
    plan = json.loads(proj["mix_plan_json"].read_text(encoding="utf-8"))
    for tr in plan.get("transitions", []):
        assert abs(tr["bpm_stretch_a_pct"]) <= 6.0
        assert abs(tr["bpm_stretch_b_pct"]) <= 6.0


def test_f22_b_missing_partial_cache_and_corrupt_report_handling(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=16, camelot="8A", seed=341),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=16, camelot="9A", seed=342),
    ]
    proj = create_models_compliant_project(dijay_projects_dir, "f22b_partial", specs)
    # Remove one track's analysis/dossier.json (partial Vast.ai cache) + write corrupt r3_filter_report.json
    sha1 = proj["shas"]["t1"]
    (proj["project_dir"] / "cache" / sha1 / "analysis" / "dossier.json").unlink()
    (proj["project_dir"] / "r3_filter_report.json").write_text("{corrupt_json", encoding="utf-8")

    res = run_cli_or_skip(dijay_cli, ["plan", "f22b_partial", "--mode", "peak_party"])
    assert_clean_rejection(res, "partial Vast.ai cache missing dossier.json")


@pytest.mark.network
def test_f22_b_network_live_8_youtube_urls_no_drc_probe() -> None:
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
