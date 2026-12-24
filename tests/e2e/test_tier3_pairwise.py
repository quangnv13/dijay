"""Tier 3 Opaque-Box Pairwise Cross-Feature Integration Tests (All 25 Pairs).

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
import subprocess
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

pytestmark = [pytest.mark.e2e, pytest.mark.tier3]


# ---------------------------------------------------------------------------
# Local Opaque-Box Helpers (No private `dijay.*` imports)
# ---------------------------------------------------------------------------

_MISSING_GPU_DEP_MARKERS = (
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


def _is_not_implemented_text(text: str) -> bool:
    low = text.lower()
    return (
        "is not available in this environment" in low
        or "not yet implemented" in low
        or "not implemented" in low
        or "notimplementederror" in low
        or any(m in low for m in _MISSING_GPU_DEP_MARKERS)
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _run_cli(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 180.0,
    check: bool = True,
) -> e2e_conftest.CLIResult:
    if args:
        dijay_cli.require_command(args[0])
    res = dijay_cli.run(args, env=env, timeout=timeout, check=False)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}"
        if _is_not_implemented_text(combined):
            e2e_conftest._skip_or_fail_missing(
                f"`dijay {' '.join(args)}` unavailable/unimplemented: {res.stderr.strip()}"
            )
        if check:
            raise AssertionError(
                f"Command `dijay {' '.join(args)}` failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return res


def _run_worker(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    timeout: float = 180.0,
) -> e2e_conftest.CLIResult:
    res = dijay_cli.run_worker(args, timeout=timeout)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}"
        if _is_not_implemented_text(combined):
            e2e_conftest._skip_or_fail_missing(
                f"`dijay-worker {' '.join(args)}` unavailable/unimplemented: {res.stderr.strip()}"
            )
        raise AssertionError(
            f"`dijay-worker {' '.join(args)}` failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


@contextmanager
def _open_live_server(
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


def _require_matching_route(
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


def _fill_route_params(template: str, **values: Any) -> str:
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


def _make_transition(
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
        "notes": "Tier 3 pairwise transition",
    }


def _create_models_compliant_project(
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
        synth_audio.write_wav_f32(p_dir / raw_rel, res.mix, sample_rate=res.sample_rate)
        synth_audio.write_wav_f32(p_dir / dec_rel, res.mix, sample_rate=res.sample_rate)
        sha = synth_audio.sha256_file(p_dir / raw_rel)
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
                "score": 0.92,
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
            max_cue_out = max(1, len(ra.downbeat_times_sec) - 3)
            raw_cue_out = (ra.vocal_quiet_bars[-1] + 1 - 3) if ra.vocal_quiet_bars else max_cue_out
            cue_out = max(1, min(max_cue_out, raw_cue_out))
            transitions.append(
                _make_transition(
                    idx,
                    order[idx],
                    order[idx + 1],
                    synth_audio.BASE_TRANSITIONS[idx % len(synth_audio.BASE_TRANSITIONS)],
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
        _write_json(
            mix_plan_path,
            {
                "project_name": project_name,
                "mode": mode,
                "track_order": order,
                "transitions": transitions,
                "excluded_tracks": excluded_tracks or [],
                "mastering_profile": mastering_profile,
                "reference_track_path": None,
                "created_at": now_iso,
                "updated_at": now_iso,
            },
        )

    _write_json(
        p_dir / "project.json",
        {
            "schema_version": "1.0",
            "project_name": project_name,
            "created_at": now_iso,
            "updated_at": now_iso,
            "tracks": tracks_dict,
            "mix_plan_path": str(mix_plan_path) if write_mix_plan else None,
            "last_export": None,
        },
    )

    return {
        "project_dir": p_dir,
        "project_json": p_dir / "project.json",
        "mix_plan_json": mix_plan_path,
        "results": results_by_id,
        "shas": shas_by_id,
    }


def _ingest_and_seed_stems(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    _run_cli(dijay_cli, ["init", proj_name], check=True)
    wav_paths: list[str] = []
    synth_by_title: dict[str, dict[str, Any]] = {}
    for spec in specs:
        out = synth_audio.write_synthetic_track(
            tmp_path / f"src_{proj_name}_{spec.track_id}", spec, write_stems=True
        )
        wav_paths.append(str(out["track_path"]))
        synth_by_title[spec.track_id] = out

    _run_cli(dijay_cli, ["add", proj_name, *wav_paths], check=True)
    proj_dir = dijay_projects_dir / proj_name
    state = _load_json(proj_dir / "project.json")

    info: dict[str, dict[str, Any]] = {}
    for tid, rec in state["tracks"].items():
        title = rec["meta"]["title"]
        sha = rec["meta"]["sha256"]
        out = synth_by_title[title]
        stems_dir = proj_dir / "cache" / sha / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sp in out["stem_paths"].items():
            (stems_dir / f"{sname}.wav").write_bytes(Path(sp).read_bytes())
        info[title] = {"track_id": tid, "sha256": sha, "synth": out}
    return proj_dir, info


def _build_schema_args(tool_schema: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    if not props:
        return candidates
    return {k: v for k, v in candidates.items() if k in props}


def _locate_preview_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    wav = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.wav"
    meta = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}.json"
    if not wav.is_file():
        candidates = sorted(previews_dir.glob("noi_*.wav"))
        assert len(candidates) > index, f"Missing preview WAV for index={index} in {previews_dir}"
        wav = candidates[index]
        meta = wav.with_suffix(".json")
    assert wav.is_file(), f"Preview WAV missing: {wav}"
    assert meta.is_file(), f"Preview JSON missing: {meta}"
    return wav, meta


def _locate_qc_files(previews_dir: Path, index: int) -> tuple[Path, Path]:
    qc_p = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_qc.json"
    plot_p = previews_dir / f"noi_{index + 1:02d}_{index + 2:02d}_plot.png"
    if not qc_p.is_file():
        candidates = sorted(previews_dir.glob("noi_*_qc.json"))
        assert len(candidates) > index, f"Missing QC JSON for index={index} in {previews_dir}"
        qc_p = candidates[index]
    assert qc_p.is_file(), f"QC JSON missing: {qc_p}"
    return qc_p, plot_p


def _assert_f32_44100_stereo(path: Path) -> tuple[np.ndarray, int]:
    assert path.is_file(), f"Missing WAV file: {path}"
    probe = e2e_conftest.probe_audio(path)
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert astream["codec_name"] == "pcm_f32le"
    assert int(astream["sample_rate"]) == 44100
    assert int(astream["channels"]) == 2
    buf, sr, subtype = e2e_conftest.read_wav_f32(path)
    assert sr == 44100
    assert "FLOAT" in subtype.upper()
    assert isinstance(buf, np.ndarray) and buf.shape[0] == 2 and buf.shape[1] > 0
    e2e_conftest.assert_no_nan_inf(buf)
    return buf, sr


def _welch_band_db(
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
        return -240.0
    mono = 0.5 * (audio_2xn[0, s:e].astype(np.float64) + audio_2xn[1, s:e].astype(np.float64))
    freqs, psd = sp_signal.welch(mono, fs=sr, nperseg=min(nperseg, len(mono)), window="hann")
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return -240.0
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    pwr = float(np.sum(psd[mask]) * df)
    return 10.0 * math.log10(pwr) if pwr > 1e-24 else -240.0


def _pearson_corr(a: Any, b: Any) -> float:
    n = min(synth_audio.buffer_num_frames(a), synth_audio.buffer_num_frames(b))
    if n == 0:
        return 0.0
    step = 1 if n < 100000 else 8
    xs = [float(a[0][i]) for i in range(0, n, step)]
    ys = [float(b[0][i]) for i in range(0, n, step)]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Pair 1: #1 x #2 (Config / DIJAY_PROJECTS_DIR -> Zero-Reencode Downloader)
# ---------------------------------------------------------------------------


def test_pair_01_f1_x_f2_config_projects_dir_routes_zero_reencode_ingest(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="p1_track", bpm=136.0, bars=4, seed=11),
        write_stems=False,
    )
    src_sha = synth["sha256"]

    # Env override (DIJAY_PROJECTS_DIR)
    _run_cli(dijay_cli, ["init", "p1_env"], check=True)
    _run_cli(dijay_cli, ["add", "p1_env", str(synth["track_path"]), "--no-audit"], check=True)
    env_proj = dijay_projects_dir / "p1_env"
    assert not (repo_root / "projects" / "p1_env").exists()
    meta_env = _load_json(env_proj / "raw" / "track_meta.json")
    _, m1 = next(iter(meta_env.items()))
    assert m1["sha256"] == src_sha
    assert synth_audio.sha256_file(env_proj / m1["raw_path"]) == src_sha

    # Explicit --projects-dir flag override
    alt_dir = tmp_path / "alt_projects"
    _run_cli(dijay_cli, ["init", "p1_flag", "--projects-dir", str(alt_dir)], check=True)
    _run_cli(
        dijay_cli,
        ["add", "p1_flag", str(synth["track_path"]), "--no-audit", "--projects-dir", str(alt_dir)],
        check=True,
    )
    flag_proj = alt_dir / "p1_flag"
    assert not (dijay_projects_dir / "p1_flag").exists()
    meta_flag = _load_json(flag_proj / "raw" / "track_meta.json")
    _, m2 = next(iter(meta_flag.items()))
    assert m2["sha256"] == src_sha
    assert synth_audio.sha256_file(flag_proj / m2["raw_path"]) == src_sha


# ---------------------------------------------------------------------------
# Pair 2: #2 x #3 (Raw Container -> Forensic Cutoff & Clipping Audit)
# ---------------------------------------------------------------------------


def test_pair_02_f2_x_f3_raw_container_feeds_forensic_cutoff_and_clip_audit(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    full_synth = synth_audio.write_synthetic_track(
        tmp_path / "src_full",
        synth_audio.SyntheticTrackSpec(track_id="p2_flac", bpm=136.0, bars=4, high_freq_mode="lossless"),
        write_stems=False,
    )
    flac_path = tmp_path / "p2_flac.flac"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(full_synth["track_path"]), str(flac_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    hot_lossy = synth_audio.write_synthetic_track(
        tmp_path / "src_lossy",
        synth_audio.SyntheticTrackSpec(
            track_id="p2_lossy", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited"
        ),
        write_stems=False,
    )
    hot_clipped = synth_audio.generate_hot_clipped_f32(
        tmp_path / "p2_hot.wav", true_peak_dbtp=3.5, duration_sec=2.0
    )

    _run_cli(dijay_cli, ["init", "p2_audit"], check=True)
    _run_cli(
        dijay_cli,
        ["add", "p2_audit", str(flac_path), str(hot_lossy["track_path"]), str(hot_clipped)],
        check=True,
    )

    proj_dir = dijay_projects_dir / "p2_audit"
    state = _load_json(proj_dir / "project.json")
    recs = list(state["tracks"].values())
    by_ext = {r["meta"]["original_ext"]: r for r in recs}

    assert "flac" in by_ext
    flac_rec = by_ext["flac"]
    assert flac_rec["audit"]["source_tier"] == "lossless_verified"
    assert flac_rec["audit"]["needs_apollo"] is False
    assert flac_rec["audit"]["spectral_cutoff_hz"] >= 20500.0
    w, h = e2e_conftest.read_png_size(proj_dir / flac_rec["audit"]["spectrogram_path"])
    assert w > 0 and h > 0

    lossy_rec = next(r for r in recs if r["meta"]["title"] == "p2_lossy")
    assert lossy_rec["audit"]["source_tier"] == "lossy_stream"
    assert lossy_rec["audit"]["needs_apollo"] is True

    hot_rec = next(r for r in recs if "p2_hot" in r["meta"]["title"])
    assert hot_rec["audit"]["warning_clipping"] is True
    assert hot_rec["audit"]["true_peak_dbtp"] > 2.0


# ---------------------------------------------------------------------------
# Pair 3: #3 x #4 (Clipped Audit -> -4 dBTP Float32 Decode + Soft De-Clipper)
# ---------------------------------------------------------------------------


def test_pair_03_f3_x_f4_clipped_audit_drives_headroom_and_soft_declip_decode(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    flat_wav = synth_audio.generate_hard_clipped_flat_top(
        tmp_path / "p3_flat.wav", consecutive_samples=16, duration_sec=2.0
    )

    _run_cli(dijay_cli, ["init", "p3_plain"], check=True)
    _run_cli(dijay_cli, ["add", "p3_plain", str(flat_wav)], check=True)
    plain_dir = dijay_projects_dir / "p3_plain"
    plain_tid, plain_rec = next(iter(_load_json(plain_dir / "project.json")["tracks"].items()))
    assert plain_rec["audit"]["warning_clipping"] is True
    assert plain_rec["audit"]["hard_clip_samples"] > 0

    _run_cli(dijay_cli, ["init", "p3_declip"], check=True)
    _run_cli(dijay_cli, ["add", "p3_declip", str(flat_wav), "--soft-declip"], check=True)
    declip_dir = dijay_projects_dir / "p3_declip"
    declip_tid, declip_rec = next(iter(_load_json(declip_dir / "project.json")["tracks"].items()))
    dec_wav = declip_dir / "decoded" / f"{declip_tid}.wav"
    buf, _ = _assert_f32_44100_stereo(dec_wav)
    _, dec_tp = e2e_conftest.measure_lufs_dbtp(dec_wav)
    assert dec_tp <= -3.9
    assert declip_rec["audit"]["decoded_true_peak_dbtp"] <= -3.9

    plain_buf, _ = _assert_f32_44100_stereo(plain_dir / "decoded" / f"{plain_tid}.wav")
    gain_lin = 10.0 ** (declip_rec["audit"]["headroom_gain_db"] / 20.0)

    def _count_plateaus(arr_2xn: np.ndarray) -> int:
        cnt = 0
        for ch in (0, 1):
            a = arr_2xn[ch]
            mask = (np.abs(a) >= 0.98 * gain_lin) & (
                np.abs(np.diff(a, prepend=a[0])) <= 2e-4 * gain_lin
            )
            cnt += int(np.sum(mask))
        return cnt

    assert _count_plateaus(buf) < _count_plateaus(plain_buf)


# ---------------------------------------------------------------------------
# Pair 4: #3 x #6 (Audit Tier -> Apollo Skip vs Run + --force-apollo)
# ---------------------------------------------------------------------------


def test_pair_04_f3_x_f6_audit_tier_controls_apollo_and_force_apollo_override(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    lossless_s = synth_audio.write_synthetic_track(
        tmp_path / "src_ll",
        synth_audio.SyntheticTrackSpec(track_id="p4_ll", bpm=136.0, bars=4, high_freq_mode="lossless"),
        write_stems=False,
    )
    lossy_s = synth_audio.write_synthetic_track(
        tmp_path / "src_ls",
        synth_audio.SyntheticTrackSpec(
            track_id="p4_ls", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited"
        ),
        write_stems=False,
    )

    _run_cli(dijay_cli, ["init", "p4_apollo"], check=True)
    _run_cli(
        dijay_cli,
        ["add", "p4_apollo", str(lossless_s["track_path"]), str(lossy_s["track_path"])],
        check=True,
    )

    _run_cli(
        dijay_cli,
        ["enhance", "p4_apollo", "--mode", "local_cpu", "--preset", "fast_demucs"],
        check=True,
    )

    proj_dir = dijay_projects_dir / "p4_apollo"
    state = _load_json(proj_dir / "project.json")
    ll_tid = next(tid for tid, r in state["tracks"].items() if r["meta"]["title"] == "p4_ll")
    ll_sha = state["tracks"][ll_tid]["meta"]["sha256"]
    ls_sha = lossy_s["sha256"]

    assert not (proj_dir / "cache" / ll_sha / "apollo.wav").exists()
    assert (proj_dir / "cache" / ls_sha / "apollo.wav").is_file()

    _run_cli(dijay_cli, ["audit", "p4_apollo", "--track-id", ll_tid, "--force-apollo"], check=True)
    _run_cli(
        dijay_cli,
        ["enhance", "p4_apollo", "--mode", "local_cpu", "--preset", "fast_demucs", "--force-apollo"],
        check=True,
    )
    assert (proj_dir / "cache" / ll_sha / "apollo.wav").is_file()


# ---------------------------------------------------------------------------
# Pair 5: #4 x #7 (Decoded Float32 WAV -> 4-Stem Parity & Phase Sum)
# ---------------------------------------------------------------------------


def test_pair_05_f4_x_f7_decoded_float32_produces_sample_aligned_four_stems(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="p5_t", bpm=136.0, bars=4, high_freq_mode="lossless"),
        write_stems=False,
    )
    _run_cli(dijay_cli, ["init", "p5_stems"], check=True)
    _run_cli(dijay_cli, ["add", "p5_stems", str(synth["track_path"])], check=True)
    _run_cli(
        dijay_cli,
        ["enhance", "p5_stems", "--mode", "local_cpu", "--preset", "fast_demucs"],
        check=True,
    )

    proj_dir = dijay_projects_dir / "p5_stems"
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    sha = state["tracks"][tid]["meta"]["sha256"]

    dec_buf, _ = _assert_f32_44100_stereo(proj_dir / "decoded" / f"{tid}.wav")
    expected_n = dec_buf.shape[1]
    stem_sum = np.zeros_like(dec_buf)
    for stem_name in ("drums", "bass", "vocals", "other"):
        s_buf, _ = _assert_f32_44100_stereo(proj_dir / "cache" / sha / "stems" / f"{stem_name}.wav")
        assert s_buf.shape[1] == expected_n
        stem_sum += s_buf
    assert _pearson_corr(dec_buf, stem_sum) > 0.85


# ---------------------------------------------------------------------------
# Pair 6: #6 x #7 (Apollo Output -> 4-Stem Separation)
# ---------------------------------------------------------------------------


def test_pair_06_f6_x_f7_apollo_restored_audio_feeds_four_stem_separation(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="p6_lossy", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited"
        ),
        write_stems=False,
    )
    _run_cli(dijay_cli, ["init", "p6_apollo_stems"], check=True)
    _run_cli(dijay_cli, ["add", "p6_apollo_stems", str(synth["track_path"])], check=True)
    _run_cli(
        dijay_cli,
        ["enhance", "p6_apollo_stems", "--mode", "local_cpu", "--preset", "fast_demucs"],
        check=True,
    )

    proj_dir = dijay_projects_dir / "p6_apollo_stems"
    sha = synth["sha256"]
    apollo_buf, _ = _assert_f32_44100_stereo(proj_dir / "cache" / sha / "apollo.wav")
    stem_sum = np.zeros_like(apollo_buf)
    for stem_name in ("drums", "bass", "vocals", "other"):
        s_buf, _ = _assert_f32_44100_stereo(proj_dir / "cache" / sha / "stems" / f"{stem_name}.wav")
        assert s_buf.shape[1] == apollo_buf.shape[1]
        stem_sum += s_buf
    assert _pearson_corr(apollo_buf, stem_sum) > 0.85


# ---------------------------------------------------------------------------
# Pair 7: #5 x #8 (gpu_batch.py Manifest -> remote_gpu.py Sync & Fallback)
# ---------------------------------------------------------------------------


def test_pair_07_f5_x_f8_worker_manifest_sync_and_vast_ssh_env_contract(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
    tmp_path: Path,
) -> None:
    if not (_REPO_ROOT / "worker" / "gpu_batch.py").is_file():
        e2e_conftest._skip_or_fail_missing("worker/gpu_batch.py not implemented yet (M2)")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="p7_trk", bpm=136.0, bars=4),
        write_stems=False,
    )
    _run_cli(dijay_cli, ["init", "p7_sync"], check=True)
    _run_cli(dijay_cli, ["add", "p7_sync", str(synth["track_path"])], check=True)

    proj_dir = dijay_projects_dir / "p7_sync"
    # Verify vast_ssh honors DIJAY_VAST_* env overrides cleanly
    free_port = e2e_conftest.find_free_port()
    bad_vast_env = {
        **dijay_env,
        "DIJAY_VAST_HOST": "127.0.0.1",
        "DIJAY_VAST_PORT": str(free_port),
        "DIJAY_VAST_USER": "tester",
    }
    res_ssh = _run_cli(
        dijay_cli, ["enhance", "p7_sync", "--mode", "vast_ssh"], env=bad_vast_env, timeout=20.0, check=False
    )
    assert res_ssh.returncode != 0
    assert "127.0.0.1" in (res_ssh.stdout + res_ssh.stderr) or str(free_port) in (res_ssh.stdout + res_ssh.stderr)

    # Verify manifest + local_cpu worker execution end-to-end
    _run_cli(
        dijay_cli,
        ["enhance", "p7_sync", "--mode", "local_cpu", "--preset", "fast_demucs"],
        check=True,
    )
    manifest = _load_json(proj_dir / "manifest.json")
    assert len(manifest["tracks"]) == 1
    assert manifest["tracks"][0]["sha256"] == synth["sha256"]
    state = _load_json(proj_dir / "project.json")
    rec = next(iter(state["tracks"].values()))
    assert rec["status"] in {"enhanced", "analyzed", "ready"}
    assert rec["analysis_sha256"] == synth["sha256"]


# ---------------------------------------------------------------------------
# Pair 8: #7 x #9 (Drums+Bass Stems -> allin1 Structure & Bar Energy Curve)
# ---------------------------------------------------------------------------


def test_pair_08_f7_x_f9_stems_drive_structure_bpm_normalization_and_bar_energy(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "p8_struct",
        [synth_audio.SyntheticTrackSpec(track_id="p8_half", bpm=69.0, bars=32, seed=81)],
    )
    _run_cli(dijay_cli, ["analyze", "p8_struct", "--mode", "local_cpu"], check=True)

    sha = info["p8_half"]["sha256"]
    st = _load_json(proj_dir / "cache" / sha / "analysis" / "structure.json")
    assert 134.0 <= float(st["bpm"]) <= 142.0
    assert len(st.get("downbeats", [])) >= 16
    assert len(st.get("segments", [])) >= 2
    bars = st.get("bars") or st.get("bar_energy") or []
    assert len(bars) >= 16


# ---------------------------------------------------------------------------
# Pair 9: #7 x #10 (Vocals Stem -> faster-whisper Word Timestamps)
# ---------------------------------------------------------------------------


def test_pair_09_f7_x_f10_vocals_stem_feeds_word_level_bar_beat_lyrics(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "p9_lyrics",
        [synth_audio.SyntheticTrackSpec(track_id="p9_vox", bpm=136.0, bars=16, seed=91)],
    )
    _run_cli(dijay_cli, ["analyze", "p9_lyrics", "--mode", "local_cpu"], check=True)

    sha = info["p9_vox"]["sha256"]
    lyr = _load_json(proj_dir / "cache" / sha / "analysis" / "lyrics.json")
    assert isinstance(lyr.get("words"), list)
    for w in lyr["words"]:
        assert "word" in w and "bar" in w and "beat" in w


# ---------------------------------------------------------------------------
# Pair 10: #9 x #11 (Beatgrid -> vocal_map Beat RMS & Phrase Gaps + Harmony)
# ---------------------------------------------------------------------------


def test_pair_10_f9_x_f11_beatgrid_aligns_vocal_map_rms_and_harmony(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "p10_vmap",
        [synth_audio.SyntheticTrackSpec(track_id="p10_t", bpm=136.0, bars=16, camelot="8A", seed=101)],
    )
    sha = info["p10_t"]["sha256"]
    res: synth_audio.SyntheticTrackResult = info["p10_t"]["synth"]["result"]
    _write_json(
        proj_dir / "cache" / sha / "analysis" / "structure.json",
        synth_audio.build_structure_json(res),
    )
    _run_cli(dijay_cli, ["analyze", "p10_vmap", "--mode", "local_cpu"], check=True)

    harm = _load_json(proj_dir / "cache" / sha / "analysis" / "harmony.json")
    assert re.match(r"^(?:[1-9]|1[0-2])[AB]$", str(harm["camelot"]))
    assert float(harm.get("key_strength", harm.get("strength", 0.0))) > 0.0

    vmap = _load_json(proj_dir / "cache" / sha / "analysis" / "vocal_map.json")
    assert isinstance(vmap, dict)
    assert any(k in vmap for k in ("vocal_beat_rms_db", "beat_rms", "quiet_gaps", "vocal_quiet_bars"))


# ---------------------------------------------------------------------------
# Pair 11: #9/#10/#11 x #12 (Analysis Outputs -> Dossier Cues & Trailing Words)
# ---------------------------------------------------------------------------


def test_pair_11_f9_f10_f11_x_f12_analysis_synthesizes_dossier_cues_and_hooks(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    spec = synth_audio.SyntheticTrackSpec(track_id="p11_t", bpm=136.0, bars=16, camelot="9A", seed=111)
    proj_dir, info = _ingest_and_seed_stems(dijay_cli, dijay_projects_dir, tmp_path, "p11_dos", [spec])
    sha = info["p11_t"]["sha256"]
    res: synth_audio.SyntheticTrackResult = info["p11_t"]["synth"]["result"]
    adir = proj_dir / "cache" / sha / "analysis"
    _write_json(adir / "structure.json", synth_audio.build_structure_json(res))
    _write_json(adir / "harmony.json", synth_audio.build_harmony_json(spec.camelot))
    _write_json(adir / "vocal_map.json", synth_audio.build_vocal_map_json(res))
    _write_json(adir / "lyrics.json", synth_audio.build_lyrics_json(res))

    _run_cli(dijay_cli, ["analyze", "p11_dos", "--mode", "local_cpu"], check=True)
    dos = _load_json(adir / "dossier.json")
    assert dos["camelot"] == "9A"
    assert len(dos.get("clean_entry_cues") or []) >= 1
    assert len(dos.get("clean_exit_cues") or []) >= 1
    exit_cues = dos["clean_exit_cues"]
    assert all(int(c["bar"]) >= 1 for c in exit_cues)
    assert any(c.get("trailing_words") for c in exit_cues) or bool(dos.get("hook_words"))


# ---------------------------------------------------------------------------
# Pair 12: #12 x #13 (Track Dossier -> Peak-Party Sequencer & Cue Selector)
# ---------------------------------------------------------------------------


def test_pair_12_f12_x_f13_dossier_cues_drive_peak_party_mix_plan(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="p12_a", bpm=128.0, bars=16, camelot="8A", seed=121),
        synth_audio.SyntheticTrackSpec(track_id="p12_b", bpm=132.0, bars=16, camelot="9A", seed=122),
        synth_audio.SyntheticTrackSpec(track_id="p12_c", bpm=136.0, bars=16, camelot="10A", seed=123),
        synth_audio.SyntheticTrackSpec(track_id="p12_d", bpm=138.0, bars=16, camelot="10B", seed=124),
    ]
    proj = _create_models_compliant_project(
        dijay_projects_dir, "p12_plan", specs, write_mix_plan=False
    )
    _run_cli(dijay_cli, ["plan", "p12_plan", "--mode", "peak_party"], check=True)

    plan = _load_json(proj["project_dir"] / "mix_plan.json")
    assert plan["mode"] == "peak_party"
    assert len(plan["track_order"]) == 4
    assert len(plan["transitions"]) == 3
    for tr in plan["transitions"]:
        assert abs(float(tr["bpm_stretch_a_pct"])) <= 6.0
        assert abs(float(tr["bpm_stretch_b_pct"])) <= 6.0
        assert int(tr["cue_out_bar"]) >= 1
        assert int(tr["cue_in_bar"]) >= 1
        assert tr["base_transition"] in synth_audio.BASE_TRANSITIONS


# ---------------------------------------------------------------------------
# Pair 13: #13 x #22 (R3 Outlier Filtering -> Excluded Report & Kept Club Plan)
# ---------------------------------------------------------------------------


def test_pair_13_f13_x_f22_outlier_bpms_excluded_with_r3_report_and_kept_cluster(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="club_1", bpm=130.0, bars=16, camelot="8A", seed=131),
        synth_audio.SyntheticTrackSpec(track_id="club_2", bpm=132.0, bars=16, camelot="9A", seed=132),
        synth_audio.SyntheticTrackSpec(track_id="club_3", bpm=136.0, bars=16, camelot="10A", seed=133),
        synth_audio.SyntheticTrackSpec(track_id="club_4", bpm=138.0, bars=16, camelot="11A", seed=134),
        synth_audio.SyntheticTrackSpec(track_id="out_116", bpm=116.0, bars=16, camelot="8A", seed=135),
        synth_audio.SyntheticTrackSpec(track_id="out_156", bpm=156.0, bars=16, camelot="8A", seed=136),
    ]
    proj = _create_models_compliant_project(
        dijay_projects_dir, "p13_r3", specs, write_mix_plan=False
    )
    _run_cli(dijay_cli, ["plan", "p13_r3", "--mode", "peak_party", "--exclude-outliers"], check=True)

    plan = _load_json(proj["project_dir"] / "mix_plan.json")
    assert set(plan["track_order"]) == {"club_1", "club_2", "club_3", "club_4"}
    excluded_ids = {ex["track_id"] for ex in plan["excluded_tracks"]}
    assert {"out_116", "out_156"}.issubset(excluded_ids)
    assert (proj["project_dir"] / "r3_filter_report.json").is_file() or (
        proj["project_dir"] / "r3_filter_report.md"
    ).is_file()


# ---------------------------------------------------------------------------
# Pair 14: #12 x #14 (Track Dossier -> MCP dijay_get_track_dossier & check_pair)
# ---------------------------------------------------------------------------


def test_pair_14_f12_x_f14_mcp_reads_dossier_and_checks_pair_compatibility(
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
) -> None:
    t_dos = dijay_mcp_client.require_tool("dijay_get_track_dossier")
    t_pair = dijay_mcp_client.require_tool("dijay_check_pair")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=134.0, bars=16, camelot="8A", seed=141),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=16, camelot="9A", seed=142),
    ]
    _create_models_compliant_project(dijay_projects_dir, "p14_mcp", specs)

    r_dos = dijay_mcp_client.call_tool(
        "dijay_get_track_dossier",
        _build_schema_args(t_dos, {"project": "p14_mcp", "track_id": "ta"}),
    )
    assert not r_dos.is_error, r_dos.text
    assert isinstance(r_dos.data, dict)
    assert r_dos.data.get("camelot") == "8A"
    assert "segments" in r_dos.data

    pair_props = t_pair.get("inputSchema", {}).get("properties", {})
    pair_args: dict[str, Any] = {"project": "p14_mcp"}
    if "track_a" in pair_props and "track_b" in pair_props:
        pair_args["track_a"], pair_args["track_b"] = "ta", "tb"
    else:
        pair_args["track_a_id"], pair_args["track_b_id"] = "ta", "tb"

    r_pair = dijay_mcp_client.call_tool("dijay_check_pair", pair_args)
    assert not r_pair.is_error, r_pair.text
    assert isinstance(r_pair.data, dict)


# ---------------------------------------------------------------------------
# Pair 15: #13 x #14 (Planner Safety Invariants -> MCP dijay_set_mix_plan)
# ---------------------------------------------------------------------------


def test_pair_15_f13_x_f14_mcp_set_mix_plan_enforces_planner_safety_invariants(
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=130.0, bars=16, camelot="8A", seed=151),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=145.0, bars=16, camelot="9A", seed=152),
    ]
    proj = _create_models_compliant_project(
        dijay_projects_dir, "p15_guard", specs, write_mix_plan=False
    )
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    key_name = "plan" if "plan" in set_props else "mix_plan"

    unsafe_plan = {
        "project_name": "p15_guard",
        "mode": "peak_party",
        "track_order": ["ta", "tb"],
        "transitions": [
            _make_transition(
                0, "ta", "tb", "bass_swap", cue_out_bar=13, cue_in_bar=1, target_bpm=145.0, bpm_a=130.0, bpm_b=145.0
            )
        ],
        "excluded_tracks": [],
    }
    res_bad = dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "p15_guard", key_name: unsafe_plan})
    assert res_bad.is_error
    assert not proj["mix_plan_json"].exists()

    safe_plan = {
        "project_name": "p15_guard",
        "mode": "peak_party",
        "track_order": ["ta", "tb"],
        "transitions": [
            _make_transition(
                0, "ta", "tb", "bass_swap", cue_out_bar=13, cue_in_bar=1, target_bpm=137.0, bpm_a=130.0, bpm_b=145.0
            )
        ],
        "excluded_tracks": [],
    }
    res_ok = dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "p15_guard", key_name: safe_plan})
    assert not res_ok.is_error, res_ok.text
    assert proj["mix_plan_json"].is_file()


# ---------------------------------------------------------------------------
# Pair 16: #14 x #17 (MCP dijay_update_transition -> dijay_qc_transition Loop)
# ---------------------------------------------------------------------------


def test_pair_16_f14_x_f17_mcp_update_and_qc_remediation_loop(
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
) -> None:
    t_qc = dijay_mcp_client.require_tool("dijay_qc_transition")
    t_upd = dijay_mcp_client.require_tool("dijay_update_transition")
    t_prev = dijay_mcp_client.require_tool("dijay_render_preview")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=136.0, bars=32, camelot="8A", seed=161),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="8A", seed=162),
    ]
    base_a = synth_audio.generate_synthetic_track(specs[0])
    t = np.arange(base_a.num_samples, dtype=np.float64) / 44100.0
    low_bleed = (0.38 * np.sin(2.0 * np.pi * 115.0 * t)).astype(np.float32)
    vox_bleed = (base_a.stems["vocals"] + np.vstack([low_bleed, low_bleed])).astype(np.float32)

    bad_tr = _make_transition(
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
    _create_models_compliant_project(
        dijay_projects_dir,
        "p16_loop",
        specs,
        transitions=[bad_tr],
        custom_stems={"ta": {"vocals": vox_bleed}},
    )

    qc_args = _build_schema_args(t_qc, {"project": "p16_loop", "index": 0, "transition_index": 0})
    res_fail = dijay_mcp_client.call_tool("dijay_qc_transition", qc_args)
    assert not res_fail.is_error, res_fail.text
    assert isinstance(res_fail.data, dict) and res_fail.data["passed"] is False

    upd_args = _build_schema_args(
        t_upd,
        {
            "project": "p16_loop",
            "index": 0,
            "transition_index": 0,
            "base_transition": "bass_swap",
            "fx_overlays": [],
            "cue_out_bar": 21,
            "cue_in_bar": 1,
        },
    )
    res_upd = dijay_mcp_client.call_tool("dijay_update_transition", upd_args)
    assert not res_upd.is_error, res_upd.text

    prev_args = _build_schema_args(t_prev, {"project": "p16_loop", "index": 0, "transition_index": 0})
    res_prev = dijay_mcp_client.call_tool("dijay_render_preview", prev_args)
    assert not res_prev.is_error, res_prev.text

    res_pass = dijay_mcp_client.call_tool("dijay_qc_transition", qc_args)
    assert not res_pass.is_error, res_pass.text
    assert isinstance(res_pass.data, dict) and res_pass.data["passed"] is True


# ---------------------------------------------------------------------------
# Pair 17: #7 x #15 (4 Stems -> pyrubberband R3 Finer Stretch Alignment)
# ---------------------------------------------------------------------------


def test_pair_17_f7_x_f15_four_stems_stretch_with_sub_5ms_beat_alignment(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=132.0, bars=32, camelot="8A", seed=171),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=138.0, bars=32, camelot="9A", seed=172),
    ]
    tr = _make_transition(
        0,
        "ta",
        "tb",
        "bass_swap",
        cue_out_bar=21,
        cue_in_bar=1,
        transition_bars=4,
        target_bpm=135.0,
        bpm_a=132.0,
        bpm_b=138.0,
    )
    proj = _create_models_compliant_project(dijay_projects_dir, "p17_stretch", specs, transitions=[tr])

    _run_cli(dijay_cli, ["preview", "p17_stretch", "--index", "0", "--single", "--qc"], check=True)
    wav, _ = _locate_preview_files(proj["project_dir"] / "previews", 0)
    _assert_f32_44100_stereo(wav)
    qc_path, _ = _locate_qc_files(proj["project_dir"] / "previews", 0)
    qc = _load_json(qc_path)
    assert qc["beat_offset_ms"] < 5.0
    assert qc["passed"] is True


# ---------------------------------------------------------------------------
# Pair 18: #15 x #16 (Stretched Stems -> Composable Base + FX Transition)
# ---------------------------------------------------------------------------


def test_pair_18_f15_x_f16_stretched_stems_compose_base_plus_fx_smoothly(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="ta", bpm=132.0, bars=32, camelot="8A", seed=181),
        synth_audio.SyntheticTrackSpec(track_id="tb", bpm=136.0, bars=32, camelot="9A", seed=182),
    ]
    tr = _make_transition(
        0,
        "ta",
        "tb",
        "bass_swap",
        fx_overlays=["filter_sweep", "riser_build"],
        cue_out_bar=21,
        cue_in_bar=1,
        transition_bars=4,
        target_bpm=134.0,
        bpm_a=132.0,
        bpm_b=136.0,
    )
    proj = _create_models_compliant_project(dijay_projects_dir, "p18_compose", specs, transitions=[tr])

    _run_cli(dijay_cli, ["preview", "p18_compose", "--index", "0", "--single", "--no-qc"], check=True)
    wav, meta_p = _locate_preview_files(proj["project_dir"] / "previews", 0)
    buf, sr = _assert_f32_44100_stereo(wav)
    meta = _load_json(meta_p)
    s_idx = int(round(meta["transition_start_sec"] * sr))
    e_idx = int(round(meta["transition_end_sec"] * sr))
    assert e2e_conftest.max_boundary_discontinuity(buf, s_idx, window=64) < 0.08
    assert e2e_conftest.max_boundary_discontinuity(buf, e_idx, window=64) < 0.08


# ---------------------------------------------------------------------------
# Pair 19: #16 x #17 (5 Base + 8 FX Outputs -> Auto-QC Metrics & Plot PNG)
# ---------------------------------------------------------------------------


def test_pair_19_f16_x_f17_composable_transitions_pass_auto_qc_and_emit_plots(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"t{i}", bpm=136.0, bars=32, camelot="8A", seed=190 + i)
        for i in range(4)
    ]
    transitions = [
        _make_transition(0, "t0", "t1", "bass_swap", fx_overlays=["riser_build"], cue_out_bar=21, cue_in_bar=1, transition_bars=4),
        _make_transition(1, "t1", "t2", "drop_cut", fx_overlays=["vinyl_brake"], cue_out_bar=21, cue_in_bar=1, transition_bars=4),
        _make_transition(2, "t2", "t3", "virtual_extended_mix", fx_overlays=["filter_sweep", "reverb_wash"], cue_out_bar=21, cue_in_bar=9, transition_bars=4),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p19_qc", specs, transitions=transitions)

    _run_cli(dijay_cli, ["preview", "p19_qc", "--all", "--qc"], check=True)
    for idx in range(3):
        qc_p, plot_p = _locate_qc_files(proj["project_dir"] / "previews", idx)
        qc = _load_json(qc_p)
        assert qc["passed"] is True, f"Transition {idx} QC issues: {qc.get('issues')}"
        assert qc["beat_offset_ms"] < 5.0
        assert qc["true_peak_dbtp"] <= 0.0
        if idx == 0 and qc.get("bass_swap_attenuation_db") is not None:
            assert qc["bass_swap_attenuation_db"] > 30.0
        w, h = e2e_conftest.read_png_size(plot_p)
        assert w >= 400 and h >= 200


# ---------------------------------------------------------------------------
# Pair 20: #16 x #18 (Single Transition Edit -> Isolated Preview Re-Render)
# ---------------------------------------------------------------------------


def test_pair_20_f16_x_f18_isolated_preview_rerender_after_single_transition_edit(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"t{i}", bpm=136.0, bars=32, camelot="8A", seed=200 + i)
        for i in range(3)
    ]
    transitions = [
        _make_transition(0, "t0", "t1", "bass_swap", cue_out_bar=21, cue_in_bar=1, transition_bars=4),
        _make_transition(1, "t1", "t2", "drop_cut", cue_out_bar=21, cue_in_bar=1, transition_bars=4),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p20_iso", specs, transitions=transitions)

    _run_cli(dijay_cli, ["preview", "p20_iso", "--all", "--qc"], check=True)
    w0, _ = _locate_preview_files(proj["project_dir"] / "previews", 0)
    w1, _ = _locate_preview_files(proj["project_dir"] / "previews", 1)
    sha0_before = synth_audio.sha256_file(w0)
    sha1_before = synth_audio.sha256_file(w1)
    mtime1_before = w1.stat().st_mtime_ns

    plan = _load_json(proj["mix_plan_json"])
    plan["transitions"][0]["base_transition"] = "virtual_extended_mix"
    plan["transitions"][0]["fx_overlays"] = [{"fx_type": "filter_sweep", "params": {}}]
    _write_json(proj["mix_plan_json"], plan)

    _run_cli(dijay_cli, ["preview", "p20_iso", "--index", "0", "--single", "--qc"], check=True)
    assert synth_audio.sha256_file(w0) != sha0_before
    assert synth_audio.sha256_file(w1) == sha1_before
    assert w1.stat().st_mtime_ns == mtime1_before


# ---------------------------------------------------------------------------
# Pair 21: #18 x #19 (mix_unmastered_f32.wav -> PA Mastering Chain Profiles)
# ---------------------------------------------------------------------------


def test_pair_21_f18_x_f19_unmastered_render_feeds_pa_club_and_youtube_mastering(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", include_rumble=True, seed=211),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", include_rumble=True, seed=212),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p21_master", specs)

    _run_cli(dijay_cli, ["render", "p21_master"], check=True)
    unm_path = proj["project_dir"] / "exports" / "mix_unmastered_f32.wav"
    u_buf, sr = _assert_f32_44100_stereo(unm_path)

    _run_cli(dijay_cli, ["master", "p21_master", "--profile", "pa_club"], check=True)
    pa_wav = proj["project_dir"] / "exports" / "set_final_pa.wav"
    lufs_pa, tp_pa = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -10.5 <= lufs_pa <= -9.5
    assert tp_pa <= -0.95
    m_buf, _, _ = e2e_conftest.read_wav_f32(pa_wav)
    u_rumble = _welch_band_db(u_buf, sr, 25.0, 40.0, 5.0, 24.0) - _welch_band_db(u_buf, sr, 25.0, 40.0, 45.0, 120.0)
    m_rumble = _welch_band_db(m_buf, sr, 25.0, 40.0, 5.0, 24.0) - _welch_band_db(m_buf, sr, 25.0, 40.0, 45.0, 120.0)
    assert (u_rumble - m_rumble) >= 12.0

    _run_cli(dijay_cli, ["master", "p21_master", "--profile", "youtube"], check=True)
    lufs_yt, tp_yt = e2e_conftest.measure_lufs_dbtp(pa_wav)
    assert -14.5 <= lufs_yt <= -13.5
    assert tp_yt <= -0.95


# ---------------------------------------------------------------------------
# Pair 22: #19 x #20 (PA Master -> 16-bit WAV, 24-bit FLAC, CUE, Tracklist, A/B)
# ---------------------------------------------------------------------------


def test_pair_22_f19_x_f20_pa_master_exports_all_formats_cue_tracklist_and_ab(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=134.0, bars=32, camelot="8A", seed=221),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=222),
        synth_audio.SyntheticTrackSpec(track_id="t2", bpm=138.0, bars=32, camelot="10A", seed=223),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p22_exp", specs)
    _run_cli(dijay_cli, ["render", "p22_exp"], check=True)
    _run_cli(dijay_cli, ["master", "p22_exp", "--profile", "pa_club", "--ab"], check=True)

    exp = proj["project_dir"] / "exports"
    pa_wav = exp / "set_final_pa.wav"
    hdr = synth_audio.inspect_wav_header(pa_wav)
    assert hdr.audio_format == 1 and hdr.bits_per_sample == 16 and hdr.sample_rate == 44100

    flac_p = exp / "set_final_archive.flac"
    assert flac_p.is_file()
    fstream = next(s for s in e2e_conftest.probe_audio(flac_p)["streams"] if s["codec_type"] == "audio")
    assert fstream["codec_name"] == "flac" and int(fstream.get("bits_per_raw_sample") or 24) == 24

    cue_entries = e2e_conftest.parse_cue_file(exp / "set_final.cue")
    tl_entries = e2e_conftest.parse_tracklist_file(exp / "tracklist.txt")
    assert len(cue_entries) == 3 and len(tl_entries) == 3
    for c, tl in zip(cue_entries, tl_entries):
        assert abs(c["start_sec"] - tl["start_sec"]) <= 1.0

    lufs_pre, _ = e2e_conftest.measure_lufs_dbtp(exp / "ab_pre_master_12lufs.wav")
    lufs_post, _ = e2e_conftest.measure_lufs_dbtp(exp / "ab_post_master_12lufs.wav")
    assert -12.5 <= lufs_pre <= -11.5
    assert -12.5 <= lufs_post <= -11.5
    assert abs(lufs_pre - lufs_post) <= 0.5


# ---------------------------------------------------------------------------
# Pair 23: #14 x #20 (MCP dijay_render_master -> Multi-Format Exporter)
# ---------------------------------------------------------------------------


def test_pair_23_f14_x_f20_mcp_render_master_triggers_multiformat_export(
    dijay_projects_dir: Path,
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
) -> None:
    t_master = dijay_mcp_client.require_tool("dijay_render_master")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=231),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=232),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p23_mcpmaster", specs)
    _run_cli(dijay_cli, ["render", "p23_mcpmaster"], check=True)

    args = _build_schema_args(t_master, {"project": "p23_mcpmaster", "profile": "pa_club"})
    res = dijay_mcp_client.call_tool("dijay_render_master", args)
    assert not res.is_error, res.text

    exp = proj["project_dir"] / "exports"
    assert (exp / "set_final_pa.wav").is_file()
    assert (exp / "set_final_archive.flac").is_file()
    assert (exp / "set_final.cue").is_file()
    assert (exp / "tracklist.txt").is_file()
    lufs, dbtp = e2e_conftest.measure_lufs_dbtp(exp / "set_final_pa.wav")
    assert -10.5 <= lufs <= -9.5
    assert dbtp <= -0.95


# ---------------------------------------------------------------------------
# Pair 24: #18 x #21 (Preview WAVs -> FastAPI HTTP Range 206 Streaming)
# ---------------------------------------------------------------------------


def test_pair_24_f18_x_f21_rendered_preview_streams_via_http_206_range(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=241),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=242),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p24_stream", specs)
    _run_cli(dijay_cli, ["preview", "p24_stream", "--index", "0", "--single", "--qc"], check=True)
    prev_wav, _ = _locate_preview_files(proj["project_dir"] / "previews", 0)

    with _open_live_server(repo_root, dijay_env) as srv:
        prev_list = _require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/previews/?"])
        r_list = srv.request("GET", _fill_route_params(prev_list, project_name="p24_stream"))
        assert r_list.status_code == 200
        assert prev_wav.stem in r_list.text

        audio_tmpl = _require_matching_route(
            srv,
            "GET",
            [
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/audio/?",
                r"/api/projects/\{[^}]+\}/previews/\{[^}]+\}/?",
            ],
        )
        audio_url = _fill_route_params(
            audio_tmpl, project_name="p24_stream", filename=prev_wav.name, index=prev_wav.name
        )
        r_206 = srv.fetch_range(audio_url, 0, 65535)
        if r_206.status_code == 404:
            audio_url = _fill_route_params(audio_tmpl, project_name="p24_stream", index=0)
            r_206 = srv.fetch_range(audio_url, 0, 65535)
        assert r_206.status_code == 206
        assert r_206.headers.get("content-range", "").startswith("bytes 0-65535/")
        assert len(r_206.body) == 65536
        assert r_206.body[:4] == b"RIFF"


# ---------------------------------------------------------------------------
# Pair 25: #13/#18/#20 x #21 (FastAPI REST -> Plan Edit + Preview + Export)
# ---------------------------------------------------------------------------


def test_pair_25_f13_f18_f20_x_f21_api_edits_plan_rerenders_preview_and_exports(
    repo_root: Path,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="t0", bpm=136.0, bars=32, camelot="8A", seed=251),
        synth_audio.SyntheticTrackSpec(track_id="t1", bpm=136.0, bars=32, camelot="9A", seed=252),
    ]
    proj = _create_models_compliant_project(dijay_projects_dir, "p25_api_e2e", specs)

    with _open_live_server(repo_root, dijay_env) as srv:
        plan_get = _require_matching_route(srv, "GET", [r"/api/projects/\{[^}]+\}/plan/?"])
        plan_data = srv.request("GET", _fill_route_params(plan_get, project_name="p25_api_e2e")).json()

        tr_patch = _find_matching_route(
            srv, "PATCH", [r"/api/projects/\{[^}]+\}/plan/transitions/\{[^}]+\}/?"]
        )
        if tr_patch is not None:
            r_upd = srv.request(
                "PATCH",
                _fill_route_params(tr_patch, project_name="p25_api_e2e", index=0),
                json_body={"base_transition": "drop_cut", "fx_overlays": ["filter_sweep"]},
            )
        else:
            plan_put = _require_matching_route(srv, "PUT", [r"/api/projects/\{[^}]+\}/plan/?"])
            plan_data["transitions"][0]["base_transition"] = "drop_cut"
            plan_data["transitions"][0]["fx_overlays"] = ["filter_sweep"]
            r_upd = srv.request(
                "PUT",
                _fill_route_params(plan_put, project_name="p25_api_e2e"),
                json_body=plan_data,
            )
        assert r_upd.status_code in (200, 201)
        assert _load_json(proj["mix_plan_json"])["transitions"][0]["base_transition"] == "drop_cut"

        prev_post = _require_matching_route(
            srv,
            "POST",
            [
                r"/api/projects/\{[^}]+\}/previews/?",
                r"/api/projects/\{[^}]+\}/render/?",
            ],
        )
        r_prev = srv.request(
            "POST",
            _fill_route_params(prev_post, project_name="p25_api_e2e"),
            json_body={"index": 0, "all_transitions": False},
        )
        assert r_prev.status_code in (200, 201, 202)
        if isinstance(r_prev.json(), dict) and r_prev.json().get("ws_url"):
            srv.ws_collect_events(str(r_prev.json()["ws_url"]), timeout=15.0)

        exp_post = _require_matching_route(srv, "POST", [r"/api/projects/\{[^}]+\}/export/?"])
        r_exp = srv.request(
            "POST",
            _fill_route_params(exp_post, project_name="p25_api_e2e"),
            json_body={"profile": "youtube"},
        )
        assert r_exp.status_code in (200, 201, 202)
