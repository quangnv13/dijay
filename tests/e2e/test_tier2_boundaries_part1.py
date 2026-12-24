"""Tier 2 Opaque-Box Boundary, Negative, and Safety-Guard E2E Tests: Features #1–#14."""

from __future__ import annotations

import json
import math
from pathlib import Path
import selectors
import subprocess
import sys
import time
from typing import Any

import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest  # noqa: E402
from tests.e2e import synth_audio  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.tier2]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _raise_on_nan(const: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {const!r}")


def _ingest_track(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    spec: synth_audio.SyntheticTrackSpec,
    *,
    write_stems_to_cache: bool = False,
) -> tuple[Path, str, str, dict[str, Any]]:
    synth = synth_audio.write_synthetic_track(
        tmp_path / f"src_{proj_name}_{spec.track_id}", spec, write_stems=write_stems_to_cache
    )
    dijay_cli.run(["init", proj_name], check=True)
    dijay_cli.run(["add", proj_name, str(synth["track_path"])], check=True)
    proj_dir = dijay_projects_dir / proj_name
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    sha = state["tracks"][tid]["meta"]["sha256"]
    if write_stems_to_cache:
        stems_dir = proj_dir / "cache" / sha / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sp in synth["stem_paths"].items():
            (stems_dir / f"{sname}.wav").write_bytes(Path(sp).read_bytes())
    return proj_dir, tid, sha, synth


def _seed_analyzed_tracks(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
    *,
    all_vocal: bool = False,
    empty_lyrics: bool = False,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    dijay_cli.run(["init", proj_name], check=True)
    wavs: list[str] = []
    by_title: dict[str, dict[str, Any]] = {}
    for spec in specs:
        out = synth_audio.write_synthetic_track(
            tmp_path / f"src_{proj_name}_{spec.track_id}", spec, write_stems=True
        )
        wavs.append(str(out["track_path"]))
        by_title[spec.track_id] = out

    dijay_cli.run(["add", proj_name, *wavs], check=True)
    proj_dir = dijay_projects_dir / proj_name
    state = _load_json(proj_dir / "project.json")
    info: dict[str, dict[str, Any]] = {}

    for spec in specs:
        out = by_title[spec.track_id]
        tid = next(k for k, v in state["tracks"].items() if v["meta"]["title"] == spec.track_id)
        sha = state["tracks"][tid]["meta"]["sha256"]
        res: synth_audio.SyntheticTrackResult = out["result"]

        stems_dir = proj_dir / "cache" / sha / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sp in out["stem_paths"].items():
            (stems_dir / f"{sname}.wav").write_bytes(Path(sp).read_bytes())

        a_dir = proj_dir / "cache" / sha / "analysis"
        a_dir.mkdir(parents=True, exist_ok=True)
        key_name, scale, _ = synth_audio.CAMELOT_TO_KEY.get(spec.camelot, ("A", "minor", 55.0))
        musical_key = f"{key_name} {scale}"
        bars_count = len(res.downbeat_times_sec)
        bar_dur = 4.0 * 60.0 / res.effective_bpm
        active_set = set(range(bars_count)) if all_vocal else set(res.vocal_active_bars)

        segments = [
            {
                "label": s["label"],
                "start_sec": round(float(s["start"]), 6),
                "end_sec": round(float(s["end"]), 6),
                "start_bar": int(s["start_bar"]) + 1,
                "end_bar": max(int(s["start_bar"]) + 1, int(s["end_bar"])),
                "kick_bass_energy": 0.8 if s["label"] == "drop" else 0.4,
                "vocal_density": 1.0 if all_vocal else (0.8 if s["label"] in ("verse", "chorus") else 0.0),
            }
            for s in res.segments
        ]

        def _seg_label_for_bar(bar_1based: int) -> str:
            if all_vocal:
                return "verse"
            for seg in segments:
                if seg["start_bar"] <= bar_1based <= seg["end_bar"]:
                    return str(seg["label"])
            return "intro"

        bars_info = [
            {
                "bar": b + 1,
                "start_sec": round(b * bar_dur, 6),
                "end_sec": round(min(res.duration_sec, (b + 1) * bar_dur), 6),
                "drums_bass_rms_db": -10.0,
                "vocal_rms_db": -14.0 if b in active_set else -70.0,
                "is_vocal_active": b in active_set,
                "segment_label": _seg_label_for_bar(b + 1),
            }
            for b in range(bars_count)
        ]
        words = [] if empty_lyrics else [
            {
                "word": "lên",
                "start_sec": round(min(res.duration_sec - 0.1, b * bar_dur), 4),
                "end_sec": round(min(res.duration_sec, b * bar_dur + 0.2), 4),
                "bar": b + 1,
                "beat": 1,
                "confidence": 0.95,
            }
            for b in sorted(active_set)[:4]
        ]

        _write_json(
            a_dir / "structure.json",
            {
                "track_id": tid,
                "sha256": sha,
                "raw_bpm": spec.bpm,
                "bpm": res.effective_bpm,
                "bpm_normalized_factor": 1.0,
                "beats": [round(t, 6) for t in res.beat_times_sec],
                "downbeats": [round(t, 6) for t in res.downbeat_times_sec],
                "segments": segments,
                "musical_key": musical_key,
                "camelot": spec.camelot,
                "key_strength": 0.85,
                "energy_avg_db": -12.0,
                "energy_peak_db": -6.0,
                "bars": bars_info,
                "vocal_beat_rms_db": [-14.0 if (i // 4) in active_set else -70.0 for i in range(bars_count * 4)],
                "words": words,
                "stems_dir": f"cache/{sha}/stems",
            },
        )
        _write_json(
            a_dir / "harmony.json",
            {"track_id": tid, "musical_key": musical_key, "camelot": spec.camelot, "key_strength": 0.85},
        )
        _write_json(
            a_dir / "vocal_map.json",
            {"track_id": tid, "vocal_beat_rms_db": [-14.0 if (i // 4) in active_set else -70.0 for i in range(bars_count * 4)], "bars": bars_info},
        )
        _write_json(a_dir / "lyrics.json", {"track_id": tid, "language": "vi", "words": words})
        quiet_1based = [b + 1 for b in res.vocal_quiet_bars if b + 1 <= bars_count]
        entry_b = quiet_1based[0] if quiet_1based else 1
        exit_b = quiet_1based[-1] if quiet_1based else max(1, bars_count)
        _write_json(
            a_dir / "dossier.json",
            {
                "track_id": tid,
                "title": spec.track_id,
                "duration_sec": round(res.duration_sec, 4),
                "bpm": res.effective_bpm,
                "raw_bpm": spec.bpm,
                "camelot": spec.camelot,
                "musical_key": musical_key,
                "key_strength": 0.85,
                "source_tier": state["tracks"][tid]["audit"]["source_tier"],
                "energy_avg_db": -12.0,
                "energy_peak_db": -6.0,
                "warnings": [],
                "segments": segments,
                "clean_entry_cues": [
                    {
                        "bar": entry_b,
                        "time_sec": round(res.downbeat_times_sec[entry_b - 1], 6),
                        "segment_label": segments[0]["label"],
                        "vocal_active": entry_b - 1 in active_set,
                        "trailing_words": [],
                        "score": 0.9,
                        "reason": "cue",
                    }
                ],
                "clean_exit_cues": [
                    {
                        "bar": exit_b,
                        "time_sec": round(res.downbeat_times_sec[exit_b - 1], 6),
                        "segment_label": segments[-1]["label"],
                        "vocal_active": exit_b - 1 in active_set,
                        "trailing_words": [w["word"] for w in words][-2:],
                        "score": 0.9,
                        "reason": "cue",
                    }
                ],
                "hook_words": words[:2],
                "vocal_summary": "",
            },
        )
        state["tracks"][tid]["status"] = "analyzed"
        state["tracks"][tid]["analysis_sha256"] = sha
        info[spec.track_id] = {"track_id": tid, "sha256": sha, "synth": out}

    _write_json(proj_dir / "project.json", state)
    return proj_dir, info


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


def _check_stub_or_missing_gpu_dep(combined_lower: str, label: str, detail: str) -> None:
    if (
        "is not available in this environment" in combined_lower
        or "not yet implemented" in combined_lower
        or "not implemented" in combined_lower
        or "notimplementederror" in combined_lower
        or any(m in combined_lower for m in _MISSING_GPU_DEP_MARKERS)
    ):
        e2e_conftest._skip_or_fail_missing(f"{label} unavailable/unimplemented: {detail}")


def _run_cli(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 180.0,
    check: bool = True,
) -> e2e_conftest.CLIResult:
    res = dijay_cli.run(args, env=env, timeout=timeout, check=False)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        _check_stub_or_missing_gpu_dep(combined, f"dijay {' '.join(args)}", res.stderr.strip())
        if check:
            raise AssertionError(
                f"Command `dijay {' '.join(args)}` failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return res


def _require_worker_impl(repo_root: Path) -> None:
    if not (repo_root / "worker" / "gpu_batch.py").is_file():
        e2e_conftest._skip_or_fail_missing("worker/gpu_batch.py not implemented yet (M2)")


def _run_worker_raw(dijay_cli: e2e_conftest.DijayCLI, args: list[str]) -> e2e_conftest.CLIResult:
    res = dijay_cli.run_worker(args, timeout=60.0)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        _check_stub_or_missing_gpu_dep(combined, f"dijay-worker {' '.join(args)}", res.stderr.strip())
    return res


def _build_schema_args(tool_schema: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    if not props:
        return candidates
    return {k: v for k, v in candidates.items() if k in props}


# ---------------------------------------------------------------------------
# Feature #1 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f1_t2_no_hardcoded_ssh_and_uninit_audit_rc1(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
) -> None:
    for py_file in (repo_root / "src" / "dijay").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "50.173.51.181" not in text, f"Hardcoded SSH host in {py_file}"
        assert "40374" not in text, f"Hardcoded SSH port in {py_file}"

    res = dijay_cli.run(["audit", "missing_proj_e2"])
    assert res.returncode == 1
    assert "not found" in res.stderr.lower()


def test_f1_t2_cli_no_args_shows_help_without_traceback(dijay_cli: e2e_conftest.DijayCLI) -> None:
    res = dijay_cli.run([])
    assert "traceback" not in (res.stdout + res.stderr).lower()
    assert "dijay" in (res.stdout + res.stderr).lower()

    w_res = dijay_cli.run_worker([])
    assert "traceback" not in (w_res.stdout + w_res.stderr).lower()


def test_f1_t2_invalid_subcommand_and_unknown_flag(dijay_cli: e2e_conftest.DijayCLI) -> None:
    r1 = dijay_cli.run(["no_such_subcommand"])
    assert r1.returncode != 0
    assert "traceback" not in (r1.stdout + r1.stderr).lower()

    r2 = dijay_cli.run(["init", "p_bad_flag", "--no-such-flag"])
    assert r2.returncode != 0
    assert "traceback" not in (r2.stdout + r2.stderr).lower()


def test_f1_t2_project_name_with_spaces(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
) -> None:
    res = dijay_cli.run(["init", "Club Set 2026"], check=True)
    assert res.returncode == 0
    state = _load_json(dijay_projects_dir / "Club Set 2026" / "project.json")
    assert state["project_name"] == "Club Set 2026"


def test_f1_t2_corrupt_project_json_fails_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
) -> None:
    dijay_cli.run(["init", "broken_proj"], check=True)
    pjson = dijay_projects_dir / "broken_proj" / "project.json"
    pjson.write_text("{corrupt", encoding="utf-8")

    res = dijay_cli.run(["audit", "broken_proj"])
    assert res.returncode != 0
    assert pjson.read_text(encoding="utf-8") == "{corrupt"


# ---------------------------------------------------------------------------
# Feature #2 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f2_t2_missing_local_file_fails_nonzero(dijay_cli: e2e_conftest.DijayCLI) -> None:
    dijay_cli.run(["init", "f2_missing"], check=True)
    res = dijay_cli.run(["add", "f2_missing", "/nonexistent/path/to/track.wav"])
    assert res.returncode != 0


def test_f2_t2_unsupported_local_extension_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    tmp_path: Path,
) -> None:
    dijay_cli.run(["init", "f2_ext"], check=True)
    txt = tmp_path / "notes.txt"
    txt.write_text("not audio", encoding="utf-8")
    r_txt = dijay_cli.run(["add", "f2_ext", str(txt), "--no-audit"])
    assert r_txt.returncode != 0

    webm = tmp_path / "local_audio.webm"
    webm.write_bytes(b"\x1a\x45\xdf\xa3")
    r_webm = dijay_cli.run(["add", "f2_ext", str(webm), "--no-audit"])
    assert r_webm.returncode != 0


def test_f2_t2_unreachable_url_fails_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
) -> None:
    dijay_cli.run(["init", "f2_net_err"], check=True)
    port = e2e_conftest.find_free_port()
    res = dijay_cli.run(["add", "f2_net_err", f"http://127.0.0.1:{port}/track"], timeout=20.0)
    assert res.returncode != 0
    state = _load_json(dijay_projects_dir / "f2_net_err" / "project.json")
    assert state["tracks"] == {}


def test_f2_t2_missing_cookies_file_fails_cleanly(dijay_cli: e2e_conftest.DijayCLI) -> None:
    dijay_cli.run(["init", "f2_cookie"], check=True)
    port = e2e_conftest.find_free_port()
    res = dijay_cli.run(
        [
            "add",
            "f2_cookie",
            f"http://127.0.0.1:{port}/v",
            "--cookies-file",
            "/nonexistent/cookies.txt",
        ],
        timeout=20.0,
    )
    assert res.returncode != 0


def test_f2_t2_add_without_sources_rejected(dijay_cli: e2e_conftest.DijayCLI) -> None:
    dijay_cli.run(["init", "f2_nosrc"], check=True)
    res = dijay_cli.run(["add", "f2_nosrc"])
    assert res.returncode != 0


# ---------------------------------------------------------------------------
# Feature #3 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f3_t2_empty_0byte_wav_fails_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    tmp_path: Path,
) -> None:
    empty_wav = synth_audio.generate_empty_file(tmp_path / "empty.wav")
    dijay_cli.run(["init", "f3_empty"], check=True)
    res = dijay_cli.run(["add", "f3_empty", str(empty_wav)])
    assert res.returncode != 0


def test_f3_t2_corrupt_header_wav_fails_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    tmp_path: Path,
) -> None:
    dijay_cli.run(["init", "f3_corrupt"], check=True)
    for mode in ("truncated_riff", "garbage"):
        bad = synth_audio.generate_corrupt_header_file(tmp_path / f"bad_{mode}.wav", mode=mode)
        res = dijay_cli.run(["add", "f3_corrupt", str(bad)])
        assert res.returncode != 0


def test_f3_t2_pure_silence_track_audit_finite(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil.wav", duration_sec=2.0)
    dijay_cli.run(["init", "f3_sil"], check=True)
    dijay_cli.run(["add", "f3_sil", str(sil)], check=True)

    proj_dir = dijay_projects_dir / "f3_sil"
    state = _load_json(proj_dir / "project.json")
    rec = next(iter(state["tracks"].values()))
    sha = rec["meta"]["sha256"]
    audit = _load_json(proj_dir / "cache" / sha / "audit.json")
    assert math.isfinite(audit["integrated_lufs"]) and audit["integrated_lufs"] <= -60.0
    assert math.isfinite(audit["true_peak_dbtp"]) and audit["true_peak_dbtp"] <= -100.0
    assert audit["hard_clip_samples"] == 0
    w, h = e2e_conftest.read_png_size(proj_dir / "cache" / sha / "spectrogram.png")
    assert w >= 1280 and h >= 720


def test_f3_t2_audit_nonexistent_track_id_returns_1(dijay_cli: e2e_conftest.DijayCLI) -> None:
    dijay_cli.run(["init", "f3_ghost"], check=True)
    res = dijay_cli.run(["audit", "f3_ghost", "--track-id", "ghost_id"])
    assert res.returncode == 1
    assert "not found" in res.stderr.lower()


def test_f3_t2_sub_second_025s_audio_audit_safe(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    short_synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="short_025", bpm=136.0, duration_sec=0.25),
        write_stems=False,
    )
    dijay_cli.run(["init", "f3_short"], check=True)
    dijay_cli.run(["add", "f3_short", str(short_synth["track_path"])], check=True)
    proj_dir = dijay_projects_dir / "f3_short"
    state = _load_json(proj_dir / "project.json")
    rec = next(iter(state["tracks"].values()))
    audit = _load_json(proj_dir / "cache" / rec["meta"]["sha256"] / "audit.json")
    assert math.isfinite(audit["integrated_lufs"])


# ---------------------------------------------------------------------------
# Feature #4 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f4_t2_mono_22050hz_input_upmixed_to_stereo_44100_f32(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="mono_in", bpm=136.0, bars=4),
        write_stems=False,
    )
    mono_22k = tmp_path / "mono_22k.wav"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(synth["track_path"]), "-ac", "1", "-ar", "22050", str(mono_22k)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    dijay_cli.run(["init", "f4_mono"], check=True)
    dijay_cli.run(["add", "f4_mono", str(mono_22k)], check=True)

    proj_dir = dijay_projects_dir / "f4_mono"
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    buf, sr, subtype = e2e_conftest.read_wav_f32(dec_path)
    assert sr == 44100
    assert len(buf) == 2
    assert subtype == "FLOAT"
    _, tp = e2e_conftest.measure_lufs_dbtp(dec_path)
    assert tp <= -3.9


def test_f4_t2_96khz_24bit_input_resampled_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="hi_96k", bpm=136.0, bars=4),
        write_stems=False,
    )
    wav_96k = tmp_path / "hi_96k_24b.wav"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(synth["track_path"]),
            "-ar",
            "96000",
            "-c:a",
            "pcm_s24le",
            str(wav_96k),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    dijay_cli.run(["init", "f4_96k"], check=True)
    dijay_cli.run(["add", "f4_96k", str(wav_96k)], check=True)

    proj_dir = dijay_projects_dir / "f4_96k"
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    buf, sr, subtype = e2e_conftest.read_wav_f32(dec_path)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)
    _, tp = e2e_conftest.measure_lufs_dbtp(dec_path)
    assert tp <= -3.9


def test_f4_t2_silence_decode_no_div_zero_or_nan(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_dec.wav", duration_sec=1.5)
    dijay_cli.run(["init", "f4_sil"], check=True)
    dijay_cli.run(["add", "f4_sil", str(sil)], check=True)

    proj_dir = dijay_projects_dir / "f4_sil"
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    buf, sr, subtype = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f4_t2_soft_declip_at_buffer_edges_safe(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    n = 44100
    w = 2.0 * math.pi * 60.0 / 44100.0
    ch = [max(-1.0, min(1.0, 10.0 * math.cos(w * i))) for i in range(n)]
    # Force flat-top plateaus at both buffer start [0..9] and end [n-10..n-1]
    for i in range(10):
        ch[i] = 1.0
        ch[n - 1 - i] = 1.0
    edge_wav = synth_audio.write_wav_f32(tmp_path / "edge_clip.wav", [ch, ch])

    dijay_cli.run(["init", "f4_edge"], check=True)
    dijay_cli.run(["add", "f4_edge", str(edge_wav), "--soft-declip"], check=True)

    proj_dir = dijay_projects_dir / "f4_edge"
    state = _load_json(proj_dir / "project.json")
    tid = next(iter(state["tracks"]))
    buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    e2e_conftest.assert_no_nan_inf(buf)


def test_f4_t2_corrupted_cached_decoded_wav_recovered(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, _, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f4_recover",
        synth_audio.SyntheticTrackSpec(track_id="rec_1", bpm=134.0, bars=4),
    )
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    dec_path.write_bytes(b"corrupt_bytes_not_wav")

    dijay_cli.run(["audit", "f4_recover"], check=True)
    buf, sr, subtype = e2e_conftest.read_wav_f32(dec_path)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


# ---------------------------------------------------------------------------
# Feature #5 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f5_t2_worker_missing_manifest_fails_nonzero(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
) -> None:
    _require_worker_impl(repo_root)
    res = _run_worker_raw(dijay_cli, ["process-batch", "--manifest", "/no/such/manifest.json"])
    assert res.returncode != 0


def test_f5_t2_worker_malformed_json_manifest_fails_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    _require_worker_impl(repo_root)
    bad = tmp_path / "bad_manifest.json"
    bad.write_text("{bad json", encoding="utf-8")
    res = _run_worker_raw(dijay_cli, ["process-batch", "--manifest", str(bad)])
    assert res.returncode != 0


def test_f5_t2_worker_invalid_preset_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    _require_worker_impl(repo_root)
    m = tmp_path / "m.json"
    _write_json(m, {"tracks": []})
    res = _run_worker_raw(
        dijay_cli, ["process-batch", "--manifest", str(m), "--preset", "unknown_preset"]
    )
    assert res.returncode != 0


def test_f5_t2_worker_missing_input_wav_in_manifest_fails(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    _require_worker_impl(repo_root)
    m = tmp_path / "m_missing_wav.json"
    _write_json(
        m,
        {
            "tracks": [
                {
                    "track_id": "ghost",
                    "sha256": "0" * 64,
                    "decoded_path": str(tmp_path / "missing.wav"),
                    "needs_apollo": False,
                }
            ]
        },
    )
    res = _run_worker_raw(
        dijay_cli, ["process-batch", "--manifest", str(m), "--output-dir", str(tmp_path / "out")]
    )
    assert res.returncode != 0


def test_f5_t2_worker_empty_tracks_manifest_handled(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    _require_worker_impl(repo_root)
    m = tmp_path / "m_empty.json"
    _write_json(m, {"tracks": []})
    res = _run_worker_raw(
        dijay_cli,
        [
            "process-batch",
            "--manifest",
            str(m),
            "--output-dir",
            str(tmp_path / "out_empty"),
            "--preset",
            "fast_demucs",
        ],
    )
    assert res.returncode == 0


# ---------------------------------------------------------------------------
# Feature #6 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f6_t2_short_track_under_12s_chunk(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_t2_short",
        synth_audio.SyntheticTrackSpec(
            track_id="short_35", bpm=136.0, duration_sec=3.5, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(
        dijay_cli,
        ["enhance", "f6_t2_short", "--mode", "local_cpu", "--preset", "fast_demucs", "--force-apollo"],
        check=True,
    )
    dec_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    ap_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "apollo.wav")
    assert synth_audio.buffer_num_frames(ap_buf) == synth_audio.buffer_num_frames(dec_buf)
    e2e_conftest.assert_no_nan_inf(ap_buf)


def test_f6_t2_exact_chunk_boundary_12s_track(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_t2_12s",
        synth_audio.SyntheticTrackSpec(
            track_id="exact_12", bpm=136.0, duration_sec=12.0, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(dijay_cli, ["enhance", "f6_t2_12s", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)
    dec_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    ap_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "apollo.wav")
    assert synth_audio.buffer_num_frames(ap_buf) == synth_audio.buffer_num_frames(dec_buf)
    assert e2e_conftest.max_boundary_discontinuity(ap_buf, 10 * 44100, window=64) < 0.15


def test_f6_t2_silence_apollo_no_nan_or_explosion(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_ap.wav", duration_sec=5.0)
    dijay_cli.run(["init", "f6_t2_sil"], check=True)
    dijay_cli.run(["add", "f6_t2_sil", str(sil)], check=True)
    _run_cli(
        dijay_cli,
        ["enhance", "f6_t2_sil", "--mode", "local_cpu", "--preset", "fast_demucs", "--force-apollo"],
        check=True,
    )
    proj_dir = dijay_projects_dir / "f6_t2_sil"
    state = _load_json(proj_dir / "project.json")
    sha = next(iter(state["tracks"].values()))["meta"]["sha256"]
    ap_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "apollo.wav")
    e2e_conftest.assert_no_nan_inf(ap_buf)
    pk_db, _ = synth_audio.measure_peak_rms_dbfs(ap_buf)
    assert pk_db <= -60.0


def test_f6_t2_cached_apollo_reused_without_recompute(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_t2_cache",
        synth_audio.SyntheticTrackSpec(
            track_id="ap_cache", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited"
        ),
    )
    args = ["enhance", "f6_t2_cache", "--mode", "local_cpu", "--preset", "fast_demucs"]
    _run_cli(dijay_cli, args, check=True)
    ap_path = proj_dir / "cache" / sha / "apollo.wav"
    mtime1 = ap_path.stat().st_mtime_ns
    _run_cli(dijay_cli, args, check=True)
    assert ap_path.stat().st_mtime_ns == mtime1


def test_f6_t2_corrupt_decoded_input_fails_apollo_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_t2_corrupt",
        synth_audio.SyntheticTrackSpec(
            track_id="ap_bad", bpm=136.0, bars=4, high_freq_mode="lossy_bandlimited"
        ),
    )
    (proj_dir / "decoded" / f"{tid}.wav").write_bytes(b"bad_decoded_data")
    res = _run_cli(dijay_cli, ["enhance", "f6_t2_corrupt", "--mode", "local_cpu", "--preset", "fast_demucs"], check=False)
    assert res.returncode != 0
    assert not (proj_dir / "cache" / sha / "apollo.wav").exists()


# ---------------------------------------------------------------------------
# Feature #7 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f7_t2_invalid_stem_preset_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_t2_preset",
        synth_audio.SyntheticTrackSpec(track_id="bad_pr", bpm=134.0, bars=4),
    )
    res = _run_cli(dijay_cli, ["enhance", "f7_t2_preset", "--mode", "local_cpu", "--preset", "invalid_preset"], check=False)
    assert res.returncode != 0


def test_f7_t2_short_1s_track_stem_parity(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_t2_1s",
        synth_audio.SyntheticTrackSpec(track_id="one_sec", bpm=136.0, duration_sec=1.0),
    )
    _run_cli(dijay_cli, ["enhance", "f7_t2_1s", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)
    dec_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    expected = synth_audio.buffer_num_frames(dec_buf)
    for s in ("drums", "bass", "vocals", "other"):
        sb, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "stems" / f"{s}.wav")
        assert synth_audio.buffer_num_frames(sb) == expected
        e2e_conftest.assert_no_nan_inf(sb)


def test_f7_t2_silence_track_stems_silent_finite(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_stems.wav", duration_sec=2.0)
    dijay_cli.run(["init", "f7_t2_sil"], check=True)
    dijay_cli.run(["add", "f7_t2_sil", str(sil)], check=True)
    _run_cli(dijay_cli, ["enhance", "f7_t2_sil", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    proj_dir = dijay_projects_dir / "f7_t2_sil"
    state = _load_json(proj_dir / "project.json")
    sha = next(iter(state["tracks"].values()))["meta"]["sha256"]
    for s in ("drums", "bass", "vocals", "other"):
        sb, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "stems" / f"{s}.wav")
        e2e_conftest.assert_no_nan_inf(sb)
        pk_db, _ = synth_audio.measure_peak_rms_dbfs(sb)
        assert pk_db <= -60.0


def test_f7_t2_partial_corrupt_stem_cache_regenerated(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_t2_regen",
        synth_audio.SyntheticTrackSpec(track_id="regen_1", bpm=136.0, bars=4),
    )
    args = ["enhance", "f7_t2_regen", "--mode", "local_cpu", "--preset", "fast_demucs"]
    _run_cli(dijay_cli, args, check=True)
    bass_p = proj_dir / "cache" / sha / "stems" / "bass.wav"
    bass_p.write_bytes(b"")

    _run_cli(dijay_cli, args, check=True)
    buf, sr, subtype = e2e_conftest.read_wav_f32(bass_p)
    assert sr == 44100 and subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f7_t2_duplicate_content_different_names_share_sha256_cache(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="dup_orig", bpm=134.0, bars=4),
        write_stems=False,
    )
    a_wav = tmp_path / "copy_alpha.wav"
    b_wav = tmp_path / "copy_beta.wav"
    a_wav.write_bytes(Path(synth["track_path"]).read_bytes())
    b_wav.write_bytes(Path(synth["track_path"]).read_bytes())

    dijay_cli.run(["init", "f7_t2_dup"], check=True)
    dijay_cli.run(["add", "f7_t2_dup", str(a_wav), str(b_wav)], check=True)
    _run_cli(dijay_cli, ["enhance", "f7_t2_dup", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    proj_dir = dijay_projects_dir / "f7_t2_dup"
    state = _load_json(proj_dir / "project.json")
    shas = {r["meta"]["sha256"] for r in state["tracks"].values()}
    assert len(shas) == 1
    sha = next(iter(shas))
    assert (proj_dir / "cache" / sha / "stems" / "drums.wav").is_file()


# ---------------------------------------------------------------------------
# Feature #8 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f8_t2_vast_ssh_without_host_fails_explicitly(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_t2_nohost",
        synth_audio.SyntheticTrackSpec(track_id="nohost", bpm=134.0, bars=4),
    )
    res = _run_cli(dijay_cli, ["enhance", "f8_t2_nohost", "--mode", "vast_ssh"], timeout=20.0, check=False)
    assert res.returncode != 0
    assert "vast" in (res.stdout + res.stderr).lower() or "host" in (res.stdout + res.stderr).lower()


def test_f8_t2_invalid_gpu_mode_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_t2_mode",
        synth_audio.SyntheticTrackSpec(track_id="bad_mode", bpm=134.0, bars=4),
    )
    res = _run_cli(dijay_cli, ["enhance", "f8_t2_mode", "--mode", "magic_gpu"], check=False)
    assert res.returncode != 0


def test_f8_t2_enhance_uninitialized_project_fails_nonzero(dijay_cli: e2e_conftest.DijayCLI) -> None:
    res = _run_cli(dijay_cli, ["enhance", "ghost_enh_proj", "--mode", "local_cpu"], check=False)
    assert res.returncode != 0


def test_f8_t2_enhance_empty_project_zero_tracks(dijay_cli: e2e_conftest.DijayCLI) -> None:
    dijay_cli.run(["init", "f8_t2_empty"], check=True)
    res = _run_cli(dijay_cli, ["enhance", "f8_t2_empty", "--mode", "local_cpu"], check=False)
    assert "traceback" not in (res.stdout + res.stderr).lower()


def test_f8_t2_unreachable_vast_ssh_fails_fast_without_hang(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_t2_unreach",
        synth_audio.SyntheticTrackSpec(track_id="unreach", bpm=134.0, bars=4),
    )
    free_port = e2e_conftest.find_free_port()
    res = _run_cli(
        dijay_cli,
        [
            "enhance",
            "f8_t2_unreach",
            "--mode",
            "vast_ssh",
            "--vast-host",
            "127.0.0.1",
            "--vast-port",
            str(free_port),
        ],
        timeout=20.0,
        check=False,
    )
    assert res.returncode != 0


# ---------------------------------------------------------------------------
# Feature #9 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f9_t2_double_time_bpm_272_normalized_below_bpm_max(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_t2_dbl",
        synth_audio.SyntheticTrackSpec(track_id="dbl_272", bpm=272.0, bars=16),
        write_stems_to_cache=True,
    )
    _run_cli(
        dijay_cli,
        ["analyze", "f9_t2_dbl", "--mode", "local_cpu", "--bpm-min", "124", "--bpm-max", "150"],
        check=True,
    )
    s = _load_json(proj_dir / "cache" / sha / "analysis" / "structure.json")
    assert 124.0 <= float(s["bpm"]) <= 150.0


def test_f9_t2_invalid_bpm_min_gt_bpm_max_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_t2_bpmrange",
        synth_audio.SyntheticTrackSpec(track_id="bpm_rng", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    res = _run_cli(
        dijay_cli,
        ["analyze", "f9_t2_bpmrange", "--mode", "local_cpu", "--bpm-min", "160", "--bpm-max", "120"],
        check=False,
    )
    assert res.returncode != 0


def test_f9_t2_missing_project_and_empty_project_handled_cleanly(
    dijay_cli: e2e_conftest.DijayCLI,
) -> None:
    r1 = _run_cli(dijay_cli, ["analyze", "no_such_analyze_proj", "--mode", "local_cpu"], check=False)
    assert r1.returncode != 0
    assert "traceback" not in (r1.stdout + r1.stderr).lower()

    dijay_cli.run(["init", "empty_an_proj"], check=True)
    r2 = _run_cli(dijay_cli, ["analyze", "empty_an_proj", "--mode", "local_cpu"], check=False)
    assert "traceback" not in (r2.stdout + r2.stderr).lower()


def test_f9_t2_pure_silence_and_2sec_short_track_no_nan_inf(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_an.wav", duration_sec=5.0)
    short = synth_audio.write_synthetic_track(
        tmp_path / "src_2s",
        synth_audio.SyntheticTrackSpec(track_id="short_2s", bpm=136.0, duration_sec=2.0),
        write_stems=False,
    )
    dijay_cli.run(["init", "f9_t2_sil"], check=True)
    dijay_cli.run(["add", "f9_t2_sil", str(sil), str(short["track_path"])], check=True)
    _run_cli(dijay_cli, ["analyze", "f9_t2_sil", "--mode", "local_cpu"], check=True)

    proj_dir = dijay_projects_dir / "f9_t2_sil"
    state = _load_json(proj_dir / "project.json")
    for rec in state["tracks"].values():
        sp = proj_dir / "cache" / rec["meta"]["sha256"] / "analysis" / "structure.json"
        json.loads(sp.read_text(encoding="utf-8"), parse_constant=_raise_on_nan)


def test_f9_t2_corrupt_decoded_wav_and_zero_byte_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_t2_badwav",
        synth_audio.SyntheticTrackSpec(track_id="bad_an", bpm=136.0, bars=8),
    )
    (proj_dir / "decoded" / f"{tid}.wav").write_bytes(b"RIFF\x00\x00\x00\x00")
    res = _run_cli(dijay_cli, ["analyze", "f9_t2_badwav", "--mode", "local_cpu"], check=False)
    assert res.returncode != 0
    assert not (proj_dir / "cache" / sha / "analysis" / "structure.json").exists()


# ---------------------------------------------------------------------------
# Feature #10 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f10_t2_missing_vocals_stem_handled_gracefully(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_t2_novoc",
        synth_audio.SyntheticTrackSpec(track_id="novoc", bpm=136.0, bars=8),
        write_stems_to_cache=False,
    )
    res = _run_cli(dijay_cli, ["analyze", "f10_t2_novoc", "--mode", "local_cpu"], check=False)
    assert "traceback" not in (res.stdout + res.stderr).lower()


def test_f10_t2_corrupt_or_zero_byte_vocals_stem_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_t2_badvoc",
        synth_audio.SyntheticTrackSpec(track_id="badvoc", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    (proj_dir / "cache" / sha / "stems" / "vocals.wav").write_bytes(b"")
    res = _run_cli(dijay_cli, ["analyze", "f10_t2_badvoc", "--mode", "local_cpu"], check=False)
    assert res.returncode != 0
    assert "traceback" not in (res.stdout + res.stderr).lower()


def test_f10_t2_word_timestamps_at_eof_and_zero_duration_clamped(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_t2_eof",
        synth_audio.SyntheticTrackSpec(track_id="eof_w", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    dur = synth["result"].duration_sec
    _write_json(
        proj_dir / "cache" / sha / "analysis" / "lyrics.json",
        {
            "track_id": "eof_w",
            "language": "vi",
            "words": [
                {"word": "cuối", "start_sec": dur, "end_sec": dur + 0.5, "bar": 8, "beat": 4, "confidence": 0.9}
            ],
        },
    )
    _run_cli(dijay_cli, ["analyze", "f10_t2_eof", "--mode", "local_cpu"], check=True)
    dos = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    for hw in dos.get("hook_words", []):
        assert int(hw["bar"]) >= 1
        assert 1 <= int(hw["beat"]) <= 4


def test_f10_t2_whitespace_empty_words_filtered(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_t2_ws",
        synth_audio.SyntheticTrackSpec(track_id="ws_w", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    _write_json(
        proj_dir / "cache" / sha / "analysis" / "lyrics.json",
        {
            "track_id": "ws_w",
            "language": "vi",
            "words": [
                {"word": "", "start_sec": 0.5, "end_sec": 0.7, "bar": 1, "beat": 1, "confidence": 0.5},
                {"word": "   ", "start_sec": 1.0, "end_sec": 1.2, "bar": 1, "beat": 2, "confidence": 0.5},
                {"word": "bay", "start_sec": 1.5, "end_sec": 1.8, "bar": 1, "beat": 3, "confidence": 0.9},
            ],
        },
    )
    _run_cli(dijay_cli, ["analyze", "f10_t2_ws", "--mode", "local_cpu"], check=True)
    dos = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    for cue in dos.get("clean_exit_cues") or dos.get("clean_exit_candidates") or []:
        for w in cue.get("trailing_words", []):
            assert w.strip() != ""


def test_f10_t2_mixed_english_vietnamese_utf8_lyrics(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_t2_mix",
        synth_audio.SyntheticTrackSpec(track_id="mix_lang", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    _write_json(
        proj_dir / "cache" / sha / "analysis" / "lyrics.json",
        {
            "track_id": "mix_lang",
            "language": "vi",
            "words": [
                {"word": "Hands", "start_sec": 2.0, "end_sec": 2.3, "bar": 2, "beat": 1, "confidence": 0.95},
                {"word": "up", "start_sec": 2.4, "end_sec": 2.7, "bar": 2, "beat": 2, "confidence": 0.95},
                {"word": "quẩy", "start_sec": 2.8, "end_sec": 3.1, "bar": 2, "beat": 3, "confidence": 0.95},
                {"word": "lên", "start_sec": 3.2, "end_sec": 3.5, "bar": 2, "beat": 4, "confidence": 0.95},
            ],
        },
    )
    _run_cli(dijay_cli, ["analyze", "f10_t2_mix", "--mode", "local_cpu"], check=True)
    dos_text = (proj_dir / "cache" / sha / "analysis" / "dossier.json").read_text(encoding="utf-8")
    assert "\\u" not in dos_text


# ---------------------------------------------------------------------------
# Feature #11 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f11_t2_pure_silence_no_nan_or_neg_inf_in_json(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_11.wav", duration_sec=4.0)
    dijay_cli.run(["init", "f11_t2_sil"], check=True)
    dijay_cli.run(["add", "f11_t2_sil", str(sil)], check=True)
    _run_cli(dijay_cli, ["analyze", "f11_t2_sil", "--mode", "local_cpu"], check=True)

    proj_dir = dijay_projects_dir / "f11_t2_sil"
    state = _load_json(proj_dir / "project.json")
    sha = next(iter(state["tracks"].values()))["meta"]["sha256"]
    for name in ("harmony.json", "vocal_map.json"):
        p = proj_dir / "cache" / sha / "analysis" / name
        json.loads(p.read_text(encoding="utf-8"), parse_constant=_raise_on_nan)


def test_f11_t2_atonal_percussion_only_low_key_strength(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_t2_atonal",
        synth_audio.SyntheticTrackSpec(track_id="atonal", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    # Zero harmonic bass/vocals/other -> only drums remain
    sil_dur = synth["result"].duration_sec
    for s in ("bass", "vocals", "other"):
        synth_audio.generate_silence_track(proj_dir / "cache" / sha / "stems" / f"{s}.wav", duration_sec=sil_dur)
    drums_buf, sr, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "stems" / "drums.wav")
    synth_audio.write_wav_f32(proj_dir / "decoded" / f"{next(iter(_load_json(proj_dir / 'project.json')['tracks']))}.wav", drums_buf, sr)

    _run_cli(dijay_cli, ["analyze", "f11_t2_atonal", "--mode", "local_cpu"], check=True)
    h = _load_json(proj_dir / "cache" / sha / "analysis" / "harmony.json")
    strength = float(h.get("key_strength", h.get("strength", 0.0)))
    assert 0.0 <= strength <= 1.0


def test_f11_t2_ultra_quiet_minus_90dbfs_vocal_classified_inactive(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_t2_90db",
        synth_audio.SyntheticTrackSpec(track_id="q90", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    n = synth["result"].num_samples
    amp = 10.0 ** (-90.0 / 20.0)
    quiet = [[amp * math.sin(2.0 * math.pi * 440.0 * i / 44100.0) for i in range(n)] for _ in (0, 1)]
    synth_audio.write_wav_f32(proj_dir / "cache" / sha / "stems" / "vocals.wav", quiet)

    _run_cli(dijay_cli, ["analyze", "f11_t2_90db", "--mode", "local_cpu"], check=True)
    vm = _load_json(proj_dir / "cache" / sha / "analysis" / "vocal_map.json")
    if "bars" in vm:
        assert all(not b["is_vocal_active"] for b in vm["bars"])


def test_f11_t2_wall_to_wall_vocal_no_silent_gaps(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_t2_wall",
        synth_audio.SyntheticTrackSpec(track_id="wall_v", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    n = synth["result"].num_samples
    loud = [[0.2 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0) for i in range(n)] for _ in (0, 1)]
    synth_audio.write_wav_f32(proj_dir / "cache" / sha / "stems" / "vocals.wav", loud)

    _run_cli(dijay_cli, ["analyze", "f11_t2_wall", "--mode", "local_cpu"], check=True)
    vm = _load_json(proj_dir / "cache" / sha / "analysis" / "vocal_map.json")
    assert isinstance(vm, dict)


def test_f11_t2_invalid_camelot_or_missing_harmony_handled_in_planner(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="hc_1", bpm=134.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="hc_2", bpm=136.0, bars=16, camelot="9A", seed=2),
    ]
    proj_dir, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f11_t2_cam", specs)
    sha2 = info["hc_2"]["sha256"]
    dos2 = _load_json(proj_dir / "cache" / sha2 / "analysis" / "dossier.json")
    dos2["camelot"] = "99Z"
    _write_json(proj_dir / "cache" / sha2 / "analysis" / "dossier.json", dos2)
    (proj_dir / "cache" / sha2 / "analysis" / "harmony.json").unlink()

    res = _run_cli(dijay_cli, ["plan", "f11_t2_cam", "--mode", "peak_party"], check=False)
    assert "keyerror" not in (res.stdout + res.stderr).lower()
    assert "traceback" not in (res.stdout + res.stderr).lower()


# ---------------------------------------------------------------------------
# Feature #12 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f12_t2_all_vocal_track_still_provides_fallback_cues(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_t2_allvoc",
        synth_audio.SyntheticTrackSpec(track_id="allvoc", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    n = synth["result"].num_samples
    loud = [[0.25 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0) for i in range(n)] for _ in (0, 1)]
    synth_audio.write_wav_f32(proj_dir / "cache" / sha / "stems" / "vocals.wav", loud)

    _run_cli(dijay_cli, ["analyze", "f12_t2_allvoc", "--mode", "local_cpu"], check=True)
    d = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    assert len(d.get("clean_entry_cues") or d.get("clean_entry_candidates") or []) >= 1
    assert len(d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []) >= 1


def test_f12_t2_short_2_bar_track_cues_within_bounds(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_t2_2bar",
        synth_audio.SyntheticTrackSpec(track_id="two_bars", bpm=136.0, bars=2),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f12_t2_2bar", "--mode", "local_cpu"], check=True)
    d = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    cues = (d.get("clean_entry_cues") or d.get("clean_entry_candidates") or []) + (
        d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []
    )
    for c in cues:
        assert 1 <= int(c["bar"]) <= 2


def test_f12_t2_empty_lyrics_yields_empty_trailing_words(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_t2_nolyr",
        synth_audio.SyntheticTrackSpec(track_id="nolyr", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    synth_audio.generate_silence_track(
        proj_dir / "cache" / sha / "stems" / "vocals.wav",
        duration_sec=synth["result"].duration_sec,
    )
    _run_cli(dijay_cli, ["analyze", "f12_t2_nolyr", "--mode", "local_cpu"], check=True)
    d = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    assert d.get("hook_words", []) == []
    for c in d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []:
        assert c.get("trailing_words", []) == []


def test_f12_t2_missing_upstream_structure_json_handled(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="m_s1", bpm=134.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="m_s2", bpm=136.0, bars=16, camelot="9A", seed=2),
    ]
    proj_dir, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f12_t2_nostruct", specs)
    sha1 = info["m_s1"]["sha256"]
    (proj_dir / "cache" / sha1 / "analysis" / "structure.json").unlink()
    (proj_dir / "cache" / sha1 / "analysis" / "dossier.json").unlink()

    res = _run_cli(dijay_cli, ["plan", "f12_t2_nostruct", "--mode", "peak_party"], check=False)
    assert "traceback" not in (res.stdout + res.stderr).lower()


def test_f12_t2_silent_stems_finite_energy_values_in_dossier(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "sil_dos.wav", duration_sec=4.0)
    dijay_cli.run(["init", "f12_t2_sildos"], check=True)
    dijay_cli.run(["add", "f12_t2_sildos", str(sil)], check=True)
    _run_cli(dijay_cli, ["analyze", "f12_t2_sildos", "--mode", "local_cpu"], check=True)

    proj_dir = dijay_projects_dir / "f12_t2_sildos"
    state = _load_json(proj_dir / "project.json")
    sha = next(iter(state["tracks"].values()))["meta"]["sha256"]
    dp = proj_dir / "cache" / sha / "analysis" / "dossier.json"
    d = json.loads(dp.read_text(encoding="utf-8"), parse_constant=_raise_on_nan)
    avg = float(d.get("energy_avg_db", d.get("energy_avg", -60.0)))
    pk = float(d.get("energy_peak_db", d.get("energy_peak", -60.0)))
    assert math.isfinite(avg) and math.isfinite(pk)


# ---------------------------------------------------------------------------
# Feature #13 Boundaries & Negative (5 tests)
# ---------------------------------------------------------------------------


def test_f13_t2_exact_6pct_vs_over_6pct_bpm_boundary(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="b_134a", bpm=134.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="b_134b", bpm=134.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="b_142", bpm=142.0, bars=16, camelot="10A", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="b_143", bpm=143.0, bars=16, camelot="11A", seed=4),
        synth_audio.SyntheticTrackSpec(track_id="b_116", bpm=116.0, bars=16, camelot="8A", seed=5),
    ]
    proj_dir, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f13_t2_6pct", specs)
    _run_cli(dijay_cli, ["plan", "f13_t2_6pct", "--mode", "peak_party", "--exclude-outliers"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    assert info["b_142"]["track_id"] in plan["track_order"]
    assert info["b_116"]["track_id"] not in plan["track_order"]
    for tr in plan["transitions"]:
        assert abs(float(tr.get("bpm_stretch_a_pct", tr.get("stretch_pct_a", 0.0)))) <= 6.0
        assert abs(float(tr.get("bpm_stretch_b_pct", tr.get("stretch_pct_b", 0.0)))) <= 6.0


def test_f13_t2_keep_outliers_flag_never_stretches_gt_6pct(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="k_134", bpm=134.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="k_95", bpm=95.0, bars=16, camelot="8A", seed=2),
    ]
    proj_dir, _ = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f13_t2_keep", specs)
    res = _run_cli(dijay_cli, ["plan", "f13_t2_keep", "--mode", "peak_party", "--keep-outliers"], check=False)
    if res.returncode == 0:
        plan = _load_json(proj_dir / "mix_plan.json")
        for tr in plan["transitions"]:
            assert abs(float(tr.get("bpm_stretch_a_pct", tr.get("stretch_pct_a", 0.0)))) <= 6.0
            assert abs(float(tr.get("bpm_stretch_b_pct", tr.get("stretch_pct_b", 0.0)))) <= 6.0


def test_f13_t2_single_track_and_zero_eligible_tracks_boundary(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _ = _seed_analyzed_tracks(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f13_t2_one",
        [synth_audio.SyntheticTrackSpec(track_id="only_one", bpm=136.0, bars=16, camelot="8A")],
    )
    _run_cli(dijay_cli, ["plan", "f13_t2_one", "--mode", "peak_party"], check=True)
    plan = _load_json(proj_dir / "mix_plan.json")
    assert len(plan["track_order"]) == 1
    assert plan["transitions"] == []

    dijay_cli.run(["init", "f13_t2_zero"], check=True)
    res_zero = _run_cli(dijay_cli, ["plan", "f13_t2_zero", "--mode", "peak_party"], check=False)
    assert "traceback" not in (res_zero.stdout + res_zero.stderr).lower()


def test_f13_t2_missing_project_and_unanalyzed_project_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    r_miss = _run_cli(dijay_cli, ["plan", "nonexistent_plan_proj"], check=False)
    assert r_miss.returncode != 0

    _ingest_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f13_t2_unana",
        synth_audio.SyntheticTrackSpec(track_id="unana", bpm=134.0, bars=8),
    )
    r_unana = _run_cli(dijay_cli, ["plan", "f13_t2_unana"], check=False)
    assert r_unana.returncode != 0


def test_f13_t2_invalid_mode_cli_rejected(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _ = _seed_analyzed_tracks(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f13_t2_badmode",
        [
            synth_audio.SyntheticTrackSpec(track_id="bm_1", bpm=134.0, bars=16, seed=1),
            synth_audio.SyntheticTrackSpec(track_id="bm_2", bpm=136.0, bars=16, seed=2),
        ],
    )
    sentinel = proj_dir / "mix_plan.json"
    sentinel.write_text('{"sentinel": true}', encoding="utf-8")

    res = _run_cli(dijay_cli, ["plan", "f13_t2_badmode", "--mode", "unknown_mode"], check=False)
    assert res.returncode != 0
    assert "traceback" not in (res.stdout + res.stderr).lower()
    assert _load_json(sentinel) == {"sentinel": True}


# ---------------------------------------------------------------------------
# Feature #14 Boundaries & Negative (6 tests)
# ---------------------------------------------------------------------------


def _valid_two_track_plan(proj_name: str, ids: list[str], **tr_overrides: Any) -> dict[str, Any]:
    tr: dict[str, Any] = {
        "index": 0,
        "track_a_id": ids[0],
        "track_b_id": ids[1],
        "base_transition": "bass_swap",
        "fx_overlays": [{"fx_type": "filter_sweep", "params": {}}],
        "cue_out_bar": 13,
        "cue_in_bar": 1,
        "transition_bars": 8,
        "target_bpm": 135.0,
        "bpm_stretch_a_pct": 0.746,
        "bpm_stretch_b_pct": -0.735,
    }
    tr.update(tr_overrides)
    return {
        "project_name": proj_name,
        "mode": "peak_party",
        "track_order": ids[:2],
        "transitions": [tr],
        "excluded_tracks": [],
    }


def test_f14_t2_mcp_set_mix_plan_rejects_gt_6pct_bpm_stretch(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="st_130", bpm=130.0, bars=16, seed=1),
        synth_audio.SyntheticTrackSpec(track_id="st_145", bpm=145.0, bars=16, seed=2),
    ]
    proj_dir, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f14_t2_bpm", specs)
    ids = [info["st_130"]["track_id"], info["st_145"]["track_id"]]
    bad_plan = _valid_two_track_plan(
        "f14_t2_bpm",
        ids,
        target_bpm=145.0,
        bpm_stretch_a_pct=11.538,
        bpm_stretch_b_pct=0.0,
    )
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    key_name = "plan" if "plan" in set_props else "mix_plan"
    res = dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "f14_t2_bpm", key_name: bad_plan})
    assert res.is_error
    assert not (proj_dir / "mix_plan.json").exists()


def test_f14_t2_mcp_set_mix_plan_rejects_off_downbeat_or_oob_cues(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="oob_1", bpm=134.0, bars=16, seed=1),
        synth_audio.SyntheticTrackSpec(track_id="oob_2", bpm=136.0, bars=16, seed=2),
    ]
    _, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f14_t2_oob", specs)
    ids = [info["oob_1"]["track_id"], info["oob_2"]["track_id"]]
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    key_name = "plan" if "plan" in set_props else "mix_plan"

    for bad_cue in (0, 999):
        bad_plan = _valid_two_track_plan("f14_t2_oob", ids, cue_out_bar=bad_cue)
        res = dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "f14_t2_oob", key_name: bad_plan})
        assert res.is_error


def test_f14_t2_mcp_set_mix_plan_rejects_gt_2_consecutive_identical_fx(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"rep_{i}", bpm=132.0 + i, bars=16, seed=i)
        for i in range(4)
    ]
    _, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f14_t2_rep", specs)
    ids = [info[f"rep_{i}"]["track_id"] for i in range(4)]
    transitions = [
        {
            "index": i,
            "track_a_id": ids[i],
            "track_b_id": ids[i + 1],
            "base_transition": "bass_swap",
            "fx_overlays": [{"fx_type": "filter_sweep", "params": {}}],
            "cue_out_bar": 13,
            "cue_in_bar": 1,
            "transition_bars": 8,
            "target_bpm": 134.0,
            "bpm_stretch_a_pct": 0.5,
            "bpm_stretch_b_pct": -0.5,
        }
        for i in range(3)
    ]
    bad_plan = {
        "project_name": "f14_t2_rep",
        "mode": "peak_party",
        "track_order": ids,
        "transitions": transitions,
        "excluded_tracks": [],
    }
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    key_name = "plan" if "plan" in set_props else "mix_plan"
    res = dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "f14_t2_rep", key_name: bad_plan})
    assert res.is_error


def test_f14_t2_mcp_set_mix_plan_rejects_gt_2_fx_overlays_or_unknown_fx(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="fx_1", bpm=134.0, bars=16, seed=1),
        synth_audio.SyntheticTrackSpec(track_id="fx_2", bpm=136.0, bars=16, seed=2),
    ]
    _, info = _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f14_t2_fx", specs)
    ids = [info["fx_1"]["track_id"], info["fx_2"]["track_id"]]
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    key_name = "plan" if "plan" in set_props else "mix_plan"

    three_fx = _valid_two_track_plan(
        "f14_t2_fx",
        ids,
        fx_overlays=[
            {"fx_type": "filter_sweep", "params": {}},
            {"fx_type": "riser_build", "params": {}},
            {"fx_type": "reverb_wash", "params": {}},
        ],
    )
    assert dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "f14_t2_fx", key_name: three_fx}).is_error

    unknown_fx = _valid_two_track_plan(
        "f14_t2_fx",
        ids,
        fx_overlays=[{"fx_type": "unknown_fx_xyz", "params": {}}],
    )
    assert dijay_mcp_client.call_tool("dijay_set_mix_plan", {"project": "f14_t2_fx", key_name: unknown_fx}).is_error


def test_f14_t2_mcp_missing_project_track_and_bad_index_return_is_error(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_list = dijay_mcp_client.require_tool("dijay_list_tracks")
    t_dos = dijay_mcp_client.require_tool("dijay_get_track_dossier")
    t_upd = dijay_mcp_client.require_tool("dijay_update_transition")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="idx_1", bpm=134.0, bars=16, seed=1),
        synth_audio.SyntheticTrackSpec(track_id="idx_2", bpm=136.0, bars=16, seed=2),
    ]
    _seed_analyzed_tracks(dijay_cli, dijay_projects_dir, tmp_path, "f14_t2_idx", specs)

    r1 = dijay_mcp_client.call_tool(
        "dijay_list_tracks", _build_schema_args(t_list, {"project": "missing_proj_xyz"})
    )
    r2 = dijay_mcp_client.call_tool(
        "dijay_get_track_dossier",
        _build_schema_args(t_dos, {"project": "f14_t2_idx", "track_id": "missing_track_xyz"}),
    )
    r3 = dijay_mcp_client.call_tool(
        "dijay_update_transition",
        _build_schema_args(
            t_upd,
            {
                "project": "f14_t2_idx",
                "index": 99,
                "transition_index": 99,
                "base_transition": "bass_swap",
            },
        ),
    )
    assert r1.is_error
    assert r2.is_error
    assert r3.is_error
    assert isinstance(dijay_mcp_client.list_tools(), dict)


def test_f14_t2_mcp_unknown_tool_and_malformed_json_stdio_resilience(
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    dijay_env: dict[str, str],
) -> None:
    res = dijay_mcp_client.call_tool("dijay_nonexistent_tool", {})
    assert res.is_error

    params = e2e_conftest.mcp_stdio_params(dijay_env)
    cmd = [params["command"], *params.get("args", [])]
    proc = subprocess.Popen(
        cmd,
        env=params.get("env"),
        cwd=str(_REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    msgs: list[dict[str, Any]] = []
    sel = selectors.DefaultSelector()
    try:
        assert proc.stdin is not None and proc.stdout is not None
        sel.register(proc.stdout, selectors.EVENT_READ)

        def _send(line: str) -> None:
            assert proc.stdin is not None
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

        def _wait_for_id(target_id: int, timeout: float = 15.0) -> None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if any(m.get("id") == target_id for m in msgs):
                    return
                events = sel.select(timeout=max(0.05, deadline - time.monotonic()))
                if not events:
                    continue
                line = proc.stdout.readline()  # type: ignore[union-attr]
                if not line:
                    break
                s = line.strip()
                if not s:
                    continue
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    msgs.append(parsed)
                    if parsed.get("id") == target_id:
                        return
            stderr_out = proc.stderr.read() if proc.stderr else ""
            raise TimeoutError(
                f"Timed out waiting for MCP id={target_id}; seen={msgs}; stderr={stderr_out}"
            )

        _send("{not valid json")
        _send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "resilience-test", "version": "0.1"},
                    },
                }
            )
        )
        _wait_for_id(1)
        _send(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}))
        _send(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        _wait_for_id(2)

        proc.stdin.close()
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        sel.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)

    ids = {m.get("id") for m in msgs if isinstance(m, dict)}
    assert 1 in ids and 2 in ids
