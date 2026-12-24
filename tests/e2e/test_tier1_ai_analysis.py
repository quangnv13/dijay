"""Tier 1 Opaque-Box E2E Tests: Features #5–#10 (Vast Worker, Apollo, Stems, Remote GPU, Structure, Lyrics)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest  # noqa: E402
from tests.e2e import synth_audio  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _ingest_synth_track(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    spec: synth_audio.SyntheticTrackSpec,
    *,
    write_stems_to_cache: bool = False,
) -> tuple[Path, str, str, dict[str, Any]]:
    synth = synth_audio.write_synthetic_track(
        tmp_path / f"src_{spec.track_id}", spec, write_stems=write_stems_to_cache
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
        for stem_name, src_stem in synth["stem_paths"].items():
            (stems_dir / f"{stem_name}.wav").write_bytes(Path(src_stem).read_bytes())

    return proj_dir, tid, sha, synth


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


def _run_worker_checked(
    dijay_cli: e2e_conftest.DijayCLI, args: list[str], timeout: float = 180.0
) -> e2e_conftest.CLIResult:
    res = dijay_cli.run_worker(args, timeout=timeout)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        _check_stub_or_missing_gpu_dep(combined, f"dijay-worker {' '.join(args)}", res.stderr.strip())
    assert res.returncode == 0, f"dijay-worker failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
    return res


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
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


# ---------------------------------------------------------------------------
# Feature #5: Vast.ai Setup & Batch Worker (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f5_setup_vast_script_syntax_and_contracts(repo_root: Path) -> None:
    setup_sh = repo_root / "worker" / "setup_vast.sh"
    if not setup_sh.is_file():
        e2e_conftest._skip_or_fail_missing("worker/setup_vast.sh not implemented yet (M2)")

    proc = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    text = setup_sh.read_text(encoding="utf-8")
    assert "/venv/dijay" in text
    assert "3.11" in text
    assert "uv" in text
    assert "cu124" in text or "12.4" in text
    assert "natten==0.17.4" in text or "natten-0.17.4" in text
    assert "apollo_model_uni.ckpt" in text
    assert "patriotyk/Apollo" in text
    assert "50.173.51.181" not in text
    assert "BEGIN OPENSSH PRIVATE KEY" not in text


def test_f5_worker_cli_help_and_options(dijay_cli: e2e_conftest.DijayCLI) -> None:
    res_root = dijay_cli.run_worker(["--help"])
    assert res_root.returncode == 0
    assert "process-batch" in res_root.stdout

    res_sub = dijay_cli.run_worker(["process-batch", "--help"])
    assert res_sub.returncode == 0
    for opt in ("--manifest", "--output-dir", "--preset", "--force-apollo"):
        assert opt in res_sub.stdout


def test_f5_worker_process_batch_runs_manifest_and_writes_cache(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    if not (repo_root / "worker" / "gpu_batch.py").is_file():
        e2e_conftest._skip_or_fail_missing("worker/gpu_batch.py not implemented yet (M2)")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="w_batch_1", bpm=136.0, bars=8, high_freq_mode="lossy_bandlimited"
        ),
        write_stems=False,
    )
    sha = synth["sha256"]
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "worker_out"
    _write_json(
        manifest_path,
        {
            "tracks": [
                {
                    "track_id": "w_batch_1",
                    "sha256": sha,
                    "decoded_path": str(synth["track_path"]),
                    "needs_apollo": True,
                    "source_tier": "lossy_stream",
                }
            ]
        },
    )

    _run_worker_checked(
        dijay_cli,
        [
            "process-batch",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(out_dir),
            "--preset",
            "fast_demucs",
        ],
    )

    cache_dir = out_dir / sha
    for stem in ("drums", "bass", "vocals", "other"):
        stem_path = cache_dir / "stems" / f"{stem}.wav"
        assert stem_path.is_file()
        buf, sr, subtype = e2e_conftest.read_wav_f32(stem_path)
        assert sr == 44100
        assert subtype == "FLOAT"
        e2e_conftest.assert_no_nan_inf(buf)

    for analysis_name in ("structure.json", "lyrics.json"):
        ap = cache_dir / "analysis" / analysis_name
        assert ap.is_file()
        assert isinstance(_load_json(ap), dict)


def test_f5_worker_respects_force_apollo_and_output_dir(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    if not (repo_root / "worker" / "gpu_batch.py").is_file():
        e2e_conftest._skip_or_fail_missing("worker/gpu_batch.py not implemented yet (M2)")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="w_force", bpm=134.0, bars=4, high_freq_mode="lossless"
        ),
        write_stems=False,
    )
    sha = synth["sha256"]
    manifest_path = tmp_path / "manifest.json"
    custom_out = tmp_path / "custom_worker_cache"
    _write_json(
        manifest_path,
        {
            "tracks": [
                {
                    "track_id": "w_force",
                    "sha256": sha,
                    "decoded_path": str(synth["track_path"]),
                    "needs_apollo": False,
                    "source_tier": "lossless_verified",
                }
            ]
        },
    )

    _run_worker_checked(
        dijay_cli,
        [
            "process-batch",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(custom_out),
            "--preset",
            "fast_demucs",
            "--force-apollo",
        ],
    )

    apollo_wav = custom_out / sha / "apollo.wav"
    assert apollo_wav.is_file()
    buf, sr, subtype = e2e_conftest.read_wav_f32(apollo_wav)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f5_worker_sha256_cache_skips_completed_tracks(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    if not (repo_root / "worker" / "gpu_batch.py").is_file():
        e2e_conftest._skip_or_fail_missing("worker/gpu_batch.py not implemented yet (M2)")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="w_cache", bpm=136.0, bars=4),
        write_stems=False,
    )
    sha = synth["sha256"]
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "worker_cache"
    _write_json(
        manifest_path,
        {
            "tracks": [
                {
                    "track_id": "w_cache",
                    "sha256": sha,
                    "decoded_path": str(synth["track_path"]),
                    "needs_apollo": False,
                    "source_tier": "lossless_verified",
                }
            ]
        },
    )

    args = [
        "process-batch",
        "--manifest",
        str(manifest_path),
        "--output-dir",
        str(out_dir),
        "--preset",
        "fast_demucs",
    ]
    _run_worker_checked(dijay_cli, args)
    drums_path = out_dir / sha / "stems" / "drums.wav"
    mtime1 = drums_path.stat().st_mtime_ns

    _run_worker_checked(dijay_cli, args)
    assert drums_path.stat().st_mtime_ns == mtime1


# ---------------------------------------------------------------------------
# Feature #6: Apollo Universal AI (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f6_lossy_track_runs_apollo_and_caches_wav(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_lossy",
        synth_audio.SyntheticTrackSpec(
            track_id="lossy_t", bpm=136.0, bars=8, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(dijay_cli, ["enhance", "f6_lossy", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    apollo_path = proj_dir / "cache" / sha / "apollo.wav"
    assert apollo_path.is_file()
    buf, sr, subtype = e2e_conftest.read_wav_f32(apollo_path)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f6_lossless_and_high320_skip_apollo_by_default(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    ll = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="ll_skip", bpm=134.0, bars=8, high_freq_mode="lossless"),
        write_stems=False,
    )
    h320_wav = synth_audio.write_synthetic_track(
        tmp_path / "src2",
        synth_audio.SyntheticTrackSpec(track_id="h320_skip", bpm=136.0, bars=8, high_freq_mode="high_320"),
        write_stems=False,
    )
    h320_mp3 = synth_audio.transcode_with_ffmpeg(
        h320_wav["track_path"], tmp_path / "h320_skip.mp3", "mp3", bitrate="320k"
    )

    dijay_cli.run(["init", "f6_skip"], check=True)
    dijay_cli.run(["add", "f6_skip", str(ll["track_path"]), str(h320_mp3)], check=True)
    _run_cli(dijay_cli, ["enhance", "f6_skip", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    proj_dir = dijay_projects_dir / "f6_skip"
    state = _load_json(proj_dir / "project.json")
    for rec in state["tracks"].values():
        sha = rec["meta"]["sha256"]
        assert not (proj_dir / "cache" / sha / "apollo.wav").exists()


def test_f6_force_apollo_runs_even_on_lossless(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_force",
        synth_audio.SyntheticTrackSpec(
            track_id="ll_force", bpm=134.0, bars=4, high_freq_mode="lossless"
        ),
    )
    _run_cli(
        dijay_cli,
        ["enhance", "f6_force", "--mode", "local_cpu", "--preset", "fast_demucs", "--force-apollo"],
        check=True,
    )
    apollo_path = proj_dir / "cache" / sha / "apollo.wav"
    assert apollo_path.is_file()
    buf, sr, subtype = e2e_conftest.read_wav_f32(apollo_path)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f6_apollo_overlap_add_exact_sample_length_and_zero_chunk_clicks(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_ola",
        synth_audio.SyntheticTrackSpec(
            track_id="ola_26s", bpm=136.0, duration_sec=26.0, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(dijay_cli, ["enhance", "f6_ola", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    dec_buf, dec_sr, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    ap_buf, ap_sr, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "apollo.wav")
    assert ap_sr == dec_sr == 44100
    assert synth_audio.buffer_num_frames(ap_buf) == synth_audio.buffer_num_frames(dec_buf)
    e2e_conftest.assert_no_nan_inf(ap_buf)

    for sec in (10, 12, 20, 22):
        disc = e2e_conftest.max_boundary_discontinuity(ap_buf, sec * 44100, window=64)
        assert disc < 0.15, f"Overlap-add discontinuity at {sec}s: {disc}"


def test_f6_apollo_restored_hf_energy_and_safe_peak(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f6_hf",
        synth_audio.SyntheticTrackSpec(
            track_id="hf_20k", bpm=136.0, bars=8, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(dijay_cli, ["enhance", "f6_hf", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    apollo_path = proj_dir / "cache" / sha / "apollo.wav"
    _, tp_dbtp = e2e_conftest.measure_lufs_dbtp(apollo_path)
    assert tp_dbtp <= 0.0

    ap_buf, sr, _ = e2e_conftest.read_wav_f32(apollo_path)
    e2e_conftest.assert_no_nan_inf(ap_buf)
    hf_db = e2e_conftest.band_energy_db(ap_buf, sr, 16000.0, 21000.0)
    assert math.isfinite(hf_db) and hf_db > -80.0


# ---------------------------------------------------------------------------
# Feature #7: 4-Stem Separation & Cache (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f7_four_stems_created_with_valid_f32_format(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_fmt",
        synth_audio.SyntheticTrackSpec(track_id="stems_fmt", bpm=136.0, bars=4),
    )
    _run_cli(dijay_cli, ["enhance", "f7_fmt", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    for stem in ("drums", "bass", "vocals", "other"):
        sp = proj_dir / "cache" / sha / "stems" / f"{stem}.wav"
        assert sp.is_file()
        buf, sr, subtype = e2e_conftest.read_wav_f32(sp)
        assert sr == 44100
        assert subtype == "FLOAT"
        e2e_conftest.assert_no_nan_inf(buf)


def test_f7_stems_exact_sample_length_parity_with_source(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_len",
        synth_audio.SyntheticTrackSpec(track_id="stems_len", bpm=134.0, bars=4),
    )
    _run_cli(dijay_cli, ["enhance", "f7_len", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    dec_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "decoded" / f"{tid}.wav")
    expected_frames = synth_audio.buffer_num_frames(dec_buf)
    for stem in ("drums", "bass", "vocals", "other"):
        s_buf, _, _ = e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "stems" / f"{stem}.wav")
        assert synth_audio.buffer_num_frames(s_buf) == expected_frames


def test_f7_stems_phase_sum_reconstruction_fidelity(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_sum",
        synth_audio.SyntheticTrackSpec(track_id="stems_sum", bpm=136.0, bars=4),
    )
    _run_cli(dijay_cli, ["enhance", "f7_sum", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    apollo_wav = proj_dir / "cache" / sha / "apollo.wav"
    ref_path = apollo_wav if apollo_wav.is_file() else (proj_dir / "decoded" / f"{tid}.wav")
    ref_buf, _, _ = e2e_conftest.read_wav_f32(ref_path)

    stem_bufs = [
        e2e_conftest.read_wav_f32(proj_dir / "cache" / sha / "stems" / f"{s}.wav")[0]
        for s in ("drums", "bass", "vocals", "other")
    ]
    n = synth_audio.buffer_num_frames(ref_buf)
    summed = [
        [sum(float(sb[ch][i]) for sb in stem_bufs) for i in range(n)]
        for ch in (0, 1)
    ]
    e2e_conftest.assert_no_nan_inf(summed)
    assert _pearson_corr(ref_buf, summed) > 0.85


def test_f7_pro_hybrid_and_fast_demucs_presets_accepted(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    help_res = _run_cli(dijay_cli, ["enhance", "--help"], check=True)
    assert "pro_hybrid" in help_res.stdout
    assert "fast_demucs" in help_res.stdout

    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_pro",
        synth_audio.SyntheticTrackSpec(track_id="stems_pro", bpm=136.0, bars=4),
    )
    _run_cli(dijay_cli, ["enhance", "f7_pro", "--mode", "local_cpu", "--preset", "pro_hybrid"], check=True)
    for stem in ("drums", "bass", "vocals", "other"):
        assert (proj_dir / "cache" / sha / "stems" / f"{stem}.wav").is_file()


def test_f7_sha256_stem_cache_reused_across_runs(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f7_cache",
        synth_audio.SyntheticTrackSpec(track_id="stems_cache", bpm=134.0, bars=4),
    )
    args = ["enhance", "f7_cache", "--mode", "local_cpu", "--preset", "fast_demucs"]
    _run_cli(dijay_cli, args, check=True)
    stems = [proj_dir / "cache" / sha / "stems" / f"{s}.wav" for s in ("drums", "bass", "vocals", "other")]
    mtimes1 = [p.stat().st_mtime_ns for p in stems]

    _run_cli(dijay_cli, args, check=True)
    mtimes2 = [p.stat().st_mtime_ns for p in stems]
    assert mtimes2 == mtimes1


# ---------------------------------------------------------------------------
# Feature #8: Remote GPU Sync Runner (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f8_local_cpu_mode_end_to_end_updates_project_state(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_state",
        synth_audio.SyntheticTrackSpec(track_id="f8_t1", bpm=136.0, bars=4),
    )
    _run_cli(dijay_cli, ["enhance", "f8_state", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    state = _load_json(proj_dir / "project.json")
    rec = state["tracks"][tid]
    assert rec["status"] in {"enhanced", "analyzed", "ready"}
    assert rec["analysis_sha256"] == sha


def test_f8_cli_vast_flags_and_no_hardcoded_ssh_in_remote_gpu(
    dijay_cli: e2e_conftest.DijayCLI,
    repo_root: Path,
) -> None:
    help_res = _run_cli(dijay_cli, ["enhance", "--help"], check=True)
    for flag in ("--mode", "--preset", "--force-apollo", "--vast-host", "--vast-port", "--vast-user", "--vast-key"):
        assert flag in help_res.stdout

    remote_py = repo_root / "src" / "dijay" / "ai" / "remote_gpu.py"
    if not remote_py.is_file():
        e2e_conftest._skip_or_fail_missing("src/dijay/ai/remote_gpu.py not implemented yet (M2)")

    text = remote_py.read_text(encoding="utf-8")
    assert "50.173.51.181" not in text
    assert "40374" not in text


def test_f8_local_cpu_skips_already_cached_tracks_incremental(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha1, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_inc",
        synth_audio.SyntheticTrackSpec(track_id="inc_1", bpm=134.0, bars=4, seed=1),
    )
    _run_cli(dijay_cli, ["enhance", "f8_inc", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)
    drums1 = proj_dir / "cache" / sha1 / "stems" / "drums.wav"
    mtime1 = drums1.stat().st_mtime_ns

    t2 = synth_audio.write_synthetic_track(
        tmp_path / "src_2",
        synth_audio.SyntheticTrackSpec(track_id="inc_2", bpm=138.0, bars=4, seed=2),
        write_stems=False,
    )
    dijay_cli.run(["add", "f8_inc", str(t2["track_path"])], check=True)
    _run_cli(dijay_cli, ["enhance", "f8_inc", "--mode", "local_cpu", "--preset", "fast_demucs"], check=True)

    assert drums1.stat().st_mtime_ns == mtime1
    assert (proj_dir / "cache" / t2["sha256"] / "stems" / "drums.wav").is_file()


def test_f8_vast_ssh_config_env_vars_honored(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
    tmp_path: Path,
) -> None:
    _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_env",
        synth_audio.SyntheticTrackSpec(track_id="env_ssh", bpm=134.0, bars=4),
    )
    free_port = e2e_conftest.find_free_port()
    env = {
        **dijay_env,
        "DIJAY_VAST_HOST": "127.0.0.1",
        "DIJAY_VAST_PORT": str(free_port),
        "DIJAY_VAST_USER": "testuser",
    }
    res = _run_cli(dijay_cli, ["enhance", "f8_env", "--mode", "vast_ssh"], env=env, timeout=20.0, check=False)
    assert res.returncode != 0
    combined = f"{res.stdout}\n{res.stderr}"
    assert "127.0.0.1" in combined or str(free_port) in combined or "ssh" in combined.lower()


@pytest.mark.network
@pytest.mark.gpu_remote
def test_f8_vast_ssh_sync_roundtrip_live(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if os.environ.get("DIJAY_E2E_RUN_VAST") != "1" or not os.environ.get("DIJAY_VAST_HOST"):
        pytest.skip("Set DIJAY_E2E_RUN_VAST=1 and DIJAY_VAST_* to run live Vast.ai SSH roundtrip")

    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f8_live_vast",
        synth_audio.SyntheticTrackSpec(
            track_id="vast_live", bpm=136.0, bars=8, high_freq_mode="lossy_bandlimited"
        ),
    )
    _run_cli(
        dijay_cli,
        ["enhance", "f8_live_vast", "--mode", "vast_ssh", "--preset", "fast_demucs"],
        timeout=300.0,
        check=True,
    )
    c_dir = proj_dir / "cache" / sha
    assert (c_dir / "apollo.wav").is_file()
    for s in ("drums", "bass", "vocals", "other"):
        assert (c_dir / "stems" / f"{s}.wav").is_file()
    assert (c_dir / "analysis" / "structure.json").is_file()


# ---------------------------------------------------------------------------
# Feature #9: Structure & Beatgrid (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f9_analyze_creates_structure_json_and_updates_project_status(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, tid, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_basic",
        synth_audio.SyntheticTrackSpec(track_id="struct_1", bpm=136.0, bars=16),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f9_basic", "--mode", "local_cpu"], check=True)

    struct_path = proj_dir / "cache" / sha / "analysis" / "structure.json"
    assert struct_path.is_file()
    struct_data = _load_json(struct_path)
    assert isinstance(struct_data, dict)

    state = _load_json(proj_dir / "project.json")
    rec = state["tracks"][tid]
    assert rec["status"] in {"analyzed", "ready"}
    assert rec["analysis_sha256"] == sha


def test_f9_beatgrid_and_downbeat_intervals_match_tempo(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_grid",
        synth_audio.SyntheticTrackSpec(track_id="grid_134", bpm=134.0, bars=16),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f9_grid", "--mode", "local_cpu"], check=True)

    s = _load_json(proj_dir / "cache" / sha / "analysis" / "structure.json")
    bpm = float(s["bpm"])
    assert 132.0 <= bpm <= 136.0

    beats = [float(b) for b in s["beats"]]
    downbeats = [float(d) for d in s["downbeats"]]
    dur = synth["result"].duration_sec
    assert len(beats) >= 40
    assert len(downbeats) >= 12
    assert all(0.0 <= b <= dur + 0.1 for b in beats)
    assert all(beats[i] < beats[i + 1] for i in range(len(beats) - 1))
    assert all(downbeats[i] < downbeats[i + 1] for i in range(len(downbeats) - 1))

    beat_deltas = sorted(beats[i + 1] - beats[i] for i in range(len(beats) - 1))
    db_deltas = sorted(downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1))
    assert beat_deltas[len(beat_deltas) // 2] == pytest.approx(60.0 / bpm, abs=0.025)
    assert db_deltas[len(db_deltas) // 2] == pytest.approx(240.0 / bpm, abs=0.050)


def test_f9_half_time_bpm_69_normalized_into_124_150_band(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_halftime",
        synth_audio.SyntheticTrackSpec(track_id="ht_69", bpm=69.0, bars=16, half_time_kick=True),
        write_stems_to_cache=True,
    )
    _run_cli(
        dijay_cli,
        ["analyze", "f9_halftime", "--mode", "local_cpu", "--bpm-min", "124", "--bpm-max", "150"],
        check=True,
    )
    s = _load_json(proj_dir / "cache" / sha / "analysis" / "structure.json")
    bpm = float(s["bpm"])
    assert 124.0 <= bpm <= 150.0
    assert bpm == pytest.approx(138.0, abs=2.5)
    if "bpm_normalized_factor" in s:
        assert float(s["bpm_normalized_factor"]) == pytest.approx(2.0, abs=0.1)


def test_f9_segments_and_per_bar_drums_bass_energy_distinguish_drop_from_intro(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_seg",
        synth_audio.SyntheticTrackSpec(track_id="seg_136", bpm=136.0, bars=16),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f9_seg", "--mode", "local_cpu"], check=True)
    s = _load_json(proj_dir / "cache" / sha / "analysis" / "structure.json")

    segments = s["segments"]
    assert len(segments) >= 2
    for seg in segments:
        start = float(seg.get("start_sec", seg.get("start", 0.0)))
        end = float(seg.get("end_sec", seg.get("end", 0.0)))
        assert end > start
        assert seg["label"]

    bar_entries = s.get("bars") or s.get("bar_energy") or []
    assert len(bar_entries) >= 8

    def _bar_e(entry: dict[str, Any]) -> float:
        if "drums_bass_rms_db" in entry:
            return float(entry["drums_bass_rms_db"])
        return float(entry["drums_bass_energy"])

    n_bars = len(bar_entries)
    # Intro/outro are first/last quarters; middle high-energy bars include drop
    early_energies = [_bar_e(b) for b in bar_entries[: max(1, n_bars // 4)]]
    mid_energies = [_bar_e(b) for b in bar_entries[n_bars // 4 : (3 * n_bars) // 4]]
    assert max(mid_energies) > min(early_energies)


def test_f9_analysis_cache_idempotent_across_repeated_analyze(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f9_idem",
        synth_audio.SyntheticTrackSpec(track_id="idem_an", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f9_idem", "--mode", "local_cpu"], check=True)
    struct_path = proj_dir / "cache" / sha / "analysis" / "structure.json"
    mtime1 = struct_path.stat().st_mtime_ns

    _run_cli(dijay_cli, ["analyze", "f9_idem", "--mode", "local_cpu"], check=True)
    assert struct_path.stat().st_mtime_ns == mtime1


# ---------------------------------------------------------------------------
# Feature #10: Word-Level Vocal Lyrics (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f10_analyze_produces_valid_lyrics_json_schema(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, _ = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_schema",
        synth_audio.SyntheticTrackSpec(track_id="lyr_1", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    res = _run_cli(dijay_cli, ["analyze", "f10_schema", "--mode", "local_cpu"], check=False)
    if res.returncode != 0 and "faster-whisper" in res.stderr.lower():
        e2e_conftest._skip_or_fail_missing(f"faster-whisper unavailable locally: {res.stderr.strip()}")
    assert res.returncode == 0, res.stderr

    lyr_path = proj_dir / "cache" / sha / "analysis" / "lyrics.json"
    assert lyr_path.is_file()
    lyr = _load_json(lyr_path)
    assert "words" in lyr and isinstance(lyr["words"], list)
    for w in lyr["words"]:
        assert isinstance(w["word"], str) and w["word"].strip() != ""
        s_t = float(w.get("start_sec", w.get("start", 0.0)))
        e_t = float(w.get("end_sec", w.get("end", 0.0)))
        assert s_t >= 0.0 and e_t >= s_t
        assert int(w["bar"]) >= 1
        assert 1 <= int(w["beat"]) <= 4


def test_f10_instrumental_silent_vocals_stem_produces_empty_words(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_silent_v",
        synth_audio.SyntheticTrackSpec(track_id="inst_1", bpm=136.0, bars=8),
        write_stems_to_cache=True,
    )
    synth_audio.generate_silence_track(
        proj_dir / "cache" / sha / "stems" / "vocals.wav",
        duration_sec=synth["result"].duration_sec,
    )
    _run_cli(dijay_cli, ["analyze", "f10_silent_v", "--mode", "local_cpu"], check=True)
    lyr = _load_json(proj_dir / "cache" / sha / "analysis" / "lyrics.json")
    assert lyr["words"] == []


def test_f10_lyrics_isolated_to_vocals_stem_not_drums_or_bass(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_iso",
        synth_audio.SyntheticTrackSpec(track_id="iso_v", bpm=136.0, bars=16),
        write_stems_to_cache=True,
    )
    _run_cli(dijay_cli, ["analyze", "f10_iso", "--mode", "local_cpu"], check=True)
    lyr = _load_json(proj_dir / "cache" / sha / "analysis" / "lyrics.json")
    quiet_bars = {b + 1 for b in synth["result"].vocal_quiet_bars}
    for w in lyr["words"]:
        assert int(w["bar"]) not in quiet_bars


def test_f10_word_bar_beat_mapping_aligns_with_structure_downbeats(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_align",
        synth_audio.SyntheticTrackSpec(track_id="align_v", bpm=136.0, bars=16),
        write_stems_to_cache=True,
    )
    res_spec = synth["result"]
    bar_dur = 4.0 * 60.0 / res_spec.effective_bpm
    beat_dur = 60.0 / res_spec.effective_bpm

    # Seed lyrics.json with exact bar/beat timestamps before running analyze/dossier
    analysis_dir = proj_dir / "cache" / sha / "analysis"
    words_payload = [
        {
            "word": "lên",
            "start_sec": round(4 * bar_dur + 0 * beat_dur, 4),
            "end_sec": round(4 * bar_dur + 0.5 * beat_dur, 4),
            "bar": 5,
            "beat": 1,
            "confidence": 0.98,
        },
        {
            "word": "bay",
            "start_sec": round(5 * bar_dur + 2 * beat_dur, 4),
            "end_sec": round(5 * bar_dur + 2.6 * beat_dur, 4),
            "bar": 6,
            "beat": 3,
            "confidence": 0.97,
        },
    ]
    _write_json(analysis_dir / "lyrics.json", {"track_id": "align_v", "language": "vi", "words": words_payload})

    _run_cli(dijay_cli, ["analyze", "f10_align", "--mode", "local_cpu"], check=True)
    struct = _load_json(analysis_dir / "structure.json")
    lyr = _load_json(analysis_dir / "lyrics.json")
    downbeats = [float(d) for d in struct["downbeats"]]

    for w in lyr["words"]:
        b = int(w["bar"])
        assert b >= 1
        s_t = float(w.get("start_sec", w.get("start", 0.0)))
        if b < len(downbeats):
            assert downbeats[b - 1] - 0.05 <= s_t <= downbeats[b] + 0.05
        elif b == len(downbeats) and downbeats:
            assert downbeats[b - 1] - 0.05 <= s_t <= res_spec.duration_sec + 0.05


def test_f10_utf8_vietnamese_lyrics_roundtrip_into_dossier_hooks(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, _, sha, synth = _ingest_synth_track(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f10_utf8",
        synth_audio.SyntheticTrackSpec(track_id="vi_utf8", bpm=136.0, bars=16),
        write_stems_to_cache=True,
    )
    res_spec = synth["result"]
    bar_dur = 4.0 * 60.0 / res_spec.effective_bpm
    beat_dur = 60.0 / res_spec.effective_bpm
    analysis_dir = proj_dir / "cache" / sha / "analysis"

    vi_tokens = ["lên", "bay", "đêm", "nay", "quẩy"]
    words_payload = [
        {
            "word": tok,
            "start_sec": round(12 * bar_dur + idx * 0.5 * beat_dur, 4),
            "end_sec": round(12 * bar_dur + (idx * 0.5 + 0.4) * beat_dur, 4),
            "bar": 13,
            "beat": min(4, 1 + idx // 2),
            "confidence": 0.99,
        }
        for idx, tok in enumerate(vi_tokens)
    ]
    _write_json(analysis_dir / "lyrics.json", {"track_id": "vi_utf8", "language": "vi", "words": words_payload})

    _run_cli(dijay_cli, ["analyze", "f10_utf8", "--mode", "local_cpu"], check=True)
    dossier_raw = (analysis_dir / "dossier.json").read_text(encoding="utf-8")
    assert "\\u" not in dossier_raw  # ensure_ascii=False UTF-8 preservation
    dossier = json.loads(dossier_raw)
    serialized = json.dumps(dossier, ensure_ascii=False)
    assert any(tok in serialized for tok in ("lên", "đêm", "quẩy"))
