"""Tier 1 Opaque-Box E2E Tests: Features #1–#4 (Scaffold/Config, Downloader, Audit, Float32 Decoder)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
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


def _single_track_record(proj_dir: Path) -> tuple[str, dict[str, Any]]:
    state = _load_json(proj_dir / "project.json")
    tracks = state["tracks"]
    assert isinstance(tracks, dict) and len(tracks) >= 1
    tid = next(iter(tracks))
    return tid, tracks[tid]


# ---------------------------------------------------------------------------
# Feature #1: Project Scaffold & Config (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f1_python_version_and_pyproject_extras(repo_root: Path) -> None:
    py_ver = (repo_root / ".python-version").read_text(encoding="utf-8").strip()
    assert py_ver == "3.11"

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["requires-python"] == ">=3.11,<3.12"

    scripts = project["scripts"]
    for exe in ("dijay", "dijay-mcp", "dijay-worker"):
        assert exe in scripts

    gpu_deps = " ".join(project["optional-dependencies"]["gpu"]).lower()
    for pkg in ("torch", "allin1", "audio-separator", "demucs", "faster-whisper"):
        assert pkg in gpu_deps

    cfg_text = (repo_root / "src" / "dijay" / "config.py").read_text(encoding="utf-8")
    assert "50.173.51.181" not in cfg_text
    assert "40374" not in cfg_text
    assert re.search(r"vast_host\s*:\s*str\s*\|\s*None\s*=\s*None", cfg_text)


def test_f1_cli_entrypoints_help_and_subcommands(dijay_cli: e2e_conftest.DijayCLI) -> None:
    res = dijay_cli.run(["--help"], check=True)
    expected_cmds = (
        "init",
        "add",
        "audit",
        "enhance",
        "analyze",
        "plan",
        "preview",
        "render",
        "master",
        "serve",
    )
    for cmd in expected_cmds:
        assert cmd in res.stdout, f"Missing subcommand {cmd!r} in `dijay --help`"

    w_res = dijay_cli.run_worker(["--help"])
    assert w_res.returncode == 0
    assert "process-batch" in w_res.stdout


def test_f1_init_creates_project_layout_and_state(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
) -> None:
    res = dijay_cli.run(["init", "club_set_01"], check=True)
    assert res.returncode == 0

    proj_dir = dijay_projects_dir / "club_set_01"
    for sub in ("raw", "decoded", "cache", "previews", "exports"):
        assert (proj_dir / sub).is_dir()

    state = _load_json(proj_dir / "project.json")
    assert state["schema_version"] == "1.0"
    assert state["project_name"] == "club_set_01"
    assert state["tracks"] == {}


def test_f1_init_idempotent_preserves_existing_tracks(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="idem_01", bpm=134.0, bars=4),
        write_stems=False,
    )
    dijay_cli.run(["init", "idem_set"], check=True)
    dijay_cli.run(["add", "idem_set", str(synth["track_path"]), "--no-audit"], check=True)

    before = _load_json(dijay_projects_dir / "idem_set" / "project.json")
    assert len(before["tracks"]) == 1

    res2 = dijay_cli.run(["init", "idem_set"], check=True)
    assert "already exists" in res2.stdout.lower()
    assert "1 track(s)" in res2.stdout

    after = _load_json(dijay_projects_dir / "idem_set" / "project.json")
    assert after["tracks"] == before["tracks"]


def test_f1_projects_dir_env_and_flag_override(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    repo_root: Path,
    tmp_path: Path,
) -> None:
    dijay_cli.run(["init", "env_proj_e2"], check=True)
    assert (dijay_projects_dir / "env_proj_e2" / "project.json").is_file()
    assert not (repo_root / "projects" / "env_proj_e2").exists()

    alt_dir = tmp_path / "alt_projects"
    dijay_cli.run(["init", "custom_proj_e2", "--projects-dir", str(alt_dir)], check=True)
    assert (alt_dir / "custom_proj_e2" / "project.json").is_file()
    assert not (dijay_projects_dir / "custom_proj_e2").exists()


# ---------------------------------------------------------------------------
# Feature #2: Zero-Reencode Downloader (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f2_local_wav_ingest_zero_reencode_and_meta(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="vinahouse_a", bpm=136.0, bars=4),
        write_stems=False,
    )
    src_wav: Path = synth["track_path"]
    src_sha: str = synth["sha256"]

    dijay_cli.run(["init", "dl_wav"], check=True)
    dijay_cli.run(["add", "dl_wav", str(src_wav), "--no-audit"], check=True)

    proj_dir = dijay_projects_dir / "dl_wav"
    meta_map = _load_json(proj_dir / "raw" / "track_meta.json")
    assert len(meta_map) == 1
    tid, meta = next(iter(meta_map.items()))
    assert tid.startswith("local_")
    assert meta["source_type"] == "local"
    assert meta["extractor"] == "local_file"
    assert meta["original_ext"] == "wav"
    assert meta["sha256"] == src_sha

    raw_copy = proj_dir / meta["raw_path"]
    assert raw_copy.is_file()
    assert synth_audio.sha256_file(raw_copy) == src_sha

    lossy_artifacts = [
        p
        for p in proj_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".mp3", ".m4a", ".ogg", ".opus", ".aac"}
    ]
    assert lossy_artifacts == []


def test_f2_local_flac_and_mp3_ingest_preserves_container(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="container_track", bpm=134.0, bars=4),
        write_stems=False,
    )
    flac_src = synth_audio.transcode_with_ffmpeg(synth["track_path"], tmp_path / "in.flac", "flac")
    mp3_src = synth_audio.transcode_with_ffmpeg(
        synth["track_path"], tmp_path / "in.mp3", "mp3", bitrate="320k"
    )
    flac_sha = synth_audio.sha256_file(flac_src)
    mp3_sha = synth_audio.sha256_file(mp3_src)

    dijay_cli.run(["init", "dl_containers"], check=True)
    dijay_cli.run(["add", "dl_containers", str(flac_src), str(mp3_src), "--no-audit"], check=True)

    proj_dir = dijay_projects_dir / "dl_containers"
    meta_map = _load_json(proj_dir / "raw" / "track_meta.json")
    assert len(meta_map) == 2

    by_ext = {m["original_ext"]: m for m in meta_map.values()}
    assert set(by_ext.keys()) == {"flac", "mp3"}
    assert by_ext["flac"]["acodec"] == "flac"
    assert by_ext["mp3"]["acodec"] == "mp3"
    assert synth_audio.sha256_file(proj_dir / by_ext["flac"]["raw_path"]) == flac_sha
    assert synth_audio.sha256_file(proj_dir / by_ext["mp3"]["raw_path"]) == mp3_sha


def test_f2_local_ingest_idempotent_skips_recopy(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="idem_dl_01", bpm=132.0, bars=4),
        write_stems=False,
    )
    dijay_cli.run(["init", "idem_dl"], check=True)
    dijay_cli.run(["add", "idem_dl", str(synth["track_path"]), "--no-audit"], check=True)

    proj_dir = dijay_projects_dir / "idem_dl"
    tid, rec1 = _single_track_record(proj_dir)
    raw_file = proj_dir / rec1["meta"]["raw_path"]
    mtime1 = raw_file.stat().st_mtime_ns

    dijay_cli.run(["add", "idem_dl", str(synth["track_path"]), "--no-audit"], check=True)
    state2 = _load_json(proj_dir / "project.json")
    assert list(state2["tracks"].keys()) == [tid]
    assert raw_file.stat().st_mtime_ns == mtime1


def test_f2_multi_source_batch_ingest_registers_all(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    paths: list[str] = []
    for idx, bpm in enumerate((128.0, 134.0, 138.0), start=1):
        out = synth_audio.write_synthetic_track(
            tmp_path / "src",
            synth_audio.SyntheticTrackSpec(track_id=f"batch_{idx}", bpm=bpm, bars=4, seed=10 + idx),
            write_stems=False,
        )
        paths.append(str(out["track_path"]))

    dijay_cli.run(["init", "batch_dl"], check=True)
    dijay_cli.run(["add", "batch_dl", *paths], check=True)

    proj_dir = dijay_projects_dir / "batch_dl"
    meta_map = _load_json(proj_dir / "raw" / "track_meta.json")
    state = _load_json(proj_dir / "project.json")
    assert len(meta_map) == 3
    assert len(state["tracks"]) == 3
    for rec in state["tracks"].values():
        assert rec["status"] == "decoded"


@pytest.mark.network
def test_f2_network_youtube_format_no_drc_and_no_playlist(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
) -> None:
    if os.environ.get("DIJAY_E2E_RUN_NETWORK") != "1":
        pytest.skip("Set DIJAY_E2E_RUN_NETWORK=1 to run live YouTube ingest test")

    url = "https://www.youtube.com/watch?v=MjE3Yxrv5NY&list=LL&index=2"
    dijay_cli.run(["init", "net_yt"], check=True)
    res = dijay_cli.run(["add", "net_yt", url, "--no-audit"], timeout=180.0, check=True)
    assert res.returncode == 0

    proj_dir = dijay_projects_dir / "net_yt"
    meta_map = _load_json(proj_dir / "raw" / "track_meta.json")
    assert len(meta_map) == 1
    assert "yt_MjE3Yxrv5NY" in meta_map
    meta = meta_map["yt_MjE3Yxrv5NY"]
    fmt_id = str(meta.get("format_id") or "").lower()
    assert "drc" not in fmt_id
    assert meta["original_ext"] in {"webm", "m4a", "opus"}

    probe = e2e_conftest.probe_audio(proj_dir / meta["raw_path"])
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert astream["codec_name"] != "mp3"


# ---------------------------------------------------------------------------
# Feature #3: Forensic Audio Audit (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f3_lossless_21khz_tier_and_spectrogram(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="ll_21k", bpm=136.0, bars=8, high_freq_mode="lossless"
        ),
        write_stems=False,
    )
    dijay_cli.run(["init", "audit_ll"], check=True)
    dijay_cli.run(["add", "audit_ll", str(synth["track_path"])], check=True)

    proj_dir = dijay_projects_dir / "audit_ll"
    _, rec = _single_track_record(proj_dir)
    sha = rec["meta"]["sha256"]
    audit = _load_json(proj_dir / "cache" / sha / "audit.json")

    assert audit["source_tier"] == "lossless_verified"
    assert audit["needs_apollo"] is False
    assert audit["spectral_cutoff_hz"] >= 20500.0
    assert audit["warning_fake_lossless"] is False

    png_path = proj_dir / "cache" / sha / "spectrogram.png"
    assert png_path.is_file()
    w, h = e2e_conftest.read_png_size(png_path)
    assert w >= 1280 and h >= 720


def test_f3_high_320_mp3_tier_skips_apollo(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="h320_src", bpm=136.0, bars=8, high_freq_mode="high_320"
        ),
        write_stems=False,
    )
    mp3_path = synth_audio.transcode_with_ffmpeg(
        synth["track_path"], tmp_path / "h320.mp3", "mp3", bitrate="320k"
    )
    dijay_cli.run(["init", "audit_320"], check=True)
    dijay_cli.run(["add", "audit_320", str(mp3_path)], check=True)

    proj_dir = dijay_projects_dir / "audit_320"
    _, rec = _single_track_record(proj_dir)
    audit = _load_json(proj_dir / "cache" / rec["meta"]["sha256"] / "audit.json")

    assert audit["source_tier"] == "high_320_verified"
    assert audit["needs_apollo"] is False
    assert audit["spectral_cutoff_hz"] >= 19000.0
    assert audit["warning_fake_320"] is False


def test_f3_lossy_bandlimited_fake_wav_and_fake_320_detection(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="fake_src", bpm=136.0, bars=8, high_freq_mode="lossy_bandlimited"
        ),
        write_stems=False,
    )
    fake_wav: Path = synth["track_path"]
    sources = [str(fake_wav)]
    has_ff = synth_audio.has_ffmpeg()
    if has_ff:
        fake_mp3 = synth_audio.transcode_with_ffmpeg(
            fake_wav, tmp_path / "fake_320.mp3", "mp3", bitrate="320k"
        )
        sources.append(str(fake_mp3))

    dijay_cli.run(["init", "audit_fake"], check=True)
    dijay_cli.run(["add", "audit_fake", *sources], check=True)

    proj_dir = dijay_projects_dir / "audit_fake"
    state = _load_json(proj_dir / "project.json")
    audits = {
        rec["meta"]["original_ext"]: _load_json(
            proj_dir / "cache" / rec["meta"]["sha256"] / "audit.json"
        )
        for rec in state["tracks"].values()
    }

    wav_audit = audits["wav"]
    assert wav_audit["source_tier"] == "lossy_stream"
    assert wav_audit["needs_apollo"] is True
    assert wav_audit["warning_fake_lossless"] is True
    assert wav_audit["spectral_cutoff_hz"] < 19000.0

    if has_ff:
        mp3_audit = audits["mp3"]
        assert mp3_audit["source_tier"] == "lossy_stream"
        assert mp3_audit["needs_apollo"] is True
        assert mp3_audit["warning_fake_320"] is True
        assert mp3_audit["spectral_cutoff_hz"] < 19000.0


def test_f3_hot_and_hard_clipped_detection_and_r128_metrics(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    hot_wav = synth_audio.generate_hot_clipped_f32(
        tmp_path / "hot_35.wav", true_peak_dbtp=3.5, duration_sec=2.0
    )
    flat_wav = synth_audio.generate_hard_clipped_flat_top(
        tmp_path / "flat_16.wav", consecutive_samples=16, duration_sec=2.0
    )

    dijay_cli.run(["init", "audit_clip"], check=True)
    dijay_cli.run(["add", "audit_clip", str(hot_wav), str(flat_wav)], check=True)

    proj_dir = dijay_projects_dir / "audit_clip"
    state = _load_json(proj_dir / "project.json")
    audits_by_title = {
        rec["meta"]["title"]: _load_json(
            proj_dir / "cache" / rec["meta"]["sha256"] / "audit.json"
        )
        for rec in state["tracks"].values()
    }

    hot_a = audits_by_title["hot_35"]
    flat_a = audits_by_title["flat_16"]
    for a in (hot_a, flat_a):
        assert a["warning_clipping"] is True
        assert math.isfinite(a["integrated_lufs"])
        assert a["lra_lu"] >= 0.0

    assert hot_a["true_peak_dbtp"] > 2.0
    assert flat_a["hard_clip_events"] >= 1
    assert flat_a["hard_clip_samples"] >= 3


def test_f3_audit_command_selective_track_and_force_apollo(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    t1 = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="sel_1", bpm=134.0, bars=4, high_freq_mode="lossless", seed=1),
        write_stems=False,
    )
    t2 = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="sel_2", bpm=136.0, bars=4, high_freq_mode="lossless", seed=2),
        write_stems=False,
    )

    dijay_cli.run(["init", "sel_audit"], check=True)
    dijay_cli.run(["add", "sel_audit", str(t1["track_path"]), str(t2["track_path"])], check=True)

    proj_dir = dijay_projects_dir / "sel_audit"
    state = _load_json(proj_dir / "project.json")
    t1_id = next(tid for tid, r in state["tracks"].items() if r["meta"]["title"] == "sel_1")
    t2_id = next(tid for tid, r in state["tracks"].items() if r["meta"]["title"] == "sel_2")
    assert state["tracks"][t1_id]["audit"]["needs_apollo"] is False
    assert state["tracks"][t2_id]["audit"]["needs_apollo"] is False

    dijay_cli.run(["audit", "sel_audit", "--track-id", t1_id, "--force-apollo"], check=True)

    state2 = _load_json(proj_dir / "project.json")
    assert state2["tracks"][t1_id]["audit"]["force_apollo"] is True
    assert state2["tracks"][t1_id]["audit"]["needs_apollo"] is True
    assert state2["tracks"][t2_id]["audit"]["needs_apollo"] is False


# ---------------------------------------------------------------------------
# Feature #4: Safe Float32 Decoder (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f4_decode_outputs_44100_stereo_float32_wav(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    if not synth_audio.has_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not available on PATH")

    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="src_48k", bpm=136.0, bars=4),
        write_stems=False,
    )
    wav_48k = tmp_path / "src_48k.wav"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(synth["track_path"]), "-ar", "48000", str(wav_48k)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    dijay_cli.run(["init", "dec_fmt"], check=True)
    dijay_cli.run(["add", "dec_fmt", str(wav_48k)], check=True)

    proj_dir = dijay_projects_dir / "dec_fmt"
    tid, _ = _single_track_record(proj_dir)
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    assert dec_path.is_file()

    hdr = synth_audio.inspect_wav_header(dec_path)
    assert hdr.sample_rate == 44100
    assert hdr.channels == 2
    assert hdr.bits_per_sample == 32

    probe = e2e_conftest.probe_audio(dec_path)
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert astream["codec_name"] == "pcm_f32le"

    buf, sr, subtype = e2e_conftest.read_wav_f32(dec_path)
    assert sr == 44100
    assert subtype == "FLOAT"
    e2e_conftest.assert_no_nan_inf(buf)


def test_f4_hot_3_5_dbtp_headroom_rescue_without_clipping(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    hot_wav = synth_audio.generate_hot_clipped_f32(
        tmp_path / "hot_rescue.wav", true_peak_dbtp=3.5, duration_sec=2.0, freq_hz=1000.0
    )
    dijay_cli.run(["init", "dec_hot"], check=True)
    dijay_cli.run(["add", "dec_hot", str(hot_wav)], check=True)

    proj_dir = dijay_projects_dir / "dec_hot"
    tid, rec = _single_track_record(proj_dir)
    dec_path = proj_dir / "decoded" / f"{tid}.wav"

    _, dec_tp = e2e_conftest.measure_lufs_dbtp(dec_path)
    assert dec_tp <= -3.9
    assert rec["audit"]["headroom_gain_db"] <= -7.4

    buf, _, _ = e2e_conftest.read_wav_f32(dec_path)
    e2e_conftest.assert_no_nan_inf(buf)
    peak_db, rms_db = synth_audio.measure_peak_rms_dbfs(buf)
    crest_linear = 10.0 ** ((peak_db - rms_db) / 20.0)
    assert crest_linear == pytest.approx(math.sqrt(2.0), abs=0.04)


def test_f4_quiet_track_not_boosted_above_unity(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(
            track_id="quiet_10", bpm=134.0, bars=4, target_peak_dbfs=-10.0
        ),
        write_stems=False,
    )
    dijay_cli.run(["init", "dec_quiet"], check=True)
    dijay_cli.run(["add", "dec_quiet", str(synth["track_path"])], check=True)

    proj_dir = dijay_projects_dir / "dec_quiet"
    tid, rec = _single_track_record(proj_dir)
    assert rec["audit"]["headroom_gain_db"] == pytest.approx(0.0, abs=0.05)

    _, dec_tp = e2e_conftest.measure_lufs_dbtp(proj_dir / "decoded" / f"{tid}.wav")
    assert dec_tp <= -9.5


def test_f4_soft_declip_repairs_flat_top_plateaus(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    flat_wav = synth_audio.generate_hard_clipped_flat_top(
        tmp_path / "flat_repair.wav", consecutive_samples=16, duration_sec=2.0
    )
    dijay_cli.run(["init", "dec_clip"], check=True)
    dijay_cli.run(["add", "dec_clip", str(flat_wav), "--soft-declip"], check=True)

    proj_dir = dijay_projects_dir / "dec_clip"
    tid, rec = _single_track_record(proj_dir)
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    _, dec_tp = e2e_conftest.measure_lufs_dbtp(dec_path)
    assert dec_tp <= -3.9

    buf, _, _ = e2e_conftest.read_wav_f32(dec_path)
    e2e_conftest.assert_no_nan_inf(buf)

    # Count flat-top runs of >=3 samples near the decoded pre-declip plateau level
    raw_clip_samples = rec["audit"]["hard_clip_samples"]
    assert raw_clip_samples > 0
    gain_lin = 10.0 ** (rec["audit"]["headroom_gain_db"] / 20.0)
    n = synth_audio.buffer_num_frames(buf)
    flat_samples_after = 0
    for ch in (0, 1):
        arr = buf[ch]
        run = 0
        prev = float(arr[0])
        for i in range(1, n):
            cur = float(arr[i])
            if abs(cur) >= 0.99 * gain_lin and abs(prev) >= 0.99 * gain_lin and abs(cur - prev) <= 2e-4 * gain_lin:
                run += 1
            else:
                if run >= 2:
                    flat_samples_after += run + 1
                run = 0
            prev = cur
        if run >= 2:
            flat_samples_after += run + 1
    assert flat_samples_after < raw_clip_samples


def test_f4_no_decode_flag_and_cached_decode_reuse(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    synth = synth_audio.write_synthetic_track(
        tmp_path / "src",
        synth_audio.SyntheticTrackSpec(track_id="skip_dec", bpm=134.0, bars=4),
        write_stems=False,
    )
    dijay_cli.run(["init", "dec_skip"], check=True)
    dijay_cli.run(["add", "dec_skip", str(synth["track_path"]), "--no-decode"], check=True)

    proj_dir = dijay_projects_dir / "dec_skip"
    tid, rec1 = _single_track_record(proj_dir)
    dec_path = proj_dir / "decoded" / f"{tid}.wav"
    assert not dec_path.exists()
    assert rec1["status"] == "audited"

    dijay_cli.run(["audit", "dec_skip"], check=True)
    _, rec2 = _single_track_record(proj_dir)
    assert dec_path.is_file()
    assert rec2["status"] == "decoded"
    mtime1 = dec_path.stat().st_mtime_ns

    dijay_cli.run(["audit", "dec_skip"], check=True)
    assert dec_path.stat().st_mtime_ns == mtime1
