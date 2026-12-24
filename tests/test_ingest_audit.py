"""Gate 1 unit and integration tests for dijay M1 (config, models, CLI, ingest, audit, decoder)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt
from typer.testing import CliRunner

from dijay.cli import app as cli_app
from dijay.config import DijaySettings, get_settings
from dijay.ingest.audit import audit_track, detect_hard_clipping, measure_true_peak_dbtp
from dijay.ingest.decoder import decode_track
from dijay.ingest.downloader import (
    compute_sha256,
    extract_external_download_links,
    ingest_source,
)
from dijay.models import (
    ProjectState,
    SourceTier,
    SourceType,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    load_project,
    save_project,
)


def _ffprobe_audio(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(proc.stdout)["streams"]
    return next(s for s in streams if s["codec_type"] == "audio")


def test_config_env_and_zero_hardcoded_ssh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s_default = get_settings()
    assert s_default.vast_host is None
    assert s_default.vast_key is None
    assert s_default.sample_rate == 44100
    assert s_default.headroom_target_dbtp == -4.0

    monkeypatch.setenv("DIJAY_PROJECTS_DIR", str(tmp_path / "my_projects"))
    monkeypatch.setenv("DIJAY_VAST_HOST", "198.51.100.10")
    monkeypatch.setenv("DIJAY_VAST_PORT", "40374")
    monkeypatch.setenv("DIJAY_VAST_USER", "djuser")
    s_env = get_settings()
    assert s_env.projects_dir == tmp_path / "my_projects"
    assert s_env.vast_host == "198.51.100.10"
    assert s_env.vast_port == 40374
    assert s_env.vast_user == "djuser"


def test_project_state_roundtrip_and_cli_help(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["--help"])
    assert res.exit_code == 0
    for cmd in ("init", "add", "audit", "enhance", "analyze", "plan", "preview", "render", "master", "serve"):
        assert cmd in res.stdout

    from dijay.ai.worker_cli import worker_app

    w_res = runner.invoke(worker_app, ["--help"])
    assert w_res.exit_code == 0
    assert "process-batch" in w_res.stdout

    settings = DijaySettings(projects_dir=tmp_path)
    paths = settings.get_project_paths("roundtrip_proj")
    paths.ensure_dirs()
    meta = TrackMeta(
        track_id="local_test_1234",
        source_url_or_path="/tmp/test.wav",
        source_type=SourceType.LOCAL,
        extractor="local_file",
        original_ext="wav",
        title="Test",
        sha256="a" * 64,
        raw_path="raw/local_test_1234.wav",
    )
    state = ProjectState(
        project_name="roundtrip_proj",
        tracks={"local_test_1234": TrackRecord(track_id="local_test_1234", meta=meta)},
    )
    save_project(paths.project_json, state)
    loaded = load_project(paths.project_json)
    assert loaded.project_name == "roundtrip_proj"
    assert loaded.tracks["local_test_1234"].meta.sha256 == "a" * 64
    assert loaded.tracks["local_test_1234"].status == TrackStatus.INGESTED


def test_lossless_21khz_audit_and_decode(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    # Include heavy 60Hz bass + 1kHz mid + 21kHz ultrasonic component
    mono = 0.50 * np.sin(2 * np.pi * 60.0 * t) + 0.25 * np.sin(2 * np.pi * 1000.0 * t) + 0.15 * np.sin(2 * np.pi * 21000.0 * t)
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)

    src_wav = tmp_path / "lossless_21k.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_24")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("gate1_lossless")
    meta = ingest_source("gate1_lossless", str(src_wav), settings=settings)

    audit = audit_track(paths=paths, meta=meta, settings=settings)
    assert audit.source_tier == SourceTier.LOSSLESS_VERIFIED
    assert audit.needs_apollo is False
    assert audit.spectral_cutoff_hz >= 20500.0

    spec_file = paths.root / audit.spectrogram_path
    assert spec_file.exists()
    assert spec_file.stat().st_size > 1024
    assert spec_file.read_bytes()[:4] == b"\x89PNG"

    audit = decode_track(paths=paths, meta=meta, audit=audit, settings=settings)
    assert audit.decoded_path is not None
    dec_file = paths.root / audit.decoded_path
    assert dec_file.exists()

    info = sf.info(str(dec_file))
    assert info.samplerate == 44100
    assert info.channels == 2
    assert info.subtype == "FLOAT"

    probe = _ffprobe_audio(dec_file)
    assert probe["codec_name"] == "pcm_f32le"
    assert int(probe["sample_rate"]) == 44100

    assert audit.decoded_true_peak_dbtp is not None
    assert audit.decoded_true_peak_dbtp <= -3.9


def test_hot_float32_headroom_and_no_clipping(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # +3.52 dBTP pure sine in float32
    clean_sine = np.sin(2 * np.pi * 1000.0 * t)
    hot_mono = (1.5 * clean_sine).astype(np.float32)
    stereo = np.stack([hot_mono, hot_mono], axis=1)

    src_wav = tmp_path / "hot_f32.wav"
    sf.write(str(src_wav), stereo, sr, subtype="FLOAT")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("gate1_hot")
    meta = ingest_source("gate1_hot", str(src_wav), settings=settings)

    audit = audit_track(paths=paths, meta=meta, settings=settings)
    assert audit.true_peak_dbtp > 2.0
    assert audit.warning_clipping is True

    audit = decode_track(paths=paths, meta=meta, audit=audit, settings=settings)
    assert audit.headroom_gain_db <= -7.5
    assert audit.decoded_true_peak_dbtp is not None
    assert audit.decoded_true_peak_dbtp <= -3.9

    dec_audio, _ = sf.read(str(paths.root / audit.decoded_path), dtype="float32")
    # Check waveform remains an unclipped sine (correlation ~1.0, crest ratio ~sqrt(2))
    corr = float(np.corrcoef(dec_audio[:, 0], clean_sine)[0, 1])
    assert corr > 0.9999
    rms = float(np.sqrt(np.mean(dec_audio[:, 0] ** 2)))
    peak = float(np.max(np.abs(dec_audio[:, 0])))
    assert abs((peak / rms) - np.sqrt(2.0)) < 0.02


def test_hard_clipped_pcm16_detection_and_declip(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    unclipped = 1.6 * np.sin(2 * np.pi * 100.0 * t)
    clipped = np.clip(unclipped, -1.0, 1.0).astype(np.float32)
    stereo = np.stack([clipped, clipped], axis=1)

    src_wav = tmp_path / "clipped_16.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_16")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("gate1_clip")
    meta = ingest_source("gate1_clip", str(src_wav), settings=settings)

    audit = audit_track(paths=paths, meta=meta, settings=settings)
    assert audit.warning_clipping is True
    assert audit.hard_clip_samples >= 3
    assert audit.hard_clip_events >= 1

    # Decode with soft de-clipper
    audit = decode_track(paths=paths, meta=meta, audit=audit, settings=settings, declip=True)
    assert audit.decoded_true_peak_dbtp is not None
    assert audit.decoded_true_peak_dbtp <= -3.9

    dec_audio, _ = sf.read(str(paths.root / audit.decoded_path), dtype="float32")
    # Unclipped region (|clipped| < 0.9) should match gain-scaled original
    gain_lin = 10.0 ** (audit.headroom_gain_db / 20.0)
    unclipped_mask = np.abs(clipped) < 0.9
    np.testing.assert_allclose(
        dec_audio[unclipped_mask, 0],
        clipped[unclipped_mask] * gain_lin,
        atol=1e-3,
    )
    # Clipped plateaus should be smoothed (no long flat-top runs at full plateau level)
    post_events, post_samples, _ = detect_hard_clipping(
        dec_audio / np.float32(gain_lin), min_consecutive=3
    )
    assert post_samples < audit.hard_clip_samples


def test_fake_wav_lowpass_16khz(tmp_path: Path) -> None:
    sr = 44100
    n = sr * 3
    rng = np.random.default_rng(42)
    white = rng.standard_normal(n)
    # Approximate pink spectrum + 60Hz bass, then 10th-order lowpass at 16.5 kHz
    b_pink = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
    a_pink = np.array([1.0, -2.494956002, 2.017265875, -0.522189400])
    from scipy.signal import lfilter

    pink = lfilter(b_pink, a_pink, white)
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.4 * np.sin(2 * np.pi * 60.0 * t) + 0.35 * (pink / (np.max(np.abs(pink)) + 1e-9))
    sos = butter(10, 16500.0, btype="low", fs=sr, output="sos")
    lp = sosfilt(sos, sig)
    lp = lp / (np.max(np.abs(lp)) + 1e-9) * 0.8
    stereo = np.stack([lp, lp], axis=1).astype(np.float32)

    src_wav = tmp_path / "fake_wav_16k.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_24")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("gate1_fake")
    meta = ingest_source("gate1_fake", str(src_wav), settings=settings)

    audit = audit_track(paths=paths, meta=meta, settings=settings)
    assert audit.spectral_cutoff_hz < 19000.0
    assert audit.source_tier == SourceTier.LOSSY_STREAM
    assert audit.needs_apollo is True
    assert audit.warning_fake_lossless is True


def test_downloader_mocked_ytdlp_and_local_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Verify external link extractor
    sample_desc = (
        "Download WAV: https://drive.google.com/file/d/12345/view?usp=sharing, "
        "Mirror: https://www.mediafire.com/file/abc/track.wav/file! "
        "Gate: https://hypeddit.com/dj/track. "
        "Dropbox: https://www.dropbox.com/s/xyz/mix.wav?dl=0 "
        "Mega: https://mega.nz/file/foo#bar."
    )
    links = extract_external_download_links(sample_desc)
    assert links == [
        "https://drive.google.com/file/d/12345/view?usp=sharing",
        "https://www.mediafire.com/file/abc/track.wav/file",
        "https://hypeddit.com/dj/track",
        "https://www.dropbox.com/s/xyz/mix.wav?dl=0",
        "https://mega.nz/file/foo#bar",
    ]

    # Build a small valid .webm fixture to simulate downloaded container
    fixture_webm = tmp_path / "fixture.webm"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:a",
            "libopus",
            "-b:a",
            "135k",
            str(fixture_webm),
        ],
        check=True,
    )

    recorded_opts: list[dict[str, Any]] = []
    extract_calls: list[bool] = []

    class FakeYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts
            recorded_opts.append(opts)

        def __enter__(self) -> "FakeYoutubeDL":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def prepare_filename(self, info: dict[str, Any]) -> str:
            tmpl = self.opts["outtmpl"]["default"]
            return tmpl.replace("%(id)s", str(info["id"])).replace("%(ext)s", str(info["ext"]))

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            extract_calls.append(download)
            target_path = Path(
                self.opts["outtmpl"]["default"]
                .replace("%(id)s", "AbCdEf12345")
                .replace("%(ext)s", "webm")
            )
            if download:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(fixture_webm.read_bytes())
            return {
                "id": "AbCdEf12345",
                "extractor": "youtube",
                "extractor_key": "Youtube",
                "format_id": "251",
                "acodec": "opus",
                "abr": 138.0,
                "asr": 48000,
                "ext": "webm",
                "title": "Vinahouse Test Track",
                "uploader": "DJ Tester",
                "duration": 1.0,
                "description": sample_desc,
                "requested_downloads": [{"filepath": str(target_path)}] if download else [],
            }

    import dijay.ingest.downloader as dl_mod

    monkeypatch.setattr(dl_mod.yt_dlp, "YoutubeDL", FakeYoutubeDL)

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    url = "https://www.youtube.com/watch?v=AbCdEf12345&list=LL&index=2"

    meta1 = ingest_source("mock_proj", url, settings=settings)
    assert meta1.track_id == "yt_AbCdEf12345"
    assert meta1.format_id == "251"
    assert meta1.original_ext == "webm"
    assert len(meta1.detected_external_download_links) == 5

    # Verify yt-dlp options passed on download call
    dl_opts = recorded_opts[-1]
    assert dl_opts["format"] == "774/141/251/bestaudio[format_id!*=drc]/bestaudio"
    assert dl_opts["noplaylist"] is True
    assert dl_opts["nopostoverwrites"] is True
    assert dl_opts["postprocessors"] == []
    assert dl_opts["remote_components"] == ["ejs:github"]
    assert "node" in dl_opts["js_runtimes"]

    paths = settings.get_project_paths("mock_proj")
    assert paths.raw_meta_json.exists()
    state = load_project(paths.project_json)
    assert "yt_AbCdEf12345" in state.tracks

    # Second ingest should be idempotent (only download=False probe, zero download=True)
    calls_before = len(extract_calls)
    meta2 = ingest_source("mock_proj", url, settings=settings)
    assert meta2.sha256 == meta1.sha256
    assert extract_calls[calls_before:] == [False]

    # Local copy idempotency
    local_wav = tmp_path / "local_source.wav"
    sf.write(str(local_wav), np.zeros((4410, 2), dtype=np.float32), 44100, subtype="PCM_24")
    loc1 = ingest_source("mock_proj", str(local_wav), settings=settings)
    raw_local_file = paths.root / loc1.raw_path
    mtime1 = raw_local_file.stat().st_mtime_ns
    loc2 = ingest_source("mock_proj", str(local_wav), settings=settings)
    assert loc2.track_id == loc1.track_id
    assert raw_local_file.stat().st_mtime_ns == mtime1


def test_zero_intermediate_lossy_transcode(tmp_path: Path) -> None:
    sr = 48000
    webm_src = tmp_path / "opus_fixture.webm"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=1000:sample_rate={sr}:duration=1.5",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-b:a",
            "140k",
            str(webm_src),
        ],
        check=True,
    )

    wav_src = tmp_path / "pcm_fixture.wav"
    t = np.arange(44100, dtype=np.float32) / 44100.0
    s = 0.4 * np.sin(2 * np.pi * 880.0 * t)
    sf.write(str(wav_src), np.stack([s, s], axis=1), 44100, subtype="PCM_24")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("zero_transcode")

    # Copy webm directly into raw/ as yt-dlp would (no lossy conversion)
    paths.ensure_dirs()
    raw_webm = paths.raw_dir / "yt_fixture.webm"
    raw_webm.write_bytes(webm_src.read_bytes())
    orig_webm_sha = compute_sha256(raw_webm)

    meta_webm = TrackMeta(
        track_id="yt_fixture",
        source_url_or_path="https://www.youtube.com/watch?v=fixture",
        source_type=SourceType.YOUTUBE,
        extractor="youtube",
        format_id="251",
        acodec="opus",
        abr_kbps=140.0,
        asr_hz=48000,
        original_ext="webm",
        title="Opus Fixture",
        sha256=orig_webm_sha,
        raw_path="raw/yt_fixture.webm",
    )
    meta_wav = ingest_source("zero_transcode", str(wav_src), settings=settings)
    orig_wav_sha = meta_wav.sha256

    for m in (meta_webm, meta_wav):
        a = audit_track(paths=paths, meta=m, settings=settings)
        a = decode_track(paths=paths, meta=m, audit=a, settings=settings)
        assert a.decoded_true_peak_dbtp is not None
        assert a.decoded_true_peak_dbtp <= -3.9
        assert a.decoded_sample_rate_hz == 44100
        assert a.decoded_subtype == "FLOAT"

    # Assert raw SHA-256 unchanged and zero .mp3/.m4a/.ogg intermediate artifacts created
    assert compute_sha256(raw_webm) == orig_webm_sha
    assert compute_sha256(paths.root / meta_wav.raw_path) == orig_wav_sha
    forbidden = [
        p
        for p in paths.root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".mp3", ".m4a", ".ogg"}
    ]
    assert forbidden == []


def test_unsupported_url_rejected_without_platform_leak(tmp_path: Path) -> None:
    from dijay.ingest.downloader import UnsupportedSourceError, _detect_url_source

    # Valid supported hosts/subdomains still resolve cleanly
    st_yt, _ = _detect_url_source("https://m.youtube.com/watch?v=abc")
    assert st_yt == SourceType.YOUTUBE
    st_sc, _ = _detect_url_source("https://on.soundcloud.com/xyz")
    assert st_sc == SourceType.SOUNDCLOUD

    bad_urls = [
        "https://open.spotify.com/track/123",
        "https://example.com/?ref=youtube.com",
        "https://soundcloud.com.attacker.test/track",
        "https://notyoutube.com/watch?v=123",
        "ftp://youtube.com/watch?v=123",
        "https:///missing-host",
    ]
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    for bad_url in bad_urls:
        with pytest.raises(UnsupportedSourceError) as exc_info:
            ingest_source("bad_url_proj", bad_url, settings=settings)
        msg = str(exc_info.value)
        assert msg == "Source not supported"
        assert "youtube" not in msg.lower()
        assert "soundcloud" not in msg.lower()


def test_ytdlp_error_sanitized_to_unsupported_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import yt_dlp

    from dijay.ingest.downloader import UnsupportedSourceError

    class FailingYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> "FailingYoutubeDL":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any] | None:
            if "empty" in url:
                return None
            raise yt_dlp.utils.DownloadError("ERROR: [youtube] raw YouTube/SoundCloud message")

    import dijay.ingest.downloader as dl_mod

    monkeypatch.setattr(dl_mod.yt_dlp, "YoutubeDL", FailingYoutubeDL)
    settings = DijaySettings(projects_dir=tmp_path / "projects")

    for url in ("https://www.youtube.com/watch?v=bad", "https://www.youtube.com/watch?v=empty"):
        with pytest.raises(UnsupportedSourceError) as exc_info:
            ingest_source("yt_err_proj", url, settings=settings)
        msg = str(exc_info.value)
        assert msg == "Source not supported"
        assert "youtube" not in msg.lower()
        assert "soundcloud" not in msg.lower()


def test_cli_add_unsupported_source_clean_exit(tmp_path: Path) -> None:
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["add", "--help"], env={"COLUMNS": "200"})
    assert help_res.exit_code == 0
    normalized_help = " ".join(help_res.stdout.replace("│", " ").split())
    assert "Music source URLs or local audio file paths." in normalized_help
    assert "youtube" not in help_res.stdout.lower()
    assert "soundcloud" not in help_res.stdout.lower()

    res = runner.invoke(
        cli_app,
        [
            "add",
            "cli_bad_src",
            "https://open.spotify.com/track/123",
            "--projects-dir",
            str(tmp_path / "projects"),
        ],
    )
    assert res.exit_code == 1
    combined = res.stdout + res.stderr
    assert "Source not supported" in combined
    assert "traceback" not in combined.lower()
    assert "youtube" not in combined.lower()
    assert "soundcloud" not in combined.lower()
