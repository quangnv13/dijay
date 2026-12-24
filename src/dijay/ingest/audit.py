"""Stage 1 Forensic Audio Audit: ffprobe, EBU R128, 4x True Peak, FFT cutoff, clipping & spectrogram."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly, welch

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.ingest.downloader import resolve_track_path
from dijay.models import SourceTier, TrackAudit, TrackMeta, atomic_write_json

LOSSLESS_CODECS = {
    "pcm_s16le",
    "pcm_s24le",
    "pcm_s32le",
    "pcm_f32le",
    "pcm_f64le",
    "pcm_s16be",
    "pcm_s24be",
    "flac",
    "alac",
    "wavpack",
}

_LRA_RE = re.compile(r"LRA:\s+([-\d.]+)\s+LU")


def probe_raw_audio(raw_path: Path) -> dict[str, Any]:
    """Inspect raw audio container/stream using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(raw_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise ValueError(f"No audio stream found in {raw_path}")

    codec_name = str(audio_stream.get("codec_name") or "unknown")
    sample_rate = int(audio_stream.get("sample_rate") or 44100)
    channels = int(audio_stream.get("channels") or 2)
    bits_raw = audio_stream.get("bits_per_raw_sample") or audio_stream.get("bits_per_sample") or 0
    bit_depth = int(bits_raw) if bits_raw else 0
    bit_rate_raw = audio_stream.get("bit_rate") or fmt.get("bit_rate") or 0
    bitrate_kbps = float(bit_rate_raw) / 1000.0 if bit_rate_raw else 0.0
    duration_raw = fmt.get("duration") or audio_stream.get("duration") or 0.0
    duration_sec = float(duration_raw) if duration_raw else 0.0

    return {
        "codec": codec_name,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "bitrate_kbps": bitrate_kbps,
        "duration_sec": duration_sec,
    }


def decode_native_f32_stereo(raw_path: Path) -> np.ndarray:
    """Decode raw audio at native sample rate into stereo (N, 2) float32 numpy array."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(raw_path),
        "-vn",
        "-ac",
        "2",
        "-f",
        "f32le",
        "-c:a",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw_bytes = proc.stdout
    usable = (len(raw_bytes) // 8) * 8  # 2 channels * 4 bytes per float32
    if usable == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(raw_bytes[:usable], dtype=np.float32).reshape(-1, 2).copy()


def measure_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure 4x oversampled True Peak (dBTP) in bounded-RAM chunks."""
    if audio.size == 0:
        return -120.0
    n_samples = audio.shape[0]
    chunk_len = 44100 * 60  # 60s chunks
    pad = 256
    max_amp = 0.0

    for start in range(0, n_samples, chunk_len):
        end = min(n_samples, start + chunk_len)
        ctx_start = max(0, start - pad)
        ctx_end = min(n_samples, end + pad)
        chunk = audio[ctx_start:ctx_end]
        up = resample_poly(chunk, oversample, 1, axis=0)
        trim_left = (start - ctx_start) * oversample
        trim_right = trim_left + (end - start) * oversample
        core = up[trim_left:trim_right]
        chunk_max = float(np.max(np.abs(core))) if core.size else 0.0
        if chunk_max > max_amp:
            max_amp = chunk_max

    return float(20.0 * math.log10(max(max_amp, 1e-12)))


def measure_integrated_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Measure EBU R128 integrated loudness (LUFS) via pyloudnorm."""
    if audio.size == 0:
        return -70.0
    min_samples = int(0.4 * sample_rate) + 1
    buf = audio
    if buf.shape[0] < min_samples:
        pad = np.zeros((min_samples - buf.shape[0], buf.shape[1]), dtype=np.float32)
        buf = np.vstack([buf, pad])
    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(buf))
    if not math.isfinite(lufs):
        return -70.0
    return lufs


def measure_lra_lu(raw_path: Path) -> float:
    """Measure Loudness Range (LRA, LU) using ffmpeg ebur128 filter."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-i",
        str(raw_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    matches = _LRA_RE.findall(proc.stderr or "")
    if not matches:
        return 0.0
    try:
        return float(matches[-1])
    except ValueError:
        return 0.0


def compute_spectral_cutoff_hz(audio: np.ndarray, sample_rate: int) -> float:
    """
    Compute 99.5% energy rolloff frequency over [4000 Hz, min(sr/2, 24000 Hz)]
    on summed L+R Welch PSD of top-20% RMS active 1s windows (with full-band fallback).
    """
    if audio.shape[0] < 64:
        return 0.0

    win_len = sample_rate
    hop_len = max(1, sample_rate // 2)
    windows: list[np.ndarray] = []

    if audio.shape[0] < win_len:
        windows.append(audio)
    else:
        rms_list: list[tuple[float, np.ndarray]] = []
        for start in range(0, audio.shape[0] - win_len + 1, hop_len):
            w = audio[start : start + win_len]
            rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
            if rms > 1e-5:
                rms_list.append((rms, w))
        if not rms_list:
            windows.append(audio)
        else:
            rms_list.sort(key=lambda item: item[0], reverse=True)
            top_k = max(1, int(math.ceil(0.20 * len(rms_list))))
            windows = [w for _, w in rms_list[:top_k]]

    pxx_acc: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for w in windows:
        nperseg = min(4096, w.shape[0])
        noverlap = min(2048, nperseg // 2)
        f, pxx_l = welch(
            w[:, 0], fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        _, pxx_r = welch(
            w[:, 1], fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        pxx = pxx_l + pxx_r
        if pxx_acc is None:
            pxx_acc = pxx
            freqs = f
        else:
            pxx_acc = pxx_acc + pxx

    assert pxx_acc is not None and freqs is not None
    pxx_mean = pxx_acc / float(len(windows))
    max_freq = min(sample_rate / 2.0, 24000.0)

    full_mask = (freqs >= 0.0) & (freqs <= max_freq)
    full_power = float(np.sum(pxx_mean[full_mask]))
    if full_power <= 0.0:
        return 0.0

    high_mask = (freqs >= 4000.0) & (freqs <= max_freq)
    high_power = float(np.sum(pxx_mean[high_mask]))
    if high_power < 1e-10 * full_power:
        band_mask = full_mask
    else:
        band_mask = high_mask

    band_freqs = freqs[band_mask]
    band_pxx = pxx_mean[band_mask]
    total_band_power = float(np.sum(band_pxx))
    if total_band_power <= 0.0 or band_freqs.size == 0:
        return 0.0

    cdf = np.cumsum(band_pxx) / total_band_power
    idx = int(np.searchsorted(cdf, 0.995, side="left"))
    idx = min(idx, len(band_freqs) - 1)
    if idx == 0:
        return float(band_freqs[0])

    # Linear interpolation between idx-1 and idx
    c0 = float(cdf[idx - 1])
    c1 = float(cdf[idx])
    if c1 > c0:
        frac = (0.995 - c0) / (c1 - c0)
        frac = max(0.0, min(1.0, frac))
        return float(band_freqs[idx - 1] + frac * (band_freqs[idx] - band_freqs[idx - 1]))
    return float(band_freqs[idx])


def detect_hard_clipping(
    audio: np.ndarray,
    min_consecutive: int = 3,
    amp_threshold: float = 0.99,
    diff_threshold: float = 2e-4,
) -> tuple[int, int, float]:
    """
    Detect runs of >= min_consecutive flat-top samples where |x| >= amp_threshold
    and |dx| <= diff_threshold. Returns (events, total_clipped_samples, ratio).
    """
    if audio.shape[0] < min_consecutive:
        return 0, 0, 0.0

    events = 0
    clipped_samples = 0
    min_pairs = max(1, min_consecutive - 1)

    for ch_idx in range(audio.shape[1]):
        ch = audio[:, ch_idx]
        pair_flat = (
            (np.abs(ch[:-1]) >= amp_threshold)
            & (np.abs(ch[1:]) >= amp_threshold)
            & (np.abs(np.diff(ch)) <= diff_threshold)
        )
        if not np.any(pair_flat):
            continue
        padded = np.concatenate(([False], pair_flat, [False]))
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        for s, e in zip(starts, ends):
            pair_len = int(e - s)
            if pair_len >= min_pairs:
                events += 1
                clipped_samples += pair_len + 1

    total_samples = max(1, audio.shape[0] * audio.shape[1])
    ratio = float(clipped_samples) / float(total_samples)
    return events, clipped_samples, ratio


def _is_high_bitrate_lossy(codec: str, bitrate_kbps: float, format_id: str | None) -> bool:
    c = codec.lower()
    if c == "mp3" and bitrate_kbps >= 300.0:
        return True
    if c == "aac" and (bitrate_kbps >= 240.0 or format_id == "141"):
        return True
    if c == "opus" and (bitrate_kbps >= 240.0 or format_id == "774"):
        return True
    return False


def classify_source_tier(
    codec: str,
    bitrate_kbps: float,
    format_id: str | None,
    cutoff_hz: float,
    settings: DijaySettings,
    force_apollo: bool = False,
) -> tuple[SourceTier, bool, bool, bool, list[str]]:
    """Classify track quality tier, Apollo requirement, and fake-lossless/fake-320 flags."""
    warnings: list[str] = []
    warning_fake_lossless = False
    warning_fake_320 = False
    c = codec.lower()

    if c in LOSSLESS_CODECS:
        if cutoff_hz >= settings.lossless_cutoff_hz:
            tier = SourceTier.LOSSLESS_VERIFIED
            needs_apollo = False
        elif cutoff_hz < settings.high_320_cutoff_hz:
            tier = SourceTier.LOSSY_STREAM
            needs_apollo = True
            warning_fake_lossless = True
            warnings.append(
                f"Fake lossless suspected: {codec} spectral cutoff {cutoff_hz:.0f} Hz < "
                f"{settings.high_320_cutoff_hz:.0f} Hz"
            )
        else:
            tier = SourceTier.HIGH_320_VERIFIED
            needs_apollo = False
    elif _is_high_bitrate_lossy(c, bitrate_kbps, format_id):
        if cutoff_hz >= settings.high_320_cutoff_hz:
            tier = SourceTier.HIGH_320_VERIFIED
            needs_apollo = False
        else:
            tier = SourceTier.LOSSY_STREAM
            needs_apollo = True
            warning_fake_320 = True
            warnings.append(
                f"Fake 320/256 suspected: {codec} {bitrate_kbps:.0f}kbps cutoff {cutoff_hz:.0f} Hz < "
                f"{settings.high_320_cutoff_hz:.0f} Hz"
            )
    else:
        tier = SourceTier.LOSSY_STREAM
        needs_apollo = True

    if force_apollo:
        needs_apollo = True

    return tier, needs_apollo, warning_fake_lossless, warning_fake_320, warnings


def generate_spectrogram(raw_path: Path, out_png: Path) -> None:
    """Render 1280x720 spectrogram PNG with legend via ffmpeg showspectrumpic."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_name(f".{out_png.name}.tmp.png")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(raw_path),
        "-lavfi",
        "showspectrumpic=s=1280x720:legend=1",
        str(tmp_png),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        tmp_png.replace(out_png)
    except Exception:
        tmp_png.unlink(missing_ok=True)
        raise


def audit_track(
    paths: ProjectPaths,
    meta: TrackMeta,
    settings: DijaySettings | None = None,
    force_apollo: bool = False,
    force: bool = False,
) -> TrackAudit:
    """Run complete forensic audit for a single track and cache under cache/<sha256>/."""
    cfg = settings or get_settings()
    cache_dir = paths.cache_for(meta.sha256)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audit_json_path = paths.audit_json_for(meta.sha256)
    spectrogram_path = paths.spectrogram_for(meta.sha256)

    if not force and audit_json_path.exists() and spectrogram_path.exists():
        cached = TrackAudit.model_validate_json(audit_json_path.read_text(encoding="utf-8"))
        if cached.force_apollo == force_apollo and cached.track_id == meta.track_id:
            return cached
        # Update track_id / force_apollo if reused across projects or flags
        updated = cached.model_copy(
            update={
                "track_id": meta.track_id,
                "raw_path": meta.raw_path,
                "force_apollo": force_apollo,
                "needs_apollo": True if force_apollo else cached.needs_apollo,
            }
        )
        atomic_write_json(audit_json_path, updated)
        return updated

    raw_path = resolve_track_path(paths, meta.raw_path)
    probe = probe_raw_audio(raw_path)
    audio_f32 = decode_native_f32_stereo(raw_path)

    sr = int(probe["sample_rate_hz"])
    true_peak_dbtp = measure_true_peak_dbtp(audio_f32, oversample=4)
    integrated_lufs = measure_integrated_lufs(audio_f32, sr)
    lra_lu = measure_lra_lu(raw_path)
    cutoff_hz = compute_spectral_cutoff_hz(audio_f32, sr)

    clip_events, clip_samples, clip_ratio = detect_hard_clipping(
        audio_f32,
        min_consecutive=cfg.clipping_consecutive_samples,
    )
    warning_clipping = (
        true_peak_dbtp > cfg.clipping_true_peak_warn_dbtp
        or clip_samples >= cfg.clipping_consecutive_samples
    )

    effective_bitrate = float(probe["bitrate_kbps"] or meta.abr_kbps or 0.0)
    (
        tier,
        needs_apollo,
        warning_fake_lossless,
        warning_fake_320,
        warnings,
    ) = classify_source_tier(
        codec=str(probe["codec"]),
        bitrate_kbps=effective_bitrate,
        format_id=meta.format_id,
        cutoff_hz=cutoff_hz,
        settings=cfg,
        force_apollo=force_apollo,
    )

    if true_peak_dbtp > cfg.clipping_true_peak_warn_dbtp:
        warnings.append(f"Hot true peak {true_peak_dbtp:+.2f} dBTP (> +{cfg.clipping_true_peak_warn_dbtp:.1f})")
    if clip_samples >= cfg.clipping_consecutive_samples:
        warnings.append(
            f"Hard-clipping detected: {clip_events} event(s), {clip_samples} sample(s)"
        )

    generate_spectrogram(raw_path, spectrogram_path)

    try:
        spec_rel = str(spectrogram_path.relative_to(paths.root))
    except ValueError:
        spec_rel = str(spectrogram_path)

    audit = TrackAudit(
        track_id=meta.track_id,
        sha256=meta.sha256,
        source_type=meta.source_type,
        source_tier=tier,
        needs_apollo=needs_apollo,
        force_apollo=force_apollo,
        codec=str(probe["codec"]),
        container_ext=meta.original_ext,
        format_id=meta.format_id,
        sample_rate_hz=sr,
        channels=int(probe["channels"]),
        bit_depth=int(probe["bit_depth"]),
        bitrate_kbps=effective_bitrate,
        duration_sec=float(probe["duration_sec"] or meta.duration_sec or 0.0),
        spectral_cutoff_hz=cutoff_hz,
        integrated_lufs=integrated_lufs,
        lra_lu=lra_lu,
        true_peak_dbtp=true_peak_dbtp,
        hard_clip_ratio=clip_ratio,
        hard_clip_events=clip_events,
        hard_clip_samples=clip_samples,
        warning_clipping=warning_clipping,
        warning_fake_lossless=warning_fake_lossless,
        warning_fake_320=warning_fake_320,
        warnings=warnings,
        raw_path=meta.raw_path,
        spectrogram_path=spec_rel,
    )
    atomic_write_json(audit_json_path, audit)
    return audit
