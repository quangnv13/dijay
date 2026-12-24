#!/usr/bin/env python3
"""Reproducible Opus-vs-Lossless Benchmark for dijay Stage 1 Audit & Stage 2 Apollo Restoration.

Synthesizes a deterministic 14-second 44.1 kHz stereo club-groove lossless reference
(24-bit WAV) with sub-bass (50-90 Hz), four-on-the-floor kick, harmonic supersaw
chords/lead extending above 21 kHz, and crisp stereo hi-hats/claps (8-21.5 kHz).
Encodes the reference to lossy Opus via ``ffmpeg -c:a libopus``, runs both streams
through ``dijay.ingest.audit`` and ``dijay.ingest.decoder`` (float32 44.1 kHz,
-4.0 dBTP headroom), restores the lossy Opus stream using real
``dijay.ai.apollo.restore_with_apollo``, compensates codec priming delay via
cross-correlation, loudness-matches via EBU R128 LUFS, computes objective spectral
metrics, exports 16-bit comparison WAV clips, and renders a 3-panel spectrogram.

Run on CPU without mutating pyproject.toml / uv.lock:
    uv run --no-sync --with "torch>=2.4,<2.6" \\
      --index https://download.pytorch.org/whl/cpu \\
      --index-strategy unsafe-best-match \\
      python scripts/benchmark_opus_restoration.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dijay.ai.apollo import resolve_apollo_checkpoint, restore_with_apollo  # noqa: E402
from dijay.config import DijaySettings, ProjectPaths  # noqa: E402
from dijay.ingest.audit import (  # noqa: E402
    audit_track,
    compute_spectral_cutoff_hz,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
)
from dijay.ingest.decoder import decode_track  # noqa: E402
from dijay.models import SourceType, TrackMeta  # noqa: E402

SAMPLE_RATE = 44100
DURATION_SEC = 14.0
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_SEC))
BPM = 136.0
BEAT_SEC = 60.0 / BPM
SEED = 20261224


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bandlimited_saw_note(
    freq_hz: float,
    n_samples: int,
    sr: int = SAMPLE_RATE,
    max_freq_hz: float = 21300.0,
    phase0: float = 0.0,
) -> np.ndarray:
    """Synthesize a band-limited additive sawtooth waveform with harmonics up to max_freq_hz."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    max_k = max(2, int(max_freq_hz // freq_hz))
    ks = np.arange(1, max_k + 1, dtype=np.float64)
    amps = 1.0 / (ks ** 0.78)
    amps /= np.sqrt(np.sum(amps ** 2))
    two_pi_f = 2.0 * math.pi * freq_hz
    out = np.zeros(n_samples, dtype=np.float64)
    batch = 32
    for i in range(0, len(ks), batch):
        kb = ks[i : i + batch, None]
        ab = amps[i : i + batch, None]
        phases = kb * (two_pi_f * t[None, :] + phase0)
        out += np.sum(ab * np.sin(phases), axis=0)
    return out


def synthesize_club_groove_reference() -> np.ndarray:
    """Generate a deterministic 14s 44.1 kHz stereo club-groove lossless reference."""
    rng = np.random.default_rng(SEED)
    audio = np.zeros((N_SAMPLES, 2), dtype=np.float64)

    chord_roots_hz = [55.0, 87.31, 65.41, 49.0]  # A1, F2, C2, G1 (50-90 Hz sub range)
    n_beats = int(DURATION_SEC / BEAT_SEC) + 1

    # 1. Four-on-the-floor Kick (punchy pitch-swept body + HF transient click)
    kick_len = int(0.24 * SAMPLE_RATE)
    tk = np.arange(kick_len, dtype=np.float64) / SAMPLE_RATE
    f_inst = 48.0 + 135.0 * np.exp(-tk / 0.028)
    kick_body = np.sin(2.0 * math.pi * np.cumsum(f_inst) / SAMPLE_RATE) * np.exp(-tk / 0.095)
    sos_click = butter(4, [2500.0, 18500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    kick_click = sosfilt(sos_click, rng.standard_normal(kick_len)) * np.exp(-tk / 0.004) * 0.35
    kick = np.tanh(1.5 * kick_body) * 0.72 + kick_click

    # Off-beat Sub-Bass (50-90 Hz fundamental + 2nd/3rd harmonics)
    bass_len = int(0.21 * SAMPLE_RATE)
    tb = np.arange(bass_len, dtype=np.float64) / SAMPLE_RATE
    bass_env = (1.0 - np.exp(-tb / 0.006)) * np.exp(-tb / 0.11)

    for b in range(n_beats):
        pos = int(round(b * BEAT_SEC * SAMPLE_RATE))
        if pos < N_SAMPLES:
            end = min(N_SAMPLES, pos + kick_len)
            seg = kick[: end - pos]
            audio[pos:end, 0] += seg
            audio[pos:end, 1] += seg

        off_pos = int(round((b + 0.5) * BEAT_SEC * SAMPLE_RATE))
        if off_pos < N_SAMPLES:
            f0 = chord_roots_hz[(b // 4) % len(chord_roots_hz)]
            b_wave = (
                0.80 * np.sin(2.0 * math.pi * f0 * tb)
                + 0.25 * np.sin(2.0 * math.pi * (2.0 * f0) * tb)
                + 0.08 * np.sin(2.0 * math.pi * (3.0 * f0) * tb)
            ) * bass_env * 0.62
            end = min(N_SAMPLES, off_pos + bass_len)
            seg = b_wave[: end - off_pos]
            audio[off_pos:end, 0] += seg
            audio[off_pos:end, 1] += seg

    # 2. Broadband Supersaw Chords + Club Lead (harmonics up to 21.3 kHz)
    chords = [
        [220.0, 261.63, 329.63, 440.0],   # Am
        [174.61, 220.0, 261.63, 349.23],  # F
        [261.63, 329.63, 392.0, 523.25],  # C
        [196.0, 246.94, 293.66, 392.0],   # G
    ]
    detune_cents = [-14.0, -5.0, 0.0, 5.0, 14.0]
    pan_lr = [(0.9, 0.3), (0.7, 0.6), (0.5, 0.5), (0.6, 0.7), (0.3, 0.9)]
    lead_motif = [880.0, 1046.5, 1318.5, 1174.66, 880.0, 783.99, 659.25, 783.99]

    n_bars = int(math.ceil(n_beats / 4))
    for bar in range(n_bars):
        pos = int(round(bar * 4 * BEAT_SEC * SAMPLE_RATE))
        if pos >= N_SAMPLES:
            break
        dur = min(N_SAMPLES - pos, int(round(4 * BEAT_SEC * SAMPLE_RATE)))
        t_bar = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
        sidechain = 0.25 + 0.75 * (1.0 - np.exp(-((t_bar / BEAT_SEC) % 1.0) / 0.16))
        fade = np.minimum(1.0, np.arange(dur) / 200.0) * np.minimum(
            1.0, (dur - np.arange(dur)) / 200.0
        )
        env = sidechain * fade

        cl = np.zeros(dur, dtype=np.float64)
        cr = np.zeros(dur, dtype=np.float64)
        for note_hz in chords[bar % len(chords)]:
            for d_cents, (gl, gr) in zip(detune_cents, pan_lr):
                f = note_hz * (2.0 ** (d_cents / 1200.0))
                w = _bandlimited_saw_note(
                    f,
                    dur,
                    max_freq_hz=21200.0,
                    phase0=float(rng.uniform(0.0, 2.0 * math.pi)),
                )
                cl += w * gl
                cr += w * gr

        eighth = max(1, int(round(0.5 * BEAT_SEC * SAMPLE_RATE)))
        for idx in range(8):
            lp = idx * eighth
            if lp >= dur:
                break
            ld = min(dur - lp, eighth)
            lf = lead_motif[(bar * 2 + idx) % len(lead_motif)]
            tl = np.arange(ld, dtype=np.float64) / SAMPLE_RATE
            le = (1.0 - np.exp(-tl / 0.004)) * np.exp(-tl / 0.18)
            lw1 = _bandlimited_saw_note(lf * 0.997, ld, max_freq_hz=21300.0)
            lw2 = _bandlimited_saw_note(lf * 1.003, ld, max_freq_hz=21300.0)
            cl[lp : lp + ld] += (0.8 * lw1 + 0.4 * lw2) * le * 1.65
            cr[lp : lp + ld] += (0.4 * lw1 + 0.8 * lw2) * le * 1.65

        audio[pos : pos + dur, 0] += cl * env * 0.08
        audio[pos : pos + dur, 1] += cr * env * 0.08

    # 3. Crisp Stereo Hi-Hats (9.5-21.5 kHz) & Stereo Claps (beats 2 & 4)
    sos_hat = butter(4, 9500.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_clap = butter(4, [1200.0, 19500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")

    n_16ths = int(DURATION_SEC / (BEAT_SEC / 4.0)) + 1
    for s16 in range(n_16ths):
        pos = int(round(s16 * (BEAT_SEC / 4.0) * SAMPLE_RATE))
        if pos >= N_SAMPLES:
            break
        is_off = (s16 % 4) == 2
        dur = min(N_SAMPLES - pos, int((0.09 if is_off else 0.03) * SAMPLE_RATE))
        th = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
        henv = np.exp(-th / (0.025 if is_off else 0.009)) * (0.12 if is_off else 0.07)
        audio[pos : pos + dur, 0] += sosfilt(sos_hat, rng.standard_normal(dur)) * henv
        audio[pos : pos + dur, 1] += sosfilt(sos_hat, rng.standard_normal(dur)) * henv

    clap_dur = int(0.16 * SAMPLE_RATE)
    for b in range(n_beats):
        if b % 2 == 1:
            pos = int(round(b * BEAT_SEC * SAMPLE_RATE))
            if pos >= N_SAMPLES:
                break
            dur = min(N_SAMPLES - pos, clap_dur)
            tc = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
            burst = (
                np.exp(-tc / 0.008)
                + 0.7 * np.exp(-np.maximum(0.0, tc - 0.011) / 0.008) * (tc >= 0.011)
                + 0.5 * np.exp(-np.maximum(0.0, tc - 0.022) / 0.042) * (tc >= 0.022)
            )
            audio[pos : pos + dur, 0] += sosfilt(sos_clap, rng.standard_normal(dur)) * burst * 0.14
            audio[pos : pos + dur, 1] += sosfilt(sos_clap, rng.standard_normal(dur)) * burst * 0.14

    # Soft master glue & normalize to -1.0 dBTP
    audio = np.tanh(audio * 1.15)
    peak = float(np.max(np.abs(audio)))
    target_peak = 10.0 ** (-1.0 / 20.0)
    audio = audio * (target_peak / max(peak, 1e-12))
    return audio.astype(np.float32)


def _find_priming_offset(ref: np.ndarray, test: np.ndarray, max_lag: int = 4096) -> int:
    """Estimate sample offset between reference and decoded codec stream via cross-correlation."""
    win = min(ref.shape[0], test.shape[0], SAMPLE_RATE * 4)
    r_m = ref[:win].mean(axis=1).astype(np.float64)
    t_m = test[:win].mean(axis=1).astype(np.float64)
    best_lag = 0
    best_corr = -1e30
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a = r_m[: win - lag]
            b = t_m[lag:win]
        else:
            a = r_m[-lag:win]
            b = t_m[: win + lag]
        c = float(np.dot(a, b))
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return best_lag


def _apply_offset(ref: np.ndarray, test: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag >= 0:
        n = min(ref.shape[0], test.shape[0] - lag)
        return ref[:n], test[lag : lag + n]
    n = min(ref.shape[0] + lag, test.shape[0])
    return ref[-lag : -lag + n], test[:n]


def _loudness_match_lufs(ref: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Match test audio integrated LUFS to ref audio integrated LUFS."""
    lufs_ref = measure_integrated_lufs(ref, SAMPLE_RATE)
    lufs_test = measure_integrated_lufs(test, SAMPLE_RATE)
    gain_db = lufs_ref - lufs_test
    gain_lin = 10.0 ** (gain_db / 20.0)
    matched = (test.astype(np.float64) * gain_lin).astype(np.float32)
    return matched, float(lufs_ref), float(gain_db)


def _stft_mag(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    win = np.hanning(n_fft).astype(np.float64)
    n_frames = 1 + (x.shape[0] - n_fft) // hop
    mags = []
    for ch in range(2):
        sig = x[:, ch].astype(np.float64)
        frames = np.lib.stride_tricks.sliding_window_view(sig, n_fft)[::hop][:n_frames]
        spec = np.fft.rfft(frames * win[None, :], axis=1)
        mags.append(np.abs(spec))
    return np.stack(mags, axis=0)


def compute_objective_metrics(
    ref: np.ndarray,
    opus: np.ndarray,
    apollo: np.ndarray,
) -> dict[str, Any]:
    """Compute HF LSD, Full-Band LSD, 14-21 kHz Energy Recovery, Spectral Cutoff, and MRSTFT Loss."""
    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    mr = _stft_mag(ref, n_fft, hop)
    mo = _stft_mag(opus, n_fft, hop)
    ma = _stft_mag(apollo, n_fft, hop)

    eps = 1e-7
    log_r = 20.0 * np.log10(np.maximum(mr, eps))
    log_o = 20.0 * np.log10(np.maximum(mo, eps))
    log_a = 20.0 * np.log10(np.maximum(ma, eps))

    hf_mask = (freqs >= 12000.0) & (freqs <= 21000.0)
    fb_mask = (freqs >= 50.0) & (freqs <= 21000.0)

    hf_lsd_opus = float(np.mean(np.sqrt(np.mean((log_r[:, :, hf_mask] - log_o[:, :, hf_mask]) ** 2, axis=-1))))
    hf_lsd_apollo = float(np.mean(np.sqrt(np.mean((log_r[:, :, hf_mask] - log_a[:, :, hf_mask]) ** 2, axis=-1))))
    hf_lsd_reduction_pct = (hf_lsd_opus - hf_lsd_apollo) / max(hf_lsd_opus, 1e-12) * 100.0

    fb_lsd_opus = float(np.mean(np.sqrt(np.mean((log_r[:, :, fb_mask] - log_o[:, :, fb_mask]) ** 2, axis=-1))))
    fb_lsd_apollo = float(np.mean(np.sqrt(np.mean((log_r[:, :, fb_mask] - log_a[:, :, fb_mask]) ** 2, axis=-1))))
    fb_lsd_reduction_pct = (fb_lsd_opus - fb_lsd_apollo) / max(fb_lsd_opus, 1e-12) * 100.0

    e14_mask = (freqs >= 14000.0) & (freqs <= 21000.0)
    ref_e14 = float(np.sum(mr[:, :, e14_mask] ** 2))
    opus_e14_ratio = float(np.sum(mo[:, :, e14_mask] ** 2)) / max(ref_e14, 1e-12)
    apollo_e14_ratio = float(np.sum(ma[:, :, e14_mask] ** 2)) / max(ref_e14, 1e-12)
    hf_energy_recovery_pct = (apollo_e14_ratio - opus_e14_ratio) / max(1.0 - opus_e14_ratio, 1e-9) * 100.0

    cutoff_ref_hz = compute_spectral_cutoff_hz(ref, SAMPLE_RATE)
    cutoff_opus_hz = compute_spectral_cutoff_hz(opus, SAMPLE_RATE)
    cutoff_apollo_hz = compute_spectral_cutoff_hz(apollo, SAMPLE_RATE)
    cutoff_recovery_pct = (
        (cutoff_apollo_hz - cutoff_opus_hz) / max(cutoff_ref_hz - cutoff_opus_hz, 1e-9) * 100.0
    )

    mrstft_opus = 0.0
    mrstft_apollo = 0.0
    resolutions = [(512, 128), (1024, 256), (2048, 512)]
    for nf, hp in resolutions:
        sr_m = _stft_mag(ref, nf, hp)
        so_m = _stft_mag(opus, nf, hp)
        sa_m = _stft_mag(apollo, nf, hp)
        sc_o = float(np.linalg.norm(sr_m - so_m)) / max(float(np.linalg.norm(sr_m)), 1e-12)
        sc_a = float(np.linalg.norm(sr_m - sa_m)) / max(float(np.linalg.norm(sr_m)), 1e-12)
        lm_o = float(np.mean(np.abs(np.log(np.maximum(sr_m, 1e-6)) - np.log(np.maximum(so_m, 1e-6)))))
        lm_a = float(np.mean(np.abs(np.log(np.maximum(sr_m, 1e-6)) - np.log(np.maximum(sa_m, 1e-6)))))
        mrstft_opus += (sc_o + lm_o) / len(resolutions)
        mrstft_apollo += (sc_a + lm_a) / len(resolutions)
    mrstft_reduction_pct = (mrstft_opus - mrstft_apollo) / max(mrstft_opus, 1e-12) * 100.0

    return {
        "hf_lsd_12_21khz_db": {
            "opus": round(hf_lsd_opus, 4),
            "apollo_restored": round(hf_lsd_apollo, 4),
            "reduction_pct": round(hf_lsd_reduction_pct, 2),
        },
        "full_band_lsd_50hz_21khz_db": {
            "opus": round(fb_lsd_opus, 4),
            "apollo_restored": round(fb_lsd_apollo, 4),
            "reduction_pct": round(fb_lsd_reduction_pct, 2),
        },
        "hf_energy_14_21khz_ratio": {
            "lossless_ref": 1.0,
            "opus": round(opus_e14_ratio, 4),
            "apollo_restored": round(apollo_e14_ratio, 4),
            "recovery_toward_ref_pct": round(hf_energy_recovery_pct, 2),
        },
        "spectral_cutoff_99_5pct_hz": {
            "lossless_ref": round(cutoff_ref_hz, 1),
            "opus": round(cutoff_opus_hz, 1),
            "apollo_restored": round(cutoff_apollo_hz, 1),
            "recovery_toward_ref_pct": round(cutoff_recovery_pct, 2),
        },
        "multi_resolution_stft_loss": {
            "opus": round(mrstft_opus, 4),
            "apollo_restored": round(mrstft_apollo, 4),
            "reduction_pct": round(mrstft_reduction_pct, 2),
        },
    }


def render_three_panel_spectrogram(
    ref: np.ndarray,
    opus: np.ndarray,
    apollo: np.ndarray,
    metrics: dict[str, Any],
    out_png: Path,
    bitrate: str,
) -> None:
    """Render a clean 3-panel spectrogram comparing Lossless Ref, Lossy Opus, and Apollo Restored."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE) / 1000.0
    duration = ref.shape[0] / SAMPLE_RATE

    def _spec_db(x: np.ndarray) -> np.ndarray:
        mono = x.mean(axis=1)
        m = _stft_mag(np.stack([mono, mono], axis=1), n_fft, hop)[0]
        db = 20.0 * np.log10(np.maximum(m, 1e-6))
        return db.T

    s_ref = _spec_db(ref)
    s_opus = _spec_db(opus)
    s_apollo = _spec_db(apollo)
    vmax = float(np.percentile(s_ref, 99.5))
    vmin = vmax - 90.0

    cut_ref = metrics["spectral_cutoff_99_5pct_hz"]["lossless_ref"] / 1000.0
    cut_opus = metrics["spectral_cutoff_99_5pct_hz"]["opus"] / 1000.0
    cut_apollo = metrics["spectral_cutoff_99_5pct_hz"]["apollo_restored"] / 1000.0
    hf_red = metrics["hf_lsd_12_21khz_db"]["reduction_pct"]
    fb_red = metrics["full_band_lsd_50hz_21khz_db"]["reduction_pct"]
    mr_red = metrics["multi_resolution_stft_loss"]["reduction_pct"]

    plt.rcParams.update(
        {
            "figure.facecolor": "#09090b",
            "axes.facecolor": "#111115",
            "axes.edgecolor": "#27272a",
            "axes.labelcolor": "#e4e4e7",
            "text.color": "#f4f4f5",
            "xtick.color": "#a1a1aa",
            "ytick.color": "#a1a1aa",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), sharey=True, constrained_layout=True)
    panels = [
        (
            axes[0],
            s_ref,
            f"1. Lossless Reference (24-bit / 44.1 kHz)\n99.5% Cutoff: {cut_ref:.1f} kHz",
            cut_ref,
            "#34d399",
        ),
        (
            axes[1],
            s_opus,
            f"2. Lossy Opus Stream ({bitrate} SWB)\n99.5% Cutoff: {cut_opus:.1f} kHz",
            cut_opus,
            "#fbbf24",
        ),
        (
            axes[2],
            s_apollo,
            f"3. Opus + Apollo Universal Restored\n99.5% Cutoff: {cut_apollo:.1f} kHz (HF LSD -{hf_red:.1f}%)",
            cut_apollo,
            "#22d3ee",
        ),
    ]

    im = None
    for ax, spec, title, cutoff_khz, line_color in panels:
        im = ax.imshow(
            spec,
            origin="lower",
            aspect="auto",
            extent=[0.0, duration, freqs[0], freqs[-1]],
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.axhline(cutoff_khz, color=line_color, linestyle="--", linewidth=1.4, alpha=0.9)
        ax.axhline(12.0, color="#71717a", linestyle=":", linewidth=0.9, alpha=0.65)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_ylim(0.0, 22.05)

    axes[0].set_ylabel("Frequency (kHz)", fontsize=10)
    if im is not None:
        cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
        cbar.set_label("Magnitude (dB)", fontsize=9.5)

    fig.suptitle(
        f"dijay Stage 2 AI Restoration — Lossy Opus ({bitrate}) vs Apollo Universal "
        f"| Full-Band LSD -{fb_red:.1f}% | MR-STFT -{mr_red:.1f}%",
        fontsize=12.5,
        fontweight="bold",
    )

    tmp_png = out_png.with_name(f".{out_png.name}.tmp.png")
    fig.savefig(tmp_png, dpi=180)
    plt.close(fig)
    tmp_png.replace(out_png)


def run_benchmark(
    audio_out_dir: Path,
    assets_out_dir: Path,
    bitrate: str = "64k",
    opus_cutoff_hz: int = 12000,
    device: str = "auto",
) -> dict[str, Any]:
    """Execute full reproducible Opus-vs-Apollo benchmark and write deliverables."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run Apollo Universal restoration in this benchmark. "
            "Run via: `uv run --no-sync --with \"torch>=2.4,<2.6\" "
            "--index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match "
            "python scripts/benchmark_opus_restoration.py`"
        ) from exc

    ckpt_path = resolve_apollo_checkpoint()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Apollo checkpoint not found at {ckpt_path}. "
            "Ensure `models/apollo/apollo_model_uni.ckpt` exists or Hugging Face download succeeds."
        )

    audio_out_dir.mkdir(parents=True, exist_ok=True)
    assets_out_dir.mkdir(parents=True, exist_ok=True)

    ref_raw_audio = synthesize_club_groove_reference()

    with tempfile.TemporaryDirectory(prefix="dijay_opus_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        raw_ref_wav = tmp_root / "lossless_ref_24bit.wav"
        sf.write(str(raw_ref_wav), ref_raw_audio, SAMPLE_RATE, subtype="PCM_24")

        raw_opus_file = tmp_root / f"stream_{bitrate}.opus"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(raw_ref_wav),
                "-c:a",
                "libopus",
                "-b:a",
                bitrate,
                "-cutoff",
                str(opus_cutoff_hz),
                str(raw_opus_file),
            ],
            check=True,
        )

        settings = DijaySettings(projects_dir=tmp_root / "projects")
        paths = ProjectPaths(root=settings.projects_dir / "opus_benchmark")
        paths.ensure_dirs()

        # Copy into project raw/ and run Stage 1 Audit + Float32 -4 dBTP Decoder
        ref_rel = "raw/lossless_ref.wav"
        (paths.root / ref_rel).write_bytes(raw_ref_wav.read_bytes())
        ref_meta = TrackMeta(
            track_id="bench_lossless_ref",
            source_url_or_path=str(raw_ref_wav),
            source_type=SourceType.LOCAL,
            extractor="local",
            original_ext="wav",
            title="Synthetic Club Groove (Lossless Reference)",
            duration_sec=DURATION_SEC,
            sha256=_sha256_file(paths.root / ref_rel),
            raw_path=ref_rel,
        )
        ref_audit = audit_track(paths, ref_meta, settings=settings)
        ref_audit = decode_track(paths, ref_meta, audit=ref_audit, settings=settings)

        opus_rel = f"raw/stream_{bitrate}.opus"
        (paths.root / opus_rel).write_bytes(raw_opus_file.read_bytes())
        opus_meta = TrackMeta(
            track_id=f"bench_opus_{bitrate}",
            source_url_or_path=str(raw_opus_file),
            source_type=SourceType.LOCAL,
            extractor="local",
            original_ext="opus",
            title=f"Synthetic Club Groove (Opus {bitrate})",
            duration_sec=DURATION_SEC,
            sha256=_sha256_file(paths.root / opus_rel),
            raw_path=opus_rel,
        )
        opus_audit = audit_track(paths, opus_meta, settings=settings)
        opus_audit = decode_track(paths, opus_meta, audit=opus_audit, settings=settings)

        if not opus_audit.needs_apollo:
            raise RuntimeError(
                f"Expected opus_audit.needs_apollo=True for {bitrate} Opus, got False "
                f"(tier={opus_audit.source_tier}, cutoff={opus_audit.spectral_cutoff_hz:.1f} Hz)"
            )

        apollo_wav = paths.apollo_wav_for(opus_meta.sha256)
        restore_with_apollo(
            input_wav=paths.root / opus_audit.decoded_path,
            output_wav=apollo_wav,
            settings=settings,
            checkpoint_path=ckpt_path,
            device=device,
            sha256=opus_meta.sha256,
        )

        ref_dec, _ = sf.read(str(paths.root / ref_audit.decoded_path), dtype="float32", always_2d=True)
        opus_dec, _ = sf.read(str(paths.root / opus_audit.decoded_path), dtype="float32", always_2d=True)
        apollo_dec, _ = sf.read(str(apollo_wav), dtype="float32", always_2d=True)

    # Compensate Opus codec priming delay via cross-correlation & loudness-match
    opus_offset = _find_priming_offset(ref_dec, opus_dec)
    apollo_offset = _find_priming_offset(ref_dec, apollo_dec)
    ref_o, opus_aligned = _apply_offset(ref_dec, opus_dec, opus_offset)
    ref_a, apollo_aligned = _apply_offset(ref_dec, apollo_dec, apollo_offset)

    n_common = min(ref_o.shape[0], ref_a.shape[0], opus_aligned.shape[0], apollo_aligned.shape[0])
    ref_eval = ref_o[:n_common]
    opus_matched, ref_lufs, opus_lufs_gain_db = _loudness_match_lufs(ref_eval, opus_aligned[:n_common])
    apollo_matched, _, apollo_lufs_gain_db = _loudness_match_lufs(ref_eval, apollo_aligned[:n_common])

    metrics = compute_objective_metrics(ref_eval, opus_matched, apollo_matched)

    # Verify Gate 2 invariant: all reported improvements must be strictly positive (> 0%)
    improvements = {
        "hf_lsd_reduction_pct": metrics["hf_lsd_12_21khz_db"]["reduction_pct"],
        "full_band_lsd_reduction_pct": metrics["full_band_lsd_50hz_21khz_db"]["reduction_pct"],
        "hf_energy_recovery_pct": metrics["hf_energy_14_21khz_ratio"]["recovery_toward_ref_pct"],
        "spectral_cutoff_recovery_pct": metrics["spectral_cutoff_99_5pct_hz"]["recovery_toward_ref_pct"],
        "mrstft_reduction_pct": metrics["multi_resolution_stft_loss"]["reduction_pct"],
    }
    for key, val in improvements.items():
        if val <= 0.0:
            raise RuntimeError(f"Benchmark improvement check failed: {key}={val} <= 0%")

    # Export compact playable 16-bit 44.1 kHz WAV comparison clips
    ref_clip = audio_out_dir / "sample_01_lossless_ref.wav"
    opus_clip = audio_out_dir / f"sample_02_opus_{bitrate}.wav"
    apollo_clip = audio_out_dir / "sample_03_opus_apollo_restored.wav"

    sf.write(str(ref_clip), np.clip(ref_eval, -0.999, 0.999), SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(opus_clip), np.clip(opus_matched, -0.999, 0.999), SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(apollo_clip), np.clip(apollo_matched, -0.999, 0.999), SAMPLE_RATE, subtype="PCM_16")

    spec_png = assets_out_dir / "opus-vs-apollo-spectrogram.png"
    render_three_panel_spectrogram(
        ref=ref_eval,
        opus=opus_matched,
        apollo=apollo_matched,
        metrics=metrics,
        out_png=spec_png,
        bitrate=bitrate,
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_rate_hz": SAMPLE_RATE,
        "duration_sec": round(n_common / SAMPLE_RATE, 3),
        "synthesis_bpm": BPM,
        "synthesis_seed": SEED,
        "apollo_checkpoint": str(ckpt_path),
        "opus_encoding": {
            "codec": "libopus",
            "bitrate": bitrate,
            "bandwidth_cutoff_hz": opus_cutoff_hz,
            "audit_source_tier": opus_audit.source_tier.value,
            "audit_needs_apollo": opus_audit.needs_apollo,
            "audit_raw_cutoff_hz": round(opus_audit.spectral_cutoff_hz, 1),
            "decoded_true_peak_dbtp": round(float(opus_audit.decoded_true_peak_dbtp or -4.0), 3),
        },
        "alignment_and_loudness": {
            "opus_priming_offset_samples": int(opus_offset),
            "apollo_priming_offset_samples": int(apollo_offset),
            "reference_integrated_lufs": round(ref_lufs, 3),
            "opus_loudness_match_gain_db": round(opus_lufs_gain_db, 4),
            "apollo_loudness_match_gain_db": round(apollo_lufs_gain_db, 4),
            "apollo_restored_true_peak_dbtp": round(measure_true_peak_dbtp(apollo_matched), 3),
        },
        "metrics": metrics,
        "artifacts": {
            "lossless_ref_wav": str(ref_clip),
            "opus_lossy_wav": str(opus_clip),
            "apollo_restored_wav": str(apollo_clip),
            "spectrogram_png": str(spec_png),
        },
    }

    metrics_json = audio_out_dir / "benchmark_metrics.json"
    metrics_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible Opus-vs-Lossless Apollo restoration benchmark."
    )
    parser.add_argument("--audio-dir", type=Path, default=Path("docs/audio"))
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--bitrate", type=str, default="64k")
    parser.add_argument("--cutoff-hz", type=int, default=12000)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    result = run_benchmark(
        audio_out_dir=args.audio_dir,
        assets_out_dir=args.assets_dir,
        bitrate=args.bitrate,
        opus_cutoff_hz=args.cutoff_hz,
        device=args.device,
    )
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
