"""Stage 5 Stem-Level Micro-Enhancement (headroom-preserving, float64 SOS IIR)."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Mapping

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfilt_zi

from dijay import CHANNELS, SAMPLE_RATE

_CHUNK_SAMPLES = SAMPLE_RATE * 60


def validate_stereo_f32(audio: np.ndarray, *, name: str = "audio") -> np.ndarray:
    """Validate `(2, N)` stereo buffer, sanitize NaN/Inf to 0.0, and return `np.float32`."""
    if not isinstance(audio, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(audio).__name__}")
    if audio.ndim != 2 or audio.shape[0] != CHANNELS:
        raise ValueError(f"{name} must have shape ({CHANNELS}, N), got {audio.shape}")
    if audio.shape[1] == 0:
        return np.zeros((CHANNELS, 0), dtype=np.float32)

    if np.issubdtype(audio.dtype, np.floating) and audio.dtype == np.float32:
        if np.all(np.isfinite(audio)):
            return audio
    cleaned = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return cleaned.astype(np.float32, copy=False)


def _chunk_true_peak_amp(
    buf: np.ndarray,
    start: int,
    end: int,
    n_samples: int,
    oversample: int,
    pad: int,
) -> float:
    ctx_start = max(0, start - pad)
    ctx_end = min(n_samples, end + pad)
    chunk = buf[:, ctx_start:ctx_end].astype(np.float64, copy=False)
    up = resample_poly(chunk, oversample, 1, axis=1)
    trim_left = (start - ctx_start) * oversample
    trim_right = trim_left + (end - start) * oversample
    core = up[:, trim_left:trim_right]
    max_amp = float(np.max(np.abs(core))) if core.size else 0.0

    # Evaluate reflect-padded boundaries at t=0 and t=end to match libswresample/ebur128
    if start == 0 and n_samples > 1:
        b_end = min(n_samples, pad + 64)
        ref_l = min(64, b_end - 1)
        if ref_l > 0:
            padded_l = np.pad(
                buf[:, :b_end].astype(np.float64, copy=False),
                ((0, 0), (ref_l, 0)),
                mode="reflect",
            )
            up_l = resample_poly(padded_l, oversample, 1, axis=1)
            eval_l = min(end - start, pad) * oversample
            core_l = up_l[:, ref_l * oversample : ref_l * oversample + eval_l]
            if core_l.size:
                max_amp = max(max_amp, float(np.max(np.abs(core_l))))

    if end == n_samples and n_samples > 1:
        b_start = max(0, n_samples - (pad + 64))
        ref_r = min(64, (n_samples - b_start) - 1)
        if ref_r > 0:
            padded_r = np.pad(
                buf[:, b_start:n_samples].astype(np.float64, copy=False),
                ((0, 0), (0, ref_r)),
                mode="reflect",
            )
            up_r = resample_poly(padded_r, oversample, 1, axis=1)
            eval_r = min(end - start, pad) * oversample
            end_idx = up_r.shape[1] - ref_r * oversample
            core_r = up_r[:, max(0, end_idx - eval_r) : end_idx]
            if core_r.size:
                max_amp = max(max_amp, float(np.max(np.abs(core_r))))

    return max_amp


def measure_true_peak_2xn_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure 4x oversampled True Peak (dBTP) on a `(2, N)` buffer in bounded chunks."""
    buf = validate_stereo_f32(audio, name="audio")
    n_samples = buf.shape[1]
    if n_samples == 0:
        return -120.0

    pad = 256
    sub_chunk = min(_CHUNK_SAMPLES, SAMPLE_RATE * 15)
    ranges = [
        (start, min(n_samples, start + sub_chunk))
        for start in range(0, n_samples, sub_chunk)
    ]

    if len(ranges) == 1:
        max_amp = _chunk_true_peak_amp(buf, ranges[0][0], ranges[0][1], n_samples, oversample, pad)
    else:
        max_workers = min(len(ranges), max(1, os.cpu_count() or 4), 8)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_chunk_true_peak_amp, buf, s, e, n_samples, oversample, pad)
                for s, e in ranges
            ]
            max_amp = max(f.result() for f in futures)

    return float(20.0 * math.log10(max(max_amp, 1e-12)))


def rbj_peaking_sos(f0_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Compute a `float64` SOS matrix for an RBJ Audio EQ Cookbook peaking filter."""
    if abs(gain_db) < 1e-9 or f0_hz <= 0.0 or f0_hz >= 0.49 * sr:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * (f0_hz / float(sr))
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-6))

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]],
        dtype=np.float64,
    )


def _apply_sos_chunked(
    x64: np.ndarray,
    sos: np.ndarray,
    *,
    chunk_samples: int = _CHUNK_SAMPLES,
) -> np.ndarray:
    """Apply `float64` SOS filter across `(2, N)` in chunks while carrying `zi` state."""
    n_samples = x64.shape[1]
    if n_samples == 0:
        return x64.copy()

    out = np.empty_like(x64, dtype=np.float64)
    zi_base = sosfilt_zi(sos)
    zi = np.stack([zi_base * x64[0, 0], zi_base * x64[1, 0]], axis=1)
    # sosfilt along axis=1 expects zi shape (n_sections, 2, order=2)
    for start in range(0, n_samples, chunk_samples):
        end = min(n_samples, start + chunk_samples)
        y_chunk, zi = sosfilt(sos, x64[:, start:end], axis=1, zi=zi)
        out[:, start:end] = y_chunk
    return out


def _one_pole_env_chunked(
    rect: np.ndarray,
    tau_sec: float,
    sr: int,
    *,
    chunk_samples: int = _CHUNK_SAMPLES,
) -> np.ndarray:
    """Causal 1-pole exponential envelope follower on 1D signal `rect`."""
    n_samples = rect.shape[0]
    if n_samples == 0:
        return rect.copy()

    alpha = math.exp(-1.0 / max(1.0, tau_sec * float(sr)))
    b = np.array([1.0 - alpha], dtype=np.float64)
    a = np.array([1.0, -alpha], dtype=np.float64)
    zi = np.array([alpha * rect[0]], dtype=np.float64)

    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, chunk_samples):
        end = min(n_samples, start + chunk_samples)
        y_chunk, zi = lfilter(b, a, rect[start:end], zi=zi)
        out[start:end] = y_chunk
    return out


def _headroom_guard(
    out_f64: np.ndarray,
    in_f32: np.ndarray,
    *,
    max_peak_dbtp: float | None = None,
) -> np.ndarray:
    """Prevent stem micro-enhancement from inflating peak above input or ceiling."""
    if out_f64.shape[1] == 0:
        return np.zeros((CHANNELS, 0), dtype=np.float32)

    cleaned = np.nan_to_num(out_f64, nan=0.0, posinf=0.0, neginf=0.0)
    in_peak = float(np.max(np.abs(in_f32)))
    out_peak = float(np.max(np.abs(cleaned)))
    if out_peak > 1e-12 and in_peak > 0.0 and out_peak > in_peak:
        cleaned = cleaned * (in_peak / out_peak)

    out_f32 = cleaned.astype(np.float32)
    if max_peak_dbtp is not None:
        tp_dbtp = measure_true_peak_2xn_dbtp(out_f32, oversample=4)
        if tp_dbtp > max_peak_dbtp:
            trim_lin = 10.0 ** ((max_peak_dbtp - 0.02 - tp_dbtp) / 20.0)
            out_f32 = (out_f32.astype(np.float64) * trim_lin).astype(np.float32)

    return out_f32


def process_bass_stem(
    bass: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    hpf_hz: float = 28.0,
    sub_control: bool = True,
    threshold_db: float = -16.0,
    ratio: float = 2.0,
    knee_db: float = 4.0,
    max_peak_dbtp: float | None = None,
) -> np.ndarray:
    """Apply 28 Hz 4th-order Butterworth HPF + optional light sub-control soft-knee compression."""
    x = validate_stereo_f32(bass, name="bass")
    if x.shape[1] == 0:
        return x
    if float(np.max(np.abs(x))) <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)

    x64 = x.astype(np.float64)
    eff_hpf = min(max(float(hpf_hz), 10.0), 0.45 * sr)
    sos_hpf = butter(4, eff_hpf, btype="highpass", fs=sr, output="sos")
    y64 = _apply_sos_chunked(x64, sos_hpf)

    if sub_control and ratio > 1.0:
        rect = np.max(np.abs(y64), axis=0)
        env = _one_pole_env_chunked(rect, tau_sec=0.040, sr=sr)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

        half_knee = max(0.0, knee_db * 0.5)
        slope = 1.0 - (1.0 / ratio)
        over = env_db - threshold_db

        gr_db = np.zeros_like(env_db)
        if half_knee > 0.0:
            in_knee = (over > -half_knee) & (over < half_knee)
            above = over >= half_knee
            gr_db[in_knee] = -slope * ((over[in_knee] + half_knee) ** 2) / (2.0 * knee_db)
            gr_db[above] = -slope * over[above]
        else:
            above = over > 0.0
            gr_db[above] = -slope * over[above]

        gain = np.power(10.0, gr_db / 20.0)
        y64 = y64 * gain[None, :]

    return _headroom_guard(y64, x, max_peak_dbtp=max_peak_dbtp)


def process_drums_stem(
    drums: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    transient_punch: bool = False,
    punch_amount: float = 0.25,
    kick_punch_db: float = 1.0,
    kick_punch_hz: float = 100.0,
    max_peak_dbtp: float | None = None,
) -> np.ndarray:
    """Apply optional dual-envelope transient punch + kick punch EQ preserving headroom."""
    x = validate_stereo_f32(drums, name="drums")
    if x.shape[1] == 0:
        return x
    if float(np.max(np.abs(x))) <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)

    x64 = x.astype(np.float64)
    # Gentle subsonic cleanup (24 Hz 2nd-order) without touching kick fundamental
    sos_sub = butter(2, min(24.0, 0.45 * sr), btype="highpass", fs=sr, output="sos")
    y64 = _apply_sos_chunked(x64, sos_sub)

    if transient_punch:
        rect = np.max(np.abs(y64), axis=0)
        env_fast = _one_pole_env_chunked(rect, tau_sec=0.004, sr=sr)
        env_slow = _one_pole_env_chunked(rect, tau_sec=0.035, sr=sr)
        delta = np.maximum(0.0, env_fast - env_slow)
        amt = float(np.clip(punch_amount, 0.0, 0.6))
        boost = 1.0 + amt * np.tanh(delta / (env_slow + 1e-5))
        y64 = y64 * boost[None, :]

        if abs(kick_punch_db) > 1e-6:
            sos_kick = rbj_peaking_sos(kick_punch_hz, kick_punch_db, 1.4, sr)
            y64 = _apply_sos_chunked(y64, sos_kick)

    return _headroom_guard(y64, x, max_peak_dbtp=max_peak_dbtp)


def process_vocals_stem(
    vocals: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    deharsh_db: float = -2.0,
    low_hz: float = 2500.0,
    high_hz: float = 4000.0,
    threshold_db: float = -24.0,
    hpf_hz: float = 60.0,
    max_peak_dbtp: float | None = None,
) -> np.ndarray:
    """Apply 60 Hz rumble cleanup and parallel dynamic de-harsh in 2.5-4.0 kHz."""
    x = validate_stereo_f32(vocals, name="vocals")
    if x.shape[1] == 0:
        return x
    if float(np.max(np.abs(x))) <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)

    x64 = x.astype(np.float64)
    eff_hpf = min(max(float(hpf_hz), 20.0), 0.45 * sr)
    sos_hpf = butter(2, eff_hpf, btype="highpass", fs=sr, output="sos")
    y64 = _apply_sos_chunked(x64, sos_hpf)

    lo = max(100.0, float(low_hz))
    hi = min(0.45 * sr, float(high_hz))
    if deharsh_db < 0.0 and hi > lo:
        sos_bp = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        harsh_band = _apply_sos_chunked(y64, sos_bp)
        peak_sq = np.max(harsh_band * harsh_band, axis=0)
        env_sq = _one_pole_env_chunked(peak_sq, tau_sec=0.020, sr=sr)
        env_db = 10.0 * np.log10(np.maximum(env_sq, 1e-18))

        # Soft-knee dynamic attenuation above threshold_db, capped at deharsh_db
        knee = 4.0
        half_k = knee * 0.5
        over = env_db - threshold_db
        raw_gr = np.zeros_like(env_db)
        in_knee = (over > -half_k) & (over < half_k)
        above = over >= half_k
        slope = 2.0 / 3.0  # 3:1
        raw_gr[in_knee] = -slope * ((over[in_knee] + half_k) ** 2) / (2.0 * knee)
        raw_gr[above] = -slope * over[above]
        gr_db = np.clip(raw_gr, float(deharsh_db), 0.0)

        delta_gain = np.power(10.0, gr_db / 20.0) - 1.0
        y64 = y64 + harsh_band * delta_gain[None, :]

    return _headroom_guard(y64, x, max_peak_dbtp=max_peak_dbtp)


def enhance_stems(
    stems: Mapping[str, np.ndarray],
    sr: int = SAMPLE_RATE,
    *,
    drums_punch: bool = False,
    max_peak_dbtp: float | None = None,
) -> dict[str, np.ndarray]:
    """Run stem-level micro-enhancement across all stems while preserving `(2, N)` shape and headroom."""
    if not stems:
        return {}

    validated: dict[str, np.ndarray] = {
        key: validate_stereo_f32(arr, name=f"stems[{key!r}]")
        for key, arr in stems.items()
    }
    lengths = {arr.shape[1] for arr in validated.values()}
    if len(lengths) > 1:
        raise ValueError(f"All stems must share identical sample count N, got { {k: v.shape[1] for k, v in validated.items()} }")

    out: dict[str, np.ndarray] = {}
    for name, arr in validated.items():
        if name == "bass":
            out[name] = process_bass_stem(arr, sr, max_peak_dbtp=max_peak_dbtp)
        elif name == "drums":
            out[name] = process_drums_stem(
                arr, sr, transient_punch=drums_punch, max_peak_dbtp=max_peak_dbtp
            )
        elif name == "vocals":
            out[name] = process_vocals_stem(arr, sr, max_peak_dbtp=max_peak_dbtp)
        elif name == "other":
            if arr.shape[1] == 0 or float(np.max(np.abs(arr))) <= 1e-8:
                out[name] = arr.copy()
            else:
                sos_sub = butter(2, min(24.0, 0.45 * sr), btype="highpass", fs=sr, output="sos")
                y64 = _apply_sos_chunked(arr.astype(np.float64), sos_sub)
                out[name] = _headroom_guard(y64, arr, max_peak_dbtp=max_peak_dbtp)
        else:
            out[name] = _headroom_guard(arr.astype(np.float64), arr, max_peak_dbtp=max_peak_dbtp)

    # Also ensure summed stems do not exceed max_peak_dbtp when specified
    if max_peak_dbtp is not None and next(iter(lengths), 0) > 0:
        n_samples = next(iter(lengths))
        summed = np.zeros((CHANNELS, n_samples), dtype=np.float64)
        for arr in out.values():
            summed += arr.astype(np.float64)
        sum_tp = measure_true_peak_2xn_dbtp(summed.astype(np.float32), oversample=4)
        if sum_tp > max_peak_dbtp:
            scale = np.float32(10.0 ** ((max_peak_dbtp - 0.02 - sum_tp) / 20.0))
            out = {k: (v * scale).astype(np.float32) for k, v in out.items()}

    return out
