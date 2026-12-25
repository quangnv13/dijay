"""Stage 4 BPM-Synced DJ Signature FX Overlays & float64 DSP Primitives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload

import numpy as np
import pedalboard
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfilt, sosfiltfilt

from dijay.config import DijaySettings, get_settings
from dijay.mixer.stretch import DEFAULT_SR, ensure_stereo_f32
from dijay.models import CrossfaderCurve, FxOverlaySpec, FxOverlayType

FilterType = Literal["high", "low", "band"]
SweepDirection = Literal["hpf_up", "hpf_down", "lpf_down", "lpf_up", "bpf_up", "bpf_down"]


# ---------------------------------------------------------------------------
# Shared DSP Primitives (float32 buffers, float64 IIR filter math)
# ---------------------------------------------------------------------------


def cosine_fade_curve(n_samples: int, fade_in: bool = True) -> np.ndarray:
    """Return a raised-cosine fade curve of length `n_samples` in float32."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if n_samples == 1:
        return np.ones(1, dtype=np.float32) if fade_in else np.zeros(1, dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float64) / float(n_samples - 1)
    if fade_in:
        curve = 0.5 * (1.0 - np.cos(np.pi * t))
    else:
        curve = 0.5 * (1.0 + np.cos(np.pi * t))
    return curve.astype(np.float32)


def cosine_curves(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(fade_out, fade_in)` raised-cosine curves summing to 1.0."""
    fade_in = cosine_fade_curve(n_samples, fade_in=True)
    fade_out = (1.0 - fade_in).astype(np.float32)
    return fade_out, fade_in


def equal_power_curves(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(fade_out, fade_in)` equal-power sin/cos curves (`out^2 + in^2 = 1`)."""
    if n_samples <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty
    if n_samples == 1:
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float64) / float(n_samples - 1)
    fade_out = np.cos(0.5 * np.pi * t).astype(np.float32)
    fade_in = np.sin(0.5 * np.pi * t).astype(np.float32)
    return fade_out, fade_in


def crossfader_curves(
    n_samples: int,
    curve: CrossfaderCurve | str = CrossfaderCurve.EQUAL_POWER,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return `(fade_out, fade_in)` float32 crossfader envelopes bounded in `[0.0, 1.0]`
    with anti-click smoothness for all 5 non-`AUTO` `CrossfaderCurve` modes.
    If `CrossfaderCurve.AUTO` is passed directly, safely defaults to `EQUAL_POWER`.
    """
    cf_curve = curve if isinstance(curve, CrossfaderCurve) else CrossfaderCurve(str(curve))
    if cf_curve == CrossfaderCurve.AUTO:
        cf_curve = CrossfaderCurve.EQUAL_POWER

    if n_samples <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty
    if n_samples == 1:
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)

    if cf_curve == CrossfaderCurve.SMOOTH_COSINE:
        return cosine_curves(n_samples)
    if cf_curve == CrossfaderCurve.EQUAL_POWER:
        return equal_power_curves(n_samples)
    if cf_curve == CrossfaderCurve.LINEAR:
        t = np.arange(n_samples, dtype=np.float64) / float(n_samples - 1)
        fade_in = np.clip(t, 0.0, 1.0).astype(np.float32)
        fade_out = np.clip(1.0 - t, 0.0, 1.0).astype(np.float32)
        return fade_out, fade_in
    if cf_curve == CrossfaderCurve.FAST_SLAM:
        t = np.arange(n_samples, dtype=np.float64) / float(n_samples - 1)
        w = t ** 3.0
        fade_out = np.clip(np.cos(0.5 * np.pi * w), 0.0, 1.0).astype(np.float32)
        fade_in = np.clip(np.sin(0.5 * np.pi * w), 0.0, 1.0).astype(np.float32)
        return fade_out, fade_in
    if cf_curve == CrossfaderCurve.SHARP_CUT:
        if n_samples <= 512:
            return equal_power_curves(n_samples)
        edge = min(n_samples // 4, max(32, min(441, n_samples // 16)))
        mid = n_samples // 2
        e_start = max(0, mid - edge // 2)
        e_end = min(n_samples, e_start + edge)
        e_out, e_in = equal_power_curves(e_end - e_start)
        fade_out = np.zeros(n_samples, dtype=np.float32)
        fade_in = np.zeros(n_samples, dtype=np.float32)
        fade_out[:e_start] = 1.0
        fade_out[e_start:e_end] = e_out
        fade_in[e_start:e_end] = e_in
        fade_in[e_end:] = 1.0
        return fade_out, fade_in

    raise ValueError(f"Unsupported CrossfaderCurve: {curve}")


def apply_micro_fades(
    audio: np.ndarray,
    fade_in_ms: float = 10.0,
    fade_out_ms: float = 10.0,
    sr: int = DEFAULT_SR,
) -> np.ndarray:
    """Apply non-mutating cosine micro-fades to edges of `(2, N)` float32 audio."""
    buf = ensure_stereo_f32(audio).copy()
    n = buf.shape[1]
    if n <= 1:
        return buf

    if fade_in_ms > 0.0:
        in_n = min(n // 2 if fade_out_ms > 0.0 else n, max(1, int(round(fade_in_ms * sr / 1000.0))))
        if in_n > 1:
            buf[:, :in_n] *= cosine_fade_curve(in_n, fade_in=True)

    if fade_out_ms > 0.0:
        out_n = min(n // 2 if fade_in_ms > 0.0 else n, max(1, int(round(fade_out_ms * sr / 1000.0))))
        if out_n > 1:
            buf[:, -out_n:] *= cosine_fade_curve(out_n, fade_in=False)

    return buf


def butter_hpf_f64(
    audio: np.ndarray,
    cutoff_hz: float,
    sr: int = DEFAULT_SR,
    order: int = 4,
) -> np.ndarray:
    """Zero-artifact Butterworth high-pass filter computed in float64 SOS."""
    buf = ensure_stereo_f32(audio)
    if buf.shape[1] == 0:
        return buf.copy()
    nyq = 0.5 * float(sr)
    fc = max(10.0, min(float(cutoff_hz), nyq * 0.95))
    sos = butter(order, fc, btype="high", fs=sr, output="sos")
    out_f64 = sosfilt(sos, buf.astype(np.float64), axis=1)
    return np.ascontiguousarray(out_f64, dtype=np.float32)


def butter_lpf_f64(
    audio: np.ndarray,
    cutoff_hz: float,
    sr: int = DEFAULT_SR,
    order: int = 4,
) -> np.ndarray:
    """Zero-artifact Butterworth low-pass filter computed in float64 SOS."""
    buf = ensure_stereo_f32(audio)
    if buf.shape[1] == 0:
        return buf.copy()
    nyq = 0.5 * float(sr)
    fc = max(20.0, min(float(cutoff_hz), nyq * 0.95))
    sos = butter(order, fc, btype="low", fs=sr, output="sos")
    out_f64 = sosfilt(sos, buf.astype(np.float64), axis=1)
    return np.ascontiguousarray(out_f64, dtype=np.float32)


def rbj_biquad_sos(
    btype: FilterType,
    fc_hz: float,
    q: float,
    sr: int,
) -> np.ndarray:
    """Compute Robert Bristow-Johnson biquad coefficients as `(1, 6)` float64 SOS."""
    nyq = 0.5 * float(sr)
    fc = max(15.0, min(float(fc_hz), nyq * 0.92))
    q_safe = max(0.1, float(q))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q_safe)

    if btype == "high":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
    elif btype == "low":
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
    elif btype == "band":
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
    else:
        raise ValueError(f"Unsupported biquad filter type: {btype}")

    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    inv_a0 = 1.0 / a0
    sos = np.array(
        [[b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, 1.0, a1 * inv_a0, a2 * inv_a0]],
        dtype=np.float64,
    )
    return sos


def svf_sweep_f64(
    audio: np.ndarray,
    sr: int,
    btype: FilterType,
    fc_curve_hz: np.ndarray,
    q: float = 1.2,
    block_size: int = 64,
) -> np.ndarray:
    """
    Time-varying biquad sweep processed in `block_size` (64-128) sample blocks
    with continuous `float64` SOS `zi` states to eliminate zipper noise.
    """
    buf = ensure_stereo_f32(audio)
    n_samples = buf.shape[1]
    if n_samples == 0:
        return buf.copy()

    bs = max(16, int(block_size))
    n_blocks = int(math.ceil(n_samples / float(bs)))
    if fc_curve_hz.shape[0] != n_blocks:
        idx_src = np.linspace(0.0, 1.0, fc_curve_hz.shape[0])
        idx_dst = np.linspace(0.0, 1.0, n_blocks)
        fc_curve = np.interp(idx_dst, idx_src, fc_curve_hz.astype(np.float64))
    else:
        fc_curve = fc_curve_hz.astype(np.float64)

    nyq = 0.5 * float(sr)
    fc_curve = np.clip(fc_curve, 20.0, nyq * 0.90)

    x_f64 = buf.astype(np.float64)
    y_f64 = np.empty_like(x_f64)
    zi = np.zeros((1, 2, 2), dtype=np.float64)

    for b_idx in range(n_blocks):
        s0 = b_idx * bs
        s1 = min(n_samples, s0 + bs)
        sos = rbj_biquad_sos(btype, float(fc_curve[b_idx]), q=q, sr=sr)
        blk_out, zi = sosfilt(sos, x_f64[:, s0:s1], axis=1, zi=zi)
        y_f64[:, s0:s1] = blk_out

    return np.ascontiguousarray(y_f64, dtype=np.float32)


def _subdivision_to_beats(subdivision: float | str) -> float:
    if isinstance(subdivision, str):
        mapping = {
            "1/1": 4.0,
            "1/2": 2.0,
            "1/4": 1.0,
            "1/8": 0.5,
            "1/16": 0.25,
            "1/32": 0.125,
        }
        if subdivision in mapping:
            return mapping[subdivision]
        return float(subdivision)
    return float(subdivision)


# ---------------------------------------------------------------------------
# 9 Signature BPM-Synced DJ FX Overlays
# ---------------------------------------------------------------------------


def apply_filter_sweep(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    direction: SweepDirection = "hpf_up",
    fc_start: float | None = None,
    fc_end: float | None = None,
    q: float = 1.2,
    block_size: int = 64,
    dry_wet_fade_ms: float = 10.0,
) -> np.ndarray:
    """Apply a smooth BPM-duration exponential filter sweep (HPF/LPF/BPF) with float64 SOS."""
    del bpm  # sweep spans the input slice duration cleanly
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    defaults: dict[SweepDirection, tuple[FilterType, float, float]] = {
        "hpf_up": ("high", 30.0, 2200.0),
        "hpf_down": ("high", 2200.0, 30.0),
        "lpf_down": ("low", 18000.0, 300.0),
        "lpf_up": ("low", 300.0, 18000.0),
        "bpf_up": ("band", 250.0, 4500.0),
        "bpf_down": ("band", 4500.0, 250.0),
    }
    btype, def_start, def_end = defaults.get(direction, ("high", 30.0, 2200.0))
    f0 = max(20.0, float(fc_start if fc_start is not None else def_start))
    f1 = max(20.0, float(fc_end if fc_end is not None else def_end))

    n_blocks = max(1, int(math.ceil(n / float(max(16, block_size)))))
    fc_curve = np.geomspace(f0, f1, n_blocks)
    wet = svf_sweep_f64(buf, sr=sr, btype=btype, fc_curve_hz=fc_curve, q=q, block_size=block_size)

    fade_n = min(n // 2, max(1, int(round(dry_wet_fade_ms * sr / 1000.0))))
    if fade_n > 1:
        f_out, f_in = cosine_curves(fade_n)
        wet[:, :fade_n] = buf[:, :fade_n] * f_out + wet[:, :fade_n] * f_in

    return np.ascontiguousarray(wet, dtype=np.float32)


def apply_vocal_echo_out(
    vocals: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    grab_beats: float = 1.5,
    delay_beats: float = 0.75,
    feedback: float = 0.55,
    hpf_hz: float = 300.0,
    tail_beats: float = 6.0,
    wet_level: float = 0.75,
    extend_tail: bool = True,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Grab the trailing vocal phrase (`grab_beats`), high-pass at `hpf_hz`, and generate a
    BPM-synced stereo ping-pong delay + Reverb tail decaying cleanly over `tail_beats`.
    """
    buf = ensure_stereo_f32(vocals)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    grab_n = min(n, max(16, int(round(grab_beats * beat_sec * sr))))
    tail_n = max(16, int(round(tail_beats * beat_sec * sr)))

    grab_slice = buf[:, n - grab_n : n].copy()
    grab_slice = apply_micro_fades(grab_slice, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    grab_hp = butter_hpf_f64(grab_slice, cutoff_hz=hpf_hz, sr=sr, order=4)

    delay_samples = max(1, int(round(delay_beats * beat_sec * sr)))
    fb = max(0.0, min(0.88, float(feedback)))

    # Ping-pong tap buffer of length grab_n + tail_n
    work_len = grab_n + tail_n
    echo_buf = np.zeros((2, work_len), dtype=np.float64)

    gain = float(wet_level)
    tap_idx = 1
    while True:
        offset = tap_idx * delay_samples
        if offset >= work_len or gain < 1e-4:
            break
        end = min(work_len, offset + grab_n)
        copy_n = end - offset
        # Alternate dominant stereo side for ping-pong motion
        if tap_idx % 2 == 1:
            g_l, g_r = gain * 0.90, gain * 0.35
        else:
            g_l, g_r = gain * 0.35, gain * 0.90
        echo_buf[0, offset:end] += grab_hp[0, :copy_n].astype(np.float64) * g_l
        echo_buf[1, offset:end] += grab_hp[1, :copy_n].astype(np.float64) * g_r
        gain *= fb
        tap_idx += 1

    # Add lush stereo reverb across the echo tail
    reverb = pedalboard.Reverb(
        room_size=0.65,
        damping=0.50,
        wet_level=0.32,
        dry_level=0.68,
        width=1.0,
    )
    tail_wet = reverb(np.ascontiguousarray(echo_buf, dtype=np.float32), sr)
    tail_wet = butter_hpf_f64(tail_wet, cutoff_hz=hpf_hz, sr=sr, order=2)

    # Smooth tail fade-out on final 15 ms (or 10% of tail)
    fade_out_n = min(tail_n // 2, max(16, int(round(0.015 * sr))))
    tail_only = tail_wet[:, grab_n:]
    if tail_only.shape[1] > fade_out_n:
        tail_only[:, -fade_out_n:] *= cosine_fade_curve(fade_out_n, fade_in=False)

    if extend_tail:
        out = np.zeros((2, n + tail_n), dtype=np.float32)
        out[:, :n] = buf
        out[:, n - grab_n : n] += tail_wet[:, :grab_n] * 0.35
        out[:, n:] = tail_only
        return np.ascontiguousarray(out, dtype=np.float32)

    out = buf.copy()
    overlap_n = min(n, tail_only.shape[1])
    out[:, n - overlap_n :] += tail_only[:, :overlap_n]
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_spiral_out(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    grab_beats: float = 1.0,
    delay_beats: float = 0.5,
    feedback: float = 0.58,
    pitch_step_semitones: float = 0.5,
    num_taps: int = 6,
    hpf_hz: float = 250.0,
    wet_mix: float = 0.70,
    extend_tail: bool = True,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Pioneer DJM Spiral simulation: BPM-synced delay taps with progressive upward
    pitch shifting per tap.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    grab_n = min(n, max(16, int(round(grab_beats * beat_sec * sr))))
    delay_samples = max(1, int(round(delay_beats * beat_sec * sr)))
    tail_n = max(16, (num_taps + 1) * delay_samples)

    grab_slice = buf[:, n - grab_n : n].copy()
    grab_slice = apply_micro_fades(grab_slice, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    grab_hp = butter_hpf_f64(grab_slice, cutoff_hz=hpf_hz, sr=sr, order=4)

    fb = max(0.0, min(0.88, float(feedback)))
    work_len = grab_n + tail_n
    spiral_acc = np.zeros((2, work_len), dtype=np.float64)

    for k in range(1, max(1, int(num_taps)) + 1):
        semitones = k * float(pitch_step_semitones)
        ps = pedalboard.PitchShift(semitones=semitones)
        shifted = ps(grab_hp, sr)
        shifted = apply_micro_fades(shifted, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
        gain = float(wet_mix) * (fb ** k)
        offset = k * delay_samples
        if offset >= work_len:
            break
        end = min(work_len, offset + shifted.shape[1])
        copy_n = end - offset
        spiral_acc[:, offset:end] += shifted[:, :copy_n].astype(np.float64) * gain

    spiral_f32 = butter_hpf_f64(
        np.ascontiguousarray(spiral_acc, dtype=np.float32), cutoff_hz=hpf_hz, sr=sr, order=2
    )
    tail_only = spiral_f32[:, grab_n:]
    fade_out_n = min(tail_only.shape[1] // 2, max(16, int(round(0.015 * sr))))
    if tail_only.shape[1] > fade_out_n > 1:
        tail_only[:, -fade_out_n:] *= cosine_fade_curve(fade_out_n, fade_in=False)

    if extend_tail:
        out = np.zeros((2, n + tail_n), dtype=np.float32)
        out[:, :n] = buf
        out[:, n - grab_n : n] += spiral_f32[:, :grab_n] * 0.30
        out[:, n:] = tail_only
        return np.ascontiguousarray(out, dtype=np.float32)

    out = buf.copy()
    overlap_n = min(n, tail_only.shape[1])
    out[:, n - overlap_n :] += tail_only[:, :overlap_n]
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_loop_roll(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    anchor_sample: int = 0,
    subdivisions: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    total_beats: float = 4.0,
    hpf_start_hz: float = 80.0,
    hpf_end_hz: float = 1800.0,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Build a rhythmic loop roll (`1 -> 1/2 -> 1/4 -> 1/8` beat) from `anchor_sample`
    with cosine micro-fades on every repeated slice and rising HPF sweep.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    beat_n = max(16, int(round(beat_sec * sr)))
    total_n = max(16, int(round(float(total_beats) * beat_sec * sr)))

    src_start = max(0, min(int(anchor_sample), max(0, n - beat_n)))
    src_len = min(beat_n, n - src_start)
    src_beat = buf[:, src_start : src_start + src_len].copy()
    if src_len < beat_n:
        pad = np.zeros((2, beat_n - src_len), dtype=np.float32)
        src_beat = np.concatenate([src_beat, pad], axis=1)

    subs = [_subdivision_to_beats(s) for s in subdivisions] or [1.0, 0.5, 0.25, 0.125]
    beats_per_stage = float(total_beats) / float(len(subs))
    fade_target = max(4, int(round(micro_fade_ms * sr / 1000.0)))

    chunks: list[np.ndarray] = []
    acc_len = 0
    for stage_idx, sub in enumerate(subs):
        sub_n = max(16, int(round(sub * beat_sec * sr)))
        reps = max(1, int(round(beats_per_stage / sub)))
        unit = src_beat[:, : min(sub_n, beat_n)].copy()
        if unit.shape[1] < sub_n:
            unit = np.pad(unit, ((0, 0), (0, sub_n - unit.shape[1])))
        fn = min(fade_target, unit.shape[1] // 4)
        if fn > 1:
            unit[:, :fn] *= cosine_fade_curve(fn, fade_in=True)
            unit[:, -fn:] *= cosine_fade_curve(fn, fade_in=False)

        for _ in range(reps):
            if acc_len >= total_n:
                break
            take = min(unit.shape[1], total_n - acc_len)
            seg = unit[:, :take].copy()
            if take < unit.shape[1] and take > 4:
                fn_end = min(fade_target, take // 2)
                seg[:, -fn_end:] *= cosine_fade_curve(fn_end, fade_in=False)
            chunks.append(seg)
            acc_len += take
        if acc_len >= total_n and stage_idx == len(subs) - 1:
            break

    if not chunks:
        return np.zeros((2, total_n), dtype=np.float32)

    rolled = np.concatenate(chunks, axis=1)
    if rolled.shape[1] < total_n:
        rolled = np.pad(rolled, ((0, 0), (0, total_n - rolled.shape[1])))
    elif rolled.shape[1] > total_n:
        rolled = rolled[:, :total_n]

    rolled = apply_filter_sweep(
        rolled,
        sr=sr,
        bpm=bpm,
        direction="hpf_up",
        fc_start=hpf_start_hz,
        fc_end=hpf_end_hz,
        q=1.1,
        block_size=64,
        dry_wet_fade_ms=micro_fade_ms,
    )
    rolled = apply_micro_fades(rolled, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    return np.ascontiguousarray(rolled, dtype=np.float32)


def apply_trans_gate(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    subdivision_beats: float | str = 0.5,
    depth: float = 0.92,
    duty_cycle: float = 0.5,
    edge_ms: float = 6.0,
) -> np.ndarray:
    """
    Apply a BPM-synced rhythmic trance gate (`1/8` = 0.5 beat, `1/16` = 0.25 beat)
    with smooth raised-cosine open/close transitions (`5-10 ms`).
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    sub_beats = max(0.0625, _subdivision_to_beats(subdivision_beats))
    period_sec = sub_beats * (60.0 / max(1.0, float(bpm)))
    period_samples = max(16.0, period_sec * float(sr))

    d = max(0.0, min(1.0, float(depth)))
    duty = max(0.15, min(0.85, float(duty_cycle)))
    edge_n = max(4, min(int(period_samples * 0.22), int(round(edge_ms * sr / 1000.0))))

    idx = np.arange(n, dtype=np.float64)
    phase = np.mod(idx, period_samples)
    on_end = duty * period_samples

    env = np.full(n, 1.0 - d, dtype=np.float64)
    # Open region [0, on_end) with smooth edge ramps
    open_mask = (phase >= edge_n) & (phase < max(float(edge_n), on_end - edge_n))
    env[open_mask] = 1.0

    rise_mask = phase < edge_n
    if np.any(rise_mask):
        u = phase[rise_mask] / float(edge_n)
        env[rise_mask] = (1.0 - d) + d * 0.5 * (1.0 - np.cos(np.pi * u))

    fall_start = max(float(edge_n), on_end - edge_n)
    fall_mask = (phase >= fall_start) & (phase < on_end)
    if np.any(fall_mask):
        u = (phase[fall_mask] - fall_start) / max(1.0, on_end - fall_start)
        env[fall_mask] = (1.0 - d) + d * 0.5 * (1.0 + np.cos(np.pi * u))

    out = buf * env.astype(np.float32)[None, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def _synthesize_snare_hit(sr: int = DEFAULT_SR) -> np.ndarray:
    """Synthesize a crisp deterministic electronic snare hit `(N_hit,)` float64."""
    dur_n = int(round(0.12 * sr))
    t = np.arange(dur_n, dtype=np.float64) / float(sr)
    # Punchy 210 -> 130 Hz body
    freq = 130.0 + 80.0 * np.exp(-t / 0.015)
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    body = 0.55 * np.sin(phase) * np.exp(-t / 0.025)
    # Crisp bandpassed noise tail (zero-phase sosfiltfilt so transient aligns at t=0)
    rng = np.random.default_rng(1337)
    noise = rng.standard_normal(dur_n)
    sos = butter(4, [1500.0, 6500.0], btype="band", fs=sr, output="sos")
    tail = 0.50 * sosfiltfilt(sos, noise) * np.exp(-t / 0.045)
    # Tight transient snap peaking near t=0 (< 1 ms) rather than +3.5 ms causal IIR lag
    snap = 0.45 * np.sin(2.0 * math.pi * 2400.0 * t + 0.35 * math.pi) * np.exp(-t / 0.0025)
    hit = body + tail + snap
    atk_n = min(dur_n, max(4, int(round(0.0003 * sr))))
    hit[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / float(atk_n)))
    return hit


def generate_riser_build(
    num_samples: int,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    include_snare_roll: bool = True,
    level_db: float = -12.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Synthesize a deterministic BPM-synced White Noise Up-Sweep + optional accelerating
    Snare Roll (`1/4 -> 1/8 -> 1/16`) returning `(2, num_samples)` float32.
    """
    n = max(0, int(num_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((2, n)).astype(np.float32)

    block_size = 64
    n_blocks = max(1, int(math.ceil(n / float(block_size))))
    fc_curve = np.geomspace(150.0, 9500.0, n_blocks)
    swept = svf_sweep_f64(white, sr=sr, btype="band", fc_curve_hz=fc_curve, q=1.4, block_size=block_size)
    swept_peak = float(np.max(np.abs(swept)))
    if swept_peak > 1e-9:
        swept = (swept / np.float32(swept_peak)).astype(np.float32)

    # Exponential amplitude rise across build window
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    amp_curve = (0.04 * np.exp(math.log(1.0 / 0.04) * u)).astype(np.float32)
    riser = swept * amp_curve[None, :] * np.float32(0.55)

    if include_snare_roll and n > int(0.25 * sr):
        snare = _synthesize_snare_hit(sr=sr)
        beat_sec = 60.0 / max(1.0, float(bpm))
        beat_n = max(16, int(round(beat_sec * sr)))
        total_beats = n / float(beat_n)

        # Schedule accelerating subdivisions over the riser window
        t_beats = 0.0
        triggers: list[tuple[int, float]] = []
        while t_beats < total_beats - 0.05:
            rem = total_beats - t_beats
            if rem > 4.0:
                step = 1.0
            elif rem > 2.0:
                step = 0.5
            else:
                step = 0.25
            pos = int(round(t_beats * beat_n))
            vel = 0.25 + 0.75 * (t_beats / max(1e-6, total_beats))
            if 0 <= pos < n:
                triggers.append((pos, vel))
            t_beats += step

        roll_mono = np.zeros(n, dtype=np.float64)
        for pos, vel in triggers:
            end = min(n, pos + len(snare))
            roll_mono[pos:end] += snare[: end - pos] * vel

        riser = riser + np.stack([roll_mono, roll_mono], axis=0).astype(np.float32) * np.float32(0.65)

    # Normalize RMS/peak gently to level_db
    peak = float(np.max(np.abs(riser)))
    target_lin = float(10.0 ** (float(level_db) / 20.0))
    if peak > 1e-9:
        riser = (riser * np.float32(target_lin / peak)).astype(np.float32)

    riser = apply_micro_fades(riser, fade_in_ms=10.0, fade_out_ms=10.0, sr=sr)
    return np.ascontiguousarray(riser, dtype=np.float32)


def apply_riser_build(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    include_snare_roll: bool = True,
    level_db: float = -12.0,
    seed: int = 42,
) -> np.ndarray:
    """Add a BPM-synced riser build + snare roll onto `(2, N)` float32 audio."""
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()
    riser = generate_riser_build(
        n, sr=sr, bpm=bpm, include_snare_roll=include_snare_roll, level_db=level_db, seed=seed
    )
    return np.ascontiguousarray(buf + riser, dtype=np.float32)


def apply_reverb_wash(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    wet_start: float = 0.10,
    wet_end: float = 0.85,
    hpf_end_hz: float = 600.0,
    room_size: float = 0.88,
    cut_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Sweep wet reverb (`wet_start -> wet_end`) while high-passing low end (`30 -> hpf_end_hz`),
    cutting cleanly with cosine fade at the end so Beat 1 of Track B hits tight.
    """
    del bpm
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    reverb = pedalboard.Reverb(
        room_size=max(0.1, min(1.0, float(room_size))),
        damping=0.35,
        wet_level=1.0,
        dry_level=0.0,
        width=1.0,
    )
    wet_raw = reverb(buf, sr)
    # Control reverb gain buildup so wet blend doesn't exceed dry headroom
    in_rms = float(np.sqrt(np.mean(buf.astype(np.float64) ** 2))) + 1e-9
    wet_rms = float(np.sqrt(np.mean(wet_raw.astype(np.float64) ** 2))) + 1e-9
    if wet_rms > in_rms:
        wet_raw = (wet_raw * np.float32(in_rms / wet_rms)).astype(np.float32)

    block_size = 64
    n_blocks = max(1, int(math.ceil(n / float(block_size))))
    fc_curve = np.geomspace(30.0, max(40.0, float(hpf_end_hz)), n_blocks)
    dry_hp = svf_sweep_f64(buf, sr=sr, btype="high", fc_curve_hz=fc_curve, q=0.9, block_size=block_size)
    wet_hp = svf_sweep_f64(wet_raw, sr=sr, btype="high", fc_curve_hz=fc_curve, q=0.9, block_size=block_size)

    wet_curve = np.linspace(float(wet_start), float(wet_end), n, dtype=np.float32)[None, :]
    blended = (1.0 - wet_curve) * dry_hp + wet_curve * wet_hp
    blended = apply_micro_fades(blended, fade_in_ms=5.0, fade_out_ms=cut_fade_ms, sr=sr)
    return np.ascontiguousarray(blended, dtype=np.float32)


def _resample_variable_speed(
    src: np.ndarray,
    n_out: int,
    speed_curve: np.ndarray,
) -> np.ndarray:
    """Resample `(2, N_src)` using a cumulative position curve derived from `speed_curve`."""
    n_src = src.shape[1]
    if n_src <= 1 or n_out <= 0:
        return np.zeros((2, max(0, n_out)), dtype=np.float32)

    pos = np.cumsum(speed_curve.astype(np.float64))
    pos -= pos[0]
    if pos[-1] > 1e-9:
        max_travel = min(float(n_src - 1), pos[-1])
        pos = pos * (max_travel / pos[-1])
    pos = np.clip(pos, 0.0, float(n_src - 1))

    x_src = np.arange(n_src, dtype=np.float64)
    out = np.empty((2, n_out), dtype=np.float32)
    for ch in range(2):
        y_src = src[ch].astype(np.float64)
        if n_src >= 4:
            cs = CubicSpline(x_src, y_src, bc_type="natural")
            out[ch] = cs(pos).astype(np.float32)
        else:
            out[ch] = np.interp(pos, x_src, y_src).astype(np.float32)
    return out


def apply_vinyl_brake(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    duration_sec: float = 0.65,
    curve_power: float = 1.6,
    stop_fade_ms: float = 15.0,
) -> np.ndarray:
    """Simulate turntable power-off deceleration (`w(u) = max(0, 1 - u^p)`) with stop fade."""
    buf = ensure_stereo_f32(audio)
    n_src = buf.shape[1]
    n_out = max(16, int(round(max(0.05, float(duration_sec)) * sr)))
    if n_src == 0:
        return np.zeros((2, n_out), dtype=np.float32)

    # Ideal natural travel under deceleration is integral(1 - u^p) * n_out
    u = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    speed = np.maximum(0.0, 1.0 - (u ** float(curve_power)))
    approx_src_needed = min(n_src, max(4, int(round(np.sum(speed)))))
    src_slice = buf[:, n_src - approx_src_needed :]

    braked = _resample_variable_speed(src_slice, n_out=n_out, speed_curve=speed)
    # Gentle low-pass droop as platter slows to zero
    n_blocks = max(1, int(math.ceil(n_out / 64.0)))
    fc_droop = np.geomspace(16000.0, 450.0, n_blocks)
    braked = svf_sweep_f64(braked, sr=sr, btype="low", fc_curve_hz=fc_droop, q=0.707, block_size=64)
    braked = apply_micro_fades(braked, fade_in_ms=10.0, fade_out_ms=stop_fade_ms, sr=sr)
    return np.ascontiguousarray(braked, dtype=np.float32)


def apply_backspin(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    duration_sec: float = 0.45,
    speed: float = 3.5,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Simulate rapid DJ platter backspin (reversed + decelerating high-speed scrub)."""
    buf = ensure_stereo_f32(audio)
    n_src = buf.shape[1]
    n_out = max(16, int(round(max(0.05, float(duration_sec)) * sr)))
    if n_src == 0:
        return np.zeros((2, n_out), dtype=np.float32)

    spd = max(1.0, float(speed))
    u = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    w = spd * (1.0 - 0.65 * u)
    src_needed = min(n_src, max(4, int(round(np.sum(w)))))
    rev_slice = buf[:, n_src - src_needed :][:, ::-1].copy()

    spun = _resample_variable_speed(rev_slice, n_out=n_out, speed_curve=w)
    spun = apply_micro_fades(spun, fade_in_ms=10.0, fade_out_ms=fade_ms, sr=sr)
    return np.ascontiguousarray(spun, dtype=np.float32)


# ---------------------------------------------------------------------------
# R1: Long Build-up & Release FX (Pitch Riser, Pitched Snare Roll, Impact+Downlifter)
# ---------------------------------------------------------------------------


def _polyblep_saw(phase: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Bandlimited PolyBLEP sawtooth wave in [-1, 1] for phase in [0, 1)."""
    saw = 2.0 * phase - 1.0
    dt_safe = np.maximum(1e-7, dt)
    mask_lo = phase < dt_safe
    if np.any(mask_lo):
        t = phase[mask_lo] / dt_safe[mask_lo]
        saw[mask_lo] -= (t + t - t * t - 1.0)
    mask_hi = phase > (1.0 - dt_safe)
    if np.any(mask_hi):
        t = (phase[mask_hi] - 1.0) / dt_safe[mask_hi]
        saw[mask_hi] -= (t * t + t + t + 1.0)
    return saw


def generate_pitch_riser(
    num_samples: int,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    bars: int = 8,
    start_hz: float = 110.0,
    end_hz: float = 1760.0,
    detune_cents: float = 14.0,
    lfo_rate_beats: float = 0.5,
    level_db: float = -12.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Synthesize a Pioneer Mobius-style rising stereo supersaw uplifter across `num_samples`
    with continuous phase accumulation, SVF sweep, and exponential intensity curve.
    """
    del bars, seed
    n = max(0, int(num_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    f0 = max(30.0, min(float(start_hz), 0.25 * float(sr)))
    f1 = max(f0 * 1.1, min(float(end_hz), 0.42 * float(sr)))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    f_inst = f0 * ((f1 / f0) ** u)

    cents = max(0.0, min(60.0, float(detune_cents)))
    voice_specs = [
        (-cents, 0.85, 0.35),
        (0.0, 0.65, 0.65),
        (cents, 0.35, 0.85),
    ]
    stereo_acc = np.zeros((2, n), dtype=np.float64)
    for c_off, pan_l, pan_r in voice_specs:
        ratio = 2.0 ** (c_off / 1200.0)
        dt = (f_inst * ratio) / float(sr)
        phase = np.mod(np.cumsum(dt), 1.0)
        wave = _polyblep_saw(phase, dt)
        stereo_acc[0] += wave * pan_l
        stereo_acc[1] += wave * pan_r

    if lfo_rate_beats > 0.0:
        beat_sec = 60.0 / max(1.0, float(bpm))
        lfo_hz = 1.0 / (max(0.0625, float(lfo_rate_beats)) * beat_sec)
        t = np.arange(n, dtype=np.float64) / float(sr)
        lfo_mod = 0.85 + 0.15 * np.sin(2.0 * math.pi * lfo_hz * t)
        stereo_acc *= lfo_mod[None, :]

    block_size = 64
    n_blocks = max(1, int(math.ceil(n / float(block_size))))
    fc_curve = np.geomspace(180.0, min(9000.0, 0.42 * float(sr)), n_blocks)
    swept = svf_sweep_f64(
        np.ascontiguousarray(stereo_acc, dtype=np.float32),
        sr=sr,
        btype="band",
        fc_curve_hz=fc_curve,
        q=1.3,
        block_size=block_size,
    )
    amp_curve = (0.05 * np.exp(math.log(1.0 / 0.05) * u)).astype(np.float32)
    riser = swept * amp_curve[None, :]

    peak = float(np.max(np.abs(riser)))
    target_lin = float(10.0 ** (float(level_db) / 20.0))
    if peak > 1e-9:
        riser = (riser * np.float32(target_lin / peak)).astype(np.float32)

    riser = apply_micro_fades(riser, fade_in_ms=10.0, fade_out_ms=10.0, sr=sr)
    return np.ascontiguousarray(riser, dtype=np.float32)


def apply_pitch_riser(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    bars: int = 8,
    mode: Literal["synth", "vocal_loop", "hybrid"] = "hybrid",
    start_hz: float = 110.0,
    end_hz: float = 1760.0,
    pitch_semitones_end: float = 12.0,
    detune_cents: float = 14.0,
    level_db: float = -12.0,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Apply an 8-16 bar Pitch Riser / Synth Uplifter (`synth`, `vocal_loop`, or `hybrid`)
    onto `(2, N)` float32 audio.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    out = buf.copy()
    if mode in ("synth", "hybrid"):
        synth = generate_pitch_riser(
            n,
            sr=sr,
            bpm=bpm,
            bars=bars,
            start_hz=start_hz,
            end_hz=end_hz,
            detune_cents=detune_cents,
            level_db=level_db,
        )
        out = out + synth

    if mode in ("vocal_loop", "hybrid") and float(np.max(np.abs(buf))) > 1e-6:
        beat_sec = 60.0 / max(1.0, float(bpm))
        loop_len = min(n, max(32, int(round(2.0 * beat_sec * sr))))
        src_loop = butter_hpf_f64(buf[:, :loop_len], cutoff_hz=220.0, sr=sr, order=4)
        src_loop = apply_micro_fades(src_loop, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)

        num_steps = max(2, min(8, int(round(n / float(max(1, loop_len))))))
        step_bounds = [int(round(k * n / float(num_steps))) for k in range(num_steps + 1)]
        fade_n = min(max(8, int(round(micro_fade_ms * sr / 1000.0))), max(8, n // (num_steps * 3)))
        loop_layer = np.zeros((2, n), dtype=np.float32)

        for k in range(num_steps):
            s0, s1 = step_bounds[k], step_bounds[k + 1]
            seg_len = s1 - s0
            if seg_len <= 0:
                continue
            frac = k / float(max(1, num_steps - 1))
            semi = float(pitch_semitones_end) * frac
            if abs(semi) > 1e-3:
                ps = pedalboard.PitchShift(semitones=semi)
                pitched = ps(src_loop, sr)
            else:
                pitched = src_loop.copy()
            pitched = apply_micro_fades(pitched, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)

            reps = int(math.ceil(seg_len / float(pitched.shape[1])))
            tiled = np.tile(pitched, (1, max(1, reps)))[:, :seg_len]
            tiled = apply_micro_fades(tiled, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
            if k > 0 and fade_n > 1 and seg_len > fade_n:
                f_out, f_in = cosine_curves(fade_n)
                loop_layer[:, s0 : s0 + fade_n] = (
                    loop_layer[:, s0 : s0 + fade_n] * f_out + tiled[:, :fade_n] * f_in
                )
                loop_layer[:, s0 + fade_n : s1] = tiled[:, fade_n:]
            else:
                loop_layer[:, s0:s1] = tiled

        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        ramp = (0.12 + 0.88 * (u ** 1.5))[None, :]
        loop_layer = (loop_layer * ramp).astype(np.float32)
        target_lin = float(10.0 ** (float(level_db) / 20.0)) * 0.70
        lp_peak = float(np.max(np.abs(loop_layer)))
        if lp_peak > 1e-9:
            loop_layer = (loop_layer * np.float32(min(1.0, target_lin / lp_peak))).astype(np.float32)
        loop_layer = apply_micro_fades(
            loop_layer, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr
        )
        out = out + loop_layer

    return np.ascontiguousarray(out, dtype=np.float32)


def _synthesize_snare_hit_pitched(sr: int = DEFAULT_SR, pitch_semitones: float = 0.0) -> np.ndarray:
    """Synthesize a crisp deterministic electronic snare hit scaled by `pitch_semitones`."""
    pitch_ratio = 2.0 ** (float(pitch_semitones) / 12.0)
    nyq = 0.5 * float(sr)
    dur_n = int(round(0.12 * sr))
    t = np.arange(dur_n, dtype=np.float64) / float(sr)

    f_lo = min(nyq * 0.65, 130.0 * pitch_ratio)
    f_span = min(nyq * 0.20, 80.0 * pitch_ratio)
    freq = f_lo + f_span * np.exp(-t / 0.015)
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    body = 0.55 * np.sin(phase) * np.exp(-t / 0.025)

    rng = np.random.default_rng(1337)
    noise = rng.standard_normal(dur_n)
    n_lo = max(300.0, min(nyq * 0.65, 1500.0 * math.sqrt(pitch_ratio)))
    n_hi = max(n_lo + 400.0, min(nyq * 0.90, 6500.0 * math.sqrt(pitch_ratio)))
    sos = butter(4, [n_lo, n_hi], btype="band", fs=sr, output="sos")
    tail = 0.50 * sosfiltfilt(sos, noise) * np.exp(-t / 0.045)

    snap_f = min(nyq * 0.85, 2400.0 * math.sqrt(pitch_ratio))
    snap = 0.45 * np.sin(2.0 * math.pi * snap_f * t + 0.35 * math.pi) * np.exp(-t / 0.0025)
    hit = body + tail + snap
    atk_n = min(dur_n, max(4, int(round(0.0003 * sr))))
    hit[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / float(atk_n)))
    return hit


def generate_pitched_snare_roll(
    num_samples: int,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    bars: int = 4,
    start_pitch_semitones: float = 0.0,
    end_pitch_semitones: float = 12.0,
    subdivisions: Sequence[float] = (1.0, 0.5, 0.25),
    level_db: float = -10.5,
    seed: int = 1337,
    final_1_32: bool = False,
) -> np.ndarray:
    """
    Synthesize an accelerating snare roll (`1/4 -> 1/8 -> 1/16`) with rising pitch
    and velocity across `num_samples`.
    """
    del bars, seed
    n = max(0, int(num_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    beat_sec = 60.0 / max(1.0, float(bpm))
    beat_n = max(16, int(round(beat_sec * sr)))
    total_beats = n / float(beat_n)

    subs = [_subdivision_to_beats(s) for s in subdivisions] or [1.0, 0.5, 0.25]
    s0 = max(0.0625, subs[0])
    s1 = max(0.0625, subs[1] if len(subs) > 1 else s0 * 0.5)
    s2 = max(0.0625, subs[2] if len(subs) > 2 else s1 * 0.5)

    t_beats = 0.0
    triggers: list[tuple[int, float, float]] = []
    while t_beats < total_beats - 0.02:
        u = t_beats / max(1e-6, total_beats)
        rem = total_beats - t_beats
        if final_1_32 and rem <= min(2.0, 0.125 * total_beats):
            step = 0.125
        elif u < 0.5:
            step = s0
        elif u < 0.75:
            step = s1
        else:
            step = s2
        pos = int(round(t_beats * beat_n))
        vel = 0.25 + 0.75 * u
        semi = float(start_pitch_semitones) + (float(end_pitch_semitones) - float(start_pitch_semitones)) * u
        if 0 <= pos < n:
            triggers.append((pos, vel, semi))
        t_beats += step

    roll_mono = np.zeros(n, dtype=np.float64)
    for pos, vel, semi in triggers:
        hit = _synthesize_snare_hit_pitched(sr=sr, pitch_semitones=semi)
        end = min(n, pos + len(hit))
        roll_mono[pos:end] += hit[: end - pos] * vel

    roll = np.stack([roll_mono, roll_mono], axis=0).astype(np.float32)
    peak = float(np.max(np.abs(roll)))
    target_lin = float(10.0 ** (float(level_db) / 20.0))
    if peak > 1e-9:
        roll = (roll * np.float32(target_lin / peak)).astype(np.float32)

    roll = apply_micro_fades(roll, fade_in_ms=10.0, fade_out_ms=10.0, sr=sr)
    return np.ascontiguousarray(roll, dtype=np.float32)


def apply_pitched_snare_roll(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    bars: int = 4,
    start_pitch_semitones: float = 0.0,
    end_pitch_semitones: float = 12.0,
    subdivisions: Sequence[float] = (1.0, 0.5, 0.25),
    level_db: float = -10.5,
    seed: int = 1337,
    final_1_32: bool = False,
) -> np.ndarray:
    """Layer a BPM-synced pitched snare roll onto `(2, N)` float32 audio."""
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()
    roll = generate_pitched_snare_roll(
        n,
        sr=sr,
        bpm=bpm,
        bars=bars,
        start_pitch_semitones=start_pitch_semitones,
        end_pitch_semitones=end_pitch_semitones,
        subdivisions=subdivisions,
        level_db=level_db,
        seed=seed,
        final_1_32=final_1_32,
    )
    return np.ascontiguousarray(buf + roll, dtype=np.float32)


def generate_impact_downlifter(
    num_samples: int,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    downlifter_beats: float = 8.0,
    boom_enabled: bool = True,
    boom_start_hz: float = 85.0,
    boom_end_hz: float = 32.0,
    sweep_start_hz: float = 11000.0,
    sweep_end_hz: float = 220.0,
    level_db: float = -10.5,
    seed: int = 77,
) -> np.ndarray:
    """
    Synthesize a Drop Beat-1 Impact Sub-Boom + Exhaust White-Noise Downlifter
    returning `(2, num_samples)` float32.
    """
    del bpm, downlifter_beats
    n = max(0, int(num_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((2, n)).astype(np.float32)
    white_hp = butter_hpf_f64(white, cutoff_hz=160.0, sr=sr, order=4)

    block_size = 64
    n_blocks = max(1, int(math.ceil(n / float(block_size))))
    f0 = max(300.0, min(float(sweep_start_hz), 0.45 * float(sr)))
    f1 = max(100.0, min(float(sweep_end_hz), f0))
    fc_curve = np.geomspace(f0, f1, n_blocks)
    exhaust = svf_sweep_f64(white_hp, sr=sr, btype="low", fc_curve_hz=fc_curve, q=1.2, block_size=block_size)
    ex_peak = float(np.max(np.abs(exhaust)))
    if ex_peak > 1e-9:
        exhaust = (exhaust / np.float32(ex_peak)).astype(np.float32)

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    decay_env = np.exp(-3.2 * u).astype(np.float32)
    down = exhaust * decay_env[None, :] * np.float32(0.70)

    if boom_enabled:
        t = np.arange(n, dtype=np.float64) / float(sr)
        b_f0 = max(30.0, float(boom_start_hz))
        b_f1 = max(20.0, min(b_f0, float(boom_end_hz)))
        b_freq = b_f1 + (b_f0 - b_f1) * np.exp(-t / 0.08)
        b_phase = 2.0 * math.pi * np.cumsum(b_freq) / float(sr)
        boom_mono = np.sin(b_phase) * np.exp(-t / 0.14)
        atk_n = min(n, max(4, int(round(0.002 * sr))))
        boom_mono[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / float(atk_n)))
        down = down + np.stack([boom_mono, boom_mono], axis=0).astype(np.float32) * np.float32(0.85)

    peak = float(np.max(np.abs(down)))
    target_lin = float(10.0 ** (float(level_db) / 20.0))
    if peak > 1e-9:
        down = (down * np.float32(target_lin / peak)).astype(np.float32)

    down = apply_micro_fades(down, fade_in_ms=2.0, fade_out_ms=15.0, sr=sr)
    return np.ascontiguousarray(down, dtype=np.float32)


def apply_impact_downlifter(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    downlifter_beats: float = 8.0,
    boom_enabled: bool = True,
    boom_start_hz: float = 85.0,
    boom_end_hz: float = 32.0,
    sweep_start_hz: float = 11000.0,
    sweep_end_hz: float = 220.0,
    level_db: float = -10.5,
    seed: int = 77,
) -> np.ndarray:
    """Layer an Impact + Downlifter starting at sample 0 of `(2, N)` float32 audio."""
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_n = max(16, int(round((60.0 / max(1.0, float(bpm))) * sr)))
    dl_n = min(n, max(32, int(round(float(downlifter_beats) * beat_n))))
    dl = generate_impact_downlifter(
        dl_n,
        sr=sr,
        bpm=bpm,
        downlifter_beats=downlifter_beats,
        boom_enabled=boom_enabled,
        boom_start_hz=boom_start_hz,
        boom_end_hz=boom_end_hz,
        sweep_start_hz=sweep_start_hz,
        sweep_end_hz=sweep_end_hz,
        level_db=level_db,
        seed=seed,
    )
    out = buf.copy()
    out[:, :dl_n] += dl
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# R2: Long Dub Echo (2-4 bars) & Echo Freeze
# ---------------------------------------------------------------------------


def apply_long_dub_echo(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    grab_beats: float = 2.0,
    delay_beats: float = 0.75,
    feedback: float = 0.80,
    tail_beats: float = 12.0,
    hpf_start_hz: float = 260.0,
    lpf_start_hz: float = 9000.0,
    lpf_end_hz: float = 1100.0,
    wet_level: float = 0.70,
    ping_pong: bool = True,
    extend_tail: bool = True,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Long Dub Echo (2-4 bars / 8-16 beats): high-feedback (`0.75-0.85`) stereo delay tail
    with 6th-order HPF >= 260 Hz pre-filtering and progressive LPF darkening per tap.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    grab_n = min(n, max(16, int(round(max(0.25, float(grab_beats)) * beat_sec * sr))))
    tail_n = max(16, int(round(max(1.0, float(tail_beats)) * beat_sec * sr)))
    delay_samples = max(1, int(round(max(0.125, float(delay_beats)) * beat_sec * sr)))

    hpf_base = max(260.0, float(hpf_start_hz))
    lpf_hi = max(500.0, min(float(lpf_start_hz), 0.45 * float(sr)))
    lpf_lo = max(200.0, min(lpf_hi, float(lpf_end_hz)))
    fb = max(0.50, min(0.88, float(feedback)))
    wet = max(0.0, min(1.0, float(wet_level)))

    grab_slice = buf[:, n - grab_n : n].copy()
    grab_slice = apply_micro_fades(grab_slice, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    # 6th-order Butterworth HPF >= 260 Hz prevents <120 Hz accumulation across taps
    grab_hp = butter_hpf_f64(grab_slice, cutoff_hz=hpf_base, sr=sr, order=6)

    work_len = grab_n + tail_n
    echo_buf = np.zeros((2, work_len), dtype=np.float64)

    gain = wet
    tap_idx = 1
    while True:
        offset = tap_idx * delay_samples
        if offset >= work_len or gain < 1e-4:
            break
        frac = min(1.0, offset / float(max(1, tail_n)))
        tap_lpf_hz = lpf_hi * ((lpf_lo / lpf_hi) ** frac)
        tap_hpf_hz = min(1200.0, hpf_base + tap_idx * 25.0)
        tap_sig = butter_lpf_f64(grab_hp, cutoff_hz=tap_lpf_hz, sr=sr, order=2)
        tap_sig = butter_hpf_f64(tap_sig, cutoff_hz=tap_hpf_hz, sr=sr, order=4)

        end = min(work_len, offset + grab_n)
        copy_n = end - offset
        if ping_pong:
            g_l, g_r = (gain * 0.90, gain * 0.35) if (tap_idx % 2 == 1) else (gain * 0.35, gain * 0.90)
        else:
            g_l, g_r = gain * 0.707, gain * 0.707

        echo_buf[0, offset:end] += tap_sig[0, :copy_n].astype(np.float64) * g_l
        echo_buf[1, offset:end] += tap_sig[1, :copy_n].astype(np.float64) * g_r
        gain *= fb
        tap_idx += 1

    echo_f32 = butter_hpf_f64(
        np.ascontiguousarray(echo_buf, dtype=np.float32), cutoff_hz=hpf_base, sr=sr, order=4
    )
    tail_only = echo_f32[:, grab_n:].copy()
    fade_out_n = min(tail_only.shape[1] // 2, max(16, int(round(0.015 * sr))))
    if tail_only.shape[1] > fade_out_n > 1:
        tail_only[:, -fade_out_n:] *= cosine_fade_curve(fade_out_n, fade_in=False)

    if extend_tail:
        out = np.zeros((2, n + tail_n), dtype=np.float32)
        out[:, :n] = buf
        out[:, n - grab_n : n] += echo_f32[:, :grab_n] * np.float32(0.30)
        out[:, n:] = tail_only
        return np.ascontiguousarray(out, dtype=np.float32)

    out = buf.copy()
    overlap_n = min(n, tail_only.shape[1])
    out[:, n - overlap_n :] += tail_only[:, :overlap_n]
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_echo_freeze(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    grab_beats: float = 0.75,
    freeze_beats: float = 8.0,
    delay_beats: float = 0.25,
    feedback: float = 0.90,
    hpf_hz: float = 280.0,
    lpf_hz: float = 6500.0,
    reverb_wet: float = 0.55,
    cut_fade_ms: float = 10.0,
    extend_tail: bool = True,
) -> np.ndarray:
    """
    Capture the trailing syllable/note (`grab_beats`), sustain it into an RMS-stabilized
    ringing delay+reverb cloud across `freeze_beats`, and cut cleanly with `cut_fade_ms` cosine.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    grab_n = min(n, max(16, int(round(max(0.125, float(grab_beats)) * beat_sec * sr))))
    freeze_n = max(16, int(round(max(0.5, float(freeze_beats)) * beat_sec * sr)))
    delay_samples = max(8, int(round(max(0.0625, float(delay_beats)) * beat_sec * sr)))
    fb = max(0.50, min(0.95, float(feedback)))

    grab_slice = buf[:, n - grab_n : n].copy()
    grab_slice = apply_micro_fades(grab_slice, fade_in_ms=10.0, fade_out_ms=10.0, sr=sr)
    grab_band = butter_hpf_f64(grab_slice, cutoff_hz=max(120.0, float(hpf_hz)), sr=sr, order=4)
    grab_band = butter_lpf_f64(grab_band, cutoff_hz=max(1200.0, float(lpf_hz)), sr=sr, order=4)

    work_len = grab_n + freeze_n
    cloud = np.zeros((2, work_len), dtype=np.float64)
    cloud[:, :grab_n] = grab_band.astype(np.float64)

    tap_idx = 1
    gain = fb
    while True:
        offset = tap_idx * delay_samples
        if offset >= work_len or gain < 1e-3:
            break
        end = min(work_len, offset + grab_n)
        copy_n = end - offset
        # Slight stereo stagger on odd taps for lush width
        if tap_idx % 2 == 1:
            cloud[0, offset:end] += grab_band[0, :copy_n].astype(np.float64) * gain
            r_off = min(work_len, offset + max(1, delay_samples // 16))
            r_end = min(work_len, r_off + grab_n)
            cloud[1, r_off:r_end] += grab_band[1, : r_end - r_off].astype(np.float64) * gain
        else:
            cloud[1, offset:end] += grab_band[1, :copy_n].astype(np.float64) * gain
            l_off = min(work_len, offset + max(1, delay_samples // 16))
            l_end = min(work_len, l_off + grab_n)
            cloud[0, l_off:l_end] += grab_band[0, : l_end - l_off].astype(np.float64) * gain
        gain *= fb
        tap_idx += 1

    rw = max(0.0, min(1.0, float(reverb_wet)))
    reverb = pedalboard.Reverb(
        room_size=0.92,
        damping=0.25,
        wet_level=rw,
        dry_level=max(0.15, 1.0 - 0.5 * rw),
        width=1.0,
    )
    wet_f32 = reverb(np.ascontiguousarray(cloud, dtype=np.float32), sr)
    wet_f32 = butter_hpf_f64(wet_f32, cutoff_hz=max(180.0, float(hpf_hz)), sr=sr, order=4)

    # RMS envelope stabilization across the frozen tail so it sustains evenly without runaway peak
    tail_only = wet_f32[:, grab_n:].copy()
    grab_rms = float(np.sqrt(np.mean(grab_band.astype(np.float64) ** 2)))
    if grab_rms > 1e-6 and tail_only.shape[1] > 16:
        from scipy.ndimage import uniform_filter1d

        win_rms = max(32, min(tail_only.shape[1], int(round(0.15 * sr))))
        sq_mean = uniform_filter1d(np.mean(tail_only.astype(np.float64) ** 2, axis=0), size=win_rms, mode="nearest")
        inst_rms = np.sqrt(np.maximum(sq_mean, 1e-12))
        target_rms = grab_rms * 0.92
        # Gentle ratio limit to avoid amplifying silence up too aggressively
        gain_env = np.clip(target_rms / inst_rms, 0.25, 3.0).astype(np.float32)
        tail_only = (tail_only * gain_env[None, :]).astype(np.float32)

    tail_only = apply_micro_fades(tail_only, fade_in_ms=5.0, fade_out_ms=float(cut_fade_ms), sr=sr)

    if extend_tail:
        out = np.zeros((2, n + freeze_n), dtype=np.float32)
        out[:, :n] = buf
        out[:, n:] = tail_only
        return np.ascontiguousarray(out, dtype=np.float32)

    out = buf.copy()
    overlap_n = min(n, tail_only.shape[1])
    out[:, n - overlap_n :] = tail_only[:, :overlap_n]
    out = apply_micro_fades(out, fade_in_ms=5.0, fade_out_ms=float(cut_fade_ms), sr=sr)
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# R4: Modulation, Texture & Turntable (Flanger/Jet/Phaser, Bitcrush, Scratch/Tone Play)
# ---------------------------------------------------------------------------


def apply_flanger_phaser(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    mode: Literal["flanger", "jet", "phaser"] = "flanger",
    cycle_bars: float = 2.0,
    rate_hz: float | None = None,
    depth: float = 0.75,
    feedback: float = 0.65,
    centre_frequency_hz: float = 1200.0,
    mix: float = 0.65,
    hpf_hz: float = 120.0,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    BPM-synced sweeping modulation (`flanger`, `jet`, or `phaser`) with wet-path HPF
    to keep sub-bass tight and cosine edge crossfades.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    eff_rate = (
        max(0.05, min(20.0, float(rate_hz)))
        if rate_hz is not None
        else max(0.05, min(20.0, float(bpm) / (60.0 * 4.0 * max(0.25, float(cycle_bars)))))
    )
    d = max(0.0, min(1.0, float(depth)))
    fb = max(-0.85, min(0.85, float(feedback)))
    m = max(0.0, min(1.0, float(mix)))

    if mode == "phaser":
        phaser = pedalboard.Phaser(
            rate_hz=eff_rate,
            depth=d,
            centre_frequency_hz=max(100.0, min(8000.0, float(centre_frequency_hz))),
            feedback=fb,
            mix=1.0,
        )
        wet = phaser(buf, sr)
        if hpf_hz > 20.0:
            wet = butter_hpf_f64(wet, cutoff_hz=hpf_hz, sr=sr, order=4)
        blended = ((1.0 - m) * buf + m * wet).astype(np.float32)
    else:
        # Vectorized stereo modulated fractional delay line (d_min >= 17 samples allows exact block feedback)
        d_min = max(17.0, 0.0004 * float(sr))
        d_max = max(d_min + 4.0, (0.0045 if mode == "flanger" else 0.0038) * float(sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        lfo_l = 0.5 * (1.0 - np.cos(2.0 * math.pi * eff_rate * t))
        lfo_r = 0.5 * (1.0 - np.cos(2.0 * math.pi * eff_rate * t + 0.25 * math.pi))
        delay_l = d_min + d * (d_max - d_min) * lfo_l
        delay_r = d_min + d * (d_max - d_min) * lfo_r

        x_f64 = buf.astype(np.float64)
        y_f64 = np.zeros_like(x_f64)
        block = 16  # <= d_min so every feedback tap reads strictly prior written blocks
        for b0 in range(0, n, block):
            b1 = min(n, b0 + block)
            idx = np.arange(b0, b1, dtype=np.float64)
            for ch, d_arr in ((0, delay_l[b0:b1]), (1, delay_r[b0:b1])):
                pos = idx - d_arr
                valid = pos >= 0.0
                pos_c = np.clip(pos, 0.0, float(max(0, b0 - 1)))
                i0 = np.floor(pos_c).astype(np.int64)
                i1 = np.minimum(max(0, b0 - 1), i0 + 1)
                frac = pos_c - i0
                delayed = np.where(
                    valid & (b0 > 0),
                    (1.0 - frac) * y_f64[ch, i0] + frac * y_f64[ch, i1],
                    0.0,
                )
                y_f64[ch, b0:b1] = np.tanh(x_f64[ch, b0:b1] + fb * delayed)

        wet = np.ascontiguousarray(y_f64, dtype=np.float32)
        if hpf_hz > 20.0:
            wet = butter_hpf_f64(wet, cutoff_hz=hpf_hz, sr=sr, order=4)
        blended = ((1.0 - m) * buf + m * wet).astype(np.float32)

    fade_n = min(n // 2, max(1, int(round(micro_fade_ms * sr / 1000.0))))
    if fade_n > 1:
        f_out, f_in = cosine_curves(fade_n)
        blended[:, :fade_n] = buf[:, :fade_n] * f_out + blended[:, :fade_n] * f_in
        blended[:, -fade_n:] = buf[:, -fade_n:] * f_in + blended[:, -fade_n:] * f_out
    return np.ascontiguousarray(blended, dtype=np.float32)


def apply_bitcrush(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    bit_depth: float = 6.0,
    downsample_factor: float = 4.0,
    mix: float = 0.75,
    sweep: bool = True,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Apply retro/EDM digital bit-crushing + sample-rate decimation (`sweep=True` ramps
    from clean to crushed across the window; `sweep=False` applies steady crush).
    """
    del bpm
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    bits = max(2.0, min(16.0, float(bit_depth)))
    ds = max(1.0, min(24.0, float(downsample_factor)))
    m = max(0.0, min(1.0, float(mix)))

    x_f64 = buf.astype(np.float64)
    if sweep:
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        bits_curve = 16.0 + (bits - 16.0) * (u ** 1.25)
        ds_curve = 1.0 + (ds - 1.0) * (u ** 1.4)
        phase = np.cumsum(1.0 / ds_curve)
        ticks = np.floor(phase)
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = ticks[1:] > ticks[:-1]
        hold_idx = np.maximum.accumulate(np.where(is_new, np.arange(n, dtype=np.int64), 0))
        held = x_f64[:, hold_idx]
        levels = np.power(2.0, bits_curve - 1.0)[None, :]
        wet_f64 = np.round(held * levels) / levels
        wet = np.ascontiguousarray(wet_f64, dtype=np.float32)
    else:
        step = max(1, int(round(ds)))
        if step > 1:
            hold_idx = (np.arange(n, dtype=np.int64) // step) * step
            held = buf[:, hold_idx]
        else:
            held = buf
        crusher = pedalboard.Bitcrush(bit_depth=bits)
        wet = crusher(np.ascontiguousarray(held, dtype=np.float32), sr)

    wet_hp = butter_hpf_f64(wet, cutoff_hz=120.0, sr=sr, order=4)
    blended = ((1.0 - m) * buf + m * wet_hp).astype(np.float32)

    fade_n = min(n // 2, max(1, int(round(micro_fade_ms * sr / 1000.0))))
    if fade_n > 1:
        f_out, f_in = cosine_curves(fade_n)
        blended[:, :fade_n] = buf[:, :fade_n] * f_out + blended[:, :fade_n] * f_in
        blended[:, -fade_n:] = buf[:, -fade_n:] * f_in + blended[:, -fade_n:] * f_out
    return np.ascontiguousarray(blended, dtype=np.float32)


def _render_baby_scratch_window(
    win_buf: np.ndarray,
    sr: int,
    bpm: float,
    subdivision_beats: float,
    speed_depth: float,
    micro_fade_ms: float,
) -> np.ndarray:
    """Forward-backward sinusoidal platter scrubbing over a cue slice."""
    n = win_buf.shape[1]
    if n <= 4:
        return win_buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    sub_sec = max(0.05, float(subdivision_beats) * beat_sec)
    cue_n = min(n, max(64, int(round(min(1.0, float(subdivision_beats) * 2.0) * beat_sec * sr))))
    cue_slice = win_buf[:, :cue_n]

    t = np.arange(n, dtype=np.float64) / float(sr)
    freq_hz = 1.0 / (2.0 * sub_sec)
    depth = max(0.3, min(3.5, float(speed_depth)))
    # Smooth oscillatory excursion inside [0, cue_n - 1]
    excursion = 0.5 * (1.0 - np.cos(2.0 * math.pi * freq_hz * t))
    pos = np.clip(excursion * float(cue_n - 1) * min(1.0, depth / 1.8), 0.0, float(cue_n - 1))

    x_src = np.arange(cue_n, dtype=np.float64)
    out = np.empty((2, n), dtype=np.float32)
    for ch in range(2):
        y_src = cue_slice[ch].astype(np.float64)
        if cue_n >= 4:
            cs = CubicSpline(x_src, y_src, bc_type="natural")
            out[ch] = cs(pos).astype(np.float32)
        else:
            out[ch] = np.interp(pos, x_src, y_src).astype(np.float32)

    vel = np.abs(np.sin(2.0 * math.pi * freq_hz * t))
    amp_shape = (0.28 + 0.72 * vel).astype(np.float32)
    out = (out * amp_shape[None, :]).astype(np.float32)
    return apply_micro_fades(out, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)


def _render_tone_play_window(
    win_buf: np.ndarray,
    sr: int,
    bpm: float,
    subdivision_beats: float,
    pitch_pattern: Sequence[float],
    micro_fade_ms: float,
) -> np.ndarray:
    """Split `win_buf` into beat-synced steps and pitch-jump each step cleanly."""
    n = win_buf.shape[1]
    if n <= 4:
        return win_buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    sub_n = min(n, max(32, int(round(max(0.0625, float(subdivision_beats)) * beat_sec * sr))))
    pattern = [float(p) for p in pitch_pattern] if pitch_pattern else [0.0, 2.0, 4.0, 7.0]

    # Pick the loudest sub_n slice in win_buf so tone play triggers tonal material rather than silence
    best_start = 0
    best_rms = -1.0
    hop = max(16, sub_n // 2)
    for s0 in range(0, max(1, n - sub_n + 1), hop):
        rms = float(np.sqrt(np.mean(win_buf[:, s0 : s0 + sub_n].astype(np.float64) ** 2)))
        if rms > best_rms:
            best_rms = rms
            best_start = s0
    src_slice = win_buf[:, best_start : best_start + sub_n].copy()
    src_slice = apply_micro_fades(src_slice, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)

    out = np.zeros((2, n), dtype=np.float32)
    step_idx = 0
    pos = 0
    shifted_cache: dict[float, np.ndarray] = {}
    while pos < n:
        end = min(n, pos + sub_n)
        take = end - pos
        semi = max(-12.0, min(12.0, pattern[step_idx % len(pattern)]))
        if semi not in shifted_cache:
            if abs(semi) > 1e-3:
                ps = pedalboard.PitchShift(semitones=semi)
                sh = ps(src_slice, sr)
            else:
                sh = src_slice.copy()
            sh = apply_micro_fades(sh, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
            shifted_cache[semi] = sh
        seg = shifted_cache[semi][:, :take].copy()
        seg = apply_micro_fades(seg, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
        out[:, pos:end] = seg
        pos = end
        step_idx += 1

    return np.ascontiguousarray(out, dtype=np.float32)


def apply_scratch_tone_play(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    mode: Literal["baby_scratch", "transform", "tone_play", "combo"] = "baby_scratch",
    scratch_beats: float = 4.0,
    subdivision_beats: float = 0.5,
    pitch_pattern: Sequence[float] = (0.0, 2.0, 4.0, 7.0),
    speed_depth: float = 1.8,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Apply Baby Scratch, Transform (scratch + fader chop), Tone Play (beat-synced pitch jumps),
    or Combo over the trailing `scratch_beats` of `(2, N)` float32 audio.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_n = max(16, int(round((60.0 / max(1.0, float(bpm))) * sr)))
    win_n = min(n, max(32, int(round(max(0.25, float(scratch_beats)) * beat_n))))
    w0 = n - win_n
    win_buf = buf[:, w0:n]

    if mode == "baby_scratch":
        fx_win = _render_baby_scratch_window(
            win_buf, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, speed_depth=speed_depth, micro_fade_ms=micro_fade_ms
        )
    elif mode == "transform":
        scratched = _render_baby_scratch_window(
            win_buf, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, speed_depth=speed_depth, micro_fade_ms=micro_fade_ms
        )
        fx_win = apply_trans_gate(
            scratched, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, depth=0.95, duty_cycle=0.5, edge_ms=6.0
        )
    elif mode == "tone_play":
        fx_win = _render_tone_play_window(
            win_buf, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, pitch_pattern=pitch_pattern, micro_fade_ms=micro_fade_ms
        )
    elif mode == "combo":
        mid = win_n // 2
        if mid >= 32 and (win_n - mid) >= 32:
            first_half = _render_tone_play_window(
                win_buf[:, :mid], sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, pitch_pattern=pitch_pattern, micro_fade_ms=micro_fade_ms
            )
            second_half_scratched = _render_baby_scratch_window(
                win_buf[:, mid:], sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, speed_depth=speed_depth, micro_fade_ms=micro_fade_ms
            )
            second_half = apply_trans_gate(
                second_half_scratched, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, depth=0.95, duty_cycle=0.5, edge_ms=6.0
            )
            fx_win = np.concatenate([first_half, second_half], axis=1)
        else:
            fx_win = _render_tone_play_window(
                win_buf, sr=sr, bpm=bpm, subdivision_beats=subdivision_beats, pitch_pattern=pitch_pattern, micro_fade_ms=micro_fade_ms
            )
    else:
        raise ValueError(f"Unsupported scratch_tone_play mode: {mode}")

    fx_win = apply_micro_fades(fx_win, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    out = buf.copy()
    fade_n = min(win_n // 3, max(4, int(round(micro_fade_ms * sr / 1000.0))))
    if w0 > 0 and fade_n > 1:
        f_out, f_in = cosine_curves(fade_n)
        out[:, w0 : w0 + fade_n] = buf[:, w0 : w0 + fade_n] * f_out + fx_win[:, :fade_n] * f_in
        out[:, w0 + fade_n : n] = fx_win[:, fade_n:]
    else:
        out[:, w0:n] = fx_win
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Unified Composable Dispatcher
# ---------------------------------------------------------------------------


def _apply_tail_replace(base_bus: np.ndarray, tail_fx: np.ndarray) -> np.ndarray:
    """Replace the tail of `base_bus` with `tail_fx`, crossfading smoothly at entry."""
    n = base_bus.shape[1]
    m = tail_fx.shape[1]
    if m >= n:
        return tail_fx[:, :n].copy()
    out = base_bus.copy()
    pos = n - m
    fade_n = min(m // 2, 441)
    if fade_n > 1:
        f_out, f_in = cosine_curves(fade_n)
        out[:, pos : pos + fade_n] = out[:, pos : pos + fade_n] * f_out + tail_fx[:, :fade_n] * f_in
        out[:, pos + fade_n :] = tail_fx[:, fade_n:]
    else:
        out[:, pos:] = tail_fx
    return np.ascontiguousarray(out, dtype=np.float32)


@overload
def apply_fx_overlay(
    stems_or_bus: np.ndarray,
    overlay: FxOverlaySpec,
    bpm: float,
    sr: int = DEFAULT_SR,
    settings: DijaySettings | None = None,
    *,
    transition_samples: int | None = None,
) -> np.ndarray: ...


@overload
def apply_fx_overlay(
    stems_or_bus: Mapping[str, np.ndarray],
    overlay: FxOverlaySpec,
    bpm: float,
    sr: int = DEFAULT_SR,
    settings: DijaySettings | None = None,
    *,
    transition_samples: int | None = None,
) -> dict[str, np.ndarray]: ...


def apply_fx_overlay(
    stems_or_bus: np.ndarray | Mapping[str, np.ndarray],
    overlay: FxOverlaySpec,
    bpm: float,
    sr: int = DEFAULT_SR,
    settings: DijaySettings | None = None,
    *,
    transition_samples: int | None = None,
) -> np.ndarray | dict[str, np.ndarray]:
    """
    Apply a single `FxOverlaySpec` to either a `(2, N)` float32 audio bus or a `StemDict`.
    Always preserves `(2, N)` shape parity when applied in-line.
    """
    cfg = settings or get_settings()
    micro_ms = float(cfg.micro_fade_ms)
    block_sz = int(cfg.svf_block_size)
    params: dict[str, Any] = dict(overlay.params or {})
    fx_type = overlay.fx_type

    if isinstance(stems_or_bus, Mapping):
        stems = {k: ensure_stereo_f32(v) for k, v in stems_or_bus.items()}
        if fx_type == FxOverlayType.VOCAL_ECHO_OUT and "vocals" in stems:
            stems["vocals"] = apply_fx_overlay(
                stems["vocals"], overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
            )
            return stems
        if fx_type in (
            FxOverlayType.RISER_BUILD,
            FxOverlayType.PITCH_RISER,
            FxOverlayType.PITCHED_SNARE_ROLL,
            FxOverlayType.IMPACT_DOWNLIFTER,
        ):
            target_key = "other" if "other" in stems else next(iter(stems))
            stems[target_key] = apply_fx_overlay(
                stems[target_key], overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
            )
            return stems
        if fx_type == FxOverlayType.LONG_DUB_ECHO:
            mode = str(params.get("mode", "both"))
            if mode == "vocals" and "vocals" in stems:
                stems["vocals"] = apply_fx_overlay(
                    stems["vocals"], overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                )
                return stems
            return {
                k: (
                    apply_fx_overlay(
                        v, overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                    )
                    if k != "bass"
                    else v
                )
                for k, v in stems.items()
            }
        if fx_type == FxOverlayType.ECHO_FREEZE:
            target = str(params.get("target", "both"))
            if target == "vocals" and "vocals" in stems:
                stems["vocals"] = apply_fx_overlay(
                    stems["vocals"], overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                )
                return stems
            if target == "other" and "other" in stems:
                stems["other"] = apply_fx_overlay(
                    stems["other"], overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                )
                return stems
            return {
                k: (
                    apply_fx_overlay(
                        v, overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                    )
                    if k in ("vocals", "other")
                    else v
                )
                for k, v in stems.items()
            }
        if fx_type in (
            FxOverlayType.FLANGER_PHASER,
            FxOverlayType.BITCRUSH,
            FxOverlayType.SCRATCH_TONE_PLAY,
        ):
            return {
                k: (
                    apply_fx_overlay(
                        v, overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
                    )
                    if k != "bass"
                    else v
                )
                for k, v in stems.items()
            }
        return {
            k: apply_fx_overlay(
                v, overlay, bpm=bpm, sr=sr, settings=cfg, transition_samples=transition_samples
            )
            for k, v in stems.items()
        }

    buf = ensure_stereo_f32(stems_or_bus)
    n = buf.shape[1]
    if n == 0:
        return buf.copy()

    beat_sec = 60.0 / max(1.0, float(bpm))
    beat_n = max(16, int(round(beat_sec * sr)))

    if fx_type == FxOverlayType.FILTER_SWEEP:
        return apply_filter_sweep(
            buf,
            sr=sr,
            bpm=bpm,
            direction=params.get("direction", "hpf_up"),
            fc_start=params.get("fc_start"),
            fc_end=params.get("fc_end"),
            q=float(params.get("q", 1.2)),
            block_size=int(params.get("block_size", block_sz)),
            dry_wet_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.VOCAL_ECHO_OUT:
        return apply_vocal_echo_out(
            buf,
            sr=sr,
            bpm=bpm,
            grab_beats=float(params.get("grab_beats", 1.5)),
            delay_beats=float(params.get("delay_beats", 0.75)),
            feedback=float(params.get("feedback", 0.55)),
            hpf_hz=float(params.get("hpf_hz", 300.0)),
            tail_beats=float(params.get("tail_beats", 6.0)),
            wet_level=float(params.get("wet_level", 0.75)),
            extend_tail=bool(params.get("extend_tail", False)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.SPIRAL_OUT:
        return apply_spiral_out(
            buf,
            sr=sr,
            bpm=bpm,
            grab_beats=float(params.get("grab_beats", 1.0)),
            delay_beats=float(params.get("delay_beats", 0.5)),
            feedback=float(params.get("feedback", 0.58)),
            pitch_step_semitones=float(params.get("pitch_step_semitones", 0.5)),
            num_taps=int(params.get("num_taps", 6)),
            hpf_hz=float(params.get("hpf_hz", 250.0)),
            wet_mix=float(params.get("wet_mix", 0.70)),
            extend_tail=bool(params.get("extend_tail", False)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.LOOP_ROLL:
        default_beats = min(4.0, max(1.0, n / float(beat_n)))
        total_beats = float(params.get("total_beats", default_beats))
        roll_n = min(n, max(16, int(round(total_beats * beat_n))))
        anchor = int(params.get("anchor_sample", max(0, n - roll_n)))
        rolled = apply_loop_roll(
            buf,
            sr=sr,
            bpm=bpm,
            anchor_sample=anchor,
            subdivisions=tuple(params.get("subdivisions", (1.0, 0.5, 0.25, 0.125))),
            total_beats=roll_n / float(beat_n),
            hpf_start_hz=float(params.get("hpf_start_hz", 80.0)),
            hpf_end_hz=float(params.get("hpf_end_hz", 1800.0)),
            micro_fade_ms=micro_ms,
        )
        return _apply_tail_replace(buf, rolled)

    if fx_type == FxOverlayType.TRANS_GATE:
        gate_beats = float(params.get("gate_beats", min(4.0, n / float(beat_n))))
        gate_n = min(n, max(16, int(round(gate_beats * beat_n))))
        gated = apply_trans_gate(
            buf[:, n - gate_n :],
            sr=sr,
            bpm=bpm,
            subdivision_beats=params.get("subdivision_beats", params.get("subdivision", 0.5)),
            depth=float(params.get("depth", 0.92)),
            duty_cycle=float(params.get("duty_cycle", 0.5)),
            edge_ms=float(params.get("edge_ms", 6.0)),
        )
        return _apply_tail_replace(buf, gated)

    if fx_type == FxOverlayType.RISER_BUILD:
        riser_n = int(transition_samples) if transition_samples is not None else n
        riser_n = min(n, max(16, riser_n))
        riser = generate_riser_build(
            riser_n,
            sr=sr,
            bpm=bpm,
            include_snare_roll=bool(params.get("include_snare_roll", True)),
            level_db=float(params.get("level_db", -12.0)),
            seed=int(params.get("seed", 42)),
        )
        out = buf.copy()
        out[:, n - riser_n :] += riser
        return np.ascontiguousarray(out, dtype=np.float32)

    if fx_type == FxOverlayType.REVERB_WASH:
        return apply_reverb_wash(
            buf,
            sr=sr,
            bpm=bpm,
            wet_start=float(params.get("wet_start", 0.10)),
            wet_end=float(params.get("wet_end", 0.85)),
            hpf_end_hz=float(params.get("hpf_end_hz", 600.0)),
            room_size=float(params.get("room_size", 0.88)),
            cut_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.VINYL_BRAKE:
        dur_sec = float(params.get("duration_sec", 0.65))
        braked = apply_vinyl_brake(
            buf,
            sr=sr,
            duration_sec=dur_sec,
            curve_power=float(params.get("curve_power", 1.6)),
            stop_fade_ms=float(params.get("stop_fade_ms", 15.0)),
        )
        return _apply_tail_replace(buf, braked)

    if fx_type == FxOverlayType.BACKSPIN:
        dur_sec = float(params.get("duration_sec", 0.45))
        spun = apply_backspin(
            buf,
            sr=sr,
            duration_sec=dur_sec,
            speed=float(params.get("speed", 3.5)),
            fade_ms=float(params.get("fade_ms", 15.0)),
        )
        return _apply_tail_replace(buf, spun)

    if fx_type == FxOverlayType.PITCH_RISER:
        bars_val = int(params.get("bars", max(4, min(16, int(round(n / float(max(1, 4 * beat_n))))))))
        return apply_pitch_riser(
            buf,
            sr=sr,
            bpm=bpm,
            bars=bars_val,
            mode=params.get("mode", "hybrid"),
            start_hz=float(params.get("start_hz", 110.0)),
            end_hz=float(params.get("end_hz", 1760.0)),
            pitch_semitones_end=float(params.get("pitch_semitones_end", 12.0)),
            detune_cents=float(params.get("detune_cents", 14.0)),
            level_db=float(params.get("level_db", -12.0)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.PITCHED_SNARE_ROLL:
        roll_beats = float(params.get("roll_beats", float(params.get("bars", 4)) * 4.0))
        roll_n = min(n, max(32, int(round(roll_beats * beat_n))))
        if transition_samples is not None:
            roll_n = min(n, max(32, int(transition_samples)))
        roll = generate_pitched_snare_roll(
            roll_n,
            sr=sr,
            bpm=bpm,
            bars=int(params.get("bars", 4)),
            start_pitch_semitones=float(params.get("start_pitch_semitones", 0.0)),
            end_pitch_semitones=float(params.get("end_pitch_semitones", 12.0)),
            subdivisions=tuple(params.get("subdivisions", (1.0, 0.5, 0.25))),
            level_db=float(params.get("level_db", -10.5)),
            seed=int(params.get("seed", 1337)),
            final_1_32=bool(params.get("final_1_32", False)),
        )
        out = buf.copy()
        out[:, n - roll_n :] += roll
        return np.ascontiguousarray(out, dtype=np.float32)

    if fx_type == FxOverlayType.IMPACT_DOWNLIFTER:
        return apply_impact_downlifter(
            buf,
            sr=sr,
            bpm=bpm,
            downlifter_beats=float(params.get("downlifter_beats", 8.0)),
            boom_enabled=bool(params.get("boom_enabled", True)),
            boom_start_hz=float(params.get("boom_start_hz", 85.0)),
            boom_end_hz=float(params.get("boom_end_hz", 32.0)),
            sweep_start_hz=float(params.get("sweep_start_hz", 11000.0)),
            sweep_end_hz=float(params.get("sweep_end_hz", 220.0)),
            level_db=float(params.get("level_db", -10.5)),
            seed=int(params.get("seed", 77)),
        )

    if fx_type == FxOverlayType.LONG_DUB_ECHO:
        return apply_long_dub_echo(
            buf,
            sr=sr,
            bpm=bpm,
            grab_beats=float(params.get("grab_beats", 2.0)),
            delay_beats=float(params.get("delay_beats", 0.75)),
            feedback=float(params.get("feedback", 0.80)),
            tail_beats=float(params.get("tail_beats", 12.0)),
            hpf_start_hz=float(params.get("hpf_start_hz", 260.0)),
            lpf_start_hz=float(params.get("lpf_start_hz", 9000.0)),
            lpf_end_hz=float(params.get("lpf_end_hz", 1100.0)),
            wet_level=float(params.get("wet_level", 0.70)),
            ping_pong=bool(params.get("ping_pong", True)),
            extend_tail=bool(params.get("extend_tail", False)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.ECHO_FREEZE:
        return apply_echo_freeze(
            buf,
            sr=sr,
            bpm=bpm,
            grab_beats=float(params.get("grab_beats", 0.75)),
            freeze_beats=float(params.get("freeze_beats", 8.0)),
            delay_beats=float(params.get("delay_beats", 0.25)),
            feedback=float(params.get("feedback", 0.90)),
            hpf_hz=float(params.get("hpf_hz", 280.0)),
            lpf_hz=float(params.get("lpf_hz", 6500.0)),
            reverb_wet=float(params.get("reverb_wet", 0.55)),
            cut_fade_ms=float(params.get("cut_fade_ms", micro_ms)),
            extend_tail=bool(params.get("extend_tail", False)),
        )

    if fx_type == FxOverlayType.FLANGER_PHASER:
        mode = str(params.get("mode", "flanger"))
        default_fb = 0.80 if mode == "jet" else 0.65
        return apply_flanger_phaser(
            buf,
            sr=sr,
            bpm=bpm,
            mode=mode,  # type: ignore[arg-type]
            cycle_bars=float(params.get("cycle_bars", 2.0)),
            rate_hz=float(params["rate_hz"]) if params.get("rate_hz") is not None else None,
            depth=float(params.get("depth", 0.75)),
            feedback=float(params.get("feedback", default_fb)),
            centre_frequency_hz=float(params.get("centre_frequency_hz", 1200.0)),
            mix=float(params.get("mix", 0.65)),
            hpf_hz=float(params.get("hpf_hz", 120.0)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.BITCRUSH:
        return apply_bitcrush(
            buf,
            sr=sr,
            bpm=bpm,
            bit_depth=float(params.get("bit_depth", 6.0)),
            downsample_factor=float(params.get("downsample_factor", 4.0)),
            mix=float(params.get("mix", 0.75)),
            sweep=bool(params.get("sweep", True)),
            micro_fade_ms=micro_ms,
        )

    if fx_type == FxOverlayType.SCRATCH_TONE_PLAY:
        return apply_scratch_tone_play(
            buf,
            sr=sr,
            bpm=bpm,
            mode=params.get("mode", "baby_scratch"),
            scratch_beats=float(params.get("scratch_beats", min(4.0, n / float(beat_n)))),
            subdivision_beats=float(params.get("subdivision_beats", 0.5)),
            pitch_pattern=tuple(params.get("pitch_pattern", (0.0, 2.0, 4.0, 7.0))),
            speed_depth=float(params.get("speed_depth", 1.8)),
            micro_fade_ms=micro_ms,
        )

    raise ValueError(f"Unsupported FX overlay type: {fx_type}")


def apply_fx_overlays(
    stems_or_bus: np.ndarray | Mapping[str, np.ndarray],
    overlays: Sequence[FxOverlaySpec | FxOverlayType | str],
    bpm: float,
    sr: int = DEFAULT_SR,
    settings: DijaySettings | None = None,
) -> np.ndarray | dict[str, np.ndarray]:
    """Sequentially apply 0..2 FX overlays to a bus or StemDict."""
    cur: np.ndarray | dict[str, np.ndarray] = (
        ensure_stereo_f32(stems_or_bus).copy()
        if isinstance(stems_or_bus, np.ndarray)
        else {k: ensure_stereo_f32(v).copy() for k, v in stems_or_bus.items()}
    )
    for item in overlays:
        if isinstance(item, FxOverlaySpec):
            spec = item
        elif isinstance(item, FxOverlayType):
            spec = FxOverlaySpec(fx_type=item)
        else:
            spec = FxOverlaySpec(fx_type=FxOverlayType(item))
        cur = apply_fx_overlay(cur, spec, bpm=bpm, sr=sr, settings=settings)
    return cur
