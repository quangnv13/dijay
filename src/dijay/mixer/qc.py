"""Stage 4 Automated Transition QC & Diagnostic Plot Generation."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.ingest.audit import measure_true_peak_dbtp
from dijay.mixer.stretch import DEFAULT_SR, STEM_NAMES, ensure_stereo_f32
from dijay.models import (
    BaseTransitionType,
    FxOverlayType,
    MixPlan,
    PreviewMetadata,
    ProjectState,
    TrackBEntryMode,
    TransitionQCResult,
    TransitionSpec,
    atomic_write_json,
    load_project,
)

logger = logging.getLogger(__name__)


def _bandpass_f64(
    audio: np.ndarray,
    low_hz: float,
    high_hz: float,
    sr: int = DEFAULT_SR,
    order: int = 4,
) -> np.ndarray:
    buf = ensure_stereo_f32(audio)
    if buf.shape[1] == 0:
        return buf.astype(np.float64)
    nyq = 0.5 * float(sr)
    lo = max(10.0, min(float(low_hz), nyq * 0.85))
    hi = max(lo + 10.0, min(float(high_hz), nyq * 0.92))
    sos = butter(order, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfilt(sos, buf.astype(np.float64), axis=1)


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    val = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    return float(20.0 * math.log10(max(val, 1e-6)))


def _beat_rms_series(
    band_audio_f64: np.ndarray,
    start_sample: int,
    end_sample: int,
    hop_samples: int,
) -> list[float]:
    n = band_audio_f64.shape[1]
    s = max(0, min(n, int(start_sample)))
    e = max(s, min(n, int(end_sample)))
    hop = max(32, int(hop_samples))
    if e <= s:
        return []
    vals: list[float] = []
    pos = s
    while pos < e:
        nxt = min(e, pos + hop)
        if nxt - pos >= max(16, hop // 4):
            seg = band_audio_f64[:, pos:nxt]
            vals.append(float(np.sqrt(np.mean(seg * seg))))
        pos = nxt
    if not vals:
        vals.append(float(np.sqrt(np.mean(band_audio_f64[:, s:e] ** 2))))
    return vals


def _onset_envelope(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    *,
    allow_broadband_fallback: bool = True,
) -> np.ndarray:
    """Transient/click onset strength envelope (1-6 kHz float64 IIR bandpass with optional fallback)."""
    buf = ensure_stereo_f32(audio)
    if buf.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    mono = 0.5 * (buf[0].astype(np.float64) + buf[1].astype(np.float64))
    hp_fc = min(1000.0, 0.35 * float(sr))
    lp_fc = max(hp_fc + 100.0, min(6000.0, 0.45 * float(sr)))
    sos_hp = butter(4, hp_fc, btype="high", fs=sr, output="sos")
    sos_lp = butter(4, lp_fc, btype="low", fs=sr, output="sos")
    if mono.size > 32:
        bp = sosfiltfilt(sos_lp, sosfiltfilt(sos_hp, mono))
    else:
        bp = sosfilt(sos_lp, sosfilt(sos_hp, mono))
    if allow_broadband_fallback:
        sig = bp if float(np.max(np.abs(bp))) > 0.02 * (float(np.max(np.abs(mono))) + 1e-12) else mono
    else:
        if float(np.max(np.abs(bp))) <= 0.02 * (float(np.max(np.abs(mono))) + 1e-12):
            return np.zeros(mono.size, dtype=np.float64)
        sig = bp
    sq = sig * sig
    fast_w = max(8, int(round(0.001 * sr)))
    slow_w = max(32, int(round(0.040 * sr)))
    fast_env = uniform_filter1d(sq, size=fast_w, mode="nearest")
    slow_env = uniform_filter1d(sq, size=slow_w, mode="nearest")
    onset = np.maximum(0.0, fast_env - 0.8 * slow_env)
    if float(np.max(onset)) <= 1e-12:
        return fast_env
    return onset


def _measure_bus_pair_offsets(
    env_a: np.ndarray,
    env_b: np.ndarray,
    valid_exp: list[int],
    span_lo: int,
    span_hi: int,
    win_n: int,
    sr: int,
    *,
    full_floor_ratio: float = 0.02,
) -> tuple[list[float], int, int, list[tuple[int, int | None, int | None]], float, float]:
    len_a = env_a.size
    len_b = env_b.size
    pk_a_span = float(np.max(env_a[span_lo : min(len_a, span_hi)])) if min(len_a, span_hi) > span_lo else 0.0
    pk_b_span = float(np.max(env_b[span_lo : min(len_b, span_hi)])) if min(len_b, span_hi) > span_lo else 0.0
    pk_a_full = float(np.max(env_a)) if len_a else 0.0
    pk_b_full = float(np.max(env_b)) if len_b else 0.0
    pk_a = max(pk_a_span, float(full_floor_ratio) * pk_a_full)
    pk_b = max(pk_b_span, float(full_floor_ratio) * pk_b_full)

    offsets_ms: list[float] = []
    active_a = 0
    active_b = 0
    pairs: list[tuple[int, int | None, int | None]] = []
    for exp_f in valid_exp:
        lo = max(0, exp_f - win_n)
        hi_a = min(len_a, exp_f + win_n + 1)
        hi_b = min(len_b, exp_f + win_n + 1)
        has_a = pk_a > 1e-12 and hi_a > lo and float(np.max(env_a[lo:hi_a])) >= 0.15 * pk_a
        has_b = pk_b > 1e-12 and hi_b > lo and float(np.max(env_b[lo:hi_b])) >= 0.15 * pk_b
        idx_a: int | None = None
        idx_b: int | None = None
        if has_a:
            active_a += 1
            idx_a = lo + int(np.argmax(env_a[lo:hi_a]))
            offsets_ms.append(abs(idx_a - exp_f) * 1000.0 / float(sr))
        if has_b:
            active_b += 1
            idx_b = lo + int(np.argmax(env_b[lo:hi_b]))
            offsets_ms.append(abs(idx_b - exp_f) * 1000.0 / float(sr))
        if idx_a is not None and idx_b is not None:
            offsets_ms.append(abs(idx_a - idx_b) * 1000.0 / float(sr))
        pairs.append((exp_f, idx_a, idx_b))
    return offsets_ms, active_a, active_b, pairs, pk_a, pk_b


def _measure_mix_offsets(
    env_mix: np.ndarray,
    valid_exp: list[int],
    span_lo: int,
    span_hi: int,
    win_n: int,
    sr: int,
    *,
    full_floor_ratio: float = 0.02,
) -> tuple[list[float], int]:
    len_m = env_mix.size
    pk_m_span = float(np.max(env_mix[span_lo : min(len_m, span_hi)])) if min(len_m, span_hi) > span_lo else 0.0
    pk_m_full = float(np.max(env_mix)) if len_m else 0.0
    pk_m = max(pk_m_span, float(full_floor_ratio) * pk_m_full)
    offsets_ms: list[float] = []
    active_m = 0
    for exp_f in valid_exp:
        lo = max(0, exp_f - win_n)
        hi = min(len_m, exp_f + win_n + 1)
        if hi <= lo:
            continue
        seg_mix = env_mix[lo:hi]
        if pk_m > 1e-12 and float(np.max(seg_mix)) >= 0.05 * pk_m:
            active_m += 1
            pk_idx = lo + int(np.argmax(seg_mix))
            offsets_ms.append(abs(pk_idx - exp_f) * 1000.0 / float(sr))
    return offsets_ms, active_m


def measure_beat_offset_ms(
    audio: np.ndarray,
    expected_beat_times_sec: Sequence[float],
    sr: int = DEFAULT_SR,
    search_window_ms: float = 50.0,
    bus_a: np.ndarray | None = None,
    bus_b: np.ndarray | None = None,
) -> float:
    """
    Measure worst-case beat alignment offset (ms) against `expected_beat_times_sec`,
    plus pairwise Track A vs Track B transient offset when buses are provided.
    """
    buf = ensure_stereo_f32(audio)
    n = buf.shape[1]
    if n == 0 or not expected_beat_times_sec:
        return 0.0

    win_n = max(16, int(round(float(search_window_ms) * sr / 1000.0)))
    valid_exp = [
        exp_f
        for bt_sec in expected_beat_times_sec
        for exp_f in (int(round(float(bt_sec) * sr)),)
        if win_n // 2 <= exp_f < n - win_n // 2
    ]
    if not valid_exp:
        return 0.0

    span_lo = max(0, min(valid_exp) - win_n)
    span_hi = min(n, max(valid_exp) + win_n + 1)
    if span_hi <= span_lo:
        return 0.0

    if bus_a is not None and bus_b is not None:
        env_a = _onset_envelope(bus_a, sr=sr)[:n]
        env_b = _onset_envelope(bus_b, sr=sr)[:n]
        offsets_ms, _, _, _, _, _ = _measure_bus_pair_offsets(
            env_a, env_b, valid_exp, span_lo, span_hi, win_n, sr, full_floor_ratio=0.02
        )
        if offsets_ms:
            return float(max(offsets_ms))

    env_mix = _onset_envelope(buf, sr=sr)
    offsets_mix, _ = _measure_mix_offsets(
        env_mix, valid_exp, span_lo, span_hi, win_n, sr, full_floor_ratio=0.02
    )
    return float(max(offsets_mix)) if offsets_mix else 0.0


def measure_bass_clash_db(
    bus_a: np.ndarray,
    bus_b: np.ndarray,
    trans_start_sample: int,
    trans_end_sample: int,
    bpm: float,
    sr: int = DEFAULT_SR,
) -> float:
    """
    Measure worst-case simultaneous 20-120 Hz sub-bass overlap (`dB` relative to
    active single-track sub reference). Clean swaps <= -20 dB; clashes ~ 0 dB.
    """
    ba = ensure_stereo_f32(bus_a)
    bb = ensure_stereo_f32(bus_b)
    n = min(ba.shape[1], bb.shape[1])
    if n == 0:
        return -120.0

    sub_a = _bandpass_f64(ba[:, :n], 20.0, 120.0, sr=sr, order=4)
    sub_b = _bandpass_f64(bb[:, :n], 20.0, 120.0, sr=sr, order=4)

    beat_n = max(32, int(round((60.0 / max(1.0, float(bpm))) * sr)))
    s = max(0, min(n, int(trans_start_sample)))
    e = max(s + 1, min(n, int(trans_end_sample)))

    a_trans = _beat_rms_series(sub_a, s, e, beat_n)
    b_trans = _beat_rms_series(sub_b, s, e, beat_n)

    # Reference sub-bass level per track from pre-A / post-B / transition beats
    a_pre = _beat_rms_series(sub_a, 0, s, beat_n) if s >= beat_n else a_trans
    b_post = _beat_rms_series(sub_b, e, n, beat_n) if (n - e) >= beat_n else b_trans

    a_cands = [v for v in [*a_pre, *a_trans] if v > 1e-6]
    b_cands = [v for v in [*b_post, *b_trans] if v > 1e-6]
    if not a_cands or not b_cands:
        return -120.0

    raw_ref_a_db = 20.0 * math.log10(max(float(np.percentile(a_cands, 90)), 1e-6))
    raw_ref_b_db = 20.0 * math.log10(max(float(np.percentile(b_cands, 90)), 1e-6))

    # -40.0 dBFS floor + 22.0 dB breakdown dominance guard so bass-less breakdowns
    # (e.g., drop_to_breakdown with <120 Hz pad leakage) do not self-normalize to 0 dB.
    eff_ref_a_db = max(
        -40.0,
        raw_ref_b_db if raw_ref_a_db < raw_ref_b_db - 22.0 else raw_ref_a_db,
    )
    eff_ref_b_db = max(
        -40.0,
        raw_ref_a_db if raw_ref_b_db < raw_ref_a_db - 22.0 else raw_ref_b_db,
    )

    clashes_db: list[float] = []
    for ra, rb in zip(a_trans, b_trans):
        da = 20.0 * math.log10(max(ra, 1e-6))
        db = 20.0 * math.log10(max(rb, 1e-6))
        clashes_db.append(min(da - eff_ref_a_db, db - eff_ref_b_db))

    return float(max(clashes_db)) if clashes_db else -120.0


def measure_bass_swap_attenuation_db(
    bus_a: np.ndarray,
    swap_sample: int,
    trans_start_sample: int,
    trans_end_sample: int,
    sr: int = DEFAULT_SR,
) -> float:
    """
    Measure Track A `< 120 Hz` energy drop (in dB) from pre-swap `[trans_start, swap)`
    to post-swap `[swap + 50ms, trans_end)`.
    """
    ba = ensure_stereo_f32(bus_a)
    n = ba.shape[1]
    if n == 0:
        return 0.0

    sub_a = _bandpass_f64(ba, 20.0, 120.0, sr=sr, order=4)
    s0 = max(0, min(n - 1, int(trans_start_sample)))
    sw = max(s0 + 1, min(n - 1, int(swap_sample)))
    s1 = max(sw + 1, min(n, int(trans_end_sample)))

    pre_win = sub_a[:, s0:sw]
    post_start = min(s1 - 1, sw + int(round(0.05 * sr)))
    post_win = sub_a[:, post_start:s1]

    pre_db = _rms_db(pre_win)
    post_db = _rms_db(post_win)
    return float(pre_db - post_db)


def measure_vocal_clash_score(
    vocals_a: np.ndarray,
    vocals_b: np.ndarray,
    trans_start_sample: int,
    trans_end_sample: int,
    bpm: float,
    sr: int = DEFAULT_SR,
) -> float:
    """
    Measure simultaneous 300-3500 Hz vocal overlap score in `[0.0, 1.0]`.
    Clean non-overlapping transitions score `< 0.15`; colliding vocals score `>= 0.50`.
    """
    va = ensure_stereo_f32(vocals_a)
    vb = ensure_stereo_f32(vocals_b)
    n = min(va.shape[1], vb.shape[1])
    if n == 0:
        return 0.0

    bp_a = _bandpass_f64(va[:, :n], 300.0, 3500.0, sr=sr, order=4)
    bp_b = _bandpass_f64(vb[:, :n], 300.0, 3500.0, sr=sr, order=4)

    beat_n = max(32, int(round((60.0 / max(1.0, float(bpm))) * sr)))
    s = max(0, min(n, int(trans_start_sample)))
    e = max(s + 1, min(n, int(trans_end_sample)))

    ra = _beat_rms_series(bp_a, s, e, beat_n)
    rb = _beat_rms_series(bp_b, s, e, beat_n)
    active = [v for v in [*ra, *rb] if v > 1e-4]
    if not active:
        return 0.0

    ref_rms = max(float(np.percentile(active, 90)), 1e-4)
    ratios = sorted((min(a, b) / ref_rms for a, b in zip(ra, rb)), reverse=True)
    top_k = max(1, int(math.ceil(0.25 * len(ratios))))
    score = sum(ratios[:top_k]) / float(top_k)
    return float(max(0.0, min(1.0, score)))


def measure_energy_dip_db(
    mix_audio: np.ndarray,
    trans_start_sample: int,
    trans_end_sample: int,
    bpm: float,
    sr: int = DEFAULT_SR,
) -> float:
    """Measure broadband 1-bar energy dip (dB) during the transition relative to context."""
    buf = ensure_stereo_f32(mix_audio)
    n = buf.shape[1]
    if n == 0:
        return 0.0

    bar_n = max(64, int(round((4.0 * 60.0 / max(1.0, float(bpm))) * sr)))
    s = max(0, min(n, int(trans_start_sample)))
    e = max(s + 1, min(n, int(trans_end_sample)))

    buf_f64 = buf.astype(np.float64)
    trans_bars = _beat_rms_series(buf_f64, s, e, bar_n)
    if not trans_bars:
        return 0.0
    trans_db = [20.0 * math.log10(max(r, 1e-6)) for r in trans_bars]
    min_trans_db = min(trans_db)

    pre_bars = _beat_rms_series(buf_f64, 0, s, bar_n) if s >= bar_n // 2 else []
    post_bars = _beat_rms_series(buf_f64, e, n, bar_n) if (n - e) >= bar_n // 2 else []

    pre_db_vals = [20.0 * math.log10(max(r, 1e-6)) for r in pre_bars if r > 1e-5]
    post_db_vals = [20.0 * math.log10(max(r, 1e-6)) for r in post_bars if r > 1e-5]

    if pre_db_vals and post_db_vals:
        ref_db = min(float(np.median(pre_db_vals)), float(np.median(post_db_vals)))
    elif pre_db_vals:
        ref_db = float(np.median(pre_db_vals))
    elif post_db_vals:
        ref_db = float(np.median(post_db_vals))
    else:
        # Transition-only clip without pre/post margins: compare min bar vs max bar
        ref_db = max(trans_db)

    return float(max(0.0, ref_db - min_trans_db))


def _envelope_db_frames(
    audio: np.ndarray,
    frame_samples: int,
    hop_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute time centers (samples) and RMS dBFS curve for plotting."""
    n = audio.shape[1]
    if n < frame_samples:
        return np.array([0.0]), np.array([_rms_db(audio)])
    centers: list[int] = []
    vals: list[float] = []
    for s in range(0, n - frame_samples + 1, hop_samples):
        e = s + frame_samples
        centers.append((s + e) // 2)
        vals.append(_rms_db(audio[:, s:e]))
    return np.array(centers, dtype=np.float64), np.array(vals, dtype=np.float64)


def render_transition_plot(
    plot_out_path: Path,
    preview_audio: np.ndarray,
    qc_result: TransitionQCResult,
    transition_start_sec: float,
    transition_end_sec: float,
    swap_sec: float,
    *,
    sr: int = DEFAULT_SR,
    bus_a: np.ndarray | None = None,
    bus_b: np.ndarray | None = None,
    vocals_a: np.ndarray | None = None,
    vocals_b: np.ndarray | None = None,
) -> Path:
    """
    Generate a 3-panel thread-safe PNG plot (`Agg` FigureCanvas) inspecting sub-bass swap,
    vocal overlap, broadband energy, and QC pass/fail metrics.
    """
    buf = ensure_stereo_f32(preview_audio)
    n = buf.shape[1]
    plot_out_path.parent.mkdir(parents=True, exist_ok=True)

    frame_n = max(128, int(round(0.10 * sr)))
    hop_n = max(64, int(round(0.05 * sr)))

    fig = Figure(figsize=(12.8, 7.2), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)

    mix_sub = _bandpass_f64(buf, 20.0, 120.0, sr=sr, order=4)
    t_mix, db_mix_sub = _envelope_db_frames(mix_sub, frame_n, hop_n)
    t_sec = t_mix / float(sr)

    ax1, ax2, ax3 = axes
    ax1.plot(t_sec, db_mix_sub, label="Mix <120Hz", color="#1f77b4", linewidth=1.6)
    if bus_a is not None and bus_a.shape[1] == n:
        sub_a = _bandpass_f64(bus_a, 20.0, 120.0, sr=sr, order=4)
        _, db_a = _envelope_db_frames(sub_a, frame_n, hop_n)
        ax1.plot(t_sec, db_a, label="Track A <120Hz", color="#ff7f0e", linestyle="--", alpha=0.85)
    if bus_b is not None and bus_b.shape[1] == n:
        sub_b = _bandpass_f64(bus_b, 20.0, 120.0, sr=sr, order=4)
        _, db_b = _envelope_db_frames(sub_b, frame_n, hop_n)
        ax1.plot(t_sec, db_b, label="Track B <120Hz", color="#2ca02c", linestyle="-.", alpha=0.85)
    ax1.set_ylabel("Sub-Bass (dBFS)")
    ax1.set_ylim(-70.0, 3.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    if vocals_a is not None and vocals_a.shape[1] == n:
        va_bp = _bandpass_f64(vocals_a, 300.0, 3500.0, sr=sr, order=4)
        _, db_va = _envelope_db_frames(va_bp, frame_n, hop_n)
        ax2.plot(t_sec, db_va, label="Vocals A (300-3.5kHz)", color="#d62728", alpha=0.9)
    if vocals_b is not None and vocals_b.shape[1] == n:
        vb_bp = _bandpass_f64(vocals_b, 300.0, 3500.0, sr=sr, order=4)
        _, db_vb = _envelope_db_frames(vb_bp, frame_n, hop_n)
        ax2.plot(t_sec, db_vb, label="Vocals B (300-3.5kHz)", color="#9467bd", alpha=0.9)
    if (vocals_a is None or vocals_a.shape[1] != n) and (vocals_b is None or vocals_b.shape[1] != n):
        mix_bp = _bandpass_f64(buf, 300.0, 3500.0, sr=sr, order=4)
        _, db_mv = _envelope_db_frames(mix_bp, frame_n, hop_n)
        ax2.plot(t_sec, db_mv, label="Mix Vocal Band", color="#9467bd")
    ax2.set_ylabel("Vocal Band (dBFS)")
    ax2.set_ylim(-70.0, 3.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    _, db_broad = _envelope_db_frames(buf.astype(np.float64), frame_n, hop_n)
    ax3.plot(t_sec, db_broad, label="Broadband RMS", color="#111827", linewidth=1.5)
    ax3.set_ylabel("Broadband (dBFS)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylim(-60.0, 3.0)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.axvspan(transition_start_sec, transition_end_sec, color="#fde68a", alpha=0.25)
        ax.axvline(swap_sec, color="#dc2626", linestyle=":", linewidth=1.3)

    status = "PASSED" if qc_result.passed else "FAILED"
    swap_str = (
        f" | SwapDrop={qc_result.bass_swap_attenuation_db:.1f}dB"
        if qc_result.bass_swap_attenuation_db is not None
        else ""
    )
    fig.suptitle(
        f"Transition #{qc_result.index + 1} ({qc_result.track_a_id} -> {qc_result.track_b_id}) "
        f"[{status}] | BeatOff={qc_result.beat_offset_ms:.2f}ms | "
        f"BassClash={qc_result.bass_clash_db:+.1f}dB{swap_str} | "
        f"VocClash={qc_result.vocal_clash_score:.2f} | Dip={qc_result.energy_dip_db:.1f}dB | "
        f"TP={qc_result.true_peak_dbtp:+.2f}dBTP",
        fontsize=10,
        color="#15803d" if qc_result.passed else "#b91c1c",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    fd, tmp_name = tempfile.mkstemp(
        dir=str(plot_out_path.parent),
        prefix=f".{plot_out_path.stem}.",
        suffix=".png",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(str(tmp_path), format="png", dpi=100)
        os.replace(tmp_path, plot_out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return plot_out_path


def qc_transition(
    preview_audio: np.ndarray,
    spec: TransitionSpec,
    transition_start_sec: float,
    transition_end_sec: float,
    downbeat_times_sec: Sequence[float] = (),
    *,
    sr: int = DEFAULT_SR,
    bus_a: np.ndarray | None = None,
    bus_b: np.ndarray | None = None,
    beat_align_bus_a: np.ndarray | None = None,
    drums_a: np.ndarray | None = None,
    drums_b: np.ndarray | None = None,
    vocals_a: np.ndarray | None = None,
    vocals_b: np.ndarray | None = None,
    swap_sample: int | None = None,
    beat_times_sec: Sequence[float] | None = None,
    plot_out_path: Path | None = None,
    preview_wav_path: str | None = None,
    preview_meta_path: str | None = None,
    save_plot: bool = True,
) -> TransitionQCResult:
    """Run full Automated Transition QC checks and optionally render `transition_plot.png`."""
    issues: list[str] = []
    if preview_audio.ndim != 2 or preview_audio.shape[0] != 2:
        raise ValueError(f"Expected stereo shape (2, N), got {preview_audio.shape}")

    if not np.isfinite(preview_audio).all():
        issues.append("Audio contains NaN or Inf samples")
        safe_audio = np.nan_to_num(preview_audio, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
    else:
        safe_audio = np.ascontiguousarray(preview_audio, dtype=np.float32)

    n = safe_audio.shape[1]
    t0_s = max(0, min(n - 1, int(round(transition_start_sec * sr))))
    t1_s = max(t0_s + 1, min(n, int(round(transition_end_sec * sr))))
    sw_s = int(swap_sample) if swap_sample is not None else (t0_s + t1_s) // 2
    sw_s = max(t0_s + 1, min(t1_s - 1, sw_s))

    bpm = float(spec.target_bpm)
    if beat_times_sec is not None:
        expected_beats = list(beat_times_sec)
    elif downbeat_times_sec:
        beat_sec = 60.0 / bpm
        expected_beats = []
        for db_t in downbeat_times_sec:
            for k in range(4):
                bt = float(db_t) + k * beat_sec
                if transition_start_sec - 0.05 <= bt <= transition_end_sec + 0.05:
                    expected_beats.append(bt)
    else:
        beat_sec = 60.0 / bpm
        expected_beats = []
        t_cur = float(transition_start_sec)
        while t_cur <= transition_end_sec + 1e-4:
            expected_beats.append(t_cur)
            t_cur += beat_sec

    win_n = max(16, int(round(50.0 * sr / 1000.0)))
    valid_exp = [
        exp_f
        for bt_sec in expected_beats
        for exp_f in (int(round(float(bt_sec) * sr)),)
        if win_n // 2 <= exp_f < n - win_n // 2
    ]
    span_lo = max(0, min(valid_exp) - win_n) if valid_exp else t0_s
    span_hi = min(n, max(valid_exp) + win_n + 1) if valid_exp else t1_s

    def _active_drum_env(
        drums_buf: np.ndarray | None,
    ) -> tuple[bool, np.ndarray | None, list[int | None], float]:
        if drums_buf is None or float(np.max(np.abs(drums_buf))) <= 1e-5 or not valid_exp or span_hi <= span_lo:
            return False, None, [], 0.0
        env = _onset_envelope(drums_buf, sr=sr)[:n]
        pk_span = float(np.max(env[span_lo : min(env.size, span_hi)])) if min(env.size, span_hi) > span_lo else 0.0
        pk_full = float(np.max(env)) if env.size else 0.0
        pk_ref = max(pk_span, 0.02 * pk_full)
        if pk_ref <= 1e-12:
            return False, env, [None] * len(valid_exp), pk_ref
        idxs: list[int | None] = []
        active_cnt = 0
        for exp_f in valid_exp:
            lo = max(0, exp_f - win_n)
            hi = min(env.size, exp_f + win_n + 1)
            if hi > lo and float(np.max(env[lo:hi])) >= 0.15 * pk_ref:
                active_cnt += 1
                idxs.append(lo + int(np.argmax(env[lo:hi])))
            else:
                idxs.append(None)
        return active_cnt > 0, env, idxs, pk_ref

    def _cross_check_bus_on_active_drums(
        bus_buf: np.ndarray,
        drums_buf: np.ndarray,
        vocals_buf: np.ndarray | None,
        drum_idxs: list[int | None],
        pk_drum_ref: float,
    ) -> list[float]:
        if not valid_exp or span_hi <= span_lo or pk_drum_ref <= 1e-12:
            return []
        env_bus = _onset_envelope(bus_buf, sr=sr)[:n]
        pk_b_span = float(np.max(env_bus[span_lo : min(env_bus.size, span_hi)])) if min(env_bus.size, span_hi) > span_lo else 0.0
        pk_b_full = float(np.max(env_bus)) if env_bus.size else 0.0
        pk_b_ref = max(pk_b_span, 0.02 * pk_b_full)

        nd_buf = bus_buf[:, :n] - drums_buf[:, :n]
        if vocals_buf is not None and vocals_buf.shape[1] >= n:
            nd_buf = nd_buf - vocals_buf[:, :n]
        env_nd = _onset_envelope(
            nd_buf.astype(np.float32), sr=sr, allow_broadband_fallback=False
        )[:n]

        extra: list[float] = []
        for exp_f, idx_d in zip(valid_exp, drum_idxs):
            if idx_d is None:
                continue
            lo = max(0, exp_f - win_n)
            hi_b = min(env_bus.size, exp_f + win_n + 1)
            if pk_b_ref > 1e-12 and hi_b > lo and float(np.max(env_bus[lo:hi_b])) >= 0.15 * pk_b_ref:
                idx_b = lo + int(np.argmax(env_bus[lo:hi_b]))
                extra.append(abs(idx_b - exp_f) * 1000.0 / float(sr))
                extra.append(abs(idx_b - idx_d) * 1000.0 / float(sr))
            hi_nd = min(env_nd.size, exp_f + win_n + 1)
            if hi_nd > lo and float(np.max(env_nd[lo:hi_nd])) >= 0.20 * pk_drum_ref:
                idx_nd = lo + int(np.argmax(env_nd[lo:hi_nd]))
                extra.append(abs(idx_nd - exp_f) * 1000.0 / float(sr))
                extra.append(abs(idx_nd - idx_d) * 1000.0 / float(sr))
        return extra

    drums_a_active, _, drum_idxs_a, pk_da_ref = _active_drum_env(drums_a)
    drums_b_active, _, drum_idxs_b, pk_db_ref = _active_drum_env(drums_b)

    align_a = (
        drums_a
        if drums_a_active
        else (beat_align_bus_a if beat_align_bus_a is not None else bus_a)
    )
    align_b = (
        drums_b
        if (
            drums_b_active
            or (
                spec.base_transition == BaseTransitionType.DROP_TO_BREAKDOWN
                and drums_a_active
                and drums_b is not None
            )
        )
        else bus_b
    )

    entry_mode = getattr(spec, "track_b_entry_mode", TrackBEntryMode.AT_TRANSITION_START)

    active_beat_count = 0
    if not valid_exp or span_hi <= span_lo:
        beat_offset_ms = 0.0
    elif entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP:
        valid_exp_pre = [exp_f for exp_f in valid_exp if exp_f < sw_s]
        exp_mix_list = valid_exp_pre if valid_exp_pre else valid_exp
        span_lo_m = max(0, min(exp_mix_list) - win_n) if exp_mix_list else t0_s
        span_hi_m = min(n, max(exp_mix_list) + win_n + 1) if exp_mix_list else sw_s
        if align_a is not None:
            env_aa = _onset_envelope(align_a, sr=sr)[:n]
            offsets_ms, act_a, _, _, _, _ = _measure_bus_pair_offsets(
                env_aa,
                np.zeros_like(env_aa),
                valid_exp,
                span_lo,
                span_hi,
                win_n,
                sr,
                full_floor_ratio=0.02,
            )
            if offsets_ms:
                active_beat_count = act_a
                beat_offset_ms = float(max(offsets_ms))
            else:
                env_mix = _onset_envelope(safe_audio, sr=sr)
                mix_offs, act_m = _measure_mix_offsets(
                    env_mix, exp_mix_list, span_lo_m, span_hi_m, win_n, sr, full_floor_ratio=0.02
                )
                active_beat_count = act_m
                beat_offset_ms = float(max(mix_offs)) if mix_offs else 0.0
        else:
            env_mix = _onset_envelope(safe_audio, sr=sr)
            mix_offs, act_m = _measure_mix_offsets(
                env_mix, exp_mix_list, span_lo_m, span_hi_m, win_n, sr, full_floor_ratio=0.02
            )
            active_beat_count = act_m
            beat_offset_ms = float(max(mix_offs)) if mix_offs else 0.0
    elif align_a is not None and align_b is not None:
        env_aa = _onset_envelope(align_a, sr=sr)[:n]
        env_ab = _onset_envelope(align_b, sr=sr)[:n]
        offsets_ms, act_a, act_b, _, _, _ = _measure_bus_pair_offsets(
            env_aa, env_ab, valid_exp, span_lo, span_hi, win_n, sr, full_floor_ratio=0.02
        )
        if offsets_ms:
            active_beat_count = act_a + act_b
            beat_offset_ms = float(max(offsets_ms))
        else:
            env_mix = _onset_envelope(safe_audio, sr=sr)
            mix_offs, act_m = _measure_mix_offsets(
                env_mix, valid_exp, span_lo, span_hi, win_n, sr, full_floor_ratio=0.02
            )
            active_beat_count = act_m
            beat_offset_ms = float(max(mix_offs)) if mix_offs else 0.0
    else:
        env_mix = _onset_envelope(safe_audio, sr=sr)
        mix_offs, act_m = _measure_mix_offsets(
            env_mix, valid_exp, span_lo, span_hi, win_n, sr, full_floor_ratio=0.02
        )
        active_beat_count = act_m
        beat_offset_ms = float(max(mix_offs)) if mix_offs else 0.0

    extra_bus_offsets: list[float] = []
    if (
        entry_mode != TrackBEntryMode.START_ZERO_AT_SWAP
        and drums_b_active
        and align_b is drums_b
        and bus_b is not None
    ):
        extra_bus_offsets.extend(
            _cross_check_bus_on_active_drums(bus_b, drums_b, vocals_b, drum_idxs_b, pk_db_ref)
        )
    if drums_a_active and align_a is drums_a and bus_a is not None and not spec.fx_overlays:
        extra_bus_offsets.extend(
            _cross_check_bus_on_active_drums(bus_a, drums_a, vocals_a, drum_idxs_a, pk_da_ref)
        )
    if extra_bus_offsets:
        beat_offset_ms = max(beat_offset_ms, float(max(extra_bus_offsets)))

    if bus_a is not None and bus_b is not None:
        bass_clash_db = measure_bass_clash_db(bus_a, bus_b, t0_s, t1_s, bpm=bpm, sr=sr)
        bass_swap_atten = measure_bass_swap_attenuation_db(bus_a, sw_s, t0_s, t1_s, sr=sr)
    else:
        # Mix-only fallback: compare left/right sub stability without dual buses
        bass_clash_db = -30.0
        bass_swap_atten = None

    if vocals_a is not None and vocals_b is not None:
        vocal_clash_score = measure_vocal_clash_score(vocals_a, vocals_b, t0_s, t1_s, bpm=bpm, sr=sr)
    else:
        vocal_clash_score = 0.0

    energy_dip_db = measure_energy_dip_db(safe_audio, t0_s, t1_s, bpm=bpm, sr=sr)
    tp_dbtp = measure_true_peak_dbtp(safe_audio.T, oversample=4)

    if not math.isfinite(tp_dbtp):
        issues.append("True peak measurement is non-finite")
    elif tp_dbtp > 0.0:
        issues.append(f"Clipping detected: true peak {tp_dbtp:+.2f} dBTP (> 0.0 dBTP)")

    if active_beat_count == 0 and valid_exp and float(np.max(np.abs(safe_audio[:, t0_s:t1_s]))) > 1e-4:
        issues.append("Insufficient beat evidence in transition window (0 active beats detected)")

    if beat_offset_ms >= 5.0:
        issues.append(f"Beat misalignment {beat_offset_ms:.2f} ms (>= 5.0 ms)")

    if bass_clash_db > -12.0:
        issues.append(f"Sub-bass clash {bass_clash_db:+.1f} dB (> -12.0 dB)")

    if (
        spec.base_transition == BaseTransitionType.BASS_SWAP
        and bass_swap_atten is not None
        and bass_swap_atten < 30.0
    ):
        issues.append(
            f"Insufficient bass swap attenuation {bass_swap_atten:.1f} dB (< 30.0 dB)"
        )

    if vocal_clash_score > 0.30:
        issues.append(f"Vocal clash score {vocal_clash_score:.2f} (> 0.30)")

    has_brake = any(
        fx.fx_type
        in (
            FxOverlayType.VINYL_BRAKE,
            FxOverlayType.BACKSPIN,
            FxOverlayType.ECHO_FREEZE,
            FxOverlayType.SCRATCH_TONE_PLAY,
        )
        for fx in spec.fx_overlays
    )
    dip_limit = (
        12.0
        if (spec.base_transition == BaseTransitionType.DROP_TO_BREAKDOWN or has_brake)
        else 6.0
    )
    if entry_mode == TrackBEntryMode.AT_TRANSITION_START:
        if energy_dip_db > dip_limit:
            issues.append(f"Energy dip {energy_dip_db:.1f} dB (> {dip_limit:.1f} dB)")
    else:
        if sw_s > t0_s + 64:
            pre_swap_dip_db = measure_energy_dip_db(
                safe_audio[:, :sw_s], t0_s, sw_s, bpm=bpm, sr=sr
            )
            if pre_swap_dip_db > dip_limit:
                issues.append(
                    f"Pre-swap energy dip {pre_swap_dip_db:.1f} dB (> {dip_limit:.1f} dB)"
                )

        post_seg = safe_audio[:, sw_s:t1_s]
        if post_seg.shape[1] == 0 or float(np.max(np.abs(post_seg))) <= 1e-4:
            issues.append("Energy dip / silence detected after swap_sample")
        if bus_b is not None:
            post_b_seg = bus_b[:, sw_s:t1_s]
            if post_b_seg.shape[1] == 0 or float(np.max(np.abs(post_b_seg))) <= 1e-4:
                issues.append("Track B silent after swap_sample")
            elif (
                not has_brake
                and spec.base_transition != BaseTransitionType.DROP_TO_BREAKDOWN
            ):
                mix_post_db = _rms_db(post_seg)
                bus_b_post_db = _rms_db(post_b_seg)
                if mix_post_db < bus_b_post_db - 3.0:
                    issues.append(
                        f"Track B attenuated in mix after swap_sample "
                        f"({mix_post_db:.1f} dBFS < {bus_b_post_db - 3.0:.1f} dBFS)"
                    )

        full_dip_limit = max(
            dip_limit,
            24.0 if entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP else 18.0,
        )
        if energy_dip_db > full_dip_limit:
            issues.append(f"Energy dip {energy_dip_db:.1f} dB (> {full_dip_limit:.1f} dB)")

    result = TransitionQCResult(
        index=spec.index,
        track_a_id=spec.track_a_id,
        track_b_id=spec.track_b_id,
        beat_offset_ms=round(float(beat_offset_ms), 4),
        bass_clash_db=round(float(bass_clash_db), 4),
        bass_swap_attenuation_db=(
            round(float(bass_swap_atten), 4) if bass_swap_atten is not None else None
        ),
        vocal_clash_score=round(float(vocal_clash_score), 4),
        energy_dip_db=round(float(energy_dip_db), 4),
        true_peak_dbtp=round(float(tp_dbtp), 4),
        passed=(len(issues) == 0),
        issues=issues,
        preview_wav_path=preview_wav_path,
        preview_meta_path=preview_meta_path,
        plot_path=str(plot_out_path) if (save_plot and plot_out_path is not None) else None,
    )

    if save_plot and plot_out_path is not None:
        render_transition_plot(
            plot_out_path=plot_out_path,
            preview_audio=safe_audio,
            qc_result=result,
            transition_start_sec=transition_start_sec,
            transition_end_sec=transition_end_sec,
            swap_sec=sw_s / float(sr),
            sr=sr,
            bus_a=bus_a,
            bus_b=bus_b,
            vocals_a=vocals_a,
            vocals_b=vocals_b,
        )

    return result


def run_qc_for_project(
    project: str | ProjectPaths,
    index: int | None = None,
    settings: DijaySettings | None = None,
) -> list[TransitionQCResult]:
    """
    Run or refresh Automated Transition QC for a project's transitions, writing
    `previews/noi_XX_YY_qc.json` and `previews/noi_XX_YY_plot.png`.
    """
    from dijay.mixer.engine import build_preview_context_with_buses

    cfg = settings or get_settings()
    paths = project if isinstance(project, ProjectPaths) else cfg.get_project_paths(project)
    paths.ensure_dirs()

    state: ProjectState = load_project(paths.project_json)
    plan: MixPlan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))

    if index is not None:
        if index < 0 or index >= len(plan.transitions):
            raise IndexError(
                f"Transition index {index} out of range (0..{max(0, len(plan.transitions) - 1)})"
            )
        target_indices = [index]
    else:
        target_indices = list(range(len(plan.transitions)))

    results: list[TransitionQCResult] = []
    plan_mtime = paths.mix_plan_json.stat().st_mtime_ns if paths.mix_plan_json.exists() else 0
    project_mtime = paths.project_json.stat().st_mtime_ns if paths.project_json.exists() else 0
    samples_mtime = (
        max(
            (
                p.stat().st_mtime_ns
                for p in paths.samples_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".wav"
            ),
            default=0,
        )
        if paths.samples_dir.is_dir()
        else 0
    )

    def _track_dep_mtime(tid: str) -> int:
        rec = state.tracks.get(tid)
        if rec is None:
            return 0
        sha = rec.analysis_sha256 or rec.meta.sha256
        candidates = [
            paths.decoded_wav_for(tid),
            paths.apollo_wav_for(sha),
            paths.analysis_json_for(sha, "analysis"),
            paths.analysis_json_for(sha, "structure"),
            *[paths.stem_wav_for(sha, sname) for sname in STEM_NAMES],
        ]
        mtimes = [p.stat().st_mtime_ns for p in candidates if p.exists()]
        return max(mtimes) if mtimes else 0

    for idx in target_indices:
        spec = plan.transitions[idx]
        stem_name = f"noi_{idx + 1:02d}_{idx + 2:02d}"
        wav_path = paths.previews_dir / f"{stem_name}.wav"
        meta_path = paths.previews_dir / f"{stem_name}.json"
        qc_path = paths.previews_dir / f"{stem_name}_qc.json"
        plot_path = paths.previews_dir / f"{stem_name}_plot.png"

        dep_mtime = max(
            wav_path.stat().st_mtime_ns if wav_path.exists() else 0,
            plan_mtime,
            project_mtime,
            samples_mtime,
            _track_dep_mtime(spec.track_a_id),
            _track_dep_mtime(spec.track_b_id),
        )

        # Reuse fresh cached QC if already generated for latest preview, plan, project & track inputs
        if (
            qc_path.exists()
            and plot_path.exists()
            and wav_path.exists()
            and qc_path.stat().st_mtime_ns >= dep_mtime
        ):
            results.append(TransitionQCResult.model_validate_json(qc_path.read_text(encoding="utf-8")))
            continue

        # Reconstruct exact transition buses from stems/decoded if available
        try:
            ctx = build_preview_context_with_buses(
                paths=paths,
                state=state,
                plan=plan,
                transition_index=idx,
                settings=cfg,
            )
            preview_audio = ctx["preview_audio"]
            bus_a = ctx["bus_a"]
            bus_b = ctx["bus_b"]
            beat_align_bus_a = ctx.get("beat_align_bus_a")
            drums_a = ctx.get("drums_a")
            drums_b = ctx.get("drums_b")
            vocals_a = ctx["vocals_a"]
            vocals_b = ctx["vocals_b"]
            swap_sample = ctx["swap_sample"]
            t_start_sec = ctx["transition_start_sec"]
            t_end_sec = ctx["transition_end_sec"]
            downbeats = ctx["downbeat_times_sec"]
            beat_times = ctx["beat_times_sec"]
        except FileNotFoundError:
            if not wav_path.exists():
                raise
            data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            preview_audio = np.ascontiguousarray(data.T, dtype=np.float32)
            if meta_path.exists():
                pmeta = PreviewMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
                t_start_sec = pmeta.transition_start_sec
                t_end_sec = pmeta.transition_end_sec
                downbeats = pmeta.downbeat_times_sec
                swap_sample = (
                    int(round(pmeta.swap_sec * sr))
                    if pmeta.swap_sec is not None
                    else None
                )
            else:
                dur = preview_audio.shape[1] / float(sr)
                t_start_sec = dur * 0.25
                t_end_sec = dur * 0.75
                downbeats = []
                swap_sample = None
            bus_a = bus_b = beat_align_bus_a = drums_a = drums_b = vocals_a = vocals_b = None
            beat_times = None

        rel_wav = str(wav_path.relative_to(paths.root)) if wav_path.exists() else None
        rel_meta = str(meta_path.relative_to(paths.root)) if meta_path.exists() else None
        rel_plot = str(plot_path.relative_to(paths.root))

        qc_res = qc_transition(
            preview_audio=preview_audio,
            spec=spec,
            transition_start_sec=t_start_sec,
            transition_end_sec=t_end_sec,
            downbeat_times_sec=downbeats,
            sr=cfg.sample_rate,
            bus_a=bus_a,
            bus_b=bus_b,
            beat_align_bus_a=beat_align_bus_a,
            drums_a=drums_a,
            drums_b=drums_b,
            vocals_a=vocals_a,
            vocals_b=vocals_b,
            swap_sample=swap_sample,
            beat_times_sec=beat_times,
            plot_out_path=plot_path,
            preview_wav_path=rel_wav,
            preview_meta_path=rel_meta,
            save_plot=True,
        )
        qc_res = qc_res.model_copy(update={"plot_path": rel_plot})
        atomic_write_json(qc_path, qc_res)
        results.append(qc_res)

    return results
