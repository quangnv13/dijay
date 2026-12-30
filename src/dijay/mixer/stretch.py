"""Stage 4 Time-Stretching & Smooth BPM Ramp Engine (rubberband R3 Finer, float32)."""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

from dijay.config import DijaySettings, get_settings

logger = logging.getLogger(__name__)

MAX_STRETCH_PCT = 6.0
WARN_STRETCH_PCT = 5.0
DEFAULT_SR = 44100
STEM_NAMES: tuple[str, ...] = ("drums", "bass", "vocals", "other")


class StretchLimitError(ValueError):
    """Raised when requested BPM stretch exceeds the hard ±6% limit."""


@dataclass
class StretchResult:
    """Output of a BPM stretch or ramp operation."""

    audio: np.ndarray  # (2, M) float32
    warnings: list[str]
    stretch_pct: float
    beat_times_sec: list[float]


def _get_rubberband_bin() -> str:
    rb = shutil.which("rubberband")
    if rb is None:
        raise RuntimeError(
            "rubberband CLI binary not found on PATH. Install librubberband / rubberband-cli."
        )
    return rb


def _resolve_scratch_dir(scratch_dir: Path | None) -> str | None:
    """Prefer explicit scratch_dir, else RAM-backed /dev/shm when writable on Linux."""
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return str(scratch_dir)
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Validate (2, N) stereo audio with finite samples and return contiguous float32."""
    arr = np.asarray(audio)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected stereo buffer shape (2, N), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Audio buffer contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_bpm_stretch(
    source_bpm: float,
    target_bpm: float,
    max_pct: float | None = None,
    warn_pct: float | None = None,
    *,
    settings: DijaySettings | None = None,
) -> tuple[float, list[str]]:
    """
    Validate BPM stretch percentage against ±max_pct hard limit and ±warn_pct threshold.

    Returns (stretch_pct, warnings). Raises StretchLimitError (ValueError) if abs(pct) > max_pct.
    """
    if source_bpm <= 0.0 or target_bpm <= 0.0:
        raise ValueError(
            f"BPM values must be positive (source_bpm={source_bpm}, target_bpm={target_bpm})"
        )

    cfg = settings or get_settings()
    hard_limit = cfg.max_bpm_stretch_pct if max_pct is None else float(max_pct)
    warn_limit = cfg.warn_bpm_stretch_pct if warn_pct is None else float(warn_pct)

    pct = ((float(target_bpm) - float(source_bpm)) / float(source_bpm)) * 100.0
    warnings: list[str] = []

    if abs(pct) > hard_limit + 1e-6:
        raise StretchLimitError(
            f"BPM stretch {pct:+.2f}% exceeds ±{hard_limit:.1f}% limit "
            f"({source_bpm:.2f} -> {target_bpm:.2f} BPM)"
        )
    if abs(pct) >= warn_limit - 1e-6:
        msg = (
            f"BPM stretch {pct:+.2f}% reaches ±{warn_limit:.1f}% warning threshold "
            f"({source_bpm:.2f} -> {target_bpm:.2f} BPM)"
        )
        logger.warning(msg)
        warnings.append(msg)

    return pct, warnings


def _onset_envelope_f64(audio: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    """Transient/click onset strength envelope (1-6 kHz float64 IIR bandpass with fallback)."""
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
    sig = bp if float(np.max(np.abs(bp))) > 0.02 * (float(np.max(np.abs(mono))) + 1e-12) else mono
    sq = sig * sig
    fast_w = max(8, int(round(0.001 * sr)))
    slow_w = max(32, int(round(0.040 * sr)))
    fast_env = uniform_filter1d(sq, size=fast_w, mode="nearest")
    slow_env = uniform_filter1d(sq, size=slow_w, mode="nearest")
    onset = np.maximum(0.0, fast_env - 0.8 * slow_env)
    if float(np.max(onset)) <= 1e-12:
        return fast_env
    return onset


def estimate_drum_beatgrid_and_bpm(
    drums_2xn: np.ndarray,
    beats_sec: Sequence[float],
    nominal_bpm: float,
    cue_sec: float,
    transition_bars: int,
    *,
    sr: int = DEFAULT_SR,
    onset_env_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> tuple[float, float]:
    """
    Calibrate local fractional BPM and bounded cue phase from isolated `drums` transients
    using contiguous phase-consistent run linear fitting.
    """
    nom_bpm = float(nominal_bpm)
    cue_f = float(cue_sec)
    buf = ensure_stereo_f32(drums_2xn)
    n = buf.shape[1]
    if n == 0 or len(beats_sec) < 4 or nom_bpm <= 0.0 or float(np.max(np.abs(buf))) <= 1e-6:
        return cue_f, nom_bpm

    env = onset_env_fn(buf, sr) if onset_env_fn is not None else _onset_envelope_f64(buf, sr=sr)
    if env.size == 0:
        return cue_f, nom_bpm

    win_n = max(8, int(round(0.045 * sr)))
    all_pks: list[float] = []
    beat_peaks: list[tuple[int, float, float]] = []
    for b_idx, bt in enumerate(beats_sec):
        c = int(round(float(bt) * sr))
        if c < 0 or c >= env.size:
            continue
        lo = max(0, c - win_n)
        hi = min(env.size, c + win_n + 1)
        if hi <= lo:
            continue
        seg = env[lo:hi]
        pk = float(np.max(seg))
        all_pks.append(pk)
        pk_sec = float(lo + int(np.argmax(seg))) / float(sr)
        beat_peaks.append((b_idx, pk, pk_sec))

    if not all_pks:
        return cue_f, nom_bpm

    pk_ref = float(np.percentile(all_pks, 90))
    if pk_ref <= 1e-7:
        return cue_f, nom_bpm

    nom_beat = 60.0 / nom_bpm
    win_lo_sec = cue_f - 16.0 * 4.0 * nom_beat
    win_hi_sec = cue_f + (float(transition_bars) + 16.0) * 4.0 * nom_beat

    active_pts: list[tuple[int, float]] = []
    for b_idx, pk, pk_sec in beat_peaks:
        bt_sec = float(beats_sec[b_idx])
        if win_lo_sec <= bt_sec <= win_hi_sec and pk >= 0.15 * pk_ref:
            active_pts.append((b_idx, pk_sec))

    if len(active_pts) < 4:
        return cue_f, nom_bpm

    idx_arr = np.array([p[0] for p in active_pts], dtype=np.int64)
    pt_arr = np.array([p[1] for p in active_pts], dtype=np.float64)
    idx_diffs = np.diff(idx_arr)
    pt_diffs = np.diff(pt_arr)
    adj_dts = pt_diffs[idx_diffs == 1]
    if adj_dts.size > 0:
        med_dt = float(np.median(adj_dts))
    else:
        med_dt = float(np.median(pt_diffs / np.maximum(1, idx_diffs)))
    if med_dt <= 1e-3 or abs(med_dt - nom_beat) > 0.05 * nom_beat:
        med_dt = nom_beat

    runs: list[list[tuple[int, float]]] = [[(int(idx_arr[0]), float(pt_arr[0]))]]
    for i in range(1, len(idx_arr)):
        prev_idx, prev_pt = runs[-1][-1]
        cur_idx = int(idx_arr[i])
        cur_pt = float(pt_arr[i])
        dk = cur_idx - prev_idx
        dt_step = (cur_pt - prev_pt) / float(max(1, dk))
        if (
            1 <= dk <= 4
            and abs(dt_step - med_dt) < 0.015 * med_dt
            and abs(cur_pt - (prev_pt + dk * med_dt)) < 0.025
        ):
            runs[-1].append((cur_idx, cur_pt))
        else:
            runs.append([(cur_idx, cur_pt)])

    valid_runs = [r for r in runs if len(r) >= 4]
    if not valid_runs:
        return cue_f, nom_bpm

    trans_start = cue_f
    trans_end = cue_f + float(transition_bars) * 4.0 * nom_beat

    def _run_score(run: list[tuple[int, float]]) -> tuple[bool, float, float, int]:
        r_start = run[0][1]
        r_end = run[-1][1]
        overlap_sec = max(0.0, min(r_end, trans_end) - max(r_start, trans_start))
        if r_start <= cue_f <= r_end:
            dist_to_cue = 0.0
        else:
            dist_to_cue = min(abs(r_start - cue_f), abs(r_end - cue_f))
        return (overlap_sec > 0.0, overlap_sec, -dist_to_cue, len(run))

    best_run = max(valid_runs, key=_run_score)
    r_idx = np.array([p[0] for p in best_run], dtype=np.float64)
    r_pts = np.array([p[1] for p in best_run], dtype=np.float64)

    slope, intercept = np.polyfit(r_idx, r_pts, 1)
    resid = np.abs(r_pts - (slope * r_idx + intercept))
    inliers = resid <= 0.005
    if int(np.sum(inliers)) >= 4:
        r_idx = r_idx[inliers]
        r_pts = r_pts[inliers]
        slope, intercept = np.polyfit(r_idx, r_pts, 1)

    true_dt = float(slope)
    if true_dt <= 1e-3:
        return cue_f, nom_bpm

    true_bpm = 60.0 / true_dt
    if abs(true_bpm - nom_bpm) / nom_bpm > 0.025:
        true_bpm = nom_bpm
        true_dt = 60.0 / true_bpm

    wrapped_diffs = ((r_pts - cue_f + 0.5 * true_dt) % true_dt) - 0.5 * true_dt
    pe = float(np.median(wrapped_diffs))

    head_hi = cue_f + min(3, max(1, int(transition_bars))) * 4.0 * true_dt + 0.05
    head_mask = (pt_arr >= cue_f - 0.05) & (pt_arr <= head_hi)
    max_snap_sec = 0.012 if int(np.sum(head_mask)) >= 3 else 0.010

    if abs(true_bpm - nom_bpm) <= 0.02 and abs(pe) <= 0.001:
        return cue_f, nom_bpm

    aligned_cue = cue_f + pe if abs(pe) <= max_snap_sec else cue_f
    return float(aligned_cue), float(true_bpm)


def _align_length(
    audio: np.ndarray,
    target_frames: int,
    sr: int = DEFAULT_SR,
    *,
    fade_tail: bool = True,
) -> np.ndarray:
    """Pad with zeros or trim (with optional 5 ms cosine tail fade) to exact sample length target_frames."""
    n = audio.shape[1]
    if n == target_frames:
        return audio
    if n < target_frames:
        pad = np.zeros((2, target_frames - n), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate([audio, pad], axis=1), dtype=np.float32)

    out = audio[:, :target_frames].copy()
    if fade_tail and n - target_frames > 16:
        fade_n = min(int(round(0.005 * sr)), target_frames // 4)
        if fade_n > 1:
            t = np.arange(fade_n, dtype=np.float32) / float(fade_n)
            fade = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
            out[:, -fade_n:] *= fade
    return np.ascontiguousarray(out, dtype=np.float32)


def time_stretch_audio(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    rate: float = 1.0,
    *,
    fine: bool = True,
    centre_focus: bool = True,
    formant: bool = False,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """
    Constant-rate time-stretch on (2, N) float32 -> (2, M) float32 via rubberband R3 FLOAT WAVs.

    `rate` is tempo multiplier (target_bpm / source_bpm): rate > 1.0 speeds up (shorter output),
    rate < 1.0 slows down (longer output).
    """
    buf = ensure_stereo_f32(audio)
    if rate <= 0.0:
        raise ValueError(f"Stretch rate must be > 0, got {rate}")
    if buf.shape[1] == 0 or abs(rate - 1.0) < 1e-7:
        return buf.copy()

    rb_bin = _get_rubberband_bin()
    tmp_parent = _resolve_scratch_dir(scratch_dir)

    # rubberband CLI clamps output WAV samples to [-1.0, 1.0]; scale hot float32 down & restore
    peak_in = float(np.max(np.abs(buf)))
    headroom_scale = 0.8 / peak_in if peak_in > 0.95 else 1.0
    work_buf = (buf * np.float32(headroom_scale)).astype(np.float32) if headroom_scale != 1.0 else buf

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp_dir:
        td = Path(tmp_dir)
        in_wav = td / "in_f32.wav"
        out_wav = td / "out_f32.wav"
        sf.write(str(in_wav), work_buf.T, sr, subtype="FLOAT")

        cmd = [
            rb_bin,
            "-q",
            "--fine" if fine else "--fast",
            *(["--centre-focus"] if (fine and centre_focus) else []),
            *(["--formant"] if formant else []),
            "--tempo",
            f"{rate:.9f}",
            str(in_wav),
            str(out_wav),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        out_data, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        if out_sr != sr:
            raise RuntimeError(f"Unexpected sample rate {out_sr} from rubberband (expected {sr})")

    out_buf = np.ascontiguousarray(out_data.T, dtype=np.float32)
    if headroom_scale != 1.0:
        out_buf = np.ascontiguousarray(out_buf / np.float32(headroom_scale), dtype=np.float32)
    if not np.isfinite(out_buf).all():
        raise RuntimeError("rubberband output contains NaN or Inf values")
    return out_buf


time_stretch_f32 = time_stretch_audio


def pitch_shift_f32(
    audio: np.ndarray,
    semitones: float,
    sr: int = DEFAULT_SR,
    *,
    fine: bool = True,
    preserve_formants: bool = True,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """Pitch-shift (2, N) float32 preserving exact sample length N via rubberband FLOAT WAVs."""
    buf = ensure_stereo_f32(audio)
    n_frames = buf.shape[1]
    if n_frames == 0 or abs(semitones) < 1e-6:
        return buf.copy()

    rb_bin = _get_rubberband_bin()
    tmp_parent = _resolve_scratch_dir(scratch_dir)

    peak_in = float(np.max(np.abs(buf)))
    headroom_scale = 0.8 / peak_in if peak_in > 0.95 else 1.0
    work_buf = (buf * np.float32(headroom_scale)).astype(np.float32) if headroom_scale != 1.0 else buf

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp_dir:
        td = Path(tmp_dir)
        in_wav = td / "in_f32.wav"
        out_wav = td / "out_f32.wav"
        sf.write(str(in_wav), work_buf.T, sr, subtype="FLOAT")

        cmd = [
            rb_bin,
            "-q",
            "--fine" if fine else "--fast",
            *(["--formant"] if preserve_formants else []),
            "-p",
            f"{semitones:.6f}",
            str(in_wav),
            str(out_wav),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        out_data, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        if out_sr != sr:
            raise RuntimeError(f"Unexpected sample rate {out_sr} from rubberband (expected {sr})")

    out_buf = np.ascontiguousarray(out_data.T, dtype=np.float32)
    if headroom_scale != 1.0:
        out_buf = np.ascontiguousarray(out_buf / np.float32(headroom_scale), dtype=np.float32)
    out_buf = _align_length(out_buf, n_frames, sr=sr)
    if not np.isfinite(out_buf).all():
        raise RuntimeError("rubberband pitch-shift output contains NaN or Inf values")
    return out_buf


def _sanitize_timemap_pairs(
    in_anchor_frames: Sequence[int],
    out_anchor_frames: Sequence[int],
    n_in: int,
    total_out_frames: int,
) -> list[tuple[int, int]]:
    """
    Build strictly increasing positive timemap pairs ending at (n_in, total_out_frames),
    strictly omitting (0, 0) to avoid rubberband R3 --timemap NaN reset bug.
    """
    if len(in_anchor_frames) != len(out_anchor_frames):
        raise ValueError("in_anchor_frames and out_anchor_frames must have identical length")

    pairs: list[tuple[int, int]] = []
    prev_in = 0
    prev_out = 0
    for inf_raw, outf_raw in zip(in_anchor_frames, out_anchor_frames):
        inf = int(inf_raw)
        outf = int(outf_raw)
        if inf <= prev_in or outf <= prev_out:
            continue
        if inf >= n_in or outf >= total_out_frames:
            continue
        pairs.append((inf, outf))
        prev_in = inf
        prev_out = outf

    if prev_in < n_in and prev_out < total_out_frames:
        pairs.append((n_in, total_out_frames))
    elif not pairs:
        pairs.append((n_in, total_out_frames))
    else:
        pairs[-1] = (n_in, total_out_frames)
    return pairs


def time_stretch_timemap(
    audio: np.ndarray,
    in_anchor_frames: Sequence[int],
    out_anchor_frames: Sequence[int],
    total_out_frames: int,
    sr: int = DEFAULT_SR,
    *,
    fine: bool = True,
    centre_focus: bool = True,
    fade_tail: bool = True,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """
    Non-uniform BPM-ramp stretch using rubberband -D <dur> --timemap with FLOAT WAVs.
    Never writes `0 0` into the timemap file.
    """
    buf = ensure_stereo_f32(audio)
    n_in = buf.shape[1]
    if n_in == 0 or total_out_frames <= 0:
        return np.zeros((2, max(0, total_out_frames)), dtype=np.float32)

    pairs = _sanitize_timemap_pairs(in_anchor_frames, out_anchor_frames, n_in, total_out_frames)
    rb_bin = _get_rubberband_bin()
    tmp_parent = _resolve_scratch_dir(scratch_dir)

    peak_in = float(np.max(np.abs(buf)))
    headroom_scale = 0.8 / peak_in if peak_in > 0.95 else 1.0
    work_buf = (buf * np.float32(headroom_scale)).astype(np.float32) if headroom_scale != 1.0 else buf

    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp_dir:
        td = Path(tmp_dir)
        in_wav = td / "in_f32.wav"
        out_wav = td / "out_f32.wav"
        map_txt = td / "timemap.txt"

        sf.write(str(in_wav), work_buf.T, sr, subtype="FLOAT")
        map_txt.write_text("\n".join(f"{a} {b}" for a, b in pairs) + "\n", encoding="utf-8")

        cmd = [
            rb_bin,
            "-q",
            "--fine" if fine else "--fast",
            *(["--centre-focus"] if (fine and centre_focus) else []),
            "-D",
            f"{total_out_frames / float(sr):.9f}",
            "--timemap",
            str(map_txt),
            str(in_wav),
            str(out_wav),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        out_data, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        if out_sr != sr:
            raise RuntimeError(f"Unexpected sample rate {out_sr} from rubberband (expected {sr})")

    out_buf = np.ascontiguousarray(out_data.T, dtype=np.float32)
    if headroom_scale != 1.0:
        out_buf = np.ascontiguousarray(out_buf / np.float32(headroom_scale), dtype=np.float32)
    if not np.isfinite(out_buf).all():
        raise RuntimeError("rubberband timemap output contains NaN or Inf values")
    return _align_length(out_buf, total_out_frames, sr=sr, fade_tail=fade_tail)


def _compute_ramp_anchors(
    n_in: int,
    sr: int,
    source_bpm: float,
    bpm_start: float,
    bpm_end: float,
    beat_times_sec: Sequence[float] | None,
) -> tuple[list[int], list[int], int, list[float]]:
    """Compute exact analytical time-mapping anchors for linear BPM ramp B(u) = B0 + (B1 - B0)*u."""
    dur_in = n_in / float(sr)
    if dur_in <= 0.0:
        return [], [], 0, []

    if beat_times_sec is None:
        beat_dur = 60.0 / float(source_bpm)
        n_beats = max(1, int(math.floor(dur_in / beat_dur + 1e-6)))
        in_beats = [k * beat_dur for k in range(n_beats) if k * beat_dur < dur_in - 1e-4]
    else:
        in_beats = [float(t) for t in beat_times_sec if 0.0 <= float(t) < dur_in - 1e-4]

    delta_bpm = float(bpm_end) - float(bpm_start)

    def map_time(t_in: float) -> float:
        u = max(0.0, min(1.0, t_in / dur_in))
        if abs(delta_bpm) < 1e-5:
            rate = float(bpm_start) / float(source_bpm)
            return t_in / rate
        b_u = float(bpm_start) + delta_bpm * u
        return (dur_in * float(source_bpm) / delta_bpm) * math.log(b_u / float(bpm_start))

    dur_out = map_time(dur_in)
    total_out_frames = max(1, int(round(dur_out * sr)))

    in_anchors: list[int] = []
    out_anchors: list[int] = []
    out_beats_sec: list[float] = []
    for bt in in_beats:
        t_out = map_time(bt)
        out_beats_sec.append(t_out)
        in_f = int(round(bt * sr))
        out_f = int(round(t_out * sr))
        if 0 < in_f < n_in and 0 < out_f < total_out_frames:
            in_anchors.append(in_f)
            out_anchors.append(out_f)

    in_anchors.append(n_in)
    out_anchors.append(total_out_frames)
    return in_anchors, out_anchors, total_out_frames, out_beats_sec


def ramp_bpm_segment(
    audio: np.ndarray,
    sr: int,
    source_bpm: float,
    bpm_start: float,
    bpm_end: float,
    beat_times_sec: Sequence[float] | None = None,
    *,
    max_pct: float | None = None,
    warn_pct: float | None = None,
    scratch_dir: Path | None = None,
    settings: DijaySettings | None = None,
) -> StretchResult:
    """
    Stretch `(2, N)` float32 audio from `source_bpm` with a smooth linear BPM ramp
    from `bpm_start` to `bpm_end`.
    """
    buf = ensure_stereo_f32(audio)
    pct_start, w1 = validate_bpm_stretch(
        source_bpm, bpm_start, max_pct=max_pct, warn_pct=warn_pct, settings=settings
    )
    pct_end, w2 = validate_bpm_stretch(
        source_bpm, bpm_end, max_pct=max_pct, warn_pct=warn_pct, settings=settings
    )
    warnings = list(dict.fromkeys([*w1, *w2]))
    dominant_pct = pct_end if abs(pct_end) >= abs(pct_start) else pct_start

    n_in = buf.shape[1]
    if n_in == 0:
        return StretchResult(audio=buf.copy(), warnings=warnings, stretch_pct=dominant_pct, beat_times_sec=[])

    in_anchors, out_anchors, total_out_frames, out_beats_sec = _compute_ramp_anchors(
        n_in=n_in,
        sr=sr,
        source_bpm=source_bpm,
        bpm_start=bpm_start,
        bpm_end=bpm_end,
        beat_times_sec=beat_times_sec,
    )

    if abs(bpm_end - bpm_start) < 0.05:
        rate = float(bpm_start) / float(source_bpm)
        if abs(rate - 1.0) < 1e-6:
            out_buf = _align_length(buf.copy(), total_out_frames, sr=sr)
        else:
            out_buf = time_stretch_audio(buf, sr=sr, rate=rate, fine=True, scratch_dir=scratch_dir)
            out_buf = _align_length(out_buf, total_out_frames, sr=sr)
    else:
        out_buf = time_stretch_timemap(
            buf,
            in_anchor_frames=in_anchors,
            out_anchor_frames=out_anchors,
            total_out_frames=total_out_frames,
            sr=sr,
            fine=True,
            centre_focus=True,
            scratch_dir=scratch_dir,
        )

    return StretchResult(
        audio=out_buf,
        warnings=warnings,
        stretch_pct=dominant_pct,
        beat_times_sec=out_beats_sec,
    )


def time_stretch_stems(
    stems: Mapping[str, np.ndarray],
    sr: int = DEFAULT_SR,
    rate: float = 1.0,
    *,
    fine: bool = True,
    target_frames: int | None = None,
    fade_tail: bool = True,
    scratch_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Constant-rate time-stretch all stems, enforcing exact sample parity across every stem."""
    if not stems:
        raise ValueError("stems mapping cannot be empty")
    if rate <= 0.0:
        raise ValueError(f"Stretch rate must be > 0, got {rate}")

    validated = {k: ensure_stereo_f32(v) for k, v in stems.items()}
    in_lengths = {v.shape[1] for v in validated.values()}
    if len(in_lengths) != 1:
        raise ValueError(f"Input stems must share exact sample length, got {in_lengths}")
    n_in = next(iter(in_lengths))

    if n_in == 0:
        return {k: v.copy() for k, v in validated.items()}

    expected_frames = target_frames if target_frames is not None else max(1, int(round(n_in / rate)))
    out: dict[str, np.ndarray] = {}
    if abs(rate - 1.0) < 1e-7:
        for k, buf in validated.items():
            out[k] = _align_length(buf.copy(), expected_frames, sr=sr, fade_tail=fade_tail)
        return out

    items = list(validated.items())
    if len(items) == 1:
        k, buf = items[0]
        stretched = time_stretch_audio(buf, sr=sr, rate=rate, fine=fine, scratch_dir=scratch_dir)
        out[k] = _align_length(stretched, expected_frames, sr=sr, fade_tail=fade_tail)
        return out

    max_workers = min(len(items), max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            k: pool.submit(
                time_stretch_audio,
                buf,
                sr=sr,
                rate=rate,
                fine=fine,
                scratch_dir=scratch_dir,
            )
            for k, buf in items
        }
        for k, fut in futures.items():
            out[k] = _align_length(fut.result(), expected_frames, sr=sr, fade_tail=fade_tail)
    return out


def stretch_stems_to_bpm(
    stems: Mapping[str, np.ndarray],
    sr: int,
    source_bpm: float,
    target_bpm: float,
    *,
    target_frames: int | None = None,
    fade_tail: bool = True,
    fine: bool = True,
    max_pct: float | None = None,
    warn_pct: float | None = None,
    settings: DijaySettings | None = None,
    scratch_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Validate BPM limit and time-stretch all 4 stems to `target_bpm` with exact parity."""
    _, warnings = validate_bpm_stretch(
        source_bpm, target_bpm, max_pct=max_pct, warn_pct=warn_pct, settings=settings
    )
    rate = float(target_bpm) / float(source_bpm)
    stretched = time_stretch_stems(
        stems,
        sr=sr,
        rate=rate,
        fine=fine,
        target_frames=target_frames,
        fade_tail=fade_tail,
        scratch_dir=scratch_dir,
    )
    return stretched, warnings


def ramp_bpm_stems(
    stems: Mapping[str, np.ndarray],
    sr: int,
    source_bpm: float,
    bpm_start: float,
    bpm_end: float,
    beat_times_sec: Sequence[float] | None = None,
    *,
    fade_tail: bool = True,
    max_pct: float | None = None,
    warn_pct: float | None = None,
    settings: DijaySettings | None = None,
    scratch_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], list[str], list[float]]:
    """
    Smoothly ramp BPM across all 4 stems using identical timemap anchors so all stems
    stay sample-locked with exact output length.
    """
    if not stems:
        raise ValueError("stems mapping cannot be empty")
    validated = {k: ensure_stereo_f32(v) for k, v in stems.items()}
    in_lengths = {v.shape[1] for v in validated.values()}
    if len(in_lengths) != 1:
        raise ValueError(f"Input stems must share exact sample length, got {in_lengths}")
    n_in = next(iter(in_lengths))

    _, w1 = validate_bpm_stretch(
        source_bpm, bpm_start, max_pct=max_pct, warn_pct=warn_pct, settings=settings
    )
    _, w2 = validate_bpm_stretch(
        source_bpm, bpm_end, max_pct=max_pct, warn_pct=warn_pct, settings=settings
    )
    warnings = list(dict.fromkeys([*w1, *w2]))

    if n_in == 0:
        return {k: v.copy() for k, v in validated.items()}, warnings, []

    in_anchors, out_anchors, total_out_frames, out_beats_sec = _compute_ramp_anchors(
        n_in=n_in,
        sr=sr,
        source_bpm=source_bpm,
        bpm_start=bpm_start,
        bpm_end=bpm_end,
        beat_times_sec=beat_times_sec,
    )

    out: dict[str, np.ndarray] = {}
    if abs(bpm_end - bpm_start) < 0.05:
        rate = float(bpm_start) / float(source_bpm)
        out = time_stretch_stems(
            validated,
            sr=sr,
            rate=rate,
            fine=True,
            target_frames=total_out_frames,
            fade_tail=fade_tail,
            scratch_dir=scratch_dir,
        )
    else:
        items = list(validated.items())
        if len(items) == 1:
            k, buf = items[0]
            out[k] = time_stretch_timemap(
                buf,
                in_anchor_frames=in_anchors,
                out_anchor_frames=out_anchors,
                total_out_frames=total_out_frames,
                sr=sr,
                fine=True,
                centre_focus=True,
                fade_tail=fade_tail,
                scratch_dir=scratch_dir,
            )
        else:
            max_workers = min(len(items), max(1, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    k: pool.submit(
                        time_stretch_timemap,
                        buf,
                        in_anchor_frames=in_anchors,
                        out_anchor_frames=out_anchors,
                        total_out_frames=total_out_frames,
                        sr=sr,
                        fine=True,
                        centre_focus=True,
                        fade_tail=fade_tail,
                        scratch_dir=scratch_dir,
                    )
                    for k, buf in items
                }
                for k, fut in futures.items():
                    out[k] = fut.result()

    return out, warnings, out_beats_sec


ramp_stems_bpm = ramp_bpm_stems
