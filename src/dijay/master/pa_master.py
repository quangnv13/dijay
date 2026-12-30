"""Stage 5 PA-Ready Mastering Chain & 4x Oversampled Lookahead True Peak Limiter."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfilt_zi

from dijay import CHANNELS, SAMPLE_RATE
from dijay.config import DijaySettings, MasteringProfileSpec, get_settings
from dijay.master.stem_dsp import (
    measure_true_peak_2xn_dbtp,
    rbj_peaking_sos,
    validate_stereo_f32,
)
from dijay.models import MasteringProfile

logger = logging.getLogger(__name__)
_CHUNK_SAMPLES = SAMPLE_RATE * 60
_DEFAULT_IN_MEMORY_MINUTES = 20
_MAX_IN_MEMORY_MINUTES = 90


def _in_memory_max_frames(sr: int) -> int:
    """
    Determine maximum stereo float32 length (frames) to process in RAM.
    Defaults to 20 min on constrained hosts and scales up to 90 min when ample RAM is free.
    """
    avail_bytes: int | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_bytes = int(parts[1]) * 1024
                    break
    except OSError:
        avail_bytes = None

    if avail_bytes is None:
        return sr * 60 * _DEFAULT_IN_MEMORY_MINUTES

    # Stereo float32 is ~21.2 MB/min; in-memory mastering holds ~3 buffers (~65 MB/min) + ~200 MB scratch.
    budget_mb = max(0.0, (avail_bytes / (1024.0 * 1024.0)) * 0.35 - 256.0)
    est_minutes = int(budget_mb // 65.0)
    minutes = max(_DEFAULT_IN_MEMORY_MINUTES, min(_MAX_IN_MEMORY_MINUTES, est_minutes))
    return sr * 60 * minutes


@dataclass(frozen=True)
class MasteringMetrics:
    """Measured pre/post loudness, true peak, and convergence metadata."""

    profile: MasteringProfile
    pre_lufs: float
    pre_true_peak_dbtp: float
    post_lufs: float
    post_true_peak_dbtp: float
    applied_gain_db: float
    iterations: int
    sub_25hz_attenuation_db: float | None = None


def resolve_mastering_profile(
    profile: MasteringProfile | str | MasteringProfileSpec,
    settings: DijaySettings | None = None,
) -> tuple[MasteringProfile, MasteringProfileSpec]:
    """Resolve a mastering profile enum/name/spec against settings."""
    cfg = settings or get_settings()
    if isinstance(profile, MasteringProfileSpec):
        prof_enum = MasteringProfile(profile.name)
        return prof_enum, profile

    name = profile.value if isinstance(profile, MasteringProfile) else str(profile).strip().lower()
    if name not in cfg.mastering_profiles:
        valid = ", ".join(sorted(cfg.mastering_profiles.keys()))
        raise ValueError(f"Unknown mastering profile {profile!r}; expected one of: {valid}")
    prof_enum = MasteringProfile(name)
    return prof_enum, cfg.mastering_profiles[name]


def measure_lufs_2xn(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Measure EBU R128 integrated loudness (LUFS) on a `(2, N)` stereo buffer."""
    buf = validate_stereo_f32(audio, name="audio")
    n_samples = buf.shape[1]
    if n_samples == 0 or float(np.max(np.abs(buf))) <= 1e-8:
        return -70.0

    min_samples = int(0.4 * sample_rate) + 1
    if n_samples < min_samples:
        reps = int(math.ceil(min_samples / float(n_samples)))
        tiled = np.tile(buf, (1, reps))[:, :min_samples]
        data_nx2 = tiled.T.astype(np.float64)
    else:
        data_nx2 = buf.T.astype(np.float64)

    meter = pyln.Meter(sample_rate)
    lufs = float(meter.integrated_loudness(data_nx2))
    if not math.isfinite(lufs):
        return -70.0
    return lufs


class _TonalChainState:
    """Causal `float64` single-pass tonal processing state carried across chunks."""

    def __init__(self, sr: int, spec: MasteringProfileSpec) -> None:
        self.sr = int(sr)
        self.spec = spec
        nyq_safe = 0.45 * float(sr)

        # 1. 4th-order Butterworth HPF (28-30 Hz; floor at 29 Hz when 28..29 so 20 Hz cut >= 13.1 dB)
        raw_hpf = float(spec.hpf_hz)
        eff_hpf = max(raw_hpf, 29.0) if 28.0 <= raw_hpf < 29.0 else raw_hpf
        eff_hpf = min(max(eff_hpf, 10.0), nyq_safe)
        self.sos_hpf = butter(4, eff_hpf, btype="highpass", fs=sr, output="sos")
        self.zi_hpf: np.ndarray | None = None

        # 2. Sub-harmonic bass enhancer (70-120 Hz -> rising ZC flip-flop * 30 Hz LP env -> 35-60 Hz)
        self.sub_wet = max(0.0, float(spec.sub_harmonic_wet))
        self.sos_sub_in = butter(4, [70.0, min(120.0, nyq_safe)], btype="bandpass", fs=sr, output="sos")
        self.sos_sub_env = butter(2, min(30.0, nyq_safe), btype="lowpass", fs=sr, output="sos")
        self.sos_sub_out = butter(4, [35.0, min(60.0, nyq_safe)], btype="bandpass", fs=sr, output="sos")
        self.zi_sub_in = np.zeros((self.sos_sub_in.shape[0], 2), dtype=np.float64)
        self.zi_sub_env = np.zeros((self.sos_sub_env.shape[0], 2), dtype=np.float64)
        self.zi_sub_out = np.zeros((self.sos_sub_out.shape[0], 2), dtype=np.float64)
        self.sub_prev_sample: float = 0.0
        self.sub_parity: int = 0

        # 3. Kick body punch (RBJ peaking EQ @ 95-105 Hz, Q=1.4)
        self.sos_kick = rbj_peaking_sos(
            float(spec.kick_punch_hz),
            float(spec.kick_punch_db),
            1.4,
            sr,
        )
        self.zi_kick: np.ndarray | None = None

        # 4. PA dynamic de-harsh (2.5-4.5 kHz dynamic attenuation above -24 dBFS)
        self.deharsh_db = float(spec.deharsh_db)
        lo_dh = min(2500.0, nyq_safe * 0.8)
        hi_dh = min(4500.0, nyq_safe)
        self.sos_deharsh = butter(2, [lo_dh, hi_dh], btype="bandpass", fs=sr, output="sos")
        self.zi_deharsh: np.ndarray | None = None
        alpha_dh = math.exp(-1.0 / max(1.0, 0.020 * float(sr)))
        self.dh_b = np.array([1.0 - alpha_dh], dtype=np.float64)
        self.dh_a = np.array([1.0, -alpha_dh], dtype=np.float64)
        self.zi_dh_env = np.zeros(1, dtype=np.float64)

        # 5. HF air exciter (6-11 kHz -> asymmetric tanh -> 11 kHz HPF)
        self.hf_wet = max(0.0, float(spec.hf_exciter_wet))
        lo_hf = min(6000.0, nyq_safe * 0.6)
        hi_hf = min(11000.0, nyq_safe * 0.92)
        hp_hf = min(11000.0, nyq_safe * 0.92)
        self.hf_enabled = self.hf_wet > 0.0 and hi_hf > lo_hf + 500.0
        if self.hf_enabled:
            self.sos_hf_in = butter(3, [lo_hf, hi_hf], btype="bandpass", fs=sr, output="sos")
            self.sos_hf_out = butter(4, hp_hf, btype="highpass", fs=sr, output="sos")
            self.zi_hf_in: np.ndarray | None = None
            self.zi_hf_out: np.ndarray | None = None

    @staticmethod
    def _init_stereo_zi(sos: np.ndarray, first_col: np.ndarray) -> np.ndarray:
        base = sosfilt_zi(sos)
        return np.stack([base * first_col[0], base * first_col[1]], axis=1)

    def process_chunk(self, chunk_f32: np.ndarray) -> np.ndarray:
        """Process a `(2, M)` `float32` chunk and return `(2, M)` `float32`."""
        if chunk_f32.shape[1] == 0:
            return chunk_f32.copy()

        x64 = chunk_f32.astype(np.float64, copy=False)

        # 1. 4th-order Butterworth HPF
        if self.zi_hpf is None:
            self.zi_hpf = self._init_stereo_zi(self.sos_hpf, x64[:, 0])
        y64, self.zi_hpf = sosfilt(self.sos_hpf, x64, axis=1, zi=self.zi_hpf)

        # 2. Sub-harmonic bass enhancer
        if self.sub_wet > 0.0:
            mid = 0.5 * (y64[0] + y64[1])
            bp_in, self.zi_sub_in = sosfilt(self.sos_sub_in, mid, zi=self.zi_sub_in)

            prev_shifted = np.empty_like(bp_in)
            prev_shifted[0] = self.sub_prev_sample
            if bp_in.shape[0] > 1:
                prev_shifted[1:] = bp_in[:-1]
            self.sub_prev_sample = float(bp_in[-1])

            rising = (prev_shifted <= 0.0) & (bp_in > 0.0)
            toggles = np.cumsum(rising.astype(np.int64)) + self.sub_parity
            self.sub_parity = int(toggles[-1] & 1)
            flip_flop = np.where((toggles & 1) == 0, 1.0, -1.0)

            env, self.zi_sub_env = sosfilt(self.sos_sub_env, np.abs(bp_in), zi=self.zi_sub_env)
            sub_raw = flip_flop * (env * (math.pi * 0.25))
            sub_bp, self.zi_sub_out = sosfilt(self.sos_sub_out, sub_raw, zi=self.zi_sub_out)
            y64 = y64 + (self.sub_wet * sub_bp)[None, :]

        # 3. Kick body punch EQ
        if abs(self.spec.kick_punch_db) > 1e-6:
            if self.zi_kick is None:
                self.zi_kick = self._init_stereo_zi(self.sos_kick, y64[:, 0])
            y64, self.zi_kick = sosfilt(self.sos_kick, y64, axis=1, zi=self.zi_kick)

        # 4. PA dynamic de-harsh
        if self.deharsh_db < 0.0:
            if self.zi_deharsh is None:
                self.zi_deharsh = self._init_stereo_zi(self.sos_deharsh, y64[:, 0])
            x_harsh, self.zi_deharsh = sosfilt(self.sos_deharsh, y64, axis=1, zi=self.zi_deharsh)
            peak_sq = np.max(x_harsh * x_harsh, axis=0)
            env_sq, self.zi_dh_env = lfilter(self.dh_b, self.dh_a, peak_sq, zi=self.zi_dh_env)
            env_db = 10.0 * np.log10(np.maximum(env_sq, 1e-18))

            threshold_db = -24.0
            knee_db = 4.0
            half_k = knee_db * 0.5
            over = env_db - threshold_db
            raw_gr = np.zeros_like(env_db)
            in_knee = (over > -half_k) & (over < half_k)
            above = over >= half_k
            slope = 2.0 / 3.0
            raw_gr[in_knee] = -slope * ((over[in_knee] + half_k) ** 2) / (2.0 * knee_db)
            raw_gr[above] = -slope * over[above]
            gr_db = np.clip(raw_gr, self.deharsh_db, 0.0)
            delta_g = np.power(10.0, gr_db / 20.0) - 1.0
            y64 = y64 + x_harsh * delta_g[None, :]

        # 5. HF air exciter
        if self.hf_enabled:
            if self.zi_hf_in is None:
                self.zi_hf_in = self._init_stereo_zi(self.sos_hf_in, y64[:, 0])
            hf_band, self.zi_hf_in = sosfilt(self.sos_hf_in, y64, axis=1, zi=self.zi_hf_in)
            sat = np.tanh(2.5 * hf_band + 0.15) - math.tanh(0.15)
            if self.zi_hf_out is None:
                self.zi_hf_out = self._init_stereo_zi(self.sos_hf_out, sat[:, 0])
            air, self.zi_hf_out = sosfilt(self.sos_hf_out, sat, axis=1, zi=self.zi_hf_out)
            y64 = y64 + self.hf_wet * air

        y64 = np.nan_to_num(y64, nan=0.0, posinf=0.0, neginf=0.0)
        return y64.astype(np.float32)


def _limit_chunk_4x(
    ctx_f64: np.ndarray,
    trim_left_1x: int,
    core_len_1x: int,
    sr: int,
    lim_ceiling_lin: float,
    g_state: float,
    *,
    lookahead_ms: float = 2.0,
    release_ms: float = 80.0,
) -> tuple[np.ndarray, float]:
    """Run 4x oversampled lookahead + release limiting on one padded context chunk."""
    if core_len_1x <= 0:
        return np.zeros((ctx_f64.shape[0], 0), dtype=np.float64), g_state

    orig_len_1x = ctx_f64.shape[1]
    at_start = trim_left_1x == 0
    at_end = (trim_left_1x + core_len_1x) >= orig_len_1x
    if orig_len_1x > 1:
        ref_l = min(64, orig_len_1x - 1) if at_start else 0
        ref_r = min(64, orig_len_1x - 1) if at_end else 0
        if ref_l > 0 or ref_r > 0:
            ctx_f64 = np.pad(ctx_f64, ((0, 0), (ref_l, ref_r)), mode="reflect")
            trim_left_1x += ref_l

    up = resample_poly(ctx_f64, 4, 1, axis=1)
    peak_4x = np.max(np.abs(up), axis=0)

    trim_left_4x = trim_left_1x * 4
    core_len_4x = core_len_1x * 4
    trim_right_4x = trim_left_4x + core_len_4x

    if float(np.max(peak_4x)) <= lim_ceiling_lin and g_state >= 0.999999:
        down = resample_poly(up, 1, 4, axis=1)
        return down[:, trim_left_1x : trim_left_1x + core_len_1x], 1.0

    req_gain = np.minimum(1.0, lim_ceiling_lin / np.maximum(peak_4x, 1e-12))
    la_samples_4x = max(5, int(round((lookahead_ms / 1000.0) * 4.0 * float(sr))) | 1)
    req_look = -maximum_filter1d(-req_gain, size=la_samples_4x, mode="nearest")

    core_req = req_look[trim_left_4x:trim_right_4x]
    block_sz = 32
    n_blocks = int(math.ceil(core_len_4x / float(block_sz)))
    padded_len = n_blocks * block_sz
    if padded_len > core_len_4x:
        pad_tail = np.full(padded_len - core_len_4x, float(core_req[-1]), dtype=np.float64)
        blk_src = np.concatenate([core_req, pad_tail])
    else:
        blk_src = core_req

    block_min = np.min(blk_src.reshape(n_blocks, block_sz), axis=1)
    rel_alpha = math.exp(-float(block_sz) / max(1.0, (release_ms / 1000.0) * 4.0 * float(sr)))
    one_minus = 1.0 - rel_alpha

    g_blocks = np.empty(n_blocks, dtype=np.float64)
    g = float(g_state)
    for i in range(n_blocks):
        target = float(block_min[i])
        if target < g:
            g = target
        else:
            g = g * rel_alpha + one_minus * target
        g_blocks[i] = g
    next_g_state = g

    g_core = np.repeat(g_blocks, block_sz)[:core_len_4x]
    smooth_win = max(5, min(65, (la_samples_4x // 4) | 1))
    g_core = uniform_filter1d(g_core, size=smooth_win, mode="nearest")
    g_core = np.minimum(req_gain[trim_left_4x:trim_right_4x], g_core)

    g_full = req_look.copy()
    g_full[trim_left_4x:trim_right_4x] = g_core

    limited_up = up * g_full[None, :]
    down = resample_poly(limited_up, 1, 4, axis=1)
    return down[:, trim_left_1x : trim_left_1x + core_len_1x], next_g_state


def _prep_limit_chunk_4x(
    ctx_f64: np.ndarray,
    trim_left_1x: int,
    core_len_1x: int,
    sr: int,
    lim_ceiling_lin: float,
    *,
    lookahead_ms: float = 2.0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int, int, bool]:
    """Phase 1 (GIL-free): 4x upsample, lookahead peak envelope, and block minima for one chunk."""
    orig_len_1x = ctx_f64.shape[1]
    at_start = trim_left_1x == 0
    at_end = (trim_left_1x + core_len_1x) >= orig_len_1x
    if orig_len_1x > 1:
        ref_l = min(64, orig_len_1x - 1) if at_start else 0
        ref_r = min(64, orig_len_1x - 1) if at_end else 0
        if ref_l > 0 or ref_r > 0:
            ctx_f64 = np.pad(ctx_f64, ((0, 0), (ref_l, ref_r)), mode="reflect")
            trim_left_1x += ref_l

    up = resample_poly(ctx_f64, 4, 1, axis=1)
    peak_4x = np.max(np.abs(up), axis=0)
    all_below = float(np.max(peak_4x)) <= lim_ceiling_lin

    trim_left_4x = trim_left_1x * 4
    core_len_4x = core_len_1x * 4
    trim_right_4x = trim_left_4x + core_len_4x

    req_gain = np.minimum(1.0, lim_ceiling_lin / np.maximum(peak_4x, 1e-12))
    la_samples_4x = max(5, int(round((lookahead_ms / 1000.0) * 4.0 * float(sr))) | 1)
    req_look = -maximum_filter1d(-req_gain, size=la_samples_4x, mode="nearest")

    core_req = req_look[trim_left_4x:trim_right_4x]
    block_sz = 32
    n_blocks = int(math.ceil(core_len_4x / float(block_sz)))
    padded_len = n_blocks * block_sz
    if padded_len > core_len_4x:
        pad_tail = np.full(padded_len - core_len_4x, float(core_req[-1]), dtype=np.float64)
        blk_src = np.concatenate([core_req, pad_tail])
    else:
        blk_src = core_req
    block_min = np.min(blk_src.reshape(n_blocks, block_sz), axis=1)

    return up, req_gain, req_look, block_min, trim_left_1x, la_samples_4x, all_below


def _finish_limit_chunk_4x(
    up: np.ndarray,
    req_gain: np.ndarray,
    req_look: np.ndarray,
    g_blocks: np.ndarray | None,
    trim_left_1x: int,
    core_len_1x: int,
    la_samples_4x: int,
) -> np.ndarray:
    """Phase 3 (GIL-free): apply smoothed gain curve at 4x and downsample back to 1x float32."""
    if g_blocks is None:
        down = resample_poly(up, 1, 4, axis=1)
        return down[:, trim_left_1x : trim_left_1x + core_len_1x].astype(np.float32)

    trim_left_4x = trim_left_1x * 4
    core_len_4x = core_len_1x * 4
    trim_right_4x = trim_left_4x + core_len_4x

    g_core = np.repeat(g_blocks, 32)[:core_len_4x]
    smooth_win = max(5, min(65, (la_samples_4x // 4) | 1))
    g_core = uniform_filter1d(g_core, size=smooth_win, mode="nearest")
    g_core = np.minimum(req_gain[trim_left_4x:trim_right_4x], g_core)

    g_full = req_look.copy()
    g_full[trim_left_4x:trim_right_4x] = g_core

    limited_up = up * g_full[None, :]
    down = resample_poly(limited_up, 1, 4, axis=1)
    return down[:, trim_left_1x : trim_left_1x + core_len_1x].astype(np.float32)


def _true_peak_limit_with_tp(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    ceiling_dbtp: float = -1.0,
    *,
    lookahead_ms: float = 2.0,
    release_ms: float = 80.0,
    safety_offset_db: float = 0.15,
    gain_db: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Apply chunked 4x oversampled lookahead True Peak limiting and return `(limited, post_tp_dbtp)`."""
    buf = validate_stereo_f32(audio, name="audio")
    n_samples = buf.shape[1]
    if n_samples == 0:
        return buf, -120.0
    if float(np.max(np.abs(buf))) <= 1e-8:
        return np.zeros_like(buf, dtype=np.float32), -120.0

    gain_lin = 10.0 ** (float(gain_db) / 20.0)
    lim_ceiling_lin = 10.0 ** ((float(ceiling_dbtp) - float(safety_offset_db)) / 20.0)

    out = np.empty((CHANNELS, n_samples), dtype=np.float32)
    pad = 512
    g_state = 1.0

    sub_chunk = min(_CHUNK_SAMPLES, SAMPLE_RATE * 15)
    ranges = [
        (start, min(n_samples, start + sub_chunk))
        for start in range(0, n_samples, sub_chunk)
    ]

    if len(ranges) == 1:
        start, end = ranges[0]
        ctx_start = max(0, start - pad)
        ctx_end = min(n_samples, end + pad)
        ctx = buf[:, ctx_start:ctx_end].astype(np.float64) * gain_lin
        core, g_state = _limit_chunk_4x(
            ctx,
            trim_left_1x=start - ctx_start,
            core_len_1x=end - start,
            sr=sr,
            lim_ceiling_lin=lim_ceiling_lin,
            g_state=g_state,
            lookahead_ms=lookahead_ms,
            release_ms=release_ms,
        )
        out[:, start:end] = core.astype(np.float32)
    else:
        batch_size = min(len(ranges), max(1, os.cpu_count() or 4), 8)
        rel_alpha = math.exp(-32.0 / max(1.0, (release_ms / 1000.0) * 4.0 * float(sr)))
        one_minus = 1.0 - rel_alpha

        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            for b_start in range(0, len(ranges), batch_size):
                batch = ranges[b_start : b_start + batch_size]

                # Phase 1: parallel 4x upsample + lookahead per chunk
                prep_futs = []
                for start, end in batch:
                    ctx_start = max(0, start - pad)
                    ctx_end = min(n_samples, end + pad)
                    ctx = buf[:, ctx_start:ctx_end].astype(np.float64) * gain_lin
                    prep_futs.append(
                        pool.submit(
                            _prep_limit_chunk_4x,
                            ctx,
                            start - ctx_start,
                            end - start,
                            sr,
                            lim_ceiling_lin,
                            lookahead_ms=lookahead_ms,
                        )
                    )
                prepped = [f.result() for f in prep_futs]

                # Phase 2: strictly sequential release envelope recurrence across batch
                g_blocks_list: list[np.ndarray | None] = []
                for _up, _req_gain, _req_look, block_min, _tl, _la, all_below in prepped:
                    if all_below and g_state >= 0.999999:
                        g_blocks_list.append(None)
                        g_state = 1.0
                    else:
                        assert block_min is not None
                        n_blocks = block_min.shape[0]
                        g_blocks = np.empty(n_blocks, dtype=np.float64)
                        g = float(g_state)
                        for i in range(n_blocks):
                            target = float(block_min[i])
                            if target < g:
                                g = target
                            else:
                                g = g * rel_alpha + one_minus * target
                            g_blocks[i] = g
                        g_state = g
                        g_blocks_list.append(g_blocks)

                # Phase 3: parallel gain application + 4x->1x downsample
                fin_futs = []
                for (start, end), (up, req_gain, req_look, _bm, trim_left_1x, la_4x, _ab), g_blocks in zip(
                    batch, prepped, g_blocks_list
                ):
                    assert req_gain is not None and req_look is not None
                    fin_futs.append(
                        (
                            start,
                            end,
                            pool.submit(
                                _finish_limit_chunk_4x,
                                up,
                                req_gain,
                                req_look,
                                g_blocks,
                                trim_left_1x,
                                end - start,
                                la_4x,
                            ),
                        )
                    )
                for start, end, fut in fin_futs:
                    out[:, start:end] = fut.result()

    # Exact post-check ceiling enforcement against downsampling Gibbs overshoot
    post_tp = measure_true_peak_2xn_dbtp(out, oversample=4)
    if post_tp > ceiling_dbtp:
        trim_db = float(ceiling_dbtp) - 0.02 - post_tp
        trim_lin = 10.0 ** (trim_db / 20.0)
        for start in range(0, n_samples, _CHUNK_SAMPLES):
            end = min(n_samples, start + _CHUNK_SAMPLES)
            out[:, start:end] = (out[:, start:end].astype(np.float64) * trim_lin).astype(np.float32)
        post_tp = float(post_tp + trim_db)

    return out, post_tp


def true_peak_limit(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    ceiling_dbtp: float = -1.0,
    *,
    lookahead_ms: float = 2.0,
    release_ms: float = 80.0,
    safety_offset_db: float = 0.15,
    gain_db: float = 0.0,
) -> np.ndarray:
    """Apply chunked 4x oversampled lookahead True Peak limiting on `(2, N)` `float32`."""
    limited, _ = _true_peak_limit_with_tp(
        audio,
        sr=sr,
        ceiling_dbtp=ceiling_dbtp,
        lookahead_ms=lookahead_ms,
        release_ms=release_ms,
        safety_offset_db=safety_offset_db,
        gain_db=gain_db,
    )
    return limited


def _step_lufs_drive(
    drive_db: float,
    post_lufs: float,
    target_lufs: float,
    prev_drive: float | None,
    prev_lufs: float | None,
    lo_drive: float | None,
    hi_drive: float | None,
    *,
    min_drive: float = -36.0,
    max_drive: float = 60.0,
) -> tuple[float, float | None, float | None]:
    """Compute next gain drive via damped secant + bracketed bisection."""
    err = float(target_lufs) - float(post_lufs)
    if err > 0.0:
        lo_drive = drive_db if lo_drive is None else max(lo_drive, drive_db)
    elif err < 0.0:
        hi_drive = drive_db if hi_drive is None else min(hi_drive, drive_db)

    if post_lufs <= -69.5:
        next_drive = float(np.clip(drive_db + min(18.0, max(6.0, err * 0.5)), min_drive, max_drive))
        return next_drive, lo_drive, hi_drive

    slope: float | None = None
    if prev_drive is not None and prev_lufs is not None and abs(drive_db - prev_drive) > 1e-4:
        slope = (post_lufs - prev_lufs) / (drive_db - prev_drive)

    if lo_drive is not None and hi_drive is not None:
        if (hi_drive - lo_drive) < 1e-4:
            return drive_db, lo_drive, hi_drive
        if slope is not None and slope > 0.05:
            sec_cand = drive_db + max(-12.0, min(12.0, err / slope))
        else:
            sec_cand = 0.5 * (lo_drive + hi_drive)
        margin = 0.05 * (hi_drive - lo_drive)
        if (lo_drive + margin) < sec_cand < (hi_drive - margin):
            next_drive = sec_cand
        else:
            next_drive = 0.5 * (lo_drive + hi_drive)
        return float(np.clip(next_drive, min_drive, max_drive)), lo_drive, hi_drive

    if slope is not None:
        if slope > 0.08:
            step = float(np.clip(err / slope, -18.0, 18.0))
        else:
            step = math.copysign(8.0, err)
    else:
        step = float(np.clip(err, -18.0, 18.0))

    next_drive = float(np.clip(drive_db + step, min_drive, max_drive))
    return next_drive, lo_drive, hi_drive


def _sub_25hz_band_sos(sr: int) -> np.ndarray | None:
    if sr < 100:
        return None
    hi = min(24.5, 0.45 * float(sr))
    lo = 4.0
    if hi <= lo + 1.0:
        return None
    return butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")


def _measure_sub_25hz_power_array(audio: np.ndarray, sr: int) -> tuple[float, float]:
    n_samples = audio.shape[1]
    if n_samples == 0:
        return 0.0, 0.0
    sos = _sub_25hz_band_sos(sr)
    if sos is None:
        return 0.0, 0.0
    zi = np.zeros((sos.shape[0], 2, CHANNELS), dtype=np.float64)
    sub_sum = 0.0
    tot_sum = 0.0
    count = 0
    for start in range(0, n_samples, _CHUNK_SAMPLES):
        end = min(n_samples, start + _CHUNK_SAMPLES)
        c64 = audio[:, start:end].astype(np.float64, copy=False)
        bp, zi = sosfilt(sos, c64, axis=1, zi=zi)
        sub_sum += float(np.sum(bp * bp))
        tot_sum += float(np.sum(c64 * c64))
        count += (end - start) * CHANNELS
    if count == 0:
        return 0.0, 0.0
    return sub_sum / float(count), tot_sum / float(count)


def _measure_sub_25hz_power_wav(wav_path: Path, sr: int) -> tuple[float, float]:
    sos = _sub_25hz_band_sos(sr)
    if sos is None:
        return 0.0, 0.0
    zi = np.zeros((sos.shape[0], 2, CHANNELS), dtype=np.float64)
    sub_sum = 0.0
    tot_sum = 0.0
    count = 0
    with sf.SoundFile(str(wav_path), mode="r") as fh:
        while True:
            blk = fh.read(_CHUNK_SAMPLES, dtype="float32", always_2d=True)
            if blk.size == 0:
                break
            if blk.shape[1] == 1:
                blk = np.hstack([blk, blk])
            elif blk.shape[1] > CHANNELS:
                blk = blk[:, :CHANNELS]
            c64 = blk.T.astype(np.float64, copy=False)
            bp, zi = sosfilt(sos, c64, axis=1, zi=zi)
            sub_sum += float(np.sum(bp * bp))
            tot_sum += float(np.sum(c64 * c64))
            count += c64.shape[1] * CHANNELS
    if count == 0:
        return 0.0, 0.0
    return sub_sum / float(count), tot_sum / float(count)


def _compute_sub_25hz_attenuation(
    pre_sub_ms: float,
    pre_tot_ms: float,
    post_sub_ms: float,
    pre_lufs: float,
    post_lufs: float,
) -> float:
    if pre_tot_ms <= 1e-18 or pre_sub_ms <= 1e-12 or pre_sub_ms <= 1e-7 * pre_tot_ms:
        return 0.0
    gain_shift_db = float(post_lufs) - float(pre_lufs)
    pre_sub_norm_db = 10.0 * math.log10(pre_sub_ms) + gain_shift_db
    post_sub_db = 10.0 * math.log10(max(post_sub_ms, 1e-24))
    return round(max(0.0, pre_sub_norm_db - post_sub_db), 3)


def master_audio(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    profile: MasteringProfile | str | MasteringProfileSpec = MasteringProfile.PA_CLUB,
    *,
    profile_spec: MasteringProfileSpec | None = None,
    settings: DijaySettings | None = None,
    return_metrics: bool = False,
) -> np.ndarray | tuple[np.ndarray, MasteringMetrics]:
    """Run single-pass PA tonal mastering + iterative LUFS / 4x TP limiting on `(2, N)` `float32`."""
    x = validate_stereo_f32(audio, name="audio")
    prof_enum, resolved_spec = resolve_mastering_profile(
        profile_spec if profile_spec is not None else profile,
        settings=settings,
    )

    n_samples = x.shape[1]
    if n_samples == 0:
        metrics = MasteringMetrics(
            profile=prof_enum,
            pre_lufs=-70.0,
            pre_true_peak_dbtp=-120.0,
            post_lufs=-70.0,
            post_true_peak_dbtp=-120.0,
            applied_gain_db=0.0,
            iterations=0,
            sub_25hz_attenuation_db=0.0,
        )
        return (x, metrics) if return_metrics else x

    pre_lufs = measure_lufs_2xn(x, sr)
    pre_tp = measure_true_peak_2xn_dbtp(x, oversample=4)

    if float(np.max(np.abs(x))) <= 1e-7 or pre_lufs <= -69.5:
        zeros = np.zeros((CHANNELS, n_samples), dtype=np.float32)
        metrics = MasteringMetrics(
            profile=prof_enum,
            pre_lufs=-70.0,
            pre_true_peak_dbtp=-120.0,
            post_lufs=-70.0,
            post_true_peak_dbtp=-120.0,
            applied_gain_db=0.0,
            iterations=0,
            sub_25hz_attenuation_db=0.0,
        )
        return (zeros, metrics) if return_metrics else zeros

    # Stage A: Single-pass tonal chain in 60s chunks
    chain = _TonalChainState(sr=sr, spec=resolved_spec)
    tonal = np.empty((CHANNELS, n_samples), dtype=np.float32)
    for start in range(0, n_samples, _CHUNK_SAMPLES):
        end = min(n_samples, start + _CHUNK_SAMPLES)
        tonal[:, start:end] = chain.process_chunk(x[:, start:end])

    tonal_lufs = measure_lufs_2xn(tonal, sr)
    if tonal_lufs <= -69.5:
        zeros = np.zeros((CHANNELS, n_samples), dtype=np.float32)
        metrics = MasteringMetrics(
            profile=prof_enum,
            pre_lufs=pre_lufs,
            pre_true_peak_dbtp=pre_tp,
            post_lufs=-70.0,
            post_true_peak_dbtp=-120.0,
            applied_gain_db=0.0,
            iterations=0,
            sub_25hz_attenuation_db=0.0,
        )
        return (zeros, metrics) if return_metrics else zeros

    # Stage B: Iterative Loudness + 4x True Peak Limiting convergence (damped secant + bisection)
    drive_db = float(np.clip(resolved_spec.target_lufs - tonal_lufs, -36.0, 55.0))
    prev_drive: float | None = None
    prev_lufs: float | None = None
    lo_drive: float | None = None
    hi_drive: float | None = None

    best_candidate: np.ndarray | None = None
    best_lufs = tonal_lufs
    best_tp = pre_tp
    best_drive = drive_db
    best_err = float("inf")
    iters = 0

    for it in range(1, 11):
        iters = it
        candidate, post_tp = _true_peak_limit_with_tp(
            tonal,
            sr=sr,
            ceiling_dbtp=resolved_spec.true_peak_dbtp,
            gain_db=drive_db,
        )
        post_lufs = measure_lufs_2xn(candidate, sr)
        abs_err = abs(post_lufs - resolved_spec.target_lufs)

        if best_candidate is None or (post_tp <= resolved_spec.true_peak_dbtp and abs_err < best_err):
            best_candidate = candidate
            best_lufs = post_lufs
            best_tp = post_tp
            best_drive = drive_db
            best_err = abs_err

        if abs_err <= 0.15 and post_tp <= resolved_spec.true_peak_dbtp:
            break

        err = resolved_spec.target_lufs - post_lufs
        if abs(err) < 0.02 and post_tp <= resolved_spec.true_peak_dbtp:
            break

        next_drive, lo_drive, hi_drive = _step_lufs_drive(
            drive_db=drive_db,
            post_lufs=post_lufs,
            target_lufs=resolved_spec.target_lufs,
            prev_drive=prev_drive,
            prev_lufs=prev_lufs,
            lo_drive=lo_drive,
            hi_drive=hi_drive,
            min_drive=-36.0,
            max_drive=60.0,
        )
        if abs(next_drive - drive_db) < 1e-4:
            break
        prev_drive = drive_db
        prev_lufs = post_lufs
        drive_db = next_drive

    assert best_candidate is not None
    candidate = validate_stereo_f32(best_candidate, name="mastered")
    post_lufs = best_lufs
    post_tp = best_tp
    drive_db = best_drive

    if abs(post_lufs - resolved_spec.target_lufs) > 0.5:
        logger.warning(
            "Mastering loudness did not converge within 0.5 LU (profile=%s, post_lufs=%.2f, target=%.2f)",
            prof_enum.value,
            post_lufs,
            resolved_spec.target_lufs,
        )

    pre_sub_ms, pre_tot_ms = _measure_sub_25hz_power_array(x, sr)
    post_sub_ms, _ = _measure_sub_25hz_power_array(candidate, sr)
    sub_25hz_atten = _compute_sub_25hz_attenuation(
        pre_sub_ms=pre_sub_ms,
        pre_tot_ms=pre_tot_ms,
        post_sub_ms=post_sub_ms,
        pre_lufs=pre_lufs,
        post_lufs=post_lufs,
    )

    metrics = MasteringMetrics(
        profile=prof_enum,
        pre_lufs=pre_lufs,
        pre_true_peak_dbtp=pre_tp,
        post_lufs=post_lufs,
        post_true_peak_dbtp=post_tp,
        applied_gain_db=drive_db,
        iterations=iters,
        sub_25hz_attenuation_db=sub_25hz_atten,
    )
    return (candidate, metrics) if return_metrics else candidate


def _measure_wav_lufs_and_tp_streaming(wav_path: Path) -> tuple[float, float]:
    """Measure LUFS and 4x True Peak from a WAV file without holding huge arrays in RAM if very long."""
    info = sf.info(str(wav_path))
    sr = int(info.samplerate)
    n_frames = int(info.frames)
    if n_frames == 0:
        return -70.0, -120.0

    # Up to in-memory budget, direct pyloudnorm + parallel chunked TP is much faster
    if n_frames <= _in_memory_max_frames(sr):
        data_nx2, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
        buf = data_nx2.T
        if buf.shape[0] == 1:
            buf = np.vstack([buf, buf])
        return measure_lufs_2xn(buf, sr), measure_true_peak_2xn_dbtp(buf, oversample=4)

    # Bounded-RAM streaming ITU-R BS.1770-4 K-weighted gated loudness + context-overlapped 4x TP
    meter = pyln.Meter(sr)
    pre_b, pre_a = meter._filters["high_shelf"].b, meter._filters["high_shelf"].a
    rlb_b, rlb_a = meter._filters["high_pass"].b, meter._filters["high_pass"].a
    zi_pre = np.zeros((max(len(pre_a), len(pre_b)) - 1, 2), dtype=np.float64)
    zi_rlb = np.zeros((max(len(rlb_a), len(rlb_b)) - 1, 2), dtype=np.float64)

    step = max(1, int(round(0.1 * sr)))
    block_400 = step * 4
    rem = np.zeros((0, 2), dtype=np.float64)
    block_energies: list[float] = []

    pad = 256
    max_amp = 0.0
    with sf.SoundFile(str(wav_path), mode="r") as fh:
        for start in range(0, n_frames, _CHUNK_SAMPLES):
            end = min(n_frames, start + _CHUNK_SAMPLES)
            ctx_start = max(0, start - pad)
            ctx_end = min(n_frames, end + pad)
            fh.seek(ctx_start)
            ctx = fh.read(ctx_end - ctx_start, dtype="float32", always_2d=True)
            if ctx.size == 0:
                break
            if ctx.shape[1] == 1:
                ctx = np.hstack([ctx, ctx])
            elif ctx.shape[1] > CHANNELS:
                ctx = ctx[:, :CHANNELS]
            ctx64 = ctx.astype(np.float64, copy=False)

            trim_left_1x = start - ctx_start
            core_len_1x = end - start

            up = resample_poly(ctx64, 4, 1, axis=0)
            trim_left_4x = trim_left_1x * 4
            trim_right_4x = trim_left_4x + core_len_1x * 4
            core_up = up[trim_left_4x:trim_right_4x]
            if core_up.size:
                c_max = float(np.max(np.abs(core_up)))
                if c_max > max_amp:
                    max_amp = c_max

            if start == 0 and ctx64.shape[0] > 1:
                b_len = min(ctx64.shape[0], pad + 64)
                ref_l = min(64, b_len - 1)
                if ref_l > 0:
                    padded_l = np.pad(ctx64[:b_len], ((ref_l, 0), (0, 0)), mode="reflect")
                    up_l = resample_poly(padded_l, 4, 1, axis=0)
                    eval_l = min(core_len_1x, pad) * 4
                    core_l = up_l[ref_l * 4 : ref_l * 4 + eval_l]
                    if core_l.size:
                        max_amp = max(max_amp, float(np.max(np.abs(core_l))))

            if end == n_frames and ctx64.shape[0] > 1:
                b_len = min(ctx64.shape[0], pad + 64)
                ref_r = min(64, b_len - 1)
                if ref_r > 0:
                    padded_r = np.pad(ctx64[-b_len:], ((0, ref_r), (0, 0)), mode="reflect")
                    up_r = resample_poly(padded_r, 4, 1, axis=0)
                    eval_r = min(core_len_1x, pad) * 4
                    end_idx = up_r.shape[0] - ref_r * 4
                    core_r = up_r[max(0, end_idx - eval_r) : end_idx]
                    if core_r.size:
                        max_amp = max(max_amp, float(np.max(np.abs(core_r))))

            c64 = ctx64[trim_left_1x : trim_left_1x + core_len_1x]
            k1, zi_pre = lfilter(pre_b, pre_a, c64, axis=0, zi=zi_pre)
            k2, zi_rlb = lfilter(rlb_b, rlb_a, k1, axis=0, zi=zi_rlb)
            joined = np.vstack([rem, k2]) if rem.size else k2
            pos = 0
            while pos + block_400 <= joined.shape[0]:
                blk = joined[pos : pos + block_400]
                e = float(np.mean(blk * blk, axis=0).sum())
                block_energies.append(e)
                pos += step
            rem = joined[pos:]

    tp_dbtp = float(20.0 * math.log10(max(max_amp, 1e-12)))
    if not block_energies:
        return -70.0, tp_dbtp

    energies = np.array(block_energies, dtype=np.float64)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-18))
    abs_mask = block_lufs >= -70.0
    if not np.any(abs_mask):
        return -70.0, tp_dbtp
    rel_thresh = (-0.691 + 10.0 * math.log10(float(np.mean(energies[abs_mask])))) - 10.0
    rel_mask = abs_mask & (block_lufs >= rel_thresh)
    if not np.any(rel_mask):
        return -70.0, tp_dbtp
    final_lufs = float(-0.691 + 10.0 * math.log10(float(np.mean(energies[rel_mask]))))
    return final_lufs, tp_dbtp


def _write_silent_f32_wav(out_wav: Path, n_frames: int, sr: int) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(out_wav.parent), prefix=".master_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with sf.SoundFile(str(tmp_path), mode="w", samplerate=sr, channels=CHANNELS, subtype="FLOAT", format="WAV") as wfh:
            remaining = n_frames
            while remaining > 0:
                take = min(remaining, _CHUNK_SAMPLES)
                wfh.write(np.zeros((take, CHANNELS), dtype=np.float32))
                remaining -= take
        os.replace(tmp_path, out_wav)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def master_wav_streaming(
    in_wav: Path,
    out_wav: Path,
    profile: MasteringProfile | str | MasteringProfileSpec = MasteringProfile.PA_CLUB,
    *,
    profile_spec: MasteringProfileSpec | None = None,
    settings: DijaySettings | None = None,
) -> MasteringMetrics:
    """Stream-master a `float32` stereo WAV file to `out_wav` with bounded RAM."""
    info = sf.info(str(in_wav))
    sr = int(info.samplerate)
    n_frames = int(info.frames)
    prof_enum, resolved_spec = resolve_mastering_profile(
        profile_spec if profile_spec is not None else profile,
        settings=settings,
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # For sets within RAM budget, delegate to exact parallel in-memory path + atomic FLOAT write
    if n_frames <= _in_memory_max_frames(sr):
        data_nx2, _ = sf.read(str(in_wav), dtype="float32", always_2d=True)
        buf = data_nx2.T
        if buf.shape[0] == 1:
            buf = np.vstack([buf, buf])
        mastered, metrics = master_audio(
            buf,
            sr=sr,
            profile_spec=resolved_spec,
            settings=settings,
            return_metrics=True,
        )
        fd, tmp_name = tempfile.mkstemp(dir=str(out_wav.parent), prefix=".master_", suffix=".wav")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            sf.write(str(tmp_path), mastered.T, sr, subtype="FLOAT", format="WAV")
            os.replace(tmp_path, out_wav)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return metrics

    # Bounded-RAM multi-pass streaming for huge sets (>20 min)
    pre_lufs, pre_tp = _measure_wav_lufs_and_tp_streaming(in_wav)
    if pre_lufs <= -69.5:
        _write_silent_f32_wav(out_wav, n_frames, sr)
        return MasteringMetrics(
            profile=prof_enum,
            pre_lufs=-70.0,
            pre_true_peak_dbtp=-120.0,
            post_lufs=-70.0,
            post_true_peak_dbtp=-120.0,
            applied_gain_db=0.0,
            iterations=0,
            sub_25hz_attenuation_db=0.0,
        )

    chain = _TonalChainState(sr=sr, spec=resolved_spec)
    with tempfile.TemporaryDirectory(dir=str(out_wav.parent), prefix=".dijay_stream_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tonal_wav = tmp_dir / "tonal.wav"
        with (
            sf.SoundFile(str(in_wav), mode="r") as rfh,
            sf.SoundFile(str(tonal_wav), mode="w", samplerate=sr, channels=CHANNELS, subtype="FLOAT", format="WAV") as wfh,
        ):
            while True:
                blk = rfh.read(_CHUNK_SAMPLES, dtype="float32", always_2d=True)
                if blk.size == 0:
                    break
                if blk.shape[1] == 1:
                    blk = np.hstack([blk, blk])
                out_blk = chain.process_chunk(blk.T)
                wfh.write(out_blk.T)

        tonal_lufs, tonal_tp = _measure_wav_lufs_and_tp_streaming(tonal_wav)
        if tonal_lufs <= -69.5:
            _write_silent_f32_wav(out_wav, n_frames, sr)
            return MasteringMetrics(
                profile=prof_enum,
                pre_lufs=pre_lufs,
                pre_true_peak_dbtp=pre_tp,
                post_lufs=-70.0,
                post_true_peak_dbtp=-120.0,
                applied_gain_db=0.0,
                iterations=0,
                sub_25hz_attenuation_db=0.0,
            )

        drive_db = float(np.clip(resolved_spec.target_lufs - tonal_lufs, -36.0, 55.0))
        prev_drive: float | None = None
        prev_lufs: float | None = None
        lo_drive: float | None = None
        hi_drive: float | None = None

        best_wav = tmp_dir / "limited.wav"
        best_lufs = tonal_lufs
        best_tp = tonal_tp
        best_drive = drive_db
        best_err = float("inf")
        iters = 0

        for it in range(1, 11):
            iters = it
            gain_lin = 10.0 ** (drive_db / 20.0)
            lim_ceiling_lin = 10.0 ** ((resolved_spec.true_peak_dbtp - 0.15) / 20.0)
            pad = 512
            g_state = 1.0
            pass_wav = tmp_dir / f"pass_{it}.wav"
            with (
                sf.SoundFile(str(tonal_wav), mode="r") as rfh,
                sf.SoundFile(str(pass_wav), mode="w", samplerate=sr, channels=CHANNELS, subtype="FLOAT", format="WAV") as wfh,
            ):
                for start in range(0, n_frames, _CHUNK_SAMPLES):
                    end = min(n_frames, start + _CHUNK_SAMPLES)
                    ctx_start = max(0, start - pad)
                    ctx_end = min(n_frames, end + pad)
                    rfh.seek(ctx_start)
                    ctx_nx2 = rfh.read(ctx_end - ctx_start, dtype="float32", always_2d=True)
                    if ctx_nx2.shape[1] == 1:
                        ctx_nx2 = np.hstack([ctx_nx2, ctx_nx2])
                    core, g_state = _limit_chunk_4x(
                        ctx_nx2.T.astype(np.float64) * gain_lin,
                        trim_left_1x=start - ctx_start,
                        core_len_1x=end - start,
                        sr=sr,
                        lim_ceiling_lin=lim_ceiling_lin,
                        g_state=g_state,
                    )
                    wfh.write(core.T.astype(np.float32))

            post_lufs, post_tp = _measure_wav_lufs_and_tp_streaming(pass_wav)
            if post_tp > resolved_spec.true_peak_dbtp:
                trim_lin = 10.0 ** ((resolved_spec.true_peak_dbtp - 0.02 - post_tp) / 20.0)
                trimmed_wav = tmp_dir / f"trim_{it}.wav"
                with (
                    sf.SoundFile(str(pass_wav), mode="r") as rfh,
                    sf.SoundFile(str(trimmed_wav), mode="w", samplerate=sr, channels=CHANNELS, subtype="FLOAT", format="WAV") as wfh,
                ):
                    while True:
                        blk = rfh.read(_CHUNK_SAMPLES, dtype="float32", always_2d=True)
                        if blk.size == 0:
                            break
                        wfh.write((blk.astype(np.float64) * trim_lin).astype(np.float32))
                os.replace(trimmed_wav, pass_wav)
                post_lufs, post_tp = _measure_wav_lufs_and_tp_streaming(pass_wav)

            abs_err = abs(post_lufs - resolved_spec.target_lufs)
            if not best_wav.exists() or (post_tp <= resolved_spec.true_peak_dbtp and abs_err < best_err):
                os.replace(pass_wav, best_wav)
                best_lufs = post_lufs
                best_tp = post_tp
                best_drive = drive_db
                best_err = abs_err
            else:
                pass_wav.unlink(missing_ok=True)

            if abs_err <= 0.15 and post_tp <= resolved_spec.true_peak_dbtp:
                break
            err = resolved_spec.target_lufs - post_lufs
            if abs(err) < 0.02 and post_tp <= resolved_spec.true_peak_dbtp:
                break

            next_drive, lo_drive, hi_drive = _step_lufs_drive(
                drive_db=drive_db,
                post_lufs=post_lufs,
                target_lufs=resolved_spec.target_lufs,
                prev_drive=prev_drive,
                prev_lufs=prev_lufs,
                lo_drive=lo_drive,
                hi_drive=hi_drive,
                min_drive=-36.0,
                max_drive=60.0,
            )
            if abs(next_drive - drive_db) < 1e-4:
                break
            prev_drive = drive_db
            prev_lufs = post_lufs
            drive_db = next_drive

        os.replace(best_wav, out_wav)

    post_lufs = best_lufs
    post_tp = best_tp
    drive_db = best_drive
    if abs(post_lufs - resolved_spec.target_lufs) > 0.5:
        logger.warning(
            "Streaming mastering loudness did not converge within 0.5 LU (profile=%s, post_lufs=%.2f, target=%.2f)",
            prof_enum.value,
            post_lufs,
            resolved_spec.target_lufs,
        )

    pre_sub_ms, pre_tot_ms = _measure_sub_25hz_power_wav(in_wav, sr)
    post_sub_ms, _ = _measure_sub_25hz_power_wav(out_wav, sr)
    sub_25hz_atten = _compute_sub_25hz_attenuation(
        pre_sub_ms=pre_sub_ms,
        pre_tot_ms=pre_tot_ms,
        post_sub_ms=post_sub_ms,
        pre_lufs=pre_lufs,
        post_lufs=post_lufs,
    )

    return MasteringMetrics(
        profile=prof_enum,
        pre_lufs=pre_lufs,
        pre_true_peak_dbtp=pre_tp,
        post_lufs=post_lufs,
        post_true_peak_dbtp=post_tp,
        applied_gain_db=drive_db,
        iterations=iters,
        sub_25hz_attenuation_db=sub_25hz_atten,
    )
