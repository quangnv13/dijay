"""Stage 4 Beat-Synced DJ One-Shot Sampler (Built-in DSP Synthesis & Custom .wav Loader)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from dijay.config import get_settings
from dijay.mixer.fx import apply_micro_fades, butter_hpf_f64, butter_lpf_f64
from dijay.mixer.stretch import DEFAULT_SR, ensure_stereo_f32
from dijay.models import SamplerEventSpec, SamplerSoundType

BUILT_IN_SAMPLER_SOUNDS: tuple[SamplerSoundType, ...] = (
    SamplerSoundType.AIRHORN,
    SamplerSoundType.REGGAE_HORN,
    SamplerSoundType.SIREN,
    SamplerSoundType.DUB_SIREN,
    SamplerSoundType.POLICE_SIREN,
    SamplerSoundType.LASER_ZAP,
    SamplerSoundType.REVERSE_CYMBAL_CRASH,
    SamplerSoundType.VOCAL_DROP,
    SamplerSoundType.HYPE_MC,
)

BUILTIN_SAMPLES_DIR: Path = Path(__file__).resolve().parent.parent / "assets" / "samples"

BUILTIN_PRESET_WAVS: dict[SamplerSoundType, str] = {
    SamplerSoundType.VOCAL_DROP: "vocal_are_you_ready.wav",
    SamplerSoundType.HYPE_MC: "mc_hey_to_len.wav",
    SamplerSoundType.SIREN: "siren_riser_keo4.wav",
    SamplerSoundType.DUB_SIREN: "fx_jet_sweep_riu3.wav",
    SamplerSoundType.POLICE_SIREN: "siren_wind_whistle.wav",
    SamplerSoundType.LASER_ZAP: "fx_sword_unsheathe.wav",
}

_BUILTIN_PRESET_VARIANTS: dict[tuple[SamplerSoundType, str], str] = {
    (SamplerSoundType.HYPE_MC, "short"): "vocal_hey_short.wav",
    (SamplerSoundType.HYPE_MC, "hey"): "vocal_hey_short.wav",
    (SamplerSoundType.SIREN, "buildup"): "fx_club_buildup_keogio.wav",
    (SamplerSoundType.DUB_SIREN, "buildup"): "fx_club_buildup_keogio.wav",
}

_TAIL_TRIM_PRESETS: frozenset[SamplerSoundType] = frozenset(
    {
        SamplerSoundType.SIREN,
        SamplerSoundType.DUB_SIREN,
        SamplerSoundType.POLICE_SIREN,
    }
)


def list_builtin_sample_files() -> list[Path]:
    """Return all built-in studio `.wav` sample files shipped with dijay."""
    if not BUILTIN_SAMPLES_DIR.is_dir():
        return []
    return sorted(
        (p for p in BUILTIN_SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: p.name.lower(),
    )


def get_builtin_sample_path(
    sound: SamplerSoundType,
    params: Mapping[str, Any] | None = None,
) -> Path | None:
    """Resolve the built-in real `.wav` sample backing a `SamplerSoundType` preset, if present."""
    p = params or {}
    variant = str(p.get("variant", "")).strip().lower()
    fname = _BUILTIN_PRESET_VARIANTS.get((sound, variant)) or BUILTIN_PRESET_WAVS.get(sound)
    if not fname:
        return None
    cand = (BUILTIN_SAMPLES_DIR / fname).resolve()
    if cand.is_file() and cand.is_relative_to(BUILTIN_SAMPLES_DIR.resolve()):
        return cand
    return None


def load_builtin_preset_sample(
    sound: SamplerSoundType,
    *,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    duration_beats: float | None = None,
    params: Mapping[str, Any] | None = None,
    micro_fade_ms: float = 10.0,
) -> np.ndarray | None:
    """
    Load the built-in real `.wav` sample for `sound` if available, honoring optional
    `duration_beats` trimming with click-free cosine micro-fades and `-3.0 dBFS` headroom.
    Returns `None` when the preset uses DSP synthesis fallback.
    """
    path = get_builtin_sample_path(sound, params=params)
    if path is None:
        return None

    buf = load_custom_wav_sample(
        path,
        sr=sr,
        allowed_dirs=(BUILTIN_SAMPLES_DIR,),
        micro_fade_ms=micro_fade_ms,
    )
    if duration_beats is not None and float(duration_beats) > 0.0:
        beat_sec = 60.0 / max(1.0, float(bpm))
        target_n = max(64, int(round(float(duration_beats) * beat_sec * sr)))
        if buf.shape[1] > target_n:
            if sound in _TAIL_TRIM_PRESETS:
                buf = np.ascontiguousarray(buf[:, -target_n:], dtype=np.float32)
            else:
                buf = np.ascontiguousarray(buf[:, :target_n], dtype=np.float32)
            buf = _norm_to_minus3db(buf, sr=sr, micro_fade_ms=max(micro_fade_ms, 12.0))
    return buf


def validate_sample_wav_path(
    wav_path: str | Path,
    project_root: Path | None = None,
    allowed_dirs: Sequence[Path] | None = None,
) -> Path:
    """
    Validate and resolve a custom `.wav` sampler path safely.

    Raises:
        ValueError: Invalid syntax, path traversal (`..`), non-`.wav` extension, or oversized file.
        PermissionError: Path resolves outside `project_root` / `allowed_dirs`.
        FileNotFoundError: File does not exist.
    """
    raw_str = str(wav_path)
    cleaned = raw_str.strip()
    if not cleaned:
        raise ValueError("Sample wav_path cannot be empty")
    if "\x00" in cleaned:
        raise ValueError("Sample wav_path must not contain null bytes")
    if "\\" in cleaned:
        raise ValueError("Sample wav_path must not contain backslashes")
    p = Path(cleaned)
    if ".." in p.parts:
        raise ValueError(f"Path traversal ('..') is forbidden in wav_path: '{cleaned}'")
    if not cleaned.lower().endswith(".wav"):
        raise ValueError(f"Sample file must have '.wav' extension, got '{cleaned}'")

    allowed_resolved = [Path(d).resolve() for d in (allowed_dirs or ())]

    if project_root is not None:
        proj_res = Path(project_root).resolve()
        samples_res = (proj_res / "samples").resolve()
        if p.is_absolute():
            cand = p.resolve()
        elif p.parts and p.parts[0] == "samples":
            cand = (proj_res / p).resolve()
        else:
            cand = (samples_res / p).resolve()

        in_proj = cand.is_relative_to(proj_res)
        in_allowed = any(cand.is_relative_to(d) for d in allowed_resolved)
        if not (in_proj or in_allowed):
            raise PermissionError(
                f"Sample path '{cand}' escapes project directory '{proj_res}'"
            )
    elif allowed_resolved:
        cand = p.resolve() if p.is_absolute() else (allowed_resolved[0] / p).resolve()
        if not any(cand.is_relative_to(d) for d in allowed_resolved):
            raise PermissionError(f"Sample path '{cand}' is outside allowed directories")
    else:
        cand = p.resolve()

    if not cand.is_file():
        raise FileNotFoundError(f"Sample WAV file not found: '{cand}'")

    max_bytes = int(get_settings().sampler_max_custom_wav_bytes)
    size_bytes = cand.stat().st_size
    if size_bytes > max_bytes:
        raise ValueError(
            f"Sample WAV '{cand.name}' ({size_bytes} bytes) exceeds limit of {max_bytes} bytes"
        )
    return cand


def load_custom_wav_sample(
    wav_path: str | Path,
    *,
    sr: int = DEFAULT_SR,
    project_root: Path | None = None,
    allowed_dirs: Sequence[Path] | None = None,
    micro_fade_ms: float = 10.0,
) -> np.ndarray:
    """
    Load a custom `.wav` sample and normalize it to `(2, N)` stereo `float32` at `sr` (44100 Hz),
    clamping peak safely `<= 0.707` (-3.0 dBFS) and applying cosine edge micro-fades.
    """
    resolved = validate_sample_wav_path(
        wav_path, project_root=project_root, allowed_dirs=allowed_dirs
    )
    data, file_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        raise ValueError(f"Sample WAV '{resolved}' contains 0 frames")
    if not np.isfinite(data).all():
        raise ValueError(f"Sample WAV '{resolved}' contains NaN or Inf values")

    arr = data.T.astype(np.float32)  # (C, N)
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2]

    if int(file_sr) != int(sr):
        frac = Fraction(int(sr), int(file_sr)).limit_denominator(1000)
        resampled = resample_poly(arr.astype(np.float64), frac.numerator, frac.denominator, axis=1)
        arr = np.ascontiguousarray(resampled, dtype=np.float32)

    if arr.shape[1] == 0:
        raise ValueError(f"Sample WAV '{resolved}' resampled to 0 frames")
    if not np.isfinite(arr).all():
        raise ValueError(f"Sample WAV '{resolved}' produced non-finite samples after resampling")

    peak = float(np.max(np.abs(arr)))
    if peak > 0.707:
        arr = (arr * np.float32(0.707 / peak)).astype(np.float32)

    arr = apply_micro_fades(arr, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _norm_to_minus3db(audio: np.ndarray, sr: int = DEFAULT_SR, micro_fade_ms: float = 10.0) -> np.ndarray:
    buf = ensure_stereo_f32(audio)
    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 1e-9:
        buf = (buf * np.float32(0.707 / peak)).astype(np.float32)
    return apply_micro_fades(buf, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)


def _reverse_cymbal_pre_samples(
    sr: int, bpm: float, duration_beats: float | None, params: Mapping[str, Any]
) -> int:
    beat_sec = 60.0 / max(1.0, float(bpm))
    pre_beats = float(params.get("pre_beats", duration_beats if duration_beats is not None else 3.0))
    pre_beats = max(0.5, min(16.0, pre_beats))
    return max(32, int(round(pre_beats * beat_sec * sr)))


def _synth_airhorn(
    sr: int, bpm: float, duration_beats: float | None, params: Mapping[str, Any], is_reggae: bool
) -> np.ndarray:
    beat_sec = 60.0 / max(1.0, float(bpm))
    pattern = str(params.get("pattern", "single" if is_reggae else "triple"))
    base_hz = float(params.get("base_hz", 440.0 if is_reggae else 466.16))

    def _horn_blast(dur_sec: float) -> np.ndarray:
        n = max(64, int(round(dur_sec * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Slight brass attack pitch sag
        f_env = base_hz * (1.0 - 0.045 * np.exp(-t / 0.025))
        ratios = (0.994, 1.0, 1.007, 1.498, 2.0)
        sig = np.zeros(n, dtype=np.float64)
        for r in ratios:
            ph = np.mod(np.cumsum((f_env * r) / float(sr)), 1.0)
            sig += (2.0 * ph - 1.0) * (0.28 if r < 1.2 else 0.14)
        env = (1.0 - np.exp(-t / 0.008)) * np.exp(-np.maximum(0.0, t - 0.65 * dur_sec) / 0.10)
        mono = (sig * env).astype(np.float32)
        st = np.stack([mono, mono], axis=0)
        sos = butter(4, [300.0, min(4800.0, 0.42 * sr)], btype="band", fs=sr, output="sos")
        st_bp = np.ascontiguousarray(sosfilt(sos, st.astype(np.float64), axis=1), dtype=np.float32)
        return apply_micro_fades(st_bp, fade_in_ms=5.0, fade_out_ms=10.0, sr=sr)

    if pattern == "triple":
        b_short = _horn_blast(0.22 * beat_sec)
        b_long = _horn_blast(max(0.9, float(duration_beats or 1.4)) * beat_sec)
        gap = np.zeros((2, max(16, int(round(0.08 * beat_sec * sr)))), dtype=np.float32)
        dry = np.concatenate([b_short, gap, b_short, gap, b_long], axis=1)
    else:
        dur_b = float(duration_beats if duration_beats is not None else 1.5)
        dry = _horn_blast(max(0.35, dur_b * beat_sec))

    # Add BPM-synced stereo slapback delay (0.25 beat)
    delay_n = max(16, int(round(0.25 * beat_sec * sr)))
    tail_n = max(delay_n * 3, int(round(1.0 * beat_sec * sr)))
    out = np.zeros((2, dry.shape[1] + tail_n), dtype=np.float32)
    out[:, : dry.shape[1]] = dry
    for k, g in ((1, 0.42), (2, 0.22), (3, 0.11)):
        off = k * delay_n
        end = min(out.shape[1], off + dry.shape[1])
        take = end - off
        if k % 2 == 1:
            out[0, off:end] += dry[0, :take] * np.float32(g * 0.9)
            out[1, off:end] += dry[1, :take] * np.float32(g * 0.5)
        else:
            out[0, off:end] += dry[0, :take] * np.float32(g * 0.5)
            out[1, off:end] += dry[1, :take] * np.float32(g * 0.9)
    return _norm_to_minus3db(out, sr=sr)


def _synth_siren(
    sr: int, bpm: float, duration_beats: float | None, params: Mapping[str, Any], police: bool
) -> np.ndarray:
    beat_sec = 60.0 / max(1.0, float(bpm))
    dur_b = float(duration_beats if duration_beats is not None else (3.0 if police else 2.5))
    dur_b = max(0.5, min(16.0, dur_b))
    n = max(64, int(round(dur_b * beat_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    if police:
        cycle_sec = max(0.25, float(params.get("cycle_beats", 1.5)) * beat_sec)
        lfo = 0.5 * (1.0 - np.cos(2.0 * math.pi * t / cycle_sec))
        f_inst = 620.0 + (1480.0 - 620.0) * lfo
        ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
        wave_l = 0.65 * np.sin(ph) + 0.25 * np.sin(2.0 * ph + 0.2)
        wave_r = 0.65 * np.sin(ph + 0.35) + 0.25 * np.sin(2.0 * ph - 0.1)
        raw = np.stack([wave_l, wave_r], axis=0).astype(np.float32)
        return _norm_to_minus3db(raw, sr=sr)

    lfo_hz = float(params.get("lfo_hz", 5.5))
    f_lo = float(params.get("freq_lo", 550.0))
    f_hi = float(params.get("freq_hi", 1250.0))
    lfo = 0.5 * (1.0 + np.sin(2.0 * math.pi * lfo_hz * t))
    f_inst = f_lo + (f_hi - f_lo) * lfo
    ph = np.mod(np.cumsum(f_inst / float(sr)), 1.0)
    tri = 2.0 * np.abs(2.0 * ph - 1.0) - 1.0
    sq = np.where(ph < 0.5, 0.5, -0.5)
    mono = (0.70 * tri + 0.30 * sq).astype(np.float32)
    env = np.exp(-np.maximum(0.0, t - 0.55 * dur_b * beat_sec) / (0.35 * beat_sec)).astype(np.float32)
    dry = np.stack([mono * env, mono * env], axis=0)

    # Ping-pong dub delay tail (0.375 beat, fb=0.62, progressive LPF)
    delay_n = max(16, int(round(0.375 * beat_sec * sr)))
    tail_n = max(delay_n * 4, int(round(2.0 * beat_sec * sr)))
    fb = 0.62
    out = np.zeros((2, n + tail_n), dtype=np.float32)
    out[:, :n] = dry
    tap_sig = dry.copy()
    for k in range(1, 7):
        off = k * delay_n
        if off >= out.shape[1]:
            break
        tap_sig = butter_lpf_f64(tap_sig, cutoff_hz=max(900.0, 5200.0 * (0.72 ** k)), sr=sr, order=2)
        g = fb ** k
        end = min(out.shape[1], off + n)
        take = end - off
        if k % 2 == 1:
            out[0, off:end] += tap_sig[0, :take] * np.float32(g * 0.90)
            out[1, off:end] += tap_sig[1, :take] * np.float32(g * 0.35)
        else:
            out[0, off:end] += tap_sig[0, :take] * np.float32(g * 0.35)
            out[1, off:end] += tap_sig[1, :take] * np.float32(g * 0.90)
    return _norm_to_minus3db(out, sr=sr)


def _synth_laser_zap(sr: int, bpm: float, params: Mapping[str, Any]) -> np.ndarray:
    beat_sec = 60.0 / max(1.0, float(bpm))
    dur_sec = float(params.get("zap_sec", 0.28))
    n = max(64, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = float(params.get("start_hz", 3800.0))
    f1 = float(params.get("end_hz", 110.0))
    f_inst = f0 * ((f1 / f0) ** (t / max(1e-6, dur_sec)))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
    mono = (np.sin(ph) * np.exp(-t / (0.45 * dur_sec))).astype(np.float32)
    dry = np.stack([mono, mono], axis=0)
    dry = apply_micro_fades(dry, fade_in_ms=2.0, fade_out_ms=10.0, sr=sr)

    delay_n = max(16, int(round(0.25 * beat_sec * sr)))
    out = np.zeros((2, n + delay_n * 3), dtype=np.float32)
    out[:, :n] = dry
    for k, g in ((1, 0.45), (2, 0.20)):
        off = k * delay_n
        end = min(out.shape[1], off + n)
        out[:, off:end] += dry[:, : end - off] * np.float32(g)
    return _norm_to_minus3db(out, sr=sr)


def _synth_reverse_cymbal_crash(
    sr: int, bpm: float, duration_beats: float | None, params: Mapping[str, Any], seed: int
) -> tuple[np.ndarray, int]:
    beat_sec = 60.0 / max(1.0, float(bpm))
    pre_n = _reverse_cymbal_pre_samples(sr, bpm, duration_beats, params)
    crash_beats = float(params.get("crash_beats", 2.0))
    crash_n = max(64, int(round(max(0.5, crash_beats) * beat_sec * sr)))

    rng = np.random.default_rng(seed)
    noise_pre = rng.standard_normal((2, pre_n)).astype(np.float32)
    noise_crash = rng.standard_normal((2, crash_n)).astype(np.float32)

    pre_hp = butter_hpf_f64(noise_pre, cutoff_hz=2200.0, sr=sr, order=4)
    u_pre = np.linspace(0.0, 1.0, pre_n, dtype=np.float64)
    pre_env = np.exp(4.0 * (u_pre - 1.0)).astype(np.float32)
    pre_sig = (pre_hp * pre_env[None, :]).astype(np.float32)

    crash_hp = butter_hpf_f64(noise_crash, cutoff_hz=1800.0, sr=sr, order=4)
    # Add metallic shimmer partials at crash attack
    t_c = np.arange(crash_n, dtype=np.float64) / float(sr)
    shimmer = np.zeros(crash_n, dtype=np.float64)
    for f_m in (2480.0, 3690.0, 5140.0, 6820.0):
        shimmer += 0.12 * np.sin(2.0 * math.pi * f_m * t_c)
    crash_env = np.exp(-t_c / max(0.08, 0.45 * beat_sec)).astype(np.float32)
    crash_sig = ((crash_hp + np.stack([shimmer, -shimmer * 0.9], axis=0).astype(np.float32) * 0.35) * crash_env[None, :]).astype(np.float32)
    crash_sig = apply_micro_fades(crash_sig, fade_in_ms=2.0, fade_out_ms=15.0, sr=sr)

    full = np.concatenate([pre_sig, crash_sig], axis=1)
    normed = _norm_to_minus3db(full, sr=sr)
    return normed, pre_n


def _synth_vocal_formant_drop(
    sr: int, bpm: float, duration_beats: float | None, is_hype_mc: bool
) -> np.ndarray:
    beat_sec = 60.0 / max(1.0, float(bpm))
    dur_b = float(duration_beats if duration_beats is not None else 1.5)
    n = max(64, int(round(max(0.25, dur_b) * beat_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0 = 195.0 if is_hype_mc else 145.0
    pitch_drop = f0 * (1.0 + 0.18 * np.exp(-t / 0.08))
    ph = np.mod(np.cumsum(pitch_drop / float(sr)), 1.0)
    glottal = 2.0 * ph - 1.0

    # Formant filter bank ("AY" / "YO" / "HEY" chord-formant character)
    formants = (720.0, 1280.0, 2650.0) if is_hype_mc else (540.0, 1020.0, 2250.0)
    mono = np.zeros(n, dtype=np.float64)
    for fc, amp in zip(formants, (1.0, 0.7, 0.45)):
        sos = butter(3, [max(100.0, fc * 0.8), min(0.45 * sr, fc * 1.25)], btype="band", fs=sr, output="sos")
        mono += amp * sosfilt(sos, glottal)

    env = (1.0 - np.exp(-t / 0.012)) * np.exp(-np.maximum(0.0, t - 0.35 * dur_b * beat_sec) / (0.28 * beat_sec))
    dry = np.stack([mono * env, mono * env], axis=0).astype(np.float32)

    delay_n = max(16, int(round(0.5 * beat_sec * sr)))
    out = np.zeros((2, n + delay_n * 2), dtype=np.float32)
    out[:, :n] = dry
    out[0, delay_n : delay_n + n] += dry[0] * np.float32(0.40)
    out[1, delay_n : delay_n + n] += dry[1] * np.float32(0.25)
    return _norm_to_minus3db(out, sr=sr)


def synthesize_sampler_sound(
    sound: SamplerSoundType,
    *,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    duration_beats: float | None = None,
    params: Mapping[str, Any] | None = None,
    seed: int = 2025,
) -> np.ndarray:
    """
    Render any of the 9 built-in DJ sampler presets as `(2, N)` float32 at `-3.0 dBFS`.
    Uses real built-in `.wav` samples from `src/dijay/assets/samples/` when available,
    falling back to deterministic DSP synthesis otherwise (or when `params["use_dsp_fallback"]` is truthy).
    """
    if sound == SamplerSoundType.CUSTOM_WAV:
        raise ValueError("SamplerSoundType.CUSTOM_WAV requires a wav_path and cannot be synthesized")
    p = dict(params or {})

    if not p.get("use_dsp_fallback"):
        real_buf = load_builtin_preset_sample(
            sound,
            sr=sr,
            bpm=bpm,
            duration_beats=duration_beats,
            params=p,
        )
        if real_buf is not None:
            return real_buf

    if sound in (SamplerSoundType.AIRHORN, SamplerSoundType.REGGAE_HORN):
        return _synth_airhorn(sr, bpm, duration_beats, p, is_reggae=(sound == SamplerSoundType.REGGAE_HORN))
    if sound in (SamplerSoundType.SIREN, SamplerSoundType.DUB_SIREN):
        return _synth_siren(sr, bpm, duration_beats, p, police=False)
    if sound == SamplerSoundType.POLICE_SIREN:
        return _synth_siren(sr, bpm, duration_beats, p, police=True)
    if sound == SamplerSoundType.LASER_ZAP:
        return _synth_laser_zap(sr, bpm, p)
    if sound == SamplerSoundType.REVERSE_CYMBAL_CRASH:
        buf, _ = _synth_reverse_cymbal_crash(sr, bpm, duration_beats, p, seed=seed)
        return buf
    if sound in (SamplerSoundType.VOCAL_DROP, SamplerSoundType.HYPE_MC):
        return _synth_vocal_formant_drop(
            sr, bpm, duration_beats, is_hype_mc=(sound == SamplerSoundType.HYPE_MC)
        )
    raise ValueError(f"Unsupported SamplerSoundType: {sound}")


def render_sampler_event(
    event: SamplerEventSpec,
    *,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    project_root: Path | None = None,
    allowed_dirs: Sequence[Path] | None = None,
    micro_fade_ms: float = 10.0,
) -> tuple[np.ndarray, int]:
    """
    Render a `SamplerEventSpec` to `(audio_2xn_f32, trigger_offset_samples)`.
    If `event.wav_path` is set, loads the custom `.wav`; otherwise synthesizes the preset.
    """
    params = dict(event.params or {})
    if event.wav_path is not None:
        buf = load_custom_wav_sample(
            event.wav_path,
            sr=sr,
            project_root=project_root,
            allowed_dirs=allowed_dirs,
            micro_fade_ms=micro_fade_ms,
        )
        if "trigger_offset_beats" in params:
            beat_sec = 60.0 / max(1.0, float(bpm))
            raw_off = int(round(float(params["trigger_offset_beats"]) * beat_sec * sr))
            trigger_offset = max(0, min(buf.shape[1] - 1, raw_off))
        else:
            trigger_offset = 0
    elif event.sound == SamplerSoundType.REVERSE_CYMBAL_CRASH:
        buf, trigger_offset = _synth_reverse_cymbal_crash(
            sr=sr,
            bpm=bpm,
            duration_beats=event.duration_beats,
            params=params,
            seed=int(params.get("seed", 2025)),
        )
    else:
        buf = synthesize_sampler_sound(
            event.sound,
            sr=sr,
            bpm=bpm,
            duration_beats=event.duration_beats,
            params=params,
            seed=int(params.get("seed", 2025)),
        )
        trigger_offset = 0

    if abs(float(event.pitch_semitones)) > 1e-4:
        ps = pedalboard.PitchShift(semitones=float(event.pitch_semitones))
        buf = ps(buf, sr)
        buf = apply_micro_fades(buf, fade_in_ms=micro_fade_ms, fade_out_ms=micro_fade_ms, sr=sr)
        peak_ps = float(np.max(np.abs(buf))) if buf.size else 0.0
        if peak_ps > 0.707:
            buf = (buf * np.float32(0.707 / peak_ps)).astype(np.float32)

    gain_lin = float(10.0 ** (float(event.gain_db) / 20.0))
    buf = (buf * np.float32(gain_lin)).astype(np.float32)
    return np.ascontiguousarray(buf, dtype=np.float32), int(trigger_offset)


def mix_sampler_events_into_buffer(
    buffer_2xn: np.ndarray,
    events: Sequence[tuple[int, SamplerEventSpec]],
    *,
    sr: int = DEFAULT_SR,
    bpm: float = 136.0,
    project_root: Path | None = None,
    allowed_dirs: Sequence[Path] | None = None,
    peak_ceiling: float = 0.96,
) -> tuple[np.ndarray, list[str]]:
    """
    Overlay scheduled `(target_sample, SamplerEventSpec)` pairs onto `buffer_2xn`
    with click-free truncation micro-fades and a `peak_ceiling` safety guard.
    """
    buf = ensure_stereo_f32(buffer_2xn).copy()
    buf_len = buf.shape[1]
    warnings: list[str] = []
    if buf_len == 0 or not events:
        return buf, warnings

    for target_sample, ev in events:
        sample_buf, trigger_offset = render_sampler_event(
            ev,
            sr=sr,
            bpm=bpm,
            project_root=project_root,
            allowed_dirs=allowed_dirs,
        )
        start = int(target_sample) - int(trigger_offset)
        end = start + sample_buf.shape[1]
        ov_s = max(0, start)
        ov_e = min(buf_len, end)
        if ov_e <= ov_s:
            continue

        seg = sample_buf[:, ov_s - start : ov_e - start].copy()
        if start < 0 or end > buf_len:
            seg = apply_micro_fades(
                seg,
                fade_in_ms=10.0 if start < 0 else 0.0,
                fade_out_ms=10.0 if end > buf_len else 0.0,
                sr=sr,
            )
        buf[:, ov_s:ov_e] += seg

    peak_abs = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak_abs > float(peak_ceiling):
        scale = np.float32(float(peak_ceiling) / peak_abs)
        buf = np.ascontiguousarray(buf * scale, dtype=np.float32)
        warnings.append(
            f"Sampler mix peak {peak_abs:.3f} scaled by {float(scale):.3f} (ceiling {peak_ceiling:.2f})"
        )

    return np.ascontiguousarray(buf, dtype=np.float32), warnings
