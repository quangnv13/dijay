"""Deterministic synthetic audio, RIFF WAV I/O, pathological fixtures,
project/dossier/mix_plan JSON builders, and DSP verification helpers for E2E tests.

Design invariants:
- Python 3.11 compatible with ZERO hard external dependencies (imports cleanly
  without numpy/scipy/soundfile installed).
- Uses numpy automatically when available for vectorized synthesis and FFTs.
- Zero private imports from `dijay.*`.
- Stereo 44100 Hz float32 `(2, N)` convention matching PROJECT.md contracts.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from typing import Any, Literal, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in pure-Python runs
    np = None  # type: ignore[assignment]


SAMPLE_RATE = 44100
CHANNELS = 2
_SYS_LITTLE_ENDIAN = sys.byteorder == "little"

BASE_TRANSITIONS: tuple[str, ...] = (
    "bass_swap",
    "drop_cut",
    "virtual_extended_mix",
    "vocal_bridge_mashup",
    "drop_to_breakdown",
)

FX_OVERLAYS: tuple[str, ...] = (
    "filter_sweep",
    "vocal_echo_out",
    "spiral_out",
    "loop_roll",
    "trans_gate",
    "riser_build",
    "reverb_wash",
    "vinyl_brake",
    "backspin",
    "pitch_riser",
    "pitched_snare_roll",
    "impact_downlifter",
    "long_dub_echo",
    "echo_freeze",
    "flanger_phaser",
    "bitcrush",
    "scratch_tone_play",
)

SOURCE_TIERS: tuple[str, ...] = (
    "lossless_verified",
    "high_320_verified",
    "lossy_stream",
)

CAMELOT_WHEEL: list[str] = [f"{n}{m}" for n in range(1, 13) for m in ("A", "B")]

CAMELOT_TO_KEY: dict[str, tuple[str, str, float]] = {
    "1A": ("G#", "minor", 51.91),
    "2A": ("D#", "minor", 38.89),
    "3A": ("A#", "minor", 58.27),
    "4A": ("F", "minor", 43.65),
    "5A": ("C", "minor", 65.41),
    "6A": ("G", "minor", 49.00),
    "7A": ("D", "minor", 73.42),
    "8A": ("A", "minor", 55.00),
    "9A": ("E", "minor", 41.20),
    "10A": ("B", "minor", 61.74),
    "11A": ("F#", "minor", 46.25),
    "12A": ("C#", "minor", 69.30),
    "1B": ("B", "major", 61.74),
    "2B": ("F#", "major", 46.25),
    "3B": ("C#", "major", 69.30),
    "4B": ("G#", "major", 51.91),
    "5B": ("D#", "major", 38.89),
    "6B": ("A#", "major", 58.27),
    "7B": ("F", "major", 43.65),
    "8B": ("C", "major", 65.41),
    "9B": ("G", "major", 49.00),
    "10B": ("D", "major", 73.42),
    "11B": ("A", "major", 55.00),
    "12B": ("E", "major", 41.20),
}

_EXTENSIBLE_SUBFORMAT_PCM = bytes.fromhex("0100000000001000800000aa00389b71")
_EXTENSIBLE_SUBFORMAT_IEEE_FLOAT = bytes.fromhex("0300000000001000800000aa00389b71")


# ---------------------------------------------------------------------------
# Buffer helpers (transparently handle numpy.ndarray or (array('f'), array('f')))
# ---------------------------------------------------------------------------

def has_numpy() -> bool:
    return np is not None


def _zeros_2xn(n_samples: int):
    if np is not None:
        return np.zeros((CHANNELS, n_samples), dtype=np.float32)
    return [array("f", [0.0]) * n_samples, array("f", [0.0]) * n_samples]


def buffer_num_frames(buf: Any) -> int:
    if len(buf) != 2:
        raise ValueError(f"Expected stereo (2, N) buffer, got first dim {len(buf)}")
    n0 = len(buf[0])
    n1 = len(buf[1])
    if n0 != n1:
        raise ValueError(f"Channel length mismatch: {n0} != {n1}")
    return n0


def _to_float_array(seq: Sequence[float]) -> array:
    if isinstance(seq, array) and seq.typecode == "f":
        return seq
    return array("f", (float(x) for x in seq))


def _slice_mono(buf: Any, ch: int, start: int, end: int) -> list[float]:
    if np is not None and isinstance(buf, np.ndarray):
        return buf[ch, start:end].astype(np.float64).tolist()
    return [float(x) for x in buf[ch][start:end]]


# ---------------------------------------------------------------------------
# Pure-Python RIFF WAV Header Inspector & IEEE-Float / PCM-16 I/O
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WavHeaderInfo:
    audio_format: int
    channels: int
    sample_rate: int
    byte_rate: int
    block_align: int
    bits_per_sample: int
    data_offset: int
    data_bytes: int
    num_frames: int
    duration_sec: float
    effective_format: int | None = None


def inspect_wav_header(path: Path | str) -> WavHeaderInfo:
    """Parse and validate a RIFF/WAVE header without external dependencies."""
    p = Path(path)
    raw = p.read_bytes()
    file_len = len(raw)
    if file_len < 12:
        raise ValueError(f"Truncated WAV header ({file_len} bytes): {p}")
    riff_id, riff_size, wave_id = struct.unpack_from("<4sI4s", raw, 0)
    if riff_id != b"RIFF" or wave_id != b"WAVE":
        raise ValueError(f"Invalid RIFF/WAVE signature in {p}: {riff_id!r}/{wave_id!r}")
    if riff_size + 8 > file_len and file_len < 44:
        raise ValueError(f"Truncated RIFF payload in {p}: declared {riff_size + 8}, actual {file_len}")

    offset = 12
    fmt_info: tuple[int, int, int, int, int, int] | None = None
    effective_fmt: int | None = None
    data_offset: int | None = None
    data_bytes: int | None = None

    while offset + 8 <= file_len:
        chunk_id, chunk_size = struct.unpack_from("<4sI", raw, offset)
        payload_start = offset + 8
        payload_end = payload_start + chunk_size
        if payload_end > file_len:
            raise ValueError(
                f"Truncated chunk {chunk_id!r} in {p}: needs {payload_end}, file has {file_len}"
            )
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError(f"Invalid fmt chunk size {chunk_size} in {p}")
            fmt_info = struct.unpack_from("<HHIIHH", raw, payload_start)
            audio_fmt = fmt_info[0]
            if audio_fmt == 0xFFFE and chunk_size >= 40:
                subformat_guid = raw[payload_start + 24 : payload_start + 40]
                if subformat_guid == _EXTENSIBLE_SUBFORMAT_IEEE_FLOAT:
                    effective_fmt = 3
                elif subformat_guid == _EXTENSIBLE_SUBFORMAT_PCM:
                    effective_fmt = 1
            else:
                effective_fmt = audio_fmt
        elif chunk_id == b"data":
            data_offset = payload_start
            data_bytes = chunk_size
            break

        offset = payload_end + (chunk_size & 1)

    if fmt_info is None:
        raise ValueError(f"Missing 'fmt ' chunk in {p}")
    if data_offset is None or data_bytes is None:
        raise ValueError(f"Missing 'data' chunk in {p}")

    audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample = fmt_info
    if channels <= 0 or sample_rate <= 0 or block_align <= 0 or bits_per_sample <= 0:
        raise ValueError(f"Corrupt WAV parameters in {p}: {fmt_info}")
    if data_offset + data_bytes > file_len:
        raise ValueError(f"Truncated 'data' chunk in {p}")

    num_frames = data_bytes // block_align
    duration_sec = num_frames / float(sample_rate)
    return WavHeaderInfo(
        audio_format=audio_format,
        channels=channels,
        sample_rate=sample_rate,
        byte_rate=byte_rate,
        block_align=block_align,
        bits_per_sample=bits_per_sample,
        data_offset=data_offset,
        data_bytes=data_bytes,
        num_frames=num_frames,
        duration_sec=duration_sec,
        effective_format=effective_fmt,
    )


def write_wav_f32(path: Path | str, stereo_2xn: Any, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write stereo (2, N) float32 buffer to RIFF IEEE-float (wFormatTag=3) WAV without clipping."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n_frames = buffer_num_frames(stereo_2xn)
    data_bytes = n_frames * CHANNELS * 4
    riff_size = 36 + data_bytes
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        3,  # IEEE float
        CHANNELS,
        sample_rate,
        sample_rate * CHANNELS * 4,
        CHANNELS * 4,
        32,
        b"data",
        data_bytes,
    )

    if np is not None and isinstance(stereo_2xn, np.ndarray):
        payload = np.ascontiguousarray(stereo_2xn.T, dtype="<f4").tobytes()
    else:
        left = _to_float_array(stereo_2xn[0])
        right = _to_float_array(stereo_2xn[1])
        interleaved = array("f", [0.0]) * (n_frames * 2)
        interleaved[0::2] = left
        interleaved[1::2] = right
        if not _SYS_LITTLE_ENDIAN:
            interleaved.byteswap()
        payload = interleaved.tobytes()

    with p.open("wb") as fh:
        fh.write(header)
        fh.write(payload)
    return p


def read_wav_f32(path: Path | str) -> tuple[Any, int]:
    """Read IEEE float32 or PCM 16/24/32 WAV into stereo (2, N) float32 buffer."""
    p = Path(path)
    info = inspect_wav_header(p)
    raw = p.read_bytes()
    pcm_bytes = raw[info.data_offset : info.data_offset + info.data_bytes]
    fmt = info.effective_format if info.effective_format is not None else info.audio_format
    n_frames = info.num_frames

    if fmt == 3 and info.bits_per_sample == 32:
        if np is not None:
            arr = np.frombuffer(pcm_bytes, dtype="<f4").reshape(n_frames, info.channels).T
            if info.channels == 1:
                arr = np.vstack([arr, arr])
            elif info.channels > 2:
                arr = arr[:2]
            return np.ascontiguousarray(arr, dtype=np.float32), info.sample_rate
        interleaved = array("f")
        interleaved.frombytes(pcm_bytes)
        if not _SYS_LITTLE_ENDIAN:
            interleaved.byteswap()
        if info.channels == 1:
            return [interleaved, array("f", interleaved)], info.sample_rate
        left = interleaved[0::info.channels]
        right = interleaved[1::info.channels]
        return [left, right], info.sample_rate

    if fmt == 1 and info.bits_per_sample == 16:
        if np is not None:
            arr_i16 = np.frombuffer(pcm_bytes, dtype="<i2").reshape(n_frames, info.channels).T
            arr_f32 = (arr_i16.astype(np.float32) / 32768.0)
            if info.channels == 1:
                arr_f32 = np.vstack([arr_f32, arr_f32])
            elif info.channels > 2:
                arr_f32 = arr_f32[:2]
            return np.ascontiguousarray(arr_f32, dtype=np.float32), info.sample_rate
        interleaved_i16 = array("h")
        interleaved_i16.frombytes(pcm_bytes)
        if not _SYS_LITTLE_ENDIAN:
            interleaved_i16.byteswap()
        inv = 1.0 / 32768.0
        if info.channels == 1:
            mono = array("f", (s * inv for s in interleaved_i16))
            return [mono, array("f", mono)], info.sample_rate
        left = array("f", (interleaved_i16[i] * inv for i in range(0, len(interleaved_i16), info.channels)))
        right = array("f", (interleaved_i16[i + 1] * inv for i in range(0, len(interleaved_i16), info.channels)))
        return [left, right], info.sample_rate

    if fmt == 1 and info.bits_per_sample == 32:
        inv = 1.0 / 2147483648.0
        if np is not None:
            arr_i32 = np.frombuffer(pcm_bytes, dtype="<i4").reshape(n_frames, info.channels).T
            arr_f32 = (arr_i32.astype(np.float32) * inv)
            if info.channels == 1:
                arr_f32 = np.vstack([arr_f32, arr_f32])
            return np.ascontiguousarray(arr_f32[:2], dtype=np.float32), info.sample_rate
        interleaved_i32 = array("i")
        interleaved_i32.frombytes(pcm_bytes)
        if not _SYS_LITTLE_ENDIAN:
            interleaved_i32.byteswap()
        if info.channels == 1:
            mono = array("f", (s * inv for s in interleaved_i32))
            return [mono, array("f", mono)], info.sample_rate
        left = array("f", (interleaved_i32[i] * inv for i in range(0, len(interleaved_i32), info.channels)))
        right = array("f", (interleaved_i32[i + 1] * inv for i in range(0, len(interleaved_i32), info.channels)))
        return [left, right], info.sample_rate

    raise ValueError(
        f"Unsupported WAV format in {p}: format={info.audio_format}, bits={info.bits_per_sample}"
    )


def write_wav_i16(
    path: Path | str,
    stereo_2xn: Any,
    sample_rate: int = SAMPLE_RATE,
    dither: bool = False,
    seed: int = 0,
) -> Path:
    """Write stereo (2, N) float buffer to RIFF PCM-16 (wFormatTag=1) WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n_frames = buffer_num_frames(stereo_2xn)
    data_bytes = n_frames * CHANNELS * 2
    riff_size = 36 + data_bytes
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM int16
        CHANNELS,
        sample_rate,
        sample_rate * CHANNELS * 2,
        CHANNELS * 2,
        16,
        b"data",
        data_bytes,
    )

    if np is not None and isinstance(stereo_2xn, np.ndarray):
        scaled = stereo_2xn.astype(np.float64, copy=False) * 32767.0
        if dither:
            rng = np.random.default_rng(seed)
            tpdf = rng.random(scaled.shape) - rng.random(scaled.shape)
            scaled = scaled + tpdf
        clipped = np.clip(np.rint(scaled), -32768, 32767).astype("<i2")
        payload = np.ascontiguousarray(clipped.T).tobytes()
    else:
        rng_py = random.Random(seed)
        left = stereo_2xn[0]
        right = stereo_2xn[1]
        interleaved = array("h", [0]) * (n_frames * 2)
        for i in range(n_frames):
            vl = float(left[i]) * 32767.0
            vr = float(right[i]) * 32767.0
            if dither:
                vl += rng_py.random() - rng_py.random()
                vr += rng_py.random() - rng_py.random()
            il = max(-32768, min(32767, int(round(vl))))
            ir = max(-32768, min(32767, int(round(vr))))
            interleaved[2 * i] = il
            interleaved[2 * i + 1] = ir
        if not _SYS_LITTLE_ENDIAN:
            interleaved.byteswap()
        payload = interleaved.tobytes()

    with p.open("wb") as fh:
        fh.write(header)
        fh.write(payload)
    return p


# ---------------------------------------------------------------------------
# Optional ffmpeg / ffprobe wrapper
# ---------------------------------------------------------------------------

def has_ffmpeg() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def transcode_with_ffmpeg(
    src_wav: Path | str,
    dst_path: Path | str,
    codec: str,
    bitrate: str | None = None,
    sample_fmt: str | None = None,
) -> Path:
    """Transcode a WAV file to a container format using ffmpeg CLI."""
    if not has_ffmpeg():
        raise RuntimeError("ffmpeg/ffprobe not found on PATH")
    src = Path(src_wav)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    key = codec.lower().lstrip(".")
    codec_args: list[str]
    if key == "flac":
        codec_args = ["-c:a", "flac", "-sample_fmt", sample_fmt or "s32"]
    elif key in ("opus", "webm", "libopus"):
        codec_args = ["-c:a", "libopus", "-b:a", bitrate or "128k"]
    elif key in ("mp3", "libmp3lame"):
        codec_args = ["-c:a", "libmp3lame", "-b:a", bitrate or "320k"]
    elif key in ("aac", "m4a"):
        codec_args = ["-c:a", "aac", "-b:a", bitrate or "128k"]
    else:
        codec_args = ["-c:a", codec]
        if bitrate:
            codec_args.extend(["-b:a", bitrate])

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        *codec_args,
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg transcode failed ({proc.returncode}): {proc.stderr.strip()}")
    return dst


def ffprobe_json(path: Path | str) -> dict[str, Any]:
    """Run ffprobe -show_streams -show_format -of json on a media file."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found on PATH")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Fast pure-Python / NumPy signal primitives
# ---------------------------------------------------------------------------

def _add_sine_seg(
    buf_l: array,
    buf_r: array,
    start: int,
    end: int,
    freq_hz: float,
    amp_l: float,
    amp_r: float,
    sr: int = SAMPLE_RATE,
    phase0: float = 0.0,
) -> None:
    """Add a constant-frequency sine wave to [start, end) using a 2nd-order oscillator."""
    if start >= end:
        return
    w = 2.0 * math.pi * freq_hz / sr
    c = 2.0 * math.cos(w)
    y0 = math.sin(phase0)
    y1 = math.sin(phase0 + w)
    # Unroll first two samples
    buf_l[start] += amp_l * y0
    buf_r[start] += amp_r * y0
    if start + 1 < end:
        buf_l[start + 1] += amp_l * y1
        buf_r[start + 1] += amp_r * y1
    prev2 = y0
    prev1 = y1
    for i in range(start + 2, end):
        cur = c * prev1 - prev2
        buf_l[i] += amp_l * cur
        buf_r[i] += amp_r * cur
        prev2 = prev1
        prev1 = cur


def _add_partials_seg(
    buf_l: array,
    buf_r: array,
    start: int,
    end: int,
    partials: list[tuple[float, float]],
    sr: int = SAMPLE_RATE,
    fade_samples: int = 220,
    stereo_detune: float = 0.0,
) -> None:
    """Add weighted additive sine partials with smooth cosine fade-in/out."""
    length = end - start
    if length <= 0 or not partials:
        return
    fade = min(fade_samples, length // 2)
    tmp_l = array("f", [0.0]) * length
    tmp_r = array("f", [0.0]) * length
    for idx, (freq, amp) in enumerate(partials):
        if freq >= sr * 0.495:
            continue
        _add_sine_seg(tmp_l, tmp_r, 0, length, freq, amp, amp, sr=sr, phase0=0.25 * idx)
        if stereo_detune > 0.0:
            _add_sine_seg(
                tmp_l,
                tmp_r,
                0,
                length,
                freq * (1.0 + stereo_detune),
                0.35 * amp,
                -0.35 * amp,
                sr=sr,
                phase0=0.7 * idx,
            )
    if fade > 0:
        inv_fade = math.pi / fade
        for k in range(fade):
            env = 0.5 * (1.0 - math.cos(inv_fade * k))
            tmp_l[k] *= env
            tmp_r[k] *= env
            idx_end = length - 1 - k
            tmp_l[idx_end] *= env
            tmp_r[idx_end] *= env
    for k in range(length):
        buf_l[start + k] += tmp_l[k]
        buf_r[start + k] += tmp_r[k]


# ---------------------------------------------------------------------------
# Vinahouse / Vietmix Synthetic Track & 4-Stem Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SyntheticTrackSpec:
    track_id: str = "track_01"
    bpm: float = 136.0
    bars: int = 16
    duration_sec: float | None = None
    camelot: str = "8A"
    high_freq_mode: Literal["lossless", "high_320", "lossy_bandlimited"] = "lossless"
    half_time_kick: bool | None = None
    include_rumble: bool = False
    target_peak_dbfs: float = -3.0
    seed: int = 42


@dataclass
class SyntheticTrackResult:
    spec: SyntheticTrackSpec
    sample_rate: int
    num_samples: int
    duration_sec: float
    effective_bpm: float
    beat_samples: list[int]
    beat_times_sec: list[float]
    downbeat_samples: list[int]
    downbeat_times_sec: list[float]
    segments: list[dict[str, Any]]
    vocal_active_bars: list[int]
    vocal_quiet_bars: list[int]
    mix: Any
    stems: dict[str, Any] = field(default_factory=dict)


def _high_freq_partials(mode: str) -> list[tuple[float, float]]:
    if mode == "lossless":
        return [
            (10500.0, 0.04),
            (15800.0, 0.05),
            (19600.0, 0.06),
            (20650.0, 0.14),
            (21000.0, 0.14),
            (21350.0, 0.10),
        ]
    if mode == "high_320":
        return [
            (10500.0, 0.05),
            (15800.0, 0.06),
            (19150.0, 0.14),
            (19400.0, 0.14),
            (19600.0, 0.10),
        ]
    if mode == "lossy_bandlimited":
        return [
            (8500.0, 0.07),
            (11200.0, 0.08),
            (13000.0, 0.10),
            (14200.0, 0.08),
        ]
    raise ValueError(f"Unknown high_freq_mode: {mode!r}")


def _build_bar_sections(bars: int) -> tuple[list[dict[str, Any]], list[int], list[int], list[str]]:
    """Assign each bar to intro/verse/drop/chorus/outro deterministically."""
    if bars <= 0:
        raise ValueError("bars must be >= 1")
    if bars >= 16:
        intro_n = max(2, bars // 4)
        verse_n = max(2, bars // 4)
        drop_n = max(2, bars // 4)
        chorus_n = max(1, bars // 8)
        outro_n = bars - (intro_n + verse_n + drop_n + chorus_n)
    elif bars >= 8:
        intro_n = 2
        verse_n = 2
        drop_n = 2
        chorus_n = 1
        outro_n = bars - 7
    elif bars >= 4:
        intro_n = 1
        verse_n = 1
        drop_n = bars - 3
        chorus_n = 0
        outro_n = 1
    else:
        intro_n = 0
        verse_n = 0
        drop_n = bars
        chorus_n = 0
        outro_n = 0

    counts = [
        ("intro", intro_n),
        ("verse", verse_n),
        ("drop", drop_n),
        ("chorus", chorus_n),
        ("outro", outro_n),
    ]
    bar_labels: list[str] = []
    segments_bars: list[tuple[str, int, int]] = []
    cursor = 0
    for label, count in counts:
        if count <= 0:
            continue
        segments_bars.append((label, cursor, cursor + count))
        bar_labels.extend([label] * count)
        cursor += count

    vocal_active = [i for i, lbl in enumerate(bar_labels) if lbl in ("verse", "chorus")]
    vocal_quiet = [i for i, lbl in enumerate(bar_labels) if lbl not in ("verse", "chorus")]
    return (
        [{"label": lbl, "start_bar": s, "end_bar": e} for lbl, s, e in segments_bars],
        vocal_active,
        vocal_quiet,
        bar_labels,
    )


def generate_synthetic_track(spec: SyntheticTrackSpec) -> SyntheticTrackResult:
    """Synthesize a deterministic Vinahouse/Vietmix track and exact-sum 4 stems."""
    sr = SAMPLE_RATE
    half_time = spec.half_time_kick if spec.half_time_kick is not None else (spec.bpm <= 80.0)
    effective_bpm = spec.bpm * 2.0 if half_time else spec.bpm
    bar_dur = 4.0 * 60.0 / effective_bpm

    if spec.duration_sec is not None:
        num_samples = max(1, int(round(spec.duration_sec * sr)))
        bars = max(1, int(round(spec.duration_sec / bar_dur)))
    else:
        bars = spec.bars
        num_samples = max(1, int(round(bars * bar_dur * sr)))

    duration_sec = num_samples / float(sr)
    beat_dur_eff = 60.0 / effective_bpm
    total_eff_beats = bars * 4

    # Kick beat positions: in half-time mode, kicks occur on beats 0 and 2 of the
    # double-time grid (i.e. at spec.bpm), while downbeats remain at bar boundaries.
    beat_step = 2 if half_time else 1
    beat_samples: list[int] = []
    downbeat_samples: list[int] = []
    for b in range(0, total_eff_beats, beat_step):
        s_idx = int(round(b * beat_dur_eff * sr))
        if s_idx < num_samples:
            beat_samples.append(s_idx)
            if b % 4 == 0:
                downbeat_samples.append(s_idx)

    # Off-beat hi-hats at the effective club tempo (always at b + 0.5 beats of effective_bpm)
    hat_samples: list[int] = []
    for b in range(total_eff_beats):
        h_idx = int(round((b + 0.5) * beat_dur_eff * sr))
        if h_idx < num_samples:
            hat_samples.append(h_idx)

    beat_times_sec = [s / float(sr) for s in beat_samples]
    downbeat_times_sec = [s / float(sr) for s in downbeat_samples]

    segments_meta, vocal_active_bars, vocal_quiet_bars, bar_labels = _build_bar_sections(bars)
    segments: list[dict[str, Any]] = []
    for seg in segments_meta:
        s_sec = min(duration_sec, seg["start_bar"] * bar_dur)
        e_sec = min(duration_sec, seg["end_bar"] * bar_dur)
        segments.append(
            {
                "label": seg["label"],
                "start": round(s_sec, 6),
                "end": round(e_sec, 6),
                "start_bar": seg["start_bar"],
                "end_bar": seg["end_bar"],
            }
        )

    hf_partials = _high_freq_partials(spec.high_freq_mode)
    key_name, scale, bass_f0 = CAMELOT_TO_KEY.get(spec.camelot, ("A", "minor", 55.0))
    # Keep sub-bass fundamental strictly inside [35, 70] Hz
    while bass_f0 < 35.0:
        bass_f0 *= 2.0
    while bass_f0 > 70.0:
        bass_f0 *= 0.5
    bass_f0 = max(35.0, min(70.0, bass_f0))

    if np is not None:
        drums, bass, vocals, other = _synth_stems_numpy(
            num_samples=num_samples,
            sr=sr,
            bar_dur=bar_dur,
            beat_samples=beat_samples,
            downbeat_set=set(downbeat_samples),
            hat_samples=hat_samples,
            bar_labels=bar_labels,
            hf_partials=hf_partials,
            bass_f0=bass_f0,
            include_rumble=spec.include_rumble,
            effective_bpm=effective_bpm,
            key_name=key_name,
            scale=scale,
        )
        raw_mix = drums + bass + vocals + other
        peak = float(np.max(np.abs(raw_mix)))
        target_amp = 10.0 ** (spec.target_peak_dbfs / 20.0)
        gain = np.float32(target_amp / peak) if peak > 0.0 else np.float32(1.0)
        drums = (drums * gain).astype(np.float32)
        bass = (bass * gain).astype(np.float32)
        vocals = (vocals * gain).astype(np.float32)
        other = (other * gain).astype(np.float32)
        mix = (drums + bass + vocals + other).astype(np.float32)
    else:
        drums, bass, vocals, other = _synth_stems_pure_python(
            num_samples=num_samples,
            sr=sr,
            bar_dur=bar_dur,
            beat_samples=beat_samples,
            downbeat_set=set(downbeat_samples),
            hat_samples=hat_samples,
            bar_labels=bar_labels,
            hf_partials=hf_partials,
            bass_f0=bass_f0,
            include_rumble=spec.include_rumble,
            key_name=key_name,
            scale=scale,
        )
        peak = 0.0
        for ch in range(CHANNELS):
            d_c, b_c, v_c, o_c = drums[ch], bass[ch], vocals[ch], other[ch]
            for i in range(num_samples):
                val = abs(d_c[i] + b_c[i] + v_c[i] + o_c[i])
                if val > peak:
                    peak = val
        target_amp = 10.0 ** (spec.target_peak_dbfs / 20.0)
        gain = (target_amp / peak) if peak > 0.0 else 1.0
        mix = _zeros_2xn(num_samples)
        for ch in range(CHANNELS):
            d_c, b_c, v_c, o_c, m_c = drums[ch], bass[ch], vocals[ch], other[ch], mix[ch]
            for i in range(num_samples):
                dv = d_c[i] * gain
                bv = b_c[i] * gain
                vv = v_c[i] * gain
                ov = o_c[i] * gain
                d_c[i] = dv
                b_c[i] = bv
                v_c[i] = vv
                o_c[i] = ov
                m_c[i] = dv + bv + vv + ov

    return SyntheticTrackResult(
        spec=spec,
        sample_rate=sr,
        num_samples=num_samples,
        duration_sec=duration_sec,
        effective_bpm=effective_bpm,
        beat_samples=beat_samples,
        beat_times_sec=beat_times_sec,
        downbeat_samples=downbeat_samples,
        downbeat_times_sec=downbeat_times_sec,
        segments=segments,
        vocal_active_bars=vocal_active_bars,
        vocal_quiet_bars=vocal_quiet_bars,
        mix=mix,
        stems={
            "drums": drums,
            "bass": bass,
            "vocals": vocals,
            "other": other,
        },
    )


_PITCH_CLASS: dict[str, int] = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}


def _camelot_chord_freqs(
    key_name: str,
    scale: str,
) -> tuple[tuple[float, ...], list[tuple[float, float]]]:
    """Compute Camelot-transposed vocal phrase frequencies (>=300 Hz) and pad chord partials."""
    pc = _PITCH_CLASS.get(key_name, 9)
    root_pad = 261.6256 * (2.0 ** (pc / 12.0))
    root_vox = root_pad * (2.0 if pc < 3 else 1.0)
    if scale.strip().lower() == "major":
        pad_ratios: tuple[tuple[float, float], ...] = (
            (1.0, 0.08),
            (2.0 ** (4.0 / 12.0), 0.08),
            (2.0 ** (7.0 / 12.0), 0.06),
            (2.0 ** (19.0 / 12.0), 0.03),
        )
        vox_ratios = (1.0, 2.0 ** (4.0 / 12.0), 2.0 ** (7.0 / 12.0), 2.0 ** (9.0 / 12.0))
    else:
        pad_ratios = (
            (1.0, 0.08),
            (2.0 ** (3.0 / 12.0), 0.07),
            (2.0 ** (7.0 / 12.0), 0.06),
            (2.0 ** (19.0 / 12.0), 0.03),
        )
        vox_ratios = (1.0, 2.0 ** (3.0 / 12.0), 2.0 ** (5.0 / 12.0), 2.0 ** (7.0 / 12.0))
    phrase_freqs = tuple(root_vox * r for r in vox_ratios)
    pad_specs = [(root_pad * r, a) for r, a in pad_ratios]
    return phrase_freqs, pad_specs


def _synth_stems_numpy(
    *,
    num_samples: int,
    sr: int,
    bar_dur: float,
    beat_samples: list[int],
    downbeat_set: set[int],
    hat_samples: list[int],
    bar_labels: list[str],
    hf_partials: list[tuple[float, float]],
    bass_f0: float,
    include_rumble: bool,
    effective_bpm: float,
    key_name: str = "A",
    scale: str = "minor",
) -> tuple[Any, Any, Any, Any]:
    drums = np.zeros((CHANNELS, num_samples), dtype=np.float32)
    bass = np.zeros((CHANNELS, num_samples), dtype=np.float32)
    vocals = np.zeros((CHANNELS, num_samples), dtype=np.float32)
    other = np.zeros((CHANNELS, num_samples), dtype=np.float32)

    # Precompute band-limited Gaussian click pulse centered at s_b (0 ms peak offset, <4 kHz BW)
    pulse_rad = 64
    pulse_len = 2 * pulse_rad + 1
    tp = np.arange(-pulse_rad, pulse_rad + 1, dtype=np.float64)
    gauss_win = np.exp(-0.5 * (tp / 16.0) ** 2) * np.hanning(pulse_len)

    # Kick body template (125 ms) with smooth cosine attack
    kick_len = int(0.125 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    phase = 2.0 * np.pi * (64.0 * tk + 70.0 * 0.020 * (1.0 - np.exp(-tk / 0.020)))
    atk_idx = np.minimum(128.0, np.arange(kick_len, dtype=np.float64))
    attack = 0.5 * (1.0 - np.cos(np.pi * atk_idx / 128.0))
    body_env = attack * np.exp(-tk / 0.045) * (0.5 * (1.0 + np.cos(np.pi * np.arange(kick_len) / kick_len)))
    kick_body = (0.38 * body_env * np.sin(phase)).astype(np.float32)

    for s_b in beat_samples:
        end = min(num_samples, s_b + kick_len)
        seg_len = end - s_b
        drums[0, s_b:end] += kick_body[:seg_len]
        drums[1, s_b:end] += kick_body[:seg_len]

        p_amp = 2.0 if s_b in downbeat_set else 1.75
        lo = max(0, s_b - pulse_rad)
        hi = min(num_samples, s_b + pulse_rad + 1)
        g_lo = lo - (s_b - pulse_rad)
        g_hi = g_lo + (hi - lo)
        pulse_seg = (p_amp * gauss_win[g_lo:g_hi]).astype(np.float32)
        drums[0, lo:hi] += pulse_seg
        drums[1, lo:hi] += pulse_seg

    # Off-beat hi-hat bursts (50 ms) with smooth raised-cosine^2 envelope (C^1 -> ultra-low sidelobes)
    hat_len = int(0.050 * sr)
    th = np.arange(hat_len, dtype=np.float64) / sr
    hat_env = np.exp(-th / 0.012) * (np.hanning(hat_len) ** 2)
    hat_sig = np.zeros(hat_len, dtype=np.float64)
    for idx, (freq, amp) in enumerate(hf_partials):
        if freq < sr * 0.495:
            hat_sig += amp * np.sin(2.0 * np.pi * freq * th + 0.3 * idx)
    hat_tpl = (hat_sig * hat_env * 0.45).astype(np.float32)
    for s_h in hat_samples:
        end = min(num_samples, s_h + hat_len)
        seg_len = end - s_h
        drums[0, s_h:end] += hat_tpl[:seg_len]
        drums[1, s_h:end] += hat_tpl[:seg_len]

    # Bass stem: 45-60 Hz sub-bass active in verse (low), drop (full), chorus (full)
    t_all = np.arange(num_samples, dtype=np.float64) / sr
    sub_wave = (
        np.sin(2.0 * np.pi * bass_f0 * t_all)
        + 0.14 * np.sin(2.0 * np.pi * (2.0 * bass_f0) * t_all)
    )
    if include_rumble:
        sub_wave = sub_wave + 0.30 * np.sin(2.0 * np.pi * 18.0 * t_all) + 0.25 * np.sin(2.0 * np.pi * 22.0 * t_all)

    # Smooth C^1 sidechain ducking envelope around each kick (5 ms dip-in, 55 ms recovery)
    duck_env = np.ones(num_samples, dtype=np.float64)
    duck_len = min(num_samples, int(0.22 * sr))
    td = np.arange(duck_len, dtype=np.float64) / sr
    dip_samples = min(duck_len, int(0.005 * sr))
    dip_in = np.ones(duck_len, dtype=np.float64)
    if dip_samples > 0:
        dip_in[:dip_samples] = 0.5 * (1.0 - np.cos(np.pi * np.arange(dip_samples) / dip_samples))
    duck_curve = 1.0 - 0.65 * dip_in * np.exp(-td / 0.055)
    for s_b in beat_samples:
        end = min(num_samples, s_b + duck_len)
        seg_len = end - s_b
        duck_env[s_b:end] = np.minimum(duck_env[s_b:end], duck_curve[:seg_len])

    bass_gain = np.zeros(num_samples, dtype=np.float64)
    fade_n = int(0.015 * sr)
    for bar_idx, lbl in enumerate(bar_labels):
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        if e_bar <= s_bar:
            continue
        lvl = 0.16 if lbl == "verse" else (0.42 if lbl == "drop" else (0.36 if lbl == "chorus" else 0.0))
        if lvl > 0.0:
            seg = np.full(e_bar - s_bar, lvl, dtype=np.float64)
            fn = min(fade_n, len(seg) // 2)
            if fn > 0:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
                seg[:fn] *= ramp
                seg[-fn:] *= ramp[::-1]
            bass_gain[s_bar:e_bar] = seg

    bass_mono = (sub_wave * duck_env * bass_gain).astype(np.float32)
    bass[0] = bass_mono
    bass[1] = bass_mono

    # Vocals stem: 300-3000 Hz harmonic phrases strictly in vocal_active_bars; 0.0 in quiet bars
    # Leave 150ms silent gap at end of every 2nd bar in active sections for phrase boundary detection
    phrase_freqs, pad_specs = _camelot_chord_freqs(key_name, scale)
    gap_n = int(0.150 * sr)
    for bar_idx, lbl in enumerate(bar_labels):
        if lbl not in ("verse", "chorus"):
            continue
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        if bar_idx % 2 == 1 and (e_bar - s_bar) > gap_n + 400:
            e_bar -= gap_n
        if e_bar <= s_bar:
            continue
        f_v = phrase_freqs[bar_idx % len(phrase_freqs)]
        tv = np.arange(e_bar - s_bar, dtype=np.float64) / sr
        vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 5.0 * tv)
        v_sig = (
            0.35 * np.sin(2.0 * np.pi * f_v * vib * tv)
            + 0.18 * np.sin(2.0 * np.pi * (2.0 * f_v) * tv)
            + 0.10 * np.sin(2.0 * np.pi * (3.0 * f_v) * tv)
            + 0.05 * np.sin(2.0 * np.pi * (4.0 * f_v) * tv)
        )
        fn = min(fade_n, len(tv) // 2)
        if fn > 0:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
            v_sig[:fn] *= ramp
            v_sig[-fn:] *= ramp[::-1]
        vocals[0, s_bar:e_bar] = (v_sig * 0.45).astype(np.float32)
        vocals[1, s_bar:e_bar] = (v_sig * 0.42).astype(np.float32)

    # Other stem: melodic synth pad + controlled high-frequency air shimmer in drop/chorus/outro
    for bar_idx, lbl in enumerate(bar_labels):
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        if e_bar <= s_bar:
            continue
        to = np.arange(e_bar - s_bar, dtype=np.float64) / sr
        sig_l = np.zeros(e_bar - s_bar, dtype=np.float64)
        sig_r = np.zeros(e_bar - s_bar, dtype=np.float64)
        if lbl in ("drop", "chorus", "outro"):
            for f_pad, a_pad in pad_specs:
                sig_l += a_pad * np.sin(2.0 * np.pi * f_pad * to)
                sig_r += a_pad * np.sin(2.0 * np.pi * (f_pad * 1.002) * to + 0.2)
            # Continuous spectral tier air partials so drop/outro segments reflect high_freq_mode reliably
            hf_scale = 0.85 if lbl == "drop" else 0.50
            for idx, (f_hf, a_hf) in enumerate(hf_partials):
                if f_hf < sr * 0.495:
                    w = a_hf * hf_scale
                    sig_l += w * np.sin(2.0 * np.pi * f_hf * to + 0.15 * idx)
                    sig_r += w * np.sin(2.0 * np.pi * f_hf * to + 0.15 * idx + 0.1)
        else:
            # Intro/verse light arpeggio pad
            for f_pad, a_pad in pad_specs[:2]:
                sig_l += (0.65 * a_pad) * np.sin(2.0 * np.pi * f_pad * to)
                sig_r += (0.65 * a_pad) * np.sin(2.0 * np.pi * (f_pad * 1.002) * to + 0.2)
        fn = min(fade_n, len(to) // 2)
        if fn > 0:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
            sig_l[:fn] *= ramp
            sig_l[-fn:] *= ramp[::-1]
            sig_r[:fn] *= ramp
            sig_r[-fn:] *= ramp[::-1]
        other[0, s_bar:e_bar] = sig_l.astype(np.float32)
        other[1, s_bar:e_bar] = sig_r.astype(np.float32)

    return drums, bass, vocals, other


def _synth_stems_pure_python(
    *,
    num_samples: int,
    sr: int,
    bar_dur: float,
    beat_samples: list[int],
    downbeat_set: set[int],
    hat_samples: list[int],
    bar_labels: list[str],
    hf_partials: list[tuple[float, float]],
    bass_f0: float,
    include_rumble: bool,
    key_name: str = "A",
    scale: str = "minor",
) -> tuple[Any, Any, Any, Any]:
    drums = _zeros_2xn(num_samples)
    bass = _zeros_2xn(num_samples)
    vocals = _zeros_2xn(num_samples)
    other = _zeros_2xn(num_samples)

    # Precompute band-limited Gaussian click pulse centered at s_b (0 ms peak offset, <4 kHz BW)
    pulse_rad = 64
    pulse_len = 2 * pulse_rad + 1
    gauss_win: list[float] = []
    for k in range(pulse_len):
        x = k - pulse_rad
        hann = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / (pulse_len - 1)))
        gauss_win.append(math.exp(-0.5 * (x / 16.0) ** 2) * hann)

    # Precompute kick body template once per track with smooth cosine attack
    kick_len = int(0.125 * sr)
    kick_body: list[float] = []
    for k in range(kick_len):
        t = k / float(sr)
        phase = 2.0 * math.pi * (64.0 * t + 70.0 * 0.020 * (1.0 - math.exp(-t / 0.020)))
        atk_i = 128 if k >= 128 else k
        attack = 0.5 * (1.0 - math.cos(math.pi * atk_i / 128.0))
        body_env = attack * math.exp(-t / 0.045) * 0.5 * (1.0 + math.cos(math.pi * k / kick_len))
        kick_body.append(0.38 * body_env * math.sin(phase))

    d_l, d_r = drums[0], drums[1]
    for s_b in beat_samples:
        end = min(num_samples, s_b + kick_len)
        for k in range(end - s_b):
            val = kick_body[k]
            d_l[s_b + k] += val
            d_r[s_b + k] += val

        p_amp = 2.0 if s_b in downbeat_set else 1.75
        lo = max(0, s_b - pulse_rad)
        hi = min(num_samples, s_b + pulse_rad + 1)
        g_off = lo - (s_b - pulse_rad)
        for idx in range(hi - lo):
            pv = p_amp * gauss_win[g_off + idx]
            d_l[lo + idx] += pv
            d_r[lo + idx] += pv

    # Precompute off-beat hi-hat template once (C^1 smooth envelope)
    hat_len = int(0.050 * sr)
    hat_tpl: list[float] = []
    for k in range(hat_len):
        t = k / float(sr)
        hann = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / (hat_len - 1)))
        env = math.exp(-t / 0.012) * (hann * hann)
        sig = 0.0
        for idx, (freq, amp) in enumerate(hf_partials):
            if freq < sr * 0.495:
                sig += amp * math.sin(2.0 * math.pi * freq * t + 0.3 * idx)
        hat_tpl.append(sig * env * 0.45)

    for s_h in hat_samples:
        end = min(num_samples, s_h + hat_len)
        for k in range(end - s_h):
            val = hat_tpl[k]
            d_l[s_h + k] += val
            d_r[s_h + k] += val

    # Bass stem using fast 2nd-order oscillators per active bar
    bass_partials: list[tuple[float, float]] = [(bass_f0, 1.0), (2.0 * bass_f0, 0.14)]
    if include_rumble:
        bass_partials.extend([(18.0, 0.30), (22.0, 0.25)])
    fade_n = int(0.015 * sr)
    for bar_idx, lbl in enumerate(bar_labels):
        lvl = 0.16 if lbl == "verse" else (0.42 if lbl == "drop" else (0.36 if lbl == "chorus" else 0.0))
        if lvl == 0.0:
            continue
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        scaled_partials = [(f, a * lvl) for f, a in bass_partials]
        _add_partials_seg(bass[0], bass[1], s_bar, e_bar, scaled_partials, sr=sr, fade_samples=fade_n)

    # Vocals stem
    phrase_freqs, pad_specs = _camelot_chord_freqs(key_name, scale)
    gap_n = int(0.150 * sr)
    for bar_idx, lbl in enumerate(bar_labels):
        if lbl not in ("verse", "chorus"):
            continue
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        if bar_idx % 2 == 1 and (e_bar - s_bar) > gap_n + 400:
            e_bar -= gap_n
        f_v = phrase_freqs[bar_idx % len(phrase_freqs)]
        v_partials = [(f_v, 0.15), (2.0 * f_v, 0.078), (3.0 * f_v, 0.043), (4.0 * f_v, 0.021)]
        _add_partials_seg(vocals[0], vocals[1], s_bar, e_bar, v_partials, sr=sr, fade_samples=fade_n)

    # Other stem
    intro_partials = [(f_pad, 0.65 * a_pad) for f_pad, a_pad in pad_specs[:2]]
    for bar_idx, lbl in enumerate(bar_labels):
        s_bar = int(round(bar_idx * bar_dur * sr))
        e_bar = min(num_samples, int(round((bar_idx + 1) * bar_dur * sr)))
        if lbl in ("drop", "chorus", "outro"):
            hf_scale = 0.85 if lbl == "drop" else 0.50
            o_partials = [
                *pad_specs,
                *[(f, a * hf_scale) for f, a in hf_partials],
            ]
            _add_partials_seg(
                other[0], other[1], s_bar, e_bar, o_partials, sr=sr, fade_samples=fade_n, stereo_detune=0.002
            )
        else:
            _add_partials_seg(
                other[0], other[1], s_bar, e_bar, intro_partials, sr=sr, fade_samples=fade_n, stereo_detune=0.002
            )

    return drums, bass, vocals, other


def write_synthetic_track(
    out_dir: Path | str,
    spec: SyntheticTrackSpec,
    write_stems: bool = True,
    also_int16: bool = False,
) -> dict[str, Any]:
    """Generate and write a synthetic track (float32 WAV + optional stems/int16)."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    result = generate_synthetic_track(spec)
    mix_path = root / f"{spec.track_id}.wav"
    write_wav_f32(mix_path, result.mix, sample_rate=result.sample_rate)

    stem_paths: dict[str, Path] = {}
    if write_stems:
        stems_dir = root / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for name, buf in result.stems.items():
            sp = stems_dir / f"{name}.wav"
            write_wav_f32(sp, buf, sample_rate=result.sample_rate)
            stem_paths[name] = sp

    int16_path: Path | None = None
    if also_int16:
        int16_path = root / f"{spec.track_id}_i16.wav"
        write_wav_i16(int16_path, result.mix, sample_rate=result.sample_rate, dither=True, seed=spec.seed)

    return {
        "track_path": mix_path,
        "sha256": sha256_file(mix_path),
        "stem_paths": stem_paths,
        "int16_path": int16_path,
        "result": result,
    }


# ---------------------------------------------------------------------------
# Pathological Audio Fixture Generators
# ---------------------------------------------------------------------------

def generate_hot_clipped_f32(
    path: Path | str,
    true_peak_dbtp: float = 3.5,
    duration_sec: float = 2.0,
    freq_hz: float = 1000.0,
) -> Path:
    """Create a 44.1 kHz stereo float32 WAV with peak > 0 dBFS (e.g. +3.5 dBTP)."""
    n_samples = max(1, int(round(duration_sec * SAMPLE_RATE)))
    amp = 10.0 ** (true_peak_dbtp / 20.0)
    if np is not None:
        t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
        sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
        buf = np.vstack([sig, sig])
    else:
        buf = _zeros_2xn(n_samples)
        _add_sine_seg(buf[0], buf[1], 0, n_samples, freq_hz, amp, amp, sr=SAMPLE_RATE)
    return write_wav_f32(path, buf, sample_rate=SAMPLE_RATE)


def generate_hard_clipped_flat_top(
    path: Path | str,
    consecutive_samples: int = 16,
    duration_sec: float = 2.0,
    sr: int = SAMPLE_RATE,
) -> Path:
    """Create a hard-clipped flat-top waveform with >= consecutive_samples identical ±1.0 samples."""
    n_samples = max(consecutive_samples * 4, int(round(duration_sec * sr)))
    # Use a low frequency (60 Hz) driven 10x so each half-cycle produces ~300+ flat-top ±1.0 samples
    freq = min(60.0, sr / max(4, consecutive_samples * 4))
    drive = 10.0
    if np is not None:
        t = np.arange(n_samples, dtype=np.float64) / sr
        sig = np.clip(drive * np.sin(2.0 * np.pi * freq * t), -1.0, 1.0).astype(np.float32)
        buf = np.vstack([sig, sig])
    else:
        buf = _zeros_2xn(n_samples)
        w = 2.0 * math.pi * freq / sr
        l_arr, r_arr = buf[0], buf[1]
        for i in range(n_samples):
            v = max(-1.0, min(1.0, drive * math.sin(w * i)))
            l_arr[i] = v
            r_arr[i] = v
    return write_wav_f32(path, buf, sample_rate=sr)


def generate_empty_file(path: Path | str) -> Path:
    """Create a 0-byte empty file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")
    return p


def generate_corrupt_header_file(
    path: Path | str,
    mode: Literal["truncated_riff", "garbage"] = "truncated_riff",
) -> Path:
    """Create a malformed non-empty file that fails RIFF/media inspection."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if mode == "truncated_riff":
        p.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00")
    elif mode == "garbage":
        p.write_bytes(b"\xde\xad\xbe\xef" * 256)
    else:
        raise ValueError(f"Unknown corrupt mode: {mode!r}")
    return p


def generate_silence_track(
    path: Path | str,
    duration_sec: float = 5.0,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Create an all-zero stereo float32 WAV."""
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    return write_wav_f32(path, _zeros_2xn(n_samples), sample_rate=sample_rate)


# ---------------------------------------------------------------------------
# Synthetic Project / Dossier / MixPlan JSON Builders
# ---------------------------------------------------------------------------

def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_track_meta(
    track_id: str,
    title: str,
    duration_sec: float,
    source_url: str | None = None,
    format_id: str = "251",
    acodec: str = "opus",
    abr: float = 140.0,
    asr: int = SAMPLE_RATE,
    original_ext: str = ".webm",
    extractor: str = "youtube",
    detected_external_download_links: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "track_id": track_id,
        "title": title,
        "uploader": "SyntheticDJ",
        "duration": round(duration_sec, 4),
        "source_url": source_url or f"https://www.youtube.com/watch?v={track_id}",
        "extractor": extractor,
        "format_id": format_id,
        "acodec": acodec,
        "abr": abr,
        "asr": asr,
        "original_ext": original_ext,
        "detected_external_download_links": detected_external_download_links or [],
    }


def build_audit_json(
    track_id: str,
    sha256: str,
    source_tier: str = "lossy_stream",
    codec: str = "pcm_f32le",
    spectral_cutoff_hz: float = 15500.0,
    lufs: float = -10.5,
    lra: float = 5.2,
    true_peak_dbtp: float = -4.1,
    hard_clipped: bool = False,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> dict[str, Any]:
    if source_tier not in SOURCE_TIERS:
        raise ValueError(f"Invalid source_tier: {source_tier!r}")
    return {
        "track_id": track_id,
        "sha256": sha256,
        "source_tier": source_tier,
        "codec": codec,
        "sample_rate": sample_rate,
        "channels": channels,
        "spectral_cutoff_hz": spectral_cutoff_hz,
        "lufs": lufs,
        "lra": lra,
        "true_peak_dbtp": true_peak_dbtp,
        "hard_clipped": hard_clipped,
        "warning_clipping": bool(hard_clipped or true_peak_dbtp > 2.0),
        "apollo_required": source_tier == "lossy_stream",
    }


def build_structure_json(result: SyntheticTrackResult) -> dict[str, Any]:
    bars = len(result.downbeat_times_sec)
    active_set = set(result.vocal_active_bars)
    segments = [
        {
            "label": seg["label"],
            "start": seg["start"],
            "end": seg["end"],
            "start_bar": int(seg["start_bar"]) + 1,
            "end_bar": max(int(seg["start_bar"]) + 1, int(seg["end_bar"])),
        }
        for seg in result.segments
    ]
    bar_energy: list[dict[str, Any]] = []
    for b in range(bars):
        b1 = b + 1
        lbl = "verse"
        for seg in segments:
            if seg["start_bar"] <= b1 <= seg["end_bar"]:
                lbl = seg["label"]
                break
        e = 0.88 if lbl == "drop" else (0.78 if lbl == "chorus" else (0.45 if lbl == "verse" else 0.30))
        bar_energy.append(
            {
                "bar": b1,
                "label": lbl,
                "drums_bass_energy": e,
                "vocal_active": b in active_set,
            }
        )
    return {
        "track_id": result.spec.track_id,
        "raw_bpm": result.spec.bpm,
        "bpm": result.effective_bpm,
        "bpm_normalized": abs(result.effective_bpm - result.spec.bpm) > 0.1,
        "beats": [round(t, 6) for t in result.beat_times_sec],
        "downbeats": [round(t, 6) for t in result.downbeat_times_sec],
        "segments": segments,
        "bar_energy": bar_energy,
    }


def build_harmony_json(camelot: str = "8A", strength: float = 0.88) -> dict[str, Any]:
    key_name, scale, _ = CAMELOT_TO_KEY.get(camelot, ("A", "minor", 55.0))
    return {
        "key": key_name,
        "scale": scale,
        "camelot": camelot,
        "strength": round(strength, 4),
    }


def build_vocal_map_json(result: SyntheticTrackResult) -> dict[str, Any]:
    active_set = set(result.vocal_active_bars)
    bars = len(result.downbeat_times_sec)
    beat_rms: list[dict[str, Any]] = []
    beat_idx = 0
    for b in range(bars):
        is_act = b in active_set
        for beat_in_bar in range(1, 5):
            rms = 0.35 if is_act else 0.0
            beat_rms.append(
                {
                    "beat_index": beat_idx,
                    "bar": b + 1,
                    "beat": beat_in_bar,
                    "rms": rms,
                    "active": is_act,
                }
            )
            beat_idx += 1

    active_phrases = [
        {"start_bar": b + 1, "end_bar": b + 1} for b in result.vocal_active_bars
    ]
    quiet_gaps = [
        {"start_bar": b + 1, "end_bar": b + 1} for b in result.vocal_quiet_bars
    ]
    return {
        "track_id": result.spec.track_id,
        "beat_rms": beat_rms,
        "active_phrases": active_phrases,
        "quiet_gaps": quiet_gaps,
    }


def build_lyrics_json(result: SyntheticTrackResult, language: str = "vi") -> dict[str, Any]:
    vi_words = ("lên", "bay", "đêm", "nay", "quẩy", "hết", "mình", "nhé")
    words: list[dict[str, Any]] = []
    bar_dur = 4.0 * 60.0 / result.effective_bpm
    beat_dur = 60.0 / result.effective_bpm
    idx = 0
    for b in result.vocal_active_bars:
        for beat_in_bar in range(1, 5):
            t0 = b * bar_dur + (beat_in_bar - 1) * beat_dur
            t1 = min(result.duration_sec, t0 + beat_dur * 0.7)
            words.append(
                {
                    "word": vi_words[idx % len(vi_words)],
                    "start": round(t0, 4),
                    "end": round(t1, 4),
                    "bar": b + 1,
                    "beat": beat_in_bar,
                }
            )
            idx += 1
    return {
        "track_id": result.spec.track_id,
        "language": language,
        "words": words,
    }


def build_dossier_json(
    result: SyntheticTrackResult,
    track_meta: dict[str, Any],
    audit: dict[str, Any],
    harmony: dict[str, Any],
    vocal_map: dict[str, Any],
    lyrics: dict[str, Any],
) -> dict[str, Any]:
    structure = build_structure_json(result)
    bars = len(result.downbeat_times_sec)
    active_1based = {b + 1 for b in result.vocal_active_bars}
    words = lyrics.get("words", [])

    bar_summaries: list[dict[str, Any]] = []
    for entry in structure["bar_energy"]:
        b1 = entry["bar"]
        bar_words = [w["word"] for w in words if w["bar"] == b1]
        bar_summaries.append(
            {
                "bar": b1,
                "label": entry["label"],
                "kick_bass_energy": entry["drums_bass_energy"],
                "vocal_density": 1.0 if b1 in active_1based else 0.0,
                "words": bar_words,
            }
        )

    entry_candidates = [
        {
            "bar": b + 1,
            "time_sec": round(result.downbeat_times_sec[b], 6),
            "label": bar_summaries[b]["label"],
            "vocal_free": True,
        }
        for b in result.vocal_quiet_bars
        if b < bars and bar_summaries[b]["label"] in ("intro", "drop")
    ]
    if not entry_candidates and bars > 0:
        entry_candidates = [{"bar": 1, "time_sec": 0.0, "label": "intro", "vocal_free": True}]

    exit_candidates = []
    for b in reversed(result.vocal_quiet_bars):
        if b < bars and bar_summaries[b]["label"] in ("outro", "drop"):
            trailing = [w["word"] for w in words if w["bar"] < b + 1][-3:]
            exit_candidates.append(
                {
                    "bar": b + 1,
                    "time_sec": round(result.downbeat_times_sec[b], 6),
                    "label": bar_summaries[b]["label"],
                    "vocal_free": True,
                    "trailing_words": trailing,
                }
            )
    if not exit_candidates and bars > 0:
        last_idx = max(0, bars - 2)
        exit_candidates = [
            {
                "bar": last_idx + 1,
                "time_sec": round(result.downbeat_times_sec[last_idx], 6),
                "label": "outro",
                "vocal_free": (last_idx + 1) not in active_1based,
                "trailing_words": [w["word"] for w in words][-3:],
            }
        ]

    energies = [b["kick_bass_energy"] for b in bar_summaries] or [0.5]
    return {
        "track_id": result.spec.track_id,
        "title": track_meta.get("title", result.spec.track_id),
        "duration_sec": round(result.duration_sec, 4),
        "bpm": result.effective_bpm,
        "raw_bpm": result.spec.bpm,
        "camelot": harmony["camelot"],
        "key": f"{harmony['key']} {harmony['scale']}",
        "energy_avg": round(sum(energies) / len(energies), 4),
        "energy_peak": round(max(energies), 4),
        "source_tier": audit["source_tier"],
        "warnings": ["clipping"] if audit.get("warning_clipping") else [],
        "segments": structure["segments"],
        "bars": bar_summaries,
        "clean_entry_candidates": entry_candidates,
        "clean_exit_candidates": exit_candidates,
    }


def build_mix_plan_json(
    project_name: str,
    tracks: list[SyntheticTrackResult],
    transitions: list[dict[str, Any]] | None = None,
    excluded_tracks: list[dict[str, Any]] | None = None,
    mode: str = "peak_party",
) -> dict[str, Any]:
    """Build a schema-compliant MixPlan JSON for a sequence of SyntheticTrackResult."""
    built_transitions: list[dict[str, Any]] = []
    if transitions is not None:
        built_transitions = transitions
    else:
        fx_choices = (
            ["filter_sweep", "riser_build"],
            ["vocal_echo_out"],
            ["loop_roll", "trans_gate"],
            ["spiral_out", "reverb_wash"],
        )
        for idx in range(len(tracks) - 1):
            a = tracks[idx]
            b = tracks[idx + 1]
            target_bpm = round((a.effective_bpm + b.effective_bpm) / 2.0, 2)
            stretch_a = round(((target_bpm / a.effective_bpm) - 1.0) * 100.0, 3)
            stretch_b = round(((target_bpm / b.effective_bpm) - 1.0) * 100.0, 3)
            bars_a = max(1, len(a.downbeat_times_sec))
            bars_b = max(1, len(b.downbeat_times_sec))
            transition_bars = min(8, max(1, min(bars_a, bars_b) // 2))
            max_cue_out = max(1, bars_a - transition_bars + 1)
            preferred_out = (a.vocal_quiet_bars[-2] + 1) if len(a.vocal_quiet_bars) >= 2 else max_cue_out
            cue_out = max(1, min(preferred_out, max_cue_out))
            raw_cue_in = (b.vocal_quiet_bars[0] + 1) if b.vocal_quiet_bars else 1
            cue_in = max(1, min(raw_cue_in, max(1, bars_b - transition_bars + 1)))
            base = BASE_TRANSITIONS[idx % len(BASE_TRANSITIONS)]
            fx = fx_choices[idx % len(fx_choices)][:2]
            built_transitions.append(
                {
                    "index": idx,
                    "track_a_id": a.spec.track_id,
                    "track_b_id": b.spec.track_id,
                    "base_transition": base,
                    "fx_overlays": fx,
                    "cue_out_bar": cue_out,
                    "cue_in_bar": cue_in,
                    "transition_bars": transition_bars,
                    "target_bpm": target_bpm,
                    "stretch_pct_a": stretch_a,
                    "stretch_pct_b": stretch_b,
                }
            )

    return {
        "project_name": project_name,
        "mode": mode,
        "track_order": [t.spec.track_id for t in tracks],
        "transitions": built_transitions,
        "excluded_tracks": excluded_tracks or [],
    }


def create_synthetic_project(
    projects_dir: Path | str,
    project_name: str = "synth_pilot",
    specs: list[SyntheticTrackSpec] | None = None,
    include_outlier: bool = False,
) -> dict[str, Any]:
    """Create a complete isolated synthetic dijay project directory tree on disk."""
    p_dir = Path(projects_dir) / project_name
    for sub in ("raw", "decoded", "cache", "previews", "exports"):
        (p_dir / sub).mkdir(parents=True, exist_ok=True)

    if specs is None:
        specs = [
            SyntheticTrackSpec(
                track_id="track_01",
                bpm=130.0,
                bars=16,
                camelot="8A",
                high_freq_mode="lossy_bandlimited",
                seed=101,
            ),
            SyntheticTrackSpec(
                track_id="track_02",
                bpm=134.0,
                bars=16,
                camelot="9A",
                high_freq_mode="high_320",
                seed=102,
            ),
            SyntheticTrackSpec(
                track_id="track_03",
                bpm=138.0,
                bars=16,
                camelot="10A",
                high_freq_mode="lossless",
                seed=103,
            ),
        ]
        if include_outlier:
            specs.append(
                SyntheticTrackSpec(
                    track_id="track_outlier_95",
                    bpm=95.0,
                    bars=16,
                    camelot="5A",
                    high_freq_mode="lossy_bandlimited",
                    seed=104,
                )
            )

    tier_map = {
        "lossless": ("lossless_verified", 21100.0, "flac", ".flac", "download", 1411.0),
        "high_320": ("high_320_verified", 19450.0, "mp3", ".mp3", "320", 320.0),
        "lossy_bandlimited": ("lossy_stream", 15000.0, "opus", ".webm", "251", 140.0),
    }

    all_results: list[SyntheticTrackResult] = []
    kept_results: list[SyntheticTrackResult] = []
    excluded_tracks: list[dict[str, Any]] = []
    project_tracks: list[dict[str, Any]] = []

    bpms = sorted(s.bpm for s in specs)
    median_bpm = bpms[len(bpms) // 2]

    for spec in specs:
        res = generate_synthetic_track(spec)
        all_results.append(res)

        raw_path = p_dir / "raw" / f"{spec.track_id}.wav"
        decoded_path = p_dir / "decoded" / f"{spec.track_id}.wav"
        write_wav_f32(raw_path, res.mix, sample_rate=res.sample_rate)
        write_wav_f32(decoded_path, res.mix, sample_rate=res.sample_rate)
        sha = sha256_file(raw_path)

        tier, cutoff_hz, acodec, ext, fmt_id, abr = tier_map[spec.high_freq_mode]
        meta = build_track_meta(
            track_id=spec.track_id,
            title=f"Synthetic {spec.track_id} ({spec.bpm:.0f} BPM)",
            duration_sec=res.duration_sec,
            format_id=fmt_id,
            acodec=acodec,
            abr=abr,
            original_ext=ext,
        )
        (p_dir / "raw" / f"{spec.track_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        cache_dir = p_dir / "cache" / sha
        stems_dir = cache_dir / "stems"
        analysis_dir = cache_dir / "analysis"
        stems_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        for sname, sbuf in res.stems.items():
            write_wav_f32(stems_dir / f"{sname}.wav", sbuf, sample_rate=res.sample_rate)

        audit = build_audit_json(
            track_id=spec.track_id,
            sha256=sha,
            source_tier=tier,
            spectral_cutoff_hz=cutoff_hz,
            true_peak_dbtp=-4.1,
        )
        structure = build_structure_json(res)
        harmony = build_harmony_json(spec.camelot)
        vocal_map = build_vocal_map_json(res)
        lyrics = build_lyrics_json(res)
        dossier = build_dossier_json(res, meta, audit, harmony, vocal_map, lyrics)

        (cache_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (analysis_dir / "structure.json").write_text(json.dumps(structure, indent=2), encoding="utf-8")
        (analysis_dir / "harmony.json").write_text(json.dumps(harmony, indent=2), encoding="utf-8")
        (analysis_dir / "vocal_map.json").write_text(json.dumps(vocal_map, indent=2), encoding="utf-8")
        (analysis_dir / "lyrics.json").write_text(json.dumps(lyrics, indent=2), encoding="utf-8")
        (analysis_dir / "dossier.json").write_text(json.dumps(dossier, indent=2), encoding="utf-8")

        pct_diff = abs(res.effective_bpm - median_bpm) / median_bpm * 100.0
        is_outlier = pct_diff > 6.0 and not (124.0 <= res.effective_bpm <= 145.0)
        if is_outlier:
            excluded_tracks.append(
                {
                    "track_id": spec.track_id,
                    "bpm": res.effective_bpm,
                    "reason": f"BPM {res.effective_bpm:.1f} deviates > ±6% from club cluster ({median_bpm:.1f})",
                }
            )
        else:
            kept_results.append(res)

        project_tracks.append(
            {
                "track_id": spec.track_id,
                "sha256": sha,
                "raw_path": str(raw_path),
                "decoded_path": str(decoded_path),
                "bpm": res.effective_bpm,
                "camelot": spec.camelot,
                "source_tier": tier,
                "excluded": is_outlier,
            }
        )

    mix_plan = build_mix_plan_json(project_name, kept_results, excluded_tracks=excluded_tracks)
    (p_dir / "mix_plan.json").write_text(json.dumps(mix_plan, indent=2), encoding="utf-8")

    project_state = {
        "project_name": project_name,
        "tracks": project_tracks,
        "mix_plan_path": str(p_dir / "mix_plan.json"),
    }
    (p_dir / "project.json").write_text(json.dumps(project_state, indent=2), encoding="utf-8")

    return {
        "project_dir": p_dir,
        "project_json": p_dir / "project.json",
        "mix_plan_json": p_dir / "mix_plan.json",
        "tracks": all_results,
        "kept_tracks": kept_results,
        "excluded_tracks": excluded_tracks,
    }


# ---------------------------------------------------------------------------
# DSP Verification Helpers (Pure-Python radix-2 FFT + NumPy fast-path)
# ---------------------------------------------------------------------------

def _radix2_fft_inplace(real: list[float], imag: list[float]) -> None:
    """Iterative Cooley-Tukey radix-2 FFT in pure Python."""
    n = len(real)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FFT length must be a power of 2, got {n}")
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            real[i], real[j] = real[j], real[i]
            imag[i], imag[j] = imag[j], imag[i]

    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen_r = math.cos(ang)
        wlen_i = math.sin(ang)
        for start in range(0, n, length):
            wr = 1.0
            wi = 0.0
            for k in range(half):
                u_r = real[start + k]
                u_i = imag[start + k]
                v_r = real[start + k + half] * wr - imag[start + k + half] * wi
                v_i = real[start + k + half] * wi + imag[start + k + half] * wr
                real[start + k] = u_r + v_r
                imag[start + k] = u_i + v_i
                real[start + k + half] = u_r - v_r
                imag[start + k + half] = u_i - v_i
                nxt_r = wr * wlen_r - wi * wlen_i
                wi = wr * wlen_i + wi * wlen_r
                wr = nxt_r
        length <<= 1


def compute_fft_spectrum(
    mono_samples: Sequence[float],
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 8192,
) -> tuple[list[float], list[float]]:
    """Return (freqs_hz, power_spectrum) via Welch-style Hann-windowed FFT averaging (50% hop)."""
    n = len(mono_samples)
    if n == 0:
        return [0.0], [0.0]

    hop = max(1, n_fft // 2)

    if np is not None:
        arr = np.asarray(mono_samples, dtype=np.float64)
        if n < n_fft:
            seg = np.zeros(n_fft, dtype=np.float64)
            win = np.hanning(n) if n > 1 else np.ones(1, dtype=np.float64)
            seg[:n] = arr * win
            spec = np.fft.rfft(seg)
            power = (spec.real ** 2 + spec.imag ** 2).tolist()
        else:
            starts = list(range(0, n - n_fft + 1, hop))
            if starts[-1] != n - n_fft:
                starts.append(n - n_fft)
            win = np.hanning(n_fft)
            power_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
            for s in starts:
                seg = arr[s : s + n_fft] * win
                spec = np.fft.rfft(seg)
                power_acc += spec.real ** 2 + spec.imag ** 2
            power = (power_acc / float(len(starts))).tolist()
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate).tolist()
        return freqs, power

    # Pure-Python path using n_fft (4096 or 8192)
    half_bins = n_fft // 2 + 1
    df = sample_rate / float(n_fft)
    freqs = [i * df for i in range(half_bins)]
    if n < n_fft:
        real = [0.0] * n_fft
        imag = [0.0] * n_fft
        denom = max(1, n - 1)
        for i in range(n):
            w = 1.0 if n == 1 else 0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom))
            real[i] = float(mono_samples[i]) * w
        _radix2_fft_inplace(real, imag)
        power = [real[i] * real[i] + imag[i] * imag[i] for i in range(half_bins)]
        return freqs, power

    starts = list(range(0, n - n_fft + 1, hop))
    if starts[-1] != n - n_fft:
        starts.append(n - n_fft)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n_fft - 1))) for i in range(n_fft)]
    power_acc = [0.0] * half_bins
    for s in starts:
        real = [float(mono_samples[s + i]) * hann[i] for i in range(n_fft)]
        imag = [0.0] * n_fft
        _radix2_fft_inplace(real, imag)
        for k in range(half_bins):
            power_acc[k] += real[k] * real[k] + imag[k] * imag[k]
    inv = 1.0 / float(len(starts))
    power = [p * inv for p in power_acc]
    return freqs, power


def _extract_mono_window(
    audio_2xn: Any,
    sample_rate: int,
    start_sec: float,
    end_sec: float | None,
) -> list[float] | Any:
    n = buffer_num_frames(audio_2xn)
    s = max(0, min(n, int(round(start_sec * sample_rate))))
    e = n if end_sec is None else max(s, min(n, int(round(end_sec * sample_rate))))
    if e <= s:
        return [0.0]
    if np is not None and isinstance(audio_2xn, np.ndarray):
        return 0.5 * (audio_2xn[0, s:e].astype(np.float64) + audio_2xn[1, s:e].astype(np.float64))
    left = audio_2xn[0]
    right = audio_2xn[1]
    return [0.5 * (float(left[i]) + float(right[i])) for i in range(s, e)]


def band_energy_ratio(
    audio_2xn: Any,
    low_hz: float,
    high_hz: float,
    sample_rate: int = SAMPLE_RATE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> float:
    """Compute fraction of total spectral energy lying within [low_hz, high_hz]."""
    mono = _extract_mono_window(audio_2xn, sample_rate, start_sec, end_sec)
    freqs, power = compute_fft_spectrum(mono, sample_rate=sample_rate)
    total = sum(power)
    if total <= 1e-24:
        return 0.0
    band = sum(p for f, p in zip(freqs, power) if low_hz <= f <= high_hz)
    return band / total


def spectral_rolloff_hz(
    audio_2xn: Any,
    percentile: float = 0.995,
    sample_rate: int = SAMPLE_RATE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> float:
    """Return frequency where cumulative spectral power reaches `percentile`."""
    mono = _extract_mono_window(audio_2xn, sample_rate, start_sec, end_sec)
    freqs, power = compute_fft_spectrum(mono, sample_rate=sample_rate)
    total = sum(power)
    if total <= 1e-24:
        return 0.0
    target = total * percentile
    cum = 0.0
    for f, p in zip(freqs, power):
        cum += p
        if cum >= target:
            return float(f)
    return float(freqs[-1])


def detect_impulse_peaks_ms(
    audio_2xn: Any,
    beat_times_sec: Sequence[float],
    search_window_ms: float = 50.0,
    sample_rate: int = SAMPLE_RATE,
) -> list[float]:
    """Return signed offset in ms between local peak impulse and each expected beat time."""
    n = buffer_num_frames(audio_2xn)
    half_win = int(round((search_window_ms / 1000.0) * sample_rate))
    offsets: list[float] = []
    if np is not None and isinstance(audio_2xn, np.ndarray):
        mono = 0.5 * (np.abs(audio_2xn[0]) + np.abs(audio_2xn[1]))
        for bt in beat_times_sec:
            expected = int(round(bt * sample_rate))
            lo = max(0, expected - half_win)
            hi = min(n, expected + half_win + 1)
            if hi <= lo:
                offsets.append(0.0)
                continue
            peak_idx = lo + int(np.argmax(mono[lo:hi]))
            offsets.append((peak_idx - expected) * 1000.0 / sample_rate)
        return offsets

    left, right = audio_2xn[0], audio_2xn[1]
    for bt in beat_times_sec:
        expected = int(round(bt * sample_rate))
        lo = max(0, expected - half_win)
        hi = min(n, expected + half_win + 1)
        if hi <= lo:
            offsets.append(0.0)
            continue
        best_idx = lo
        best_val = -1.0
        for i in range(lo, hi):
            v = 0.5 * (abs(float(left[i])) + abs(float(right[i])))
            if v > best_val:
                best_val = v
                best_idx = i
        offsets.append((best_idx - expected) * 1000.0 / sample_rate)
    return offsets


def measure_peak_rms_dbfs(
    audio_2xn: Any,
    sample_rate: int = SAMPLE_RATE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[float, float]:
    """Return (peak_dbfs, rms_dbfs) across stereo channels; -inf for exact silence."""
    n = buffer_num_frames(audio_2xn)
    s = max(0, min(n, int(round(start_sec * sample_rate))))
    e = n if end_sec is None else max(s, min(n, int(round(end_sec * sample_rate))))
    if e <= s:
        return float("-inf"), float("-inf")
    if np is not None and isinstance(audio_2xn, np.ndarray):
        seg = audio_2xn[:, s:e].astype(np.float64)
        peak = float(np.max(np.abs(seg)))
        rms = float(np.sqrt(np.mean(seg * seg)))
    else:
        left, right = audio_2xn[0], audio_2xn[1]
        peak = 0.0
        sq_sum = 0.0
        count = 2 * (e - s)
        for i in range(s, e):
            vl = float(left[i])
            vr = float(right[i])
            al = abs(vl)
            ar = abs(vr)
            if al > peak:
                peak = al
            if ar > peak:
                peak = ar
            sq_sum += vl * vl + vr * vr
        rms = math.sqrt(sq_sum / count)
    peak_db = 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")
    rms_db = 20.0 * math.log10(rms) if rms > 0.0 else float("-inf")
    return peak_db, rms_db
