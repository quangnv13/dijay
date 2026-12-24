"""Stage 3 Musical Key Detection (Essentia edma) & Camelot Wheel Mapping."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Standard Camelot Wheel mapping (enharmonic equivalents included)
KEY_TO_CAMELOT: dict[tuple[str, str], str] = {
    # Minor (A)
    ("Ab", "minor"): "1A",
    ("G#", "minor"): "1A",
    ("Eb", "minor"): "2A",
    ("D#", "minor"): "2A",
    ("Bb", "minor"): "3A",
    ("A#", "minor"): "3A",
    ("F", "minor"): "4A",
    ("C", "minor"): "5A",
    ("G", "minor"): "6A",
    ("D", "minor"): "7A",
    ("A", "minor"): "8A",
    ("E", "minor"): "9A",
    ("B", "minor"): "10A",
    ("F#", "minor"): "11A",
    ("Gb", "minor"): "11A",
    ("C#", "minor"): "12A",
    ("Db", "minor"): "12A",
    # Major (B)
    ("B", "major"): "1B",
    ("Cb", "major"): "1B",
    ("F#", "major"): "2B",
    ("Gb", "major"): "2B",
    ("Db", "major"): "3B",
    ("C#", "major"): "3B",
    ("Ab", "major"): "4B",
    ("G#", "major"): "4B",
    ("Eb", "major"): "5B",
    ("D#", "major"): "5B",
    ("Bb", "major"): "6B",
    ("A#", "major"): "6B",
    ("F", "major"): "7B",
    ("C", "major"): "8B",
    ("G", "major"): "9B",
    ("D", "major"): "10B",
    ("A", "major"): "11B",
    ("E", "major"): "12B",
}

_CAMELOT_RE = re.compile(r"^(1[0-2]|[1-9])([AB])$")


def parse_camelot(code: str) -> tuple[int, str] | None:
    """Parse a Camelot string like '8A' into (8, 'A'), or None if invalid."""
    if not code:
        return None
    m = _CAMELOT_RE.match(code.strip().upper())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def key_to_camelot(key: str, scale: str) -> str:
    """Map musical (key, scale) to Camelot code (1A..12B)."""
    k = key.strip()
    if len(k) >= 1:
        k = k[0].upper() + k[1:]
    s = scale.strip().lower()
    if s in {"min", "m"}:
        s = "minor"
    elif s in {"maj", "M"}:
        s = "major"
    return KEY_TO_CAMELOT.get((k, s), "8A")


def camelot_distance(code_a: str, code_b: str) -> int:
    """Compute harmonic distance on the Camelot Wheel (0 = identical, 1 = adjacent/relative, 2 = energy boost)."""
    pa = parse_camelot(code_a)
    pb = parse_camelot(code_b)
    if pa is None or pb is None:
        return 6
    num_a, let_a = pa
    num_b, let_b = pb
    ring_dist = min((num_a - num_b) % 12, (num_b - num_a) % 12)
    if let_a == let_b:
        return ring_dist
    return ring_dist + 1


def camelot_compatibility_score(code_a: str, code_b: str) -> tuple[float, str]:
    """Return (score in [0, 1], label) for DJ harmonic mixing."""
    pa = parse_camelot(code_a)
    pb = parse_camelot(code_b)
    if pa is None or pb is None:
        return 0.3, "unknown"
    num_a, let_a = pa
    num_b, let_b = pb
    if num_a == num_b and let_a == let_b:
        return 1.0, "perfect_match"
    if num_a == num_b and let_a != let_b:
        return 0.90, "relative_major_minor"
    step_fwd = (num_b - num_a) % 12
    step_bwd = (num_a - num_b) % 12
    if let_a == let_b:
        if step_fwd == 1 or step_bwd == 1:
            return 0.95, "adjacent_harmonic"
        if step_fwd == 2:
            return 0.80, "energy_boost_plus2"
        if step_bwd == 2:
            return 0.65, "energy_drop_minus2"
        if step_fwd == 7 or step_bwd == 7:
            return 0.60, "diagonal_fifth"
    else:
        if step_fwd == 1 or step_bwd == 1:
            return 0.72, "diagonal_adjacent"
    dist = camelot_distance(code_a, code_b)
    return max(0.1, round(1.0 - dist * 0.14, 3)), "clash"


def _load_mono_f32(audio_path: Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1, dtype=np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def detect_key_essentia(audio_path: Path, profile: str = "edma") -> dict[str, Any]:
    """Detect musical key using Essentia KeyExtractor (edma profile) and map to Camelot."""
    mono, sr = _load_mono_f32(audio_path)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-7:
        return {
            "musical_key": "A minor",
            "key": "A",
            "scale": "minor",
            "camelot": "8A",
            "key_strength": 0.0,
            "profile": profile,
        }

    try:
        import essentia.standard as es  # type: ignore[import-untyped]

        # KeyExtractor expects 44100 Hz mono float32
        if sr != 44100:
            resampler = es.Resample(inputSampleRate=float(sr), outputSampleRate=44100.0)
            mono = np.asarray(resampler(mono), dtype=np.float32)

        extractor = es.KeyExtractor(profileType=profile)
        key, scale, strength = extractor(mono)
        key_str = str(key).strip()
        scale_str = str(scale).strip().lower()
        strength_val = float(strength)
        if not math.isfinite(strength_val):
            strength_val = 0.0
        strength_val = max(0.0, min(1.0, strength_val))
        camelot = key_to_camelot(key_str, scale_str)
        return {
            "musical_key": f"{key_str} {scale_str}",
            "key": key_str,
            "scale": scale_str,
            "camelot": camelot,
            "key_strength": round(strength_val, 4),
            "profile": profile,
        }
    except Exception:
        # Lightweight chroma-template fallback if Essentia fails on unusual input
        return _detect_key_fft_fallback(mono, sr)


def _detect_key_fft_fallback(mono: np.ndarray, sr: int) -> dict[str, Any]:
    """Simple Krumhansl/EDM pitch-class profile fallback."""
    n_fft = 16384
    hop = 8192
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    valid = (freqs >= 55.0) & (freqs <= 4000.0)
    valid_freqs = freqs[valid]
    midi_bins = np.round(69.0 + 12.0 * np.log2(valid_freqs / 440.0)).astype(int) % 12

    chroma = np.zeros(12, dtype=np.float64)
    for start in range(0, mono.size - n_fft + 1, hop):
        mag = np.abs(np.fft.rfft(mono[start : start + n_fft] * window))[valid]
        np.add.at(chroma, midi_bins, mag)

    if chroma.sum() <= 1e-12:
        return {
            "musical_key": "A minor",
            "key": "A",
            "scale": "minor",
            "camelot": "8A",
            "key_strength": 0.0,
            "profile": "fft_fallback",
        }

    chroma /= np.linalg.norm(chroma) + 1e-12
    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    maj_prof /= np.linalg.norm(maj_prof)
    min_prof /= np.linalg.norm(min_prof)
    pitch_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

    best_score = -1.0
    best_key = "A"
    best_scale = "minor"
    for root in range(12):
        s_maj = float(np.dot(chroma, np.roll(maj_prof, root)))
        if s_maj > best_score:
            best_score, best_key, best_scale = s_maj, pitch_names[root], "major"
        s_min = float(np.dot(chroma, np.roll(min_prof, root)))
        if s_min > best_score:
            best_score, best_key, best_scale = s_min, pitch_names[root], "minor"

    camelot = key_to_camelot(best_key, best_scale)
    return {
        "musical_key": f"{best_key} {best_scale}",
        "key": best_key,
        "scale": best_scale,
        "camelot": camelot,
        "key_strength": round(max(0.0, min(1.0, best_score)), 4),
        "profile": "fft_fallback",
    }


def analyze_track_harmony(
    audio_path: Path,
    track_id: str,
    profile: str = "edma",
) -> dict[str, Any]:
    """Analyze track harmony and return a JSON-serializable harmony.json dict."""
    result = detect_key_essentia(audio_path, profile=profile)
    result["track_id"] = track_id
    return result
