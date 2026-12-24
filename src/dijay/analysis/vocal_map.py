"""Stage 3 Vocal Activity Map: per-beat/per-bar vocal RMS and phrase boundary gap detector."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dijay.models import BarEnergyInfo


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    return float(20.0 * math.log10(max(rms, 1e-12)))


def detect_quiet_gaps(
    vocals_2xn: np.ndarray,
    sr: int = 44100,
    threshold_db: float = -42.0,
    min_gap_ms: float = 150.0,
    hop_ms: float = 20.0,
) -> list[dict[str, float]]:
    """Detect quiet phrase-boundary windows (>= min_gap_ms) on the isolated vocals stem."""
    n_samples = vocals_2xn.shape[1]
    if n_samples == 0:
        return []

    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(hop, int(round(sr * 0.04)))
    mono = np.mean(vocals_2xn.astype(np.float64), axis=0)

    n_frames = max(1, (n_samples - win) // hop + 1)
    quiet_flags = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        s0 = i * hop
        s1 = min(n_samples, s0 + win)
        rms = float(np.sqrt(np.mean(mono[s0:s1] ** 2)))
        db = 20.0 * math.log10(max(rms, 1e-12))
        quiet_flags[i] = db <= threshold_db

    min_frames = max(1, int(math.ceil(min_gap_ms / hop_ms)))
    gaps: list[dict[str, float]] = []
    run_start: int | None = None
    for i, is_q in enumerate(quiet_flags):
        if is_q and run_start is None:
            run_start = i
        elif not is_q and run_start is not None:
            if i - run_start >= min_frames:
                t0 = run_start * hop / float(sr)
                t1 = min(n_samples / float(sr), i * hop / float(sr))
                gaps.append(
                    {
                        "start_sec": round(t0, 4),
                        "end_sec": round(t1, 4),
                        "duration_sec": round(t1 - t0, 4),
                    }
                )
            run_start = None
    if run_start is not None and (n_frames - run_start) >= min_frames:
        t0 = run_start * hop / float(sr)
        t1 = n_samples / float(sr)
        gaps.append(
            {
                "start_sec": round(t0, 4),
                "end_sec": round(t1, 4),
                "duration_sec": round(t1 - t0, 4),
            }
        )
    return gaps


def analyze_vocal_map(
    vocals_wav: Path,
    track_id: str,
    beats: list[float],
    downbeats: list[float],
    duration_sec: float,
    existing_bars: list[dict[str, Any]] | list[BarEnergyInfo] | None = None,
    vocal_active_threshold_db: float = -45.0,
    min_gap_ms: float = 150.0,
) -> dict[str, Any]:
    """Compute per-beat vocal RMS dB, per-bar vocal activity, and phrase boundary gaps."""
    data, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    vocals_2xn = np.ascontiguousarray(data.T, dtype=np.float32)
    n_samples = vocals_2xn.shape[1]
    dur = duration_sec if duration_sec > 0.0 else float(n_samples) / float(sr)

    # Per-beat vocal RMS
    sorted_beats = sorted(float(b) for b in beats if 0.0 <= float(b) <= dur + 0.2)
    if not sorted_beats:
        step = 0.5
        sorted_beats = [i * step for i in range(max(1, int(dur / step)))]

    beat_rms_db: list[float] = []
    for i, b_start in enumerate(sorted_beats):
        b_end = sorted_beats[i + 1] if i + 1 < len(sorted_beats) else dur
        s0 = max(0, min(n_samples, int(round(b_start * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round(b_end * sr)))) if n_samples > 0 else 0
        rms_val = _rms_db(vocals_2xn[:, s0:s1]) if s1 > s0 else -120.0
        beat_rms_db.append(round(rms_val, 3))

    # Per-bar vocal RMS (1-based bars matching BarEnergyInfo)
    bar_dicts: list[dict[str, Any]] = []
    if existing_bars:
        for b in existing_bars:
            b_dict = b.model_dump() if isinstance(b, BarEnergyInfo) else dict(b)
            s0 = max(0, min(n_samples, int(round(float(b_dict["start_sec"]) * sr))))
            s1 = max(s0 + 1, min(n_samples, int(round(float(b_dict["end_sec"]) * sr)))) if n_samples > 0 else 0
            v_rms = round(_rms_db(vocals_2xn[:, s0:s1]) if s1 > s0 else -120.0, 3)
            b_dict["vocal_rms_db"] = v_rms
            b_dict["is_vocal_active"] = bool(v_rms > vocal_active_threshold_db)
            bar_dicts.append(b_dict)
    else:
        dbs = sorted(float(d) for d in downbeats if 0.0 <= float(d) <= dur + 0.2)
        if not dbs:
            dbs = [0.0]
        bounds: list[tuple[float, float]] = []
        for i in range(len(dbs) - 1):
            if dbs[i + 1] > dbs[i] + 0.05:
                bounds.append((dbs[i], min(dur, dbs[i + 1])))
        if dur - dbs[-1] > 0.05:
            bounds.append((dbs[-1], dur))
        if not bounds:
            bounds.append((0.0, dur))
        for idx, (bs, be) in enumerate(bounds):
            s0 = max(0, min(n_samples, int(round(bs * sr))))
            s1 = max(s0 + 1, min(n_samples, int(round(be * sr)))) if n_samples > 0 else 0
            v_rms = round(_rms_db(vocals_2xn[:, s0:s1]) if s1 > s0 else -120.0, 3)
            bar_dicts.append(
                {
                    "bar": idx + 1,
                    "start_sec": round(bs, 6),
                    "end_sec": round(be, 6),
                    "drums_bass_rms_db": -60.0,
                    "vocal_rms_db": v_rms,
                    "is_vocal_active": bool(v_rms > vocal_active_threshold_db),
                    "segment_label": "unknown",
                }
            )

    quiet_gaps = detect_quiet_gaps(
        vocals_2xn,
        sr=sr,
        threshold_db=vocal_active_threshold_db + 3.0,
        min_gap_ms=min_gap_ms,
    )
    active_bars = [int(b["bar"]) for b in bar_dicts if b.get("is_vocal_active")]
    quiet_bars = [int(b["bar"]) for b in bar_dicts if not b.get("is_vocal_active")]

    return {
        "track_id": track_id,
        "vocal_active_threshold_db": vocal_active_threshold_db,
        "vocal_beat_rms_db": beat_rms_db,
        "bars": bar_dicts,
        "active_bars": active_bars,
        "quiet_bars": quiet_bars,
        "quiet_gaps": quiet_gaps,
    }
