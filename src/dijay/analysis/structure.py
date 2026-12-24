"""Stage 2/3A Beatgrid, Structure Analysis (allin1), Club BPM Normalization & Bar Energy."""

from __future__ import annotations

import math
import os
import tempfile
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dijay.models import BarEnergyInfo, SegmentInfo


def _refine_fractional_bpm(raw_beats: list[float], declared_bpm: float) -> float:
    """Refine integer-rounded ``allin1`` BPM from contiguous beat intervals when needed."""
    if (
        len(raw_beats) < 8
        or declared_bpm <= 0.0
        or abs(declared_bpm - round(declared_bpm)) >= 1e-3
    ):
        return declared_bpm

    rb = np.sort(np.asarray(raw_beats, dtype=np.float64))
    diffs = np.diff(rb)
    if diffs.size < 7:
        return declared_bpm
    med = float(np.median(diffs))
    if med <= 1e-3:
        return declared_bpm

    runs: list[list[int]] = [[0]]
    for i, dt in enumerate(diffs):
        if abs(float(dt) - med) <= 0.05 * med:
            runs[-1].append(i + 1)
        else:
            runs.append([i + 1])

    best_run = max(runs, key=len)
    if len(best_run) < 8:
        return declared_bpm

    x = np.arange(len(best_run), dtype=np.float64)
    slope, _ = np.polyfit(x, rb[best_run], 1)
    if slope <= 1e-3:
        return declared_bpm
    est_bpm = 60.0 / float(slope)
    rel_diff = abs(est_bpm - declared_bpm) / declared_bpm
    if 0.0015 <= rel_diff <= 0.03:
        return round(est_bpm, 4)
    return declared_bpm


def normalize_club_bpm(
    raw_bpm: float,
    bpm_min: float = 124.0,
    bpm_max: float = 150.0,
) -> tuple[float, float]:
    """Normalize half-time/double-time BPM into the target club range [bpm_min, bpm_max].

    Returns ``(normalized_bpm, factor)`` where ``normalized_bpm == raw_bpm * factor``.
    """
    if not math.isfinite(raw_bpm) or raw_bpm <= 0.0:
        raise ValueError(f"Invalid raw_bpm: {raw_bpm!r}")

    bpm = float(raw_bpm)
    factor = 1.0
    while bpm < bpm_min and bpm * 2.0 <= bpm_max + 8.0:
        bpm *= 2.0
        factor *= 2.0
    while bpm > bpm_max and bpm / 2.0 >= max(1.0, bpm_min - 8.0):
        bpm /= 2.0
        factor /= 2.0
    return round(bpm, 4), factor


def _double_grid(points: list[float], duration_sec: float) -> list[float]:
    if not points:
        return []
    pts = sorted(float(p) for p in points)
    if len(pts) == 1:
        return pts
    out: list[float] = []
    diffs = np.diff(pts)
    med_diff = float(np.median(diffs)) if diffs.size else 0.0
    for i in range(len(pts) - 1):
        out.append(pts[i])
        out.append(0.5 * (pts[i] + pts[i + 1]))
    out.append(pts[-1])
    if med_diff > 0.0 and pts[-1] + 0.5 * med_diff < duration_sec - 0.05:
        out.append(pts[-1] + 0.5 * med_diff)
    return out


def _rescale_beatgrid(
    raw_beats: list[float],
    raw_downbeats: list[float],
    raw_bpm: float,
    norm_bpm: float,
    factor: float,
    duration_sec: float,
) -> tuple[list[float], list[float]]:
    """Adjust beat and downbeat density when half-time or double-time BPM scaling occurred."""
    beats = sorted(float(b) for b in raw_beats if 0.0 <= float(b) <= duration_sec + 0.5)
    downbeats = sorted(float(d) for d in raw_downbeats if 0.0 <= float(d) <= duration_sec + 0.5)

    if factor > 1.0:
        steps = int(round(math.log2(factor)))
        for _ in range(max(1, steps)):
            beats = _double_grid(beats, duration_sec)
            if len(downbeats) >= 2:
                med_db = float(np.median(np.diff(downbeats)))
                raw_bar_sec = 240.0 / max(raw_bpm, 1.0)
                norm_bar_sec = 240.0 / max(norm_bpm, 1.0)
                if abs(med_db - raw_bar_sec) < abs(med_db - norm_bar_sec):
                    downbeats = _double_grid(downbeats, duration_sec)
    elif factor < 1.0:
        steps = int(round(math.log2(1.0 / factor)))
        for _ in range(max(1, steps)):
            if len(beats) >= 2:
                beats = beats[::2]
            if len(downbeats) >= 2:
                med_db = float(np.median(np.diff(downbeats)))
                norm_bar_sec = 240.0 / max(norm_bpm, 1.0)
                if med_db < 0.75 * norm_bar_sec:
                    downbeats = downbeats[::2]

    if not beats and duration_sec > 0.0:
        beat_dur = 60.0 / max(norm_bpm, 1.0)
        n_beats = max(1, int(duration_sec / beat_dur))
        beats = [round(i * beat_dur, 6) for i in range(n_beats)]

    if (not downbeats or (len(downbeats) < 2 and len(beats) >= 4)) and beats:
        downbeats = beats[::4]

    return [round(float(b), 6) for b in beats], [round(float(d), 6) for d in downbeats]


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    return float(20.0 * math.log10(max(rms, 1e-12)))


def _find_best_segment_idx(
    bar_start: float,
    bar_end: float,
    segments: list[SegmentInfo],
) -> int:
    if not segments:
        return -1
    best_idx = 0
    best_overlap = -1.0
    for idx, seg in enumerate(segments):
        ov = min(bar_end, seg.end_sec) - max(bar_start, seg.start_sec)
        if ov > best_overlap:
            best_overlap = ov
            best_idx = idx
    if best_overlap > 0.0:
        return best_idx
    mid = 0.5 * (bar_start + bar_end)
    return min(
        range(len(segments)),
        key=lambda i: min(abs(mid - segments[i].start_sec), abs(mid - segments[i].end_sec)),
    )


def compute_bar_energies(
    drums_2xn: np.ndarray,
    bass_2xn: np.ndarray,
    vocals_2xn: np.ndarray,
    downbeats: list[float],
    duration_sec: float,
    segments: list[SegmentInfo],
    sr: int = 44100,
    vocal_active_threshold_db: float = -45.0,
) -> tuple[list[BarEnergyInfo], list[SegmentInfo], float, float]:
    """Compute per-bar ``drums+bass`` RMS energy curve, vocal activity, and Drop/Build-up/Break labels.

    Uses 1-based bar indices (``bar >= 1``) matching ``TransitionSpec``.
    """
    n_samples = max(drums_2xn.shape[1], bass_2xn.shape[1], vocals_2xn.shape[1])
    if duration_sec <= 0.0:
        duration_sec = float(n_samples) / float(sr)

    if not downbeats:
        downbeats = [0.0]

    bar_bounds: list[tuple[float, float]] = []
    for i in range(len(downbeats) - 1):
        s = max(0.0, float(downbeats[i]))
        e = min(duration_sec, float(downbeats[i + 1]))
        if e > s + 0.05:
            bar_bounds.append((s, e))
    last_db = max(0.0, float(downbeats[-1]))
    if duration_sec - last_db > 0.05:
        bar_bounds.append((last_db, duration_sec))
    if not bar_bounds:
        bar_bounds.append((0.0, duration_sec))

    seg_list = [seg.model_copy(deep=True) for seg in segments]
    bars: list[BarEnergyInfo] = []
    bar_seg_indices: list[int] = []

    for bar_idx_0, (b_start, b_end) in enumerate(bar_bounds):
        bar_num = bar_idx_0 + 1
        s0 = max(0, min(n_samples, int(round(b_start * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round(b_end * sr)))) if n_samples > 0 else 0

        if s1 > s0:
            db_slice = (
                drums_2xn[:, s0:s1].astype(np.float64) + bass_2xn[:, s0:s1].astype(np.float64)
            )
            voc_slice = vocals_2xn[:, s0:s1].astype(np.float64)
            db_rms = _rms_db(db_slice)
            voc_rms = _rms_db(voc_slice)
        else:
            db_rms = -120.0
            voc_rms = -120.0

        is_vocal = bool(voc_rms > vocal_active_threshold_db)
        seg_idx = _find_best_segment_idx(b_start, b_end, seg_list)
        seg_label = seg_list[seg_idx].label if seg_idx >= 0 else "unknown"
        bar_seg_indices.append(seg_idx)

        bars.append(
            BarEnergyInfo(
                bar=bar_num,
                start_sec=round(b_start, 6),
                end_sec=round(b_end, 6),
                drums_bass_rms_db=round(db_rms, 3),
                vocal_rms_db=round(voc_rms, 3),
                is_vocal_active=is_vocal,
                segment_label=seg_label,
            )
        )

    db_vals = np.array([b.drums_bass_rms_db for b in bars], dtype=np.float64)
    energy_avg_db = round(float(np.mean(db_vals)), 3) if db_vals.size else -60.0
    energy_peak_db = round(float(np.max(db_vals)), 3) if db_vals.size else -60.0

    if seg_list and bars:
        p10_db = float(np.percentile(db_vals, 10))
        p25_db = float(np.percentile(db_vals, 25))
        med_db = float(np.median(db_vals))
        p85_db = float(np.percentile(db_vals, 85))
        min_db = float(np.min(db_vals))
        max_db = float(np.max(db_vals))
        dyn_range = max_db - min_db

        # Require genuine contrast between sustained peak energy and quieter sections
        # so silence or constant-level flat noise never emits false drops/breaks.
        has_contrast = (
            p85_db > -50.0
            and (p85_db - min_db) >= 2.5
            and (
                (p85_db - p10_db) >= 1.5
                or (dyn_range >= 3.5 and (p85_db - p25_db) >= 0.5)
            )
        )

        if has_contrast:
            # Anchor drop threshold to the sustained upper plateau (p85_db) rather than
            # med_db + 2.5 (which exceeds max_db on compressed club/Vinahouse tracks where
            # >50% of bars sit at full kick+bass loudness) or max_db (skewed by 1-bar spikes).
            drop_thresh = max(p85_db - 1.5, p25_db + 0.55 * (p85_db - p25_db))
            break_thresh = min(med_db - 5.0, p85_db - 8.5)
        else:
            drop_thresh = max_db + 1.0
            break_thresh = min_db - 1.0

        seg_to_bars: dict[int, list[BarEnergyInfo]] = {i: [] for i in range(len(seg_list))}
        for b, s_idx in zip(bars, bar_seg_indices):
            if s_idx >= 0:
                seg_to_bars[s_idx].append(b)

        dbs_sorted = sorted(float(d) for d in downbeats)
        max_bar = max(1, len(bars))
        seg_meds: list[float] = []
        for idx, seg in enumerate(seg_list):
            s_bars = seg_to_bars.get(idx, [])
            if s_bars:
                seg.start_bar = s_bars[0].bar
                seg.end_bar = s_bars[-1].bar
                ref_bars = s_bars
            else:
                s_bar = bisect_right(dbs_sorted, float(seg.start_sec) + 1e-6)
                e_bar = bisect_right(dbs_sorted, max(float(seg.start_sec), float(seg.end_sec) - 1e-6))
                seg.start_bar = max(1, min(max_bar, s_bar))
                seg.end_bar = max(seg.start_bar, min(max_bar, e_bar))
                ref_bars = [b for b in bars if seg.start_bar <= b.bar <= seg.end_bar]

            if ref_bars:
                seg.kick_bass_energy = round(
                    float(np.mean([b.drums_bass_rms_db for b in ref_bars])), 3
                )
                seg.vocal_density = round(
                    float(np.mean([1.0 if b.is_vocal_active else 0.0 for b in ref_bars])), 3
                )
                # Use segment median when classifying drop/break so 1-bar phrase turnaround
                # fills in 8/16-bar Vinahouse drops do not mask the sustained plateau.
                seg_med = float(np.median([b.drums_bass_rms_db for b in ref_bars]))
            else:
                seg_med = float(seg.kick_bass_energy)
            seg_meds.append(seg_med)

            lbl = seg.label.lower().strip()
            if has_contrast:
                if lbl not in {"intro", "outro", "start", "end"} and seg_med <= break_thresh:
                    seg.label = "break"
                elif lbl in {"inst", "instrumental", "chorus", "drop"}:
                    if seg_med >= drop_thresh and seg.vocal_density <= 0.6:
                        seg.label = "drop"
                    else:
                        seg.label = lbl
                else:
                    seg.label = lbl
            else:
                seg.label = "inst" if lbl == "drop" else lbl

        # Detect build-up immediately preceding a drop
        for idx in range(len(seg_list) - 1):
            cur = seg_list[idx]
            nxt = seg_list[idx + 1]
            if nxt.label != "drop" or cur.label in {"intro", "outro", "start", "end", "drop"}:
                continue
            s_bars = seg_to_bars.get(idx, [])
            if len(s_bars) < 2:
                continue
            bar_rms = [b.drums_bass_rms_db for b in s_bars]
            rise_end_to_end = bar_rms[-1] - bar_rms[0]
            tail_rise = (
                max(bar_rms[-2:]) - min(bar_rms[:-1])
                if len(bar_rms) >= 3
                else rise_end_to_end
            )
            if cur.label == "break":
                if rise_end_to_end >= 3.0:
                    cur.label = "buildup"
            elif rise_end_to_end >= 3.0 or (
                (
                    cur.label in {"inst", "instrumental", "bridge", "pre-chorus", "buildup"}
                    or cur.vocal_density <= 0.6
                )
                and (seg_meds[idx + 1] - seg_meds[idx] >= 3.5 or tail_rise >= 4.0)
            ):
                cur.label = "buildup"

        for b, s_idx in zip(bars, bar_seg_indices):
            if s_idx >= 0:
                b.segment_label = seg_list[s_idx].label

    return bars, seg_list, energy_avg_db, energy_peak_db


def _load_stereo_f32(path: Path, expected_sr: int = 44100) -> np.ndarray:
    data_nx2, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != expected_sr:
        raise ValueError(f"Expected {expected_sr} Hz WAV at {path}, got {sr} Hz")
    if data_nx2.shape[1] == 1:
        data_nx2 = np.repeat(data_nx2, 2, axis=1)
    elif data_nx2.shape[1] > 2:
        data_nx2 = data_nx2[:, :2]
    return np.ascontiguousarray(data_nx2.T, dtype=np.float32)


def analyze_structure(
    audio_path: Path,
    stems_dir: Path | None = None,
    bpm_min: float = 124.0,
    bpm_max: float = 150.0,
    device: str | None = None,
    demix_dir: Path | None = None,
    track_id: str | None = None,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Run ``allin1`` structure & beatgrid analysis, club BPM normalization, and bar energy curve."""
    import allin1  # lazy import
    import torch  # lazy import

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    info = sf.info(str(audio_path))
    sr = info.samplerate
    duration_sec = float(info.frames) / float(sr)

    has_pre_stems = (
        stems_dir is not None
        and all((stems_dir / f"{s}.wav").is_file() for s in ("drums", "bass", "vocals", "other"))
    )

    with tempfile.TemporaryDirectory(prefix="dijay_allin1_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        use_demix_dir = demix_dir or (tmp_root / "demix")
        use_spec_dir = tmp_root / "spec"
        use_demix_dir.mkdir(parents=True, exist_ok=True)
        use_spec_dir.mkdir(parents=True, exist_ok=True)

        if has_pre_stems and stems_dir is not None:
            stem_link_dir = use_demix_dir / "htdemucs" / audio_path.stem
            stem_link_dir.mkdir(parents=True, exist_ok=True)
            for s in ("drums", "bass", "vocals", "other"):
                dst = stem_link_dir / f"{s}.wav"
                if not dst.exists():
                    os.symlink((stems_dir / f"{s}.wav").resolve(), dst)

        raw_res = allin1.analyze(
            paths=audio_path,
            model="harmonix-all",
            device=resolved_device,
            demix_dir=use_demix_dir,
            spec_dir=use_spec_dir,
            keep_byproducts=True,
            multiprocess=False,
        )

    res = raw_res[0] if isinstance(raw_res, list) else raw_res

    raw_beats = [float(b) for b in (getattr(res, "beats", None) or [])]
    raw_downbeats = [float(d) for d in (getattr(res, "downbeats", None) or [])]
    raw_bpm_val = getattr(res, "bpm", None)
    if raw_bpm_val is None or float(raw_bpm_val) <= 0.0:
        if len(raw_beats) >= 2:
            med_beat = float(np.median(np.diff(raw_beats)))
            raw_bpm = 60.0 / max(med_beat, 1e-3)
        else:
            raw_bpm = 132.0
    else:
        raw_bpm = _refine_fractional_bpm(raw_beats, float(raw_bpm_val))

    norm_bpm, factor = normalize_club_bpm(raw_bpm, bpm_min=bpm_min, bpm_max=bpm_max)
    beats, downbeats = _rescale_beatgrid(
        raw_beats=raw_beats,
        raw_downbeats=raw_downbeats,
        raw_bpm=raw_bpm,
        norm_bpm=norm_bpm,
        factor=factor,
        duration_sec=duration_sec,
    )

    raw_segments = getattr(res, "segments", None) or []
    seg_models = [
        SegmentInfo(
            label=str(getattr(seg, "label", "unknown")),
            start_sec=round(float(getattr(seg, "start", 0.0)), 6),
            end_sec=round(float(getattr(seg, "end", duration_sec)), 6),
            start_bar=1,
            end_bar=1,
        )
        for seg in raw_segments
    ]
    if not seg_models:
        seg_models = [
            SegmentInfo(
                label="inst",
                start_sec=0.0,
                end_sec=round(duration_sec, 6),
                start_bar=1,
                end_bar=1,
            )
        ]

    if has_pre_stems and stems_dir is not None:
        drums_2xn = _load_stereo_f32(stems_dir / "drums.wav", expected_sr=sr)
        bass_2xn = _load_stereo_f32(stems_dir / "bass.wav", expected_sr=sr)
        vocals_2xn = _load_stereo_f32(stems_dir / "vocals.wav", expected_sr=sr)
    else:
        mix_2xn = _load_stereo_f32(audio_path, expected_sr=sr)
        drums_2xn = mix_2xn
        bass_2xn = np.zeros_like(mix_2xn)
        vocals_2xn = np.zeros_like(mix_2xn)

    bars, refined_segments, energy_avg_db, energy_peak_db = compute_bar_energies(
        drums_2xn=drums_2xn,
        bass_2xn=bass_2xn,
        vocals_2xn=vocals_2xn,
        downbeats=downbeats,
        duration_sec=duration_sec,
        segments=seg_models,
        sr=sr,
    )

    return {
        "track_id": track_id or audio_path.stem,
        "sha256": sha256 or "",
        "duration_sec": round(duration_sec, 6),
        "raw_bpm": round(raw_bpm, 4),
        "bpm": norm_bpm,
        "bpm_normalized_factor": factor,
        "beats": beats,
        "downbeats": downbeats,
        "segments": [s.model_dump() for s in refined_segments],
        "bars": [b.model_dump() for b in bars],
        "energy_avg_db": energy_avg_db,
        "energy_peak_db": energy_peak_db,
    }
