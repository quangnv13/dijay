"""Stage 4 Streaming Mixing Engine, Fast Preview Rendering & Full-Set Export."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.ingest.downloader import resolve_track_path
from dijay.mixer.fx import cosine_curves, cosine_fade_curve, equal_power_curves
from dijay.mixer.qc import qc_transition
from dijay.mixer.sampler import mix_sampler_events_into_buffer, render_sampler_event
from dijay.mixer.stretch import (
    DEFAULT_SR,
    STEM_NAMES,
    _compute_ramp_anchors,
    ensure_stereo_f32,
    estimate_drum_beatgrid_and_bpm,
    ramp_bpm_stems,
    stretch_stems_to_bpm,
    time_stretch_stems,
    time_stretch_timemap,
    validate_bpm_stretch,
)
from dijay.mixer.transitions import (
    TransitionRenderResult,
    compute_swap_sample,
    compute_transition_grid,
    render_transition,
)
from dijay.models import (
    BarEnergyInfo,
    MixPlan,
    PreviewMetadata,
    ProjectState,
    SamplerAnchor,
    SamplerEventSpec,
    SegmentInfo,
    TrackAnalysis,
    TrackBEntryMode,
    TrackRecord,
    TrackStatus,
    TransitionQCResult,
    TransitionSpec,
    WordTimestamp,
    atomic_write_json,
    load_project,
)


@dataclass
class FullMixResult:
    """Output summary of full-set streaming float32 render."""

    output_wav: Path
    timeline_json: Path
    duration_sec: float
    track_count: int
    timeline: list[dict[str, Any]]


def _resolve_sha(rec: TrackRecord) -> str:
    return rec.analysis_sha256 or rec.meta.sha256


def _resolve_fallback_wav(paths: ProjectPaths, rec: TrackRecord) -> Path | None:
    sha = _resolve_sha(rec)
    apollo_wav = paths.apollo_wav_for(sha)
    if apollo_wav.exists():
        return apollo_wav
    decoded_wav = paths.decoded_wav_for(rec.track_id)
    if decoded_wav.exists():
        return decoded_wav
    if rec.audit and rec.audit.decoded_path:
        p = resolve_track_path(paths, rec.audit.decoded_path)
        if p.exists():
            return p
    return None


def _read_wav_slice_f32(
    wav_path: Path,
    start_sample: int | None = None,
    num_samples: int | None = None,
) -> tuple[np.ndarray, int]:
    """Read `(2, M)` float32 slice via SoundFile seek/read without loading full file."""
    with sf.SoundFile(str(wav_path), mode="r") as f:
        sr = int(f.samplerate)
        total = int(f.frames)
        s = max(0, int(start_sample or 0))
        if s >= total:
            return np.zeros((2, 0), dtype=np.float32), sr
        f.seek(s)
        to_read = (total - s) if num_samples is None else max(0, min(int(num_samples), total - s))
        if to_read == 0:
            return np.zeros((2, 0), dtype=np.float32), sr
        data = f.read(frames=to_read, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data.T, dtype=np.float32), sr


def _stems_expected(
    paths: ProjectPaths,
    rec: TrackRecord,
    sha: str,
    stem_paths: dict[str, Path],
) -> bool:
    return (
        any(p.exists() for p in stem_paths.values())
        or paths.stems_dir_for(sha).is_dir()
        or rec.status in (TrackStatus.ENHANCED, TrackStatus.ANALYZED, TrackStatus.READY)
    )


def get_track_num_samples(paths: ProjectPaths, state: ProjectState, track_id: str) -> int:
    """Return total sample count of a track's stems (or fallback WAV) without reading audio."""
    if track_id not in state.tracks:
        raise KeyError(f"Track '{track_id}' not found in ProjectState")
    rec = state.tracks[track_id]
    sha = _resolve_sha(rec)
    stem_paths = {name: paths.stem_wav_for(sha, name) for name in STEM_NAMES}
    existing = {name: p.exists() for name, p in stem_paths.items()}
    if all(existing.values()):
        frame_counts: list[int] = []
        for name, p in stem_paths.items():
            frames = int(sf.info(str(p)).frames)
            if frames <= 0:
                raise ValueError(f"Stem '{name}' WAV has 0 frames for track '{track_id}': {p}")
            frame_counts.append(frames)
        return max(frame_counts)
    if _stems_expected(paths, rec, sha, stem_paths):
        missing = [name for name, ok in existing.items() if not ok]
        raise FileNotFoundError(
            f"Missing stems {missing} for track '{track_id}' in {paths.stems_dir_for(sha)}"
        )
    fb = _resolve_fallback_wav(paths, rec)
    if fb is not None:
        frames = int(sf.info(str(fb)).frames)
        if frames <= 0:
            raise ValueError(f"Fallback WAV has 0 frames for track '{track_id}': {fb}")
        return frames
    raise FileNotFoundError(f"No stems or decoded WAV found for track '{track_id}'")


def load_track_stems(
    paths: ProjectPaths,
    state: ProjectState,
    track_id: str,
    start_sample: int | None = None,
    num_samples: int | None = None,
    sr: int = DEFAULT_SR,
) -> dict[str, np.ndarray]:
    """
    Load 4 stems (`drums`, `bass`, `vocals`, `other`) as `(2, M)` float32 arrays.
    Slices via `SoundFile.seek/read` when `start_sample` / `num_samples` are given.
    Falls back to 150 Hz crossover split of Apollo/decoded WAV only when stems were never generated.
    """
    if track_id not in state.tracks:
        raise KeyError(f"Track '{track_id}' not found in ProjectState")
    rec = state.tracks[track_id]
    sha = _resolve_sha(rec)

    stem_paths = {name: paths.stem_wav_for(sha, name) for name in STEM_NAMES}
    existing = {name: p.exists() for name, p in stem_paths.items()}
    if all(existing.values()):
        loaded: dict[str, np.ndarray] = {}
        for name, p in stem_paths.items():
            info = sf.info(str(p))
            if int(info.frames) <= 0:
                raise ValueError(f"Stem '{name}' WAV has 0 frames for track '{track_id}': {p}")
            arr, file_sr = _read_wav_slice_f32(p, start_sample=start_sample, num_samples=num_samples)
            if file_sr != sr:
                raise RuntimeError(f"Stem {p} sample rate {file_sr} != expected {sr}")
            loaded[name] = arr
        max_len = max((v.shape[1] for v in loaded.values()), default=0)
        for name, arr in loaded.items():
            if arr.shape[1] < max_len:
                pad = np.zeros((2, max_len - arr.shape[1]), dtype=np.float32)
                loaded[name] = np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)
        return loaded

    if _stems_expected(paths, rec, sha, stem_paths):
        missing = [name for name, ok in existing.items() if not ok]
        raise FileNotFoundError(
            f"Missing stems {missing} for track '{track_id}' in {paths.stems_dir_for(sha)}"
        )

    fb = _resolve_fallback_wav(paths, rec)
    if fb is None:
        raise FileNotFoundError(
            f"Neither stems nor fallback Apollo/decoded WAV found for track '{track_id}'"
        )

    if int(sf.info(str(fb)).frames) <= 0:
        raise ValueError(f"Fallback WAV has 0 frames for track '{track_id}': {fb}")

    mix_slice, file_sr = _read_wav_slice_f32(fb, start_sample=start_sample, num_samples=num_samples)
    if file_sr != sr:
        raise RuntimeError(f"Audio {fb} sample rate {file_sr} != expected {sr}")
    n = mix_slice.shape[1]
    if n == 0:
        empty = np.zeros((2, 0), dtype=np.float32)
        return {name: empty.copy() for name in STEM_NAMES}

    sos_lp = butter(4, 150.0, btype="low", fs=sr, output="sos")
    sos_hp = butter(4, 150.0, btype="high", fs=sr, output="sos")
    bass = np.ascontiguousarray(sosfilt(sos_lp, mix_slice.astype(np.float64), axis=1), dtype=np.float32)
    other = np.ascontiguousarray(sosfilt(sos_hp, mix_slice.astype(np.float64), axis=1), dtype=np.float32)
    zeros = np.zeros((2, n), dtype=np.float32)
    return {
        "drums": zeros.copy(),
        "bass": bass,
        "vocals": zeros.copy(),
        "other": other,
    }


def load_track_analysis(paths: ProjectPaths, state: ProjectState, track_id: str) -> TrackAnalysis:
    """Load `TrackAnalysis` from `analysis.json` or assemble from `structure.json` (+ siblings)."""
    if track_id not in state.tracks:
        raise KeyError(f"Track '{track_id}' not found in ProjectState")
    rec = state.tracks[track_id]
    sha = _resolve_sha(rec)

    full_path = paths.analysis_json_for(sha, "analysis")
    if full_path.exists():
        return TrackAnalysis.model_validate_json(full_path.read_text(encoding="utf-8"))

    struct_path = paths.analysis_json_for(sha, "structure")
    if not struct_path.exists():
        raise FileNotFoundError(
            f"Missing analysis.json and structure.json for '{track_id}' in {paths.analysis_dir_for(sha)}"
        )
    struct = json.loads(struct_path.read_text(encoding="utf-8"))

    harmony_path = paths.analysis_json_for(sha, "harmony")
    harmony = (
        json.loads(harmony_path.read_text(encoding="utf-8"))
        if harmony_path.exists()
        else {}
    )
    lyrics_path = paths.analysis_json_for(sha, "lyrics")
    lyrics = (
        json.loads(lyrics_path.read_text(encoding="utf-8"))
        if lyrics_path.exists()
        else {}
    )

    bpm = float(struct.get("bpm") or 136.0)
    raw_bpm = float(struct.get("raw_bpm") or bpm)
    downbeats = [float(t) for t in struct.get("downbeats", [])]
    beats = [float(t) for t in struct.get("beats", [])]
    bar_dur = 4.0 * 60.0 / max(1.0, bpm)

    raw_bars = struct.get("bars") or struct.get("bar_energy") or []
    zero_based = bool(raw_bars and int(raw_bars[0].get("bar", 1)) == 0)
    bars: list[BarEnergyInfo] = []
    for entry in raw_bars:
        b_raw = int(entry.get("bar", 0))
        b_1 = b_raw + 1 if zero_based else max(1, b_raw)
        idx0 = b_1 - 1
        t0 = (
            float(entry["start_sec"])
            if "start_sec" in entry
            else (downbeats[idx0] if idx0 < len(downbeats) else idx0 * bar_dur)
        )
        t1 = (
            float(entry["end_sec"])
            if "end_sec" in entry
            else (downbeats[idx0 + 1] if (idx0 + 1) < len(downbeats) else t0 + bar_dur)
        )
        if "drums_bass_rms_db" in entry:
            e_db = float(entry["drums_bass_rms_db"])
        else:
            e_val = float(entry.get("drums_bass_energy", 0.5))
            e_db = 20.0 * math.log10(max(e_val, 1e-4))
        v_active = bool(entry.get("is_vocal_active", entry.get("vocal_active", False)))
        if "vocal_rms_db" in entry:
            v_db = float(entry["vocal_rms_db"])
        else:
            v_db = -12.0 if v_active else -60.0
        seg_lbl = str(entry.get("segment_label", entry.get("label", "verse")))
        bars.append(
            BarEnergyInfo(
                bar=b_1,
                start_sec=t0,
                end_sec=t1,
                drums_bass_rms_db=e_db,
                vocal_rms_db=v_db,
                is_vocal_active=v_active,
                segment_label=seg_lbl,
            )
        )

    segments: list[SegmentInfo] = []
    for seg in struct.get("segments", []):
        s_bar = int(seg.get("start_bar", 0))
        e_bar = int(seg.get("end_bar", s_bar + 1))
        if zero_based:
            s_bar += 1
            e_bar += 1
        segments.append(
            SegmentInfo(
                label=str(seg.get("label", "verse")),
                start_sec=float(seg.get("start_sec", seg.get("start", (s_bar - 1) * bar_dur))),
                end_sec=float(seg.get("end_sec", seg.get("end", e_bar * bar_dur))),
                start_bar=max(1, s_bar),
                end_bar=max(1, e_bar),
            )
        )

    words: list[WordTimestamp] = []
    for w in lyrics.get("words", []):
        wb = int(w.get("bar", 0))
        words.append(
            WordTimestamp(
                word=str(w.get("word", "")),
                start_sec=float(w.get("start", w.get("start_sec", 0.0))),
                end_sec=float(w.get("end", w.get("end_sec", 0.0))),
                bar=(wb + 1 if zero_based else max(1, wb)),
                beat=max(1, int(w.get("beat", 1))),
            )
        )

    key_str = str(harmony.get("musical_key") or "").strip()
    if not key_str and (harmony.get("key") or harmony.get("scale")):
        key_str = f"{harmony.get('key', '')} {harmony.get('scale', '')}".strip()

    return TrackAnalysis(
        track_id=track_id,
        sha256=sha,
        raw_bpm=raw_bpm,
        bpm=bpm,
        bpm_normalized_factor=bpm / max(1e-6, raw_bpm),
        beats=beats,
        downbeats=downbeats,
        segments=segments,
        musical_key=key_str,
        camelot=str(harmony.get("camelot", "")),
        key_strength=float(harmony.get("key_strength", harmony.get("strength", 0.0))),
        bars=bars,
        words=words,
        stems_dir=str(paths.stems_dir_for(sha)),
    )


def _resolve_bar_time_sec(analysis: TrackAnalysis, bar_num: int) -> float:
    """Resolve 1-based musical `bar_num` (>= 1) to track time in seconds."""
    bar_n = int(bar_num)
    if bar_n < 1:
        raise ValueError(f"Cue bar must be >= 1, got {bar_num} for track '{analysis.track_id}'")
    if float(analysis.bpm) <= 0.0:
        raise ValueError(f"Track '{analysis.track_id}' BPM must be > 0, got {analysis.bpm}")
    bar_idx = bar_n - 1
    if analysis.downbeats:
        if bar_idx < len(analysis.downbeats):
            return float(analysis.downbeats[bar_idx])
        raise ValueError(
            f"Cue bar {bar_n} out of bounds for track '{analysis.track_id}' "
            f"(available downbeats={len(analysis.downbeats)})"
        )

    if analysis.bars:
        base_bar = analysis.bars[0].bar
        target_bar = bar_idx + base_bar
        for b in analysis.bars:
            if b.bar == target_bar:
                return float(b.start_sec)
        if bar_idx < len(analysis.bars):
            return float(analysis.bars[bar_idx].start_sec)
        raise ValueError(
            f"Cue bar {bar_n} out of bounds for track '{analysis.track_id}' "
            f"(available bars={len(analysis.bars)})"
        )

    bar_dur = 4.0 * 60.0 / float(analysis.bpm)
    return float(bar_idx * bar_dur)


def _resolve_cue_sample(
    analysis: TrackAnalysis,
    bar_num: int,
    total_samples: int,
    sr: int,
    *,
    label: str,
    track_id: str,
) -> int:
    if total_samples <= 0:
        raise ValueError(f"Track '{track_id}' has 0 audio samples")
    cue_sec = _resolve_bar_time_sec(analysis, bar_num)
    cue_sample = int(round(cue_sec * sr))
    if cue_sample < 0 or cue_sample >= total_samples:
        raise ValueError(
            f"{label}={bar_num} ({cue_sec:.3f}s, sample {cue_sample}) out of bounds "
            f"for track '{track_id}' (total_samples={total_samples}, duration={total_samples / float(sr):.3f}s)"
        )
    return cue_sample


def _calibrate_cue_and_bpm(
    paths: ProjectPaths,
    state: ProjectState,
    track_id: str,
    analysis: TrackAnalysis,
    bar_num: int,
    total_samples: int,
    transition_bars: int,
    sr: int,
    *,
    label: str,
) -> tuple[int, float]:
    """Resolve cue sample and calibrate local fractional BPM + bounded phase from `drums.wav`."""
    cue_sample = _resolve_cue_sample(
        analysis,
        bar_num,
        total_samples,
        sr,
        label=label,
        track_id=track_id,
    )
    nom_bpm = float(analysis.bpm)
    if not analysis.beats or len(analysis.beats) < 4:
        return cue_sample, nom_bpm

    rec = state.tracks[track_id]
    sha = _resolve_sha(rec)
    drums_path = paths.stem_wav_for(sha, "drums")
    if not drums_path.is_file():
        return cue_sample, nom_bpm

    bar_sec = 4.0 * 60.0 / max(1.0, nom_bpm)
    cue_sec = cue_sample / float(sr)
    dur_sec = total_samples / float(sr)
    t_lo = max(0.0, cue_sec - 32.0 * bar_sec)
    t_hi = min(dur_sec, cue_sec + (float(transition_bars) + 32.0) * bar_sec)
    s_lo = max(0, min(total_samples, int(round(t_lo * sr))))
    s_hi = max(s_lo, min(total_samples, int(round(t_hi * sr))))
    if s_hi <= s_lo:
        return cue_sample, nom_bpm

    drums_slice, file_sr = _read_wav_slice_f32(
        drums_path, start_sample=s_lo, num_samples=s_hi - s_lo
    )
    if file_sr != sr or drums_slice.shape[1] == 0:
        return cue_sample, nom_bpm

    t_lo_actual = s_lo / float(sr)
    t_hi_actual = (s_lo + drums_slice.shape[1]) / float(sr)
    beats_rel = [
        float(b) - t_lo_actual
        for b in analysis.beats
        if t_lo_actual - 0.1 <= float(b) <= t_hi_actual + 0.1
    ]
    cue_rel = cue_sec - t_lo_actual
    aligned_cue_rel, eff_bpm = estimate_drum_beatgrid_and_bpm(
        drums_slice,
        beats_rel,
        nom_bpm,
        cue_rel,
        transition_bars,
        sr=sr,
    )
    if aligned_cue_rel == cue_rel and eff_bpm == nom_bpm:
        return cue_sample, nom_bpm

    aligned_sample = max(0, min(total_samples - 1, int(round((t_lo_actual + aligned_cue_rel) * sr))))
    return aligned_sample, float(eff_bpm)


def _pad_or_trim_1d_stem(arr: np.ndarray, target_n: int) -> np.ndarray:
    if arr.shape[1] == target_n:
        return arr
    if arr.shape[1] > target_n:
        return np.ascontiguousarray(arr[:, :target_n], dtype=np.float32)
    pad = np.zeros((2, target_n - arr.shape[1]), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)


def _compute_track_b_entry_window(
    spec: TransitionSpec,
    cue_in_sample: int,
    rate_b: float,
    total_b_samples: int,
    sr: int,
) -> dict[str, Any]:
    """Shared Track B entry/swap slicing math for preview, full-mix, and exporter parity."""
    overlap_out_n, beat_n, beat_samples, downbeat_samples = compute_transition_grid(
        float(spec.target_bpm), int(spec.transition_bars), sr=sr
    )
    swap_sample = compute_swap_sample(overlap_out_n, downbeat_samples)
    is_at_swap = spec.track_b_entry_mode != TrackBEntryMode.AT_TRANSITION_START
    start_sample_b = (
        0
        if spec.track_b_entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP
        else int(cue_in_sample)
    )
    active_b_out_n = (overlap_out_n - swap_sample) if is_at_swap else overlap_out_n
    trans_in_b = max(16 if is_at_swap else 64, int(round(active_b_out_n * rate_b)))
    b_avail = max(0, int(total_b_samples) - start_sample_b)
    active_out_len_b = (
        active_b_out_n
        if b_avail >= trans_in_b
        else (int(round(b_avail / rate_b)) if b_avail > 0 else 0)
    )
    solo_start_sample = min(int(total_b_samples), start_sample_b + trans_in_b)
    return {
        "overlap_out_n": overlap_out_n,
        "beat_n": beat_n,
        "beat_samples": beat_samples,
        "downbeat_samples": downbeat_samples,
        "swap_sample": swap_sample,
        "is_at_swap": is_at_swap,
        "start_sample_b": start_sample_b,
        "active_b_out_n": active_b_out_n,
        "trans_in_b": trans_in_b,
        "b_avail": b_avail,
        "active_out_len_b": active_out_len_b,
        "solo_start_sample": solo_start_sample,
    }


def build_preview_context_with_buses(
    paths: ProjectPaths,
    state: ProjectState,
    plan: MixPlan,
    transition_index: int,
    settings: DijaySettings | None = None,
) -> dict[str, Any]:
    """
    Slice, time-stretch, and render a ~30-40s transition preview window returning both
    the composite `preview_audio` and isolated transition buses (`bus_a`, `bus_b`,
    `vocals_a`, `vocals_b`, `swap_sample`) for exact Automated Transition QC.
    """
    cfg = settings or get_settings()
    sr = cfg.sample_rate
    if transition_index < 0 or transition_index >= len(plan.transitions):
        raise IndexError(
            f"Transition index {transition_index} out of range (0..{max(0, len(plan.transitions) - 1)})"
        )

    spec = plan.transitions[transition_index]
    if int(spec.cue_out_bar) < 1 or int(spec.cue_in_bar) < 1:
        raise ValueError(
            f"cue_out_bar and cue_in_bar must be >= 1, got ({spec.cue_out_bar}, {spec.cue_in_bar})"
        )
    if int(spec.transition_bars) < 1:
        raise ValueError(f"transition_bars must be >= 1, got {spec.transition_bars}")
    target_bpm = float(spec.target_bpm)
    if target_bpm <= 0.0:
        raise ValueError(f"target_bpm must be > 0, got {spec.target_bpm}")

    ana_a = load_track_analysis(paths, state, spec.track_a_id)
    ana_b = load_track_analysis(paths, state, spec.track_b_id)

    bpm_a = float(ana_a.bpm)
    bpm_b = float(ana_b.bpm)
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        raise ValueError(f"Track BPM must be > 0, got track_a={bpm_a}, track_b={bpm_b}")

    validate_bpm_stretch(bpm_a, target_bpm, settings=cfg)
    validate_bpm_stretch(bpm_b, target_bpm, settings=cfg)

    total_a_samples = get_track_num_samples(paths, state, spec.track_a_id)
    total_b_samples = get_track_num_samples(paths, state, spec.track_b_id)

    cue_out_sample, eff_bpm_a = _calibrate_cue_and_bpm(
        paths,
        state,
        spec.track_a_id,
        ana_a,
        spec.cue_out_bar,
        total_a_samples,
        spec.transition_bars,
        sr,
        label="cue_out_bar",
    )
    cue_in_sample, eff_bpm_b = _calibrate_cue_and_bpm(
        paths,
        state,
        spec.track_b_id,
        ana_b,
        spec.cue_in_bar,
        total_b_samples,
        spec.transition_bars,
        sr,
        label="cue_in_bar",
    )

    rate_a = target_bpm / eff_bpm_a
    rate_b = target_bpm / eff_bpm_b

    # Target overlap duration in output samples and input samples for A and B
    beat_sec_out = 60.0 / target_bpm
    b_win = _compute_track_b_entry_window(spec, cue_in_sample, rate_b, total_b_samples, sr)
    overlap_out_n = int(b_win["overlap_out_n"])
    swap_rel = int(b_win["swap_sample"])
    is_at_swap = bool(b_win["is_at_swap"])
    start_sample_b = int(b_win["start_sample_b"])
    active_b_out_n = int(b_win["active_b_out_n"])
    trans_in_b = int(b_win["trans_in_b"])
    b_avail = int(b_win["b_avail"])
    trans_in_a = max(64, int(round(overlap_out_n * rate_a)))

    # Pre-context on A and Post-context on B
    pre_in_a = min(cue_out_sample, max(0, int(round(cfg.preview_pre_sec * rate_a * sr))))
    a_slice_start = cue_out_sample - pre_in_a
    a_avail = max(0, total_a_samples - a_slice_start)
    a_read_len = min(a_avail, pre_in_a + trans_in_a)

    raw_a = load_track_stems(
        paths, state, spec.track_a_id, start_sample=a_slice_start, num_samples=a_read_len, sr=sr
    )
    pre_out_n = int(round(pre_in_a / rate_a)) if pre_in_a > 0 else 0
    expected_a_out_n = int(round(a_read_len / rate_a)) if a_read_len > 0 else 0
    stretched_a = time_stretch_stems(
        raw_a, sr=sr, rate=rate_a, fine=True, target_frames=expected_a_out_n
    )

    pre_a_stems = {k: v[:, :pre_out_n].copy() for k, v in stretched_a.items()}
    trans_a_stems = {k: v[:, pre_out_n:].copy() for k, v in stretched_a.items()}

    # Track B: active overlap + post-context
    post_in_b_target = max(0, int(round(cfg.preview_post_sec * rate_b * sr)))
    b_read_len = min(b_avail, trans_in_b + post_in_b_target)
    raw_b = load_track_stems(
        paths, state, spec.track_b_id, start_sample=start_sample_b, num_samples=b_read_len, sr=sr
    )
    expected_b_out_n = int(round(b_read_len / rate_b)) if b_read_len > 0 else 0
    stretched_b = time_stretch_stems(
        raw_b, sr=sr, rate=rate_b, fine=True, target_frames=expected_b_out_n
    )

    active_b_take = min(active_b_out_n, expected_b_out_n)
    active_b_stems = {k: v[:, :active_b_take].copy() for k, v in stretched_b.items()}
    post_b_stems = {k: v[:, active_b_take:].copy() for k, v in stretched_b.items()}
    post_out_n = expected_b_out_n - active_b_take
    if is_at_swap:
        pad_zero = np.zeros((2, swap_rel), dtype=np.float32)
        trans_b_stems = {
            k: np.ascontiguousarray(np.concatenate([pad_zero, v], axis=1), dtype=np.float32)
            for k, v in active_b_stems.items()
        }
    else:
        trans_b_stems = active_b_stems

    trans_res: TransitionRenderResult = render_transition(
        trans_a_stems,
        trans_b_stems,
        spec,
        sr=sr,
        settings=cfg,
        already_stretched=True,
        project_root=paths.root,
    )

    pre_a_mix = (
        pre_a_stems["drums"] + pre_a_stems["bass"] + pre_a_stems["vocals"] + pre_a_stems["other"]
    ).astype(np.float32)
    post_b_mix = (
        post_b_stems["drums"] + post_b_stems["bass"] + post_b_stems["vocals"] + post_b_stems["other"]
    ).astype(np.float32)

    pre_a_vox = pre_a_stems["vocals"]
    post_b_vox = post_b_stems["vocals"]

    zeros_pre = np.zeros((2, pre_out_n), dtype=np.float32)
    zeros_post = np.zeros((2, post_out_n), dtype=np.float32)

    full_bus_a = np.concatenate([pre_a_mix, trans_res.bus_a, zeros_post], axis=1)
    full_bus_b = np.concatenate([zeros_pre, trans_res.bus_b, post_b_mix], axis=1)
    full_beat_align_bus_a = (
        np.ascontiguousarray(
            np.concatenate([pre_a_mix, trans_res.beat_align_bus_a, zeros_post], axis=1),
            dtype=np.float32,
        )
        if trans_res.beat_align_bus_a is not None
        else None
    )
    full_vox_a = np.concatenate([pre_a_vox, trans_res.vocals_a, zeros_post], axis=1)
    full_vox_b = np.concatenate([zeros_pre, trans_res.vocals_b, post_b_vox], axis=1)
    full_drums_a = (
        np.ascontiguousarray(
            np.concatenate([pre_a_stems["drums"], trans_res.drums_a, zeros_post], axis=1),
            dtype=np.float32,
        )
        if trans_res.drums_a is not None
        else None
    )
    full_drums_b = (
        np.ascontiguousarray(
            np.concatenate([zeros_pre, trans_res.drums_b, post_b_stems["drums"]], axis=1),
            dtype=np.float32,
        )
        if trans_res.drums_b is not None
        else None
    )

    preview_audio = np.ascontiguousarray(
        np.concatenate([pre_a_mix, trans_res.mixed, post_b_mix], axis=1),
        dtype=np.float32,
    )

    t_start_sample = pre_out_n
    t_end_sample = pre_out_n + trans_res.mixed.shape[1]
    swap_sample = pre_out_n + trans_res.swap_sample

    # Overlay any MixPlan.sampler_events targeting this transition or falling inside preview windows
    if plan.sampler_events:
        preview_sampler: list[tuple[int, SamplerEventSpec]] = []
        beat_n_out = max(16, int(round(beat_sec_out * sr)))
        for ev in plan.sampler_events:
            if ev.transition_index == transition_index:
                if ev.anchor == SamplerAnchor.TRANSITION_START:
                    anchor_s = t_start_sample
                elif ev.anchor == SamplerAnchor.TRANSITION_END:
                    anchor_s = t_end_sample - 1
                else:
                    anchor_s = swap_sample
                eff_off = _snap_beat_value(ev.beat_offset, ev.snap_subdivision)
                preview_sampler.append((anchor_s + int(round(eff_off * beat_n_out)), ev))
            elif ev.transition_index is None and ev.track_id is not None:
                if ev.track_id == spec.track_a_id:
                    s_in = _resolve_track_event_input_sample(ana_a, eff_bpm_a, ev, sr)
                    if a_slice_start <= s_in < a_slice_start + a_read_len:
                        preview_sampler.append((int(round((s_in - a_slice_start) / rate_a)), ev))
                elif ev.track_id == spec.track_b_id:
                    s_in = _resolve_track_event_input_sample(ana_b, eff_bpm_b, ev, sr)
                    if start_sample_b <= s_in < start_sample_b + b_read_len:
                        pre_swap_pad = swap_rel if is_at_swap else 0
                        preview_sampler.append(
                            (
                                pre_out_n
                                + pre_swap_pad
                                + int(round((s_in - start_sample_b) / rate_b)),
                                ev,
                            )
                        )
        if preview_sampler:
            preview_audio, s_warns = mix_sampler_events_into_buffer(
                preview_audio,
                preview_sampler,
                sr=sr,
                bpm=target_bpm,
                project_root=paths.root,
                peak_ceiling=0.96,
            )
            trans_res.warnings.extend(s_warns)

    # Apply subtle micro-fade to very outer ends of preview clip
    if preview_audio.shape[1] > 64:
        fn = min(preview_audio.shape[1] // 8, max(16, int(round(cfg.micro_fade_ms * sr / 1000.0))))
        preview_audio[:, :fn] *= cosine_fade_curve(fn, fade_in=True)
        preview_audio[:, -fn:] *= cosine_fade_curve(fn, fade_in=False)

    return {
        "preview_audio": preview_audio,
        "bus_a": np.ascontiguousarray(full_bus_a, dtype=np.float32),
        "bus_b": np.ascontiguousarray(full_bus_b, dtype=np.float32),
        "beat_align_bus_a": full_beat_align_bus_a,
        "drums_a": full_drums_a,
        "drums_b": full_drums_b,
        "vocals_a": np.ascontiguousarray(full_vox_a, dtype=np.float32),
        "vocals_b": np.ascontiguousarray(full_vox_b, dtype=np.float32),
        "swap_sample": swap_sample,
        "swap_sec": swap_sample / float(sr),
        "transition_start_sec": t_start_sample / float(sr),
        "transition_end_sec": t_end_sample / float(sr),
        "xf_start_sec": (
            (pre_out_n + trans_res.xf_start_sample) / float(sr)
            if trans_res.xf_start_sample is not None
            else None
        ),
        "xf_end_sec": (
            (pre_out_n + trans_res.xf_end_sample) / float(sr)
            if trans_res.xf_end_sample is not None
            else None
        ),
        "resolved_crossfader_curve": trans_res.resolved_crossfader_curve,
        "downbeat_times_sec": [(pre_out_n + s) / float(sr) for s in trans_res.downbeat_samples],
        "beat_times_sec": [(pre_out_n + s) / float(sr) for s in trans_res.beat_samples],
        "warnings": trans_res.warnings,
    }


def _atomic_write_wav_f32(path: Path, audio_2xn: np.ndarray, sr: int = DEFAULT_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = ensure_stereo_f32(audio_2xn)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".wav",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), buf.T, sr, subtype="FLOAT")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def render_transition_preview(
    project: str | ProjectPaths,
    mix_plan: MixPlan | None = None,
    transition_index: int = 0,
    *,
    state: ProjectState | None = None,
    settings: DijaySettings | None = None,
    run_qc: bool = True,
) -> tuple[PreviewMetadata, TransitionQCResult | None]:
    """
    Render a ~30-40s preview clip (`previews/noi_XX_YY.wav` float32 + `noi_XX_YY.json`),
    and optionally run Automated Transition QC + plot generation.
    """
    cfg = settings or get_settings()
    paths = project if isinstance(project, ProjectPaths) else cfg.get_project_paths(project)
    paths.ensure_dirs()

    proj_state = state if state is not None else load_project(paths.project_json)
    plan = (
        mix_plan
        if mix_plan is not None
        else MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    )

    spec = plan.transitions[transition_index]
    ctx = build_preview_context_with_buses(
        paths=paths,
        state=proj_state,
        plan=plan,
        transition_index=transition_index,
        settings=cfg,
    )

    stem_name = f"noi_{transition_index + 1:02d}_{transition_index + 2:02d}"
    wav_path = paths.previews_dir / f"{stem_name}.wav"
    meta_path = paths.previews_dir / f"{stem_name}.json"
    qc_path = paths.previews_dir / f"{stem_name}_qc.json"
    plot_path = paths.previews_dir / f"{stem_name}_plot.png"

    preview_audio: np.ndarray = ctx["preview_audio"]
    _atomic_write_wav_f32(wav_path, preview_audio, sr=cfg.sample_rate)

    try:
        rel_wav = str(wav_path.relative_to(paths.root))
        rel_meta = str(meta_path.relative_to(paths.root))
        rel_plot = str(plot_path.relative_to(paths.root))
    except ValueError:
        rel_wav = str(wav_path)
        rel_meta = str(meta_path)
        rel_plot = str(plot_path)

    meta = PreviewMetadata(
        index=spec.index,
        track_a_id=spec.track_a_id,
        track_b_id=spec.track_b_id,
        duration_sec=round(preview_audio.shape[1] / float(cfg.sample_rate), 4),
        transition_start_sec=round(float(ctx["transition_start_sec"]), 4),
        transition_end_sec=round(float(ctx["transition_end_sec"]), 4),
        downbeat_times_sec=[round(t, 6) for t in ctx["downbeat_times_sec"]],
        wav_path=rel_wav,
        swap_sec=round(float(ctx["swap_sec"]), 4) if ctx.get("swap_sec") is not None else None,
        xf_start_sec=(
            round(float(ctx["xf_start_sec"]), 4)
            if ctx.get("xf_start_sec") is not None
            else None
        ),
        xf_end_sec=(
            round(float(ctx["xf_end_sec"]), 4) if ctx.get("xf_end_sec") is not None else None
        ),
        track_b_entry_mode=spec.track_b_entry_mode,
    )
    atomic_write_json(meta_path, meta)

    qc_res: TransitionQCResult | None = None
    if run_qc:
        qc_res = qc_transition(
            preview_audio=preview_audio,
            spec=spec,
            transition_start_sec=ctx["transition_start_sec"],
            transition_end_sec=ctx["transition_end_sec"],
            downbeat_times_sec=ctx["downbeat_times_sec"],
            sr=cfg.sample_rate,
            bus_a=ctx["bus_a"],
            bus_b=ctx["bus_b"],
            beat_align_bus_a=ctx.get("beat_align_bus_a"),
            drums_a=ctx.get("drums_a"),
            drums_b=ctx.get("drums_b"),
            vocals_a=ctx["vocals_a"],
            vocals_b=ctx["vocals_b"],
            swap_sample=ctx["swap_sample"],
            beat_times_sec=ctx["beat_times_sec"],
            plot_out_path=plot_path,
            preview_wav_path=rel_wav,
            preview_meta_path=rel_meta,
            save_plot=True,
        )
        qc_res = qc_res.model_copy(update={"plot_path": rel_plot})
        atomic_write_json(qc_path, qc_res)

    return meta, qc_res


def render_previews(
    project: str | ProjectPaths,
    index: int | None = None,
    all_transitions: bool = True,
    settings: DijaySettings | None = None,
    run_qc: bool = False,
) -> list[PreviewMetadata]:
    """
    CLI-compatible wrapper rendering selected transition previews for a project.
    """
    cfg = settings or get_settings()
    paths = project if isinstance(project, ProjectPaths) else cfg.get_project_paths(project)
    state = load_project(paths.project_json)
    plan = MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))

    if not plan.transitions:
        return []
    if index is not None:
        if index < 0 or index >= len(plan.transitions):
            raise IndexError(
                f"Transition index {index} out of range (0..{len(plan.transitions) - 1})"
            )
        indices = [index]
    elif all_transitions:
        indices = list(range(len(plan.transitions)))
    else:
        indices = [0]

    metas: list[PreviewMetadata] = []
    for idx in indices:
        meta, _ = render_transition_preview(
            paths,
            plan,
            idx,
            state=state,
            settings=cfg,
            run_qc=run_qc,
        )
        metas.append(meta)
    return metas


# ---------------------------------------------------------------------------
# Streaming Bounded-RAM Full-Set Renderer
# ---------------------------------------------------------------------------


def _snap_beat_value(val: float, snap_subdivision: float | None) -> float:
    if snap_subdivision is None or snap_subdivision <= 0.0:
        return float(val)
    return round(float(val) / float(snap_subdivision)) * float(snap_subdivision)


def _resolve_track_event_input_sample(
    analysis: TrackAnalysis,
    eff_bpm: float,
    ev: SamplerEventSpec,
    sr: int,
) -> int:
    bar_t_sec = _resolve_bar_time_sec(analysis, ev.bar)
    beat_delta = _snap_beat_value(float(ev.beat) - 1.0, ev.snap_subdivision)
    t_sec = bar_t_sec + beat_delta * (60.0 / max(1.0, float(eff_bpm)))
    return max(0, int(round(t_sec * sr)))


class _StreamingWavWriter:
    """
    Lossless chunked writer for `(2, M)` float32 audio streams with an optional bounded
    rolling lookback buffer for beat-synced sampler pre-roll and cross-chunk tails.
    """

    def __init__(
        self,
        out_file: sf.SoundFile,
        fade_n: int,
        sr: int,
        *,
        lookback_n: int = 0,
        peak_ceiling: float = 0.96,
    ) -> None:
        self._f = out_file
        self._fade_n = max(16, int(fade_n))
        self._sr = sr
        self._lookback_n = max(0, int(lookback_n))
        self._peak_ceiling = float(peak_ceiling)
        self.frames_written: int = 0
        self.flushed_frames: int = 0
        self._chunks: list[np.ndarray] = []
        self._buffered_frames: int = 0
        self._overlays: list[tuple[int, int, np.ndarray]] = []
        self.warnings: list[str] = []

    @property
    def current_sec(self) -> float:
        return self.frames_written / float(self._sr)

    def add_overlay(self, target_out_sample: int, sample_buf: np.ndarray, trigger_offset: int) -> None:
        start_out = int(target_out_sample) - int(trigger_offset)
        end_out = start_out + sample_buf.shape[1]
        if end_out <= self.flushed_frames:
            return
        self._overlays.append((start_out, end_out, sample_buf))

    def _flush_frames(self, n_flush: int, *, is_final: bool = False) -> None:
        if n_flush <= 0 or self._buffered_frames <= 0:
            return
        n_take = min(n_flush, self._buffered_frames)
        combined = (
            self._chunks[0]
            if len(self._chunks) == 1
            else np.concatenate(self._chunks, axis=1)
        )
        chunk = combined[:, :n_take].copy()
        rem = combined[:, n_take:]

        flush_start = self.flushed_frames
        flush_end = flush_start + n_take
        touched = False

        for st_out, en_out, s_buf in self._overlays:
            ov_s = max(flush_start, st_out)
            ov_e = min(flush_end, en_out)
            if ov_e <= ov_s:
                continue
            touched = True
            seg = s_buf[:, ov_s - st_out : ov_e - st_out].copy()
            # Apply micro-fades ONLY if truncated at true mix start (0) or true mix EOF
            fade_in_ms = 10.0 if (st_out < 0 and ov_s == 0) else 0.0
            fade_out_ms = 10.0 if (is_final and en_out > flush_end and ov_e == flush_end) else 0.0
            if fade_in_ms > 0.0 or fade_out_ms > 0.0:
                from dijay.mixer.fx import apply_micro_fades

                seg = apply_micro_fades(seg, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms, sr=self._sr)
            chunk[:, ov_s - flush_start : ov_e - flush_start] += seg

        if touched:
            pk = float(np.max(np.abs(chunk))) if chunk.size else 0.0
            if pk > self._peak_ceiling:
                scale = np.float32(self._peak_ceiling / pk)
                chunk = np.ascontiguousarray(chunk * scale, dtype=np.float32)
                self.warnings.append(
                    f"Streaming sampler mix peak {pk:.3f} scaled by {float(scale):.3f}"
                )

        self._f.write(chunk.T)
        self.flushed_frames = flush_end
        self._chunks = [np.ascontiguousarray(rem, dtype=np.float32)] if rem.shape[1] > 0 else []
        self._buffered_frames = rem.shape[1]
        self._overlays = [ov for ov in self._overlays if ov[1] > flush_end]

    def write_segment(self, audio_2xn: np.ndarray) -> None:
        seg = ensure_stereo_f32(audio_2xn)
        if seg.shape[1] == 0:
            return
        if self._lookback_n == 0 and not self._overlays and self._buffered_frames == 0:
            self._f.write(seg.T)
            self.flushed_frames += seg.shape[1]
            self.frames_written += seg.shape[1]
            return

        self._chunks.append(seg)
        self._buffered_frames += seg.shape[1]
        self.frames_written += seg.shape[1]

        avail = self._buffered_frames - self._lookback_n
        if avail >= 4096 or (self._lookback_n == 0 and avail > 0):
            self._flush_frames(avail, is_final=False)

    def flush(self) -> None:
        if self._buffered_frames > 0:
            self._flush_frames(self._buffered_frames, is_final=True)


def _mix_stems_dict(stems: dict[str, np.ndarray]) -> np.ndarray:
    return np.ascontiguousarray(
        stems["drums"] + stems["bass"] + stems["vocals"] + stems["other"],
        dtype=np.float32,
    )


def _blend_head_with_overlap(
    buf: np.ndarray,
    overlap_tail: np.ndarray | None,
    *,
    equal_power: bool = True,
) -> np.ndarray:
    """Crossfade `overlap_tail` (real continuation audio) into the head of `buf`."""
    if overlap_tail is None or overlap_tail.shape[1] <= 1 or buf.shape[1] <= 1:
        return buf
    fn = min(overlap_tail.shape[1], buf.shape[1])
    if fn <= 1:
        return buf
    f_out, f_in = equal_power_curves(fn) if equal_power else cosine_curves(fn)
    out = buf.copy()
    out[:, :fn] = (overlap_tail[:, :fn] * f_out + out[:, :fn] * f_in).astype(np.float32)
    return out


def _stretch_ramp_plus_sa(
    paths: ProjectPaths,
    state: ProjectState,
    track_id: str,
    tail_start: int,
    n_solo: int,
    next_sa_in_samples: int,
    next_sa_out_frames: int,
    native_bpm: float,
    bpm_start: float,
    bpm_end: float,
    sr: int,
    *,
    allow_constant_rate: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Stretch `[tail_start, tail_start + n_solo + next_sa_in_samples)` in one continuous
    Rubber Band call, keeping `solo_out_frames` identical to `_compute_ramp_anchors`.
    """
    in_a, out_a, solo_out_frames, _ = _compute_ramp_anchors(
        n_in=n_solo,
        sr=sr,
        source_bpm=native_bpm,
        bpm_start=bpm_start,
        bpm_end=bpm_end,
        beat_times_sec=None,
    )
    total_out = solo_out_frames + next_sa_out_frames
    stems_comb = load_track_stems(
        paths,
        state,
        track_id,
        start_sample=tail_start,
        num_samples=n_solo + next_sa_in_samples,
        sr=sr,
    )
    if allow_constant_rate and abs(bpm_end - bpm_start) < 1e-7:
        comb_stretched = time_stretch_stems(
            stems_comb,
            sr=sr,
            rate=float(bpm_end) / float(native_bpm),
            fine=True,
            target_frames=total_out,
            fade_tail=False,
        )
    else:
        in_ext = list(in_a)
        out_ext = list(out_a)
        beat_in_sec = 60.0 / float(native_bpm)
        beat_out_sec = 60.0 / float(bpm_end)
        k = 1
        while True:
            in_k = n_solo + int(round(k * beat_in_sec * sr))
            out_k = solo_out_frames + int(round(k * beat_out_sec * sr))
            if in_k >= n_solo + next_sa_in_samples or out_k >= total_out:
                break
            in_ext.append(in_k)
            out_ext.append(out_k)
            k += 1
        in_ext.append(n_solo + next_sa_in_samples)
        out_ext.append(total_out)
        items = list(stems_comb.items())
        if len(items) <= 1:
            comb_stretched = {
                name: time_stretch_timemap(
                    buf,
                    in_anchor_frames=in_ext,
                    out_anchor_frames=out_ext,
                    total_out_frames=total_out,
                    sr=sr,
                    fine=True,
                    centre_focus=True,
                    fade_tail=False,
                )
                for name, buf in items
            }
        else:
            max_workers = min(len(items), max(1, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    name: pool.submit(
                        time_stretch_timemap,
                        buf,
                        in_anchor_frames=in_ext,
                        out_anchor_frames=out_ext,
                        total_out_frames=total_out,
                        sr=sr,
                        fine=True,
                        centre_focus=True,
                        fade_tail=False,
                    )
                    for name, buf in items
                }
                comb_stretched = {name: fut.result() for name, fut in futures.items()}

    solo_stems = {k: v[:, :solo_out_frames].copy() for k, v in comb_stretched.items()}
    sa_st = {k: v[:, solo_out_frames:].copy() for k, v in comb_stretched.items()}
    return solo_stems, sa_st


def _stream_solo_slice(
    writer: _StreamingWavWriter,
    paths: ProjectPaths,
    state: ProjectState,
    track_id: str,
    start_sample: int,
    end_sample: int,
    native_bpm: float,
    bpm_in: float,
    bpm_out: float,
    chunk_samples: int,
    sr: int,
    settings: DijaySettings,
    *,
    native_bpm_out: float | None = None,
    entry_overlap_tail: np.ndarray | None = None,
    next_sa_in_samples: int = 0,
    next_sa_out_frames: int = 0,
    on_segment: Callable[[int, int, int, int], None] | None = None,
) -> tuple[dict[str, np.ndarray] | None, np.ndarray | None, bool]:
    """Stream `[start_sample, end_sample)` of a track in bounded chunks with smooth entry/exit ramps."""
    total_in = max(0, end_sample - start_sample)
    if total_in == 0:
        return None, None, False

    eff_bpm_out = float(native_bpm) if native_bpm_out is None else float(native_bpm_out)
    fade_n = max(16, int(round(settings.micro_fade_ms * sr / 1000.0)))
    ramp_bars_samples = int(round((4.0 * 4.0 * 60.0 / max(1.0, native_bpm)) * sr))
    need_in_ramp = abs(bpm_in - native_bpm) >= 0.05
    need_out_ramp = abs(bpm_out - eff_bpm_out) >= 0.05
    pending_entry_tail = entry_overlap_tail
    in_eq_power = abs((bpm_in / max(1e-6, native_bpm)) - 1.0) >= 1e-7

    # Short solo segment: single smooth ramp from bpm_in -> bpm_out
    if (need_in_ramp or need_out_ramp) and total_in <= 2 * ramp_bars_samples + chunk_samples // 4:
        bpm_start_short = (
            bpm_in * (eff_bpm_out / max(1e-6, native_bpm))
            if abs(eff_bpm_out - native_bpm) > 1e-6
            else bpm_in
        )
        if next_sa_in_samples > 0 and next_sa_out_frames > 0:
            solo_stems, sa_st = _stretch_ramp_plus_sa(
                paths,
                state,
                track_id,
                start_sample,
                total_in,
                next_sa_in_samples,
                next_sa_out_frames,
                eff_bpm_out,
                bpm_start_short,
                bpm_out,
                sr,
                allow_constant_rate=True,
            )
            mixed = _blend_head_with_overlap(
                _mix_stems_dict(solo_stems), pending_entry_tail, equal_power=in_eq_power
            )
            if on_segment is not None:
                on_segment(start_sample, end_sample, writer.frames_written, writer.frames_written + mixed.shape[1])
            writer.write_segment(mixed)
            exit_tail = _mix_stems_dict(sa_st)[:, :fade_n].copy()
            return sa_st, exit_tail, True

        stems = load_track_stems(
            paths, state, track_id, start_sample=start_sample, num_samples=total_in, sr=sr
        )
        ramped, _, _ = ramp_bpm_stems(
            stems,
            sr=sr,
            source_bpm=eff_bpm_out,
            bpm_start=bpm_start_short,
            bpm_end=bpm_out,
            fade_tail=False,
            settings=settings,
        )
        mixed = _blend_head_with_overlap(
            _mix_stems_dict(ramped), pending_entry_tail, equal_power=in_eq_power
        )
        if on_segment is not None:
            on_segment(start_sample, end_sample, writer.frames_written, writer.frames_written + mixed.shape[1])
        writer.write_segment(mixed)
        return None, None, True

    cur = start_sample
    if need_in_ramp:
        in_len = min(ramp_bars_samples, total_in // 3)
        if in_len > 64:
            stems = load_track_stems(paths, state, track_id, start_sample=cur, num_samples=in_len, sr=sr)
            ramped, _, _ = ramp_bpm_stems(
                stems,
                sr=sr,
                source_bpm=native_bpm,
                bpm_start=bpm_in,
                bpm_end=native_bpm,
                fade_tail=False,
                settings=settings,
            )
            mixed = _blend_head_with_overlap(
                _mix_stems_dict(ramped), pending_entry_tail, equal_power=in_eq_power
            )
            pending_entry_tail = None
            seg_src_start = cur
            cur += in_len
            # Crossfade tail of in_ramp into unstretched audio preceding `cur` for seamless `mid` entry
            if cur < end_sample:
                fn_b = min(fade_n, in_len, mixed.shape[1])
                if fn_b > 1:
                    pre_mid = _mix_stems_dict(
                        load_track_stems(
                            paths, state, track_id, start_sample=cur - fn_b, num_samples=fn_b, sr=sr
                        )
                    )
                    f_out, f_in = equal_power_curves(fn_b)
                    mixed = mixed.copy()
                    mixed[:, -fn_b:] = (mixed[:, -fn_b:] * f_out + pre_mid * f_in).astype(np.float32)
            if on_segment is not None:
                on_segment(seg_src_start, cur, writer.frames_written, writer.frames_written + mixed.shape[1])
            writer.write_segment(mixed)

    raw_out_len = min(ramp_bars_samples, max(0, end_sample - cur) // 2) if need_out_ramp else 0
    out_len = raw_out_len if raw_out_len > 64 else 0
    mid_end = end_sample - out_len

    while cur < mid_end:
        take = min(chunk_samples, mid_end - cur)
        stems = load_track_stems(paths, state, track_id, start_sample=cur, num_samples=take, sr=sr)
        chunk_mix = _mix_stems_dict(stems)
        if pending_entry_tail is not None:
            chunk_mix = _blend_head_with_overlap(chunk_mix, pending_entry_tail, equal_power=in_eq_power)
            pending_entry_tail = None
        if on_segment is not None:
            on_segment(cur, cur + take, writer.frames_written, writer.frames_written + chunk_mix.shape[1])
        writer.write_segment(chunk_mix)
        cur += take

    if out_len > 64 and cur < end_sample:
        n_solo = end_sample - cur
        if next_sa_in_samples > 0 and next_sa_out_frames > 0:
            solo_stems, sa_st = _stretch_ramp_plus_sa(
                paths,
                state,
                track_id,
                cur,
                n_solo,
                next_sa_in_samples,
                next_sa_out_frames,
                eff_bpm_out,
                eff_bpm_out,
                bpm_out,
                sr,
                allow_constant_rate=False,
            )
            mixed = _mix_stems_dict(solo_stems)
            if pending_entry_tail is not None:
                mixed = _blend_head_with_overlap(mixed, pending_entry_tail, equal_power=in_eq_power)
            elif cur > start_sample:
                fn_b = min(fade_n, n_solo, mixed.shape[1])
                if fn_b > 1:
                    post_mid = _mix_stems_dict(
                        load_track_stems(paths, state, track_id, start_sample=cur, num_samples=fn_b, sr=sr)
                    )
                    mixed = _blend_head_with_overlap(mixed, post_mid, equal_power=True)
            if on_segment is not None:
                on_segment(cur, end_sample, writer.frames_written, writer.frames_written + mixed.shape[1])
            writer.write_segment(mixed)
            exit_tail = _mix_stems_dict(sa_st)[:, :fade_n].copy()
            return sa_st, exit_tail, True

        stems = load_track_stems(
            paths, state, track_id, start_sample=cur, num_samples=n_solo, sr=sr
        )
        ramped, _, _ = ramp_bpm_stems(
            stems,
            sr=sr,
            source_bpm=eff_bpm_out,
            bpm_start=eff_bpm_out,
            bpm_end=bpm_out,
            fade_tail=False,
            settings=settings,
        )
        mixed = _mix_stems_dict(ramped)
        if pending_entry_tail is not None:
            mixed = _blend_head_with_overlap(mixed, pending_entry_tail, equal_power=in_eq_power)
        elif cur > start_sample:
            fn_b = min(fade_n, n_solo, mixed.shape[1])
            if fn_b > 1:
                post_mid = _mix_stems_dict(
                    load_track_stems(paths, state, track_id, start_sample=cur, num_samples=fn_b, sr=sr)
                )
                mixed = _blend_head_with_overlap(mixed, post_mid, equal_power=True)
        if on_segment is not None:
            on_segment(cur, end_sample, writer.frames_written, writer.frames_written + mixed.shape[1])
        writer.write_segment(mixed)
        return None, None, True

    return None, None, False


def render_full_mix(
    project: str | ProjectPaths,
    mix_plan: MixPlan | None = None,
    output: Path | None = None,
    *,
    settings: DijaySettings | None = None,
    state: ProjectState | None = None,
    chunk_sec: float = 30.0,
) -> FullMixResult:
    """
    Stream-render the complete nonstop float32 mix (`exports/mix_unmastered_f32.wav`)
    and track timestamp map (`exports/mix_timeline.json`) in bounded RAM.
    """
    cfg = settings or get_settings()
    sr = cfg.sample_rate
    paths = project if isinstance(project, ProjectPaths) else cfg.get_project_paths(project)
    paths.ensure_dirs()

    proj_state = state if state is not None else load_project(paths.project_json)
    plan = (
        mix_plan
        if mix_plan is not None
        else MixPlan.model_validate_json(paths.mix_plan_json.read_text(encoding="utf-8"))
    )

    if not plan.track_order:
        raise ValueError("MixPlan.track_order is empty")
    expected_tr = max(0, len(plan.track_order) - 1)
    if len(plan.transitions) != expected_tr:
        raise ValueError(
            f"MixPlan has {len(plan.track_order)} tracks so expected {expected_tr} transitions, "
            f"got {len(plan.transitions)}"
        )

    out_wav = output if output is not None else (paths.exports_dir / "mix_unmastered_f32.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    timeline_path = paths.exports_dir / "mix_timeline.json"

    chunk_samples = max(sr, int(round(max(1.0, float(chunk_sec)) * sr)))
    fade_n = max(16, int(round(cfg.micro_fade_ms * sr / 1000.0)))

    analyses = {tid: load_track_analysis(paths, proj_state, tid) for tid in plan.track_order}
    total_samples = {tid: get_track_num_samples(paths, proj_state, tid) for tid in plan.track_order}
    for tid in plan.track_order:
        if float(analyses[tid].bpm) <= 0.0:
            raise ValueError(f"Track '{tid}' BPM must be > 0, got {analyses[tid].bpm}")
        if total_samples[tid] <= 0:
            raise ValueError(f"Track '{tid}' has 0 audio samples")
    cue_out_a: list[int] = []
    eff_bpm_a: list[float] = []
    cue_in_b: list[int] = []
    eff_bpm_b: list[float] = []
    for tr in plan.transitions:
        if int(tr.cue_out_bar) < 1 or int(tr.cue_in_bar) < 1:
            raise ValueError(
                f"cue_out_bar and cue_in_bar must be >= 1, got ({tr.cue_out_bar}, {tr.cue_in_bar})"
            )
        if int(tr.transition_bars) < 1:
            raise ValueError(f"transition_bars must be >= 1, got {tr.transition_bars}")
        if float(tr.target_bpm) <= 0.0:
            raise ValueError(f"target_bpm must be > 0, got {tr.target_bpm}")
        validate_bpm_stretch(float(analyses[tr.track_a_id].bpm), float(tr.target_bpm), settings=cfg)
        validate_bpm_stretch(float(analyses[tr.track_b_id].bpm), float(tr.target_bpm), settings=cfg)

    if len(plan.transitions) <= 1:
        for tr in plan.transitions:
            ca, ba = _calibrate_cue_and_bpm(
                paths,
                proj_state,
                tr.track_a_id,
                analyses[tr.track_a_id],
                tr.cue_out_bar,
                total_samples[tr.track_a_id],
                tr.transition_bars,
                sr,
                label="cue_out_bar",
            )
            cb, bb = _calibrate_cue_and_bpm(
                paths,
                proj_state,
                tr.track_b_id,
                analyses[tr.track_b_id],
                tr.cue_in_bar,
                total_samples[tr.track_b_id],
                tr.transition_bars,
                sr,
                label="cue_in_bar",
            )
            cue_out_a.append(ca)
            eff_bpm_a.append(ba)
            cue_in_b.append(cb)
            eff_bpm_b.append(bb)
    else:
        cal_workers = min(len(plan.transitions) * 2, max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=cal_workers) as cal_pool:
            cal_futs = [
                (
                    cal_pool.submit(
                        _calibrate_cue_and_bpm,
                        paths,
                        proj_state,
                        tr.track_a_id,
                        analyses[tr.track_a_id],
                        tr.cue_out_bar,
                        total_samples[tr.track_a_id],
                        tr.transition_bars,
                        sr,
                        label="cue_out_bar",
                    ),
                    cal_pool.submit(
                        _calibrate_cue_and_bpm,
                        paths,
                        proj_state,
                        tr.track_b_id,
                        analyses[tr.track_b_id],
                        tr.cue_in_bar,
                        total_samples[tr.track_b_id],
                        tr.transition_bars,
                        sr,
                        label="cue_in_bar",
                    ),
                )
                for tr in plan.transitions
            ]
            for fa, fb in cal_futs:
                ca, ba = fa.result()
                cb, bb = fb.result()
                cue_out_a.append(ca)
                eff_bpm_a.append(ba)
                cue_in_b.append(cb)
                eff_bpm_b.append(bb)

    for idx_tr in range(1, len(plan.transitions)):
        prev_tr = plan.transitions[idx_tr - 1]
        next_tr = plan.transitions[idx_tr]
        tid_mid = plan.track_order[idx_tr]
        if prev_tr.track_b_id == tid_mid and next_tr.track_a_id == tid_mid:
            native_mid_bpm = eff_bpm_b[idx_tr - 1]
            cue_in_mid = cue_in_b[idx_tr - 1]
            prev_rate = float(prev_tr.target_bpm) / native_mid_bpm
            prev_win = _compute_track_b_entry_window(
                prev_tr, cue_in_mid, prev_rate, total_samples[tid_mid], sr
            )
            solo_start_mid = int(prev_win["solo_start_sample"])
            cue_out_mid = cue_out_a[idx_tr]
            if cue_out_mid < solo_start_mid:
                raise ValueError(
                    f"Overlapping transitions on track '{tid_mid}': transition {idx_tr} "
                    f"cue_out_bar={next_tr.cue_out_bar} (sample {cue_out_mid}) precedes end of "
                    f"transition {idx_tr - 1} (sample {solo_start_mid})"
                )

    timeline: list[dict[str, Any]] = []
    transitions_timeline: list[dict[str, Any]] = []

    # Pre-render MixPlan.sampler_events & compute bounded rolling lookback buffer size
    prepared_plan_samplers: list[tuple[int, SamplerEventSpec, float, np.ndarray, int]] = []
    resolved_plan_samplers: set[int] = set()
    lookback_n = 0
    if plan.sampler_events:
        max_preroll_needed = 0
        for ev_idx, ev in enumerate(plan.sampler_events):
            if ev.transition_index is not None:
                if ev.transition_index < 0 or ev.transition_index >= len(plan.transitions):
                    raise ValueError(
                        f"MixPlan.sampler_events[{ev_idx}] transition_index={ev.transition_index} "
                        f"out of range (0..{max(0, len(plan.transitions) - 1)})"
                    )
                ev_bpm = float(plan.transitions[ev.transition_index].target_bpm)
            elif ev.track_id is not None:
                if ev.track_id not in analyses:
                    raise ValueError(
                        f"MixPlan.sampler_events[{ev_idx}] track_id='{ev.track_id}' not in track_order"
                    )
                ev_bpm = float(analyses[ev.track_id].bpm)
            else:
                raise ValueError(
                    f"MixPlan.sampler_events[{ev_idx}] must specify transition_index or track_id"
                )
            s_buf, trig_off = render_sampler_event(
                ev, sr=sr, bpm=ev_bpm, project_root=paths.root
            )
            neg_off_n = (
                max(
                    0,
                    int(
                        round(
                            -_snap_beat_value(ev.beat_offset, ev.snap_subdivision)
                            * (60.0 / max(1.0, ev_bpm))
                            * sr
                        )
                    ),
                )
                if ev.transition_index is not None
                else 0
            )
            max_preroll_needed = max(max_preroll_needed, trig_off + neg_off_n)
            prepared_plan_samplers.append((ev_idx, ev, ev_bpm, s_buf, trig_off))

        min_bpm = min(
            [float(analyses[t].bpm) for t in plan.track_order]
            + [float(tr.target_bpm) for tr in plan.transitions]
        )
        max_cap = int(round(36.0 * (60.0 / max(60.0, min_bpm)) * sr))
        lookback_n = max(fade_n, min(max_cap, max_preroll_needed + fade_n))

    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_wav.parent),
        prefix=f".{out_wav.stem}.",
        suffix=".wav",
    )
    os.close(fd)
    tmp_wav = Path(tmp_name)

    try:
        with sf.SoundFile(
            str(tmp_wav), mode="w", samplerate=sr, channels=cfg.channels, subtype="FLOAT"
        ) as sf_out:
            writer = _StreamingWavWriter(
                sf_out, fade_n=fade_n, sr=sr, lookback_n=lookback_n, peak_ceiling=0.96
            )

            def _map_track_segment(
                map_tid: str,
                src_s: int,
                src_e: int,
                out_s: int,
                out_e: int,
                *,
                include_end: bool = False,
            ) -> None:
                if not prepared_plan_samplers:
                    return
                ana_m = analyses[map_tid]
                for ev_idx, ev, ev_bpm, s_buf, trig_off in prepared_plan_samplers:
                    if ev_idx in resolved_plan_samplers:
                        continue
                    if ev.transition_index is not None or ev.track_id != map_tid:
                        continue
                    s_in = _resolve_track_event_input_sample(ana_m, ev_bpm, ev, sr)
                    in_seg = (src_s <= s_in <= src_e) if include_end else (src_s <= s_in < src_e)
                    if in_seg:
                        rel = (s_in - src_s) / float(max(1, src_e - src_s))
                        t_out = out_s + int(round(rel * (out_e - out_s)))
                        writer.add_overlay(t_out, s_buf, trig_off)
                        resolved_plan_samplers.add(ev_idx)

            n_tracks = len(plan.track_order)
            n_transitions = max(0, n_tracks - 1)

            def _prepare_track_b_stems(tr_idx: int) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
                tr_p = plan.transitions[tr_idx]
                tid_bp = tr_p.track_b_id
                bpm_bp = eff_bpm_b[tr_idx]
                target_bpm_p = float(tr_p.target_bpm)
                rate_bp = target_bpm_p / bpm_bp

                b_win_p = _compute_track_b_entry_window(
                    tr_p, cue_in_b[tr_idx], rate_bp, total_samples[tid_bp], sr
                )
                swap_rel_p = int(b_win_p["swap_sample"])
                is_at_swap_p = bool(b_win_p["is_at_swap"])
                start_sample_bp = int(b_win_p["start_sample_b"])
                trans_in_bp = int(b_win_p["trans_in_b"])
                b_avail_p = int(b_win_p["b_avail"])
                out_len_bp = int(b_win_p["active_out_len_b"])

                margin_b_out = max(fade_n, int(round(0.05 * sr)))
                b_solo_avail = max(0, b_avail_p - trans_in_bp)
                if b_solo_avail > 0:
                    extra_in_b = min(
                        b_solo_avail, max(1, int(round((fade_n + margin_b_out) * rate_bp)))
                    )
                    extra_out_b = max(1, int(round(extra_in_b / rate_bp)))
                    keep_tail_n = min(fade_n, extra_out_b)
                else:
                    extra_in_b = 0
                    extra_out_b = 0
                    keep_tail_n = 0

                stems_b = load_track_stems(
                    paths,
                    proj_state,
                    tid_bp,
                    start_sample=start_sample_bp,
                    num_samples=min(b_avail_p, trans_in_bp + extra_in_b),
                    sr=sr,
                )
                sb_target_frames = out_len_bp + extra_out_b
                sb_st_ext, _ = stretch_stems_to_bpm(
                    stems_b,
                    sr,
                    bpm_bp,
                    target_bpm_p,
                    target_frames=sb_target_frames,
                    fade_tail=False,
                    settings=cfg,
                )
                if keep_tail_n > 0:
                    sb_active = {k: v[:, :out_len_bp].copy() for k, v in sb_st_ext.items()}
                    tail_p: np.ndarray | None = _mix_stems_dict(
                        {
                            k: v[:, out_len_bp : out_len_bp + keep_tail_n].copy()
                            for k, v in sb_st_ext.items()
                        }
                    )
                else:
                    sb_active = {k: v[:, :out_len_bp].copy() for k, v in sb_st_ext.items()}
                    tail_p = None

                if is_at_swap_p:
                    pad_zero_b = np.zeros((2, swap_rel_p), dtype=np.float32)
                    sb_st_p = {
                        k: np.ascontiguousarray(
                            np.concatenate([pad_zero_b, v], axis=1), dtype=np.float32
                        )
                        for k, v in sb_active.items()
                    }
                else:
                    sb_st_p = sb_active
                return sb_st_p, tail_p

            prefetch_depth = min(3, n_transitions) if (os.cpu_count() or 1) >= 4 else 0
            prefetch_pool = (
                ThreadPoolExecutor(max_workers=prefetch_depth) if prefetch_depth > 0 else None
            )
            prefetch_futs: dict[int, Any] = {}
            if prefetch_pool is not None:
                for p_idx in range(prefetch_depth):
                    prefetch_futs[p_idx] = prefetch_pool.submit(_prepare_track_b_stems, p_idx)

            for i, tid in enumerate(plan.track_order):
                ana = analyses[tid]
                ana_bpm = float(ana.bpm)
                rec = proj_state.tracks[tid]
                title = rec.meta.title

                if i == 0:
                    entry_sec = 0.0
                    solo_start_sec = 0.0
                    solo_start_sample = 0
                    native_bpm_in = eff_bpm_a[0] if n_tracks > 1 else ana_bpm
                    bpm_in = native_bpm_in
                else:
                    prev_tr = plan.transitions[i - 1]
                    cue_in_sample = cue_in_b[i - 1]
                    native_bpm_in = eff_bpm_b[i - 1]
                    prev_rate = float(prev_tr.target_bpm) / native_bpm_in
                    prev_win = _compute_track_b_entry_window(
                        prev_tr, cue_in_sample, prev_rate, total_samples[tid], sr
                    )
                    solo_start_sample = int(prev_win["solo_start_sample"])
                    bpm_in = float(prev_tr.target_bpm)
                    # entry_sec & solo_start_sec were recorded when rendering prev_tr
                    entry_sec = timeline[-1]["_next_entry_sec"]
                    solo_start_sec = timeline[-1]["_next_solo_sec"]

                if i < n_tracks - 1:
                    next_tr = plan.transitions[i]
                    cue_out_sample = cue_out_a[i]
                    native_bpm_out = eff_bpm_a[i]
                    if cue_out_sample < solo_start_sample:
                        raise ValueError(
                            f"Overlapping transitions on track '{tid}': cue_out_sample={cue_out_sample} "
                            f"< solo_start_sample={solo_start_sample}"
                        )
                    solo_end_sample = cue_out_sample
                    bpm_out = float(next_tr.target_bpm)
                else:
                    solo_end_sample = total_samples[tid]
                    native_bpm_out = native_bpm_in
                    bpm_out = native_bpm_out

                entry_tail_prev = timeline[-1].get("_next_entry_tail") if i > 0 else None
                if i < n_tracks - 1:
                    tr = plan.transitions[i]
                    tid_b = tr.track_b_id
                    bpm_b = eff_bpm_b[i]
                    target_bpm = float(tr.target_bpm)
                    rate_a = target_bpm / native_bpm_out
                    rate_b = target_bpm / bpm_b

                    b_win = _compute_track_b_entry_window(
                        tr, cue_in_b[i], rate_b, total_samples[tid_b], sr
                    )
                    overlap_out_n = int(b_win["overlap_out_n"])
                    swap_rel = int(b_win["swap_sample"])
                    is_at_swap = bool(b_win["is_at_swap"])
                    start_sample_b = int(b_win["start_sample_b"])
                    trans_in_b = int(b_win["trans_in_b"])
                    b_avail = int(b_win["b_avail"])
                    out_len_b = int(b_win["active_out_len_b"])

                    trans_in_a = max(64, int(round(overlap_out_n * rate_a)))
                    cue_out_sample = solo_end_sample

                    a_avail = max(0, total_samples[tid] - cue_out_sample)
                    sa_in_n = min(a_avail, trans_in_a)
                    out_len_a = (
                        overlap_out_n
                        if a_avail >= trans_in_a
                        else (int(round(a_avail / rate_a)) if a_avail > 0 else 0)
                    )
                else:
                    sa_in_n = 0
                    out_len_a = 0

                precomputed_sa_st, exit_overlap_tail, _ = _stream_solo_slice(
                    writer=writer,
                    paths=paths,
                    state=proj_state,
                    track_id=tid,
                    start_sample=solo_start_sample,
                    end_sample=solo_end_sample,
                    native_bpm=native_bpm_in,
                    bpm_in=bpm_in,
                    bpm_out=bpm_out,
                    chunk_samples=chunk_samples,
                    sr=sr,
                    settings=cfg,
                    native_bpm_out=native_bpm_out,
                    entry_overlap_tail=entry_tail_prev,
                    next_sa_in_samples=sa_in_n,
                    next_sa_out_frames=out_len_a,
                    on_segment=lambda s0, s1, o0, o1, _tid=tid, _is_last=(i == n_tracks - 1): _map_track_segment(
                        _tid, s0, s1, o0, o1, include_end=_is_last
                    ),
                )

                track_entry: dict[str, Any] = {
                    "index": i,
                    "track_id": tid,
                    "title": title,
                    "bpm": round(native_bpm_out, 4),
                    "entry_sec": round(entry_sec, 4),
                    "solo_start_sec": round(solo_start_sec, 4),
                    "end_sec": round(writer.current_sec, 4),
                }
                if i > 0:
                    track_entry["swap_sec"] = timeline[-1]["_next_swap_sec"]
                    track_entry["xf_start_sec"] = timeline[-1]["_next_xf_start_sec"]
                    track_entry["xf_end_sec"] = timeline[-1]["_next_xf_end_sec"]
                    track_entry["track_b_entry_mode"] = timeline[-1]["_next_entry_mode"]

                if i < n_tracks - 1:
                    exit_eq_power = False
                    if precomputed_sa_st is not None:
                        sa_st = precomputed_sa_st
                        exit_eq_power = False
                    elif abs(rate_a - 1.0) >= 1e-7:
                        margin_out = max(fade_n, int(round(0.05 * sr)))
                        if cue_out_sample > 0:
                            pre_out_a = min(int(round(cue_out_sample / rate_a)), margin_out)
                            pre_in_a = min(cue_out_sample, max(1, int(round(pre_out_a * rate_a))))
                            pre_out_a = max(1, int(round(pre_in_a / rate_a)))
                        else:
                            pre_in_a = 0
                            pre_out_a = 0
                        stems_a_ext = load_track_stems(
                            paths,
                            proj_state,
                            tid,
                            start_sample=cue_out_sample - pre_in_a,
                            num_samples=pre_in_a + sa_in_n,
                            sr=sr,
                        )
                        sa_st_ext, _ = stretch_stems_to_bpm(
                            stems_a_ext,
                            sr,
                            native_bpm_out,
                            target_bpm,
                            target_frames=pre_out_a + out_len_a,
                            fade_tail=False,
                            settings=cfg,
                        )
                        sa_st = {k: v[:, pre_out_a:].copy() for k, v in sa_st_ext.items()}
                        if solo_end_sample == solo_start_sample:
                            exit_overlap_tail = entry_tail_prev if i > 0 else None
                        else:
                            exit_overlap_tail = _mix_stems_dict(
                                load_track_stems(
                                    paths,
                                    proj_state,
                                    tid,
                                    start_sample=cue_out_sample,
                                    num_samples=min(fade_n, a_avail),
                                    sr=sr,
                                )
                            )
                        exit_eq_power = True
                    else:
                        stems_a = load_track_stems(
                            paths,
                            proj_state,
                            tid,
                            start_sample=cue_out_sample,
                            num_samples=sa_in_n,
                            sr=sr,
                        )
                        sa_st, _ = stretch_stems_to_bpm(
                            stems_a,
                            sr,
                            native_bpm_out,
                            target_bpm,
                            target_frames=out_len_a,
                            fade_tail=False,
                            settings=cfg,
                        )
                        if solo_end_sample == solo_start_sample and i > 0 and entry_tail_prev is not None:
                            exit_overlap_tail = entry_tail_prev
                            prev_t_bpm = float(plan.transitions[i - 1].target_bpm)
                            exit_eq_power = abs(prev_t_bpm / max(1e-6, target_bpm) - 1.0) >= 1e-7
                        else:
                            exit_overlap_tail = None
                            exit_eq_power = False

                    if i in prefetch_futs:
                        sb_st, next_entry_tail = prefetch_futs.pop(i).result()
                        next_p = i + prefetch_depth
                        if prefetch_pool is not None and next_p < n_transitions:
                            prefetch_futs[next_p] = prefetch_pool.submit(_prepare_track_b_stems, next_p)
                    else:
                        sb_st, next_entry_tail = _prepare_track_b_stems(i)

                    next_entry_sec = writer.current_sec
                    trans_res = render_transition(
                        sa_st,
                        sb_st,
                        tr,
                        sr=sr,
                        settings=cfg,
                        already_stretched=True,
                        project_root=paths.root,
                    )
                    trans_mixed = trans_res.mixed
                    if (
                        precomputed_sa_st is None
                        and abs(rate_a - 1.0) < 1e-7
                        and exit_overlap_tail is None
                        and solo_end_sample > solo_start_sample
                        and trans_mixed.shape[1] > 0
                    ):
                        sa_head = _mix_stems_dict(sa_st)[:, :fade_n]
                        if (
                            sa_head.shape[1] > 0
                            and float(np.max(np.abs(trans_mixed[:, 0] - sa_head[:, 0]))) > 1e-4
                        ):
                            exit_overlap_tail = sa_head
                            exit_eq_power = False
                    if exit_overlap_tail is not None:
                        trans_mixed = _blend_head_with_overlap(
                            trans_mixed, exit_overlap_tail, equal_power=exit_eq_power
                        )

                    # Register transition-index and overlap-track sampler events BEFORE writing/flushing
                    trans_start_out = writer.frames_written
                    trans_end_out = trans_start_out + trans_mixed.shape[1]
                    swap_out = trans_start_out + trans_res.swap_sample
                    if prepared_plan_samplers:
                        _map_track_segment(
                            tid,
                            cue_out_sample,
                            cue_out_sample + sa_in_n,
                            trans_start_out,
                            trans_end_out,
                            include_end=False,
                        )
                        _map_track_segment(
                            tid_b,
                            start_sample_b,
                            start_sample_b + min(b_avail, trans_in_b),
                            swap_out if is_at_swap else trans_start_out,
                            trans_end_out,
                            include_end=False,
                        )
                        beat_n_tr = max(16, int(round((60.0 / target_bpm) * sr)))
                        for ev_idx, ev, _ev_bpm, s_buf, trig_off in prepared_plan_samplers:
                            if ev_idx in resolved_plan_samplers:
                                continue
                            if ev.transition_index == i:
                                if ev.anchor == SamplerAnchor.TRANSITION_START:
                                    anc_out = trans_start_out
                                elif ev.anchor == SamplerAnchor.TRANSITION_END:
                                    anc_out = trans_end_out - 1
                                else:
                                    anc_out = swap_out
                                eff_off = _snap_beat_value(ev.beat_offset, ev.snap_subdivision)
                                t_out = anc_out + int(round(eff_off * beat_n_tr))
                                writer.add_overlay(t_out, s_buf, trig_off)
                                resolved_plan_samplers.add(ev_idx)

                    writer.write_segment(trans_mixed)
                    next_solo_sec = writer.current_sec
                    swap_sec_val = round(next_entry_sec + (trans_res.swap_sample / float(sr)), 4)
                    xf_start_sec_val = (
                        round(next_entry_sec + (trans_res.xf_start_sample / float(sr)), 4)
                        if trans_res.xf_start_sample is not None
                        else None
                    )
                    xf_end_sec_val = (
                        round(next_entry_sec + (trans_res.xf_end_sample / float(sr)), 4)
                        if trans_res.xf_end_sample is not None
                        else None
                    )
                    transitions_timeline.append(
                        {
                            "index": tr.index,
                            "track_a_id": tid,
                            "track_b_id": tid_b,
                            "start_sec": round(next_entry_sec, 4),
                            "swap_sec": swap_sec_val,
                            "end_sec": round(next_solo_sec, 4),
                            "xf_start_sec": xf_start_sec_val,
                            "xf_end_sec": xf_end_sec_val,
                            "track_b_entry_mode": tr.track_b_entry_mode.value,
                            "crossfader_curve": tr.crossfader_curve.value,
                            "crossfader_speed": tr.crossfader_speed.value,
                            "crossfader_beats": tr.crossfader_beats,
                            "resolved_crossfader_curve": trans_res.resolved_crossfader_curve,
                        }
                    )
                    # Track A remains audible up to the midpoint swap (or end of transition)
                    track_entry["end_sec"] = swap_sec_val
                    track_entry["_next_entry_sec"] = next_entry_sec
                    track_entry["_next_solo_sec"] = next_solo_sec
                    track_entry["_next_entry_tail"] = next_entry_tail
                    track_entry["_next_swap_sec"] = swap_sec_val
                    track_entry["_next_xf_start_sec"] = xf_start_sec_val
                    track_entry["_next_xf_end_sec"] = xf_end_sec_val
                    track_entry["_next_entry_mode"] = tr.track_b_entry_mode.value
                else:
                    track_entry["end_sec"] = round(writer.current_sec, 4)

                timeline.append(track_entry)

            if prefetch_pool is not None:
                prefetch_pool.shutdown(wait=True)
            writer.flush()
            # Apply clean 15ms outer fade-out on final mix if needed? Keep full mix intact;
            # compute total duration from written frames.
            total_frames = writer.frames_written

        os.replace(tmp_wav, out_wav)
    except Exception:
        if "prefetch_pool" in locals() and prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False, cancel_futures=True)
        tmp_wav.unlink(missing_ok=True)
        raise

    clean_timeline = [
        {k: v for k, v in item.items() if not k.startswith("_")} for item in timeline
    ]
    duration_sec = round(total_frames / float(sr), 4)
    timeline_payload = {
        "project_name": plan.project_name,
        "sample_rate": sr,
        "duration_sec": duration_sec,
        "wav_path": str(out_wav),
        "tracks": clean_timeline,
        "transitions": transitions_timeline,
    }
    atomic_write_json(timeline_path, timeline_payload)

    return FullMixResult(
        output_wav=out_wav,
        timeline_json=timeline_path,
        duration_sec=duration_sec,
        track_count=len(plan.track_order),
        timeline=clean_timeline,
    )
