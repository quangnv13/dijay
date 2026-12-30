"""Stage 5 Multi-Format Exporter (TPDF 16-bit WAV, 24-bit FLAC, MP3 320, CUE, Tracklist, -12 LUFS A/B)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf

from dijay import CHANNELS, SAMPLE_RATE, __version__
from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.master.pa_master import (
    _in_memory_max_frames,
    _step_lufs_drive,
    _true_peak_limit_with_tp,
    master_audio,
    master_wav_streaming,
    measure_lufs_2xn,
    resolve_mastering_profile,
    true_peak_limit,
)
from dijay.master.reference import (
    DEFAULT_REFERENCE_BLEND,
    MAX_REFERENCE_BLEND,
    MIN_REFERENCE_BLEND,
    apply_reference_mastering,
)
from dijay.master.stem_dsp import measure_true_peak_2xn_dbtp, validate_stereo_f32
from dijay.mixer.transitions import compute_swap_sample, compute_transition_grid
from dijay.models import (
    ExportManifest,
    MasteringProfile,
    MixPlan,
    ProjectState,
    TrackBEntryMode,
    atomic_write_json,
    atomic_write_text,
    load_project,
    save_project,
)


@dataclass(frozen=True)
class ExportTrackTiming:
    """Resolved track timing & metadata entry for CUE and tracklist generation."""

    track_id: str
    title: str
    start_sec: float
    performer: str = "dijay"
    bpm: float | None = None
    camelot: str | None = None


def _load_mix_plan(paths: ProjectPaths, state: ProjectState | None) -> MixPlan | None:
    candidates: list[Path] = []
    if state is not None and state.mix_plan_path:
        p = Path(state.mix_plan_path)
        candidates.append(p if p.is_absolute() else paths.root / p)
    candidates.append(paths.mix_plan_json)

    for path in candidates:
        if path.is_file():
            return MixPlan.model_validate_json(path.read_text(encoding="utf-8"))
    return None


def _load_cached_structure(paths: ProjectPaths, sha256: str | None) -> dict[str, Any] | None:
    if not sha256:
        return None
    p = paths.analysis_json_for(sha256, "structure")
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _load_cached_harmony(paths: ProjectPaths, sha256: str | None) -> dict[str, Any] | None:
    if not sha256:
        return None
    p = paths.analysis_json_for(sha256, "harmony")
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _bar_to_sec(
    bar_1based: int,
    structure: dict[str, Any] | None,
    fallback_bpm: float | None,
) -> float | None:
    idx = max(0, int(bar_1based) - 1)
    if structure is not None:
        downbeats = structure.get("downbeats") or []
        if idx < len(downbeats):
            return float(downbeats[idx])
        bpm_val = structure.get("bpm") or fallback_bpm
        if bpm_val and float(bpm_val) > 0.0:
            return float(idx) * (4.0 * 60.0 / float(bpm_val))
    if fallback_bpm and float(fallback_bpm) > 0.0:
        return float(idx) * (4.0 * 60.0 / float(fallback_bpm))
    return None


def _analytical_ramp_sec(
    n_in_samples: int,
    sr: int,
    source_bpm: float,
    bpm_start: float,
    bpm_end: float,
) -> float:
    """Analytical output duration of a linear BPM ramp matching `mixer/stretch.py`."""
    if n_in_samples <= 0 or source_bpm <= 0.0:
        return 0.0
    dur_in = float(n_in_samples) / float(sr)
    delta_bpm = float(bpm_end) - float(bpm_start)
    if abs(delta_bpm) < 1e-5:
        rate = float(bpm_start) / float(source_bpm)
        return dur_in / max(0.2, rate)
    return (dur_in * float(source_bpm) / delta_bpm) * math.log(float(bpm_end) / float(bpm_start))


def _solo_slice_duration_sec(
    start_sample: int,
    end_sample: int,
    native_bpm: float,
    bpm_in: float,
    bpm_out: float,
    *,
    sr: int = SAMPLE_RATE,
    chunk_samples: int = SAMPLE_RATE * 30,
) -> float:
    """Analytical output duration of M4's `_stream_solo_slice`."""
    total_in = max(0, int(end_sample) - int(start_sample))
    if total_in == 0:
        return 0.0
    ramp_bars_samples = int(round((4.0 * 4.0 * 60.0 / max(1.0, native_bpm)) * sr))
    need_in_ramp = abs(bpm_in - native_bpm) >= 0.05
    need_out_ramp = abs(bpm_out - native_bpm) >= 0.05

    if (need_in_ramp or need_out_ramp) and total_in <= 2 * ramp_bars_samples + chunk_samples // 4:
        return _analytical_ramp_sec(total_in, sr, native_bpm, bpm_in, bpm_out)

    cur = int(start_sample)
    dur = 0.0
    if need_in_ramp:
        in_len = min(ramp_bars_samples, total_in // 3)
        if in_len > 64:
            dur += _analytical_ramp_sec(in_len, sr, native_bpm, bpm_in, native_bpm)
            cur += in_len

    out_len = min(ramp_bars_samples, max(0, int(end_sample) - cur) // 2) if need_out_ramp else 0
    mid_end = int(end_sample) - out_len
    if mid_end > cur:
        dur += float(mid_end - cur) / float(sr)
    if out_len > 64 and mid_end < int(end_sample):
        dur += _analytical_ramp_sec(int(end_sample) - mid_end, sr, native_bpm, native_bpm, bpm_out)
    return dur


def resolve_track_timings(
    paths: ProjectPaths,
    state: ProjectState | None,
    mix_plan: MixPlan | None,
    total_duration_sec: float,
    track_timings: Sequence[ExportTrackTiming | Mapping[str, Any]] | None = None,
) -> list[ExportTrackTiming]:
    """
    Resolve track start timestamps deterministically using:
      1) explicit `track_timings`
      2) `exports/mix_timeline.json` (or `exports/mix_timings.json`) sidecar (written by M4 mixer)
      3) `MixPlan` + cached `structure.json` / `harmony.json` / `ProjectState`
      4) even spacing over `total_duration_sec`
    """
    max_start = max(0.0, float(total_duration_sec) - 0.05)

    def _normalize_entries(
        raw_items: Sequence[ExportTrackTiming | Mapping[str, Any]],
    ) -> list[ExportTrackTiming]:
        out: list[ExportTrackTiming] = []
        prev = 0.0
        for i, item in enumerate(raw_items):
            if isinstance(item, ExportTrackTiming):
                t = item
            else:
                tid = str(item.get("track_id", f"track_{i + 1:02d}"))
                rec = state.tracks.get(tid) if state is not None else None
                sha = (rec.analysis_sha256 or rec.meta.sha256) if rec is not None else None

                raw_start = item.get("start_sec")
                if raw_start is None:
                    raw_start = item.get("entry_sec", 0.0)

                title_val = item.get("title")
                if not title_val and rec is not None:
                    title_val = rec.meta.title
                if not title_val:
                    title_val = tid

                perf_val = item.get("performer")
                if not perf_val and rec is not None and rec.meta.uploader:
                    perf_val = rec.meta.uploader
                if not perf_val:
                    perf_val = "dijay"

                bpm_val: float | None = float(item["bpm"]) if item.get("bpm") is not None else None
                if bpm_val is None:
                    struct = _load_cached_structure(paths, sha)
                    if struct and struct.get("bpm"):
                        bpm_val = float(struct["bpm"])

                camelot_val: str | None = str(item["camelot"]) if item.get("camelot") else None
                if camelot_val is None:
                    harm = _load_cached_harmony(paths, sha)
                    if harm and harm.get("camelot"):
                        camelot_val = str(harm["camelot"])

                t = ExportTrackTiming(
                    track_id=tid,
                    title=str(title_val),
                    start_sec=float(raw_start),
                    performer=str(perf_val),
                    bpm=bpm_val,
                    camelot=camelot_val,
                )
            clamped = min(max(float(t.start_sec), prev if i > 0 else 0.0), max_start)
            prev = clamped
            out.append(
                ExportTrackTiming(
                    track_id=t.track_id,
                    title=t.title,
                    start_sec=clamped,
                    performer=t.performer,
                    bpm=t.bpm,
                    camelot=t.camelot,
                )
            )
        return out

    # Priority 1: explicit track_timings
    if track_timings:
        return _normalize_entries(track_timings)

    # Priority 2: M4 mix_timeline.json (or legacy mix_timings.json) sidecar
    for sidecar_name in ("mix_timeline.json", "mix_timings.json"):
        sidecar = paths.exports_dir / sidecar_name
        if sidecar.is_file():
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            items = payload.get("tracks", payload) if isinstance(payload, dict) else payload
            if isinstance(items, list) and items:
                return _normalize_entries(items)

    # Priority 3: MixPlan + ProjectState + cached analysis (modeling M4 _stream_solo_slice)
    if mix_plan is not None and mix_plan.track_order:
        sr = SAMPLE_RATE
        order = list(mix_plan.track_order)
        trans_by_pair: dict[tuple[str, str], Any] = {
            (tr.track_a_id, tr.track_b_id): tr for tr in mix_plan.transitions
        }
        entry_sec = 0.0
        solo_start_sec = 0.0
        solo_start_sample = 0
        bpm_in: float | None = None
        resolved: list[ExportTrackTiming] = []

        for idx, tid in enumerate(order):
            rec = state.tracks.get(tid) if state is not None else None
            sha = rec.analysis_sha256 or rec.meta.sha256 if rec is not None else None
            struct = _load_cached_structure(paths, sha)
            harm = _load_cached_harmony(paths, sha)

            title = rec.meta.title if rec is not None else tid
            performer = (rec.meta.uploader or "dijay") if rec is not None else "dijay"
            bpm_val: float | None = None
            if struct and struct.get("bpm"):
                bpm_val = float(struct["bpm"])
            elif idx < len(mix_plan.transitions):
                bpm_val = float(mix_plan.transitions[idx].target_bpm)
            elif idx > 0 and idx - 1 < len(mix_plan.transitions):
                bpm_val = float(mix_plan.transitions[idx - 1].target_bpm)

            native_bpm = bpm_val if (bpm_val is not None and bpm_val > 0.0) else 136.0
            if bpm_in is None:
                bpm_in = native_bpm

            camelot_val = str(harm["camelot"]) if harm and harm.get("camelot") else None

            resolved.append(
                ExportTrackTiming(
                    track_id=tid,
                    title=title,
                    start_sec=min(entry_sec, max_start),
                    performer=performer,
                    bpm=bpm_val,
                    camelot=camelot_val,
                )
            )

            if idx + 1 < len(order):
                next_tid = order[idx + 1]
                tr = trans_by_pair.get((tid, next_tid))
                if tr is None and idx < len(mix_plan.transitions):
                    tr = mix_plan.transitions[idx]

                next_entry_sec = solo_start_sec
                next_solo_sec = solo_start_sec
                next_solo_start_sample = 0
                next_bpm_in = native_bpm

                if tr is not None:
                    target_bpm = float(tr.target_bpm)
                    overlap_out_n, _, _, downbeat_samples = compute_transition_grid(
                        target_bpm, int(tr.transition_bars), sr=sr
                    )
                    trans_dur_out = overlap_out_n / float(sr)
                    swap_sample = compute_swap_sample(overlap_out_n, downbeat_samples)

                    cue_out_sec = _bar_to_sec(tr.cue_out_bar, struct, native_bpm)
                    if cue_out_sec is not None:
                        cue_out_sample = int(round(cue_out_sec * sr))
                        solo_end_sample = max(solo_start_sample, cue_out_sample)
                        solo_dur_sec = _solo_slice_duration_sec(
                            solo_start_sample,
                            solo_end_sample,
                            native_bpm,
                            bpm_in,
                            target_bpm,
                            sr=sr,
                        )
                    elif rec is not None and rec.audit and rec.audit.duration_sec > 0.0:
                        est_end = max(
                            solo_start_sample,
                            int(round((rec.audit.duration_sec - trans_dur_out) * sr)),
                        )
                        solo_dur_sec = _solo_slice_duration_sec(
                            solo_start_sample,
                            est_end,
                            native_bpm,
                            bpm_in,
                            target_bpm,
                            sr=sr,
                        )
                    else:
                        solo_dur_sec = max(1.0, float(total_duration_sec) / float(len(order)))

                    next_entry_sec = solo_start_sec + solo_dur_sec
                    next_solo_sec = next_entry_sec + trans_dur_out

                    next_rec = state.tracks.get(next_tid) if state is not None else None
                    next_sha = (
                        next_rec.analysis_sha256 or next_rec.meta.sha256
                        if next_rec is not None
                        else None
                    )
                    next_struct = _load_cached_structure(paths, next_sha)
                    next_native_bpm = (
                        float(next_struct["bpm"])
                        if next_struct and next_struct.get("bpm")
                        else target_bpm
                    )
                    ci = _bar_to_sec(tr.cue_in_bar, next_struct, next_native_bpm)
                    cue_in_sample_b = int(round((ci if ci is not None else 0.0) * sr))
                    rate_b = target_bpm / max(1.0, next_native_bpm)
                    entry_mode = getattr(
                        tr, "track_b_entry_mode", TrackBEntryMode.AT_TRANSITION_START
                    )
                    is_at_swap = entry_mode != TrackBEntryMode.AT_TRANSITION_START
                    start_sample_b = (
                        0
                        if entry_mode == TrackBEntryMode.START_ZERO_AT_SWAP
                        else cue_in_sample_b
                    )
                    active_b_out_n = (overlap_out_n - swap_sample) if is_at_swap else overlap_out_n
                    trans_in_samples_b = max(
                        16 if is_at_swap else 64, int(round(active_b_out_n * rate_b))
                    )
                    next_solo_start_sample = start_sample_b + trans_in_samples_b
                    if next_rec is not None and next_rec.audit and next_rec.audit.duration_sec > 0.0:
                        next_total_samples = int(round(next_rec.audit.duration_sec * sr))
                        next_solo_start_sample = min(next_total_samples, next_solo_start_sample)
                    next_bpm_in = target_bpm
                else:
                    step_sec = max(1.0, float(total_duration_sec) / float(len(order)))
                    next_entry_sec = solo_start_sec + step_sec
                    next_solo_sec = next_entry_sec

                entry_sec = min(max_start, max(entry_sec + 0.05, next_entry_sec))
                solo_start_sec = min(max_start, max(entry_sec, next_solo_sec))
                solo_start_sample = next_solo_start_sample
                bpm_in = next_bpm_in

        # If derived timings pushed everything to the ceiling due to mismatched synthetic track lengths,
        # normalize proportionally when any two tracks got clamped to the same max_start.
        if len(resolved) > 1 and max_start > 1.0:
            starts = [t.start_sec for t in resolved]
            if starts[-1] >= max_start - 1e-3 and starts[-2] >= max_start - 1e-3:
                span = float(total_duration_sec) / float(len(resolved))
                resolved = [
                    ExportTrackTiming(
                        track_id=t.track_id,
                        title=t.title,
                        start_sec=min(max_start, i * span),
                        performer=t.performer,
                        bpm=t.bpm,
                        camelot=t.camelot,
                    )
                    for i, t in enumerate(resolved)
                ]
        return resolved

    # Priority 4: active tracks from ProjectState or single-entry fallback
    if state is not None and state.tracks:
        active = [rec for rec in state.tracks.values() if not rec.excluded]
        if active:
            step = float(total_duration_sec) / float(len(active)) if total_duration_sec > 0 else 0.0
            out: list[ExportTrackTiming] = []
            for i, rec in enumerate(active):
                sha = rec.analysis_sha256 or rec.meta.sha256
                struct = _load_cached_structure(paths, sha)
                harm = _load_cached_harmony(paths, sha)
                out.append(
                    ExportTrackTiming(
                        track_id=rec.track_id,
                        title=rec.meta.title,
                        start_sec=min(max_start, i * step),
                        performer=rec.meta.uploader or "dijay",
                        bpm=float(struct["bpm"]) if struct and struct.get("bpm") else None,
                        camelot=str(harm["camelot"]) if harm and harm.get("camelot") else None,
                    )
                )
            return out

    return [
        ExportTrackTiming(
            track_id="set_01",
            title=paths.root.name,
            start_sec=0.0,
            performer="dijay",
        )
    ]


def write_wav_pcm16_tpdf(
    path: Path,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    seed: int = 0,
    chunk_frames: int = SAMPLE_RATE * 30,
) -> Path:
    """Atomically write `(2, N)` `float32` audio as 16-bit PCM WAV using chunked `float64` TPDF dither."""
    buf = validate_stereo_f32(audio, name="audio")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)

    rng = np.random.default_rng(seed)
    n_samples = buf.shape[1]
    try:
        with sf.SoundFile(
            str(tmp_path),
            mode="w",
            samplerate=int(sample_rate),
            channels=CHANNELS,
            subtype="PCM_16",
            format="WAV",
        ) as fh:
            for start in range(0, n_samples, chunk_frames):
                end = min(n_samples, start + chunk_frames)
                block = buf[:, start:end].T.astype(np.float64)
                tpdf = rng.random(block.shape) - rng.random(block.shape)
                quant = np.clip(np.rint(block * 32768.0 + tpdf), -32768, 32767).astype(np.int16)
                fh.write(quant)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def write_flac_pcm24(
    path: Path,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    metadata: Mapping[str, str] | None = None,
    chunk_frames: int = SAMPLE_RATE * 30,
) -> Path:
    """Atomically write `(2, N)` `float32` audio as 24-bit FLAC with optional Vorbis metadata."""
    buf = validate_stereo_f32(audio, name="audio")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}_", suffix=".flac")
    os.close(fd)
    tmp_path = Path(tmp_name)

    n_samples = buf.shape[1]
    try:
        with sf.SoundFile(
            str(tmp_path),
            mode="w",
            samplerate=int(sample_rate),
            channels=CHANNELS,
            subtype="PCM_24",
            format="FLAC",
        ) as fh:
            if metadata:
                for key, val in metadata.items():
                    if hasattr(fh, key) and val:
                        setattr(fh, key, str(val))
            for start in range(0, n_samples, chunk_frames):
                end = min(n_samples, start + chunk_frames)
                fh.write(buf[:, start:end].T.astype(np.float32, copy=False))
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def write_mp3_320(
    src_lossless_path: Path,
    dst_mp3_path: Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically encode a 320 kbps CBR MP3 with ID3v2 tags from a lossless source file."""
    dst_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst_mp3_path.parent), prefix=f".{dst_mp3_path.stem}_", suffix=".mp3")
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_lossless_path),
        "-vn",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        "-id3v2_version",
        "3",
    ]
    if metadata:
        for key, val in metadata.items():
            if val:
                cmd.extend(["-metadata", f"{key}={val}"])
    cmd.append(str(tmp_path))

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        os.replace(tmp_path, dst_mp3_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_mp3_path


def format_cue_timestamp(seconds: float) -> str:
    """Format seconds as `MM:SS:FF` (75 frames/sec) CUE INDEX timestamp."""
    total_frames = int(round(max(0.0, float(seconds)) * 75.0))
    mins = total_frames // (75 * 60)
    secs = (total_frames // 75) % 60
    frames = total_frames % 75
    return f"{mins:02d}:{secs:02d}:{frames:02d}"


def _sanitize_cue_text(text: str) -> str:
    return text.replace('"', "'").replace("\r", " ").replace("\n", " ").strip()


def build_cue_sheet(
    wav_filename: str,
    set_title: str,
    tracks: Sequence[ExportTrackTiming],
    *,
    comment: str = "",
) -> str:
    """Build a valid CD-Audio CUE sheet string with 75fps `MM:SS:FF` indices."""
    lines: list[str] = []
    if comment:
        lines.append(f'REM COMMENT "{_sanitize_cue_text(comment)}"')
    lines.append('PERFORMER "dijay"')
    lines.append(f'TITLE "{_sanitize_cue_text(set_title)}"')
    lines.append(f'FILE "{_sanitize_cue_text(wav_filename)}" WAVE')

    prev_frames = -1
    for idx, trk in enumerate(tracks, start=1):
        raw_frames = int(round(max(0.0, float(trk.start_sec)) * 75.0))
        if idx == 1:
            frames = 0 if raw_frames == 0 else raw_frames
        else:
            frames = max(raw_frames, prev_frames + 1)
        prev_frames = frames
        ts = format_cue_timestamp(frames / 75.0)
        lines.append(f"  TRACK {idx:02d} AUDIO")
        lines.append(f'    TITLE "{_sanitize_cue_text(trk.title)}"')
        lines.append(f'    PERFORMER "{_sanitize_cue_text(trk.performer)}"')
        lines.append(f"    INDEX 01 {ts}")

    return "\n".join(lines) + "\n"


def format_tracklist_timestamp(seconds: float, *, use_hours: bool = False) -> str:
    """Format seconds as `MM:SS` or `H:MM:SS` for tracklist text."""
    total_sec = int(round(max(0.0, float(seconds))))
    hours = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if use_hours or hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def build_tracklist_text(
    tracks: Sequence[ExportTrackTiming],
    *,
    total_duration_sec: float = 0.0,
) -> str:
    """Build clean line-per-track timestamps compatible with YouTube/Mixcloud & parser regex."""
    use_hours = total_duration_sec >= 3600.0 or any(t.start_sec >= 3600.0 for t in tracks)
    lines: list[str] = []
    for trk in tracks:
        ts = format_tracklist_timestamp(trk.start_sec, use_hours=use_hours)
        meta_bits: list[str] = []
        if trk.bpm is not None and trk.bpm > 0.0:
            meta_bits.append(f"{trk.bpm:.1f} BPM")
        if trk.camelot:
            meta_bits.append(trk.camelot)
        suffix = f" ({' | '.join(meta_bits)})" if meta_bits else ""
        clean_title = trk.title.replace("\r", " ").replace("\n", " ").strip()
        lines.append(f"{ts} - {clean_title}{suffix}")
    return "\n".join(lines) + "\n"


def _match_lufs_without_clipping(
    clip: np.ndarray,
    sr: int,
    target_lufs: float,
    ceiling_dbtp: float,
) -> np.ndarray:
    """Match a `(2, M)` clip to `target_lufs` without exceeding `ceiling_dbtp`."""
    cur_lufs = measure_lufs_2xn(clip, sr)
    if cur_lufs <= -69.5:
        return clip.copy()

    drive_db = float(np.clip(target_lufs - cur_lufs, -36.0, 55.0))
    prev_drive: float | None = None
    prev_lufs: float | None = None
    lo_drive: float | None = None
    hi_drive: float | None = None

    best_candidate: np.ndarray | None = None
    best_err = float("inf")

    for _ in range(8):
        candidate, post_tp = _true_peak_limit_with_tp(
            clip,
            sr=sr,
            ceiling_dbtp=ceiling_dbtp,
            gain_db=drive_db,
        )
        post_lufs = measure_lufs_2xn(candidate, sr)
        abs_err = abs(post_lufs - target_lufs)

        if best_candidate is None or (post_tp <= ceiling_dbtp and abs_err < best_err):
            best_candidate = candidate
            best_err = abs_err

        if abs_err <= 0.12 and post_tp <= ceiling_dbtp:
            break
        err = target_lufs - post_lufs
        if abs(err) < 0.02 and post_tp <= ceiling_dbtp:
            break

        next_drive, lo_drive, hi_drive = _step_lufs_drive(
            drive_db=drive_db,
            post_lufs=post_lufs,
            target_lufs=target_lufs,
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
    return best_candidate


def _write_wav_pcm24_atomic(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    buf = validate_stereo_f32(audio, name="ab_audio")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), buf.T, int(sample_rate), subtype="PCM_24", format="WAV")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def export_ab_comparison(
    pre_master: np.ndarray,
    post_master: np.ndarray,
    pre_path: Path,
    post_path: Path,
    sample_rate: int = SAMPLE_RATE,
    *,
    target_lufs: float = -12.0,
    sample_sec: float = 20.0,
    ceiling_dbtp: float = -1.0,
) -> tuple[Path, Path]:
    """
    Extract an identical high-energy window (<= `sample_sec`) from `pre_master` and
    `post_master`, loudness-match both to `target_lufs` (-12.0 LUFS) without clipping,
    and export as 24-bit WAVs.
    """
    pre_buf = validate_stereo_f32(pre_master, name="pre_master")
    post_buf = validate_stereo_f32(post_master, name="post_master")
    n_samples = min(pre_buf.shape[1], post_buf.shape[1])
    if n_samples == 0:
        raise ValueError("Cannot export A/B comparison for empty audio buffer")

    win = min(n_samples, max(1, int(round(float(sample_sec) * float(sample_rate)))))
    if n_samples <= win:
        start = 0
    else:
        hop = max(1, int(sample_rate))
        n_blocks = n_samples // hop
        win_blocks = max(1, int(round(float(win) / float(hop))))
        if n_blocks >= win_blocks and win == win_blocks * hop:
            pre_blk = pre_buf[:, : n_blocks * hop].reshape(CHANNELS, n_blocks, hop)
            post_blk = post_buf[:, : n_blocks * hop].reshape(CHANNELS, n_blocks, hop)
            comb = (
                np.mean(pre_blk.astype(np.float64) ** 2, axis=(0, 2))
                + np.mean(post_blk.astype(np.float64) ** 2, axis=(0, 2))
            )
            csum = np.concatenate([[0.0], np.cumsum(comb)])
            win_sums = csum[win_blocks:] - csum[:-win_blocks]
            best_idx = int(np.argmax(win_sums))
            start = min(n_samples - win, best_idx * hop)
        else:
            best_energy = -1.0
            start = max(0, (n_samples - win) // 2)
            for cand in range(0, n_samples - win + 1, hop):
                seg_pre = pre_buf[:, cand : cand + win].astype(np.float64)
                seg_post = post_buf[:, cand : cand + win].astype(np.float64)
                energy = float(np.mean(seg_pre * seg_pre) + np.mean(seg_post * seg_post))
                if energy > best_energy:
                    best_energy = energy
                    start = cand

    pre_slice = pre_buf[:, start : start + win]
    post_slice = post_buf[:, start : start + win]

    pre_matched = _match_lufs_without_clipping(pre_slice, sample_rate, target_lufs, ceiling_dbtp)
    post_matched = _match_lufs_without_clipping(post_slice, sample_rate, target_lufs, ceiling_dbtp)

    _write_wav_pcm24_atomic(pre_path, pre_matched, sample_rate)
    _write_wav_pcm24_atomic(post_path, post_matched, sample_rate)
    return pre_path, post_path


def _stream_wav_pcm16_tpdf_from_wav(
    src_wav: Path,
    dst_path: Path,
    sample_rate: int = SAMPLE_RATE,
    *,
    seed: int = 0,
    chunk_frames: int = SAMPLE_RATE * 30,
) -> Path:
    """Stream-convert a float32 WAV on disk to 16-bit PCM WAV using chunked TPDF dither."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst_path.parent), prefix=f".{dst_path.stem}_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    rng = np.random.default_rng(seed)

    try:
        with (
            sf.SoundFile(str(src_wav), mode="r") as rfh,
            sf.SoundFile(
                str(tmp_path),
                mode="w",
                samplerate=int(sample_rate),
                channels=CHANNELS,
                subtype="PCM_16",
                format="WAV",
            ) as wfh,
        ):
            while True:
                blk = rfh.read(chunk_frames, dtype="float32", always_2d=True)
                if blk.size == 0:
                    break
                if blk.shape[1] == 1:
                    blk = np.hstack([blk, blk])
                elif blk.shape[1] > CHANNELS:
                    blk = blk[:, :CHANNELS]
                block = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
                tpdf = rng.random(block.shape) - rng.random(block.shape)
                quant = np.clip(np.rint(block * 32768.0 + tpdf), -32768, 32767).astype(np.int16)
                wfh.write(quant)
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def _stream_flac_pcm24_from_wav(
    src_wav: Path,
    dst_path: Path,
    sample_rate: int = SAMPLE_RATE,
    *,
    metadata: Mapping[str, str] | None = None,
    chunk_frames: int = SAMPLE_RATE * 30,
) -> Path:
    """Stream-convert a float32 WAV on disk to 24-bit FLAC with optional Vorbis metadata."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst_path.parent), prefix=f".{dst_path.stem}_", suffix=".flac")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with (
            sf.SoundFile(str(src_wav), mode="r") as rfh,
            sf.SoundFile(
                str(tmp_path),
                mode="w",
                samplerate=int(sample_rate),
                channels=CHANNELS,
                subtype="PCM_24",
                format="FLAC",
            ) as wfh,
        ):
            if metadata:
                for key, val in metadata.items():
                    if hasattr(wfh, key) and val:
                        setattr(wfh, key, str(val))
            while True:
                blk = rfh.read(chunk_frames, dtype="float32", always_2d=True)
                if blk.size == 0:
                    break
                if blk.shape[1] == 1:
                    blk = np.hstack([blk, blk])
                elif blk.shape[1] > CHANNELS:
                    blk = blk[:, :CHANNELS]
                wfh.write(np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False))
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def _read_wav_slice_2xn(wav_path: Path, start_frame: int, num_frames: int) -> np.ndarray:
    with sf.SoundFile(str(wav_path), mode="r") as fh:
        fh.seek(max(0, int(start_frame)))
        blk = fh.read(max(0, int(num_frames)), dtype="float32", always_2d=True)
    arr = blk.T
    if arr.shape[0] == 1:
        arr = np.vstack([arr, arr])
    elif arr.shape[0] > CHANNELS:
        arr = arr[:CHANNELS, :]
    return validate_stereo_f32(arr, name="wav_slice")


def _export_ab_comparison_streaming(
    pre_wav: Path,
    post_wav: Path,
    pre_path: Path,
    post_path: Path,
    sample_rate: int = SAMPLE_RATE,
    *,
    target_lufs: float = -12.0,
    sample_sec: float = 20.0,
    ceiling_dbtp: float = -1.0,
) -> tuple[Path, Path]:
    """Bounded-RAM A/B window selection and matching via 1s RMS block scan + seek/read."""
    info_pre = sf.info(str(pre_wav))
    info_post = sf.info(str(post_wav))
    n_samples = min(int(info_pre.frames), int(info_post.frames))
    if n_samples == 0:
        raise ValueError("Cannot export A/B comparison for empty audio file")

    win = min(n_samples, max(1, int(round(float(sample_sec) * float(sample_rate)))))
    if n_samples <= win:
        start = 0
    else:
        hop = max(1, int(sample_rate))
        pre_energies: list[float] = []
        post_energies: list[float] = []
        with (
            sf.SoundFile(str(pre_wav), mode="r") as fh_pre,
            sf.SoundFile(str(post_wav), mode="r") as fh_post,
        ):
            while True:
                b_pre = fh_pre.read(hop, dtype="float32", always_2d=True)
                b_post = fh_post.read(hop, dtype="float32", always_2d=True)
                if b_pre.size == 0 or b_post.size == 0:
                    break
                n_b = min(b_pre.shape[0], b_post.shape[0])
                e_pre = float(np.mean(b_pre[:n_b].astype(np.float64) ** 2))
                e_post = float(np.mean(b_post[:n_b].astype(np.float64) ** 2))
                pre_energies.append(e_pre)
                post_energies.append(e_post)

        win_blocks = max(1, int(round(float(win) / float(hop))))
        start = max(0, (n_samples - win) // 2)
        if len(pre_energies) >= win_blocks:
            comb = np.array(pre_energies, dtype=np.float64) + np.array(post_energies, dtype=np.float64)
            csum = np.concatenate([[0.0], np.cumsum(comb)])
            win_sums = csum[win_blocks:] - csum[:-win_blocks]
            best_idx = int(np.argmax(win_sums))
            start = min(n_samples - win, best_idx * hop)

    pre_slice = _read_wav_slice_2xn(pre_wav, start, win)
    post_slice = _read_wav_slice_2xn(post_wav, start, win)

    pre_matched = _match_lufs_without_clipping(pre_slice, sample_rate, target_lufs, ceiling_dbtp)
    post_matched = _match_lufs_without_clipping(post_slice, sample_rate, target_lufs, ceiling_dbtp)

    _write_wav_pcm24_atomic(pre_path, pre_matched, sample_rate)
    _write_wav_pcm24_atomic(post_path, post_matched, sample_rate)
    return pre_path, post_path


def master_and_export(
    project: str,
    profile: MasteringProfile | str | None = None,
    reference: Path | str | None = None,
    mp3: bool = False,
    ab: bool = True,
    *,
    blend: float | None = None,
    mix_wav_path: Path | None = None,
    settings: DijaySettings | None = None,
    track_timings: Sequence[ExportTrackTiming | Mapping[str, Any]] | None = None,
) -> ExportManifest:
    """Master a project's unmastered float32 mix and export WAV/FLAC/CUE/tracklist/(MP3/AB)."""
    cfg = settings or get_settings()
    paths = cfg.get_project_paths(project)
    paths.exports_dir.mkdir(parents=True, exist_ok=True)

    state: ProjectState | None = (
        load_project(paths.project_json) if paths.project_json.is_file() else None
    )
    mix_plan = _load_mix_plan(paths, state)

    resolved_profile: MasteringProfile | str
    if profile is None:
        resolved_profile = (
            mix_plan.mastering_profile if mix_plan is not None else MasteringProfile.PA_CLUB
        )
    else:
        resolved_profile = profile
    prof_enum, prof_spec = resolve_mastering_profile(resolved_profile, settings=cfg)

    eff_blend = DEFAULT_REFERENCE_BLEND if blend is None else float(blend)
    if blend is not None and not (MIN_REFERENCE_BLEND <= eff_blend <= MAX_REFERENCE_BLEND):
        raise ValueError(
            f"blend must be in [{MIN_REFERENCE_BLEND}, {MAX_REFERENCE_BLEND}], got {eff_blend}"
        )

    in_wav = Path(mix_wav_path) if mix_wav_path is not None else (paths.exports_dir / "mix_unmastered_f32.wav")
    if not in_wav.is_file():
        raise FileNotFoundError(f"Unmastered mix WAV not found: {in_wav}")

    info = sf.info(str(in_wav))
    sr = int(info.samplerate)
    n_frames = int(info.frames)
    if sr != cfg.sample_rate:
        raise ValueError(f"Expected {cfg.sample_rate} Hz mix WAV, got {sr} Hz ({in_wav})")

    ref_candidate: Path | None = None
    if reference is not None:
        ref_candidate = Path(reference)
    elif mix_plan is not None and mix_plan.reference_track_path:
        p_ref = Path(mix_plan.reference_track_path)
        ref_candidate = p_ref if p_ref.is_absolute() else (paths.root / p_ref)

    pa_wav_path = paths.exports_dir / "set_final_pa.wav"
    archive_flac_path = paths.exports_dir / "set_final_archive.flac"
    cue_path = paths.exports_dir / "set_final.cue"
    tracklist_path = paths.exports_dir / "tracklist.txt"

    use_streaming = ref_candidate is None and n_frames > _in_memory_max_frames(sr)

    ab_pre_str: str | None = None
    ab_post_str: str | None = None
    mp3_path_str: str | None = None

    if use_streaming:
        fd, tmp_master_name = tempfile.mkstemp(
            dir=str(paths.exports_dir), prefix=".mastered_tmp_", suffix=".wav"
        )
        os.close(fd)
        mastered_tmp_wav = Path(tmp_master_name)
        try:
            s_metrics = master_wav_streaming(
                in_wav=in_wav,
                out_wav=mastered_tmp_wav,
                profile_spec=prof_spec,
                settings=cfg,
            )
            final_lufs = s_metrics.post_lufs
            final_tp = s_metrics.post_true_peak_dbtp
            total_duration_sec = float(n_frames) / float(sr)

            tags = {
                "title": f"{project} ({prof_enum.value})",
                "artist": "dijay",
                "album": project,
                "comment": f"profile={prof_enum.value}; lufs={final_lufs:.2f}; dbtp={final_tp:.2f}",
                "software": f"dijay {__version__}",
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }

            with ThreadPoolExecutor(max_workers=3) as pool:
                f_wav = pool.submit(
                    _stream_wav_pcm16_tpdf_from_wav, mastered_tmp_wav, pa_wav_path, sample_rate=sr
                )
                f_flac = pool.submit(
                    _stream_flac_pcm24_from_wav,
                    mastered_tmp_wav,
                    archive_flac_path,
                    sample_rate=sr,
                    metadata=tags,
                )
                f_ab = None
                if ab:
                    ab_pre_path = paths.exports_dir / "ab_pre_master_12lufs.wav"
                    ab_post_path = paths.exports_dir / "ab_post_master_12lufs.wav"
                    f_ab = pool.submit(
                        _export_ab_comparison_streaming,
                        pre_wav=in_wav,
                        post_wav=mastered_tmp_wav,
                        pre_path=ab_pre_path,
                        post_path=ab_post_path,
                        sample_rate=sr,
                        target_lufs=cfg.ab_compare_lufs,
                        sample_sec=cfg.ab_sample_sec,
                        ceiling_dbtp=prof_spec.true_peak_dbtp,
                    )
                f_wav.result()
                f_flac.result()
                if f_ab is not None:
                    f_ab.result()
                    ab_pre_str = str(ab_pre_path)
                    ab_post_str = str(ab_post_path)

            if mp3:
                mp3_path = paths.exports_dir / "set_final.mp3"
                write_mp3_320(archive_flac_path, mp3_path, metadata=tags)
                mp3_path_str = str(mp3_path)
        finally:
            mastered_tmp_wav.unlink(missing_ok=True)
    else:
        raw_nx2, _ = sf.read(str(in_wav), dtype="float32", always_2d=True)
        pre_master = raw_nx2.T
        if pre_master.shape[0] == 1:
            pre_master = np.vstack([pre_master, pre_master])
        elif pre_master.shape[0] > CHANNELS:
            pre_master = pre_master[:CHANNELS, :]
        pre_master = validate_stereo_f32(pre_master, name="mix_unmastered")

        if ref_candidate is not None:
            working = apply_reference_mastering(
                pre_master,
                ref_candidate,
                sample_rate=sr,
                blend=eff_blend,
                max_true_peak_dbtp=prof_spec.true_peak_dbtp,
            )
        else:
            working = pre_master

        mastered, m_metrics = master_audio(
            working,
            sr=sr,
            profile_spec=prof_spec,
            settings=cfg,
            return_metrics=True,
        )
        final_lufs = m_metrics.post_lufs
        final_tp = m_metrics.post_true_peak_dbtp
        total_duration_sec = float(mastered.shape[1]) / float(sr)

        tags = {
            "title": f"{project} ({prof_enum.value})",
            "artist": "dijay",
            "album": project,
            "comment": f"profile={prof_enum.value}; lufs={final_lufs:.2f}; dbtp={final_tp:.2f}",
            "software": f"dijay {__version__}",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_wav = pool.submit(write_wav_pcm16_tpdf, pa_wav_path, mastered, sample_rate=sr)
            f_flac = pool.submit(
                write_flac_pcm24, archive_flac_path, mastered, sample_rate=sr, metadata=tags
            )
            f_ab = None
            if ab:
                ab_pre_path = paths.exports_dir / "ab_pre_master_12lufs.wav"
                ab_post_path = paths.exports_dir / "ab_post_master_12lufs.wav"
                f_ab = pool.submit(
                    export_ab_comparison,
                    pre_master=pre_master,
                    post_master=mastered,
                    pre_path=ab_pre_path,
                    post_path=ab_post_path,
                    sample_rate=sr,
                    target_lufs=cfg.ab_compare_lufs,
                    sample_sec=cfg.ab_sample_sec,
                    ceiling_dbtp=prof_spec.true_peak_dbtp,
                )
            f_wav.result()
            f_flac.result()
            if f_ab is not None:
                f_ab.result()
                ab_pre_str = str(ab_pre_path)
                ab_post_str = str(ab_post_path)

        if mp3:
            mp3_path = paths.exports_dir / "set_final.mp3"
            write_mp3_320(archive_flac_path, mp3_path, metadata=tags)
            mp3_path_str = str(mp3_path)

    resolved_timings = resolve_track_timings(
        paths=paths,
        state=state,
        mix_plan=mix_plan,
        total_duration_sec=total_duration_sec,
        track_timings=track_timings,
    )
    cue_text = build_cue_sheet(
        wav_filename=pa_wav_path.name,
        set_title=project,
        tracks=resolved_timings,
        comment=f"dijay {prof_enum.value} ({final_lufs:.2f} LUFS, {final_tp:.2f} dBTP)",
    )
    atomic_write_text(cue_path, cue_text)

    tracklist_text = build_tracklist_text(
        resolved_timings,
        total_duration_sec=total_duration_sec,
    )
    atomic_write_text(tracklist_path, tracklist_text)

    manifest = ExportManifest(
        project_name=project,
        profile=prof_enum,
        integrated_lufs=final_lufs,
        true_peak_dbtp=final_tp,
        pa_wav_path=str(pa_wav_path),
        archive_flac_path=str(archive_flac_path),
        mp3_320_path=mp3_path_str,
        cue_path=str(cue_path),
        tracklist_path=str(tracklist_path),
        ab_pre_master_path=ab_pre_str,
        ab_post_master_path=ab_post_str,
    )
    atomic_write_json(paths.exports_dir / "export_manifest.json", manifest)

    if state is not None:
        state.last_export = manifest
        save_project(paths.project_json, state)

    return manifest
