"""Stage 3 Track Musical Dossier & Project Analysis Orchestrator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dijay.analysis.harmony import analyze_track_harmony
from dijay.analysis.structure import compute_bar_energies, normalize_club_bpm
from dijay.analysis.vocal_map import analyze_vocal_map
from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.models import (
    BarEnergyInfo,
    CueCandidate,
    SegmentInfo,
    SourceTier,
    TrackDossier,
    TrackRecord,
    TrackStatus,
    WordTimestamp,
    atomic_write_json,
    load_project,
    save_project,
)


def _read_stereo_2xn(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data.T, dtype=np.float32), int(sr)


def _estimate_local_structure(
    audio_path: Path,
    stems_dir: Path | None,
    track_id: str,
    sha256: str,
    bpm_min: float = 124.0,
    bpm_max: float = 150.0,
) -> dict[str, Any]:
    """Local CPU fallback beatgrid/structure estimator using Essentia RhythmExtractor2013."""
    stereo, sr = _read_stereo_2xn(audio_path)
    n_samples = stereo.shape[1]
    duration_sec = float(n_samples) / float(sr) if sr > 0 else 0.0
    mono = np.mean(stereo, axis=0, dtype=np.float32)

    # Load stems early so transient snapping & downbeat phase selection use clean drums
    drums = stereo
    bass = np.zeros_like(stereo)
    vocals = np.zeros_like(stereo)
    if stems_dir is not None and (stems_dir / "drums.wav").is_file():
        drums, _ = _read_stereo_2xn(stems_dir / "drums.wav")
        if (stems_dir / "bass.wav").is_file():
            bass, _ = _read_stereo_2xn(stems_dir / "bass.wav")
        if (stems_dir / "vocals.wav").is_file():
            vocals, _ = _read_stereo_2xn(stems_dir / "vocals.wav")
    drums_mono = np.mean(drums, axis=0, dtype=np.float32)

    raw_bpm = 132.0
    raw_beats: list[float] = []
    try:
        import essentia.standard as es  # type: ignore[import-untyped]

        if mono.size > sr // 2 and float(np.max(np.abs(mono))) > 1e-6:
            rhythm = es.RhythmExtractor2013(method="multifeature")
            bpm_est, ticks, _conf, _estimates, _intervals = rhythm(mono)
            if math.isfinite(float(bpm_est)) and float(bpm_est) > 20.0:
                raw_bpm = float(bpm_est)
            raw_beats = [float(t) for t in ticks if -0.045 <= float(t) <= duration_sec]
    except Exception:
        pass

    norm_bpm, factor = normalize_club_bpm(raw_bpm, bpm_min=bpm_min, bpm_max=bpm_max)
    beat_dur = 60.0 / max(norm_bpm, 1.0)
    bar_dur = 4.0 * beat_dur

    win_rad = max(1, int(round(0.045 * sr)))
    med_beat_peak = 0.0
    snapped_beats: list[float] = []

    if len(raw_beats) >= 2 and n_samples > 0:
        offsets: list[float] = []
        peaks: list[float] = []
        for t in raw_beats:
            c = int(round(t * sr))
            lo = max(0, c - win_rad)
            hi = min(n_samples, c + win_rad + 1)
            if hi > lo:
                seg = np.abs(drums_mono[lo:hi])
                p_idx = int(np.argmax(seg))
                p_amp = float(seg[p_idx])
                p_t = (lo + p_idx) / float(sr)
                peaks.append(p_amp)
                offsets.append(p_t - t)
        if peaks:
            med_beat_peak = float(np.median(peaks))
        if med_beat_peak > 1e-4 and offsets:
            shift = max(-0.045, min(0.045, float(np.median(offsets))))
            for t in raw_beats:
                st = t + shift
                if -0.005 <= st < 0.0:
                    st = 0.0
                if 0.0 <= st <= duration_sec:
                    snapped_beats.append(st)
        else:
            snapped_beats = [t for t in raw_beats if 0.0 <= t <= duration_sec]

    def _has_beat_energy(beat_t: float) -> bool:
        if med_beat_peak <= 1e-4 or n_samples == 0:
            return True
        c_idx = int(round(beat_t * sr))
        lo = max(0, c_idx - win_rad)
        hi = min(n_samples, c_idx + win_rad + 1)
        if hi <= lo:
            return False
        return float(np.max(np.abs(drums_mono[lo:hi]))) >= 0.25 * med_beat_peak

    def _backfill_leading(grid: list[float], step_dur: float) -> list[float]:
        if not grid or med_beat_peak <= 1e-4 or n_samples == 0 or step_dur <= 1e-3:
            return grid
        out = list(grid)
        while out[0] > 0.65 * step_dur:
            cand = max(0.0, out[0] - step_dur)
            c_idx = int(round(cand * sr))
            lo = max(0, c_idx - win_rad)
            hi = min(n_samples, c_idx + win_rad + 1)
            if hi <= lo:
                break
            seg = np.abs(drums_mono[lo:hi])
            p_idx = int(np.argmax(seg))
            if float(seg[p_idx]) < 0.25 * med_beat_peak:
                break
            peak_t = (lo + p_idx) / float(sr)
            if peak_t <= 0.010:
                peak_t = 0.0
            if peak_t >= out[0] - 0.3 * step_dur:
                break
            out.insert(0, peak_t)
            if peak_t <= 0.020:
                break
        return out

    had_grid = len(snapped_beats) >= 4
    if had_grid:
        raw_beat_dur = 60.0 / max(raw_bpm, 1.0)
        while len(snapped_beats) > 1 and not _has_beat_energy(snapped_beats[0]):
            snapped_beats.pop(0)
        snapped_beats = _backfill_leading(snapped_beats, raw_beat_dur)
        t0 = snapped_beats[0]
        if factor != 1.0:
            n_beats = max(1, int((duration_sec - t0) / beat_dur) + 1)
            beats = [round(t0 + i * beat_dur, 6) for i in range(n_beats) if t0 + i * beat_dur <= duration_sec]
        else:
            beats = [round(b, 6) for b in snapped_beats]
    else:
        n_beats = max(1, int(duration_sec / beat_dur))
        beats = [round(i * beat_dur, 6) for i in range(n_beats)]

    if len(beats) >= 4:
        phase_scores: list[float] = []
        for p in range(4):
            cand_db = beats[p::4]
            amps: list[float] = []
            for db_t in cand_db:
                c_idx = int(round(db_t * sr))
                lo = max(0, c_idx - win_rad)
                hi = min(n_samples, c_idx + win_rad + 1)
                if hi > lo:
                    amps.append(float(np.max(np.abs(drums_mono[lo:hi]))))
            phase_scores.append(float(np.mean(amps)) if amps else 0.0)
        best_p = int(np.argmax(phase_scores))
        if beats[0] <= 0.05 and phase_scores[0] >= 0.95 * phase_scores[best_p]:
            best_p = 0
        downbeats = beats[best_p::4]
    else:
        downbeats = [0.0]
    if not downbeats:
        downbeats = [0.0]

    # Build coarse 4-section segments (intro / verse / drop / outro)
    n_bars = max(1, len(downbeats))
    b1 = max(1, n_bars // 6)
    b2 = max(b1 + 1, n_bars // 2)
    b3 = max(b2 + 1, (5 * n_bars) // 6)

    def _bar_time(bar_idx: int) -> float:
        if bar_idx < len(downbeats):
            return float(downbeats[bar_idx])
        return min(duration_sec, downbeats[-1] + (bar_idx - len(downbeats) + 1) * bar_dur)

    raw_segs: list[SegmentInfo] = []
    if n_bars >= 8:
        seg_specs = [
            ("intro", 0, b1),
            ("verse", b1, b2),
            ("drop", b2, b3),
            ("outro", b3, n_bars),
        ]
    else:
        seg_specs = [("inst", 0, n_bars)]

    for lbl, s_i, e_i in seg_specs:
        t_s = _bar_time(s_i)
        t_e = duration_sec if e_i >= n_bars else _bar_time(e_i)
        if t_e > t_s + 0.05:
            raw_segs.append(
                SegmentInfo(
                    label=lbl,
                    start_sec=round(t_s, 6),
                    end_sec=round(t_e, 6),
                    start_bar=s_i + 1,
                    end_bar=max(s_i + 1, e_i),
                )
            )

    bars, segments, energy_avg_db, energy_peak_db = compute_bar_energies(
        drums_2xn=drums,
        bass_2xn=bass,
        vocals_2xn=vocals,
        downbeats=downbeats,
        duration_sec=duration_sec,
        segments=raw_segs,
        sr=sr,
    )

    return {
        "track_id": track_id,
        "sha256": sha256,
        "raw_bpm": round(raw_bpm, 4),
        "bpm": round(norm_bpm, 4),
        "bpm_normalized_factor": factor,
        "duration_sec": round(duration_sec, 6),
        "beats": beats,
        "downbeats": downbeats,
        "segments": [s.model_dump() for s in segments],
        "energy_avg_db": energy_avg_db,
        "energy_peak_db": energy_peak_db,
        "bars": [b.model_dump() for b in bars],
        "analyzer": "essentia_local_fallback",
    }


def _select_cue_candidates(
    bars: list[BarEnergyInfo],
    downbeats: list[float],
    words: list[WordTimestamp],
    is_entry: bool,
    max_candidates: int = 5,
) -> list[CueCandidate]:
    """Select downbeat-snapped clean entry or exit cues prioritizing vocal-free bars."""
    if not bars:
        t0 = float(downbeats[0]) if downbeats else 0.0
        return [
            CueCandidate(
                bar=1,
                time_sec=round(t0, 6),
                segment_label="intro" if is_entry else "outro",
                vocal_active=False,
                score=0.5,
                reason="Default downbeat cue",
            )
        ]

    n_bars = len(bars)

    def _downbeat_time(bar_num: int, fallback: float) -> float:
        idx = bar_num - 1
        if 0 <= idx < len(downbeats):
            return float(downbeats[idx])
        if downbeats:
            return min(downbeats, key=lambda d: abs(d - fallback))
        return fallback

    def _trailing_words_before(bar_num: int) -> tuple[list[str], int | None, int | None]:
        prev = [w for w in words if w.bar <= bar_num and w.word.strip()]
        if not prev:
            return [], None, None
        tail = prev[-3:]
        return [w.word for w in tail], tail[-1].bar, tail[-1].beat

    candidates: list[CueCandidate] = []
    if is_entry:
        # Search first half of track (capped at 32 bars) so entry leaves room for outgoing transition
        limit = max(1, min(32, n_bars // 2))
        search_bars = bars[:limit]
        for b in search_bars:
            score = 0.5
            lbl = b.segment_label.lower()
            if not b.is_vocal_active:
                score += 0.35
            if lbl in {"intro", "start"}:
                score += 0.20
            elif lbl in {"inst", "drop"}:
                score += 0.12
            elif lbl == "break":
                score += 0.10
            # Prefer phrase starts (bars 1, 5, 9, 17...)
            if (b.bar - 1) % 4 == 0:
                score += 0.08
            if b.bar == 1:
                score += 0.05
            t_sec = _downbeat_time(b.bar, b.start_sec)
            reason = (
                f"Vocal-free {lbl} downbeat entry at bar {b.bar}"
                if not b.is_vocal_active
                else f"Downbeat {lbl} entry at bar {b.bar} (vocal active)"
            )
            candidates.append(
                CueCandidate(
                    bar=b.bar,
                    time_sec=round(t_sec, 6),
                    segment_label=b.segment_label,
                    vocal_active=b.is_vocal_active,
                    trailing_words=[],
                    score=round(min(1.0, score), 4),
                    reason=reason,
                )
            )
    else:
        # Search second half of track for clean exit cues (outro, post-drop, break)
        start_idx = max(0, n_bars // 2 - 1)
        search_bars = bars[start_idx:]
        for b in search_bars:
            score = 0.45
            lbl = b.segment_label.lower()
            if not b.is_vocal_active:
                score += 0.35
            if lbl in {"outro", "end"}:
                score += 0.22
            elif lbl in {"inst", "drop", "break"}:
                score += 0.14
            if (b.bar - 1) % 4 == 0:
                score += 0.08
            # Prefer leaving at least 2-4 bars of runway if track is long enough
            if n_bars >= 16 and 2 <= (n_bars - b.bar) <= 24:
                score += 0.06
            t_sec = _downbeat_time(b.bar, b.start_sec)
            t_words, tw_bar, tw_beat = _trailing_words_before(b.bar)
            if t_words:
                score += 0.04
            reason = (
                f"Vocal-free {lbl} downbeat exit at bar {b.bar}"
                if not b.is_vocal_active
                else f"Downbeat {lbl} exit at bar {b.bar} (vocal active)"
            )
            candidates.append(
                CueCandidate(
                    bar=b.bar,
                    time_sec=round(t_sec, 6),
                    segment_label=b.segment_label,
                    vocal_active=b.is_vocal_active,
                    trailing_words=t_words,
                    trailing_word_bar=tw_bar,
                    trailing_word_beat=tw_beat,
                    score=round(min(1.0, score), 4),
                    reason=reason,
                )
            )

    # Sort: vocal_active=False first, then highest score, then earliest (entry) or later (exit)
    candidates.sort(
        key=lambda c: (
            1 if not c.vocal_active else 0,
            c.score,
            -c.bar if is_entry else c.bar,
        ),
        reverse=True,
    )

    # Deduplicate nearby bars (keep distinct phrase points)
    selected: list[CueCandidate] = []
    for cand in candidates:
        if all(abs(cand.bar - s.bar) >= 2 for s in selected):
            selected.append(cand)
        if len(selected) >= max_candidates:
            break
    return selected or candidates[:1]


def _pick_hook_words(
    words: list[WordTimestamp],
    segments: list[SegmentInfo],
    max_hooks: int = 8,
) -> list[WordTimestamp]:
    """Select prominent hook words (near chorus/drop transitions or high confidence)."""
    if not words:
        return []
    drop_starts = {s.start_bar for s in segments if s.label.lower() in {"drop", "chorus"}}
    scored: list[tuple[float, WordTimestamp]] = []
    for w in words:
        token = w.word.strip()
        if len(token) < 2:
            continue
        sc = float(w.confidence)
        if any(0 <= (ds - w.bar) <= 2 for ds in drop_starts):
            sc += 0.5
        scored.append((sc, w))
    scored.sort(key=lambda pair: (-pair[0], pair[1].start_sec))
    seen_bars: set[int] = set()
    hooks: list[WordTimestamp] = []
    for _, w in scored:
        if w.bar not in seen_bars:
            hooks.append(w)
            seen_bars.add(w.bar)
        if len(hooks) >= max_hooks:
            break
    hooks.sort(key=lambda w: w.start_sec)
    return hooks


def _normalize_segments(raw_segs: list[dict[str, Any]]) -> list[SegmentInfo]:
    """Normalize canonical SegmentInfo dicts or legacy {'start', 'end'} segment dicts."""
    out: list[SegmentInfo] = []
    for s in raw_segs:
        start_sec = float(s.get("start_sec", s.get("start", 0.0)))
        end_sec = float(s.get("end_sec", s.get("end", start_sec)))
        start_bar = max(1, int(s.get("start_bar", 1)))
        end_bar = max(start_bar, int(s.get("end_bar", start_bar)))
        out.append(
            SegmentInfo(
                label=str(s.get("label", "unknown")),
                start_sec=start_sec,
                end_sec=end_sec,
                start_bar=start_bar,
                end_bar=end_bar,
                kick_bass_energy=float(s.get("kick_bass_energy", 0.0)),
                vocal_density=float(s.get("vocal_density", 0.0)),
            )
        )
    return out


def _normalize_bars(
    raw_bars: list[dict[str, Any]],
    downbeats: list[float],
    bpm: float,
    duration_sec: float,
) -> list[BarEnergyInfo]:
    """Normalize canonical BarEnergyInfo dicts or legacy bar_energy dicts."""
    if not raw_bars:
        return []
    bar_dur = 4.0 * 60.0 / max(1.0, float(bpm))
    zero_based = int(raw_bars[0].get("bar", 1)) == 0
    out: list[BarEnergyInfo] = []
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
            else (
                downbeats[idx0 + 1]
                if (idx0 + 1) < len(downbeats)
                else (min(duration_sec, t0 + bar_dur) if duration_sec > 0.0 else t0 + bar_dur)
            )
        )
        if "drums_bass_rms_db" in entry:
            db_rms = float(entry["drums_bass_rms_db"])
        else:
            e_val = float(entry.get("drums_bass_energy", 0.5))
            db_rms = 20.0 * math.log10(max(e_val, 1e-4))
        v_active = bool(entry.get("is_vocal_active", entry.get("vocal_active", False)))
        if "vocal_rms_db" in entry:
            v_db = float(entry["vocal_rms_db"])
        else:
            v_db = -14.0 if v_active else -70.0
        lbl = str(entry.get("segment_label", entry.get("label", "unknown")))
        out.append(
            BarEnergyInfo(
                bar=b_1,
                start_sec=t0,
                end_sec=t1,
                drums_bass_rms_db=db_rms,
                vocal_rms_db=v_db,
                is_vocal_active=v_active,
                segment_label=lbl,
            )
        )
    return out


def _normalize_words(raw_words: list[dict[str, Any]]) -> list[WordTimestamp]:
    """Normalize canonical WordTimestamp dicts or legacy {'start', 'end'} word dicts."""
    out: list[WordTimestamp] = []
    for w in raw_words:
        start_sec = float(w.get("start_sec", w.get("start", 0.0)))
        end_sec = float(w.get("end_sec", w.get("end", start_sec)))
        out.append(
            WordTimestamp(
                word=str(w.get("word", "")),
                start_sec=start_sec,
                end_sec=end_sec,
                bar=max(1, int(w.get("bar", 1))),
                beat=max(1, int(w.get("beat", 1))),
                confidence=float(w.get("confidence", 1.0)),
            )
        )
    return out


def build_track_dossier(
    record: TrackRecord,
    structure_doc: dict[str, Any],
    harmony_doc: dict[str, Any],
    vocal_map_doc: dict[str, Any],
    lyrics_doc: dict[str, Any] | None = None,
) -> TrackDossier:
    """Synthesize compact, bar-indexed TrackMusicalDossier for AI DJ Director & MCP."""
    audit = record.audit
    duration_sec = float(
        structure_doc.get("duration_sec")
        or (audit.duration_sec if audit is not None else 0.0)
        or (record.meta.duration_sec or 0.0)
    )
    bpm = float(structure_doc.get("bpm", 132.0))
    raw_bpm = float(structure_doc.get("raw_bpm", bpm))
    downbeats = [float(d) for d in structure_doc.get("downbeats", [])]
    segments = _normalize_segments(list(structure_doc.get("segments", [])))

    # Prefer vocal_map bars (which have updated vocal_rms_db) merged with structure bars/bar_energy
    raw_bars = (
        vocal_map_doc.get("bars")
        or structure_doc.get("bars")
        or structure_doc.get("bar_energy")
        or []
    )
    bars = _normalize_bars(list(raw_bars), downbeats=downbeats, bpm=bpm, duration_sec=duration_sec)

    raw_words = (lyrics_doc or {}).get("words") or structure_doc.get("words") or []
    words = _normalize_words(list(raw_words))

    entry_cues = _select_cue_candidates(bars, downbeats, words, is_entry=True)
    exit_cues = _select_cue_candidates(bars, downbeats, words, is_entry=False)
    hook_words = _pick_hook_words(words, segments)

    active_count = sum(1 for b in bars if b.is_vocal_active)
    total_bars = max(1, len(bars))
    vocal_pct = int(round(100.0 * active_count / total_bars))
    sample_phrase = " ".join(w.word for w in words[:12]).strip()
    if sample_phrase:
        vocal_summary = f"{vocal_pct}% vocal bars ({len(words)} words). Sample: \"{sample_phrase}\""
    else:
        vocal_summary = f"{vocal_pct}% vocal bars (instrumental or no detected lyrics)."

    source_tier = audit.source_tier if audit is not None else SourceTier.LOSSY_STREAM
    warnings = list(audit.warnings) if audit is not None else []
    if audit is not None and audit.warning_clipping and not any("clip" in w.lower() for w in warnings):
        warnings.append(f"Clipping detected (True Peak {audit.true_peak_dbtp:+.2f} dBTP)")

    musical_key = str(harmony_doc.get("musical_key") or "").strip()
    if not musical_key and (harmony_doc.get("key") or harmony_doc.get("scale")):
        musical_key = f"{harmony_doc.get('key', '')} {harmony_doc.get('scale', '')}".strip()
    if not musical_key:
        musical_key = "A minor"
    key_strength = float(harmony_doc.get("key_strength", harmony_doc.get("strength", 0.0)))

    return TrackDossier(
        track_id=record.track_id,
        title=record.meta.title,
        duration_sec=round(duration_sec, 4),
        bpm=round(bpm, 4),
        raw_bpm=round(raw_bpm, 4),
        camelot=str(harmony_doc.get("camelot") or "8A"),
        musical_key=musical_key,
        key_strength=key_strength,
        source_tier=source_tier,
        energy_avg_db=float(structure_doc.get("energy_avg_db", -60.0)),
        energy_peak_db=float(structure_doc.get("energy_peak_db", -60.0)),
        warnings=warnings,
        segments=segments,
        clean_entry_cues=entry_cues,
        clean_exit_cues=exit_cues,
        hook_words=hook_words,
        vocal_summary=vocal_summary,
    )


def analyze_project(
    project: str,
    mode: str = "local_cpu",
    preset: str = "pro_hybrid",
    bpm_min: float = 124.0,
    bpm_max: float = 150.0,
    force: bool = False,
    projects_dir: Path | None = None,
    settings: DijaySettings | None = None,
) -> dict[str, TrackDossier]:
    """Run Stage 3 analysis (structure fallback if needed, harmony, vocal_map, dossier) with SHA-256 caching."""
    cfg = settings or get_settings()
    if projects_dir is not None:
        cfg.projects_dir = projects_dir
    paths: ProjectPaths = cfg.get_project_paths(project)
    if not paths.project_json.exists():
        raise FileNotFoundError(f"Project not found: {paths.project_json}")

    state = load_project(paths.project_json)
    dossiers: dict[str, TrackDossier] = {}

    for tid, rec in state.tracks.items():
        sha = rec.meta.sha256
        analysis_dir = paths.analysis_dir_for(sha)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        structure_path = paths.analysis_json_for(sha, "structure")
        harmony_path = paths.analysis_json_for(sha, "harmony")
        vocal_map_path = paths.analysis_json_for(sha, "vocal_map")
        lyrics_path = paths.analysis_json_for(sha, "lyrics")
        dossier_path = paths.analysis_json_for(sha, "dossier")

        stems_dir = paths.stems_dir_for(sha)
        apollo_wav = paths.apollo_wav_for(sha)
        decoded_wav = paths.decoded_wav_for(tid)
        source_wav = apollo_wav if apollo_wav.is_file() else decoded_wav
        if not source_wav.is_file():
            raise FileNotFoundError(f"Decoded WAV not found for track '{tid}': {decoded_wav}")

        # 1. Structure (reuse GPU allin1 output if present, else local Essentia fallback)
        if structure_path.is_file() and not force:
            structure_doc = json.loads(structure_path.read_text(encoding="utf-8"))
        else:
            structure_doc = _estimate_local_structure(
                audio_path=source_wav,
                stems_dir=stems_dir if stems_dir.is_dir() else None,
                track_id=tid,
                sha256=sha,
                bpm_min=bpm_min,
                bpm_max=bpm_max,
            )
            atomic_write_json(structure_path, structure_doc)

        # 2. Harmony (Essentia edma -> Camelot), cached under SHA-256
        if harmony_path.is_file() and not force:
            harmony_doc = json.loads(harmony_path.read_text(encoding="utf-8"))
        else:
            harmony_doc = analyze_track_harmony(source_wav, track_id=tid, profile="edma")
            atomic_write_json(harmony_path, harmony_doc)

        # 3. Vocal Map (on vocals stem if present, else source_wav), cached under SHA-256
        if vocal_map_path.is_file() and not force:
            vocal_map_doc = json.loads(vocal_map_path.read_text(encoding="utf-8"))
        else:
            vocals_wav = stems_dir / "vocals.wav"
            v_input = vocals_wav if vocals_wav.is_file() else source_wav
            dur = float(
                structure_doc.get("duration_sec")
                or (rec.audit.duration_sec if rec.audit is not None else 0.0)
                or 0.0
            )
            raw_ex_bars = structure_doc.get("bars") or structure_doc.get("bar_energy") or []
            norm_ex_bars = (
                _normalize_bars(
                    list(raw_ex_bars),
                    downbeats=[float(d) for d in structure_doc.get("downbeats", [])],
                    bpm=float(structure_doc.get("bpm", 132.0)),
                    duration_sec=dur,
                )
                if raw_ex_bars
                else None
            )
            vocal_map_doc = analyze_vocal_map(
                vocals_wav=v_input,
                track_id=tid,
                beats=structure_doc.get("beats", []),
                downbeats=structure_doc.get("downbeats", []),
                duration_sec=dur,
                existing_bars=norm_ex_bars,
            )
            atomic_write_json(vocal_map_path, vocal_map_doc)

        # 4. Lyrics (optional, produced by GPU faster-whisper or pre-seeded)
        lyrics_doc: dict[str, Any] | None = None
        if lyrics_path.is_file():
            lyrics_doc = json.loads(lyrics_path.read_text(encoding="utf-8"))

        # 5. Track Musical Dossier (rebuild if missing, forced, or lyrics newer than dossier)
        rebuild_dossier = force or not dossier_path.is_file()
        if not rebuild_dossier and lyrics_path.is_file():
            if lyrics_path.stat().st_mtime_ns > dossier_path.stat().st_mtime_ns:
                rebuild_dossier = True

        if rebuild_dossier:
            dossier = build_track_dossier(
                record=rec,
                structure_doc=structure_doc,
                harmony_doc=harmony_doc,
                vocal_map_doc=vocal_map_doc,
                lyrics_doc=lyrics_doc,
            )
            atomic_write_json(dossier_path, dossier)
        else:
            dossier = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))

        dossiers[tid] = dossier
        rec.analysis_sha256 = sha
        if rec.status not in {TrackStatus.EXCLUDED, TrackStatus.READY}:
            rec.status = TrackStatus.ANALYZED

    save_project(paths.project_json, state)
    return dossiers
