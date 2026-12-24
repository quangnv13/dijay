"""Stage 2/3A Word-Level Vocal Transcription (faster-whisper) snapped to Bar/Beat."""

from __future__ import annotations

import inspect
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any

from dijay.models import WordTimestamp

LYRICS_PARAM_VERSION = 2

_BOILERPLATE_PATTERNS = (
    re.compile(r"\b(?:hãy\s+)?subscribe\s+(?:cho\s+kênh|to\s+(?:my|the|our)\s+channel)\b", re.IGNORECASE),
    re.compile(r"\bđể\s+không\s+bỏ\s+lỡ(?:\s+những)?\s+video\b", re.IGNORECASE),
    re.compile(r"\b(?:đừng\s+quên\s+)?đăng\s+ký\s+kênh\b", re.IGNORECASE),
    re.compile(r"\bthanks?(?:\s+you)?\s+for\s+watching\b", re.IGNORECASE),
    re.compile(
        r"^\s*(?:thank\s+you|thanks)(?:[\s.!?,…]+(?:thank\s+you|thanks))*[\s.!?,…]*$",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:subtitles|captions|transcribed|translated)\s+by\b", re.IGNORECASE),
    re.compile(r"\blike\s+and\s+subscribe\b", re.IGNORECASE),
)


def _is_boilerplate_text(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _BOILERPLATE_PATTERNS)


def _norm_token(word: str) -> str:
    return re.sub(r"[^\w]+", "", word.lower())


def filter_hallucinated_words(words: list[WordTimestamp]) -> list[WordTimestamp]:
    """Suppress extreme consecutive Whisper repetition loops while keeping legitimate chorus repeats."""
    if len(words) < 4:
        return list(words)

    content_indices = [idx for idx, w in enumerate(words) if _norm_token(w.word)]
    if len(content_indices) < 4:
        return list(words)

    content_norms = [_norm_token(words[idx].word) for idx in content_indices]
    kept: list[WordTimestamp] = []
    n_content = len(content_norms)
    ci = 0
    word_pos = 0

    while ci < n_content:
        cur_word_idx = content_indices[ci]
        if word_pos < cur_word_idx:
            kept.extend(words[word_pos:cur_word_idx])
            word_pos = cur_word_idx

        matched = False
        max_n = min(16, (n_content - ci) // 2)
        # Scan primitive periods ascending (1..16) so composite multiples collapse to primitive period.
        for n in range(1, max_n + 1):
            pat = content_norms[ci : ci + n]
            count = 1
            while (
                ci + (count + 1) * n <= n_content
                and content_norms[ci + count * n : ci + (count + 1) * n] == pat
            ):
                count += 1
            min_trigger = 5 if n == 1 else 4
            max_keep = 3 if n == 1 else 2
            if count >= min_trigger:
                keep_end_ci = ci + max_keep * n
                drop_end_ci = ci + count * n
                keep_end_word_idx = content_indices[keep_end_ci]
                kept.extend(words[cur_word_idx:keep_end_word_idx])
                ci = drop_end_ci
                word_pos = content_indices[drop_end_ci] if drop_end_ci < n_content else len(words)
                matched = True
                break
        if not matched:
            kept.append(words[cur_word_idx])
            word_pos = cur_word_idx + 1
            ci += 1

    if word_pos < len(words):
        kept.extend(words[word_pos:])
    return kept


def snap_time_to_bar_beat(
    time_sec: float,
    beats: list[float],
    downbeats: list[float],
    bpm: float,
) -> tuple[int, int]:
    """Snap a timestamp (seconds) to 1-based ``(bar, beat)`` with ``bar >= 1`` and ``beat in 1..4``."""
    t = max(0.0, float(time_sec))
    safe_bpm = max(float(bpm), 1.0)
    default_bar_dur = 240.0 / safe_bpm

    if downbeats:
        dbs = sorted(float(d) for d in downbeats)
        if t < dbs[0]:
            bar = 1
            bar_start = 0.0
            bar_end = dbs[0] if dbs[0] > 0.05 else default_bar_dur
        else:
            bar = max(1, bisect_right(dbs, t))
            idx = bar - 1
            bar_start = dbs[idx]
            bar_end = dbs[idx + 1] if idx + 1 < len(dbs) else (bar_start + default_bar_dur)
    else:
        bar = max(1, int(t // default_bar_dur) + 1)
        bar_start = (bar - 1) * default_bar_dur
        bar_end = bar * default_bar_dur

    bar_len = max(1e-4, bar_end - bar_start)

    if beats:
        tol = min(0.06, 0.15 * (bar_len / 4.0))
        bar_beats = sorted(
            float(b) for b in beats if (bar_start - tol) <= float(b) < (bar_end - tol)
        )
        if len(bar_beats) >= 2:
            nearest_idx = min(range(len(bar_beats)), key=lambda i: abs(bar_beats[i] - t))
            beat = max(1, min(4, nearest_idx + 1))
            return bar, beat

    beat_dur = bar_len / 4.0
    beat = int((t - bar_start) / max(1e-6, beat_dur)) + 1
    beat = max(1, min(4, beat))
    return bar, beat


def transcribe_vocals_lyrics(
    vocals_wav: Path,
    beats: list[float],
    downbeats: list[float],
    bpm: float,
    model_size: str = "large-v3-turbo",
    language: str | None = "vi",
    device: str | None = None,
    compute_type: str | None = None,
    track_id: str | None = None,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Transcribe word-level vocal lyrics from clean ``vocals.wav`` via ``faster-whisper``."""
    from faster_whisper import WhisperModel  # lazy import

    if device is None:
        try:
            import torch  # lazy import

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved_device = "cpu"
    else:
        resolved_device = device

    resolved_compute = compute_type or ("float16" if resolved_device == "cuda" else "int8")
    model = WhisperModel(model_size, device=resolved_device, compute_type=resolved_compute)

    normalized_language: str | None
    if language is None or str(language).strip().lower() in {"", "auto"}:
        normalized_language = None
    else:
        normalized_language = str(language).strip()

    transcribe_kwargs: dict[str, Any] = {
        "language": normalized_language,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 300},
        "beam_size": 5,
    }
    optional_guard_kwargs: dict[str, Any] = {
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "hallucination_silence_threshold": 1.5,
    }
    try:
        sig = inspect.signature(model.transcribe)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for k, v in optional_guard_kwargs.items():
            if accepts_var_kw or k in sig.parameters:
                transcribe_kwargs[k] = v
    except (TypeError, ValueError):
        transcribe_kwargs.update(optional_guard_kwargs)

    segments_iter, info = model.transcribe(str(vocals_wav), **transcribe_kwargs)

    words: list[WordTimestamp] = []
    for seg in segments_iter:
        no_speech_prob = getattr(seg, "no_speech_prob", None)
        avg_logprob = getattr(seg, "avg_logprob", None)
        if no_speech_prob is not None:
            nsp = float(no_speech_prob)
            if nsp > 0.7 or (avg_logprob is not None and float(avg_logprob) < -1.2 and nsp > 0.45):
                continue

        seg_words = getattr(seg, "words", None) or []
        raw_seg_text = str(getattr(seg, "text", "") or "").strip()
        joined_words_text = " ".join(
            str(getattr(w, "word", "")).strip() for w in seg_words if str(getattr(w, "word", "")).strip()
        )
        if _is_boilerplate_text(raw_seg_text or joined_words_text):
            continue

        for w in seg_words:
            text = str(getattr(w, "word", "")).strip()
            if not text:
                continue
            start_sec = max(0.0, float(getattr(w, "start", 0.0)))
            end_sec = max(start_sec, float(getattr(w, "end", start_sec)))
            prob = float(getattr(w, "probability", 1.0) or 1.0)
            bar, beat = snap_time_to_bar_beat(start_sec, beats=beats, downbeats=downbeats, bpm=bpm)
            words.append(
                WordTimestamp(
                    word=text,
                    start_sec=round(start_sec, 4),
                    end_sec=round(end_sec, 4),
                    bar=bar,
                    beat=beat,
                    confidence=round(max(0.0, min(1.0, prob)), 4),
                )
            )

    words = filter_hallucinated_words(words)

    detected_lang = str(getattr(info, "language", None) or normalized_language or "unknown")
    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

    return {
        "track_id": track_id or vocals_wav.stem,
        "sha256": sha256 or "",
        "model": model_size,
        "language": detected_lang,
        "language_probability": round(lang_prob, 4),
        "text": " ".join(w.word for w in words),
        "words": [w.model_dump() for w in words],
    }
