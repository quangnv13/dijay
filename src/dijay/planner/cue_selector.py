"""Stage 3 Cue Selector & Pairwise Transition Recommendation Engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dijay.analysis.harmony import camelot_compatibility_score, camelot_distance
from dijay.config import DijaySettings, get_settings
from dijay.models import (
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    CueCandidate,
    FxOverlaySpec,
    FxOverlayType,
    PlanSource,
    TrackBEntryMode,
    TrackDossier,
    TransitionSpec,
    TransitionSuggestion,
)

_COMBO_PALETTE: tuple[tuple[BaseTransitionType, tuple[FxOverlayType, ...]], ...] = (
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.FILTER_SWEEP,)),
    (BaseTransitionType.VIRTUAL_EXTENDED_MIX, (FxOverlayType.RISER_BUILD,)),
    (BaseTransitionType.DROP_CUT, (FxOverlayType.VINYL_BRAKE,)),
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.TRANS_GATE, FxOverlayType.RISER_BUILD)),
    (BaseTransitionType.DROP_TO_BREAKDOWN, (FxOverlayType.FILTER_SWEEP, FxOverlayType.REVERB_WASH)),
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.LOOP_ROLL,)),
    (BaseTransitionType.VOCAL_BRIDGE_MASHUP, (FxOverlayType.VOCAL_ECHO_OUT,)),
    (BaseTransitionType.VIRTUAL_EXTENDED_MIX, (FxOverlayType.FILTER_SWEEP, FxOverlayType.REVERB_WASH)),
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.SPIRAL_OUT,)),
    # R1: Long Build-up & Release
    (BaseTransitionType.VIRTUAL_EXTENDED_MIX, (FxOverlayType.PITCH_RISER, FxOverlayType.IMPACT_DOWNLIFTER)),
    (BaseTransitionType.DROP_CUT, (FxOverlayType.PITCHED_SNARE_ROLL, FxOverlayType.IMPACT_DOWNLIFTER)),
    # R2: Long Dub Echo & Echo Freeze
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.LONG_DUB_ECHO,)),
    (BaseTransitionType.DROP_CUT, (FxOverlayType.ECHO_FREEZE,)),
    # R4: Modulation, Texture & Turntable
    (BaseTransitionType.BASS_SWAP, (FxOverlayType.FLANGER_PHASER,)),
    (BaseTransitionType.VIRTUAL_EXTENDED_MIX, (FxOverlayType.BITCRUSH, FxOverlayType.FILTER_SWEEP)),
    (BaseTransitionType.DROP_CUT, (FxOverlayType.SCRATCH_TONE_PLAY,)),
)


def compute_bpm_stretch_pct(source_bpm: float, target_bpm: float) -> float:
    """Percentage tempo change required to stretch `source_bpm` to `target_bpm`."""
    if source_bpm <= 0.0:
        raise ValueError(f"source_bpm must be > 0, got {source_bpm}")
    if target_bpm <= 0.0:
        raise ValueError(f"target_bpm must be > 0, got {target_bpm}")
    return round(((target_bpm - source_bpm) / source_bpm) * 100.0, 4)


def choose_target_bpm(
    bpm_a: float,
    bpm_b: float,
    max_stretch_pct: float = 6.0,
) -> tuple[float, float, float, bool]:
    """
    Pick a transition target BPM for `(bpm_a, bpm_b)` minimizing tempo artifacts.

    - If tracks are within <= 2.5% of each other, snap directly to `bpm_b` so the
      incoming track enters at its natural tempo.
    - Otherwise use the harmonic mean `2*A*B / (A+B)`, which equalizes the exact
      magnitude of relative stretch `|T-A|/A == |T-B|/B` across both tracks.
    """
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        raise ValueError(f"Track BPMs must be > 0, got ({bpm_a}, {bpm_b})")

    if abs(bpm_b - bpm_a) <= 1e-6:
        target = round(bpm_b, 3)
    else:
        direct_pct = abs((bpm_b - bpm_a) / bpm_a) * 100.0
        if direct_pct <= min(2.5, max_stretch_pct):
            target = round(bpm_b, 3)
        else:
            target = round((2.0 * bpm_a * bpm_b) / (bpm_a + bpm_b), 3)

    sa = compute_bpm_stretch_pct(bpm_a, target)
    sb = compute_bpm_stretch_pct(bpm_b, target)
    within = abs(sa) <= max_stretch_pct + 1e-6 and abs(sb) <= max_stretch_pct + 1e-6
    return target, sa, sb, within


def estimate_total_bars(dossier: TrackDossier, explicit_bars: int | None = None) -> int:
    """Estimate total 1-based bar count from segments, cues, or duration/BPM."""
    if explicit_bars is not None and explicit_bars >= 1:
        return int(explicit_bars)
    max_bar = 0
    for seg in dossier.segments:
        max_bar = max(max_bar, int(seg.end_bar))
    for cue in (*dossier.clean_entry_cues, *dossier.clean_exit_cues):
        max_bar = max(max_bar, int(cue.bar))
    if dossier.bpm > 0.0 and dossier.duration_sec > 0.0:
        bar_dur = 4.0 * 60.0 / float(dossier.bpm)
        est = max(1, int(round(float(dossier.duration_sec) / bar_dur)))
        max_bar = max(max_bar, est)
    return max(1, max_bar)


def _segment_for_bar(dossier: TrackDossier, bar_num: int) -> tuple[float, float, str]:
    """Return `(kick_bass_energy, vocal_density, label)` for 1-based `bar_num`."""
    for seg in dossier.segments:
        if int(seg.start_bar) <= bar_num <= int(seg.end_bar):
            return float(seg.kick_bass_energy), float(seg.vocal_density), seg.label.lower()
    return 0.5, 0.0, "unknown"


def _window_vocal_density(dossier: TrackDossier, start_bar: int, length_bars: int) -> float:
    """Average segment vocal_density across `[start_bar, start_bar + length_bars - 1]`."""
    if length_bars <= 0:
        return 0.0
    total = 0.0
    for b in range(start_bar, start_bar + length_bars):
        _, vd, _ = _segment_for_bar(dossier, b)
        total += vd
    return total / float(length_bars)


def _pick_exit_cue(
    dossier_a: TrackDossier,
    *,
    min_cue_out_bar: int,
    transition_bars: int,
    total_bars_a: int,
    prefer_bass: bool,
) -> CueCandidate:
    cands = [c for c in dossier_a.clean_exit_cues if int(c.bar) >= min_cue_out_bar]
    if not cands:
        fallback_bar = max(1, min(total_bars_a, min_cue_out_bar))
        return CueCandidate(
            bar=fallback_bar,
            time_sec=round((fallback_bar - 1) * (4.0 * 60.0 / max(1.0, dossier_a.bpm)), 6),
            segment_label="inst",
            vocal_active=False,
            score=0.4,
            reason=f"Fallback downbeat exit after bar {min_cue_out_bar}",
        )

    def _score_exit(c: CueCandidate) -> tuple[float, int]:
        s = float(c.score)
        if not c.vocal_active:
            s += 10.0
        fits_tail = (int(c.bar) + transition_bars - 1) <= total_bars_a
        if fits_tail:
            s += 8.0
        vd = _window_vocal_density(dossier_a, int(c.bar), transition_bars)
        s -= 6.0 * vd
        kb, _, lbl = _segment_for_bar(dossier_a, int(c.bar))
        if prefer_bass:
            s += 3.5 * kb
            if lbl in {"outro", "end"} and kb < 0.45:
                s -= 2.0
        if (int(c.bar) - 1) % 4 == 0:
            s += 2.0
        return (s, -int(c.bar))

    return max(cands, key=_score_exit)


def _pick_entry_cue(
    dossier_b: TrackDossier,
    *,
    transition_bars: int,
    total_bars_b: int,
    has_next_track: bool = False,
) -> CueCandidate:
    cands = list(dossier_b.clean_entry_cues)
    if not cands:
        return CueCandidate(
            bar=1,
            time_sec=0.0,
            segment_label="intro",
            vocal_active=False,
            score=0.5,
            reason="Default bar 1 downbeat entry",
        )

    if has_next_track:
        feasible = [c for c in cands if (int(c.bar) + transition_bars) <= total_bars_b]
        if feasible:
            cands = feasible
        else:
            earlier = [c for c in cands if int(c.bar) < total_bars_b]
            if earlier and (min(int(c.bar) for c in earlier) == 1 or total_bars_b <= transition_bars):
                cands = earlier
            else:
                return CueCandidate(
                    bar=1,
                    time_sec=0.0,
                    segment_label="intro",
                    vocal_active=False,
                    score=0.45,
                    reason="Safe bar 1 downbeat entry to leave outgoing transition headroom",
                )

    def _score_entry(c: CueCandidate) -> tuple[float, int]:
        s = float(c.score)
        if not c.vocal_active:
            s += 10.0
        if (int(c.bar) + transition_bars) <= total_bars_b:
            s += 8.0
        vd = _window_vocal_density(dossier_b, int(c.bar), transition_bars)
        s -= 6.0 * vd
        if (int(c.bar) - 1) % 4 == 0:
            s += 2.0
        if int(c.bar) == 1:
            s += 1.0
        return (s, -int(c.bar))

    return max(cands, key=_score_entry)


def _build_loop_roll_params(
    dossier_a: TrackDossier,
    cue_out: CueCandidate,
) -> dict[str, Any]:
    """Build Loop Roll anchor metadata using Track A hook_words or trailing cue words."""
    anchor_word = ""
    anchor_beat = 1.0
    anchor_bar: int | None = None

    if cue_out.trailing_words:
        anchor_word = str(cue_out.trailing_words[-1]).strip()
        if cue_out.trailing_word_beat is not None:
            anchor_beat = float(max(0, int(cue_out.trailing_word_beat) - 1))
        if cue_out.trailing_word_bar is not None:
            anchor_bar = int(cue_out.trailing_word_bar)

    if not anchor_word and dossier_a.hook_words:
        pre_hooks = [w for w in dossier_a.hook_words if int(w.bar) <= int(cue_out.bar)]
        chosen = pre_hooks[-1] if pre_hooks else dossier_a.hook_words[0]
        anchor_word = chosen.word.strip()
        anchor_beat = float(max(0, int(chosen.beat) - 1))
        anchor_bar = int(chosen.bar)

    params: dict[str, Any] = {
        "anchor_beat": anchor_beat,
        "subdivisions": [1.0, 0.5, 0.25, 0.125],
    }
    if anchor_word:
        params["anchor_word"] = anchor_word
    if anchor_bar is not None:
        params["anchor_bar"] = anchor_bar
    return params


def _choose_combo(
    index: int,
    dossier_a: TrackDossier,
    cue_out: CueCandidate,
    cue_in: CueCandidate,
    prev_combos: Sequence[tuple[str, tuple[str, ...]]],
    vocal_clash_risk: bool,
) -> tuple[BaseTransitionType, list[FxOverlaySpec]]:
    n_pal = len(_COMBO_PALETTE)
    last_combo = prev_combos[-1] if prev_combos else None
    last_two_same = len(prev_combos) >= 2 and prev_combos[-1] == prev_combos[-2]

    for offset in range(n_pal):
        base, fx_tuple = _COMBO_PALETTE[(index + offset) % n_pal]
        combo_key = (base.value, tuple(fx.value for fx in fx_tuple))

        # Never repeat 3 consecutive identical (base_transition, fx_overlays) combos
        if last_two_same and combo_key == last_combo:
            continue
        # Prefer rotating away from immediately preceding combo when alternatives exist
        if last_combo is not None and combo_key == last_combo and offset < n_pal - 1:
            continue
        # Skip vocal-forward overlays when Track B entry has vocal risk or Track A has no vocals
        if vocal_clash_risk and (
            base == BaseTransitionType.VOCAL_BRIDGE_MASHUP
            or FxOverlayType.VOCAL_ECHO_OUT in fx_tuple
            or FxOverlayType.SPIRAL_OUT in fx_tuple
        ):
            continue
        if FxOverlayType.VOCAL_ECHO_OUT in fx_tuple and not (
            cue_out.trailing_words or dossier_a.hook_words
        ):
            continue

        fx_specs: list[FxOverlaySpec] = []
        for fx_t in fx_tuple:
            if fx_t == FxOverlayType.LOOP_ROLL:
                fx_specs.append(
                    FxOverlaySpec(fx_type=fx_t, params=_build_loop_roll_params(dossier_a, cue_out))
                )
            else:
                fx_specs.append(FxOverlaySpec(fx_type=fx_t, params={}))
        return base, fx_specs

    # Safe guaranteed fallback distinct from last_two_same
    if last_two_same and last_combo == (BaseTransitionType.BASS_SWAP.value, (FxOverlayType.FILTER_SWEEP.value,)):
        return BaseTransitionType.VIRTUAL_EXTENDED_MIX, [FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD)]
    return BaseTransitionType.BASS_SWAP, [FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP)]


def _recommend_crossfader(
    base: BaseTransitionType,
    fx_overlays: Sequence[FxOverlaySpec],
    c_dist: int,
    transition_bars: int,
    vocal_clash_risk: bool,
) -> tuple[CrossfaderCurve, CrossfaderSpeed, float | None]:
    """Choose pair-aware crossfader curve, speed, and optional beat width."""
    fx_set = {fx.fx_type for fx in fx_overlays}
    if base == BaseTransitionType.DROP_CUT:
        if any(
            t in fx_set
            for t in (
                FxOverlayType.PITCHED_SNARE_ROLL,
                FxOverlayType.ECHO_FREEZE,
                FxOverlayType.VINYL_BRAKE,
                FxOverlayType.BACKSPIN,
            )
        ):
            return CrossfaderCurve.FAST_SLAM, CrossfaderSpeed.SLAM, None
        return CrossfaderCurve.SHARP_CUT, CrossfaderSpeed.INSTANT, None

    if base == BaseTransitionType.DROP_TO_BREAKDOWN:
        return (
            CrossfaderCurve.SMOOTH_COSINE,
            CrossfaderSpeed.MEDIUM if int(transition_bars) <= 8 else CrossfaderSpeed.SLOW,
            None,
        )

    if c_dist >= 3 or vocal_clash_risk:
        return CrossfaderCurve.FAST_SLAM, CrossfaderSpeed.FAST, 2.0
    if c_dist == 2:
        return CrossfaderCurve.EQUAL_POWER, CrossfaderSpeed.MEDIUM, None
    return (
        CrossfaderCurve.EQUAL_POWER,
        CrossfaderSpeed.SLOW if int(transition_bars) >= 8 else CrossfaderSpeed.MEDIUM,
        None,
    )


def build_transition_suggestions(
    dossier_a: TrackDossier,
    dossier_b: TrackDossier,
    *,
    cue_out_bar: int,
    cue_in_bar: int,
    transition_bars: int,
    min_cue_out_bar: int = 1,
    total_bars_a: int | None = None,
    total_bars_b: int | None = None,
    has_next_track: bool = False,
) -> tuple[list[TransitionSuggestion], bool, str]:
    """
    Generate 3-4 contrasting DJ Director suggestions for a transition, plus detect
    whether the pair is hard to mix (abrupt ending/immediate vocal/key clash).
    """
    bars_a = estimate_total_bars(dossier_a, total_bars_a)
    bars_b = estimate_total_bars(dossier_b, total_bars_b)
    c_dist = camelot_distance(dossier_a.camelot, dossier_b.camelot)

    exit_cue = next(
        (c for c in dossier_a.clean_exit_cues if int(c.bar) == int(cue_out_bar)),
        None,
    )
    entry_cue = next(
        (c for c in dossier_b.clean_entry_cues if int(c.bar) == int(cue_in_bar)),
        None,
    )
    vocal_out = bool(exit_cue.vocal_active) if exit_cue is not None else False
    vocal_in = bool(entry_cue.vocal_active) if entry_cue is not None else False
    short_outro_runway = (bars_a - int(cue_out_bar)) < 12
    immediate_entry = int(cue_in_bar) <= 4 and vocal_in

    hard_reasons: list[str] = []
    if vocal_out and vocal_in:
        hard_reasons.append("Nguy cơ đè lời giữa cuối bài A và đầu bài B")
    elif short_outro_runway:
        hard_reasons.append("Bài A sắp hết đoạn nhạc nền (outro ngắn)")
    elif immediate_entry:
        hard_reasons.append("Bài B vào lời hát ngay từ đầu (không có intro trống)")
    if c_dist >= 3:
        hard_reasons.append(f"Lệch tông Camelot ({dossier_a.camelot}→{dossier_b.camelot}, Δ={c_dist})")

    hard_to_mix = bool(hard_reasons)
    hard_to_mix_reason = "; ".join(hard_reasons)

    # Max safe transition bars without exceeding Track B or overlapping next track
    max_safe_bars = max(4, min(16, bars_b - int(cue_in_bar) + 1))
    if has_next_track and (bars_b - int(cue_in_bar)) < 16:
        max_safe_bars = max(4, min(8, bars_b - int(cue_in_bar)))
    smooth_bars = 16 if max_safe_bars >= 16 and bars_a >= 48 else max(4, min(8, max_safe_bars))
    punchy_bars = 4 if (c_dist >= 3 and max_safe_bars >= 4) else max(4, min(8, max_safe_bars))

    suggestions: list[TransitionSuggestion] = []

    # 1. Harmonic / Smooth Club Blend (or Vocal Mashup if same/adjacent key)
    if c_dist <= 1:
        suggestions.append(
            TransitionSuggestion(
                id="harmonic_smooth",
                label=f"Mượt Club ({smooth_bars} nhịp)",
                category="smooth",
                reason=(
                    f"Tông {dossier_a.camelot}→{dossier_b.camelot} rất hợp — kéo dài {smooth_bars} nhịp "
                    "Bass Swap + Filter Sweep + Vocal Echo để 2 bài quyện tự nhiên."
                ),
                base_transition=BaseTransitionType.BASS_SWAP,
                fx_overlays=[
                    FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "hpf_up", "q": 1.3}),
                    FxOverlaySpec(fx_type=FxOverlayType.VOCAL_ECHO_OUT, params={"delay_beats": 0.75}),
                ],
                transition_bars=smooth_bars,
                track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
                crossfader_curve=CrossfaderCurve.EQUAL_POWER,
                crossfader_speed=CrossfaderSpeed.SLOW,
            )
        )
        suggestions.append(
            TransitionSuggestion(
                id="vocal_mashup",
                label=f"Vocal Mashup ({smooth_bars} nhịp)",
                category="creative",
                reason="Tận dụng 2 bài cùng/sát tông để thả giọng hát bay trên nền trống-bass bài mới.",
                base_transition=BaseTransitionType.VOCAL_BRIDGE_MASHUP,
                fx_overlays=[
                    FxOverlaySpec(fx_type=FxOverlayType.VOCAL_ECHO_OUT, params={"delay_beats": 0.75, "tail_beats": 6.0}),
                ],
                transition_bars=smooth_bars,
                track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
                crossfader_curve=CrossfaderCurve.EQUAL_POWER,
                crossfader_speed=CrossfaderSpeed.SLOW,
            )
        )
    else:
        suggestions.append(
            TransitionSuggestion(
                id="breakdown_wash",
                label=f"Phiêu Breakdown ({min(16, max_safe_bars)} nhịp)",
                category="emotional",
                reason="Tạo khoảng thở bay bổng bằng Reverb Wash + Spiral Out giúp chuyển tông mượt mà hơn.",
                base_transition=BaseTransitionType.DROP_TO_BREAKDOWN,
                fx_overlays=[
                    FxOverlaySpec(fx_type=FxOverlayType.REVERB_WASH, params={"room_size": 0.90}),
                    FxOverlaySpec(fx_type=FxOverlayType.SPIRAL_OUT, params={"pitch_step_semitones": 0.5}),
                ],
                transition_bars=min(16, max_safe_bars),
                track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
                crossfader_curve=CrossfaderCurve.SMOOTH_COSINE,
                crossfader_speed=CrossfaderSpeed.MEDIUM,
            )
        )

    # 2. Aggressive Peak-Time Drop Cut
    suggestions.append(
        TransitionSuggestion(
            id="peak_drop_cut",
            label=f"Đánh Gắt Drop Cut ({punchy_bars} nhịp)",
            category="aggressive",
            reason=(
                "Dồn Loop Roll + Riser rồi cắt dứt khoát sang Drop bài B — giữ lửa mạnh và tránh chọi giai điệu."
                if c_dist >= 2
                else "Tạo cú chuyển cao trào bất ngờ bằng Loop Roll + Snare Build ngay trước Drop."
            ),
            base_transition=BaseTransitionType.DROP_CUT,
            fx_overlays=[
                FxOverlaySpec(
                    fx_type=FxOverlayType.LOOP_ROLL,
                    params={"subdivisions": [1.0, 0.5, 0.25, 0.125], "total_beats": 4.0},
                ),
                FxOverlaySpec(
                    fx_type=FxOverlayType.RISER_BUILD,
                    params={"include_snare_roll": True, "level_db": -11.5},
                ),
            ],
            transition_bars=punchy_bars,
            track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
            crossfader_curve=CrossfaderCurve.SHARP_CUT,
            crossfader_speed=CrossfaderSpeed.INSTANT,
        )
    )

    # 3. Virtual Extended Mix / Outro Safety Fallback (especially highlighted when hard_to_mix)
    ext_bars = 8 if max_safe_bars >= 8 else max(4, max_safe_bars)
    suggestions.append(
        TransitionSuggestion(
            id="extended_outro",
            label=f"Extended Mix / Outro ({ext_bars} nhịp)",
            category="extended",
            reason=(
                f"Khuyên dùng ({hard_to_mix_reason}) — tự tổng hợp vòng trống outro/intro ảo để ghép sạch không đè lời."
                if hard_to_mix
                else "Tự bổ sung đoạn trống Extended Mix/Outro sạch lời cho cú chuyển an toàn, chắc nhịp."
            ),
            base_transition=BaseTransitionType.VIRTUAL_EXTENDED_MIX,
            fx_overlays=[
                FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "hpf_up"}),
                FxOverlaySpec(fx_type=FxOverlayType.VOCAL_ECHO_OUT, params={"delay_beats": 0.75}),
            ],
            transition_bars=ext_bars,
            track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
            crossfader_curve=CrossfaderCurve.EQUAL_POWER,
            crossfader_speed=CrossfaderSpeed.MEDIUM,
        )
    )

    # 4. R1 Epic Uplifter + Impact Drop
    epic_bars = 16 if max_safe_bars >= 16 and bars_a >= 32 else max(4, min(8, max_safe_bars))
    riser_bars = max(4, min(8, epic_bars // 2)) if epic_bars >= 8 else 4
    suggestions.append(
        TransitionSuggestion(
            id="epic_uplifter_drop",
            label=f"Build-up Uplifter + Impact ({epic_bars} nhịp)",
            category="buildup",
            reason=(
                "Đẩy cao trào bằng Pitch Riser 8–16 nhịp rồi nổ Impact + Downlifter đúng Beat 1 Drop bài B."
            ),
            base_transition=BaseTransitionType.DROP_CUT,
            fx_overlays=[
                FxOverlaySpec(
                    fx_type=FxOverlayType.PITCH_RISER,
                    params={"bars": riser_bars, "mode": "hybrid", "level_db": -12.0},
                ),
                FxOverlaySpec(
                    fx_type=FxOverlayType.IMPACT_DOWNLIFTER,
                    params={"downlifter_beats": 8.0, "boom_enabled": True, "level_db": -10.5},
                ),
            ],
            transition_bars=epic_bars,
            track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
            crossfader_curve=CrossfaderCurve.FAST_SLAM,
            crossfader_speed=CrossfaderSpeed.SLAM,
        )
    )

    # 5. R2 Long Dub Echo Blend
    suggestions.append(
        TransitionSuggestion(
            id="dub_echo_blend",
            label=f"Long Dub Echo ({smooth_bars} nhịp)",
            category="dub",
            reason=(
                "Thả đuôi Dub Echo feedback 0.80 lọc tối dần 2–4 bar sang intro bài B kết hợp Bass Swap chắc nhịp."
            ),
            base_transition=BaseTransitionType.BASS_SWAP,
            fx_overlays=[
                FxOverlaySpec(
                    fx_type=FxOverlayType.LONG_DUB_ECHO,
                    params={
                        "mode": "both",
                        "delay_beats": 0.75,
                        "feedback": 0.80,
                        "tail_beats": 12.0,
                    },
                ),
            ],
            transition_bars=smooth_bars,
            track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
            crossfader_curve=CrossfaderCurve.SMOOTH_COSINE,
            crossfader_speed=CrossfaderSpeed.SLOW,
        )
    )

    # 6. R4 Scratch / Tone Play + Jet/Snare FX Cut
    suggestions.append(
        TransitionSuggestion(
            id="scratch_fx_cut",
            label=f"Scratch / Tone Play Cut ({punchy_bars} nhịp)",
            category="turntable",
            reason=(
                "Chà đĩa Baby Scratch / Tone Play nhảy tông theo nhịp rồi đóng gọn sang Drop bài B."
            ),
            base_transition=BaseTransitionType.DROP_CUT,
            fx_overlays=[
                FxOverlaySpec(
                    fx_type=FxOverlayType.SCRATCH_TONE_PLAY,
                    params={"mode": "combo", "scratch_beats": 4.0, "subdivision_beats": 0.5},
                ),
                FxOverlaySpec(
                    fx_type=FxOverlayType.FLANGER_PHASER,
                    params={"mode": "jet", "cycle_bars": 2.0, "mix": 0.60},
                ),
            ],
            transition_bars=punchy_bars,
            track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
            crossfader_curve=CrossfaderCurve.SHARP_CUT,
            crossfader_speed=CrossfaderSpeed.INSTANT,
        )
    )

    # R2 Track B Entry at swap_sample suggestions
    kb_b1, vd_b1, _ = _segment_for_bar(dossier_b, 1)
    quiet_bar1_intro = kb_b1 < 0.45 or vd_b1 > 0.25
    suggestions.append(
        TransitionSuggestion(
            id="swap_cue_in_entry",
            label=f"Vào Cue-In tại Swap ({punchy_bars} nhịp)",
            category="creative",
            reason=(
                "Giữ bài B im lặng trước swap_sample rồi vào trọn vẹn từ cue_in_bar ngay tại điểm đổi bài."
            ),
            base_transition=(
                BaseTransitionType.DROP_TO_BREAKDOWN
                if (c_dist >= 2 or vocal_in)
                else BaseTransitionType.DROP_CUT
            ),
            fx_overlays=[
                FxOverlaySpec(fx_type=FxOverlayType.REVERB_WASH, params={"room_size": 0.85}),
            ],
            transition_bars=punchy_bars,
            cue_in_bar=int(cue_in_bar),
            track_b_entry_mode=TrackBEntryMode.CUE_IN_AT_SWAP,
            crossfader_curve=(
                CrossfaderCurve.SMOOTH_COSINE
                if (c_dist >= 2 or vocal_in)
                else CrossfaderCurve.FAST_SLAM
            ),
            crossfader_speed=(
                CrossfaderSpeed.MEDIUM
                if (c_dist >= 2 or vocal_in)
                else CrossfaderSpeed.SLAM
            ),
        )
    )
    suggestions.append(
        TransitionSuggestion(
            id="cold_start_0s",
            label=f"Mở đầu bài B từ 0.00s tại Swap ({punchy_bars} nhịp)",
            category="emotional" if quiet_bar1_intro else "creative",
            reason=(
                "Giữ nguyên đoạn intro/vocal 0.00s của bài B (không nuốt khúc mở đầu) bằng cách kích phát từ sample 0 ngay tại swap_sample."
            ),
            base_transition=(
                BaseTransitionType.DROP_TO_BREAKDOWN
                if quiet_bar1_intro
                else BaseTransitionType.DROP_CUT
            ),
            fx_overlays=[
                FxOverlaySpec(fx_type=FxOverlayType.REVERB_WASH, params={"room_size": 0.88}),
                FxOverlaySpec(
                    fx_type=FxOverlayType.LONG_DUB_ECHO,
                    params={"mode": "both", "delay_beats": 0.75, "feedback": 0.78, "tail_beats": 8.0},
                ),
            ],
            transition_bars=punchy_bars,
            cue_in_bar=1,
            track_b_entry_mode=TrackBEntryMode.START_ZERO_AT_SWAP,
            crossfader_curve=(
                CrossfaderCurve.SMOOTH_COSINE if quiet_bar1_intro else CrossfaderCurve.FAST_SLAM
            ),
            crossfader_speed=CrossfaderSpeed.MEDIUM if quiet_bar1_intro else CrossfaderSpeed.SLAM,
        )
    )

    # 7. Track A Trim / Cut Short option if Track A plays long enough
    play_span_bars = int(cue_out_bar) - int(min_cue_out_bar)
    if play_span_bars >= 56:
        # Look for an earlier clean exit cue at least 16 bars earlier while keeping >= 32 bars of Track A
        min_trim_bar = int(min_cue_out_bar) + 32
        max_trim_bar = int(cue_out_bar) - 16
        earlier_cues = [
            c
            for c in dossier_a.clean_exit_cues
            if min_trim_bar <= int(c.bar) <= max_trim_bar
        ]
        if earlier_cues:
            # Pick the highest-scoring earlier cue around ~60-75% of current play span
            best_trim = max(earlier_cues, key=lambda c: (float(c.score), int(c.bar)))
            trim_bar = int(best_trim.bar)
            trim_seg = best_trim.segment_label
        else:
            trim_bar = max(min_trim_bar, int(cue_out_bar) - 32)
            trim_seg = "phrase sớm"

        saved_bars = int(cue_out_bar) - trim_bar
        bpm_a = max(60.0, float(dossier_a.bpm))
        saved_sec = int(round(saved_bars * 4.0 * 60.0 / bpm_a))
        suggestions.append(
            TransitionSuggestion(
                id="trim_track_a",
                label=f"Cắt ngắn Bài A (-{saved_bars} nhịp ≈ -{saved_sec}s)",
                category="trim",
                reason=f"Ngắt Bài A sớm hơn tại Bar {trim_bar} ({trim_seg}) để set gọn, nhanh sang bài mới đỡ lê thê.",
                base_transition=BaseTransitionType.BASS_SWAP
                if c_dist <= 2
                else BaseTransitionType.DROP_CUT,
                fx_overlays=[
                    FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP, params={"direction": "hpf_up"}),
                    FxOverlaySpec(fx_type=FxOverlayType.RISER_BUILD, params={"include_snare_roll": True}),
                ],
                transition_bars=min(8, max_safe_bars),
                cue_out_bar=trim_bar,
            )
        )

    return suggestions, hard_to_mix, hard_to_mix_reason


def select_transition_spec(
    index: int,
    dossier_a: TrackDossier,
    dossier_b: TrackDossier,
    *,
    target_bpm: float | None = None,
    prev_combos: Sequence[tuple[str, tuple[str, ...]]] | None = None,
    min_cue_out_bar: int = 1,
    total_bars_a: int | None = None,
    total_bars_b: int | None = None,
    has_next_track: bool = False,
    settings: DijaySettings | None = None,
) -> TransitionSpec:
    """Build a downbeat-snapped, vocal-safe `TransitionSpec` for `(dossier_a -> dossier_b)`."""
    cfg = settings or get_settings()
    bars_a = estimate_total_bars(dossier_a, total_bars_a)
    bars_b = estimate_total_bars(dossier_b, total_bars_b)
    min_bars = min(bars_a, bars_b)

    if min_bars >= 48:
        transition_bars = 8
    elif min_bars >= 8:
        transition_bars = 4
    else:
        transition_bars = max(1, min_bars // 2)

    # Ensure middle-track cue_out_bar + transition_bars fits reasonably when possible
    if min_cue_out_bar > 1 and (bars_a - min_cue_out_bar + 1) < transition_bars:
        transition_bars = max(1, min(transition_bars, bars_a - min_cue_out_bar + 1))

    if target_bpm is None:
        t_bpm, s_a, s_b, _ = choose_target_bpm(
            float(dossier_a.bpm), float(dossier_b.bpm), cfg.max_bpm_stretch_pct
        )
    else:
        t_bpm = float(target_bpm)
        s_a = compute_bpm_stretch_pct(float(dossier_a.bpm), t_bpm)
        s_b = compute_bpm_stretch_pct(float(dossier_b.bpm), t_bpm)

    cue_in = _pick_entry_cue(
        dossier_b,
        transition_bars=transition_bars,
        total_bars_b=bars_b,
        has_next_track=has_next_track,
    )
    if has_next_track and (int(cue_in.bar) + transition_bars) > bars_b:
        transition_bars = max(1, bars_b - int(cue_in.bar))

    cue_out = _pick_exit_cue(
        dossier_a,
        min_cue_out_bar=min_cue_out_bar,
        transition_bars=transition_bars,
        total_bars_a=bars_a,
        prefer_bass=True,
    )

    vocal_clash_risk = bool(cue_out.vocal_active and cue_in.vocal_active)
    base, fx_specs = _choose_combo(
        index=index,
        dossier_a=dossier_a,
        cue_out=cue_out,
        cue_in=cue_in,
        prev_combos=prev_combos or (),
        vocal_clash_risk=vocal_clash_risk,
    )

    # If chosen combo does not need Track A bass (e.g., DROP_CUT / DROP_TO_BREAKDOWN),
    # cue_out is still clean & vocal-free; if BASS_SWAP, cue_out already preferred bass.
    c_dist = camelot_distance(dossier_a.camelot, dossier_b.camelot)
    _, c_label = camelot_compatibility_score(dossier_a.camelot, dossier_b.camelot)
    notes = (
        f"Camelot {dossier_a.camelot}->{dossier_b.camelot} ({c_label}); "
        f"cue_out bar {cue_out.bar} ({cue_out.segment_label}) -> "
        f"cue_in bar {cue_in.bar} ({cue_in.segment_label})"
    )

    suggestions, hard_to_mix, hard_to_mix_reason = build_transition_suggestions(
        dossier_a,
        dossier_b,
        cue_out_bar=int(cue_out.bar),
        cue_in_bar=int(cue_in.bar),
        transition_bars=int(transition_bars),
        min_cue_out_bar=min_cue_out_bar,
        total_bars_a=bars_a,
        total_bars_b=bars_b,
        has_next_track=has_next_track,
    )

    return TransitionSpec(
        index=index,
        track_a_id=dossier_a.track_id,
        track_b_id=dossier_b.track_id,
        base_transition=base,
        fx_overlays=fx_specs,
        cue_out_bar=int(cue_out.bar),
        cue_in_bar=int(cue_in.bar),
        transition_bars=int(transition_bars),
        target_bpm=float(t_bpm),
        bpm_stretch_a_pct=float(s_a),
        bpm_stretch_b_pct=float(s_b),
        camelot_distance=int(c_dist),
        track_b_entry_mode=TrackBEntryMode.AT_TRANSITION_START,
        crossfader_curve=CrossfaderCurve.AUTO,
        crossfader_speed=CrossfaderSpeed.AUTO,
        crossfader_beats=None,
        notes=notes,
        director_source=PlanSource.AUTO_SCRIPT,
        hard_to_mix=hard_to_mix,
        hard_to_mix_reason=hard_to_mix_reason,
        suggestions=suggestions,
    )


def check_pair_compatibility(
    dossier_a: TrackDossier,
    dossier_b: TrackDossier,
    settings: DijaySettings | None = None,
) -> dict[str, Any]:
    """Evaluate Camelot harmonic compatibility, BPM stretch limits, and recommended transition."""
    cfg = settings or get_settings()
    bpm_a = float(dossier_a.bpm)
    bpm_b = float(dossier_b.bpm)
    bpm_delta_pct = abs(bpm_b - bpm_a) / max(bpm_a, 1e-6) * 100.0

    target_bpm, stretch_a, stretch_b, within_limit = choose_target_bpm(
        bpm_a, bpm_b, max_stretch_pct=cfg.max_bpm_stretch_pct
    )
    c_score, c_label = camelot_compatibility_score(dossier_a.camelot, dossier_b.camelot)
    c_dist = camelot_distance(dossier_a.camelot, dossier_b.camelot)

    rec = select_transition_spec(
        index=0,
        dossier_a=dossier_a,
        dossier_b=dossier_b,
        target_bpm=target_bpm,
        settings=cfg,
    )

    exit_cue = next(
        (c for c in dossier_a.clean_exit_cues if int(c.bar) == int(rec.cue_out_bar)),
        dossier_a.clean_exit_cues[0] if dossier_a.clean_exit_cues else None,
    )
    entry_cue = next(
        (c for c in dossier_b.clean_entry_cues if int(c.bar) == int(rec.cue_in_bar)),
        dossier_b.clean_entry_cues[0] if dossier_b.clean_entry_cues else None,
    )
    vocal_clash_risk = bool(
        (exit_cue.vocal_active if exit_cue else False)
        and (entry_cue.vocal_active if entry_cue else False)
    )

    reasons: list[str] = []
    if within_limit:
        reasons.append(
            f"BPM compatible ({bpm_a:.2f} -> {bpm_b:.2f}, stretches {stretch_a:+.2f}% / {stretch_b:+.2f}%)"
        )
    else:
        reasons.append(
            f"BPM stretch exceeds ±{cfg.max_bpm_stretch_pct:.1f}% limit "
            f"({stretch_a:+.2f}% / {stretch_b:+.2f}%)"
        )
    reasons.append(
        f"Camelot {dossier_a.camelot} -> {dossier_b.camelot}: {c_label} (score={c_score:.2f}, dist={c_dist})"
    )
    if vocal_clash_risk:
        reasons.append("Potential vocal overlap near best cues; use echo/cut separation")
    else:
        reasons.append("Vocal-safe downbeat cues available")
    kb_b1, vd_b1, _ = _segment_for_bar(dossier_b, 1)
    if kb_b1 < 0.45 or vd_b1 > 0.25:
        reasons.append(
            "Track B bar 1 opens with a quiet/vocal intro; consider track_b_entry_mode='start_zero_at_swap' or 'cue_in_at_swap'"
        )

    rec_curve, rec_speed, rec_beats = _recommend_crossfader(
        base=rec.base_transition,
        fx_overlays=rec.fx_overlays,
        c_dist=int(c_dist),
        transition_bars=int(rec.transition_bars),
        vocal_clash_risk=vocal_clash_risk,
    )

    return {
        "track_a_id": dossier_a.track_id,
        "track_b_id": dossier_b.track_id,
        "compatible": bool(within_limit),
        "camelot_a": dossier_a.camelot,
        "camelot_b": dossier_b.camelot,
        "camelot_distance": int(c_dist),
        "camelot_score": float(c_score),
        "camelot_label": c_label,
        "bpm_a": bpm_a,
        "bpm_b": bpm_b,
        "bpm_delta_pct": round(bpm_delta_pct, 4),
        "suggested_target_bpm": float(target_bpm),
        "stretch_a_pct": float(stretch_a),
        "stretch_b_pct": float(stretch_b),
        "vocal_clash_risk": vocal_clash_risk,
        "recommended_base_transition": rec.base_transition.value,
        "recommended_fx_overlays": [fx.model_dump(mode="json") for fx in rec.fx_overlays],
        "recommended_cue_out_bar": int(rec.cue_out_bar),
        "recommended_cue_in_bar": int(rec.cue_in_bar),
        "recommended_transition_bars": int(rec.transition_bars),
        "recommended_track_b_entry_mode": rec.track_b_entry_mode.value,
        "recommended_crossfader_curve": rec_curve.value,
        "recommended_crossfader_speed": rec_speed.value,
        "recommended_crossfader_beats": rec_beats,
        "reasons": reasons,
    }
