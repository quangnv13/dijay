"""Stage 4 Composable DJ Transitions (5 Base Presets + 0..2 FX Overlays across 4 Stems)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dijay.config import DijaySettings, get_settings
from dijay.mixer.fx import (
    apply_backspin,
    apply_bitcrush,
    apply_echo_freeze,
    apply_filter_sweep,
    apply_flanger_phaser,
    apply_loop_roll,
    apply_long_dub_echo,
    apply_micro_fades,
    apply_pitch_riser,
    apply_reverb_wash,
    apply_scratch_tone_play,
    apply_spiral_out,
    apply_trans_gate,
    apply_vinyl_brake,
    apply_vocal_echo_out,
    butter_hpf_f64,
    cosine_curves,
    cosine_fade_curve,
    crossfader_curves,
    equal_power_curves,
    generate_impact_downlifter,
    generate_pitched_snare_roll,
    generate_riser_build,
    svf_sweep_f64,
)
from dijay.mixer.sampler import mix_sampler_events_into_buffer
from dijay.mixer.stretch import (
    DEFAULT_SR,
    STEM_NAMES,
    ensure_stereo_f32,
    stretch_stems_to_bpm,
    validate_bpm_stretch,
)
from dijay.models import (
    BaseTransitionType,
    CrossfaderCurve,
    CrossfaderSpeed,
    FxOverlaySpec,
    FxOverlayType,
    SamplerAnchor,
    SamplerEventSpec,
    TrackBEntryMode,
    TransitionSpec,
)


@dataclass
class StemSet:
    """Validated 4-stem stereo float32 bundle with sample-length parity."""

    drums: np.ndarray
    bass: np.ndarray
    vocals: np.ndarray
    other: np.ndarray

    def validate(self) -> int:
        lengths: set[int] = set()
        for name in STEM_NAMES:
            arr = ensure_stereo_f32(getattr(self, name))
            setattr(self, name, arr)
            lengths.add(arr.shape[1])
        if len(lengths) != 1:
            raise ValueError(f"All 4 stems must have equal length, got {lengths}")
        return next(iter(lengths))

    def as_dict(self) -> dict[str, np.ndarray]:
        self.validate()
        return {
            "drums": self.drums,
            "bass": self.bass,
            "vocals": self.vocals,
            "other": self.other,
        }

    def copy(self) -> StemSet:
        return StemSet(
            drums=self.drums.copy(),
            bass=self.bass.copy(),
            vocals=self.vocals.copy(),
            other=self.other.copy(),
        )

    def mix(self) -> np.ndarray:
        self.validate()
        return np.ascontiguousarray(
            self.drums + self.bass + self.vocals + self.other, dtype=np.float32
        )

    @classmethod
    def from_mapping(cls, stems: Mapping[str, np.ndarray] | StemSet) -> StemSet:
        if isinstance(stems, StemSet):
            s = stems.copy()
            s.validate()
            return s
        validated = {k: ensure_stereo_f32(v) for k, v in stems.items()}
        if not validated:
            raise ValueError("Stems mapping cannot be empty")
        n = next(iter(validated.values())).shape[1]
        for k, v in validated.items():
            if v.shape[1] != n:
                raise ValueError(f"Stem '{k}' length {v.shape[1]} != {n}")

        def get_or_zero(name: str) -> np.ndarray:
            return validated[name].copy() if name in validated else np.zeros((2, n), dtype=np.float32)

        s = cls(
            drums=get_or_zero("drums"),
            bass=get_or_zero("bass"),
            vocals=get_or_zero("vocals"),
            other=get_or_zero("other"),
        )
        s.validate()
        return s


@dataclass
class TransitionRenderResult:
    """Rendered transition audio + isolated track/vocal buses for exact Auto-QC."""

    mixed: np.ndarray
    bus_a: np.ndarray
    bus_b: np.ndarray
    vocals_a: np.ndarray
    vocals_b: np.ndarray
    swap_sample: int
    beat_samples: list[int] = field(default_factory=list)
    downbeat_samples: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    beat_align_bus_a: np.ndarray | None = None
    drums_a: np.ndarray | None = None
    drums_b: np.ndarray | None = None
    xf_start_sample: int | None = None
    xf_end_sample: int | None = None
    resolved_crossfader_curve: str | None = None

    @property
    def audio(self) -> np.ndarray:
        return self.mixed

    @property
    def midpoint_sample(self) -> int:
        return self.swap_sample


def sub_cut_hpf(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    fc_hz: float = 180.0,
    order: int = 6,
) -> np.ndarray:
    """6th-order float64 Butterworth HPF at 180 Hz (>40 dB <120 Hz attenuation)."""
    return butter_hpf_f64(audio, cutoff_hz=fc_hz, sr=sr, order=order)


def compute_transition_grid(
    target_bpm: float,
    transition_bars: int,
    sr: int = DEFAULT_SR,
) -> tuple[int, int, list[int], list[int]]:
    """Compute `(overlap_n, beat_n, beat_samples, downbeat_samples)` deterministically."""
    bpm = float(target_bpm)
    if bpm <= 0.0:
        raise ValueError(f"target_bpm must be > 0, got {target_bpm}")
    bars = int(transition_bars)
    if bars < 1:
        raise ValueError(f"transition_bars must be >= 1, got {transition_bars}")
    beat_sec = 60.0 / bpm
    beat_n = max(16, int(round(beat_sec * sr)))
    total_beats = bars * 4
    overlap_n = max(64, int(round(total_beats * beat_sec * sr)))
    beat_samples = [
        min(overlap_n - 1, int(round(k * beat_sec * sr))) for k in range(total_beats)
    ]
    downbeat_samples = [beat_samples[k] for k in range(0, len(beat_samples), 4)]
    return overlap_n, beat_n, beat_samples, downbeat_samples


def compute_swap_sample(overlap_n: int, downbeat_samples: list[int] | None) -> int:
    """Compute the exact transition swap sample clamped to `[32, overlap_n - 32]`."""
    if overlap_n <= 64:
        return max(1, overlap_n // 2)
    swap_sample = (
        downbeat_samples[len(downbeat_samples) // 2]
        if downbeat_samples is not None and len(downbeat_samples) >= 2
        else overlap_n // 2
    )
    return max(32, min(overlap_n - 32, int(swap_sample)))


def resolve_crossfader_window(
    overlap_n: int,
    swap_sample: int,
    beat_n: int,
    fade_n: int,
    curve: CrossfaderCurve,
    speed: CrossfaderSpeed,
    crossfader_beats: float | None,
) -> tuple[int, int, CrossfaderCurve]:
    """
    Resolve `(xf_start_sample, xf_end_sample, resolved_curve)` within `[0, overlap_n]`.
    """
    if overlap_n <= 2:
        return 0, max(1, overlap_n), CrossfaderCurve.EQUAL_POWER

    sw = max(1, min(overlap_n - 1, int(swap_sample)))

    if speed != CrossfaderSpeed.AUTO:
        eff_speed = speed
    elif crossfader_beats is not None:
        eff_speed = CrossfaderSpeed.MEDIUM
    elif curve == CrossfaderCurve.SHARP_CUT:
        eff_speed = CrossfaderSpeed.INSTANT
    elif curve == CrossfaderCurve.FAST_SLAM:
        eff_speed = CrossfaderSpeed.SLAM
    elif curve == CrossfaderCurve.SMOOTH_COSINE:
        eff_speed = CrossfaderSpeed.SLOW
    elif curve != CrossfaderCurve.AUTO:
        eff_speed = CrossfaderSpeed.MEDIUM
    else:
        eff_speed = CrossfaderSpeed.SLOW

    if curve != CrossfaderCurve.AUTO:
        resolved_curve = curve
    elif eff_speed in (CrossfaderSpeed.SLOW, CrossfaderSpeed.MEDIUM):
        resolved_curve = CrossfaderCurve.EQUAL_POWER
    elif eff_speed in (CrossfaderSpeed.FAST, CrossfaderSpeed.SLAM):
        resolved_curve = CrossfaderCurve.FAST_SLAM
    elif eff_speed == CrossfaderSpeed.INSTANT:
        resolved_curve = CrossfaderCurve.SHARP_CUT
    else:
        resolved_curve = CrossfaderCurve.EQUAL_POWER

    if crossfader_beats is not None:
        win = max(min(overlap_n, 64), min(overlap_n, int(round(float(crossfader_beats) * beat_n))))
        if eff_speed in (CrossfaderSpeed.SLAM, CrossfaderSpeed.INSTANT) and win <= sw:
            xf_end = sw
            xf_start = max(0, xf_end - win)
        else:
            xf_start = max(0, min(overlap_n - win, sw - win // 2))
            xf_end = min(overlap_n, xf_start + win)
    elif eff_speed == CrossfaderSpeed.SLOW:
        xf_start, xf_end = 0, overlap_n
    elif eff_speed == CrossfaderSpeed.MEDIUM:
        win = min(overlap_n, max(2, 8 * beat_n))
        xf_start = max(0, min(overlap_n - win, sw - win // 2))
        xf_end = xf_start + win
    elif eff_speed == CrossfaderSpeed.FAST:
        win = min(overlap_n, max(2, 2 * beat_n))
        xf_start = max(0, min(overlap_n - win, sw - win // 2))
        xf_end = xf_start + win
    elif eff_speed == CrossfaderSpeed.SLAM:
        win = min(sw, max(min(sw, 4 * fade_n), int(round(0.5 * beat_n))))
        xf_start = max(0, sw - win)
        xf_end = sw
    elif eff_speed == CrossfaderSpeed.INSTANT:
        win = min(sw, max(min(sw, 64), int(round(1.5 * fade_n))))
        xf_start = max(0, sw - win)
        xf_end = sw
    else:
        xf_start, xf_end = 0, overlap_n

    if xf_end <= xf_start:
        xf_start = max(0, min(overlap_n - 2, xf_start))
        xf_end = min(overlap_n, xf_start + 2)

    return int(xf_start), int(xf_end), resolved_curve


def _fit_stems_length(stems: StemSet, target_len: int, sr: int, fade_short: bool = True) -> StemSet:
    """Trim or safely fade-and-zero-pad stems to exact `target_len` samples."""
    n = stems.validate()
    if n == target_len:
        return stems

    out = {}
    for name, arr in stems.as_dict().items():
        if n > target_len:
            out[name] = np.ascontiguousarray(arr[:, :target_len], dtype=np.float32)
        else:
            buf = arr.copy()
            if fade_short and n > 32:
                fn = min(n // 2, max(16, int(round(0.015 * sr))))
                buf[:, -fn:] *= cosine_fade_curve(fn, fade_in=False)
            pad = np.zeros((2, target_len - n), dtype=np.float32)
            out[name] = np.ascontiguousarray(np.concatenate([buf, pad], axis=1), dtype=np.float32)
    return StemSet.from_mapping(out)


def _apply_region_crossfade(
    dry: np.ndarray,
    wet: np.ndarray,
    start: int,
    end: int,
    fade_n: int,
    *,
    fade_out_tail: bool = True,
) -> np.ndarray:
    """Crossfade `dry -> wet` across `[start, end)` with `fade_n`-sample edges."""
    n = dry.shape[1]
    s = max(0, min(n, start))
    e = max(s, min(n, end))
    if e <= s:
        return dry
    out = dry.copy()
    seg = wet[:, s:e].copy()
    fn = min(fade_n, (e - s) // 3)
    if fn > 1:
        f_out, f_in = cosine_curves(fn)
        seg[:, :fn] = dry[:, s : s + fn] * f_out + seg[:, :fn] * f_in
        if fade_out_tail:
            seg[:, -fn:] = dry[:, e - fn : e] * f_in + seg[:, -fn:] * f_out
    out[:, s:e] = seg
    return out


def render_transition(
    stems_a: Mapping[str, np.ndarray] | StemSet,
    stems_b: Mapping[str, np.ndarray] | StemSet,
    spec: TransitionSpec,
    *,
    bpm_a: float | None = None,
    bpm_b: float | None = None,
    sr: int = DEFAULT_SR,
    settings: DijaySettings | None = None,
    micro_fade_ms: float | None = None,
    already_stretched: bool = False,
    project_root: Path | None = None,
) -> TransitionRenderResult:
    """
    Render a composable transition combining 1 of 5 `BaseTransitionType` presets
    with 0..2 `FxOverlaySpec` processors across 4 stems (`drums`, `bass`, `vocals`, `other`).
    """
    if len(spec.fx_overlays) > 2:
        raise ValueError(f"TransitionSpec supports at most 2 fx_overlays, got {len(spec.fx_overlays)}")

    target_bpm = float(spec.target_bpm)
    if target_bpm <= 0.0:
        raise ValueError(f"target_bpm must be > 0, got {spec.target_bpm}")
    if int(spec.transition_bars) < 1:
        raise ValueError(f"transition_bars must be >= 1, got {spec.transition_bars}")
    if int(spec.cue_out_bar) < 1 or int(spec.cue_in_bar) < 1:
        raise ValueError(
            f"cue_out_bar and cue_in_bar must be >= 1, got ({spec.cue_out_bar}, {spec.cue_in_bar})"
        )
    if bpm_a is not None and float(bpm_a) <= 0.0:
        raise ValueError(f"bpm_a must be > 0, got {bpm_a}")
    if bpm_b is not None and float(bpm_b) <= 0.0:
        raise ValueError(f"bpm_b must be > 0, got {bpm_b}")

    cfg = settings or get_settings()
    fade_ms = float(cfg.micro_fade_ms if micro_fade_ms is None else micro_fade_ms)
    warnings: list[str] = []

    sa = StemSet.from_mapping(stems_a)
    sb = StemSet.from_mapping(stems_b)
    len_a = sa.validate()
    len_b = sb.validate()
    if len_a <= 0 or len_b <= 0:
        raise ValueError(f"Stems must have non-zero length (> 0), got track_a={len_a}, track_b={len_b}")

    overlap_n, beat_n, beat_samples, downbeat_samples = compute_transition_grid(
        target_bpm, int(spec.transition_bars), sr=sr
    )

    if not already_stretched and bpm_a is not None and bpm_b is not None:
        _, wa = validate_bpm_stretch(bpm_a, target_bpm, settings=cfg)
        _, wb = validate_bpm_stretch(bpm_b, target_bpm, settings=cfg)
        warnings.extend(wa)
        warnings.extend(wb)
        sa_dict, _ = stretch_stems_to_bpm(sa.as_dict(), sr, bpm_a, target_bpm, settings=cfg)
        sb_dict, _ = stretch_stems_to_bpm(sb.as_dict(), sr, bpm_b, target_bpm, settings=cfg)
        sa = StemSet.from_mapping(sa_dict)
        sb = StemSet.from_mapping(sb_dict)
    else:
        # Validate recorded stretch percentages if provided
        for pct in (spec.bpm_stretch_a_pct, spec.bpm_stretch_b_pct):
            if abs(pct) > cfg.max_bpm_stretch_pct + 1e-6:
                raise ValueError(
                    f"Recorded stretch {pct:+.2f}% exceeds ±{cfg.max_bpm_stretch_pct:.1f}% limit"
                )
            if abs(pct) >= cfg.warn_bpm_stretch_pct - 1e-6:
                warnings.append(f"Stretch {pct:+.2f}% reaches warning threshold")

    sa = _fit_stems_length(sa, overlap_n, sr=sr, fade_short=True)
    sb = _fit_stems_length(sb, overlap_n, sr=sr, fade_short=True)

    swap_sample = compute_swap_sample(overlap_n, downbeat_samples)

    fade_n = min(
        max(16, int(round(fade_ms * sr / 1000.0))),
        max(16, swap_sample // 3),
        max(16, (overlap_n - swap_sample) // 3),
    )

    entry_mode = spec.track_b_entry_mode
    is_at_swap = entry_mode != TrackBEntryMode.AT_TRANSITION_START
    is_legacy_xf = (
        spec.crossfader_curve == CrossfaderCurve.AUTO
        and spec.crossfader_speed == CrossfaderSpeed.AUTO
        and spec.crossfader_beats is None
    )

    xf_start: int | None = None
    xf_end: int | None = None
    resolved_cf_curve_str: str | None = None
    env_a_xf: np.ndarray | None = None
    env_b_xf: np.ndarray | None = None
    if not is_legacy_xf:
        xf_start, xf_end, resolved_cf_curve = resolve_crossfader_window(
            overlap_n=overlap_n,
            swap_sample=swap_sample,
            beat_n=beat_n,
            fade_n=fade_n,
            curve=spec.crossfader_curve,
            speed=spec.crossfader_speed,
            crossfader_beats=spec.crossfader_beats,
        )
        resolved_cf_curve_str = resolved_cf_curve.value
        cf_out, cf_in = crossfader_curves(max(2, xf_end - xf_start), resolved_cf_curve)
        env_a_xf = np.zeros(overlap_n, dtype=np.float32)
        env_a_xf[:xf_start] = 1.0
        env_a_xf[xf_start:xf_end] = cf_out
        env_b_xf = np.zeros(overlap_n, dtype=np.float32)
        env_b_xf[xf_start:xf_end] = cf_in
        env_b_xf[xf_end:] = 1.0

    fx_types = [fx.fx_type for fx in spec.fx_overlays]
    fx_map: dict[FxOverlayType, FxOverlaySpec] = {fx.fx_type: fx for fx in spec.fx_overlays}
    has_brake_or_spin = (
        FxOverlayType.VINYL_BRAKE in fx_map or FxOverlayType.BACKSPIN in fx_map
    )

    # ------------------------------------------------------------------
    # Step 1: Pre-Exit / Mid-Window FX Sculpting on Track A Stems
    # ------------------------------------------------------------------
    a_drums = sa.drums.copy()
    a_drums_clean = sa.drums.copy()
    a_bass = sa.bass.copy()
    a_vocals = sa.vocals.copy()
    a_other = sa.other.copy()

    # Apply pre-swap sculpting FX cleanly before base crossfades
    if FxOverlayType.LOOP_ROLL in fx_map:
        fx_spec = fx_map[FxOverlayType.LOOP_ROLL]
        roll_beats = float(fx_spec.params.get("total_beats", min(4.0, swap_sample / float(beat_n))))
        roll_n = min(swap_sample, max(16, int(round(roll_beats * beat_n))))
        r0 = swap_sample - roll_n
        # Support anchor_sample (backward-compatible [r0, swap_sample)-relative or transition-relative)
        # as well as optional anchor_beat / anchor_bar coordinates.
        max_anchor = max(0, roll_n - beat_n)
        if "anchor_sample" in fx_spec.params:
            raw_anchor = int(fx_spec.params["anchor_sample"])
            if raw_anchor >= roll_n and r0 <= raw_anchor < swap_sample:
                raw_anchor -= r0
            anchor_rel = max(0, min(raw_anchor, max_anchor))
        elif "anchor_beat" in fx_spec.params:
            raw_beat_samp = int(round(float(fx_spec.params["anchor_beat"]) * beat_n))
            if raw_beat_samp >= roll_n and r0 <= raw_beat_samp < swap_sample:
                raw_beat_samp -= r0
            anchor_rel = max(0, min(raw_beat_samp, max_anchor))
        elif "anchor_bar" in fx_spec.params:
            raw_bar_samp = int(round(float(fx_spec.params["anchor_bar"]) * 4.0 * beat_n))
            if raw_bar_samp >= roll_n and r0 <= raw_bar_samp < swap_sample:
                raw_bar_samp -= r0
            anchor_rel = max(0, min(raw_bar_samp, max_anchor))
        else:
            anchor_rel = 0
        for stem_arr_name, target_arr in (
            ("drums", a_drums),
            ("other", a_other),
            ("vocals", a_vocals),
        ):
            rolled = apply_loop_roll(
                target_arr[:, r0:swap_sample],
                sr=sr,
                bpm=target_bpm,
                anchor_sample=anchor_rel,
                subdivisions=tuple(fx_spec.params.get("subdivisions", (1.0, 0.5, 0.25, 0.125))),
                total_beats=roll_n / float(beat_n),
                hpf_start_hz=float(fx_spec.params.get("hpf_start_hz", 80.0)),
                hpf_end_hz=float(fx_spec.params.get("hpf_end_hz", 1800.0)),
                micro_fade_ms=fade_ms,
            )
            if rolled.shape[1] != roll_n:
                rolled = rolled[:, :roll_n] if rolled.shape[1] > roll_n else np.pad(
                    rolled, ((0, 0), (0, roll_n - rolled.shape[1]))
                )
            updated = _apply_region_crossfade(
                target_arr,
                np.concatenate([target_arr[:, :r0], rolled, target_arr[:, swap_sample:]], axis=1),
                r0,
                swap_sample,
                fade_n,
                fade_out_tail=False,
            )
            updated[:, swap_sample:] = 0.0
            if stem_arr_name == "drums":
                a_drums = updated
            elif stem_arr_name == "other":
                a_other = updated
            else:
                a_vocals = updated

    if FxOverlayType.TRANS_GATE in fx_map:
        fx_spec = fx_map[FxOverlayType.TRANS_GATE]
        gate_beats = float(fx_spec.params.get("gate_beats", min(4.0, swap_sample / float(beat_n))))
        gate_n = min(swap_sample, max(16, int(round(gate_beats * beat_n))))
        g0 = swap_sample - gate_n
        sub_val = fx_spec.params.get("subdivision_beats", fx_spec.params.get("subdivision", 0.5))
        for is_other in (True, False):
            arr = a_other if is_other else a_vocals
            gated_seg = apply_trans_gate(
                arr[:, g0:swap_sample],
                sr=sr,
                bpm=target_bpm,
                subdivision_beats=sub_val,
                depth=float(fx_spec.params.get("depth", 0.92)),
                duty_cycle=float(fx_spec.params.get("duty_cycle", 0.5)),
                edge_ms=float(fx_spec.params.get("edge_ms", 6.0)),
            )
            gated_seg = apply_micro_fades(gated_seg, fade_in_ms=0.0, fade_out_ms=fade_ms, sr=sr)
            full_wet = arr.copy()
            full_wet[:, g0:swap_sample] = gated_seg
            updated = _apply_region_crossfade(
                arr, full_wet, g0, swap_sample, fade_n, fade_out_tail=False
            )
            updated[:, swap_sample:] = 0.0
            if is_other:
                a_other = updated
            else:
                a_vocals = updated

    if FxOverlayType.REVERB_WASH in fx_map:
        fx_spec = fx_map[FxOverlayType.REVERB_WASH]
        wash_beats = float(fx_spec.params.get("wash_beats", min(4.0, swap_sample / float(beat_n))))
        wash_n = min(swap_sample, max(16, int(round(wash_beats * beat_n))))
        w0 = swap_sample - wash_n
        cut_at_swap = (
            spec.base_transition
            in (
                BaseTransitionType.DROP_CUT,
                BaseTransitionType.DROP_TO_BREAKDOWN,
            )
            or (xf_end is not None and xf_end <= swap_sample)
        )
        for is_other in (True, False):
            arr = a_other if is_other else a_vocals
            w1 = swap_sample if (cut_at_swap or not is_other) else overlap_n
            washed_seg = apply_reverb_wash(
                arr[:, w0:w1],
                sr=sr,
                bpm=target_bpm,
                wet_start=float(fx_spec.params.get("wet_start", 0.10)),
                wet_end=float(fx_spec.params.get("wet_end", 0.85)),
                hpf_end_hz=float(fx_spec.params.get("hpf_end_hz", 600.0)),
                room_size=float(fx_spec.params.get("room_size", 0.88)),
                cut_fade_ms=fade_ms,
            )
            full_wet = arr.copy()
            full_wet[:, w0:w1] = washed_seg
            updated = _apply_region_crossfade(
                arr, full_wet, w0, w1, fade_n, fade_out_tail=False
            )
            if w1 < overlap_n:
                updated[:, w1:] = 0.0
            if is_other:
                a_other = updated
            else:
                a_vocals = updated

    if FxOverlayType.FILTER_SWEEP in fx_map:
        fx_spec = fx_map[FxOverlayType.FILTER_SWEEP]
        direction = fx_spec.params.get("direction", "hpf_up")
        is_pre_swap = (
            spec.base_transition
            in (
                BaseTransitionType.DROP_CUT,
                BaseTransitionType.DROP_TO_BREAKDOWN,
            )
            or (xf_end is not None and xf_end <= swap_sample)
        )
        if is_pre_swap:
            s0 = max(0, swap_sample - min(swap_sample, 4 * beat_n))
            s1 = swap_sample
        else:
            s0 = swap_sample
            s1 = overlap_n
        if s1 - s0 > 32:
            block_sz = max(16, int(cfg.svf_block_size))
            sweep_defaults = {
                "hpf_up": ("high", 30.0, 2200.0),
                "hpf_down": ("high", 2200.0, 30.0),
                "lpf_down": ("low", 18000.0, 300.0),
                "lpf_up": ("low", 300.0, 18000.0),
                "bpf_up": ("band", 250.0, 4500.0),
                "bpf_down": ("band", 4500.0, 250.0),
            }
            for name in ("drums", "other", "vocals"):
                arr = a_drums if name == "drums" else (a_other if name == "other" else a_vocals)
                if (
                    spec.base_transition == BaseTransitionType.DROP_TO_BREAKDOWN
                    and name == "other"
                    and overlap_n > swap_sample
                    and not (xf_end is not None and xf_end <= swap_sample)
                ):
                    btype, def_s, def_e = sweep_defaults.get(direction, ("high", 30.0, 2200.0))
                    raw_f0 = fx_spec.params.get("fc_start")
                    raw_f1 = fx_spec.params.get("fc_end")
                    f0 = max(20.0, float(raw_f0 if raw_f0 is not None else def_s))
                    f1 = max(20.0, float(raw_f1 if raw_f1 is not None else def_e))
                    n_pre_b = max(1, int(np.ceil((swap_sample - s0) / float(block_sz))))
                    n_post_b = max(1, int(np.ceil((overlap_n - s0) / float(block_sz))) - n_pre_b)
                    fc_curve = np.concatenate(
                        [np.geomspace(f0, f1, n_pre_b), np.full(n_post_b, f1, dtype=np.float64)]
                    )
                    swept_ext = svf_sweep_f64(
                        arr[:, s0:overlap_n],
                        sr=sr,
                        btype=btype,
                        fc_curve_hz=fc_curve,
                        q=float(fx_spec.params.get("q", 1.2)),
                        block_size=block_sz,
                    )
                    full_wet = arr.copy()
                    full_wet[:, s0:overlap_n] = swept_ext
                    updated = _apply_region_crossfade(
                        arr, full_wet, s0, overlap_n, fade_n, fade_out_tail=False
                    )
                else:
                    swept = apply_filter_sweep(
                        arr[:, s0:s1],
                        sr=sr,
                        bpm=target_bpm,
                        direction=direction,
                        fc_start=fx_spec.params.get("fc_start"),
                        fc_end=fx_spec.params.get("fc_end"),
                        q=float(fx_spec.params.get("q", 1.2)),
                        block_size=block_sz,
                        dry_wet_fade_ms=fade_ms,
                    )
                    full_wet = arr.copy()
                    full_wet[:, s0:s1] = swept
                    updated = _apply_region_crossfade(
                        arr, full_wet, s0, s1, fade_n, fade_out_tail=False
                    )
                if name == "drums":
                    a_drums = updated
                elif name == "other":
                    a_other = updated
                else:
                    a_vocals = updated

    if FxOverlayType.FLANGER_PHASER in fx_map:
        fx_spec = fx_map[FxOverlayType.FLANGER_PHASER]
        s0 = max(0, swap_sample - min(swap_sample, 4 * beat_n))
        s1 = swap_sample
        if s1 - s0 > 32:
            mode_fp = str(fx_spec.params.get("mode", "flanger"))
            default_fb = 0.80 if mode_fp == "jet" else 0.65
            # Strictly exclude a_bass so sub-bass phase and low-end punch remain intact
            for name in ("drums", "other", "vocals"):
                arr = a_drums if name == "drums" else (a_other if name == "other" else a_vocals)
                mod_seg = apply_flanger_phaser(
                    arr[:, s0:s1],
                    sr=sr,
                    bpm=target_bpm,
                    mode=mode_fp,  # type: ignore[arg-type]
                    cycle_bars=float(fx_spec.params.get("cycle_bars", 2.0)),
                    rate_hz=(
                        float(fx_spec.params["rate_hz"])
                        if fx_spec.params.get("rate_hz") is not None
                        else None
                    ),
                    depth=float(fx_spec.params.get("depth", 0.75)),
                    feedback=float(fx_spec.params.get("feedback", default_fb)),
                    centre_frequency_hz=float(fx_spec.params.get("centre_frequency_hz", 1200.0)),
                    mix=float(fx_spec.params.get("mix", 0.65)),
                    hpf_hz=float(fx_spec.params.get("hpf_hz", 120.0)),
                    micro_fade_ms=fade_ms,
                )
                full_wet = arr.copy()
                full_wet[:, s0:s1] = mod_seg
                updated = _apply_region_crossfade(arr, full_wet, s0, s1, fade_n, fade_out_tail=False)
                if name == "drums":
                    a_drums = updated
                elif name == "other":
                    a_other = updated
                else:
                    a_vocals = updated

    if FxOverlayType.BITCRUSH in fx_map:
        fx_spec = fx_map[FxOverlayType.BITCRUSH]
        s0 = max(0, swap_sample - min(swap_sample, 4 * beat_n))
        s1 = swap_sample
        if s1 - s0 > 32:
            # Strictly exclude a_bass so sub-bass phase and low-end punch remain intact
            for name in ("drums", "other", "vocals"):
                arr = a_drums if name == "drums" else (a_other if name == "other" else a_vocals)
                crushed_seg = apply_bitcrush(
                    arr[:, s0:s1],
                    sr=sr,
                    bpm=target_bpm,
                    bit_depth=float(fx_spec.params.get("bit_depth", 6.0)),
                    downsample_factor=float(fx_spec.params.get("downsample_factor", 4.0)),
                    mix=float(fx_spec.params.get("mix", 0.75)),
                    sweep=bool(fx_spec.params.get("sweep", True)),
                    micro_fade_ms=fade_ms,
                )
                full_wet = arr.copy()
                full_wet[:, s0:s1] = crushed_seg
                updated = _apply_region_crossfade(arr, full_wet, s0, s1, fade_n, fade_out_tail=False)
                if name == "drums":
                    a_drums = updated
                elif name == "other":
                    a_other = updated
                else:
                    a_vocals = updated

    if FxOverlayType.SCRATCH_TONE_PLAY in fx_map:
        fx_spec = fx_map[FxOverlayType.SCRATCH_TONE_PLAY]
        sc_mode = str(fx_spec.params.get("mode", "baby_scratch"))
        sc_beats = float(fx_spec.params.get("scratch_beats", min(4.0, swap_sample / float(beat_n))))
        sc_n = min(swap_sample, max(32, int(round(sc_beats * beat_n))))
        s0 = swap_sample - sc_n
        if swap_sample - s0 > 32:
            target_names = (
                ("other", "vocals")
                if sc_mode == "tone_play"
                else ("drums", "other", "vocals")
            )
            for name in target_names:
                arr = a_drums if name == "drums" else (a_other if name == "other" else a_vocals)
                sc_seg = apply_scratch_tone_play(
                    arr[:, s0:swap_sample],
                    sr=sr,
                    bpm=target_bpm,
                    mode=sc_mode,  # type: ignore[arg-type]
                    scratch_beats=sc_n / float(beat_n),
                    subdivision_beats=float(fx_spec.params.get("subdivision_beats", 0.5)),
                    pitch_pattern=tuple(fx_spec.params.get("pitch_pattern", (0.0, 2.0, 4.0, 7.0))),
                    speed_depth=float(fx_spec.params.get("speed_depth", 1.8)),
                    micro_fade_ms=fade_ms,
                )
                full_wet = arr.copy()
                full_wet[:, s0:swap_sample] = sc_seg
                updated = _apply_region_crossfade(
                    arr, full_wet, s0, swap_sample, fade_n, fade_out_tail=False
                )
                updated[:, swap_sample:] = 0.0
                if name == "drums":
                    a_drums = updated
                elif name == "other":
                    a_other = updated
                else:
                    a_vocals = updated
            # Duck a_bass cleanly across [s0, swap_sample) and silence at swap_sample
            fn_b = min(fade_n, sc_n)
            if fn_b > 1:
                a_bass[:, s0 : s0 + fn_b] *= cosine_fade_curve(fn_b, fade_in=False)
                a_bass[:, s0 + fn_b :] = 0.0
            else:
                a_bass[:, s0:] = 0.0

    # ------------------------------------------------------------------
    # Step 2: 5 Composable Base Transition Routing & Envelopes
    # ------------------------------------------------------------------
    b_drums = sb.drums.copy()
    b_bass = sb.bass.copy()
    b_vocals = sb.vocals.copy()
    b_other = sb.other.copy()

    # Precompute 180 Hz 6th-order Butterworth HPF stems for clean bass swaps
    a_drums_hp = sub_cut_hpf(a_drums, sr=sr, fc_hz=180.0, order=6)
    a_drums_modified = any(
        t in fx_map
        for t in (
            FxOverlayType.LOOP_ROLL,
            FxOverlayType.FILTER_SWEEP,
            FxOverlayType.FLANGER_PHASER,
            FxOverlayType.BITCRUSH,
            FxOverlayType.SCRATCH_TONE_PLAY,
        )
    )
    a_drums_clean_hp = (
        a_drums_hp
        if not a_drums_modified
        else sub_cut_hpf(a_drums_clean, sr=sr, fc_hz=180.0, order=6)
    )
    a_other_hp = sub_cut_hpf(a_other, sr=sr, fc_hz=180.0, order=6)
    b_drums_hp = sub_cut_hpf(b_drums, sr=sr, fc_hz=180.0, order=6)
    b_other_hp = sub_cut_hpf(b_other, sr=sr, fc_hz=180.0, order=6)

    def _build_bass_swap_tracks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Core bass-swap stem envelopes shared by bass_swap, virtual_extended_mix, vocal_bridge."""
        # Swap zone centered near swap_sample: A's <120Hz ends completely at swap_sample + fade_n//2
        sw_start = max(0, swap_sample - fade_n)
        sw_end = min(overlap_n, swap_sample + max(4, fade_n // 4))
        sw_len = max(2, sw_end - sw_start)
        c_out, c_in = cosine_curves(sw_len)

        # Track A bass: 1 -> 0 ending cleanly at swap_sample
        env_a_bass = np.zeros(overlap_n, dtype=np.float32)
        env_a_bass[:sw_start] = 1.0
        env_a_bass[sw_start:sw_end] = c_out

        # Track B bass: 0 -> 1 rising cleanly across swap window
        env_b_bass = np.zeros(overlap_n, dtype=np.float32)
        env_b_bass[sw_start:sw_end] = c_in
        env_b_bass[sw_end:] = 1.0

        # Track A drums+other: dry -> 180Hz HPF at swap, then equal-power fade-out [swap_sample, overlap_n)
        a_do_dry = a_drums + a_other
        a_do_hp = a_drums_hp + a_other_hp
        a_do = a_do_dry.copy()
        a_do[:, sw_start:sw_end] = a_do_dry[:, sw_start:sw_end] * c_out + a_do_hp[:, sw_start:sw_end] * c_in
        a_do[:, sw_end:] = a_do_hp[:, sw_end:]

        a_drums_sw = a_drums_clean.copy()
        a_drums_sw[:, sw_start:sw_end] = (
            a_drums_clean[:, sw_start:sw_end] * c_out + a_drums_clean_hp[:, sw_start:sw_end] * c_in
        )
        a_drums_sw[:, sw_end:] = a_drums_clean_hp[:, sw_end:]

        # Equal-power gain: steady 1.0 before swap, gentle ramp to 0.707 right at swap, 0.707->0 after
        ep_out, ep_in = equal_power_curves(max(2, overlap_n - swap_sample))
        env_a_do = np.ones(overlap_n, dtype=np.float32)
        env_a_do[swap_sample:] = ep_out

        # Track B drums+other: HPF'd rising 0 -> 0.707 in [0, swap_sample), full dry from swap_end onward
        b_do_dry = b_drums + b_other
        b_do_hp = b_drums_hp + b_other_hp
        b_do = b_do_dry.copy()
        b_do[:, :sw_start] = b_do_hp[:, :sw_start]
        b_do[:, sw_start:sw_end] = b_do_hp[:, sw_start:sw_end] * c_out + b_do_dry[:, sw_start:sw_end] * c_in

        b_drums_sw = b_drums.copy()
        b_drums_sw[:, :sw_start] = b_drums_hp[:, :sw_start]
        b_drums_sw[:, sw_start:sw_end] = (
            b_drums_hp[:, sw_start:sw_end] * c_out + b_drums[:, sw_start:sw_end] * c_in
        )

        _, ep_b_pre = equal_power_curves(max(2, swap_sample))
        env_b_do = np.ones(overlap_n, dtype=np.float32)
        env_b_do[:swap_sample] = ep_b_pre * 0.70710677
        if sw_len > 1:
            env_b_do[sw_start:sw_end] = env_b_do[sw_start:sw_end] * c_out + 1.0 * c_in

        if env_a_xf is not None and xf_end is not None and xf_end <= swap_sample:
            env_a_bass_out = np.minimum(env_a_bass, env_a_xf)
        else:
            env_a_bass_out = env_a_bass
        if (
            not is_at_swap
            and env_b_xf is not None
            and xf_end is not None
            and xf_end <= swap_sample
        ):
            env_b_bass_out = np.minimum(env_b_bass, env_b_xf)
        else:
            env_b_bass_out = env_b_bass
        env_a_do_out = env_a_do if env_a_xf is None else env_a_xf
        env_b_do_out = env_b_do if (is_at_swap or env_b_xf is None) else env_b_xf

        ba_no_vox = a_do * env_a_do_out[None, :] + a_bass * env_a_bass_out[None, :]
        bb_no_vox = b_do * env_b_do_out[None, :] + b_bass * env_b_bass_out[None, :]
        da_bus = (a_drums_sw * env_a_do_out[None, :]).astype(np.float32)
        db_bus = (b_drums_sw * env_b_do_out[None, :]).astype(np.float32)
        return ba_no_vox, bb_no_vox, da_bus, db_bus

    base = spec.base_transition

    if base == BaseTransitionType.BASS_SWAP:
        ba_inst, bb_inst, drums_a_bus, drums_b_bus = _build_bass_swap_tracks()
        # Non-overlapping vocals: A fades out by swap_sample; B enters at swap_sample (or +2 beats if echo)
        v_a_end = swap_sample
        v_a_fade_start = max(0, v_a_end - min(2 * beat_n, swap_sample))
        env_va = np.zeros(overlap_n, dtype=np.float32)
        env_va[:v_a_fade_start] = 1.0
        if v_a_end > v_a_fade_start:
            env_va[v_a_fade_start:v_a_end] = cosine_fade_curve(v_a_end - v_a_fade_start, fade_in=False)

        b_vox_delay = 2 * beat_n if (FxOverlayType.VOCAL_ECHO_OUT in fx_map and overlap_n - swap_sample >= 4 * beat_n) else 0
        v_b_start = min(overlap_n - fade_n, swap_sample + b_vox_delay)
        env_vb = np.zeros(overlap_n, dtype=np.float32)
        vb_fn = min(fade_n, max(2, overlap_n - v_b_start))
        env_vb[v_b_start : v_b_start + vb_fn] = cosine_fade_curve(vb_fn, fade_in=True)
        env_vb[v_b_start + vb_fn :] = 1.0

        if env_a_xf is not None:
            env_va = np.minimum(env_va, env_a_xf)
        if env_b_xf is not None and not is_at_swap:
            env_vb = np.minimum(env_vb, env_b_xf)

        vocals_a = a_vocals * env_va[None, :]
        vocals_b = b_vocals * env_vb[None, :]

    elif base == BaseTransitionType.DROP_CUT:
        if env_a_xf is not None and env_b_xf is not None:
            env_a = env_a_xf
            env_b = env_b_xf
        else:
            cut_e = swap_sample
            cut_s = max(0, cut_e - fade_n)
            c_out, c_in = cosine_curves(max(2, cut_e - cut_s))
            env_a = np.zeros(overlap_n, dtype=np.float32)
            env_a[:cut_s] = 1.0
            env_a[cut_s:cut_e] = c_out
            env_b = np.zeros(overlap_n, dtype=np.float32)
            env_b[cut_s:cut_e] = c_in
            env_b[cut_e:] = 1.0

        ba_inst = (a_drums + a_bass + a_other) * env_a[None, :]
        bb_inst = (b_drums + b_bass + b_other) * env_b[None, :]
        drums_a_bus = (a_drums_clean * env_a[None, :]).astype(np.float32)
        drums_b_bus = (b_drums * env_b[None, :]).astype(np.float32)
        vocals_a = a_vocals * env_a[None, :]
        vocals_b = b_vocals * env_b[None, :]

    elif base == BaseTransitionType.VIRTUAL_EXTENDED_MIX:
        ba_inst, bb_inst, drums_a_bus, drums_b_bus = _build_bass_swap_tracks()
        # A vocals fade out early so B's instrumental plays cleanly as an extended intro
        va_cut = min(swap_sample, max(fade_n, swap_sample // 2))
        env_va = np.zeros(overlap_n, dtype=np.float32)
        if va_cut > fade_n:
            env_va[: va_cut - fade_n] = 1.0
            env_va[va_cut - fade_n : va_cut] = cosine_fade_curve(fade_n, fade_in=False)
        if env_a_xf is not None:
            env_va = np.minimum(env_va, env_a_xf)
        vocals_a = a_vocals * env_va[None, :]

        # B vocals strictly muted until the final fade_n of overlap (or last beat)
        vb_open = max(swap_sample, overlap_n - fade_n)
        env_vb = np.zeros(overlap_n, dtype=np.float32)
        vb_len = overlap_n - vb_open
        if vb_len > 1:
            env_vb[vb_open:] = cosine_fade_curve(vb_len, fade_in=True)
        if env_b_xf is not None and not is_at_swap:
            env_vb = np.minimum(env_vb, env_b_xf)
        vocals_b = b_vocals * env_vb[None, :]

    elif base == BaseTransitionType.VOCAL_BRIDGE_MASHUP:
        ba_inst, bb_inst, drums_a_bus, drums_b_bus = _build_bass_swap_tracks()
        # Track A vocals ride across Track B's groove up to phrase_end (150 Hz HPF for clarity)
        a_voc_hp = butter_hpf_f64(a_vocals, cutoff_hz=150.0, sr=sr, order=4)
        phrase_end = min(overlap_n - 2 * fade_n, max(swap_sample + fade_n, int(round(0.75 * overlap_n))))
        env_va = np.zeros(overlap_n, dtype=np.float32)
        env_va[: max(0, phrase_end - fade_n)] = 1.0
        fn_v = min(fade_n, phrase_end)
        if fn_v > 1:
            env_va[phrase_end - fn_v : phrase_end] = cosine_fade_curve(fn_v, fade_in=False)
        if env_a_xf is not None:
            env_va = np.minimum(env_va, env_a_xf)
        vocals_a = a_voc_hp * env_va[None, :]

        env_vb = np.zeros(overlap_n, dtype=np.float32)
        vb_fn = min(fade_n, max(2, overlap_n - phrase_end))
        env_vb[phrase_end : phrase_end + vb_fn] = cosine_fade_curve(vb_fn, fade_in=True)
        env_vb[phrase_end + vb_fn :] = 1.0
        if env_b_xf is not None and not is_at_swap:
            env_vb = np.minimum(env_vb, env_b_xf)
        vocals_b = b_vocals * env_vb[None, :]

    elif base == BaseTransitionType.DROP_TO_BREAKDOWN:
        # Track A drums + bass fade out over 2 beats preceding swap_sample
        db_fade_start = max(0, swap_sample - min(2 * beat_n, swap_sample))
        env_a_db = np.zeros(overlap_n, dtype=np.float32)
        env_a_db[:db_fade_start] = 1.0
        if swap_sample > db_fade_start:
            env_a_db[db_fade_start:swap_sample] = cosine_fade_curve(swap_sample - db_fade_start, fade_in=False)
        if env_a_xf is not None:
            env_a_db = np.minimum(env_a_db, env_a_xf)

        # Track A other washes out across [swap_sample, overlap_n) or crossfader window
        if env_a_xf is not None:
            env_a_other = env_a_xf
        else:
            ep_out, _ = equal_power_curves(max(2, overlap_n - swap_sample))
            env_a_other = np.ones(overlap_n, dtype=np.float32)
            env_a_other[swap_sample:] = ep_out
        ba_inst = (a_drums + a_bass) * env_a_db[None, :] + a_other * env_a_other[None, :]
        drums_a_bus = (a_drums_clean * env_a_db[None, :]).astype(np.float32)

        # Track A vocals fade out before swap_sample
        env_va = np.zeros(overlap_n, dtype=np.float32)
        env_va[:db_fade_start] = 1.0
        if swap_sample > db_fade_start:
            env_va[db_fade_start:swap_sample] = cosine_fade_curve(swap_sample - db_fade_start, fade_in=False)
        if env_a_xf is not None:
            env_va = np.minimum(env_va, env_a_xf)
        vocals_a = a_vocals * env_va[None, :]

        # Track B enters in breakdown mode (drums=0, bass=0; other + vocals fade in at swap_sample)
        if env_b_xf is not None:
            env_b = env_b_xf
        else:
            env_b = np.zeros(overlap_n, dtype=np.float32)
            env_b[swap_sample : swap_sample + fade_n] = cosine_fade_curve(fade_n, fade_in=True)
            env_b[swap_sample + fade_n :] = 1.0
        bb_inst = b_other * env_b[None, :]
        drums_b_bus = np.zeros_like(b_drums, dtype=np.float32)
        vocals_b = b_vocals * env_b[None, :]

    else:
        raise ValueError(f"Unsupported BaseTransitionType: {base}")

    if is_at_swap:
        anti_click_n = max(16, min(88, fade_n, max(2, overlap_n - swap_sample)))
        env_b_entry = np.zeros(overlap_n, dtype=np.float32)
        env_b_entry[swap_sample : swap_sample + anti_click_n] = cosine_fade_curve(
            anti_click_n, fade_in=True
        )
        env_b_entry[swap_sample + anti_click_n :] = 1.0
        bb_inst = (b_drums + b_bass + b_other) * env_b_entry[None, :]
        drums_b_bus = (b_drums * env_b_entry[None, :]).astype(np.float32)
        vocals_b = b_vocals * env_b_entry[None, :]

    bus_a = (ba_inst + vocals_a).astype(np.float32)
    bus_b = (bb_inst + vocals_b).astype(np.float32)

    # Single-capture beat-alignment reference immediately after Step 2 base routing,
    # before any Step 3 FX or sampler overlays mutate bus_a / mixed.
    beat_align_bus_a: np.ndarray | None = None
    if (
        has_brake_or_spin
        or any(
            t in fx_map
            for t in (
                FxOverlayType.RISER_BUILD,
                FxOverlayType.PITCH_RISER,
                FxOverlayType.PITCHED_SNARE_ROLL,
                FxOverlayType.ECHO_FREEZE,
            )
        )
        or bool(spec.sampler_events)
    ):
        beat_align_bus_a = bus_a.copy()

    # ------------------------------------------------------------------
    # Step 3: Vinyl Brake / Backspin Exit & Tail-Spill / Riser Overlays
    # ------------------------------------------------------------------
    if has_brake_or_spin:
        # Power-off / backspin Track A right into Beat 1 at swap_sample and silence A afterward
        if FxOverlayType.VINYL_BRAKE in fx_map:
            fx_spec = fx_map[FxOverlayType.VINYL_BRAKE]
            dur_sec = float(fx_spec.params.get("duration_sec", min(0.65, (swap_sample / float(sr)) * 0.85)))
            fx_n = min(swap_sample, max(32, int(round(dur_sec * sr))))
            seg_fx = apply_vinyl_brake(
                bus_a[:, :swap_sample],
                sr=sr,
                duration_sec=fx_n / float(sr),
                curve_power=float(fx_spec.params.get("curve_power", 1.6)),
                stop_fade_ms=float(fx_spec.params.get("stop_fade_ms", 15.0)),
            )
            vox_fx = apply_vinyl_brake(
                vocals_a[:, :swap_sample],
                sr=sr,
                duration_sec=fx_n / float(sr),
                curve_power=float(fx_spec.params.get("curve_power", 1.6)),
                stop_fade_ms=float(fx_spec.params.get("stop_fade_ms", 15.0)),
            )
        else:
            fx_spec = fx_map[FxOverlayType.BACKSPIN]
            dur_sec = float(fx_spec.params.get("duration_sec", min(0.45, (swap_sample / float(sr)) * 0.85)))
            fx_n = min(swap_sample, max(32, int(round(dur_sec * sr))))
            seg_fx = apply_backspin(
                bus_a[:, :swap_sample],
                sr=sr,
                duration_sec=fx_n / float(sr),
                speed=float(fx_spec.params.get("speed", 3.5)),
                fade_ms=float(fx_spec.params.get("fade_ms", 15.0)),
            )
            vox_fx = apply_backspin(
                vocals_a[:, :swap_sample],
                sr=sr,
                duration_sec=fx_n / float(sr),
                speed=float(fx_spec.params.get("speed", 3.5)),
                fade_ms=float(fx_spec.params.get("fade_ms", 15.0)),
            )

        s0 = swap_sample - seg_fx.shape[1]
        if s0 >= 0:
            fn_head = min(fade_n, s0, seg_fx.shape[1])
            pre_fx_vocals_head = (
                vocals_a[:, s0 : s0 + fn_head].copy() if (s0 > 0 and fn_head > 1) else None
            )
            bus_a[:, s0:swap_sample] = seg_fx
            vocals_a[:, s0:swap_sample] = vox_fx[:, : seg_fx.shape[1]]
            if pre_fx_vocals_head is not None:
                f_out, f_in = cosine_curves(fn_head)
                bus_a[:, s0 : s0 + fn_head] = (
                    (ba_inst[:, s0 : s0 + fn_head] + pre_fx_vocals_head) * f_out
                    + seg_fx[:, :fn_head] * f_in
                )
                vocals_a[:, s0 : s0 + fn_head] = (
                    pre_fx_vocals_head * f_out + vox_fx[:, :fn_head] * f_in
                )
        bus_a[:, swap_sample:] = 0.0
        vocals_a[:, swap_sample:] = 0.0
        drums_a_bus[:, swap_sample:] = 0.0

    if FxOverlayType.VOCAL_ECHO_OUT in fx_map:
        fx_spec = fx_map[FxOverlayType.VOCAL_ECHO_OUT]
        grab_beats = float(fx_spec.params.get("grab_beats", 1.5))
        src_len = min(swap_sample, max(32, int(round(max(2.0, grab_beats) * beat_n))))
        v_slice = a_vocals[:, swap_sample - src_len : swap_sample]
        if float(np.max(np.abs(v_slice))) > 1e-6:
            echoed = apply_vocal_echo_out(
                v_slice,
                sr=sr,
                bpm=target_bpm,
                grab_beats=grab_beats,
                delay_beats=float(fx_spec.params.get("delay_beats", 0.75)),
                feedback=float(fx_spec.params.get("feedback", 0.55)),
                hpf_hz=float(fx_spec.params.get("hpf_hz", 300.0)),
                tail_beats=float(fx_spec.params.get("tail_beats", 6.0)),
                wet_level=float(fx_spec.params.get("wet_level", 0.55)),
                extend_tail=True,
                micro_fade_ms=fade_ms,
            )
            tail = echoed[:, src_len:]
            place_n = min(tail.shape[1], overlap_n - swap_sample)
            if place_n > 0:
                tail_seg = tail[:, :place_n].copy()
                tail_seg = apply_micro_fades(tail_seg, fade_in_ms=5.0, fade_out_ms=fade_ms, sr=sr)
                vocals_a[:, swap_sample : swap_sample + place_n] += tail_seg
                bus_a[:, swap_sample : swap_sample + place_n] += tail_seg

    if FxOverlayType.SPIRAL_OUT in fx_map:
        fx_spec = fx_map[FxOverlayType.SPIRAL_OUT]
        grab_beats = float(fx_spec.params.get("grab_beats", 1.0))
        src_len = min(swap_sample, max(32, int(round(max(2.0, grab_beats) * beat_n))))
        src_slice = (a_other + a_vocals)[:, swap_sample - src_len : swap_sample]
        if float(np.max(np.abs(src_slice))) > 1e-6:
            spiraled = apply_spiral_out(
                src_slice,
                sr=sr,
                bpm=target_bpm,
                grab_beats=grab_beats,
                delay_beats=float(fx_spec.params.get("delay_beats", 0.5)),
                feedback=float(fx_spec.params.get("feedback", 0.58)),
                pitch_step_semitones=float(fx_spec.params.get("pitch_step_semitones", 0.5)),
                num_taps=int(fx_spec.params.get("num_taps", 6)),
                hpf_hz=float(fx_spec.params.get("hpf_hz", 250.0)),
                wet_mix=float(fx_spec.params.get("wet_mix", 0.55)),
                extend_tail=True,
                micro_fade_ms=fade_ms,
            )
            tail = spiraled[:, src_len:]
            place_n = min(tail.shape[1], overlap_n - swap_sample)
            if place_n > 0:
                tail_seg = apply_micro_fades(tail[:, :place_n], fade_in_ms=5.0, fade_out_ms=fade_ms, sr=sr)
                bus_a[:, swap_sample : swap_sample + place_n] += tail_seg

    if FxOverlayType.LONG_DUB_ECHO in fx_map:
        fx_spec = fx_map[FxOverlayType.LONG_DUB_ECHO]
        mode_dub = str(fx_spec.params.get("mode", "both"))
        grab_beats = float(fx_spec.params.get("grab_beats", 2.0))
        src_len = min(swap_sample, max(32, int(round(max(2.0, grab_beats) * beat_n))))
        hpf_start = max(260.0, float(fx_spec.params.get("hpf_start_hz", 260.0)))
        if mode_dub == "vocals":
            src_slice = a_vocals[:, swap_sample - src_len : swap_sample]
        elif mode_dub == "full_mix":
            src_slice = sub_cut_hpf(
                (a_drums + a_bass + a_other + a_vocals)[:, swap_sample - src_len : swap_sample],
                sr=sr,
                fc_hz=hpf_start,
                order=6,
            )
        else:
            src_slice = sub_cut_hpf(
                (a_drums + a_other + a_vocals)[:, swap_sample - src_len : swap_sample],
                sr=sr,
                fc_hz=hpf_start,
                order=6,
            )
        if float(np.max(np.abs(src_slice))) > 1e-6:
            echoed = apply_long_dub_echo(
                src_slice,
                sr=sr,
                bpm=target_bpm,
                grab_beats=grab_beats,
                delay_beats=float(fx_spec.params.get("delay_beats", 0.75)),
                feedback=float(fx_spec.params.get("feedback", 0.80)),
                tail_beats=float(fx_spec.params.get("tail_beats", 12.0)),
                hpf_start_hz=hpf_start,
                lpf_start_hz=float(fx_spec.params.get("lpf_start_hz", 9000.0)),
                lpf_end_hz=float(fx_spec.params.get("lpf_end_hz", 1100.0)),
                wet_level=float(fx_spec.params.get("wet_level", 0.70)),
                ping_pong=bool(fx_spec.params.get("ping_pong", True)),
                extend_tail=True,
                micro_fade_ms=fade_ms,
            )
            tail = echoed[:, src_len:]
            place_n = min(tail.shape[1], overlap_n - swap_sample)
            if place_n > 0:
                tail_seg = apply_micro_fades(tail[:, :place_n], fade_in_ms=5.0, fade_out_ms=fade_ms, sr=sr)
                bus_a[:, swap_sample : swap_sample + place_n] += tail_seg
                if mode_dub == "vocals":
                    vocals_a[:, swap_sample : swap_sample + place_n] += tail_seg

    if FxOverlayType.ECHO_FREEZE in fx_map and swap_sample > 64:
        fx_spec = fx_map[FxOverlayType.ECHO_FREEZE]
        target_ef = str(fx_spec.params.get("target", "both"))
        grab_beats = float(fx_spec.params.get("grab_beats", 0.75))
        freeze_beats = float(fx_spec.params.get("freeze_beats", 8.0))
        grab_n = min(max(16, int(round(grab_beats * beat_n))), max(16, swap_sample // 2))
        freeze_n = min(max(32, swap_sample - grab_n), max(32, int(round(freeze_beats * beat_n))))
        f0 = max(grab_n, swap_sample - freeze_n)
        if swap_sample - f0 >= 32:
            vox_sl = a_vocals[:, f0 - grab_n : f0]
            has_vox_a = float(np.max(np.abs(vox_sl))) > 1e-5
            if target_ef == "vocals":
                src_slice = vox_sl
            elif target_ef == "other":
                src_slice = a_other[:, f0 - grab_n : f0]
            else:
                if has_vox_a:
                    src_slice = vox_sl + a_other[:, f0 - grab_n : f0]
                else:
                    drums_hp_sl = sub_cut_hpf(
                        a_drums[:, f0 - grab_n : f0], sr=sr, fc_hz=220.0, order=6
                    )
                    src_slice = a_other[:, f0 - grab_n : f0] + drums_hp_sl
            if float(np.max(np.abs(src_slice))) > 1e-6:
                cut_ms = float(fx_spec.params.get("cut_fade_ms", fade_ms))
                frozen = apply_echo_freeze(
                    src_slice,
                    sr=sr,
                    bpm=target_bpm,
                    grab_beats=grab_n / float(beat_n),
                    freeze_beats=(swap_sample - f0) / float(beat_n),
                    delay_beats=float(fx_spec.params.get("delay_beats", 0.25)),
                    feedback=float(fx_spec.params.get("feedback", 0.90)),
                    hpf_hz=float(fx_spec.params.get("hpf_hz", 280.0)),
                    lpf_hz=float(fx_spec.params.get("lpf_hz", 6500.0)),
                    reverb_wet=float(fx_spec.params.get("reverb_wet", 0.55)),
                    cut_fade_ms=cut_ms,
                    extend_tail=True,
                )
                ring_len = swap_sample - f0
                freeze_tail = frozen[:, grab_n : grab_n + ring_len]
                if freeze_tail.shape[1] < ring_len:
                    freeze_tail = np.pad(
                        freeze_tail, ((0, 0), (0, ring_len - freeze_tail.shape[1]))
                    )
                # Keep ringing tail within club presence relative to pre-freeze groove (<= 12 dB dip)
                pre_bus_rms = float(np.sqrt(np.mean(bus_a[:, max(0, f0 - grab_n) : f0].astype(np.float64) ** 2)))
                tail_rms = float(np.sqrt(np.mean(freeze_tail.astype(np.float64) ** 2)))
                if pre_bus_rms > 1e-5 and tail_rms > 1e-6 and tail_rms < 0.42 * pre_bus_rms:
                    lift = min(3.5, (0.42 * pre_bus_rms) / tail_rms)
                    pk_ft = float(np.max(np.abs(freeze_tail)))
                    if pk_ft > 1e-9:
                        lift = min(lift, 0.85 / pk_ft)
                    if lift > 1.0:
                        freeze_tail = (freeze_tail * np.float32(lift)).astype(np.float32)

                freeze_tail = apply_micro_fades(
                    freeze_tail, fade_in_ms=5.0, fade_out_ms=cut_ms, sr=sr
                )
                # Duck Track A drums/bass at f0 over fade_n and crossfade into freeze tail
                fn_ef = min(fade_n, ring_len // 2)
                update_vox_a = (target_ef == "vocals") or (target_ef == "both" and has_vox_a)
                if fn_ef > 1:
                    f_out, f_in = cosine_curves(fn_ef)
                    bus_a[:, f0 : f0 + fn_ef] = (
                        bus_a[:, f0 : f0 + fn_ef] * f_out + freeze_tail[:, :fn_ef] * f_in
                    )
                    bus_a[:, f0 + fn_ef : swap_sample] = freeze_tail[:, fn_ef:]
                    if update_vox_a:
                        vocals_a[:, f0 : f0 + fn_ef] = (
                            vocals_a[:, f0 : f0 + fn_ef] * f_out + freeze_tail[:, :fn_ef] * f_in
                        )
                        vocals_a[:, f0 + fn_ef : swap_sample] = freeze_tail[:, fn_ef:]
                else:
                    bus_a[:, f0:swap_sample] = freeze_tail
                bus_a[:, swap_sample:] = 0.0
                vocals_a[:, swap_sample:] = 0.0

    if FxOverlayType.RISER_BUILD in fx_map:
        fx_spec = fx_map[FxOverlayType.RISER_BUILD]
        riser_beats = float(fx_spec.params.get("riser_beats", min(8.0, swap_sample / float(beat_n))))
        riser_n = min(swap_sample, max(32, int(round(riser_beats * beat_n))))
        riser = generate_riser_build(
            riser_n,
            sr=sr,
            bpm=target_bpm,
            include_snare_roll=bool(fx_spec.params.get("include_snare_roll", True)),
            level_db=float(fx_spec.params.get("level_db", -12.0)),
            seed=int(fx_spec.params.get("seed", 42)),
        )
        r0 = swap_sample - riser_n
        bus_a[:, r0:swap_sample] += riser

    if FxOverlayType.PITCH_RISER in fx_map:
        fx_spec = fx_map[FxOverlayType.PITCH_RISER]
        bars_pr = int(fx_spec.params.get("bars", 8))
        riser_beats = float(fx_spec.params.get("riser_beats", bars_pr * 4.0))
        riser_n = min(swap_sample, max(32, int(round(riser_beats * beat_n))))
        r0 = swap_sample - riser_n
        mode_pr = str(fx_spec.params.get("mode", "hybrid"))
        src_pr = (a_vocals + a_other)[:, r0:swap_sample]
        if mode_pr == "synth" or float(np.max(np.abs(src_pr))) <= 1e-6:
            from dijay.mixer.fx import generate_pitch_riser

            pr_layer = generate_pitch_riser(
                riser_n,
                sr=sr,
                bpm=target_bpm,
                bars=bars_pr,
                start_hz=float(fx_spec.params.get("start_hz", 110.0)),
                end_hz=float(fx_spec.params.get("end_hz", 1760.0)),
                detune_cents=float(fx_spec.params.get("detune_cents", 14.0)),
                level_db=float(fx_spec.params.get("level_db", -12.0)),
            )
        else:
            pr_full = apply_pitch_riser(
                src_pr,
                sr=sr,
                bpm=target_bpm,
                bars=bars_pr,
                mode=mode_pr,  # type: ignore[arg-type]
                start_hz=float(fx_spec.params.get("start_hz", 110.0)),
                end_hz=float(fx_spec.params.get("end_hz", 1760.0)),
                pitch_semitones_end=float(fx_spec.params.get("pitch_semitones_end", 12.0)),
                detune_cents=float(fx_spec.params.get("detune_cents", 14.0)),
                level_db=float(fx_spec.params.get("level_db", -12.0)),
                micro_fade_ms=fade_ms,
            )
            pr_layer = pr_full - src_pr
        bus_a[:, r0:swap_sample] += pr_layer

    if FxOverlayType.PITCHED_SNARE_ROLL in fx_map:
        fx_spec = fx_map[FxOverlayType.PITCHED_SNARE_ROLL]
        default_roll_b = float(fx_spec.params["bars"]) * 4.0 if "bars" in fx_spec.params else min(16.0, swap_sample / float(beat_n))
        roll_beats = float(fx_spec.params.get("roll_beats", default_roll_b))
        roll_n = min(swap_sample, max(32, int(round(roll_beats * beat_n))))
        r0 = swap_sample - roll_n
        roll = generate_pitched_snare_roll(
            roll_n,
            sr=sr,
            bpm=target_bpm,
            bars=int(fx_spec.params.get("bars", 4)),
            start_pitch_semitones=float(fx_spec.params.get("start_pitch_semitones", 0.0)),
            end_pitch_semitones=float(fx_spec.params.get("end_pitch_semitones", 12.0)),
            subdivisions=tuple(fx_spec.params.get("subdivisions", (1.0, 0.5, 0.25))),
            level_db=float(fx_spec.params.get("level_db", -10.5)),
            seed=int(fx_spec.params.get("seed", 1337)),
            final_1_32=bool(fx_spec.params.get("final_1_32", False)),
        )
        bus_a[:, r0:swap_sample] += roll

    if FxOverlayType.IMPACT_DOWNLIFTER in fx_map and overlap_n > swap_sample:
        fx_spec = fx_map[FxOverlayType.IMPACT_DOWNLIFTER]
        dl_beats = float(fx_spec.params.get("downlifter_beats", 8.0))
        dl_n = min(overlap_n - swap_sample, max(32, int(round(dl_beats * beat_n))))
        if dl_n > 0:
            dl = generate_impact_downlifter(
                dl_n,
                sr=sr,
                bpm=target_bpm,
                downlifter_beats=dl_beats,
                boom_enabled=bool(fx_spec.params.get("boom_enabled", True)),
                boom_start_hz=float(fx_spec.params.get("boom_start_hz", 85.0)),
                boom_end_hz=float(fx_spec.params.get("boom_end_hz", 32.0)),
                sweep_start_hz=float(fx_spec.params.get("sweep_start_hz", 11000.0)),
                sweep_end_hz=float(fx_spec.params.get("sweep_end_hz", 220.0)),
                level_db=float(fx_spec.params.get("level_db", -10.5)),
                seed=int(fx_spec.params.get("seed", 77)),
            )
            # Sum into bus_b ONLY (not bus_a) so Track A <120Hz swap attenuation stays unpolluted
            bus_b[:, swap_sample : swap_sample + dl_n] += dl

    mixed = np.ascontiguousarray(bus_a + bus_b, dtype=np.float32)

    if spec.sampler_events:
        scheduled: list[tuple[int, SamplerEventSpec]] = []
        for ev in spec.sampler_events:
            if ev.anchor == SamplerAnchor.TRANSITION_START:
                anchor_s = 0
            elif ev.anchor == SamplerAnchor.TRANSITION_END:
                anchor_s = overlap_n - 1
            else:
                anchor_s = swap_sample
            eff_offset = (
                round(float(ev.beat_offset) / float(ev.snap_subdivision))
                * float(ev.snap_subdivision)
                if ev.snap_subdivision is not None
                else float(ev.beat_offset)
            )
            target_s = anchor_s + int(round(eff_offset * beat_n))
            scheduled.append((target_s, ev))
        mixed, s_warns = mix_sampler_events_into_buffer(
            mixed,
            scheduled,
            sr=sr,
            bpm=target_bpm,
            project_root=project_root,
            peak_ceiling=0.96,
        )
        warnings.extend(s_warns)

    # Safety peak guard so additive overlays on hot inputs never hard-clip (> 0 dBFS)
    peak_abs = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak_abs > 0.98:
        scale = np.float32(0.94 / peak_abs)
        mixed = np.ascontiguousarray(mixed * scale, dtype=np.float32)
        bus_a = np.ascontiguousarray(bus_a * scale, dtype=np.float32)
        bus_b = np.ascontiguousarray(bus_b * scale, dtype=np.float32)
        vocals_a = np.ascontiguousarray(vocals_a * scale, dtype=np.float32)
        vocals_b = np.ascontiguousarray(vocals_b * scale, dtype=np.float32)
        if beat_align_bus_a is not None:
            beat_align_bus_a = np.ascontiguousarray(beat_align_bus_a * scale, dtype=np.float32)
        drums_a_bus = np.ascontiguousarray(drums_a_bus * scale, dtype=np.float32)
        drums_b_bus = np.ascontiguousarray(drums_b_bus * scale, dtype=np.float32)
        warnings.append(
            f"Transition peak {peak_abs:.3f} scaled by {float(scale):.3f} to prevent clipping"
        )

    for name, arr in (
        ("mixed", mixed),
        ("bus_a", bus_a),
        ("bus_b", bus_b),
        ("vocals_a", vocals_a),
        ("vocals_b", vocals_b),
        ("drums_a", drums_a_bus),
        ("drums_b", drums_b_bus),
    ):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"TransitionRenderResult.{name} contains NaN or Inf")

    return TransitionRenderResult(
        mixed=mixed,
        bus_a=np.ascontiguousarray(bus_a, dtype=np.float32),
        bus_b=np.ascontiguousarray(bus_b, dtype=np.float32),
        vocals_a=np.ascontiguousarray(vocals_a, dtype=np.float32),
        vocals_b=np.ascontiguousarray(vocals_b, dtype=np.float32),
        swap_sample=swap_sample,
        beat_samples=beat_samples,
        downbeat_samples=downbeat_samples,
        warnings=warnings,
        beat_align_bus_a=beat_align_bus_a,
        drums_a=np.ascontiguousarray(drums_a_bus, dtype=np.float32),
        drums_b=np.ascontiguousarray(drums_b_bus, dtype=np.float32),
        xf_start_sample=xf_start,
        xf_end_sample=xf_end,
        resolved_crossfader_curve=resolved_cf_curve_str,
    )
