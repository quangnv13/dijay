"""Regression tests from Gate 2 Challenger audit for R1-R4 DSP & QC edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from dijay.mixer.qc import qc_transition
from dijay.mixer.transitions import render_transition
from dijay.models import (
    BaseTransitionType,
    FxOverlaySpec,
    FxOverlayType,
    TransitionSpec,
)

SR = 44100


def _make_regression_stems(
    bpm: float,
    bars: int,
    *,
    vocal_bars: set[int] | None = None,
) -> dict[str, np.ndarray]:
    beat_sec = 60.0 / bpm
    total_beats = bars * 4
    n = int(round(total_beats * beat_sec * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)

    drums_mono = np.zeros(n, dtype=np.float64)
    kick_len = int(0.11 * SR)
    tk = np.arange(kick_len, dtype=np.float64) / float(SR)
    kick = 0.25 * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk / 0.02))) * np.exp(-tk / 0.04)
    for k in range(total_beats):
        s = int(round(k * beat_sec * SR))
        e = min(n, s + kick_len)
        drums_mono[s:e] += kick[: e - s]
        drums_mono[s : min(n, s + 10)] += 0.30

    bass_mono = 0.30 * np.sin(2.0 * np.pi * 55.0 * t)
    other_l = 0.14 * np.sin(2.0 * np.pi * 440.0 * t) + 0.06 * np.sin(2.0 * np.pi * 880.0 * t)
    other_r = 0.14 * np.sin(2.0 * np.pi * 441.0 * t) + 0.06 * np.sin(2.0 * np.pi * 880.0 * t)

    vox_mono = np.zeros(n, dtype=np.float64)
    if vocal_bars:
        bar_n = int(round(4.0 * beat_sec * SR))
        for b in vocal_bars:
            s = max(0, (b - 1) * bar_n)
            e = min(n, b * bar_n)
            if e > s:
                tv = np.arange(e - s, dtype=np.float64) / float(SR)
                vox_mono[s:e] = 0.24 * np.sin(2.0 * np.pi * 520.0 * tv)

    return {
        "drums": np.stack([drums_mono, drums_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "bass": np.stack([bass_mono, bass_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "vocals": np.stack([vox_mono, vox_mono], axis=0).astype(np.float32) * np.float32(0.55),
        "other": np.stack([other_l, other_r], axis=0).astype(np.float32) * np.float32(0.55),
    }


def test_pitch_riser_mid_transition_start_and_swap_are_click_free() -> None:
    """
    Regression: when `pitch_riser` (mode='hybrid') starts mid-transition (`r0 > 0`, e.g.
    an 8-bar riser inside a 32-bar transition), `transitions.py` subtracted `src_pr` from
    `apply_pitch_riser(src_pr)` after `apply_micro_fades()` had zeroed the outer edges of
    `src_pr`, creating an abrupt step cancellation of `a_other + a_vocals` at `r0` and
    `swap_sample - 1`.
    """
    bpm = 136.0
    trans_bars = 32
    riser_bars = 8
    sa = _make_regression_stems(bpm, trans_bars, vocal_bars=None)
    sb = _make_regression_stems(bpm, trans_bars, vocal_bars=None)

    base_spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.BASS_SWAP,
        fx_overlays=[],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=trans_bars,
        target_bpm=bpm,
    )
    riser_spec = base_spec.model_copy(
        update={
            "fx_overlays": [
                FxOverlaySpec(
                    fx_type=FxOverlayType.PITCH_RISER,
                    params={"bars": riser_bars, "mode": "hybrid"},
                )
            ]
        }
    )

    res_base = render_transition(sa, sb, base_spec, sr=SR, already_stretched=True)
    res_riser = render_transition(sa, sb, riser_spec, sr=SR, already_stretched=True)

    beat_n = int(round((60.0 / bpm) * SR))
    riser_n = min(res_riser.swap_sample, max(32, int(round(riser_bars * 4.0 * beat_n))))
    r0 = res_riser.swap_sample - riser_n
    assert r0 > 0

    delta = res_riser.mixed - res_base.mixed
    # Additive riser layer must fade in smoothly from ~0 at r0 (no step cancellation of dry stems)
    assert float(np.max(np.abs(delta[:, r0]))) < 0.01
    # No sample-to-sample click at r0 or swap_sample boundary
    r0_jump = float(np.max(np.abs(np.diff(delta[:, r0 - 4 : r0 + 4], axis=1))))
    sw_jump = float(np.max(np.abs(np.diff(delta[:, res_riser.swap_sample - 4 : res_riser.swap_sample + 4], axis=1))))
    assert r0_jump < 0.02
    assert sw_jump < 0.02


@pytest.mark.parametrize("base_type", [BaseTransitionType.DROP_CUT, BaseTransitionType.BASS_SWAP])
def test_scratch_tone_play_transform_passes_qc(base_type: BaseTransitionType) -> None:
    """
    Regression: `scratch_tone_play` (mode='transform') intentionally ducks `a_bass` to 0
    and applies a 50% duty-cycle fader chop over 4 beats before `swap_sample`, which must
    not falsely fail Automated QC's broadband energy-dip check.
    """
    bpm = 136.0
    sa = _make_regression_stems(bpm, 8, vocal_bars={2, 3, 4})
    sb = _make_regression_stems(bpm, 8, vocal_bars={6, 7})
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=base_type,
        fx_overlays=[
            FxOverlaySpec(
                fx_type=FxOverlayType.SCRATCH_TONE_PLAY,
                params={"mode": "transform", "scratch_beats": 4.0},
            )
        ],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    res = render_transition(sa, sb, spec, sr=SR, already_stretched=True)
    qc = qc_transition(
        preview_audio=res.mixed,
        spec=spec,
        transition_start_sec=0.0,
        transition_end_sec=res.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
        sr=SR,
        bus_a=res.bus_a,
        bus_b=res.bus_b,
        beat_align_bus_a=res.beat_align_bus_a,
        drums_a=res.drums_a,
        drums_b=res.drums_b,
        vocals_a=res.vocals_a,
        vocals_b=res.vocals_b,
        swap_sample=res.swap_sample,
        beat_times_sec=[s / float(SR) for s in res.beat_samples],
        save_plot=False,
    )
    assert qc.passed is True, qc.issues


def test_echo_freeze_drop_cut_instrumental_passes_qc() -> None:
    """
    Regression: `echo_freeze` + `drop_cut` on an instrumental Track A (vocals=0)
    captures only `a_other` and must preserve enough freeze presence not to fail
    Automated QC's energy-dip check (> 12.0 dB).
    """
    bpm = 136.0
    sa = _make_regression_stems(bpm, 8, vocal_bars=None)
    sb = _make_regression_stems(bpm, 8, vocal_bars=None)
    spec = TransitionSpec(
        index=0,
        track_a_id="a",
        track_b_id="b",
        base_transition=BaseTransitionType.DROP_CUT,
        fx_overlays=[
            FxOverlaySpec(
                fx_type=FxOverlayType.ECHO_FREEZE,
                params={"target": "both", "freeze_beats": 8.0},
            )
        ],
        cue_out_bar=1,
        cue_in_bar=1,
        transition_bars=8,
        target_bpm=bpm,
    )
    res = render_transition(sa, sb, spec, sr=SR, already_stretched=True)
    qc = qc_transition(
        preview_audio=res.mixed,
        spec=spec,
        transition_start_sec=0.0,
        transition_end_sec=res.mixed.shape[1] / float(SR),
        downbeat_times_sec=[s / float(SR) for s in res.downbeat_samples],
        sr=SR,
        bus_a=res.bus_a,
        bus_b=res.bus_b,
        beat_align_bus_a=res.beat_align_bus_a,
        drums_a=res.drums_a,
        drums_b=res.drums_b,
        vocals_a=res.vocals_a,
        vocals_b=res.vocals_b,
        swap_sample=res.swap_sample,
        beat_times_sec=[s / float(SR) for s in res.beat_samples],
        save_plot=False,
    )
    assert qc.passed is True, qc.issues
