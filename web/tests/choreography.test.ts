import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeLiveDeckState,
  evalCrossfaderCurve,
  resolveCrossfaderWindowSec,
  resolveSwapSec,
} from '../src/live/choreography.ts';
import type { LiveDeckPayload, LiveTransitionWindow } from '../src/types/dijay.ts';

function makeBasePayload(
  trOverrides: Partial<LiveTransitionWindow> = {},
  trackBOverrides: Partial<LiveDeckPayload['timeline'][number]> = {},
  payloadOverrides: Partial<LiveDeckPayload> = {},
): LiveDeckPayload {
  const startSec = trOverrides.start_sec ?? 40;
  const endSec = trOverrides.end_sec ?? 56;
  const fromDeck = trOverrides.from_deck ?? 'A';
  const toDeck = trOverrides.to_deck ?? (fromDeck === 'A' ? 'B' : 'A');

  const tr: LiveTransitionWindow = {
    index: 0,
    track_a_id: 'track_a',
    track_b_id: 'track_b',
    track_a_title: 'Track A',
    track_b_title: 'Track B',
    from_deck: fromDeck,
    to_deck: toDeck,
    start_sec: startSec,
    end_sec: endSec,
    base_transition: 'bass_swap',
    fx_overlays: [],
    sampler_events: [],
    target_bpm: 120,
    transition_bars: 8,
    camelot_distance: 1,
    notes: 'test mix',
    ...trOverrides,
  };

  return {
    project_name: 'test_proj',
    ready: true,
    reason: null,
    audio_url: '/audio.wav',
    audio_sources: [],
    duration_sec: 120,
    profile: 'pa_club',
    integrated_lufs: -10,
    true_peak_dbtp: -1,
    timeline: [
      {
        index: 0,
        track_id: 'track_a',
        title: 'Track A',
        bpm: 120,
        camelot: '8A',
        musical_key: 'Am',
        deck: fromDeck,
        entry_sec: 0,
        solo_start_sec: 0,
        end_sec: tr.swap_sec ?? (startSec + endSec) * 0.5,
      },
      {
        index: 1,
        track_id: 'track_b',
        title: 'Track B',
        bpm: 120,
        camelot: '9A',
        musical_key: 'Em',
        deck: toDeck,
        entry_sec: startSec,
        solo_start_sec: endSec,
        end_sec: 120,
        ...trackBOverrides,
      },
    ],
    transitions: [tr],
    sampler_events: [],
    ...payloadOverrides,
  };
}

test('1. Legacy backward compatibility when R2/R3 fields are undefined or auto', () => {
  const payload = makeBasePayload({
    base_transition: 'bass_swap',
    transition_bars: 8,
  });

  // Early in transition (p = 0.25 -> t = 44)
  const stEarly = computeLiveDeckState(44, payload, true);
  assert.equal(stEarly.deckA.status, 'MIXING');
  assert.equal(stEarly.deckB.status, 'MIXING');
  assert.equal(stEarly.deckB.platterSpeed, 1);
  assert.ok(stEarly.deckB.eq.low < -0.9, 'Incoming bass should start cut in legacy bass_swap');
  assert.ok(stEarly.deckA.eq.low > -0.05, 'Outgoing bass should still be full before swap');
  assert.ok(stEarly.deckB.fader > 0.5, 'Incoming fader ramps up in legacy bass_swap');
  assert.ok(stEarly.deckB.trackElapsedSec > 3.9, 'Legacy Track B elapsed counts from entry_sec');

  // Midpoint swap (p = 0.5 -> t = 48)
  const stMid = computeLiveDeckState(48, payload, true);
  assert.ok(Math.abs(stMid.crossfader) < 1e-4, 'Crossfader centered at midpoint');
  assert.ok(Math.abs(stMid.deckA.eq.low - -0.475) < 0.05);
  assert.ok(Math.abs(stMid.deckB.eq.low - -0.475) < 0.05);

  // Explicit auto + transition_start matches undefined fields identically
  const payloadExplicitAuto = makeBasePayload({
    base_transition: 'bass_swap',
    transition_bars: 8,
    track_b_entry_mode: 'transition_start',
    crossfader_curve: 'auto',
    crossfader_speed: 'auto',
    crossfader_beats: null,
  });
  const stAutoMid = computeLiveDeckState(48, payloadExplicitAuto, true);
  assert.equal(stAutoMid.crossfader, stMid.crossfader);
  assert.equal(stAutoMid.deckA.levelWeight, stMid.deckA.levelWeight);
  assert.equal(stAutoMid.deckB.levelWeight, stMid.deckB.levelWeight);
});

test('2. Odd-bar swap_sec (5 bars -> 40% swap) centers bass swap and sampler swap anchor', () => {
  // 5 bars @ 120 BPM = 20 beats = 10.0s -> [40, 50], swap_sec at bar 3 = 44.0s (40%)
  const payload = makeBasePayload({
    start_sec: 40,
    end_sec: 50,
    transition_bars: 5,
    swap_sec: 44,
    base_transition: 'bass_swap',
    sampler_events: [
      {
        sound: 'airhorn',
        anchor: 'swap',
        beat_offset: 0,
      },
    ],
  });

  // Confirm resolveSwapSec handles both explicit swap_sec and odd-bar fallback
  assert.equal(resolveSwapSec(payload.transitions[0]), 44);
  const noExplicitSwap = { ...payload.transitions[0], swap_sec: undefined };
  assert.equal(resolveSwapSec(noExplicitSwap), 44);

  // At t = 44.0s (40% progress = swap_sec): sampler fires & bass swap is at 50%
  const stAtSwap = computeLiveDeckState(44.0, payload, true);
  const airhorn = stAtSwap.samplerPads.find((p) => p.key === 'airhorn');
  assert.ok(airhorn?.active, 'Sampler swap anchor should fire at swap_sec (44s)');
  assert.ok(Math.abs(stAtSwap.deckA.eq.low - -0.475) < 0.05);
  assert.ok(Math.abs(stAtSwap.deckB.eq.low - -0.475) < 0.05);

  // At old 50% midpoint (t = 45.0s), sampler is decaying and swap already completed
  const stAt50 = computeLiveDeckState(46.0, payload, true);
  const airhornLater = stAt50.samplerPads.find((p) => p.key === 'airhorn');
  assert.equal(airhornLater?.active, false);
});

test('3. Track B entry modes (cue_in_at_swap & start_zero_at_swap) hold pre-swap and run continuously post-swap', () => {
  for (const mode of ['cue_in_at_swap', 'start_zero_at_swap'] as const) {
    const payload = makeBasePayload(
      {
        start_sec: 40,
        end_sec: 56,
        swap_sec: 48,
        track_b_entry_mode: mode,
        base_transition: 'bass_swap',
      },
      {
        swap_sec: 48,
        track_b_entry_mode: mode,
      },
      {
        sampler_events:
          mode === 'start_zero_at_swap'
            ? [
                {
                  sound: 'vocal_drop',
                  track_id: 'track_b',
                  bar: 2, // 4 beats after Track B entry @ 120 BPM = +2.0s -> 48 + 2 = 50s
                  beat: 1,
                  beat_offset: 0,
                },
              ]
            : [],
      },
    );

    // Pre-swap (t = 44s < 48s): Deck B must stay silent, cued, platter stopped, elapsed = 0
    const stPre = computeLiveDeckState(44, payload, true);
    assert.equal(stPre.deckB.status, 'CUE READY', `${mode} pre-swap status`);
    assert.equal(stPre.deckB.isOnAir, false, `${mode} pre-swap not on air`);
    assert.equal(stPre.deckB.platterSpeed, 0, `${mode} pre-swap platter stopped`);
    assert.equal(stPre.deckB.fader, 0, `${mode} pre-swap fader 0`);
    assert.equal(stPre.deckB.levelWeight, 0, `${mode} pre-swap levelWeight 0`);
    assert.equal(stPre.deckB.trackElapsedSec, 0, `${mode} pre-swap elapsed 0`);

    // Exactly at swap (t = 48s): Deck B launches cleanly
    const stAtSwap = computeLiveDeckState(48, payload, true);
    assert.equal(stAtSwap.deckB.status, 'MIXING', `${mode} at-swap status`);
    assert.equal(stAtSwap.deckB.isOnAir, true, `${mode} at-swap on air`);
    assert.equal(stAtSwap.deckB.platterSpeed, 1, `${mode} at-swap platter spins`);
    assert.equal(stAtSwap.deckB.fader, 1, `${mode} at-swap fader 1`);
    assert.equal(stAtSwap.deckB.levelWeight, 1, `${mode} at-swap levelWeight 1`);
    assert.equal(stAtSwap.deckB.eq.low, 0, `${mode} at-swap full un-scooped EQ`);
    assert.equal(stAtSwap.deckB.trackElapsedSec, 0, `${mode} elapsed starts at 0 at swap_sec`);

    // Post-swap inside transition (t = 52s = swap + 4s)
    const stPostInTr = computeLiveDeckState(52, payload, true);
    assert.equal(stPostInTr.deckB.trackElapsedSec, 4);

    // Solo continuation after transition ends (t = 60s = swap + 12s)
    const stSolo = computeLiveDeckState(60, payload, true);
    assert.equal(stSolo.deckB.status, 'ON AIR');
    assert.equal(stSolo.deckB.trackElapsedSec, 12, `${mode} elapsed continues seamlessly into solo`);

    if (mode === 'start_zero_at_swap') {
      // Bar 2 beat 1 @ 120 BPM = 48 + 2 = 50s (NOT 40 + 2 = 42s)
      const stAt42 = computeLiveDeckState(42, payload, true);
      assert.equal(stAt42.samplerPads.find((p) => p.key === 'vocal_drop')?.active, false);
      const stAt50 = computeLiveDeckState(50, payload, true);
      assert.equal(stAt50.samplerPads.find((p) => p.key === 'vocal_drop')?.active, true);
    }
  }
});

test('4. Crossfader speed/curve windows, contrast, pre-swap FX, and outDeck B polarity', () => {
  const slowTr = makeBasePayload({
    crossfader_speed: 'slow',
    crossfader_curve: 'smooth_cosine',
  }).transitions[0];
  const fastTr = makeBasePayload({
    crossfader_speed: 'fast',
    crossfader_curve: 'fast_slam',
  }).transitions[0];
  const instantTr = makeBasePayload({
    crossfader_speed: 'instant',
    crossfader_curve: 'sharp_cut',
  }).transitions[0];
  const beatsTr = makeBasePayload({
    crossfader_speed: 'auto',
    crossfader_curve: 'linear',
    crossfader_beats: 4,
  }).transitions[0];

  const slowWin = resolveCrossfaderWindowSec(slowTr);
  const fastWin = resolveCrossfaderWindowSec(fastTr);
  const instantWin = resolveCrossfaderWindowSec(instantTr);
  const beatsWin = resolveCrossfaderWindowSec(beatsTr);

  const slowDur = slowWin.xfEndSec - slowWin.xfStartSec;
  const fastDur = fastWin.xfEndSec - fastWin.xfStartSec;
  const instantDur = instantWin.xfEndSec - instantWin.xfStartSec;
  const beatsDur = beatsWin.xfEndSec - beatsWin.xfStartSec;

  assert.equal(slowDur, 16);
  assert.ok(Math.abs(beatsDur - 2.0) < 1e-6, '4 beats @ 120 BPM = 2.0s');
  assert.ok(Math.abs(fastDur - 1.0) < 1e-6, 'fast (2 beats @ 120 BPM) = 1.0s');
  assert.ok(instantDur <= 0.02, 'instant (~15ms) <= 20ms');
  assert.ok(slowDur > beatsDur && beatsDur > fastDur && fastDur > instantDur);

  // Fast Slam holds near A at u=0.25 before slamming (xfNorm = 0.25^3 = 0.015625)
  const slamQuarter = evalCrossfaderCurve(0.25, 'fast_slam', fastDur);
  const linearQuarter = evalCrossfaderCurve(0.25, 'linear', slowDur);
  assert.ok(slamQuarter.xfNorm < 0.02);
  assert.equal(linearQuarter.xfNorm, 0.25);

  // Instant + sharp_cut stays locked at -1 (full A) before xfStartSec and snaps to +1 at/after swapSec
  const instantPayload = makeBasePayload({
    start_sec: 40,
    end_sec: 56,
    swap_sec: 48,
    crossfader_speed: 'instant',
    crossfader_curve: 'sharp_cut',
    fx_overlays: [{ fx_type: 'filter_sweep', params: { direction: 'hpf_up' } }],
  });
  const stInstantBefore = computeLiveDeckState(46.5, instantPayload, true);
  assert.equal(stInstantBefore.crossfader, -1);
  assert.equal(stInstantBefore.deckA.levelWeight, 1);
  assert.equal(stInstantBefore.deckB.levelWeight, 0);
  assert.ok(stInstantBefore.deckA.filter > 0.2, 'Pre-swap filter_sweep peaks before swapSec when xfEnd <= swapSec');

  const stInstantAfter = computeLiveDeckState(48.01, instantPayload, true);
  assert.equal(stInstantAfter.crossfader, 1);
  assert.equal(stInstantAfter.deckA.levelWeight, 0);
  assert.equal(stInstantAfter.deckB.levelWeight, 1);
  assert.equal(stInstantAfter.deckA.filter, 0, 'Pre-swap filter settles to 0 after swapSec');

  // outDeck === 'B' polarity inversion (+1 -> -1)
  const flippedPayload = makeBasePayload({
    from_deck: 'B',
    to_deck: 'A',
    start_sec: 40,
    end_sec: 56,
    swap_sec: 48,
    crossfader_speed: 'instant',
    crossfader_curve: 'sharp_cut',
  });
  assert.equal(computeLiveDeckState(45, flippedPayload, true).crossfader, 1);
  assert.equal(computeLiveDeckState(48.5, flippedPayload, true).crossfader, -1);
});

test('5. Integer-sample parity for crossfader_beats boundary cliffs (128 BPM 8/32 bars & 145 BPM 32 bars)', () => {
  const SR = 44100;

  // Case 1: bpm=128, bars=8, cf_beats=16 -> beatN=20672, overlapN=661500, swapSample=330750, winSamples=330752 > swapSample
  // Must fall into centered branch (NOT end-at-swap) for both 'slam' and 'instant'
  for (const speed of ['slam', 'instant'] as const) {
    const tr128_8 = makeBasePayload({
      start_sec: 40,
      end_sec: 55,
      swap_sec: 47.5,
      target_bpm: 128,
      transition_bars: 8,
      crossfader_speed: speed,
      crossfader_beats: 16,
    }).transitions[0];
    const win = resolveCrossfaderWindowSec(tr128_8);
    assert.equal(win.xfStartSec, 40 + 165374 / SR, `128 BPM 8 bars ${speed} xfStartSec`);
    assert.equal(win.xfEndSec, 40 + 496126 / SR, `128 BPM 8 bars ${speed} xfEndSec`);
    assert.ok(win.xfStartSec < 43.75 && win.xfEndSec > 51.25);
  }

  // Case 2: bpm=128, bars=32, speed='slam', cf_beats=64 -> beatN=20672, overlapN=2646000, swapSample=1323000, winSamples=1323008 > swapSample
  const tr128_32 = makeBasePayload({
    start_sec: 40,
    end_sec: 100,
    swap_sec: 70,
    target_bpm: 128,
    transition_bars: 32,
    crossfader_speed: 'slam',
    crossfader_beats: 64,
  }).transitions[0];
  const win128_32 = resolveCrossfaderWindowSec(tr128_32);
  assert.equal(win128_32.xfStartSec, 40 + 661496 / SR);
  assert.equal(win128_32.xfEndSec, 40 + 1984504 / SR);

  // Case 3: bpm=145, bars=32, speed='slam', cf_beats=64 -> beatN=18248, overlapN=2335779, swapSample=1167890, winSamples=1167872 <= swapSample
  // Opposite side of the boundary: must end cleanly at swapSample
  const tr145_32 = makeBasePayload({
    start_sec: 40,
    end_sec: 40 + 2335779 / SR,
    swap_sec: 40 + 1167890 / SR,
    target_bpm: 145,
    transition_bars: 32,
    crossfader_speed: 'slam',
    crossfader_beats: 64,
  }).transitions[0];
  const win145_32 = resolveCrossfaderWindowSec(tr145_32);
  assert.equal(win145_32.xfEndSec, 40 + 1167890 / SR);
  assert.equal(win145_32.xfStartSec, 40 + (1167890 - 1167872) / SR);
});
