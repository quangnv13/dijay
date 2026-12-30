import type {
  BaseTransitionType,
  CrossfaderCurve,
  CrossfaderSpeed,
  DeckId,
  FxOverlaySpec,
  LiveDeckPayload,
  LiveTimelineTrack,
  LiveTransitionWindow,
  SamplerEventSpec,
  TrackBEntryMode,
} from '../types/dijay';

export type FxPadKey =
  | 'filter_sweep'
  | 'vocal_echo_out'
  | 'spiral_out'
  | 'loop_roll'
  | 'trans_gate'
  | 'riser_build'
  | 'reverb_wash'
  | 'brake_spin';

export type SamplerPadKey =
  | 'airhorn'
  | 'reggae_horn'
  | 'siren'
  | 'dub_siren'
  | 'laser_zap'
  | 'reverse_cymbal_crash'
  | 'vocal_drop'
  | 'custom_wav';

export type ExtendedFxKey =
  | 'pitch_riser'
  | 'pitched_snare_roll'
  | 'impact_downlifter'
  | 'long_dub_echo'
  | 'echo_freeze'
  | 'flanger_phaser'
  | 'bitcrush'
  | 'scratch_tone_play';

export interface EqState {
  hi: number; // -1 (kill) to 0 (12 o'clock) to +1 (boost)
  mid: number;
  low: number;
}

export type DeckStatusBadge =
  | 'ON AIR'
  | 'MIXING'
  | 'CUE READY'
  | 'VINYL BRAKE'
  | 'BACKSPIN'
  | 'STANDBY';

export interface DeckRuntimeState {
  deck: DeckId;
  track: LiveTimelineTrack | null;
  status: DeckStatusBadge;
  isOnAir: boolean;
  trackElapsedSec: number;
  trackRemainingSec: number;
  trackProgress: number; // 0..1
  fader: number; // 0..1
  eq: EqState;
  filter: number; // -1 (LPF) .. 0 (center) .. +1 (HPF)
  platterSpeed: number; // 1.0 = normal 33rpm, 0 = stopped, negative = backspin
  pitchPct: number; // tempo shift indicator
  levelWeight: number; // 0..1 audio energy weight for VU meter
}

export interface FxPadRuntime {
  key: FxPadKey;
  label: string;
  shortLabel: string;
  hotkey: string;
  color: 'cyan' | 'fuchsia' | 'violet' | 'amber' | 'emerald' | 'rose' | 'sky' | 'orange';
  active: boolean;
  intensity: number; // 0..1
  subLabel?: string;
}

export interface SamplerPadRuntime {
  key: SamplerPadKey;
  label: string;
  shortLabel: string;
  hotkey: string;
  color: 'amber' | 'orange' | 'rose' | 'fuchsia' | 'cyan' | 'emerald' | 'violet' | 'sky';
  active: boolean;
  upcoming: boolean;
  intensity: number; // 0..1
  subLabel?: string;
}

export interface ExtendedFxRuntime {
  key: ExtendedFxKey;
  shortLabel: string;
  group: 'R1' | 'R2' | 'R4';
  padKey: FxPadKey;
  hotkey: string;
  color: 'rose' | 'amber' | 'sky' | 'fuchsia' | 'cyan' | 'emerald' | 'orange';
  active: boolean;
  upcoming: boolean;
  intensity: number; // 0..1
  subLabel?: string;
}

export interface LiveDeckState {
  currentTimeSec: number;
  activeTrackIndex: number;
  deckA: DeckRuntimeState;
  deckB: DeckRuntimeState;
  crossfader: number; // -1 (full A) to +1 (full B)
  masterBpm: number;
  beatPhase: number; // 0..1
  beatIndex: number; // 1..4
  barNumber: number;
  activeTransition: LiveTransitionWindow | null;
  transitionProgress: number; // 0..1 when activeTransition != null
  nextTransition: LiveTransitionWindow | null;
  nextTransitionInSec: number | null;
  fxPads: FxPadRuntime[];
  samplerPads: SamplerPadRuntime[];
  extendedFxUnits: ExtendedFxRuntime[];
  totalSamplerHits: number;
  nextSamplerInSec: number | null;
  activeFxLabels: string[];
  transitionMoodIntensity: number; // 0..1 for visualizer boost
}

export const FX_PAD_DEFS: Array<{
  key: FxPadKey;
  label: string;
  shortLabel: string;
  hotkey: string;
  color: FxPadRuntime['color'];
}> = [
  { key: 'filter_sweep', label: 'FILTER SWEEP', shortLabel: 'FILTER', hotkey: '1', color: 'cyan' },
  { key: 'vocal_echo_out', label: 'VOCAL ECHO', shortLabel: 'ECHO', hotkey: '2', color: 'sky' },
  { key: 'spiral_out', label: 'SPIRAL OUT', shortLabel: 'SPIRAL', hotkey: '3', color: 'violet' },
  { key: 'loop_roll', label: 'LOOP ROLL', shortLabel: 'ROLL', hotkey: '4', color: 'amber' },
  { key: 'trans_gate', label: 'TRANS GATE', shortLabel: 'GATE', hotkey: '5', color: 'emerald' },
  { key: 'riser_build', label: 'RISER BUILD', shortLabel: 'RISER', hotkey: '6', color: 'rose' },
  { key: 'reverb_wash', label: 'REVERB WASH', shortLabel: 'REVERB', hotkey: '7', color: 'fuchsia' },
  { key: 'brake_spin', label: 'BRAKE / SPIN', shortLabel: 'BRAKE', hotkey: '8', color: 'orange' },
];

export const SAMPLER_PAD_DEFS: Array<{
  key: SamplerPadKey;
  label: string;
  shortLabel: string;
  hotkey: string;
  color: SamplerPadRuntime['color'];
}> = [
  { key: 'airhorn', label: 'AIRHORN (TRIPLE)', shortLabel: 'AIRHORN', hotkey: 'Q', color: 'amber' },
  { key: 'reggae_horn', label: 'CROWD HEY! (WAV)', shortLabel: 'HEY!', hotkey: 'W', color: 'orange' },
  { key: 'siren', label: 'SIREN KÉO 4 (WAV)', shortLabel: 'KÉO 4', hotkey: 'E', color: 'rose' },
  { key: 'dub_siren', label: 'JET SWEEP RÌU 3 (WAV)', shortLabel: 'JET SWEEP', hotkey: 'R', color: 'fuchsia' },
  { key: 'laser_zap', label: 'SWORD SLASH / RÚT KIẾM (WAV)', shortLabel: 'RÚT KIẾM', hotkey: 'T', color: 'cyan' },
  { key: 'reverse_cymbal_crash', label: 'WIND WHISTLE / GIÓ RÍT (WAV)', shortLabel: 'GIÓ RÍT', hotkey: 'Y', color: 'emerald' },
  { key: 'vocal_drop', label: 'ARE YOU READY?! (WAV)', shortLabel: 'ARE U RDY', hotkey: 'U', color: 'violet' },
  { key: 'custom_wav', label: 'HEY TO LÊN NÀO! (WAV)', shortLabel: 'HEY TO LÊN', hotkey: 'I', color: 'sky' },
];

export const EXTENDED_FX_DEFS: Array<{
  key: ExtendedFxKey;
  shortLabel: string;
  group: 'R1' | 'R2' | 'R4';
  padKey: FxPadKey;
  hotkey: string;
  color: ExtendedFxRuntime['color'];
}> = [
  { key: 'pitch_riser', shortLabel: 'PITCH RISER', group: 'R1', padKey: 'riser_build', hotkey: 'A', color: 'rose' },
  { key: 'pitched_snare_roll', shortLabel: 'SNARE ROLL', group: 'R1', padKey: 'loop_roll', hotkey: 'S', color: 'amber' },
  { key: 'impact_downlifter', shortLabel: 'IMPACT', group: 'R1', padKey: 'riser_build', hotkey: 'D', color: 'rose' },
  { key: 'long_dub_echo', shortLabel: 'DUB ECHO', group: 'R2', padKey: 'vocal_echo_out', hotkey: 'G', color: 'sky' },
  { key: 'echo_freeze', shortLabel: 'ECHO FREEZE', group: 'R2', padKey: 'reverb_wash', hotkey: 'H', color: 'fuchsia' },
  { key: 'flanger_phaser', shortLabel: 'FLANGE / JET', group: 'R4', padKey: 'filter_sweep', hotkey: 'J', color: 'cyan' },
  { key: 'bitcrush', shortLabel: 'BITCRUSH', group: 'R4', padKey: 'trans_gate', hotkey: 'K', color: 'emerald' },
  { key: 'scratch_tone_play', shortLabel: 'SCRATCH', group: 'R4', padKey: 'brake_spin', hotkey: 'L', color: 'orange' },
];

export function mapSamplerSoundToPadKey(sound: string): SamplerPadKey {
  switch (sound) {
    case 'airhorn':
      return 'airhorn';
    case 'reggae_horn':
      return 'reggae_horn';
    case 'siren':
    case 'police_siren':
      return 'siren';
    case 'dub_siren':
      return 'dub_siren';
    case 'laser_zap':
      return 'laser_zap';
    case 'reverse_cymbal_crash':
      return 'reverse_cymbal_crash';
    case 'vocal_drop':
    case 'hype_mc':
      return 'vocal_drop';
    default:
      return 'custom_wav';
  }
}

interface ResolvedSamplerHit {
  timeSec: number;
  padKey: SamplerPadKey;
  label: string;
}

export function resolveSwapSec(tr: LiveTransitionWindow): number {
  if (typeof tr.swap_sec === 'number' && Number.isFinite(tr.swap_sec)) {
    return clamp(tr.swap_sec, tr.start_sec, tr.end_sec);
  }
  const span = Math.max(0, tr.end_sec - tr.start_sec);
  const bars = Math.max(1, Math.round(tr.transition_bars || 0));
  if (bars >= 2) {
    return tr.start_sec + span * (Math.floor(bars / 2) / bars);
  }
  return (tr.start_sec + tr.end_sec) * 0.5;
}

export function resolveCrossfaderWindowSec(
  tr: LiveTransitionWindow,
  swapSecInput?: number,
): {
  xfStartSec: number;
  xfEndSec: number;
  resolvedCurve: Exclude<CrossfaderCurve, 'auto'>;
  effSpeed: Exclude<CrossfaderSpeed, 'auto'>;
} {
  const swapSec = swapSecInput ?? resolveSwapSec(tr);
  const curve: CrossfaderCurve = tr.crossfader_curve ?? 'auto';
  const speed: CrossfaderSpeed = tr.crossfader_speed ?? 'auto';
  const cfBeats =
    typeof tr.crossfader_beats === 'number' &&
    Number.isFinite(tr.crossfader_beats) &&
    tr.crossfader_beats > 0
      ? tr.crossfader_beats
      : null;

  let effSpeed: Exclude<CrossfaderSpeed, 'auto'>;
  if (speed !== 'auto') effSpeed = speed;
  else if (cfBeats !== null) effSpeed = 'medium';
  else if (curve === 'sharp_cut') effSpeed = 'instant';
  else if (curve === 'fast_slam') effSpeed = 'slam';
  else if (curve === 'smooth_cosine') effSpeed = 'slow';
  else if (curve !== 'auto') effSpeed = 'medium';
  else effSpeed = 'slow';

  let resolvedCurve: Exclude<CrossfaderCurve, 'auto'>;
  if (curve !== 'auto') resolvedCurve = curve;
  else if (effSpeed === 'slow' || effSpeed === 'medium') resolvedCurve = 'equal_power';
  else if (effSpeed === 'fast' || effSpeed === 'slam') resolvedCurve = 'fast_slam';
  else if (effSpeed === 'instant') resolvedCurve = 'sharp_cut';
  else resolvedCurve = 'equal_power';

  if (
    tr.resolved_crossfader_curve === 'smooth_cosine' ||
    tr.resolved_crossfader_curve === 'equal_power' ||
    tr.resolved_crossfader_curve === 'linear' ||
    tr.resolved_crossfader_curve === 'fast_slam' ||
    tr.resolved_crossfader_curve === 'sharp_cut'
  ) {
    resolvedCurve = tr.resolved_crossfader_curve;
  }

  if (
    typeof tr.xf_start_sec === 'number' &&
    typeof tr.xf_end_sec === 'number' &&
    Number.isFinite(tr.xf_start_sec) &&
    Number.isFinite(tr.xf_end_sec) &&
    tr.xf_end_sec > tr.xf_start_sec
  ) {
    return {
      xfStartSec: tr.xf_start_sec,
      xfEndSec: tr.xf_end_sec,
      resolvedCurve,
      effSpeed,
    };
  }

  const SR = 44100;
  const startSec = Number.isFinite(tr.start_sec) ? tr.start_sec : 0;
  const endSec = Number.isFinite(tr.end_sec) ? tr.end_sec : startSec;
  const span = Math.max(0.01, endSec - startSec);
  const safeBpm =
    typeof tr.target_bpm === 'number' && Number.isFinite(tr.target_bpm) && tr.target_bpm > 0
      ? Math.max(60, tr.target_bpm)
      : 136;
  const beatSec = 60 / safeBpm;
  const beatN = Math.max(16, Math.round(beatSec * SR));
  const overlapN = Math.max(64, Math.round(span * SR));
  const safeSwapSec = Number.isFinite(swapSec) ? swapSec : startSec + span * 0.5;
  const swRel = clamp(
    safeSwapSec - startSec,
    Math.min(0.001, span * 0.5),
    Math.max(0.001, span - 0.001),
  );
  const swapSample = clamp(Math.round(swRel * SR), 1, overlapN - 1);
  const fadeN = Math.min(
    Math.max(16, Math.round(0.01 * SR)),
    Math.max(16, Math.floor(swapSample / 3)),
    Math.max(16, Math.floor((overlapN - swapSample) / 3)),
  );

  let xfStartSample = 0;
  let xfEndSample = overlapN;

  if (cfBeats !== null) {
    const winSamples = Math.max(
      Math.min(overlapN, 64),
      Math.min(overlapN, Math.round(cfBeats * beatN)),
    );
    if ((effSpeed === 'slam' || effSpeed === 'instant') && winSamples <= swapSample) {
      xfEndSample = swapSample;
      xfStartSample = Math.max(0, xfEndSample - winSamples);
    } else {
      xfStartSample = Math.max(
        0,
        Math.min(overlapN - winSamples, swapSample - Math.floor(winSamples / 2)),
      );
      xfEndSample = Math.min(overlapN, xfStartSample + winSamples);
    }
  } else if (effSpeed === 'slow') {
    xfStartSample = 0;
    xfEndSample = overlapN;
  } else if (effSpeed === 'medium') {
    const winSamples = Math.min(overlapN, Math.max(2, 8 * beatN));
    xfStartSample = Math.max(
      0,
      Math.min(overlapN - winSamples, swapSample - Math.floor(winSamples / 2)),
    );
    xfEndSample = xfStartSample + winSamples;
  } else if (effSpeed === 'fast') {
    const winSamples = Math.min(overlapN, Math.max(2, 2 * beatN));
    xfStartSample = Math.max(
      0,
      Math.min(overlapN - winSamples, swapSample - Math.floor(winSamples / 2)),
    );
    xfEndSample = xfStartSample + winSamples;
  } else if (effSpeed === 'slam') {
    const winSamples = Math.min(
      swapSample,
      Math.max(Math.min(swapSample, 4 * fadeN), Math.round(0.5 * beatN)),
    );
    xfStartSample = Math.max(0, swapSample - winSamples);
    xfEndSample = swapSample;
  } else if (effSpeed === 'instant') {
    const winSamples = Math.min(
      swapSample,
      Math.max(Math.min(swapSample, 64), Math.round(1.5 * fadeN)),
    );
    xfStartSample = Math.max(0, swapSample - winSamples);
    xfEndSample = swapSample;
  }

  if (xfEndSample <= xfStartSample) {
    xfStartSample = Math.max(0, Math.min(overlapN - 2, xfStartSample));
    xfEndSample = Math.min(overlapN, xfStartSample + 2);
  }

  return {
    xfStartSec: startSec + xfStartSample / SR,
    xfEndSec: startSec + xfEndSample / SR,
    resolvedCurve,
    effSpeed,
  };
}

export function evalCrossfaderCurve(
  u: number,
  curve: CrossfaderCurve,
  winDurSec: number,
): { cfOut: number; cfIn: number; xfNorm: number } {
  const uClamped = clamp(u, 0, 1);
  const resolved = curve === 'auto' ? 'equal_power' : curve;

  switch (resolved) {
    case 'smooth_cosine': {
      const cfIn = 0.5 * (1 - Math.cos(Math.PI * uClamped));
      return { cfOut: 1 - cfIn, cfIn, xfNorm: cfIn };
    }
    case 'equal_power': {
      return {
        cfOut: Math.cos(0.5 * Math.PI * uClamped),
        cfIn: Math.sin(0.5 * Math.PI * uClamped),
        xfNorm: uClamped,
      };
    }
    case 'linear': {
      return {
        cfOut: clamp(1 - uClamped, 0, 1),
        cfIn: uClamped,
        xfNorm: uClamped,
      };
    }
    case 'fast_slam': {
      const w = uClamped * uClamped * uClamped;
      return {
        cfOut: clamp(Math.cos(0.5 * Math.PI * w), 0, 1),
        cfIn: clamp(Math.sin(0.5 * Math.PI * w), 0, 1),
        xfNorm: w,
      };
    }
    case 'sharp_cut': {
      if (winDurSec <= 512 / 44100) {
        return {
          cfOut: Math.cos(0.5 * Math.PI * uClamped),
          cfIn: Math.sin(0.5 * Math.PI * uClamped),
          xfNorm: uClamped,
        };
      }
      const edgeSec = Math.min(
        winDurSec * 0.25,
        Math.max(32 / 44100, Math.min(0.01, winDurSec / 16)),
      );
      const edgeRatio = clamp(edgeSec / Math.max(1e-4, winDurSec), 0.005, 0.25);
      const eStart = 0.5 - edgeRatio * 0.5;
      const eEnd = 0.5 + edgeRatio * 0.5;
      if (uClamped < eStart) {
        return { cfOut: 1, cfIn: 0, xfNorm: 0 };
      }
      if (uClamped > eEnd) {
        return { cfOut: 0, cfIn: 1, xfNorm: 1 };
      }
      const eu = (uClamped - eStart) / Math.max(1e-6, eEnd - eStart);
      return {
        cfOut: Math.cos(0.5 * Math.PI * eu),
        cfIn: Math.sin(0.5 * Math.PI * eu),
        xfNorm: eu,
      };
    }
  }
}

function resolveSamplerHits(payload: LiveDeckPayload): ResolvedSamplerHit[] {
  const hits: ResolvedSamplerHit[] = [];

  const pushTransitionEvent = (tr: LiveTransitionWindow, ev: SamplerEventSpec) => {
    const bpm = Math.max(60, tr.target_bpm || 136);
    const beatSec = 60 / bpm;
    const anchor = ev.anchor || 'transition_end';
    let baseSec = tr.end_sec;
    if (anchor === 'transition_start') baseSec = tr.start_sec;
    else if (anchor === 'swap') baseSec = resolveSwapSec(tr);
    const timeSec = Math.max(0, baseSec + (ev.beat_offset || 0) * beatSec);
    hits.push({
      timeSec,
      padKey: mapSamplerSoundToPadKey(ev.sound),
      label: ev.wav_path ? ev.wav_path.split('/').pop() || 'WAV' : ev.sound.toUpperCase().replace(/_/g, ' '),
    });
  };

  for (const tr of payload.transitions || []) {
    for (const ev of tr.sampler_events || []) {
      pushTransitionEvent(tr, ev);
    }
  }

  for (const ev of payload.sampler_events || []) {
    if (typeof ev.transition_index === 'number') {
      const tr = payload.transitions.find((x) => x.index === ev.transition_index);
      if (tr) pushTransitionEvent(tr, ev);
    } else if (ev.track_id) {
      const track = payload.timeline.find((x) => x.track_id === ev.track_id);
      if (track) {
        const bpm = Math.max(60, track.bpm || 136);
        const beatSec = 60 / bpm;
        const barOffset = Math.max(0, (ev.bar ?? 1) - 1) * 4;
        const beatInBar = Math.max(0, (ev.beat ?? 1) - 1);
        let trackStartSec = track.entry_sec;
        if (track.index > 0) {
          const entryTr =
            payload.transitions.find((x) => x.index === track.index - 1) ??
            payload.transitions[track.index - 1];
          const entryMode =
            track.track_b_entry_mode ?? entryTr?.track_b_entry_mode ?? 'transition_start';
          if (entryMode === 'start_zero_at_swap') {
            trackStartSec =
              typeof track.swap_sec === 'number' && Number.isFinite(track.swap_sec)
                ? track.swap_sec
                : entryTr
                  ? resolveSwapSec(entryTr)
                  : track.entry_sec;
          }
        }
        const timeSec = trackStartSec + (barOffset + beatInBar + (ev.beat_offset || 0)) * beatSec;
        hits.push({
          timeSec,
          padKey: mapSamplerSoundToPadKey(ev.sound),
          label: ev.wav_path ? ev.wav_path.split('/').pop() || 'WAV' : ev.sound.toUpperCase().replace(/_/g, ' '),
        });
      }
    }
  }

  return hits.sort((a, b) => a.timeSec - b.timeSec);
}

export const BASE_TRANSITION_LABELS: Record<BaseTransitionType, string> = {
  bass_swap: 'BASS SWAP',
  drop_cut: 'DROP CUT',
  virtual_extended_mix: 'EXTENDED MIX',
  vocal_bridge_mashup: 'VOCAL MASHUP',
  drop_to_breakdown: 'DROP → BREAK',
};

export function mapOverlayToPadKey(fxType: string): FxPadKey | null {
  switch (fxType) {
    case 'filter_sweep':
    case 'flanger_phaser':
      return 'filter_sweep';
    case 'vocal_echo_out':
    case 'long_dub_echo':
      return 'vocal_echo_out';
    case 'spiral_out':
      return 'spiral_out';
    case 'loop_roll':
    case 'pitched_snare_roll':
      return 'loop_roll';
    case 'trans_gate':
    case 'bitcrush':
      return 'trans_gate';
    case 'riser_build':
    case 'pitch_riser':
    case 'impact_downlifter':
      return 'riser_build';
    case 'reverb_wash':
    case 'echo_freeze':
      return 'reverb_wash';
    case 'vinyl_brake':
    case 'backspin':
    case 'scratch_tone_play':
      return 'brake_spin';
    default:
      return null;
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function makeEmptyDeck(deck: DeckId): DeckRuntimeState {
  return {
    deck,
    track: null,
    status: 'STANDBY',
    isOnAir: false,
    trackElapsedSec: 0,
    trackRemainingSec: 0,
    trackProgress: 0,
    fader: 0,
    eq: { hi: 0, mid: 0, low: 0 },
    filter: 0,
    platterSpeed: 0,
    pitchPct: 0,
    levelWeight: 0,
  };
}

function findOverlay(overlays: FxOverlaySpec[], fxType: string): FxOverlaySpec | undefined {
  return overlays.find((o) => o.fx_type === fxType);
}

export function computeLiveDeckState(
  currentTimeSec: number,
  payload: LiveDeckPayload | null,
  isPlaying: boolean,
  manualPadBoosts: Partial<Record<FxPadKey, number>> = {},
  manualSamplerBoosts: Partial<Record<SamplerPadKey, number>> = {},
  manualExtendedFxBoosts: Partial<Record<ExtendedFxKey, number>> = {},
): LiveDeckState {
  const t = Math.max(0, currentTimeSec);

  const defaultPads: FxPadRuntime[] = FX_PAD_DEFS.map((def) => {
    const manual = clamp(manualPadBoosts[def.key] ?? 0, 0, 1);
    return {
      ...def,
      active: manual > 0.05,
      intensity: manual,
    };
  });

  const defaultSamplerPads: SamplerPadRuntime[] = SAMPLER_PAD_DEFS.map((def) => {
    const manual = clamp(manualSamplerBoosts[def.key] ?? 0, 0, 1);
    return {
      ...def,
      active: manual > 0.05,
      upcoming: false,
      intensity: manual,
    };
  });

  const defaultExtFx: ExtendedFxRuntime[] = EXTENDED_FX_DEFS.map((def) => {
    const manual = clamp(manualExtendedFxBoosts[def.key] ?? 0, 0, 1);
    return {
      ...def,
      active: manual > 0.05,
      upcoming: false,
      intensity: manual,
      subLabel: manual > 0.05 ? 'LIVE' : undefined,
    };
  });

  if (!payload || !payload.ready || payload.timeline.length === 0) {
    return {
      currentTimeSec: t,
      activeTrackIndex: 0,
      deckA: makeEmptyDeck('A'),
      deckB: makeEmptyDeck('B'),
      crossfader: -1,
      masterBpm: 136,
      beatPhase: 0,
      beatIndex: 1,
      barNumber: 1,
      activeTransition: null,
      transitionProgress: 0,
      nextTransition: null,
      nextTransitionInSec: null,
      fxPads: defaultPads,
      samplerPads: defaultSamplerPads,
      extendedFxUnits: defaultExtFx,
      totalSamplerHits: 0,
      nextSamplerInSec: null,
      activeFxLabels: [],
      transitionMoodIntensity: 0,
    };
  }

  const timeline = payload.timeline;
  const transitions = payload.transitions;

  // 1. Check if we are currently inside an active transition window
  let activeTransition: LiveTransitionWindow | null = null;
  for (const tr of transitions) {
    if (t >= tr.start_sec && t <= tr.end_sec) {
      activeTransition = tr;
      break;
    }
  }

  // 2. Find next upcoming transition
  let nextTransition: LiveTransitionWindow | null = null;
  for (const tr of transitions) {
    if (tr.start_sec > t) {
      nextTransition = tr;
      break;
    }
  }
  const nextTransitionInSec = nextTransition ? Math.max(0, nextTransition.start_sec - t) : null;

  // 3. Determine primary & cued track indices
  let activeTrackIdx = 0;
  for (let i = 0; i < timeline.length; i++) {
    if (t >= timeline[i].solo_start_sec) {
      activeTrackIdx = i;
    }
  }

  let trackA: LiveTimelineTrack | null = null;
  let trackB: LiveTimelineTrack | null = null;
  let outDeck: DeckId = 'A';
  let inDeck: DeckId = 'B';

  if (activeTransition) {
    const tOut = timeline[activeTransition.index] ?? timeline[activeTrackIdx];
    const tIn = timeline[activeTransition.index + 1] ?? null;
    outDeck = activeTransition.from_deck;
    inDeck = activeTransition.to_deck;
    if (outDeck === 'A') {
      trackA = tOut;
      trackB = tIn;
    } else {
      trackB = tOut;
      trackA = tIn;
    }
  } else {
    const primary = timeline[activeTrackIdx];
    const upcoming = timeline[activeTrackIdx + 1] ?? null;
    const prev = activeTrackIdx > 0 ? timeline[activeTrackIdx - 1] : null;
    if (primary.deck === 'A') {
      trackA = primary;
      trackB = upcoming ?? prev;
    } else {
      trackB = primary;
      trackA = upcoming ?? prev;
    }
    outDeck = primary.deck;
    inDeck = primary.deck === 'A' ? 'B' : 'A';
  }

  // 4. Master BPM & beat clock
  let masterBpm = timeline[activeTrackIdx]?.bpm || 136;
  let transitionProgress = 0;
  if (activeTransition) {
    const span = Math.max(0.25, activeTransition.end_sec - activeTransition.start_sec);
    transitionProgress = clamp((t - activeTransition.start_sec) / span, 0, 1);
    const tOut = timeline[activeTransition.index];
    const targetBpm = activeTransition.target_bpm || tOut?.bpm || 136;
    const startBpm = tOut?.bpm || targetBpm;
    masterBpm = startBpm + (targetBpm - startBpm) * smoothstep(0, 1, transitionProgress);
  }

  const beatDur = 60 / Math.max(60, masterBpm);
  const totalBeats = t / beatDur;
  const beatPhase = totalBeats - Math.floor(totalBeats);
  const beatIndex = (Math.floor(totalBeats) % 4) + 1;
  const barNumber = Math.floor(totalBeats / 4) + 1;

  // 5. Compute Crossfader, Faders, EQ, Filter, Platter Speeds & FX Pads
  let crossfader = outDeck === 'A' ? -1 : 1;
  let outFader = 1;
  let inFader = 0;
  const outEq: EqState = { hi: 0, mid: 0, low: 0 };
  const inEq: EqState = { hi: 0, mid: 0, low: 0 };
  let outFilter = 0;
  let inFilter = 0;
  let outPlatterSpeed = isPlaying ? 1 : 0;
  let inPlatterSpeed = 0;
  let outStatus: DeckStatusBadge = 'ON AIR';
  let inStatus: DeckStatusBadge = (inDeck === 'A' ? trackA : trackB) ? 'CUE READY' : 'STANDBY';

  const padIntensity: Record<FxPadKey, number> = {
    filter_sweep: 0,
    vocal_echo_out: 0,
    spiral_out: 0,
    loop_roll: 0,
    trans_gate: 0,
    riser_build: 0,
    reverb_wash: 0,
    brake_spin: 0,
  };
  const padSubLabel: Partial<Record<FxPadKey, string>> = {};
  const activeFxLabels: string[] = [];

  let useExplicitGains = false;
  let outGain = 1;
  let inGain = 0;

  if (activeTransition) {
    const p = transitionProgress;
    const span = Math.max(0.25, activeTransition.end_sec - activeTransition.start_sec);
    const swapSec = resolveSwapSec(activeTransition);
    const swapProgress = clamp((swapSec - activeTransition.start_sec) / span, 0, 1);
    const entryMode: TrackBEntryMode = activeTransition.track_b_entry_mode ?? 'transition_start';
    const isAtSwap = entryMode !== 'transition_start';
    const bEntered = !isAtSwap || t >= swapSec;

    const cfCurve: CrossfaderCurve = activeTransition.crossfader_curve ?? 'auto';
    const cfSpeed: CrossfaderSpeed = activeTransition.crossfader_speed ?? 'auto';
    const cfBeats =
      typeof activeTransition.crossfader_beats === 'number' &&
      Number.isFinite(activeTransition.crossfader_beats) &&
      activeTransition.crossfader_beats > 0
        ? activeTransition.crossfader_beats
        : null;
    const isLegacyXf = cfCurve === 'auto' && cfSpeed === 'auto' && cfBeats === null;
    const xfWin = resolveCrossfaderWindowSec(activeTransition, swapSec);

    outStatus = 'MIXING';
    inStatus = bEntered ? 'MIXING' : 'CUE READY';
    inPlatterSpeed = bEntered && isPlaying ? 1 : 0;

    const swapWindowLo = clamp(swapProgress - 0.06, 0, 1);
    const swapWindowHi = clamp(swapProgress + 0.06, 0, 1);
    const extSwapLo = clamp(swapProgress - 0.04, 0, 1);
    const extSwapHi = clamp(swapProgress + 0.04, 0, 1);

    if (isLegacyXf) {
      // Legacy base transition choreography (100% backward-compatible when R3 fields are auto/unset)
      switch (activeTransition.base_transition) {
        case 'bass_swap': {
          const blend = smoothstep(0.05, 0.95, p);
          crossfader = outDeck === 'A' ? -1 + 2 * blend : 1 - 2 * blend;
          outFader = 1 - smoothstep(0.65, 1.0, p) * 0.85;
          inFader = smoothstep(0.0, 0.35, p);
          // Classic DJ Bass Swap: incoming low starts cut (-0.95), snaps to 0 at swapProgress while outgoing cuts!
          const swap = smoothstep(swapWindowLo, swapWindowHi, p);
          outEq.low = -0.95 * swap;
          inEq.low = -0.95 * (1 - swap);
          outEq.mid = -0.25 * smoothstep(0.55, 0.95, p);
          inEq.hi = -0.2 * (1 - smoothstep(0.0, 0.4, p));
          break;
        }
        case 'drop_cut': {
          // Build tension on outgoing, then SLAM crossfader at p ~ 0.85
          const slam = smoothstep(0.82, 0.92, p);
          crossfader = outDeck === 'A' ? -1 + 2 * slam : 1 - 2 * slam;
          outFader = 1 - slam;
          inFader = slam > 0.1 ? 1 : 0.15;
          outEq.low = -0.75 * smoothstep(0.45, 0.84, p);
          inEq.low = 0;
          break;
        }
        case 'virtual_extended_mix': {
          const blend = smoothstep(0.08, 0.92, p);
          crossfader = outDeck === 'A' ? -1 + 2 * blend : 1 - 2 * blend;
          outFader = 1 - smoothstep(0.55, 1.0, p);
          inFader = smoothstep(0.0, 0.45, p);
          const swap = smoothstep(extSwapLo, extSwapHi, p);
          outEq.low = -0.9 * swap;
          inEq.low = -0.9 * (1 - swap);
          break;
        }
        case 'vocal_bridge_mashup': {
          const blend = smoothstep(0.12, 0.88, p);
          crossfader = outDeck === 'A' ? -1 + 2 * blend : 1 - 2 * blend;
          outFader = 1 - smoothstep(0.7, 1.0, p);
          inFader = smoothstep(0.0, 0.3, p);
          // Carve mid slightly on incoming so outgoing vocal shines, then release
          inEq.mid = -0.55 * (1 - smoothstep(0.6, 0.92, p));
          outEq.low = -0.85 * smoothstep(0.2, 0.5, p);
          inEq.low = -0.3 * (1 - smoothstep(0.35, 0.6, p));
          break;
        }
        case 'drop_to_breakdown': {
          const blend = smoothstep(0.2, 0.85, p);
          crossfader = outDeck === 'A' ? -1 + 2 * blend : 1 - 2 * blend;
          outFader = 1 - smoothstep(0.4, 0.9, p);
          inFader = smoothstep(0.15, 0.65, p);
          outEq.low = -0.85 * smoothstep(0.1, 0.5, p);
          outEq.hi = -0.35 * smoothstep(0.3, 0.8, p);
          break;
        }
      }

      if (isAtSwap) {
        useExplicitGains = true;
        const xfR = (crossfader + 1) * 0.5;
        const xfL = 1 - xfR;
        const xfOutW =
          outDeck === 'A'
            ? Math.sqrt(clamp(xfL * 1.4, 0, 1))
            : Math.sqrt(clamp(xfR * 1.4, 0, 1));
        outGain = clamp(outFader * xfOutW, 0, 1);
      }
    } else {
      // R3 parameterized crossfader curve & speed (1:1 parity with transitions.py & fx.py)
      useExplicitGains = true;
      const winDur = Math.max(1e-4, xfWin.xfEndSec - xfWin.xfStartSec);
      const u =
        t <= xfWin.xfStartSec
          ? 0
          : t >= xfWin.xfEndSec
            ? 1
            : (t - xfWin.xfStartSec) / winDur;
      const { cfOut, cfIn, xfNorm } = evalCrossfaderCurve(u, xfWin.resolvedCurve, winDur);

      crossfader = outDeck === 'A' ? -1 + 2 * xfNorm : 1 - 2 * xfNorm;
      outGain = cfOut;
      inGain = cfIn;
      outFader = 1;
      inFader = t >= xfWin.xfStartSec ? 1 : 0;

      switch (activeTransition.base_transition) {
        case 'bass_swap': {
          const swap = smoothstep(swapWindowLo, swapWindowHi, p);
          outEq.low = -0.95 * swap;
          if (!isAtSwap) inEq.low = -0.95 * (1 - swap);
          outEq.mid = -0.25 * smoothstep(0.55, 0.95, p);
          if (!isAtSwap) inEq.hi = -0.2 * (1 - smoothstep(0.0, 0.4, p));
          break;
        }
        case 'virtual_extended_mix': {
          const swap = smoothstep(extSwapLo, extSwapHi, p);
          outEq.low = -0.9 * swap;
          if (!isAtSwap) inEq.low = -0.9 * (1 - swap);
          break;
        }
        case 'drop_cut': {
          outEq.low = -0.75 * smoothstep(clamp(swapProgress - 0.35, 0, 1), Math.max(0.05, swapProgress), p);
          break;
        }
        case 'vocal_bridge_mashup': {
          outEq.low = -0.85 * smoothstep(0.2, 0.5, p);
          if (!isAtSwap) {
            inEq.mid = -0.55 * (1 - smoothstep(0.6, 0.92, p));
            inEq.low = -0.3 * (1 - smoothstep(0.35, 0.6, p));
          }
          break;
        }
        case 'drop_to_breakdown': {
          outEq.low = -0.85 * smoothstep(0.1, 0.5, p);
          outEq.hi = -0.35 * smoothstep(0.3, 0.8, p);
          break;
        }
      }
    }

    // R2: Enforce Track B entry hold / clean launch at swap_sec across ALL base transitions
    if (isAtSwap) {
      if (!bEntered) {
        inStatus = 'CUE READY';
        inPlatterSpeed = 0;
        inFader = 0;
        inEq.hi = 0;
        inEq.mid = 0;
        inEq.low = 0;
        inGain = 0;
      } else {
        inStatus = 'MIXING';
        inPlatterSpeed = isPlaying ? 1 : 0;
        inFader = 1;
        inEq.hi = 0;
        inEq.mid = 0;
        inEq.low = 0;
        inGain = 1;
      }
    }

    // FX overlays choreography
    const overlays = activeTransition.fx_overlays || [];
    const usePreSwapFx = !isLegacyXf && xfWin.xfEndSec <= swapSec;
    const preSwapStart = Math.max(activeTransition.start_sec, swapSec - 4 * beatDur);
    const preSwapFxSweep =
      usePreSwapFx && t < swapSec && swapSec > preSwapStart
        ? Math.sin(clamp((t - preSwapStart) / (swapSec - preSwapStart), 0, 1) * Math.PI)
        : 0;

    const filterFx = findOverlay(overlays, 'filter_sweep');
    if (filterFx) {
      const dir = String(filterFx.params?.direction || 'hpf_up');
      const sweep = usePreSwapFx ? preSwapFxSweep : Math.sin(p * Math.PI);
      outFilter = dir.includes('lpf') ? -0.85 * sweep : 0.85 * sweep;
      padIntensity.filter_sweep = sweep > 0 ? clamp(0.35 + 0.65 * sweep, 0, 1) : 0;
      padSubLabel.filter_sweep = dir.includes('lpf') ? 'LPF' : 'HPF';
      activeFxLabels.push(dir.includes('lpf') ? 'LPF SWEEP' : 'HPF SWEEP');
    }

    const echoFx = findOverlay(overlays, 'vocal_echo_out');
    if (echoFx) {
      const env = smoothstep(0.25, 0.6, p) * (1 - 0.25 * smoothstep(0.9, 1.0, p));
      const pulse = 0.65 + 0.35 * Math.sin(totalBeats * Math.PI * 2.66);
      padIntensity.vocal_echo_out = clamp(env * pulse, 0.25, 1);
      padSubLabel.vocal_echo_out = `${echoFx.params?.delay_beats ?? 0.75}B`;
      activeFxLabels.push('VOCAL ECHO');
    }

    const spiralFx = findOverlay(overlays, 'spiral_out');
    if (spiralFx) {
      const env = smoothstep(0.2, 0.75, p);
      padIntensity.spiral_out = clamp(0.35 + 0.65 * env, 0, 1);
      activeFxLabels.push('SPIRAL OUT');
    }

    const rollFx = findOverlay(overlays, 'loop_roll');
    if (rollFx) {
      // Escalate subdivision visual: 1 -> 1/2 -> 1/4 -> 1/8
      const subdivLabel = p < 0.3 ? '1/1' : p < 0.55 ? '1/2' : p < 0.8 ? '1/4' : '1/8';
      const freq = p < 0.3 ? 1 : p < 0.55 ? 2 : p < 0.8 ? 4 : 8;
      const strobe = 0.5 + 0.5 * Math.sin(totalBeats * Math.PI * 2 * freq);
      padIntensity.loop_roll = clamp(0.45 + 0.55 * strobe, 0, 1);
      padSubLabel.loop_roll = subdivLabel;
      activeFxLabels.push(`LOOP ROLL ${subdivLabel}`);
    }

    const gateFx = findOverlay(overlays, 'trans_gate');
    if (gateFx) {
      const chop = Math.sin(totalBeats * Math.PI * 8) > 0 ? 1.0 : 0.35;
      padIntensity.trans_gate = chop;
      padSubLabel.trans_gate = '1/16';
      activeFxLabels.push('TRANS GATE');
    }

    const riserFx = findOverlay(overlays, 'riser_build');
    if (riserFx) {
      padIntensity.riser_build = clamp(0.25 + 0.75 * p, 0, 1);
      padSubLabel.riser_build = `${Math.round(p * 100)}%`;
      activeFxLabels.push('RISER BUILD');
    }

    const reverbFx = findOverlay(overlays, 'reverb_wash');
    if (reverbFx) {
      const wash = usePreSwapFx ? preSwapFxSweep : Math.sin(p * Math.PI);
      padIntensity.reverb_wash = wash > 0 ? clamp(0.35 + 0.65 * wash, 0, 1) : 0;
      activeFxLabels.push('REVERB WASH');
    }

    const brakeFx = findOverlay(overlays, 'vinyl_brake');
    if (brakeFx) {
      const brakeZone = smoothstep(0.55, 0.95, p);
      outPlatterSpeed = isPlaying ? Math.max(0.02, 1 - brakeZone * 0.98) : 0;
      if (brakeZone > 0.15) {
        outStatus = 'VINYL BRAKE';
      }
      padIntensity.brake_spin = clamp(0.3 + 0.7 * brakeZone, 0, 1);
      padSubLabel.brake_spin = 'BRAKE';
      activeFxLabels.push('VINYL BRAKE');
    }

    const spinFx = findOverlay(overlays, 'backspin');
    if (spinFx) {
      const spinZone = smoothstep(0.6, 0.95, p);
      if (spinZone > 0.1) {
        outPlatterSpeed = isPlaying ? -3.8 * spinZone : 0;
        outStatus = 'BACKSPIN';
      }
      padIntensity.brake_spin = clamp(0.35 + 0.65 * spinZone, 0, 1);
      padSubLabel.brake_spin = 'SPIN';
      activeFxLabels.push('BACKSPIN');
    }

    const pitchRiserFx = findOverlay(overlays, 'pitch_riser');
    if (pitchRiserFx) {
      padIntensity.riser_build = Math.max(padIntensity.riser_build, clamp(0.25 + 0.75 * p, 0, 1));
      padSubLabel.riser_build = 'UPLIFT';
      activeFxLabels.push('PITCH RISER');
    }

    const snareRollFx = findOverlay(overlays, 'pitched_snare_roll');
    if (snareRollFx) {
      const subdivLabel = p < 0.5 ? '1/4' : p < 0.75 ? '1/8' : '1/16';
      const freq = p < 0.5 ? 2 : p < 0.75 ? 4 : 8;
      const pulse = 0.5 + 0.5 * Math.sin(totalBeats * Math.PI * 2 * freq);
      padIntensity.loop_roll = Math.max(padIntensity.loop_roll, clamp(0.4 + 0.6 * pulse, 0, 1));
      padSubLabel.loop_roll = `SNARE ${subdivLabel}`;
      activeFxLabels.push(`SNARE ROLL ${subdivLabel}`);
    }

    const impactFx = findOverlay(overlays, 'impact_downlifter');
    if (impactFx) {
      const impactEnv = p >= 0.45 ? Math.exp(-3.0 * (p - 0.45)) : 0.25;
      padIntensity.riser_build = Math.max(padIntensity.riser_build, clamp(impactEnv, 0.25, 1));
      padSubLabel.riser_build = 'IMPACT';
      activeFxLabels.push('IMPACT + DOWNLIFTER');
    }

    const dubEchoFx = findOverlay(overlays, 'long_dub_echo');
    if (dubEchoFx) {
      const env = smoothstep(0.2, 0.55, p) * (1 - 0.2 * smoothstep(0.92, 1.0, p));
      const pulse = 0.65 + 0.35 * Math.sin(totalBeats * Math.PI * 2.66);
      padIntensity.vocal_echo_out = Math.max(
        padIntensity.vocal_echo_out,
        clamp(env * pulse, 0.3, 1),
      );
      padSubLabel.vocal_echo_out = 'DUB ECHO';
      activeFxLabels.push('LONG DUB ECHO');
    }

    const freezeFx = findOverlay(overlays, 'echo_freeze');
    if (freezeFx) {
      const sustain = p < 0.9 ? smoothstep(0.15, 0.45, p) : 1 - smoothstep(0.9, 1.0, p);
      padIntensity.reverb_wash = Math.max(padIntensity.reverb_wash, clamp(0.35 + 0.65 * sustain, 0, 1));
      padSubLabel.reverb_wash = 'FREEZE';
      activeFxLabels.push('ECHO FREEZE');
    }

    const flangerFx = findOverlay(overlays, 'flanger_phaser');
    if (flangerFx) {
      const fMode = String(flangerFx.params?.mode || 'flanger').toUpperCase();
      const sweep = 0.5 + 0.5 * Math.sin(p * Math.PI * 2);
      outFilter = 0.65 * Math.sin(p * Math.PI * 2);
      padIntensity.filter_sweep = Math.max(padIntensity.filter_sweep, clamp(0.35 + 0.65 * sweep, 0, 1));
      padSubLabel.filter_sweep = fMode === 'PHASER' ? 'PHASER' : fMode === 'JET' ? 'JET' : 'FLANGE';
      activeFxLabels.push(fMode);
    }

    const crushFx = findOverlay(overlays, 'bitcrush');
    if (crushFx) {
      const ramp = smoothstep(0.15, 0.95, p);
      padIntensity.trans_gate = Math.max(padIntensity.trans_gate, clamp(0.35 + 0.65 * ramp, 0, 1));
      padSubLabel.trans_gate = 'CRUSH';
      activeFxLabels.push('BITCRUSH');
    }

    const scratchFx = findOverlay(overlays, 'scratch_tone_play');
    if (scratchFx) {
      const sMode = String(scratchFx.params?.mode || 'baby_scratch');
      const sZone = smoothstep(0.25, 0.9, p);
      if (sZone > 0.1) {
        outPlatterSpeed = isPlaying ? Math.sin(totalBeats * Math.PI * 4) * 2.8 : 0;
      }
      padIntensity.brake_spin = Math.max(padIntensity.brake_spin, clamp(0.35 + 0.65 * sZone, 0, 1));
      padSubLabel.brake_spin = sMode === 'tone_play' ? 'TONE' : 'SCRATCH';
      activeFxLabels.push(sMode === 'tone_play' ? 'TONE PLAY' : 'SCRATCH FX');
    }
  } else {
    // Pre-cue spin-up hint 5 seconds before transition
    if (nextTransitionInSec !== null && nextTransitionInSec < 5) {
      inStatus = 'CUE READY';
    }
  }

  // Compute deck level weights from crossfader + fader
  const xfRight = (crossfader + 1) * 0.5; // 0 = full A, 1 = full B
  const xfLeft = 1 - xfRight;

  const buildDeck = (
    deck: DeckId,
    track: LiveTimelineTrack | null,
    isOut: boolean,
  ): DeckRuntimeState => {
    const fader = isOut ? outFader : inFader;
    const eq = isOut ? outEq : inEq;
    const filter = isOut ? outFilter : inFilter;
    const platterSpeed = isOut ? outPlatterSpeed : inPlatterSpeed;
    const status = isOut ? outStatus : inStatus;
    const xfWeight = deck === 'A' ? Math.sqrt(clamp(xfLeft * 1.4, 0, 1)) : Math.sqrt(clamp(xfRight * 1.4, 0, 1));
    const levelWeight = isPlaying
      ? activeTransition && useExplicitGains
        ? clamp(isOut ? outGain : inGain, 0, 1)
        : clamp(fader * xfWeight, 0, 1)
      : 0;

    let elapsed = 0;
    let remaining = 0;
    let progress = 0;
    if (track) {
      let effectiveStartSec = track.entry_sec;
      if (track.index > 0) {
        const entryTr =
          transitions.find((x) => x.index === track.index - 1) ??
          transitions[track.index - 1];
        const entryMode =
          track.track_b_entry_mode ?? entryTr?.track_b_entry_mode ?? 'transition_start';
        if (entryMode !== 'transition_start') {
          effectiveStartSec =
            typeof track.swap_sec === 'number' && Number.isFinite(track.swap_sec)
              ? track.swap_sec
              : entryTr
                ? resolveSwapSec(entryTr)
                : track.entry_sec;
        }
      }
      const trackDur = Math.max(1, track.end_sec - effectiveStartSec);
      if (t >= effectiveStartSec) {
        elapsed = clamp(t - effectiveStartSec, 0, trackDur);
        remaining = Math.max(0, track.end_sec - t);
        progress = clamp(elapsed / trackDur, 0, 1);
      } else {
        elapsed = 0;
        remaining = trackDur;
        progress = 0;
      }
    }

    const pitchPct =
      track && track.bpm > 0 ? ((masterBpm - track.bpm) / track.bpm) * 100 : 0;

    return {
      deck,
      track,
      status,
      isOnAir: status === 'ON AIR' || status === 'MIXING' || status === 'VINYL BRAKE' || status === 'BACKSPIN',
      trackElapsedSec: elapsed,
      trackRemainingSec: remaining,
      trackProgress: progress,
      fader,
      eq: { ...eq },
      filter,
      platterSpeed,
      pitchPct,
      levelWeight,
    };
  };

  const deckA = buildDeck('A', trackA, outDeck === 'A');
  const deckB = buildDeck('B', trackB, outDeck === 'B');

  const fxPads: FxPadRuntime[] = FX_PAD_DEFS.map((def) => {
    const manual = clamp(manualPadBoosts[def.key] ?? 0, 0, 1);
    const intensity = clamp(Math.max(padIntensity[def.key], manual), 0, 1);
    return {
      ...def,
      active: intensity > 0.08,
      intensity,
      subLabel: padSubLabel[def.key],
    };
  });

  // Compute R3 One-Shot Sampler pads runtime state
  const resolvedHits = resolveSamplerHits(payload);
  const samplerActiveIntensity: Partial<Record<SamplerPadKey, number>> = {};
  const samplerUpcoming: Partial<Record<SamplerPadKey, boolean>> = {};
  const samplerSubLabel: Partial<Record<SamplerPadKey, string>> = {};
  let nextSamplerInSec: number | null = null;

  for (const hit of resolvedHits) {
    const delta = hit.timeSec - t;
    if (delta <= 0.12 && delta >= -1.4) {
      const env = clamp(1 - Math.max(0, -delta) / 1.4, 0.25, 1);
      samplerActiveIntensity[hit.padKey] = Math.max(samplerActiveIntensity[hit.padKey] ?? 0, env);
      samplerSubLabel[hit.padKey] = 'FIRE';
    } else if (delta > 0.12 && delta <= 8.0) {
      samplerUpcoming[hit.padKey] = true;
      if (!samplerSubLabel[hit.padKey]) {
        samplerSubLabel[hit.padKey] = `${Math.ceil(delta)}s`;
      }
    }
    if (delta > 0 && (nextSamplerInSec === null || delta < nextSamplerInSec)) {
      nextSamplerInSec = delta;
    }
  }

  const samplerPads: SamplerPadRuntime[] = SAMPLER_PAD_DEFS.map((def) => {
    const manual = clamp(manualSamplerBoosts[def.key] ?? 0, 0, 1);
    const intensity = clamp(Math.max(samplerActiveIntensity[def.key] ?? 0, manual), 0, 1);
    return {
      ...def,
      active: intensity > 0.08,
      upcoming: Boolean(samplerUpcoming[def.key]) && intensity <= 0.08,
      intensity,
      subLabel: intensity > 0.08 ? samplerSubLabel[def.key] || 'FIRE' : samplerSubLabel[def.key],
    };
  });

  // Compute dedicated Extended FX Rack (R1/R2/R4) units
  const activeOverlayTypes = new Set<string>(
    (activeTransition?.fx_overlays || []).map((o) => o.fx_type),
  );
  const upcomingOverlayTypes = new Set<string>(
    !activeTransition && nextTransition && nextTransitionInSec !== null && nextTransitionInSec <= 15
      ? (nextTransition.fx_overlays || []).map((o) => o.fx_type)
      : [],
  );

  const extendedFxUnits: ExtendedFxRuntime[] = EXTENDED_FX_DEFS.map((def) => {
    const manual = clamp(manualExtendedFxBoosts[def.key] ?? 0, 0, 1);
    const autoAct = activeOverlayTypes.has(def.key);
    const isAct = autoAct || manual > 0.05;
    const isUp = !isAct && upcomingOverlayTypes.has(def.key);
    const parentPad = fxPads.find((p) => p.key === def.padKey);
    const intensity = isAct
      ? Math.max(manual, autoAct ? Math.max(0.45, parentPad?.intensity ?? 0.7) : 0)
      : 0;
    return {
      ...def,
      active: isAct,
      upcoming: isUp,
      intensity,
      subLabel: manual > 0.05 ? 'LIVE' : autoAct ? parentPad?.subLabel || 'ON' : isUp ? 'NEXT' : undefined,
    };
  });

  const maxManualBoost = Math.max(
    Object.values(manualPadBoosts).reduce<number>((acc, v) => Math.max(acc, v ?? 0), 0),
    Object.values(manualSamplerBoosts).reduce<number>((acc, v) => Math.max(acc, v ?? 0), 0),
    Object.values(manualExtendedFxBoosts).reduce<number>((acc, v) => Math.max(acc, v ?? 0), 0),
  );
  const transitionMoodIntensity = activeTransition
    ? clamp(0.45 + 0.55 * Math.sin(transitionProgress * Math.PI), 0, 1)
    : clamp(maxManualBoost * 0.7, 0, 1);

  return {
    currentTimeSec: t,
    activeTrackIndex: activeTrackIdx,
    deckA,
    deckB,
    crossfader,
    masterBpm,
    beatPhase,
    beatIndex,
    barNumber,
    activeTransition,
    transitionProgress,
    nextTransition,
    nextTransitionInSec,
    fxPads,
    samplerPads,
    extendedFxUnits,
    totalSamplerHits: resolvedHits.length,
    nextSamplerInSec,
    activeFxLabels,
    transitionMoodIntensity,
  };
}
