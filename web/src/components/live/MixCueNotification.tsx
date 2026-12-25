import React from 'react';
import { BellRing, Sparkles, Zap } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { TranslationKey } from '../../i18n/translations';
import {
  BASE_TRANSITION_LABELS,
  resolveCrossfaderWindowSec,
  resolveSwapSec,
  type FxPadKey,
  type LiveDeckState,
} from '../../live/choreography';
import type { LiveTransitionWindow } from '../../types/dijay';

interface Props {
  deckState: LiveDeckState;
  onTriggerPad: (key: FxPadKey) => void;
}

type ActionIconType =
  | 'jog_spin'
  | 'jog_backspin'
  | 'jog_brake'
  | 'knob_twist'
  | 'fader_slide'
  | 'pad_press'
  | 'riser_up';

interface DjActionCue {
  id: string;
  title: string;
  detail: string;
  iconType: ActionIconType;
  accent: 'cyan' | 'fuchsia' | 'amber' | 'rose' | 'emerald';
  phase: 'prepare' | 'now' | 'done';
  padKey?: FxPadKey;
}

const PRE_ALERT_WINDOW_SEC = 15;

const AnimatedActionIcon: React.FC<{
  type: ActionIconType;
  accent: DjActionCue['accent'];
  active: boolean;
}> = ({ type, accent, active }) => {
  const strokeColor =
    accent === 'cyan'
      ? '#22d3ee'
      : accent === 'fuchsia'
      ? '#e879f9'
      : accent === 'amber'
      ? '#fbbf24'
      : accent === 'rose'
      ? '#fb7185'
      : '#34d399';

  const bgClass =
    accent === 'cyan'
      ? 'bg-cyan-500/15 border-cyan-400/40'
      : accent === 'fuchsia'
      ? 'bg-fuchsia-500/15 border-fuchsia-400/40'
      : accent === 'amber'
      ? 'bg-amber-500/15 border-amber-400/40'
      : accent === 'rose'
      ? 'bg-rose-500/15 border-rose-400/40'
      : 'bg-emerald-500/15 border-emerald-400/40';

  return (
    <div
      className={`relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border ${bgClass} ${
        active ? 'shadow-[0_0_16px_rgba(232,121,249,0.45)]' : ''
      }`}
    >
      {type === 'jog_spin' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6 animate-[spin_2.2s_linear_infinite]">
          <circle cx="18" cy="18" r="14" fill="none" stroke={strokeColor} strokeWidth="2.2" strokeDasharray="18 6" />
          <circle cx="18" cy="18" r="6" fill="none" stroke={strokeColor} strokeWidth="1.8" opacity="0.7" />
          <line x1="18" y1="4" x2="18" y2="11" stroke="#ffffff" strokeWidth="2.4" strokeLinecap="round" />
        </svg>
      )}

      {type === 'jog_backspin' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6 animate-dj-spin-reverse">
          <circle cx="18" cy="18" r="14" fill="none" stroke={strokeColor} strokeWidth="2.4" strokeDasharray="12 5" />
          <path d="M10 10 L6 16 L13 15 Z" fill={strokeColor} />
          <circle cx="18" cy="18" r="4" fill={strokeColor} />
        </svg>
      )}

      {type === 'jog_brake' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6 animate-pulse">
          <circle cx="18" cy="18" r="13" fill="none" stroke={strokeColor} strokeWidth="2.2" />
          <rect x="13" y="13" width="10" height="10" rx="2" fill={strokeColor} />
        </svg>
      )}

      {type === 'knob_twist' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6">
          <path
            d="M8 26 A13 13 0 1 1 28 26"
            fill="none"
            stroke={strokeColor}
            strokeWidth="2"
            strokeLinecap="round"
            opacity="0.45"
          />
          <g className="origin-center animate-dj-knob" style={{ transformOrigin: '18px 18px' }}>
            <circle cx="18" cy="18" r="9" fill="#18181b" stroke={strokeColor} strokeWidth="2" />
            <line x1="18" y1="10" x2="18" y2="16" stroke="#ffffff" strokeWidth="2.4" strokeLinecap="round" />
          </g>
        </svg>
      )}

      {type === 'fader_slide' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6">
          <line x1="4" y1="18" x2="32" y2="18" stroke={strokeColor} strokeWidth="2.4" strokeLinecap="round" opacity="0.45" />
          <g className="animate-dj-fader">
            <rect x="14" y="9" width="8" height="18" rx="2" fill={strokeColor} />
            <line x1="18" y1="12" x2="18" y2="24" stroke="#09090b" strokeWidth="1.8" strokeLinecap="round" />
          </g>
        </svg>
      )}

      {type === 'pad_press' && (
        <div className="relative flex items-center justify-center">
          <span
            className="absolute h-6 w-6 rounded-md animate-ping opacity-35"
            style={{ backgroundColor: strokeColor }}
          />
          <div
            className="animate-dj-pad flex h-5 w-5 items-center justify-center rounded-md border border-white/60"
            style={{ backgroundColor: strokeColor }}
          >
            <div className="h-1.5 w-1.5 rounded-full bg-zinc-950" />
          </div>
        </div>
      )}

      {type === 'riser_up' && (
        <svg viewBox="0 0 36 36" className="h-6 w-6 animate-bounce">
          <path
            d="M8 24 L18 12 L28 24"
            fill="none"
            stroke={strokeColor}
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d="M12 29 L18 21 L24 29"
            fill="none"
            stroke={strokeColor}
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            opacity="0.65"
          />
        </svg>
      )}
    </div>
  );
};

function buildActionCues(
  tr: LiveTransitionWindow,
  isLive: boolean,
  progress: number,
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string,
): DjActionCue[] {
  const cues: DjActionCue[] = [];
  const inAccent = tr.to_deck === 'A' ? 'cyan' : 'fuchsia';
  const span = Math.max(0.25, tr.end_sec - tr.start_sec);
  const swapSec = resolveSwapSec(tr);
  const swapProgress = Math.max(0, Math.min(1, (swapSec - tr.start_sec) / span));
  const entryMode = tr.track_b_entry_mode ?? 'transition_start';
  const isAtSwap = entryMode !== 'transition_start';
  const hasCustomXf = Boolean(
    (tr.crossfader_speed && tr.crossfader_speed !== 'auto') ||
      (tr.crossfader_curve && tr.crossfader_curve !== 'auto') ||
      tr.crossfader_beats != null,
  );
  const xfWin = resolveCrossfaderWindowSec(tr, swapSec);
  const xfStartProg = Math.max(0, Math.min(1, (xfWin.xfStartSec - tr.start_sec) / span));
  const xfEndProg = Math.max(xfStartProg, Math.min(1, (xfWin.xfEndSec - tr.start_sec) / span));

  // 1. Platter / Deck sync / R2 Entry cue
  if (isAtSwap) {
    const bEntered = isLive && progress >= swapProgress;
    if (!bEntered) {
      cues.push({
        id: 'platter_sync',
        title: t('cue.cueHoldTitle', { deck: tr.to_deck, bpm: tr.target_bpm.toFixed(0) }),
        detail:
          entryMode === 'start_zero_at_swap'
            ? t('cue.cueHoldDetailZero')
            : t('cue.cueHoldDetailCueIn', { bar: tr.cue_in_bar ?? 1 }),
        iconType: 'jog_brake',
        accent: 'amber',
        phase: isLive ? 'now' : 'prepare',
      });
    } else {
      cues.push({
        id: 'platter_sync',
        title: t('cue.launchAtSwapTitle', { deck: tr.to_deck }),
        detail:
          entryMode === 'start_zero_at_swap'
            ? t('cue.launchAtSwapDetailZero')
            : t('cue.launchAtSwapDetailCueIn', { bar: tr.cue_in_bar ?? 1 }),
        iconType: 'jog_spin',
        accent: inAccent,
        phase: progress <= Math.min(1, swapProgress + 0.28) ? 'now' : 'done',
      });
    }
  } else {
    cues.push({
      id: 'platter_sync',
      title: t('cue.platterTitle', { deck: tr.to_deck, bpm: tr.target_bpm.toFixed(0) }),
      detail: isLive ? t('cue.platterDetailLive') : t('cue.platterDetailPrep'),
      iconType: 'jog_spin',
      accent: inAccent,
      phase: isLive ? (progress < 0.35 ? 'now' : 'done') : 'prepare',
    });
  }

  // 2. Base transition & R3 crossfader gesture
  const swapLo = Math.max(0, swapProgress - 0.15);
  const swapHi = Math.min(1, swapProgress + 0.2);

  if (hasCustomXf) {
    const curveLabel = t(`deck.xfCurve.${xfWin.resolvedCurve}` as TranslationKey);
    const xfPhase: DjActionCue['phase'] = isLive
      ? progress >= Math.max(0, xfStartProg - 0.06) && progress <= Math.min(1, xfEndProg + 0.1)
        ? 'now'
        : progress > xfEndProg + 0.1
          ? 'done'
          : 'prepare'
      : 'prepare';

    let xfTitle = t('cue.xfMediumTitle', { to: tr.to_deck });
    let xfDetail = t('cue.xfMediumDetail', {
      beats: String(tr.crossfader_beats ?? 8),
      curve: curveLabel,
    });
    let xfAccent: DjActionCue['accent'] = 'cyan';

    if (xfWin.effSpeed === 'slow') {
      xfTitle = t('cue.xfSlowTitle', { to: tr.to_deck });
      xfDetail = t('cue.xfSlowDetail', { curve: curveLabel });
      xfAccent = 'cyan';
    } else if (xfWin.effSpeed === 'fast') {
      xfTitle = t('cue.xfFastTitle', { to: tr.to_deck });
      xfDetail = t('cue.xfFastDetail', { curve: curveLabel });
      xfAccent = 'amber';
    } else if (xfWin.effSpeed === 'slam') {
      xfTitle = t('cue.xfSlamTitle', { to: tr.to_deck });
      xfDetail = t('cue.xfSlamDetail', { curve: curveLabel });
      xfAccent = 'rose';
    } else if (xfWin.effSpeed === 'instant') {
      xfTitle = t('cue.xfInstantTitle', { to: tr.to_deck });
      xfDetail = t('cue.xfInstantDetail', { curve: curveLabel });
      xfAccent = 'rose';
    }

    cues.push({
      id: 'xf_motion',
      title: xfTitle,
      detail: xfDetail,
      iconType: 'fader_slide',
      accent: xfAccent,
      phase: xfPhase,
    });
  }

  switch (tr.base_transition) {
    case 'bass_swap':
    case 'virtual_extended_mix':
      cues.push({
        id: 'base_bass_swap',
        title: t('cue.bassSwapTitle'),
        detail: t('cue.bassSwapDetail', { from: tr.from_deck, to: tr.to_deck }),
        iconType: 'knob_twist',
        accent: 'amber',
        phase: isLive ? (progress >= swapLo && progress <= swapHi ? 'now' : progress > swapHi ? 'done' : 'prepare') : 'prepare',
      });
      break;
    case 'drop_cut':
      if (!hasCustomXf) {
        cues.push({
          id: 'base_drop_cut',
          title: t('cue.dropCutTitle', { to: tr.to_deck }),
          detail: t('cue.dropCutDetail'),
          iconType: 'fader_slide',
          accent: 'rose',
          phase: isLive ? (progress >= 0.7 ? 'now' : 'prepare') : 'prepare',
        });
      }
      break;
    case 'vocal_bridge_mashup':
      cues.push({
        id: 'base_vocal',
        title: t('cue.vocalTitle', { to: tr.to_deck }),
        detail: t('cue.vocalDetail'),
        iconType: 'knob_twist',
        accent: 'emerald',
        phase: isLive ? (progress >= 0.2 && progress <= 0.8 ? 'now' : progress > 0.8 ? 'done' : 'prepare') : 'prepare',
      });
      break;
    case 'drop_to_breakdown':
      if (!hasCustomXf) {
        cues.push({
          id: 'base_breakdown',
          title: t('cue.breakdownTitle', { to: tr.to_deck }),
          detail: t('cue.breakdownDetail'),
          iconType: 'fader_slide',
          accent: 'cyan',
          phase: isLive ? (progress >= 0.25 && progress <= 0.85 ? 'now' : progress > 0.85 ? 'done' : 'prepare') : 'prepare',
        });
      }
      break;
  }

  // 3. FX Overlays cues (up to 3 most prominent)
  for (const fx of (tr.fx_overlays || []).slice(0, 3)) {
    switch (fx.fx_type) {
      case 'filter_sweep': {
        const isLpf = String(fx.params?.direction || '').includes('lpf');
        cues.push({
          id: 'fx_filter',
          title: t('cue.filterTitle', { dir: isLpf ? t('cue.filterLpf') : t('cue.filterHpf') }),
          detail: t('cue.filterDetail', { from: tr.from_deck }),
          iconType: 'knob_twist',
          accent: 'cyan',
          phase: isLive ? (progress >= 0.15 && progress <= 0.85 ? 'now' : progress > 0.85 ? 'done' : 'prepare') : 'prepare',
          padKey: 'filter_sweep',
        });
        break;
      }
      case 'vocal_echo_out':
        cues.push({
          id: 'fx_echo',
          title: t('cue.echoTitle'),
          detail: t('cue.echoDetail', { beats: String(fx.params?.delay_beats ?? 0.75) }),
          iconType: 'pad_press',
          accent: 'cyan',
          phase: isLive ? (progress >= 0.35 ? 'now' : 'prepare') : 'prepare',
          padKey: 'vocal_echo_out',
        });
        break;
      case 'spiral_out':
        cues.push({
          id: 'fx_spiral',
          title: t('cue.spiralTitle'),
          detail: t('cue.spiralDetail'),
          iconType: 'pad_press',
          accent: 'fuchsia',
          phase: isLive ? (progress >= 0.3 ? 'now' : 'prepare') : 'prepare',
          padKey: 'spiral_out',
        });
        break;
      case 'loop_roll':
        cues.push({
          id: 'fx_roll',
          title: t('cue.rollTitle'),
          detail: t('cue.rollDetail'),
          iconType: 'pad_press',
          accent: 'amber',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'loop_roll',
        });
        break;
      case 'trans_gate':
        cues.push({
          id: 'fx_gate',
          title: t('cue.gateTitle'),
          detail: t('cue.gateDetail'),
          iconType: 'pad_press',
          accent: 'emerald',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'trans_gate',
        });
        break;
      case 'riser_build':
        cues.push({
          id: 'fx_riser',
          title: t('cue.riserTitle'),
          detail: t('cue.riserDetail'),
          iconType: 'riser_up',
          accent: 'rose',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'riser_build',
        });
        break;
      case 'reverb_wash':
        cues.push({
          id: 'fx_reverb',
          title: t('cue.reverbTitle'),
          detail: t('cue.reverbDetail'),
          iconType: 'pad_press',
          accent: 'fuchsia',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'reverb_wash',
        });
        break;
      case 'vinyl_brake':
        cues.push({
          id: 'fx_brake',
          title: t('cue.brakeTitle', { from: tr.from_deck }),
          detail: t('cue.brakeDetail'),
          iconType: 'jog_brake',
          accent: 'rose',
          phase: isLive ? (progress >= 0.55 ? 'now' : 'prepare') : 'prepare',
          padKey: 'brake_spin',
        });
        break;
      case 'backspin':
        cues.push({
          id: 'fx_backspin',
          title: t('cue.backspinTitle', { from: tr.from_deck }),
          detail: t('cue.backspinDetail'),
          iconType: 'jog_backspin',
          accent: 'amber',
          phase: isLive ? (progress >= 0.6 ? 'now' : 'prepare') : 'prepare',
          padKey: 'brake_spin',
        });
        break;
      case 'pitch_riser':
        cues.push({
          id: 'fx_pitch_riser',
          title: t('cue.pitchRiserTitle'),
          detail: t('cue.pitchRiserDetail', { bars: String(fx.params?.bars ?? 8) }),
          iconType: 'riser_up',
          accent: 'rose',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'riser_build',
        });
        break;
      case 'pitched_snare_roll':
        cues.push({
          id: 'fx_snare_roll',
          title: t('cue.snareRollTitle'),
          detail: t('cue.snareRollDetail'),
          iconType: 'pad_press',
          accent: 'amber',
          phase: isLive ? (progress >= 0.25 ? 'now' : 'prepare') : 'prepare',
          padKey: 'loop_roll',
        });
        break;
      case 'impact_downlifter':
        cues.push({
          id: 'fx_impact',
          title: t('cue.impactTitle'),
          detail: t('cue.impactDetail'),
          iconType: 'pad_press',
          accent: 'rose',
          phase: isLive ? (progress >= 0.45 ? 'now' : 'prepare') : 'prepare',
          padKey: 'riser_build',
        });
        break;
      case 'long_dub_echo':
        cues.push({
          id: 'fx_dub_echo',
          title: t('cue.dubEchoTitle'),
          detail: t('cue.dubEchoDetail', { fb: String(fx.params?.feedback ?? 0.8) }),
          iconType: 'pad_press',
          accent: 'cyan',
          phase: isLive ? (progress >= 0.3 ? 'now' : 'prepare') : 'prepare',
          padKey: 'vocal_echo_out',
        });
        break;
      case 'echo_freeze':
        cues.push({
          id: 'fx_echo_freeze',
          title: t('cue.echoFreezeTitle'),
          detail: t('cue.echoFreezeDetail'),
          iconType: 'pad_press',
          accent: 'fuchsia',
          phase: isLive ? (progress >= 0.25 ? 'now' : 'prepare') : 'prepare',
          padKey: 'reverb_wash',
        });
        break;
      case 'flanger_phaser':
        cues.push({
          id: 'fx_flanger',
          title: t('cue.flangerTitle', { mode: String(fx.params?.mode || 'FLANGER').toUpperCase() }),
          detail: t('cue.flangerDetail', { from: tr.from_deck }),
          iconType: 'knob_twist',
          accent: 'cyan',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'filter_sweep',
        });
        break;
      case 'bitcrush':
        cues.push({
          id: 'fx_bitcrush',
          title: t('cue.bitcrushTitle'),
          detail: t('cue.bitcrushDetail', { bits: String(fx.params?.bit_depth ?? 6) }),
          iconType: 'knob_twist',
          accent: 'emerald',
          phase: isLive ? 'now' : 'prepare',
          padKey: 'trans_gate',
        });
        break;
      case 'scratch_tone_play':
        cues.push({
          id: 'fx_scratch',
          title: t('cue.scratchTitle', {
            mode: String(fx.params?.mode || 'BABY SCRATCH').replace('_', ' ').toUpperCase(),
          }),
          detail: t('cue.scratchDetail', { from: tr.from_deck }),
          iconType: 'jog_backspin',
          accent: 'amber',
          phase: isLive ? (progress >= 0.3 ? 'now' : 'prepare') : 'prepare',
          padKey: 'brake_spin',
        });
        break;
    }
  }

  // 4. Transition R3 One-Shot Sampler cues (up to 2)
  for (const [sIdx, ev] of (tr.sampler_events || []).slice(0, 2).entries()) {
    const soundLabel = ev.wav_path
      ? ev.wav_path.split('/').pop() || 'CUSTOM WAV'
      : ev.sound.replace(/_/g, ' ').toUpperCase();
    const anchor = ev.anchor || 'transition_end';
    const triggerPct = anchor === 'transition_start' ? 0.05 : anchor === 'swap' ? swapProgress : 0.85;
    cues.push({
      id: `sampler_${sIdx}`,
      title: t('cue.samplerTitle', { sound: soundLabel }),
      detail: t('cue.samplerDetail', { anchor }),
      iconType: 'pad_press',
      accent: 'amber',
      phase: isLive ? (progress >= triggerPct - 0.12 && progress <= triggerPct + 0.2 ? 'now' : progress > triggerPct + 0.2 ? 'done' : 'prepare') : 'prepare',
    });
  }

  return cues;
}

export const MixCueNotification: React.FC<Props> = ({ deckState, onTriggerPad }) => {
  const { t } = useI18n();
  const activeTr = deckState.activeTransition;
  const nextTr = deckState.nextTransition;
  const countdown = deckState.nextTransitionInSec;

  const isApproaching =
    !activeTr && nextTr !== null && countdown !== null && countdown <= PRE_ALERT_WINDOW_SEC;
  const isLive = activeTr !== null;

  if (!isApproaching && !isLive) {
    return null;
  }

  const targetTr = (isLive ? activeTr : nextTr)!;
  const isFinalSeconds = isApproaching && countdown !== null && countdown <= 3.5;

  // Circular progress ring values
  const radius = 21;
  const circumference = 2 * Math.PI * radius;
  const ringRatio = isLive
    ? deckState.transitionProgress
    : Math.max(0, Math.min(1, 1 - (countdown ?? 0) / PRE_ALERT_WINDOW_SEC));
  const strokeOffset = circumference * (1 - ringRatio);

  const cues = buildActionCues(targetTr, isLive, deckState.transitionProgress, t);

  return (
    <aside
      aria-live="polite"
      className={`animate-dj-slide-in pointer-events-auto absolute right-3 top-14 z-40 w-[310px] sm:w-[340px] overflow-hidden rounded-2xl border backdrop-blur-xl shadow-2xl transition-colors ${
        isLive
          ? 'border-fuchsia-400/75 bg-zinc-950/95 shadow-[0_0_40px_rgba(232,121,249,0.35)]'
          : isFinalSeconds
          ? 'border-rose-400/80 bg-zinc-950/95 shadow-[0_0_36px_rgba(251,113,133,0.35)]'
          : 'border-amber-400/60 bg-zinc-950/95 shadow-[0_0_32px_rgba(251,191,36,0.22)]'
      }`}
    >
      {/* Top Animated Accent Strip */}
      <div
        className={`h-1 w-full ${
          isLive
            ? 'bg-gradient-to-r from-cyan-400 via-fuchsia-500 to-amber-400'
            : isFinalSeconds
            ? 'bg-gradient-to-r from-rose-500 via-amber-400 to-rose-500 animate-pulse'
            : 'bg-gradient-to-r from-amber-400 via-cyan-400 to-fuchsia-400'
        }`}
      />

      <div className="p-2.5">
        {/* Header Row: Alert Badge + Circular Countdown Ring */}
        <div className="flex items-center justify-between gap-2.5">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              {isLive ? (
                <span className="inline-flex items-center gap-1 rounded-md bg-fuchsia-500/25 px-2 py-0.5 text-[10px] font-black uppercase tracking-wider text-fuchsia-200 animate-pulse">
                  <Zap className="h-3 w-3 text-amber-300" />
                  {t('cue.mixingLive')}
                </span>
              ) : (
                <span
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-black uppercase tracking-wider ${
                    isFinalSeconds
                      ? 'bg-rose-500/30 text-rose-100 animate-pulse'
                      : 'bg-amber-500/20 text-amber-200'
                  }`}
                >
                  <BellRing className="h-3 w-3" />
                  {isFinalSeconds ? t('cue.readyToMix') : t('cue.mixIncoming')}
                </span>
              )}
              <span className="rounded bg-zinc-800/90 px-1.5 py-0.5 font-mono text-[9px] font-bold text-zinc-300">
                {targetTr.from_deck} → {targetTr.to_deck}
              </span>
            </div>

            <div className="mt-1 text-xs font-black tracking-wide text-zinc-100">
              {BASE_TRANSITION_LABELS[targetTr.base_transition]} • {targetTr.transition_bars} BARS
            </div>
            <div className="truncate text-[10px] text-zinc-400" title={targetTr.track_b_title}>
              {t('cue.incomingTrack')} <span className="text-zinc-200">{targetTr.track_b_title}</span>
            </div>
          </div>

          {/* Circular Countdown / Progress Ring */}
          <div className="relative flex h-12 w-12 shrink-0 items-center justify-center">
            <svg viewBox="0 0 52 52" className="h-12 w-12 -rotate-90">
              <circle
                cx="26"
                cy="26"
                r={radius}
                fill="none"
                stroke="#27272a"
                strokeWidth="4"
              />
              <circle
                cx="26"
                cy="26"
                r={radius}
                fill="none"
                stroke={isLive ? '#e879f9' : isFinalSeconds ? '#fb7185' : '#fbbf24'}
                strokeWidth="4"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={strokeOffset}
                className="transition-[stroke-dashoffset] duration-100"
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
              {isLive ? (
                <>
                  <span className="font-mono text-[11px] font-black leading-none text-fuchsia-200">
                    {Math.round(deckState.transitionProgress * 100)}%
                  </span>
                  <span className="text-[7px] font-bold text-zinc-400">MIX</span>
                </>
              ) : (
                <>
                  <span
                    className={`font-mono text-xs font-black leading-none ${
                      isFinalSeconds ? 'text-rose-300 scale-110' : 'text-amber-200'
                    }`}
                  >
                    {Math.ceil(countdown ?? 0)}s
                  </span>
                  <span className="text-[7px] font-bold text-zinc-400">
                    {(countdown ?? 0).toFixed(1)}
                  </span>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Step-by-Step Animated DJ Action Cues */}
        <div className="mt-2 space-y-1">
          <div className="flex items-center justify-between text-[9px] font-bold uppercase tracking-widest text-zinc-500">
            <span className="inline-flex items-center gap-1">
              <Sparkles className="h-2.5 w-2.5 text-cyan-400" />
              {t('cue.deckActions')}
            </span>
            <span>{isLive ? t('cue.active') : t('cue.prepare')}</span>
          </div>

          {cues.map((cue) => {
            const isNow = cue.phase === 'now';
            const isDone = cue.phase === 'done';
            return (
              <div
                key={cue.id}
                role={cue.padKey ? 'button' : undefined}
                tabIndex={cue.padKey ? 0 : undefined}
                onClick={() => {
                  if (cue.padKey) onTriggerPad(cue.padKey);
                }}
                onKeyDown={(e) => {
                  if (cue.padKey && (e.key === 'Enter' || e.key === ' ')) {
                    e.preventDefault();
                    onTriggerPad(cue.padKey);
                  }
                }}
                className={`flex items-center gap-2 rounded-xl border p-1.5 transition-all ${
                  cue.padKey ? 'cursor-pointer hover:brightness-115' : ''
                } ${
                  isNow
                    ? 'border-fuchsia-400/70 bg-fuchsia-500/15 shadow-[0_0_15px_rgba(232,121,249,0.2)]'
                    : isDone
                    ? 'border-zinc-800/70 bg-zinc-900/40 opacity-55'
                    : 'border-zinc-800/90 bg-zinc-900/75'
                }`}
              >
                <AnimatedActionIcon
                  type={cue.iconType}
                  accent={cue.accent}
                  active={isNow}
                />

                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="truncate text-[11px] font-bold text-zinc-100">
                      {cue.title}
                    </span>
                    {isNow && (
                      <span className="shrink-0 rounded bg-fuchsia-500/35 px-1.5 py-0.5 text-[8px] font-black uppercase text-fuchsia-100 animate-pulse">
                        NOW
                      </span>
                    )}
                    {isDone && (
                      <span className="shrink-0 text-[9px] font-bold text-emerald-400">✓</span>
                    )}
                  </div>
                  <div className="truncate text-[10px] text-zinc-400">{cue.detail}</div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </aside>
  );
};
