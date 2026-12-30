import React, { useEffect, useRef, useState } from 'react';
import { Sparkles, Zap } from 'lucide-react';
import { useI18n } from '../../i18n';
import {
  BASE_TRANSITION_LABELS,
  mapOverlayToPadKey,
  resolveCrossfaderWindowSec,
  type FxPadKey,
  type FxPadRuntime,
  type LiveDeckState,
} from '../../live/choreography';
import type { AudioMetrics } from './AudioVisualizerCanvas';
import type { LiveCrossfaderMode } from '../../live/liveAudioEngine';

export type MixerKnobKey = 'hi' | 'mid' | 'low' | 'filter';

export const MIXER_KNOB_HOTKEYS: Record<MixerKnobKey, string> = {
  hi: '9',
  mid: '0',
  low: '-',
  filter: '=',
};

interface Props {
  deckState: LiveDeckState;
  metricsRef: React.MutableRefObject<AudioMetrics>;
  onPressPad: (key: FxPadKey) => void;
  onReleasePad: (key: FxPadKey) => void;
  manualKnobs?: Record<MixerKnobKey, number>;
  heldKnobs?: Record<MixerKnobKey, boolean>;
  onKnobChange?: (knob: MixerKnobKey, value: number) => void;
  onKnobReset?: (knob: MixerKnobKey) => void;
  liveJamEnabled?: boolean;
  manualCrossfader?: number | null;
  crossfaderMode?: LiveCrossfaderMode;
  crossfaderPunched?: boolean;
  onCrossfaderChange?: (val: number) => void;
  onCrossfaderReset?: () => void;
  onCrossfaderModeChange?: (mode: LiveCrossfaderMode) => void;
}

function formatCountdown(sec: number | null): string {
  if (sec === null) return 'FINAL TRACK';
  const s = Math.max(0, Math.ceil(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

const RotaryKnob: React.FC<{
  label: string;
  value: number; // -1..+1
  controlValue?: number; // -1..+1 manual baseline for drag
  accent: 'cyan' | 'fuchsia' | 'amber';
  hotkey?: string;
  grabbed?: boolean;
  title?: string;
  onChange?: (val: number) => void;
  onReset?: () => void;
}> = ({ label, value, controlValue, accent, hotkey, grabbed = false, title, onChange, onReset }) => {
  const [dragging, setDragging] = useState(false);
  const dragRef = useRef<{ startY: number; startVal: number } | null>(null);

  const clamped = Math.max(-1, Math.min(1, value));
  const deg = clamped * 135;
  const active = Math.abs(clamped) > 0.04;
  const isGrabbed = grabbed || dragging;

  const strokeHex =
    accent === 'cyan' ? '#22d3ee' : accent === 'fuchsia' ? '#e879f9' : '#fbbf24';
  const pointerColor =
    accent === 'cyan'
      ? 'bg-cyan-300'
      : accent === 'fuchsia'
      ? 'bg-fuchsia-300'
      : 'bg-amber-300';
  const grabbedRing =
    accent === 'cyan'
      ? 'border-cyan-300 ring-2 ring-cyan-400/70 shadow-[0_0_14px_rgba(34,211,238,0.65)]'
      : accent === 'fuchsia'
      ? 'border-fuchsia-300 ring-2 ring-fuchsia-400/70 shadow-[0_0_14px_rgba(232,121,249,0.65)]'
      : 'border-amber-300 ring-2 ring-amber-400/70 shadow-[0_0_14px_rgba(251,191,36,0.65)]';
  const badgeActiveClass =
    accent === 'cyan'
      ? 'border-cyan-300 bg-cyan-500/35 text-cyan-100'
      : accent === 'fuchsia'
      ? 'border-fuchsia-300 bg-fuchsia-500/35 text-fuchsia-100'
      : 'border-amber-300 bg-amber-500/35 text-amber-100';

  // Arc from top (12 o'clock) to current angle
  const r = 16;
  const cx = 20;
  const cy = 20;
  const startRad = -Math.PI / 2;
  const endRad = startRad + (deg * Math.PI) / 180;
  const x1 = cx + r * Math.cos(startRad);
  const y1 = cy + r * Math.sin(startRad);
  const x2 = cx + r * Math.cos(endRad);
  const y2 = cy + r * Math.sin(endRad);
  const sweepFlag = deg >= 0 ? 1 : 0;
  const arcPath = active
    ? `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 0 ${sweepFlag} ${x2.toFixed(2)} ${y2.toFixed(2)}`
    : '';

  return (
    <div
      title={title}
      onPointerDown={(e) => {
        if (!onChange) return;
        e.preventDefault();
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
        dragRef.current = { startY: e.clientY, startVal: controlValue ?? clamped };
        setDragging(true);
      }}
      onPointerMove={(e) => {
        if (!dragRef.current || !onChange) return;
        const dy = dragRef.current.startY - e.clientY;
        const next = Math.max(-1, Math.min(1, dragRef.current.startVal + dy / 75));
        onChange(next);
      }}
      onPointerUp={() => {
        dragRef.current = null;
        setDragging(false);
      }}
      onPointerCancel={() => {
        dragRef.current = null;
        setDragging(false);
      }}
      onLostPointerCapture={() => {
        dragRef.current = null;
        setDragging(false);
      }}
      onDoubleClick={(e) => {
        e.preventDefault();
        onReset?.();
      }}
      className="touch-none group flex cursor-ns-resize flex-col items-center gap-0.5 select-none"
    >
      <div className="relative flex h-10 w-10 items-center justify-center">
        <svg viewBox="0 0 40 40" className="pointer-events-none absolute inset-0 h-10 w-10">
          <circle
            cx="20"
            cy="20"
            r={r}
            fill="none"
            stroke="#27272a"
            strokeWidth="2.4"
            strokeDasharray="76 30"
            transform="rotate(135 20 20)"
          />
          {active && (
            <path
              d={arcPath}
              fill="none"
              stroke={strokeHex}
              strokeWidth="2.8"
              strokeLinecap="round"
            />
          )}
        </svg>
        <div
          className={`relative flex h-7 w-7 items-center justify-center rounded-full border bg-gradient-to-b from-zinc-800 to-zinc-950 transition-shadow ${
            isGrabbed
              ? grabbedRing
              : active
              ? 'border-zinc-500 shadow-[0_0_10px_rgba(255,255,255,0.18)]'
              : 'border-zinc-700 group-hover:border-zinc-500'
          }`}
        >
          <div
            className={`absolute inset-0 ${isGrabbed ? 'transition-none' : 'transition-transform duration-75'}`}
            style={{ transform: `rotate(${deg.toFixed(1)}deg)` }}
          >
            <div className={`mx-auto mt-1 h-2 w-0.5 rounded-full ${pointerColor}`} />
          </div>
        </div>
        {hotkey && (
          <span
            className={`pointer-events-none absolute -right-1 -top-0.5 rounded border px-1 font-mono text-[7px] font-black leading-[11px] transition-colors ${
              isGrabbed
                ? badgeActiveClass
                : 'border-zinc-700/90 bg-zinc-900/95 text-zinc-400 group-hover:text-zinc-200'
            }`}
          >
            {hotkey}
          </span>
        )}
      </div>
      <span
        className={`text-[9px] font-bold tracking-wider transition-colors ${
          isGrabbed ? 'text-white' : active ? 'text-zinc-200' : 'text-zinc-500'
        }`}
      >
        {label}
      </span>
    </div>
  );
};

const PAD_COLOR_MAP: Record<FxPadRuntime['color'], { idle: string; lit: string }> = {
  cyan: {
    idle: 'border-cyan-500/25 bg-zinc-900/90 text-cyan-300/70 hover:border-cyan-400/60',
    lit: 'border-cyan-300 bg-cyan-500/30 text-cyan-100 shadow-[0_0_18px_rgba(34,211,238,0.65)]',
  },
  sky: {
    idle: 'border-sky-500/25 bg-zinc-900/90 text-sky-300/70 hover:border-sky-400/60',
    lit: 'border-sky-300 bg-sky-500/30 text-sky-100 shadow-[0_0_18px_rgba(56,189,248,0.65)]',
  },
  violet: {
    idle: 'border-violet-500/25 bg-zinc-900/90 text-violet-300/70 hover:border-violet-400/60',
    lit: 'border-violet-300 bg-violet-500/30 text-violet-100 shadow-[0_0_18px_rgba(167,139,250,0.65)]',
  },
  amber: {
    idle: 'border-amber-500/25 bg-zinc-900/90 text-amber-300/70 hover:border-amber-400/60',
    lit: 'border-amber-300 bg-amber-500/30 text-amber-100 shadow-[0_0_18px_rgba(251,191,36,0.65)]',
  },
  emerald: {
    idle: 'border-emerald-500/25 bg-zinc-900/90 text-emerald-300/70 hover:border-emerald-400/60',
    lit: 'border-emerald-300 bg-emerald-500/30 text-emerald-100 shadow-[0_0_18px_rgba(52,211,153,0.65)]',
  },
  rose: {
    idle: 'border-rose-500/25 bg-zinc-900/90 text-rose-300/70 hover:border-rose-400/60',
    lit: 'border-rose-300 bg-rose-500/30 text-rose-100 shadow-[0_0_18px_rgba(251,113,133,0.65)]',
  },
  fuchsia: {
    idle: 'border-fuchsia-500/25 bg-zinc-900/90 text-fuchsia-300/70 hover:border-fuchsia-400/60',
    lit: 'border-fuchsia-300 bg-fuchsia-500/30 text-fuchsia-100 shadow-[0_0_18px_rgba(232,121,249,0.65)]',
  },
  orange: {
    idle: 'border-orange-500/25 bg-zinc-900/90 text-orange-300/70 hover:border-orange-400/60',
    lit: 'border-orange-300 bg-orange-500/30 text-orange-100 shadow-[0_0_18px_rgba(251,146,60,0.65)]',
  },
};

export const DjMixerCenter: React.FC<Props> = ({
  deckState,
  metricsRef,
  onPressPad,
  onReleasePad,
  manualKnobs,
  heldKnobs,
  onKnobChange,
  onKnobReset,
  liveJamEnabled = false,
  manualCrossfader = null,
  crossfaderMode = 'cut',
  crossfaderPunched = false,
  onCrossfaderChange,
  onCrossfaderReset,
  onCrossfaderModeChange,
}) => {
  const { t } = useI18n();
  const vuARefs = useRef<Array<HTMLDivElement | null>>([]);
  const vuBRefs = useRef<Array<HTMLDivElement | null>>([]);
  const xfTrackRef = useRef<HTMLDivElement | null>(null);
  const [xfDragging, setXfDragging] = useState(false);
  const levelARef = useRef(deckState.deckA.levelWeight);
  const levelBRef = useRef(deckState.deckB.levelWeight);

  useEffect(() => {
    levelARef.current = deckState.deckA.levelWeight;
    levelBRef.current = deckState.deckB.levelWeight;
  }, [deckState.deckA.levelWeight, deckState.deckB.levelWeight]);

  // 60fps Stereo LED VU Meter animation
  useEffect(() => {
    let rafId = 0;
    const segments = 10;

    const updateVu = () => {
      rafId = window.requestAnimationFrame(updateVu);
      const { rms, bass } = metricsRef.current;
      const energy = Math.min(1, rms * 0.7 + bass * 0.55);
      const litA = Math.round(energy * levelARef.current * segments);
      const litB = Math.round(energy * levelBRef.current * segments);

      for (let i = 0; i < segments; i++) {
        const elA = vuARefs.current[i];
        if (elA) {
          elA.style.opacity = i < litA ? '1' : '0.16';
        }
        const elB = vuBRefs.current[i];
        if (elB) {
          elB.style.opacity = i < litB ? '1' : '0.16';
        }
      }
    };

    rafId = window.requestAnimationFrame(updateVu);
    return () => window.cancelAnimationFrame(rafId);
  }, [metricsRef]);

  const activeTr = deckState.activeTransition;
  const isManualXf = manualCrossfader !== null && manualCrossfader !== undefined;
  const effectiveXf = isManualXf ? manualCrossfader : deckState.crossfader;
  const xfPercent = ((effectiveXf + 1) * 0.5) * 100;
  const autoXfPercent = ((deckState.crossfader + 1) * 0.5) * 100;

  const updateCrossfaderFromClientX = (clientX: number) => {
    if (!onCrossfaderChange || !xfTrackRef.current) return;
    const rect = xfTrackRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onCrossfaderChange(ratio * 2 - 1);
  };
  const activeEntryAtSwap = Boolean(
    activeTr?.track_b_entry_mode && activeTr.track_b_entry_mode !== 'transition_start',
  );
  const activeXfInfo = activeTr ? resolveCrossfaderWindowSec(activeTr) : null;
  const hasCustomXf = Boolean(
    activeTr &&
      ((activeTr.crossfader_speed && activeTr.crossfader_speed !== 'auto') ||
        (activeTr.crossfader_curve && activeTr.crossfader_curve !== 'auto') ||
        activeTr.crossfader_beats != null),
  );
  const isSnapCrossfader = Boolean(
    activeTr &&
      (activeTr.crossfader_speed === 'instant' ||
        activeTr.crossfader_speed === 'slam' ||
        activeTr.crossfader_curve === 'sharp_cut' ||
        activeTr.crossfader_curve === 'fast_slam' ||
        (activeTr.base_transition === 'drop_cut' &&
          (!activeTr.crossfader_speed || activeTr.crossfader_speed === 'auto'))),
  );
  const isSnapFader = isSnapCrossfader || activeEntryAtSwap || hasCustomXf;

  // Highlight upcoming FX pads when approaching a transition (<= 15s)
  const upcomingPadKeys = new Set<FxPadKey>();
  if (
    !activeTr &&
    deckState.nextTransition &&
    deckState.nextTransitionInSec !== null &&
    deckState.nextTransitionInSec <= 15
  ) {
    for (const fx of deckState.nextTransition.fx_overlays || []) {
      const padKey = mapOverlayToPadKey(fx.fx_type);
      if (padKey) {
        upcomingPadKeys.add(padKey);
      }
    }
  }

  return (
    <div className="flex min-h-0 flex-col justify-between gap-2 overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-950/90 p-2.5 shadow-2xl backdrop-blur-md">
      {/* Top OLED Telemetry Strip */}
      <div
        className={`rounded-xl border px-3 py-2 transition-colors ${
          activeTr
            ? 'border-fuchsia-500/60 bg-gradient-to-r from-fuchsia-500/15 via-purple-500/15 to-cyan-500/15'
            : 'border-zinc-800 bg-zinc-900/70'
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-mono text-sm font-black text-zinc-100">
              {deckState.masterBpm.toFixed(1)} <span className="text-[10px] text-zinc-400">BPM</span>
            </span>
            {/* 4-Beat Phase LEDs */}
            <div className="flex items-center gap-1">
              {[1, 2, 3, 4].map((b) => {
                const lit = deckState.beatIndex === b;
                return (
                  <span
                    key={b}
                    className={`h-2 w-2 rounded-full transition-all ${
                      lit
                        ? b === 1
                          ? 'bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.9)] scale-125'
                          : 'bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.9)] scale-110'
                        : 'bg-zinc-700'
                    }`}
                  />
                );
              })}
            </div>
          </div>

          {activeTr ? (
            <div className="flex flex-wrap items-center justify-end gap-1">
              {activeEntryAtSwap && (
                <span className="rounded bg-amber-500/25 px-1.5 py-0.5 text-[9px] font-black tracking-wider text-amber-200 ring-1 ring-amber-400/40">
                  {t('live.atSwapBadge')}
                </span>
              )}
              <span className="inline-flex items-center gap-1 rounded-md bg-fuchsia-500/30 px-2 py-0.5 text-[10px] font-black tracking-wider text-fuchsia-100">
                <Zap className="h-3 w-3 text-amber-300" />
                {BASE_TRANSITION_LABELS[activeTr.base_transition] || activeTr.base_transition} •{' '}
                {Math.round(deckState.transitionProgress * 100)}%
              </span>
            </div>
          ) : (
            <span className="font-mono text-[10px] font-semibold text-zinc-400">
              NEXT MIX: <strong className="text-cyan-300">{formatCountdown(deckState.nextTransitionInSec)}</strong>
            </span>
          )}
        </div>

        <div className="mt-1 truncate text-[10px] text-zinc-400">
          {activeTr ? (
            <span className="text-zinc-200">
              <Sparkles className="mr-1 inline h-3 w-3 text-fuchsia-400" />
              {activeTr.notes || `${activeTr.from_deck} → ${activeTr.to_deck} (${activeTr.transition_bars} bars)`}
            </span>
          ) : deckState.nextTransition ? (
            <span>
              {t('live.nextMixPrefix', { label: BASE_TRANSITION_LABELS[deckState.nextTransition.base_transition] })}{' '}
              <span className="text-zinc-300">{deckState.nextTransition.track_b_title}</span>
            </span>
          ) : (
            <span>{t('live.finalTrackPlaying')}</span>
          )}
        </div>
      </div>

      {/* 2-Channel Mixer Strip: EQ Knobs + Stereo VU Meters + Channel Faders */}
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 rounded-xl border border-zinc-800/80 bg-zinc-900/45 p-2">
        {/* Channel A EQ + Filter */}
        <div className="flex flex-col items-center gap-1.5">
          <div className="text-[10px] font-black tracking-widest text-cyan-400">CH 1</div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-1">
            <RotaryKnob
              label="HI"
              value={deckState.deckA.eq.hi + (manualKnobs?.hi ?? 0)}
              controlValue={manualKnobs?.hi ?? 0}
              accent="cyan"
              hotkey={MIXER_KNOB_HOTKEYS.hi}
              grabbed={Boolean(heldKnobs?.hi)}
              title={t('live.knobHotkeyTitle', { label: 'HI', hotkey: MIXER_KNOB_HOTKEYS.hi })}
              onChange={(v) => onKnobChange?.('hi', v)}
              onReset={() => onKnobReset?.('hi')}
            />
            <RotaryKnob
              label="MID"
              value={deckState.deckA.eq.mid + (manualKnobs?.mid ?? 0)}
              controlValue={manualKnobs?.mid ?? 0}
              accent="cyan"
              hotkey={MIXER_KNOB_HOTKEYS.mid}
              grabbed={Boolean(heldKnobs?.mid)}
              title={t('live.knobHotkeyTitle', { label: 'MID', hotkey: MIXER_KNOB_HOTKEYS.mid })}
              onChange={(v) => onKnobChange?.('mid', v)}
              onReset={() => onKnobReset?.('mid')}
            />
            <RotaryKnob
              label="LOW"
              value={deckState.deckA.eq.low + (manualKnobs?.low ?? 0)}
              controlValue={manualKnobs?.low ?? 0}
              accent="cyan"
              hotkey={MIXER_KNOB_HOTKEYS.low}
              grabbed={Boolean(heldKnobs?.low)}
              title={t('live.knobHotkeyTitle', { label: 'LOW', hotkey: MIXER_KNOB_HOTKEYS.low })}
              onChange={(v) => onKnobChange?.('low', v)}
              onReset={() => onKnobReset?.('low')}
            />
            <RotaryKnob
              label="FILTER"
              value={deckState.deckA.filter + (manualKnobs?.filter ?? 0)}
              controlValue={manualKnobs?.filter ?? 0}
              accent="amber"
              hotkey={MIXER_KNOB_HOTKEYS.filter}
              grabbed={Boolean(heldKnobs?.filter)}
              title={t('live.knobHotkeyTitle', { label: 'FILTER', hotkey: MIXER_KNOB_HOTKEYS.filter })}
              onChange={(v) => onKnobChange?.('filter', v)}
              onReset={() => onKnobReset?.('filter')}
            />
          </div>
        </div>

        {/* Center Stereo VU Meters + Vertical Channel Faders */}
        <div className="flex items-end gap-2 px-1">
          {/* CH A Vertical Fader */}
          <div className="flex flex-col items-center gap-1">
            <div className="relative h-20 w-5 rounded-md border border-zinc-800 bg-zinc-950/90">
              <div className="absolute inset-y-2 left-1/2 w-0.5 -translate-x-1/2 bg-zinc-700" />
              <div
                className={`absolute left-0.5 right-0.5 h-3.5 rounded-sm border border-cyan-400/70 bg-gradient-to-b from-zinc-200 to-zinc-400 shadow transition-[bottom] ${
                  isSnapFader ? 'duration-0' : 'duration-75'
                }`}
                style={{ bottom: `calc(${(deckState.deckA.fader * 78).toFixed(1)}% + 4px)` }}
              />
            </div>
            <span className="text-[9px] font-bold text-cyan-400">A</span>
          </div>

          {/* Dual 10-Segment LED VU Meters */}
          <div className="flex items-end gap-1 pb-4">
            {[vuARefs, vuBRefs].map((refArr, chIdx) => (
              <div key={chIdx} className="flex flex-col-reverse gap-0.5">
                {Array.from({ length: 10 }, (_, idx) => {
                  const segColor =
                    idx >= 8
                      ? 'bg-rose-500 shadow-[0_0_6px_rgba(244,63,94,0.8)]'
                      : idx >= 6
                      ? 'bg-amber-400 shadow-[0_0_6px_rgba(251,191,36,0.7)]'
                      : 'bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.7)]';
                  return (
                    <div
                      key={idx}
                      ref={(el) => {
                        refArr.current[idx] = el;
                      }}
                      className={`h-1.5 w-2 rounded-[1px] transition-opacity duration-75 ${segColor}`}
                      style={{ opacity: 0.16 }}
                    />
                  );
                })}
              </div>
            ))}
          </div>

          {/* CH B Vertical Fader */}
          <div className="flex flex-col items-center gap-1">
            <div className="relative h-20 w-5 rounded-md border border-zinc-800 bg-zinc-950/90">
              <div className="absolute inset-y-2 left-1/2 w-0.5 -translate-x-1/2 bg-zinc-700" />
              <div
                className={`absolute left-0.5 right-0.5 h-3.5 rounded-sm border border-fuchsia-400/70 bg-gradient-to-b from-zinc-200 to-zinc-400 shadow transition-[bottom] ${
                  isSnapFader ? 'duration-0' : 'duration-75'
                }`}
                style={{ bottom: `calc(${(deckState.deckB.fader * 78).toFixed(1)}% + 4px)` }}
              />
            </div>
            <span className="text-[9px] font-bold text-fuchsia-400">B</span>
          </div>
        </div>

        {/* Channel B EQ + Filter */}
        <div className="flex flex-col items-center gap-1.5">
          <div className="text-[10px] font-black tracking-widest text-fuchsia-400">CH 2</div>
          <div className="grid grid-cols-2 gap-x-2 gap-y-1">
            <RotaryKnob
              label="HI"
              value={deckState.deckB.eq.hi + (manualKnobs?.hi ?? 0)}
              controlValue={manualKnobs?.hi ?? 0}
              accent="fuchsia"
              hotkey={MIXER_KNOB_HOTKEYS.hi}
              grabbed={Boolean(heldKnobs?.hi)}
              title={t('live.knobHotkeyTitle', { label: 'HI', hotkey: MIXER_KNOB_HOTKEYS.hi })}
              onChange={(v) => onKnobChange?.('hi', v)}
              onReset={() => onKnobReset?.('hi')}
            />
            <RotaryKnob
              label="MID"
              value={deckState.deckB.eq.mid + (manualKnobs?.mid ?? 0)}
              controlValue={manualKnobs?.mid ?? 0}
              accent="fuchsia"
              hotkey={MIXER_KNOB_HOTKEYS.mid}
              grabbed={Boolean(heldKnobs?.mid)}
              title={t('live.knobHotkeyTitle', { label: 'MID', hotkey: MIXER_KNOB_HOTKEYS.mid })}
              onChange={(v) => onKnobChange?.('mid', v)}
              onReset={() => onKnobReset?.('mid')}
            />
            <RotaryKnob
              label="LOW"
              value={deckState.deckB.eq.low + (manualKnobs?.low ?? 0)}
              controlValue={manualKnobs?.low ?? 0}
              accent="fuchsia"
              hotkey={MIXER_KNOB_HOTKEYS.low}
              grabbed={Boolean(heldKnobs?.low)}
              title={t('live.knobHotkeyTitle', { label: 'LOW', hotkey: MIXER_KNOB_HOTKEYS.low })}
              onChange={(v) => onKnobChange?.('low', v)}
              onReset={() => onKnobReset?.('low')}
            />
            <RotaryKnob
              label="FILTER"
              value={deckState.deckB.filter + (manualKnobs?.filter ?? 0)}
              controlValue={manualKnobs?.filter ?? 0}
              accent="amber"
              hotkey={MIXER_KNOB_HOTKEYS.filter}
              grabbed={Boolean(heldKnobs?.filter)}
              title={t('live.knobHotkeyTitle', { label: 'FILTER', hotkey: MIXER_KNOB_HOTKEYS.filter })}
              onChange={(v) => onKnobChange?.('filter', v)}
              onReset={() => onKnobReset?.('filter')}
            />
          </div>
        </div>
      </div>

      {/* 8 RGB Performance FX Pads */}
      <div className="grid grid-cols-4 gap-1.5">
        {deckState.fxPads.map((pad) => {
          const palette = PAD_COLOR_MAP[pad.color];
          const isUpcoming = !pad.active && upcomingPadKeys.has(pad.key);
          return (
            <button
              key={pad.key}
              type="button"
              onPointerDown={(e) => {
                e.preventDefault();
                try {
                  e.currentTarget.setPointerCapture(e.pointerId);
                } catch {
                  // ignore
                }
                onPressPad(pad.key);
              }}
              onPointerUp={() => onReleasePad(pad.key)}
              onPointerCancel={() => onReleasePad(pad.key)}
              onLostPointerCapture={() => onReleasePad(pad.key)}
              title={t('live.padHotkeyTitle', { label: pad.label, hotkey: pad.hotkey })}
              className={`touch-none relative flex flex-col items-center justify-center rounded-lg border px-1 py-1.5 text-center transition-all duration-100 active:scale-95 ${
                pad.active
                  ? palette.lit
                  : isUpcoming
                  ? `${palette.idle} ring-1 ring-amber-400/80 border-amber-400/70 animate-pulse`
                  : palette.idle
              }`}
            >
              <span className="absolute right-1 top-0.5 font-mono text-[8px] opacity-55">
                {pad.hotkey}
              </span>
              <span className="text-[10px] font-black tracking-wider leading-tight">
                {pad.shortLabel}
              </span>
              <span className="mt-0.5 h-2.5 text-[8px] font-mono opacity-80">
                {pad.subLabel || (pad.active ? 'ON' : isUpcoming ? 'NEXT' : '')}
              </span>
            </button>
          );
        })}
      </div>

      {/* Horizontal Crossfader */}
      <div
        title={t('live.crossfaderTitle')}
        className={`rounded-xl border px-3 py-2 transition-colors ${
          isManualXf || xfDragging || crossfaderPunched
            ? liveJamEnabled
              ? crossfaderMode === 'cut'
                ? 'border-rose-500/60 bg-rose-950/20'
                : 'border-fuchsia-500/60 bg-fuchsia-950/20'
              : 'border-sky-500/45 bg-zinc-900/75'
            : 'border-zinc-800/80 bg-zinc-900/60'
        }`}
      >
        <div className="mb-1 flex items-center justify-between gap-1.5 text-[9px] font-black tracking-widest">
          <span className="text-cyan-400">DECK A</span>
          <span className="flex flex-wrap items-center justify-center gap-1 text-zinc-500">
            <span>CROSSFADER</span>
            <span className="rounded border border-zinc-700/80 bg-zinc-950 px-1 font-mono text-[7px] text-zinc-400">
              B
            </span>
            {onCrossfaderModeChange && (
              <span
                className="inline-flex overflow-hidden rounded border border-zinc-700/80 bg-zinc-950 p-0.5 text-[7px] font-black tracking-wider"
                onPointerDown={(e) => e.stopPropagation()}
              >
                <button
                  type="button"
                  onClick={() => onCrossfaderModeChange('cut')}
                  className={`rounded px-1.5 py-0.5 transition-colors ${
                    crossfaderMode === 'cut'
                      ? liveJamEnabled
                        ? 'bg-rose-500/35 text-rose-200'
                        : 'bg-zinc-700 text-zinc-100'
                      : 'text-zinc-500 hover:text-zinc-300'
                  }`}
                >
                  CUT
                </button>
                <button
                  type="button"
                  onClick={() => onCrossfaderModeChange('wash')}
                  className={`rounded px-1.5 py-0.5 transition-colors ${
                    crossfaderMode === 'wash'
                      ? liveJamEnabled
                        ? 'bg-fuchsia-500/35 text-fuchsia-200'
                        : 'bg-zinc-700 text-zinc-100'
                      : 'text-zinc-500 hover:text-zinc-300'
                  }`}
                >
                  WASH
                </button>
              </span>
            )}
            {isManualXf ? (
              <>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[7px] font-black tracking-normal ${
                    liveJamEnabled
                      ? crossfaderMode === 'cut'
                        ? 'bg-rose-500/30 text-rose-200 ring-1 ring-rose-400/40'
                        : 'bg-fuchsia-500/30 text-fuchsia-200 ring-1 ring-fuchsia-400/40'
                      : 'bg-zinc-800 text-sky-300 ring-1 ring-sky-400/30'
                  }`}
                >
                  {liveJamEnabled
                    ? crossfaderMode === 'cut'
                      ? 'LIVE CUT'
                      : 'LIVE WASH'
                    : t('live.crossfaderFakeBadge')}
                </span>
                {onCrossfaderReset && (
                  <button
                    type="button"
                    onClick={onCrossfaderReset}
                    onPointerDown={(e) => e.stopPropagation()}
                    className="rounded border border-zinc-600 bg-zinc-800 px-1.5 py-0.5 font-mono text-[7px] font-bold tracking-normal text-zinc-200 hover:border-cyan-400 hover:text-cyan-200"
                  >
                    {t('live.crossfaderAutoBtn')}
                  </button>
                )}
              </>
            ) : (
              activeTr &&
              activeXfInfo &&
              hasCustomXf && (
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[8px] font-bold tracking-normal text-amber-300">
                  {activeXfInfo.effSpeed.toUpperCase()} / {activeXfInfo.resolvedCurve.replace('_', ' ').toUpperCase()}
                </span>
              )
            )}
          </span>
          <span className="text-fuchsia-400">DECK B</span>
        </div>
        <div
          ref={xfTrackRef}
          onPointerDown={(e) => {
            if (!onCrossfaderChange) return;
            e.preventDefault();
            try {
              e.currentTarget.setPointerCapture(e.pointerId);
            } catch {
              // ignore
            }
            setXfDragging(true);
            updateCrossfaderFromClientX(e.clientX);
          }}
          onPointerMove={(e) => {
            if (!xfDragging) return;
            updateCrossfaderFromClientX(e.clientX);
          }}
          onPointerUp={() => setXfDragging(false)}
          onPointerCancel={() => setXfDragging(false)}
          onLostPointerCapture={() => setXfDragging(false)}
          onDoubleClick={(e) => {
            e.preventDefault();
            onCrossfaderReset?.();
          }}
          className="touch-none relative flex h-6 cursor-ew-resize items-center select-none"
        >
          {/* Rail */}
          <div className="h-1.5 w-full rounded-full bg-zinc-950 border border-zinc-800" />
          {/* Center tick */}
          <div className="pointer-events-none absolute left-1/2 top-1 bottom-1 w-0.5 -translate-x-1/2 bg-zinc-600" />
          {/* Ghost auto choreography position when manually overridden */}
          {isManualXf && (
            <div
              className="pointer-events-none absolute top-1 bottom-1 w-1 -translate-x-1/2 rounded-full bg-cyan-400/50"
              style={{ left: `${Math.max(4, Math.min(96, autoXfPercent)).toFixed(1)}%` }}
            />
          )}
          {/* Handle */}
          <div
            className={`pointer-events-none absolute top-0.5 bottom-0.5 w-5 -translate-x-1/2 rounded border bg-gradient-to-b from-zinc-100 via-zinc-300 to-zinc-500 transition-[left] ${
              xfDragging || crossfaderPunched || isSnapCrossfader ? 'duration-0' : 'duration-75'
            } ${
              isManualXf || xfDragging || crossfaderPunched
                ? liveJamEnabled
                  ? crossfaderMode === 'cut'
                    ? 'border-rose-300 shadow-[0_0_14px_rgba(251,113,133,0.75)]'
                    : 'border-fuchsia-300 shadow-[0_0_14px_rgba(232,121,249,0.75)]'
                  : 'border-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.55)]'
                : 'border-zinc-300 shadow-[0_0_12px_rgba(255,255,255,0.35)]'
            }`}
            style={{ left: `${Math.max(4, Math.min(96, xfPercent)).toFixed(1)}%` }}
          >
            <div className="mx-auto mt-1 h-3 w-0.5 rounded-full bg-zinc-900" />
          </div>
        </div>
      </div>
    </div>
  );
};
