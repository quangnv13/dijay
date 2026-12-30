import React, { useEffect, useRef } from 'react';
import { Disc3, Pause, Play, RotateCcw, RotateCw, Square } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { DeckRuntimeState } from '../../live/choreography';
import type { AudioMetrics } from './AudioVisualizerCanvas';

export interface DeckPlatterControl {
  spinDir: -1 | 0 | 1;
  stopped: boolean;
}

export interface DeckHotkeys {
  backspin: string;
  stop: string;
  spinFwd: string;
}

interface Props {
  deckState: DeckRuntimeState;
  isPlaying: boolean;
  metricsRef: React.MutableRefObject<AudioMetrics>;
  onTogglePlay: () => void;
  platterControl?: DeckPlatterControl;
  hotkeys?: DeckHotkeys;
  onSpinStart?: (dir: -1 | 1) => void;
  onSpinEnd?: () => void;
  onToggleStop?: () => void;
}

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export const JogWheelDeck: React.FC<Props> = ({
  deckState,
  isPlaying,
  metricsRef,
  onTogglePlay,
  platterControl,
  hotkeys,
  onSpinStart,
  onSpinEnd,
  onToggleStop,
}) => {
  const { t } = useI18n();
  const rotorRef = useRef<HTMLDivElement | null>(null);
  const haloRef = useRef<HTMLDivElement | null>(null);
  const speedRef = useRef<number>(deckState.platterSpeed);
  const onAirRef = useRef<boolean>(deckState.isOnAir);
  const levelWeightRef = useRef<number>(deckState.levelWeight);
  const spinDirRef = useRef<-1 | 0 | 1>(platterControl?.spinDir ?? 0);
  const stoppedRef = useRef<boolean>(platterControl?.stopped ?? false);

  useEffect(() => {
    speedRef.current = deckState.platterSpeed;
    onAirRef.current = deckState.isOnAir;
    levelWeightRef.current = deckState.levelWeight;
  }, [deckState.platterSpeed, deckState.isOnAir, deckState.levelWeight]);

  useEffect(() => {
    spinDirRef.current = platterControl?.spinDir ?? 0;
    stoppedRef.current = platterControl?.stopped ?? false;
  }, [platterControl?.spinDir, platterControl?.stopped]);

  // Smooth 60fps platter rotation with turntable inertia & bass-reactive LED ring
  useEffect(() => {
    let rafId = 0;
    let angle = deckState.deck === 'A' ? 0 : 120;
    let currentSpeed = speedRef.current;
    let lastTs = performance.now();

    const tick = (now: number) => {
      rafId = window.requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      const targetSpeed =
        spinDirRef.current === -1
          ? -3.4
          : spinDirRef.current === 1
          ? 2.6
          : stoppedRef.current
          ? 0
          : speedRef.current;
      // Snappy inertia for spin/backspin, smooth vinyl brake decay when stopped
      const accelRate =
        spinDirRef.current !== 0 ? 18 : stoppedRef.current ? 5.5 : 8.5;
      const alpha = 1 - Math.exp(-accelRate * dt);
      currentSpeed += (targetSpeed - currentSpeed) * alpha;
      if (Math.abs(currentSpeed) < 0.005 && targetSpeed === 0) currentSpeed = 0;

      // 33.33 RPM = 200 deg/sec
      angle = (angle + dt * 200 * currentSpeed) % 360;
      if (rotorRef.current) {
        rotorRef.current.style.transform = `rotate(${angle.toFixed(2)}deg)`;
      }

      if (haloRef.current) {
        const bass = metricsRef.current.bass;
        const glowStrength =
          spinDirRef.current !== 0
            ? 0.92
            : stoppedRef.current
            ? 0.18
            : onAirRef.current
            ? 0.35 + bass * 0.65 * Math.max(0.35, levelWeightRef.current)
            : 0.12;
        haloRef.current.style.opacity = glowStrength.toFixed(2);
      }
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [deckState.deck, metricsRef]);

  const isA = deckState.deck === 'A';
  const accentText = isA ? 'text-cyan-400' : 'text-fuchsia-400';
  const accentBorder = isA ? 'border-cyan-500/40' : 'border-fuchsia-500/40';
  const accentRing = isA
    ? 'shadow-[0_0_45px_rgba(34,211,238,0.45)] border-cyan-400/80'
    : 'shadow-[0_0_45px_rgba(232,121,249,0.45)] border-fuchsia-400/80';
  const spinDir = platterControl?.spinDir ?? 0;
  const isManualStopped = platterControl?.stopped ?? false;
  const displayStatus =
    spinDir === -1
      ? 'BACKSPIN'
      : spinDir === 1
      ? 'SPIN FWD'
      : isManualStopped
      ? 'VINYL BRAKE'
      : deckState.status;
  const statusPillClass =
    displayStatus === 'ON AIR'
      ? isA
        ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
        : 'bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-400/50'
      : displayStatus === 'MIXING'
      ? 'bg-amber-500/25 text-amber-200 border-amber-400/60 animate-pulse'
      : displayStatus === 'VINYL BRAKE' || displayStatus === 'BACKSPIN'
      ? 'bg-rose-500/30 text-rose-200 border-rose-400/70 animate-pulse'
      : displayStatus === 'SPIN FWD'
      ? isA
        ? 'bg-cyan-500/30 text-cyan-100 border-cyan-300/80 animate-pulse'
        : 'bg-fuchsia-500/30 text-fuchsia-100 border-fuchsia-300/80 animate-pulse'
      : 'bg-zinc-800/80 text-zinc-400 border-zinc-700';

  const trackTitle = deckState.track?.title || t('live.noTrackLoaded');
  const bpmText = deckState.track ? deckState.track.bpm.toFixed(1) : '--.-';
  const pitchText = `${deckState.pitchPct >= 0 ? '+' : ''}${deckState.pitchPct.toFixed(1)}%`;

  return (
    <div
      className={`relative flex min-h-0 flex-col justify-between rounded-2xl border bg-zinc-950/90 p-2.5 xl:p-3 shadow-2xl backdrop-blur-md transition-colors ${
        deckState.isOnAir ? accentBorder : 'border-zinc-800/90'
      }`}
    >
      {/* Deck Header Strip */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg font-black text-sm ${
              isA
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-400/40'
                : 'bg-fuchsia-500/20 text-fuchsia-300 border border-fuchsia-400/40'
            }`}
          >
            {deckState.deck}
          </span>
          <div className="min-w-0">
            <div className="truncate text-xs font-bold text-zinc-100" title={trackTitle}>
              {trackTitle}
            </div>
            <div className="flex items-center gap-2 text-[10px] font-mono text-zinc-400">
              <span>{bpmText} BPM</span>
              {deckState.track?.camelot && (
                <span className={`font-bold ${accentText}`}>{deckState.track.camelot}</span>
              )}
              <span className="text-zinc-500">PITCH {pitchText}</span>
            </div>
          </div>
        </div>

        <span
          className={`shrink-0 rounded-md border px-2 py-0.5 text-[10px] font-black tracking-wider ${statusPillClass}`}
        >
          {displayStatus}
        </span>
      </div>

      {/* Center Spinning Jog Wheel */}
      <div className="my-1.5 flex min-h-0 flex-1 items-center justify-center">
        <div className="relative flex h-40 w-40 sm:h-44 sm:w-44 xl:h-48 xl:w-48 2xl:h-56 2xl:w-56 items-center justify-center">
          {/* Bass-reactive outer LED halo */}
          <div
            ref={haloRef}
            className={`pointer-events-none absolute -inset-1.5 rounded-full border-2 transition-opacity ${accentRing}`}
            style={{ opacity: 0.2 }}
          />

          {/* Metallic outer jog rim */}
          <div className="relative h-full w-full rounded-full border border-zinc-700/90 bg-gradient-to-br from-zinc-800 via-zinc-950 to-zinc-900 p-2.5 shadow-[inset_0_0_25px_rgba(0,0,0,0.9)]">
            {/* Rotating Vinyl Platter */}
            <div
              ref={rotorRef}
              className="relative h-full w-full rounded-full border border-zinc-700/80 shadow-inner"
              style={{
                backgroundImage:
                  'repeating-radial-gradient(circle at center, #111116 0px, #111116 3px, #1c1c24 4px, #0d0d12 6px)',
              }}
            >
              {/* Gloss reflection sweep */}
              <div
                className="pointer-events-none absolute inset-0 rounded-full opacity-35"
                style={{
                  background:
                    'conic-gradient(from 0deg, transparent 0deg, rgba(255,255,255,0.22) 38deg, transparent 85deg, transparent 180deg, rgba(255,255,255,0.16) 220deg, transparent 270deg)',
                }}
              />

              {/* Rotating cue needle / platter marker */}
              <div
                className={`absolute left-1/2 top-1.5 h-8 w-1.5 -translate-x-1/2 rounded-full ${
                  isA
                    ? 'bg-cyan-300 shadow-[0_0_12px_rgba(34,211,238,0.95)]'
                    : 'bg-fuchsia-300 shadow-[0_0_12px_rgba(232,121,249,0.95)]'
                }`}
              />

              {/* Subtle 4-quadrant strobe dots */}
              <div className="absolute bottom-2 left-1/2 h-1.5 w-1.5 -translate-x-1/2 rounded-full bg-zinc-500/80" />
              <div className="absolute left-2 top-1/2 h-1.5 w-1.5 -translate-y-1/2 rounded-full bg-zinc-500/80" />
              <div className="absolute right-2 top-1/2 h-1.5 w-1.5 -translate-y-1/2 rounded-full bg-zinc-500/80" />
            </div>

            {/* Stationary Center OLED Screen */}
            <div className="pointer-events-none absolute inset-[23%] flex flex-col items-center justify-center rounded-full border border-zinc-700/90 bg-zinc-950/95 p-2 text-center shadow-[0_0_20px_rgba(0,0,0,0.95)]">
              <div className={`text-[10px] font-black tracking-widest ${accentText}`}>
                DECK {deckState.deck}
              </div>
              <div className="mt-0.5 font-mono text-lg font-black leading-none text-zinc-100">
                {bpmText}
              </div>
              <div className="mt-0.5 text-[9px] font-semibold uppercase tracking-wider text-zinc-500">
                BPM {deckState.track?.camelot ? `• ${deckState.track.camelot}` : ''}
              </div>
              <div className="mt-1.5 font-mono text-[11px] font-bold text-zinc-300">
                -{formatClock(deckState.trackRemainingSec)}
              </div>
              <div className="mt-0.5 flex items-center gap-1 text-[9px] text-zinc-500">
                <Disc3 className="h-2.5 w-2.5" />
                <span>{formatClock(deckState.trackElapsedSec)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Track Progress & Tactile CUE / PLAY Buttons */}
      <div className="space-y-2.5">
        <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-900">
          <div
            className={`h-full transition-[width] duration-150 ${
              isA
                ? 'bg-gradient-to-r from-cyan-500 to-emerald-400'
                : 'bg-gradient-to-r from-fuchsia-500 to-purple-400'
            }`}
            style={{ width: `${(deckState.trackProgress * 100).toFixed(1)}%` }}
          />
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {/* Tactile CUE button */}
            <div
              className={`flex h-9 w-9 items-center justify-center rounded-full border-2 text-[9px] font-black tracking-wider ${
                deckState.status === 'CUE READY'
                  ? 'border-amber-400 bg-amber-500/20 text-amber-200 shadow-[0_0_12px_rgba(251,191,36,0.45)]'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-500'
              }`}
            >
              CUE
            </div>

            {/* Tactile PLAY/PAUSE button */}
            <button
              type="button"
              onClick={onTogglePlay}
              title={isPlaying ? t('live.pauseKeyTitle') : t('live.playKeyTitle')}
              className={`flex h-9 w-9 items-center justify-center rounded-full border-2 transition ${
                isPlaying && deckState.isOnAir
                  ? 'border-emerald-400 bg-emerald-500/20 text-emerald-300 shadow-[0_0_14px_rgba(52,211,153,0.5)]'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-emerald-500/60 hover:text-emerald-300'
              }`}
            >
              {isPlaying && deckState.isOnAir ? (
                <Pause className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current ml-0.5" />
              )}
            </button>

            {/* Quick Spin / Stop (Vinyl Brake) buttons with keyboard hotkey caps */}
            {hotkeys && (
              <div className="ml-1 flex items-center gap-1">
                <button
                  type="button"
                  title={t('live.deckBackspinTitle', { deck: deckState.deck, key: hotkeys.backspin })}
                  onPointerDown={(e) => {
                    e.preventDefault();
                    try {
                      e.currentTarget.setPointerCapture(e.pointerId);
                    } catch {
                      // ignore
                    }
                    onSpinStart?.(-1);
                  }}
                  onPointerUp={() => onSpinEnd?.()}
                  onPointerCancel={() => onSpinEnd?.()}
                  onLostPointerCapture={() => onSpinEnd?.()}
                  className={`touch-none flex h-8 flex-col items-center justify-center rounded-lg border px-1.5 font-mono transition ${
                    spinDir === -1
                      ? 'border-orange-400 bg-orange-500/30 text-orange-100 shadow-[0_0_10px_rgba(251,146,60,0.65)]'
                      : 'border-zinc-800 bg-zinc-900/90 text-zinc-400 hover:border-orange-500/50 hover:text-orange-200'
                  }`}
                >
                  <RotateCcw className="h-3 w-3" />
                  <span className="text-[7px] font-black leading-none mt-0.5">{hotkeys.backspin}</span>
                </button>
                <button
                  type="button"
                  title={t('live.deckStopTitle', { deck: deckState.deck, key: hotkeys.stop })}
                  onClick={() => onToggleStop?.()}
                  className={`flex h-8 flex-col items-center justify-center rounded-lg border px-1.5 font-mono transition ${
                    isManualStopped
                      ? 'border-rose-400 bg-rose-500/30 text-rose-100 shadow-[0_0_10px_rgba(251,113,133,0.65)]'
                      : 'border-zinc-800 bg-zinc-900/90 text-zinc-400 hover:border-rose-500/50 hover:text-rose-200'
                  }`}
                >
                  <Square className="h-2.5 w-2.5 fill-current" />
                  <span className="text-[7px] font-black leading-none mt-0.5">{hotkeys.stop}</span>
                </button>
                <button
                  type="button"
                  title={t('live.deckSpinFwdTitle', { deck: deckState.deck, key: hotkeys.spinFwd })}
                  onPointerDown={(e) => {
                    e.preventDefault();
                    try {
                      e.currentTarget.setPointerCapture(e.pointerId);
                    } catch {
                      // ignore
                    }
                    onSpinStart?.(1);
                  }}
                  onPointerUp={() => onSpinEnd?.()}
                  onPointerCancel={() => onSpinEnd?.()}
                  onLostPointerCapture={() => onSpinEnd?.()}
                  className={`touch-none flex h-8 flex-col items-center justify-center rounded-lg border px-1.5 font-mono transition ${
                    spinDir === 1
                      ? isA
                        ? 'border-cyan-400 bg-cyan-500/30 text-cyan-100 shadow-[0_0_10px_rgba(34,211,238,0.65)]'
                        : 'border-fuchsia-400 bg-fuchsia-500/30 text-fuchsia-100 shadow-[0_0_10px_rgba(232,121,249,0.65)]'
                      : 'border-zinc-800 bg-zinc-900/90 text-zinc-400 hover:border-cyan-500/50 hover:text-cyan-200'
                  }`}
                >
                  <RotateCw className="h-3 w-3" />
                  <span className="text-[7px] font-black leading-none mt-0.5">{hotkeys.spinFwd}</span>
                </button>
              </div>
            )}
          </div>

          <div className="text-right font-mono text-[10px] text-zinc-500">
            <div>KEY: {deckState.track?.musical_key || '—'}</div>
            <div>TRACK #{deckState.track ? deckState.track.index + 1 : '—'}</div>
          </div>
        </div>
      </div>
    </div>
  );
};
