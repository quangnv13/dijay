import React from 'react';
import { ListMusic, Sparkles } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { ExtendedFxKey, ExtendedFxRuntime, FxPadKey, LiveDeckState } from '../../live/choreography';
import type { LiveTimelineTrack } from '../../types/dijay';

interface Props {
  deckState: LiveDeckState;
  timeline: LiveTimelineTrack[];
  onPressPad: (key: FxPadKey) => void;
  onReleasePad: (key: FxPadKey) => void;
  onPressExtFx?: (key: ExtendedFxKey) => void;
  onReleaseExtFx?: (key: ExtendedFxKey) => void;
  onJumpToTrack: (sec: number) => void;
}

const EXT_COLORS: Record<ExtendedFxRuntime['color'], { idle: string; lit: string }> = {
  rose: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-rose-500/50 hover:text-rose-200',
    lit: 'border-rose-400 bg-rose-500/25 text-rose-100 shadow-[0_0_14px_rgba(251,113,133,0.6)]',
  },
  amber: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-amber-500/50 hover:text-amber-200',
    lit: 'border-amber-400 bg-amber-500/25 text-amber-100 shadow-[0_0_14px_rgba(251,191,36,0.6)]',
  },
  sky: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-sky-500/50 hover:text-sky-200',
    lit: 'border-sky-400 bg-sky-500/25 text-sky-100 shadow-[0_0_14px_rgba(56,189,248,0.6)]',
  },
  fuchsia: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-fuchsia-500/50 hover:text-fuchsia-200',
    lit: 'border-fuchsia-400 bg-fuchsia-500/25 text-fuchsia-100 shadow-[0_0_14px_rgba(232,121,249,0.6)]',
  },
  cyan: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-cyan-500/50 hover:text-cyan-200',
    lit: 'border-cyan-400 bg-cyan-500/25 text-cyan-100 shadow-[0_0_14px_rgba(34,211,238,0.6)]',
  },
  emerald: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-emerald-500/50 hover:text-emerald-200',
    lit: 'border-emerald-400 bg-emerald-500/25 text-emerald-100 shadow-[0_0_14px_rgba(52,211,153,0.6)]',
  },
  orange: {
    idle: 'border-zinc-800 bg-zinc-900/75 text-zinc-400 hover:border-orange-500/50 hover:text-orange-200',
    lit: 'border-orange-400 bg-orange-500/25 text-orange-100 shadow-[0_0_14px_rgba(251,146,60,0.6)]',
  },
};

export const ProFxQueueWing: React.FC<Props> = ({
  deckState,
  timeline,
  onPressPad,
  onReleasePad,
  onPressExtFx,
  onReleaseExtFx,
  onJumpToTrack,
}) => {
  const { t } = useI18n();

  return (
    <div className="flex min-h-0 flex-col justify-between gap-2 overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-950/90 p-2.5 shadow-2xl backdrop-blur-md">
      {/* Top Half: Dedicated Extended FX Rack (R1 / R2 / R4) */}
      <div>
        <div className="mb-1.5 flex items-center justify-between gap-1.5 border-b border-zinc-800/80 pb-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-fuchsia-400" />
            <span className="truncate text-[10px] font-black tracking-widest text-zinc-200">
              {t('live.proFxRackTitle')}
            </span>
          </div>
          <span className="shrink-0 rounded bg-fuchsia-500/15 border border-fuchsia-500/30 px-1.5 py-0.5 font-mono text-[8px] font-bold text-fuchsia-300">
            R1•R2•R4
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1">
          {deckState.extendedFxUnits.map((unit) => {
            const palette = EXT_COLORS[unit.color];
            return (
              <button
                key={unit.key}
                type="button"
                title={t('live.padHotkeyTitle', { label: unit.shortLabel, hotkey: unit.hotkey })}
                onPointerDown={(e) => {
                  e.preventDefault();
                  try {
                    e.currentTarget.setPointerCapture(e.pointerId);
                  } catch {
                    // ignore
                  }
                  if (onPressExtFx) onPressExtFx(unit.key);
                  else onPressPad(unit.padKey);
                }}
                onPointerUp={() => {
                  if (onReleaseExtFx) onReleaseExtFx(unit.key);
                  else onReleasePad(unit.padKey);
                }}
                onPointerCancel={() => {
                  if (onReleaseExtFx) onReleaseExtFx(unit.key);
                  else onReleasePad(unit.padKey);
                }}
                onLostPointerCapture={() => {
                  if (onReleaseExtFx) onReleaseExtFx(unit.key);
                  else onReleasePad(unit.padKey);
                }}
                className={`touch-none relative flex flex-col items-start justify-between rounded-lg border px-2 py-1.5 text-left transition-all active:scale-95 ${
                  unit.active
                    ? palette.lit
                    : unit.upcoming
                    ? `${palette.idle} ring-1 ring-amber-400/75 border-amber-400/60 animate-pulse`
                    : palette.idle
                }`}
              >
                <div className="flex w-full items-center justify-between gap-1">
                  <span className="font-mono text-[7px] font-bold opacity-60">{unit.group}</span>
                  <div className="flex items-center gap-1">
                    <span className="font-mono text-[8px] font-black opacity-65">{unit.hotkey}</span>
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        unit.active
                          ? 'bg-white shadow-[0_0_6px_#fff]'
                          : unit.upcoming
                          ? 'bg-amber-400'
                          : 'bg-zinc-700'
                      }`}
                    />
                  </div>
                </div>
                <span className="mt-0.5 truncate w-full text-[9px] font-black tracking-wider">
                  {unit.shortLabel}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Bottom Half: Compact Live Setlist Queue */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="mb-1.5 flex items-center justify-between gap-1.5 border-b border-zinc-800/80 pb-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <ListMusic className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
            <span className="truncate text-[10px] font-black tracking-widest text-zinc-200">
              {t('live.setlistQueueTitle')}
            </span>
          </div>
          <span className="font-mono text-[9px] font-bold text-zinc-500">
            {deckState.activeTrackIndex + 1}/{timeline.length}
          </span>
        </div>

        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-0.5">
          {timeline.map((tr) => {
            const isCurrent = tr.index === deckState.activeTrackIndex;
            const isNext = tr.index === deckState.activeTrackIndex + 1;
            const isPast = tr.index < deckState.activeTrackIndex;
            return (
              <button
                key={tr.index}
                type="button"
                onClick={() => onJumpToTrack(tr.solo_start_sec)}
                title={`#${tr.index + 1} ${tr.title} (${tr.bpm.toFixed(1)} BPM)`}
                className={`flex w-full items-center gap-1.5 rounded-lg border px-2 py-1 text-left transition ${
                  isCurrent
                    ? 'border-cyan-400/60 bg-cyan-500/15 text-zinc-100'
                    : isNext
                    ? 'border-fuchsia-500/35 bg-fuchsia-500/10 text-zinc-200 hover:border-fuchsia-400/60'
                    : isPast
                    ? 'border-zinc-900 bg-zinc-900/30 text-zinc-500 hover:border-zinc-700 hover:text-zinc-300'
                    : 'border-zinc-800/70 bg-zinc-900/55 text-zinc-300 hover:border-zinc-700'
                }`}
              >
                <span
                  className={`flex h-4 w-4 shrink-0 items-center justify-center rounded font-mono text-[8px] font-black ${
                    tr.deck === 'A'
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'bg-fuchsia-500/20 text-fuchsia-300'
                  }`}
                >
                  {tr.deck}
                </span>
                <span className="min-w-0 flex-1 truncate text-[10px] font-semibold">
                  {tr.index + 1}. {tr.title}
                </span>
                {isCurrent ? (
                  <span className="shrink-0 rounded bg-emerald-500/25 px-1 py-0.5 font-mono text-[7px] font-black text-emerald-300">
                    {t('live.queuePlaying')}
                  </span>
                ) : isNext ? (
                  <span className="shrink-0 rounded bg-fuchsia-500/25 px-1 py-0.5 font-mono text-[7px] font-black text-fuchsia-200">
                    {t('live.queueNext')}
                  </span>
                ) : (
                  <span className="shrink-0 font-mono text-[8px] text-zinc-500">
                    {tr.camelot || `${tr.bpm.toFixed(0)}`}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
