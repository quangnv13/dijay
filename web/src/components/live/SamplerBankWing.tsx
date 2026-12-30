import React from 'react';
import { Radio, Volume2 } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { LiveDeckState, SamplerPadKey, SamplerPadRuntime } from '../../live/choreography';

interface Props {
  deckState: LiveDeckState;
  liveJamEnabled?: boolean;
  onPressSampler: (key: SamplerPadKey) => void;
  onReleaseSampler: (key: SamplerPadKey) => void;
}

const SAMPLER_COLORS: Record<SamplerPadRuntime['color'], { idle: string; lit: string }> = {
  amber: {
    idle: 'border-amber-500/25 bg-zinc-900/85 text-amber-300/75 hover:border-amber-400/60',
    lit: 'border-amber-300 bg-amber-500/35 text-amber-50 shadow-[0_0_20px_rgba(251,191,36,0.75)] scale-[0.98]',
  },
  orange: {
    idle: 'border-orange-500/25 bg-zinc-900/85 text-orange-300/75 hover:border-orange-400/60',
    lit: 'border-orange-300 bg-orange-500/35 text-orange-50 shadow-[0_0_20px_rgba(251,146,60,0.75)] scale-[0.98]',
  },
  rose: {
    idle: 'border-rose-500/25 bg-zinc-900/85 text-rose-300/75 hover:border-rose-400/60',
    lit: 'border-rose-300 bg-rose-500/35 text-rose-50 shadow-[0_0_20px_rgba(251,113,133,0.75)] scale-[0.98]',
  },
  fuchsia: {
    idle: 'border-fuchsia-500/25 bg-zinc-900/85 text-fuchsia-300/75 hover:border-fuchsia-400/60',
    lit: 'border-fuchsia-300 bg-fuchsia-500/35 text-fuchsia-50 shadow-[0_0_20px_rgba(232,121,249,0.75)] scale-[0.98]',
  },
  cyan: {
    idle: 'border-cyan-500/25 bg-zinc-900/85 text-cyan-300/75 hover:border-cyan-400/60',
    lit: 'border-cyan-300 bg-cyan-500/35 text-cyan-50 shadow-[0_0_20px_rgba(34,211,238,0.75)] scale-[0.98]',
  },
  emerald: {
    idle: 'border-emerald-500/25 bg-zinc-900/85 text-emerald-300/75 hover:border-emerald-400/60',
    lit: 'border-emerald-300 bg-emerald-500/35 text-emerald-50 shadow-[0_0_20px_rgba(52,211,153,0.75)] scale-[0.98]',
  },
  violet: {
    idle: 'border-violet-500/25 bg-zinc-900/85 text-violet-300/75 hover:border-violet-400/60',
    lit: 'border-violet-300 bg-violet-500/35 text-violet-50 shadow-[0_0_20px_rgba(167,139,250,0.75)] scale-[0.98]',
  },
  sky: {
    idle: 'border-sky-500/25 bg-zinc-900/85 text-sky-300/75 hover:border-sky-400/60',
    lit: 'border-sky-300 bg-sky-500/35 text-sky-50 shadow-[0_0_20px_rgba(56,189,248,0.75)] scale-[0.98]',
  },
};

export const SamplerBankWing: React.FC<Props> = ({
  deckState,
  liveJamEnabled = false,
  onPressSampler,
  onReleaseSampler,
}) => {
  const { t } = useI18n();
  const activeCamelot =
    deckState.deckA.levelWeight >= deckState.deckB.levelWeight
      ? deckState.deckA.track?.camelot
      : deckState.deckB.track?.camelot;

  return (
    <div className="flex min-h-0 flex-col justify-between gap-2 overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-950/90 p-2.5 shadow-2xl backdrop-blur-md">
      {/* Header */}
      <div className="flex items-center justify-between gap-1.5 border-b border-zinc-800/80 pb-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <Volume2 className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span className="truncate text-[10px] font-black tracking-widest text-zinc-200">
            {t('live.samplerBankTitle')}
          </span>
        </div>
        <span
          className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[9px] font-bold ${
            liveJamEnabled
              ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-200'
              : 'border-amber-500/30 bg-amber-500/15 text-amber-300'
          }`}
        >
          {liveJamEnabled
            ? 'LIVE AUDIO'
            : deckState.nextSamplerInSec !== null && deckState.nextSamplerInSec <= 15
            ? t('live.samplerNextIn', { sec: String(Math.ceil(deckState.nextSamplerInSec)) })
            : deckState.totalSamplerHits > 0
            ? t('live.samplerHitsCount', { count: deckState.totalSamplerHits })
            : 'DJS-1000'}
        </span>
      </div>

      {/* 8 One-Shot RGB Sampler Pads (2x4 grid) */}
      <div className="grid min-h-0 flex-1 grid-cols-2 gap-1.5">
        {deckState.samplerPads.map((pad) => {
          const palette = SAMPLER_COLORS[pad.color];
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
                onPressSampler(pad.key);
              }}
              onPointerUp={() => onReleaseSampler(pad.key)}
              onPointerCancel={() => onReleaseSampler(pad.key)}
              onLostPointerCapture={() => onReleaseSampler(pad.key)}
              title={t('live.padHotkeyTitle', { label: pad.label, hotkey: pad.hotkey })}
              className={`touch-none relative flex flex-col items-center justify-center rounded-xl border px-1.5 py-1.5 text-center transition-all duration-100 active:scale-95 ${
                pad.active
                  ? palette.lit
                  : pad.upcoming
                  ? `${palette.idle} ring-1 ring-amber-400/80 border-amber-400/70 animate-pulse`
                  : palette.idle
              }`}
            >
              <span className="absolute right-1.5 top-1 font-mono text-[8px] opacity-55">
                {pad.hotkey}
              </span>
              <span className="text-[10px] font-black tracking-wider leading-tight">
                {pad.shortLabel}
              </span>
              <span className="mt-0.5 h-3 font-mono text-[8px] font-bold opacity-85">
                {pad.subLabel || ''}
              </span>
            </button>
          );
        })}
      </div>

      {/* Bottom Master Beat / Bar / Key Sync Strip */}
      <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/60 px-2.5 py-1.5">
        <div className="flex items-center justify-between text-[9px] font-mono">
          <span className="inline-flex items-center gap-1 font-bold text-zinc-400">
            <Radio className="h-3 w-3 text-cyan-400" />
            BAR {String(deckState.barNumber).padStart(3, '0')} • B{deckState.beatIndex}
          </span>
          <span className="font-black text-cyan-300">{activeCamelot || '--'}</span>
        </div>
        <div className="mt-0.5 truncate text-[9px] text-zinc-500">
          {liveJamEnabled ? t('live.samplerLiveAudioHint') : t('live.samplerManualHint')}
        </div>
      </div>
    </div>
  );
};
