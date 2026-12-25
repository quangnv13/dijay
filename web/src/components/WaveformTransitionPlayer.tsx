import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/plugins/regions';
import { Play, Pause, Volume2 } from 'lucide-react';
import { useI18n } from '../i18n';
import type { PreviewMetadata } from '../types/dijay';

interface Props {
  audioUrl: string | null;
  meta: PreviewMetadata | null;
  cacheKey?: string | number;
}

function formatSec(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export const WaveformTransitionPlayer: React.FC<Props> = ({ audioUrl, meta, cacheKey }) => {
  const { t } = useI18n();
  const regionLabel = t('wave.regionMix');
  const swapLabel = t('wave.markerSwap');
  const errorFallback = t('wave.error');

  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isReady, setIsReady] = useState(false);
  const [currentSec, setCurrentSec] = useState(0);
  const [durationSec, setDurationSec] = useState(meta?.duration_sec ?? 0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !audioUrl) {
      setIsReady(false);
      setIsPlaying(false);
      return;
    }

    setIsReady(false);
    setIsPlaying(false);
    setCurrentSec(0);
    setErrorMsg(null);

    const regions = RegionsPlugin.create();
    const versionedUrl = cacheKey ? `${audioUrl}?t=${cacheKey}` : audioUrl;

    const ws = WaveSurfer.create({
      container: el,
      url: versionedUrl,
      backend: 'MediaElement',
      height: 76,
      waveColor: '#52525b',
      progressColor: '#06b6d4',
      cursorColor: '#22d3ee',
      cursorWidth: 2,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      plugins: [regions],
    });

    ws.on('ready', (dur) => {
      setIsReady(true);
      setDurationSec(dur || meta?.duration_sec || 0);
      regions.clearRegions();
      if (meta && meta.transition_end_sec > meta.transition_start_sec) {
        regions.addRegion({
          id: 'transition-window',
          start: meta.transition_start_sec,
          end: meta.transition_end_sec,
          color: 'rgba(16, 185, 129, 0.22)',
          content: regionLabel,
          drag: false,
          resize: false,
        });
      }
      if (meta?.xf_start_sec != null && meta?.xf_end_sec != null && meta.xf_end_sec > meta.xf_start_sec) {
        const durBound = dur || meta.duration_sec || meta.xf_end_sec;
        const xfVisualEnd = Math.min(durBound, Math.max(meta.xf_end_sec, meta.xf_start_sec + 0.06));
        regions.addRegion({
          id: 'xf-window',
          start: meta.xf_start_sec,
          end: xfVisualEnd,
          color: 'rgba(217, 70, 239, 0.22)',
          drag: false,
          resize: false,
        });
      }
      if (meta?.swap_sec != null && Number.isFinite(meta.swap_sec)) {
        const durBound = dur || meta.duration_sec || meta.swap_sec + 0.06;
        regions.addRegion({
          id: 'swap-marker',
          start: meta.swap_sec,
          end: Math.min(durBound, meta.swap_sec + 0.05),
          color: 'rgba(245, 158, 11, 0.85)',
          content: swapLabel,
          drag: false,
          resize: false,
        });
      }
      if (meta?.downbeat_times_sec) {
        meta.downbeat_times_sec.slice(0, 24).forEach((time, idx) => {
          regions.addRegion({
            id: `db-${idx}`,
            start: time,
            end: time + 0.03,
            color: 'rgba(34, 211, 238, 0.45)',
            drag: false,
            resize: false,
          });
        });
      }
    });

    ws.on('timeupdate', (time) => setCurrentSec(time));
    ws.on('play', () => setIsPlaying(true));
    ws.on('pause', () => setIsPlaying(false));
    ws.on('finish', () => setIsPlaying(false));
    ws.on('error', (err) => {
      setErrorMsg(String(err || errorFallback));
    });

    wsRef.current = ws;

    return () => {
      ws.destroy();
      wsRef.current = null;
    };
  }, [audioUrl, cacheKey, meta, regionLabel, swapLabel, errorFallback]);

  if (!audioUrl) {
    return (
      <div className="flex h-24 items-center justify-center rounded-xl border border-dashed border-zinc-800 bg-zinc-950/60 px-4 text-center text-xs text-zinc-500">
        {t('wave.empty')}
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
      <div className="mb-2 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            disabled={!isReady}
            onClick={() => wsRef.current?.playPause()}
            className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-cyan-500 text-zinc-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
          </button>
          <div>
            <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
              <Volume2 className="h-3.5 w-3.5 text-cyan-400" />
              <span>WaveSurfer HTTP 206 Stream</span>
            </div>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-zinc-400">
              <span>
                {formatSec(currentSec)} / {formatSec(durationSec)}
              </span>
              {meta && (
                <span className="text-emerald-400">
                  • Mix: {meta.transition_start_sec.toFixed(1)}s → {meta.transition_end_sec.toFixed(1)}s
                </span>
              )}
              {meta?.swap_sec != null && (
                <span className="text-amber-300">
                  • {t('wave.swapAt', { sec: meta.swap_sec.toFixed(1) })}
                </span>
              )}
              {meta?.xf_start_sec != null && meta?.xf_end_sec != null && (
                <span className="text-fuchsia-300">
                  • XF: {meta.xf_start_sec.toFixed(2)}s→{meta.xf_end_sec.toFixed(2)}s
                </span>
              )}
              {meta?.track_b_entry_mode && meta.track_b_entry_mode !== 'transition_start' && (
                <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200 ring-1 ring-amber-400/40">
                  {t('wave.entryAtSwapBadge')}
                </span>
              )}
            </div>
          </div>
        </div>
        {!isReady && !errorMsg && (
          <span className="text-xs text-zinc-500">{t('wave.loading')}</span>
        )}
        {errorMsg && <span className="text-xs text-rose-400">{errorMsg}</span>}
      </div>

      <div ref={containerRef} className="w-full" />
    </div>
  );
};
