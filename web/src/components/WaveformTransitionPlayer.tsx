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
  }, [audioUrl, cacheKey, meta, regionLabel, errorFallback]);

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
            <div className="text-[11px] text-zinc-400">
              {formatSec(currentSec)} / {formatSec(durationSec)}
              {meta && (
                <span className="ml-2 text-emerald-400">
                  • Mix: {meta.transition_start_sec.toFixed(1)}s → {meta.transition_end_sec.toFixed(1)}s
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
