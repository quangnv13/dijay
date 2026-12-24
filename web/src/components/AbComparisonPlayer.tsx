import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import { Play, Pause, ArrowLeftRight } from 'lucide-react';
import { useI18n } from '../i18n';

interface Props {
  preUrl: string | null;
  postUrl: string | null;
  cacheKey?: string | number;
}

export const AbComparisonPlayer: React.FC<Props> = ({ preUrl, postUrl, cacheKey }) => {
  const { t } = useI18n();
  const preContainerRef = useRef<HTMLDivElement | null>(null);
  const postContainerRef = useRef<HTMLDivElement | null>(null);
  const preWsRef = useRef<WaveSurfer | null>(null);
  const postWsRef = useRef<WaveSurfer | null>(null);

  const [activeDeck, setActiveDeck] = useState<'A' | 'B'>('B');
  const activeDeckRef = useRef<'A' | 'B'>('B');
  const [isPlaying, setIsPlaying] = useState(false);
  const [readyA, setReadyA] = useState(false);
  const [readyB, setReadyB] = useState(false);

  useEffect(() => {
    if (!preUrl || !postUrl || !preContainerRef.current || !postContainerRef.current) {
      setReadyA(false);
      setReadyB(false);
      setIsPlaying(false);
      return;
    }

    const suffix = cacheKey ? `?t=${cacheKey}` : '';
    const wsA = WaveSurfer.create({
      container: preContainerRef.current,
      url: `${preUrl}${suffix}`,
      backend: 'MediaElement',
      height: 54,
      waveColor: '#52525b',
      progressColor: '#f59e0b',
      cursorColor: '#fbbf24',
      barWidth: 2,
      barGap: 2,
      normalize: true,
    });

    const wsB = WaveSurfer.create({
      container: postContainerRef.current,
      url: `${postUrl}${suffix}`,
      backend: 'MediaElement',
      height: 54,
      waveColor: '#52525b',
      progressColor: '#10b981',
      cursorColor: '#34d399',
      barWidth: 2,
      barGap: 2,
      normalize: true,
    });

    wsA.on('ready', () => {
      wsA.setMuted(activeDeckRef.current !== 'A');
      setReadyA(true);
    });
    wsB.on('ready', () => {
      wsB.setMuted(activeDeckRef.current !== 'B');
      setReadyB(true);
    });

    wsB.on('finish', () => setIsPlaying(false));
    wsA.on('interaction', (newTime) => {
      wsB.setTime(newTime);
    });
    wsB.on('interaction', (newTime) => {
      wsA.setTime(newTime);
    });

    preWsRef.current = wsA;
    postWsRef.current = wsB;

    return () => {
      wsA.destroy();
      wsB.destroy();
      preWsRef.current = null;
      postWsRef.current = null;
    };
  }, [preUrl, postUrl, cacheKey]);

  useEffect(() => {
    activeDeckRef.current = activeDeck;
    preWsRef.current?.setMuted(activeDeck !== 'A');
    postWsRef.current?.setMuted(activeDeck !== 'B');
  }, [activeDeck]);

  const togglePlay = () => {
    const a = preWsRef.current;
    const b = postWsRef.current;
    if (!a || !b) return;
    if (isPlaying) {
      a.pause();
      b.pause();
      setIsPlaying(false);
    } else {
      const time = b.getCurrentTime();
      a.setTime(time);
      void a.play();
      void b.play();
      setIsPlaying(true);
    }
  };

  if (!preUrl || !postUrl) {
    return (
      <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-950/60 p-6 text-center text-sm text-zinc-400">
        {t('ab.emptyPrefix')} <strong>{t('ab.emptyStrong')}</strong> {t('ab.emptySuffix')}
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-950 p-4">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={!readyA || !readyB}
            onClick={togglePlay}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-cyan-400 disabled:opacity-40"
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            {isPlaying ? t('ab.pause') : t('ab.play')}
          </button>

          <button
            type="button"
            onClick={() => setActiveDeck((prev) => (prev === 'A' ? 'B' : 'A'))}
            className="inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-900 px-4 py-2 text-sm font-semibold text-zinc-100 transition hover:border-cyan-500/60"
          >
            <ArrowLeftRight className="h-4 w-4 text-cyan-400" />
            {t('ab.listening')} {activeDeck === 'A' ? t('ab.listeningA') : t('ab.listeningB')}
          </button>
        </div>

        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setActiveDeck('A')}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              activeDeck === 'A'
                ? 'bg-amber-500 text-zinc-950'
                : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {t('ab.deckA')}
          </button>
          <button
            type="button"
            onClick={() => setActiveDeck('B')}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              activeDeck === 'B'
                ? 'bg-emerald-500 text-zinc-950'
                : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {t('ab.deckB')}
          </button>
        </div>
      </div>

      <div className="space-y-3">
        <div
          className={`rounded-xl border p-2.5 transition ${
            activeDeck === 'A' ? 'border-amber-500/60 bg-amber-500/5' : 'border-zinc-800 bg-zinc-900/40 opacity-70'
          }`}
        >
          <div className="mb-1 text-xs font-medium text-amber-300">{t('ab.labelA')}</div>
          <div ref={preContainerRef} />
        </div>
        <div
          className={`rounded-xl border p-2.5 transition ${
            activeDeck === 'B' ? 'border-emerald-500/60 bg-emerald-500/5' : 'border-zinc-800 bg-zinc-900/40 opacity-70'
          }`}
        >
          <div className="mb-1 text-xs font-medium text-emerald-300">{t('ab.labelB')}</div>
          <div ref={postContainerRef} />
        </div>
      </div>
    </div>
  );
};
