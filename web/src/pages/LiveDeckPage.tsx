import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Disc3,
  ExternalLink,
  FastForward,
  FolderOpen,
  Maximize2,
  Minimize2,
  Monitor,
  Pause,
  Play,
  Radio,
  SkipBack,
  SkipForward,
  Sparkles,
  Volume2,
  VolumeX,
  Wand2,
  Zap,
} from 'lucide-react';
import { getLiveDeck } from '../api/client';
import {
  AudioVisualizerCanvas,
  type AudioMetrics,
  type VisualizerMode,
} from '../components/live/AudioVisualizerCanvas';
import { DjMixerCenter } from '../components/live/DjMixerCenter';
import { JogWheelDeck } from '../components/live/JogWheelDeck';
import { MixCueNotification } from '../components/live/MixCueNotification';
import { ProFxQueueWing } from '../components/live/ProFxQueueWing';
import { SamplerBankWing } from '../components/live/SamplerBankWing';
import { LanguageSwitcher, useI18n } from '../i18n';
import { localizeLiveReason } from '../i18n/translations';
import {
  BASE_TRANSITION_LABELS,
  FX_PAD_DEFS,
  SAMPLER_PAD_DEFS,
  computeLiveDeckState,
  type FxPadKey,
  type LiveDeckState,
  type SamplerPadKey,
} from '../live/choreography';
import { STAGE_PALETTES } from '../stage/palettes';
import { StageSyncClient } from '../stage/sync';
import {
  STAGE_STYLE_LIST,
  type StageConfig,
} from '../stage/types';
import type { LiveDeckPayload } from '../types/dijay';

interface Props {
  projectName: string;
  onBackToStudio: () => void;
  onBackToProjects: () => void;
}

const VIS_MODES: Array<{ id: VisualizerMode; label: string }> = [
  { id: 'nebula', label: 'Club Nebula' },
  { id: 'spectrum', label: 'CDJ Spectrum' },
  { id: 'vortex', label: 'Cyber Vortex' },
];

function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
  }
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export const LiveDeckPage: React.FC<Props> = ({
  projectName,
  onBackToStudio,
  onBackToProjects,
}) => {
  const { lang, t } = useI18n();
  const [payload, setPayload] = useState<LiveDeckPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedAudioUrl, setSelectedAudioUrl] = useState<string>('');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(0.95);
  const [muted, setMuted] = useState(false);
  const [visMode, setVisMode] = useState<VisualizerMode>('nebula');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [stageRemoteOpen, setStageRemoteOpen] = useState(false);
  const [stageRemoteState, setStageRemoteState] = useState<Partial<StageConfig>>({
    style: 'triple_rings',
    paletteId: 'cyber_neon',
    blackout: false,
    showCalibration: false,
  });

  const containerRef = useRef<HTMLDivElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaElementAudioSourceNode | null>(null);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const stageFftRef = useRef<number[]>(new Array<number>(64).fill(0));
  const stageSyncRef = useRef<StageSyncClient | null>(null);
  const stageSeqRef = useRef<number>(0);

  const payloadRef = useRef<LiveDeckPayload | null>(null);
  const isPlayingRef = useRef<boolean>(false);
  const pendingSeekRef = useRef<number | null>(null);
  const manualBoostsRef = useRef<Partial<Record<FxPadKey, number>>>({});
  const manualSamplerBoostsRef = useRef<Partial<Record<SamplerPadKey, number>>>({});
  const burstSignalRef = useRef<number>(0);

  const metricsRef = useRef<AudioMetrics>({
    bass: 0,
    mid: 0,
    high: 0,
    rms: 0,
    kickFlash: 0,
  });

  const initialDeckState = useMemo(
    () => computeLiveDeckState(0, null, false),
    [],
  );
  const deckStateRef = useRef<LiveDeckState>(initialDeckState);
  const [deckState, setDeckState] = useState<LiveDeckState>(initialDeckState);

  useEffect(() => {
    payloadRef.current = payload;
  }, [payload]);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  // Connect to backend Stage WebSocket Hub as "deck" publisher
  useEffect(() => {
    const client = new StageSyncClient(projectName, 'deck', {
      onStageState: (st) => {
        setStageRemoteState((prev) => ({ ...prev, ...st.config }));
      },
    });
    stageSyncRef.current = client;
    return () => {
      client.close();
      stageSyncRef.current = null;
    };
  }, [projectName]);

  const sendStagePatch = useCallback(
    (patch: Partial<StageConfig>) => {
      setStageRemoteState((prev) => ({ ...prev, ...patch }));
      stageSyncRef.current?.sendCommand({ project: projectName, patch });
    },
    [projectName],
  );

  // Fetch live deck telemetry
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);

    getLiveDeck(projectName)
      .then((data) => {
        if (cancelled) return;
        setPayload(data);
        setSelectedAudioUrl(data.audio_url || '');
        setDuration(data.duration_sec || 0);
        const params = new URLSearchParams(window.location.search);
        const rawT = Number(params.get('t'));
        const initT =
          Number.isFinite(rawT) && rawT > 0
            ? Math.min(data.duration_sec || rawT, rawT)
            : 0;
        setCurrentTime(initT);
        if (initT > 0) {
          if (audioRef.current && audioRef.current.readyState >= 1) {
            audioRef.current.currentTime = initT;
            pendingSeekRef.current = null;
          } else {
            pendingSeekRef.current = initT;
          }
        }
        const st = computeLiveDeckState(initT, data, false);
        deckStateRef.current = st;
        setDeckState(st);
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorMsg(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [projectName]);

  // Attach Web Audio API AnalyserNode on first user playback gesture
  const ensureAudioGraph = useCallback(() => {
    const audioEl = audioRef.current;
    if (!audioEl) return;

    if (!audioCtxRef.current) {
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new Ctx();
      const node = ctx.createAnalyser();
      node.fftSize = 2048;
      node.smoothingTimeConstant = 0.78;

      const src = ctx.createMediaElementSource(audioEl);
      src.connect(node);
      node.connect(ctx.destination);

      audioCtxRef.current = ctx;
      sourceNodeRef.current = src;
      setAnalyser(node);
    }

    if (audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume();
    }
  }, []);

  // Cleanup AudioContext on unmount
  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        void audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
        sourceNodeRef.current = null;
      }
    };
  }, []);

  // Sync audio element volume & mute
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = muted ? 0 : volume;
    }
  }, [volume, muted]);

  // 60fps Choreography + Throttled React UI update (~18Hz) + Real-Time Stage Telemetry (~33Hz)
  useEffect(() => {
    let rafId = 0;
    let lastUiUpdate = 0;
    let lastStagePush = 0;
    let lastTs = performance.now();

    const loop = (now: number) => {
      rafId = window.requestAnimationFrame(loop);
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;

      // Decay manual FX & Sampler pad boosts smoothly
      const boosts = manualBoostsRef.current;
      let hasBoost = false;
      for (const key of Object.keys(boosts) as FxPadKey[]) {
        const nextVal = Math.max(0, (boosts[key] ?? 0) - dt * 1.6);
        if (nextVal > 0.01) {
          boosts[key] = nextVal;
          hasBoost = true;
        } else {
          delete boosts[key];
        }
      }
      const sBoosts = manualSamplerBoostsRef.current;
      for (const key of Object.keys(sBoosts) as SamplerPadKey[]) {
        const nextVal = Math.max(0, (sBoosts[key] ?? 0) - dt * 1.8);
        if (nextVal > 0.01) {
          sBoosts[key] = nextVal;
          hasBoost = true;
        } else {
          delete sBoosts[key];
        }
      }

      const audioEl = audioRef.current;
      const t =
        pendingSeekRef.current !== null
          ? pendingSeekRef.current
          : audioEl
          ? audioEl.currentTime
          : 0;
      const nextState = computeLiveDeckState(t, payloadRef.current, isPlayingRef.current, boosts, sBoosts);
      deckStateRef.current = nextState;

      if (now - lastUiUpdate >= 55 || hasBoost) {
        lastUiUpdate = now;
        setCurrentTime(t);
        setDeckState(nextState);
      }

      // Stream live audio & beat telemetry to backend Stage WebSocket Hub (~33fps)
      if (now - lastStagePush >= 30 && stageSyncRef.current) {
        lastStagePush = now;
        const m = metricsRef.current;
        const primaryDeck =
          nextState.deckA.levelWeight >= nextState.deckB.levelWeight
            ? nextState.deckA
            : nextState.deckB;
        stageSeqRef.current += 1;
        stageSyncRef.current.sendTelemetry({
          type: 'telemetry',
          seq: stageSeqRef.current,
          ts: Date.now(),
          project: projectName,
          isPlaying: isPlayingRef.current,
          bpm: nextState.masterBpm || primaryDeck.track?.bpm || 136,
          beatPhase: nextState.beatPhase,
          beatIndex: nextState.beatIndex,
          barNumber: nextState.barNumber,
          bass: m.bass,
          mid: m.mid,
          high: m.high,
          rms: m.rms,
          kickFlash: m.kickFlash,
          transitionIntensity: nextState.transitionMoodIntensity,
          activeTransition: nextState.activeTransition?.base_transition ?? null,
          activeFxLabels: nextState.activeFxLabels,
          activeTrackTitle: primaryDeck.track?.title ?? '',
          camelot: primaryDeck.track?.camelot ?? null,
          burstSignal: burstSignalRef.current,
          bins: stageFftRef.current,
        });
      }
    };

    rafId = window.requestAnimationFrame(loop);
    return () => window.cancelAnimationFrame(rafId);
  }, [projectName]);

  const togglePlay = useCallback(async () => {
    const audioEl = audioRef.current;
    if (!audioEl || !selectedAudioUrl) return;
    ensureAudioGraph();
    if (audioEl.paused) {
      try {
        await audioEl.play();
        setIsPlaying(true);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : t('live.audioPlayError'));
      }
    } else {
      audioEl.pause();
      setIsPlaying(false);
    }
  }, [ensureAudioGraph, selectedAudioUrl]);

  const seekTo = useCallback((sec: number) => {
    const audioEl = audioRef.current;
    const total = (audioEl && Number.isFinite(audioEl.duration) ? audioEl.duration : 0) || payloadRef.current?.duration_sec || 0;
    const clamped = Math.max(0, Math.min(total || sec, sec));
    if (audioEl && audioEl.readyState >= 1) {
      audioEl.currentTime = clamped;
      pendingSeekRef.current = null;
    } else {
      pendingSeekRef.current = clamped;
    }
    setCurrentTime(clamped);
    const st = computeLiveDeckState(
      clamped,
      payloadRef.current,
      isPlayingRef.current,
      manualBoostsRef.current,
      manualSamplerBoostsRef.current,
    );
    deckStateRef.current = st;
    setDeckState(st);
  }, []);

  const jumpNextTransition = useCallback(() => {
    const pl = payloadRef.current;
    if (!pl || pl.transitions.length === 0) return;
    const t = audioRef.current?.currentTime ?? 0;
    const next = pl.transitions.find((tr) => tr.start_sec > t + 1.5) ?? pl.transitions[0];
    // Land 6s before the transition starts so the user sees the side countdown notification & full FX choreography
    seekTo(Math.max(0, next.start_sec - 6.0));
  }, [seekTo]);

  const jumpTrackDelta = useCallback(
    (delta: number) => {
      const pl = payloadRef.current;
      if (!pl || pl.timeline.length === 0) return;
      const t = audioRef.current?.currentTime ?? 0;
      let curIdx = 0;
      for (let i = 0; i < pl.timeline.length; i++) {
        if (t >= pl.timeline[i].solo_start_sec - 0.5) curIdx = i;
      }
      const targetIdx = Math.max(0, Math.min(pl.timeline.length - 1, curIdx + delta));
      seekTo(pl.timeline[targetIdx].solo_start_sec);
    },
    [seekTo],
  );

  const triggerPad = useCallback((key: FxPadKey) => {
    manualBoostsRef.current[key] = 1.0;
    burstSignalRef.current += 1;
  }, []);

  const triggerSampler = useCallback((key: SamplerPadKey) => {
    manualSamplerBoostsRef.current[key] = 1.0;
    burstSignalRef.current += 1;
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) {
      void containerRef.current?.requestFullscreen?.().catch(() => {});
    } else {
      void document.exitFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Space') {
        e.preventDefault();
        void togglePlay();
      } else if (e.key === 'n' || e.key === 'N') {
        e.preventDefault();
        jumpNextTransition();
      } else if (e.key === 'p' || e.key === 'P') {
        e.preventDefault();
        jumpTrackDelta(-1);
      } else if (e.key === 'v' || e.key === 'V') {
        e.preventDefault();
        setVisMode((prev) => {
          const idx = VIS_MODES.findIndex((m) => m.id === prev);
          return VIS_MODES[(idx + 1) % VIS_MODES.length].id;
        });
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        toggleFullscreen();
      } else if (e.key >= '1' && e.key <= '8') {
        const pad = FX_PAD_DEFS[Number(e.key) - 1];
        if (pad) {
          triggerPad(pad.key);
        }
      } else {
        const upper = e.key.toUpperCase();
        const sPad = SAMPLER_PAD_DEFS.find((p) => p.hotkey === upper);
        if (sPad) {
          triggerSampler(sPad.key);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePlay, jumpNextTransition, jumpTrackDelta, toggleFullscreen, triggerPad, triggerSampler]);

  const totalDuration = duration || payload?.duration_sec || 1;
  const playheadPct = Math.min(100, Math.max(0, (currentTime / totalDuration) * 100));

  const handleScrubClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    seekTo(ratio * totalDuration);
  };

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#06070d] text-zinc-300">
        <div className="flex flex-col items-center gap-3">
          <Disc3 className="h-10 w-10 animate-spin text-cyan-400" />
          <div className="text-sm font-semibold">{t('live.loading', { project: projectName })}</div>
        </div>
      </div>
    );
  }

  if (errorMsg || !payload || !payload.ready) {
    const localizedReason = localizeLiveReason(payload?.reason, lang);
    return (
      <div className="relative flex min-h-screen flex-col items-center justify-center bg-[#06070d] p-6 text-center text-zinc-100">
        <div className="absolute right-4 top-4">
          <LanguageSwitcher />
        </div>
        <div className="max-w-md rounded-3xl border border-zinc-800 bg-zinc-950/90 p-8 shadow-2xl">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-fuchsia-500/15 text-fuchsia-400">
            <Disc3 className="h-7 w-7" />
          </div>
          <h1 className="mt-4 text-xl font-bold">{t('live.notReadyTitle', { project: projectName })}</h1>
          <p className="mt-2 text-sm text-zinc-400">
            {errorMsg || localizedReason || t('live.notReadyDefault')}
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={onBackToStudio}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-4 py-2.5 text-xs font-bold text-zinc-950 hover:brightness-110"
            >
              <ArrowLeft className="h-4 w-4" />
              {t('live.backToMaster')}
            </button>
            <button
              type="button"
              onClick={onBackToProjects}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-4 py-2.5 text-xs font-semibold text-zinc-200 hover:border-zinc-500"
            >
              <FolderOpen className="h-4 w-4" />
              {t('live.projectsList')}
            </button>
          </div>
        </div>
      </div>
    );
  }

  const activeTr = deckState.activeTransition;

  return (
    <div
      ref={containerRef}
      className="relative flex min-h-screen lg:h-screen lg:overflow-hidden flex-col bg-[#06070d] text-zinc-100 select-none"
    >
      {/* Pre-Mix Side Notification & Animated DJ Action Cues */}
      <MixCueNotification deckState={deckState} onTriggerPad={triggerPad} />
      {/* Hidden HTMLAudioElement streaming HTTP Range master WAV */}
      <audio
        ref={audioRef}
        src={selectedAudioUrl}
        crossOrigin="anonymous"
        preload="metadata"
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
          if (pendingSeekRef.current !== null) {
            const target = Math.min(d || pendingSeekRef.current, pendingSeekRef.current);
            e.currentTarget.currentTime = target;
            pendingSeekRef.current = null;
          }
        }}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
      />

      {/* Top Performance Header Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 bg-zinc-950/90 px-4 py-2 backdrop-blur-md">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onBackToProjects}
            title={t('live.projectsTooltip')}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/90 px-2.5 py-1.5 text-[11px] font-semibold text-zinc-300 hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            {t('live.projectsBtn')}
          </button>
          <button
            type="button"
            onClick={onBackToStudio}
            title={t('live.studioTooltip', { project: projectName })}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/90 px-2.5 py-1.5 text-[11px] font-semibold text-zinc-300 hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            {t('live.studioBtn')}
          </button>

          <div className="ml-1 flex items-center gap-2">
            <span className="flex h-2.5 w-2.5 rounded-full bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.9)] animate-pulse" />
            <span className="text-sm font-black tracking-tight text-zinc-100">
              {payload.project_name}
            </span>
            <span className="hidden sm:inline-flex items-center gap-1 rounded-md border border-fuchsia-500/35 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-fuchsia-200">
              <Radio className="h-3 w-3" />
              LIVE AUTO-PILOT
            </span>
            {payload.integrated_lufs !== null && (
              <span className="hidden md:inline font-mono text-[10px] text-zinc-500">
                {payload.integrated_lufs.toFixed(1)} LUFS • {t('live.tracksBadge', { count: payload.timeline.length })}
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Audio source switcher */}
          {payload.audio_sources.length > 1 && (
            <select
              value={selectedAudioUrl}
              onChange={(e) => {
                const wasPlaying = isPlaying;
                const pos = audioRef.current?.currentTime ?? 0;
                setSelectedAudioUrl(e.target.value);
                window.setTimeout(() => {
                  if (audioRef.current) {
                    audioRef.current.currentTime = pos;
                    if (wasPlaying) void audioRef.current.play();
                  }
                }, 80);
              }}
              className="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 focus:border-cyan-500 focus:outline-none"
            >
              {payload.audio_sources.map((src) => (
                <option key={src.filename} value={src.url}>
                  {src.label}
                </option>
              ))}
            </select>
          )}

          {/* Visualizer Mode Switcher */}
          <div className="flex items-center rounded-lg border border-zinc-800 bg-zinc-900/90 p-0.5">
            {VIS_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setVisMode(m.id)}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-bold transition ${
                  visMode === m.id
                    ? 'bg-cyan-500/25 text-cyan-200'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Wand2 className="h-3 w-3" />
                <span className="hidden sm:inline">{m.label}</span>
              </button>
            ))}
          </div>

          {/* Stage LED 3-Screen Projection Launch & Remote Control */}
          <div className="relative flex items-center">
            <div className="inline-flex items-center overflow-hidden rounded-lg border border-cyan-500/45 bg-cyan-500/15">
              <button
                type="button"
                onClick={() => setStageRemoteOpen((v) => !v)}
                title={t('stage.remoteTooltip')}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] font-bold text-cyan-200 transition hover:bg-cyan-500/20"
              >
                <Monitor className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">{t('stage.btnStageLed')}</span>
              </button>
              <a
                href={`/${encodeURIComponent(projectName)}/stage`}
                target="_blank"
                rel="noreferrer"
                title={t('stage.openNewWindowTooltip')}
                className="inline-flex items-center justify-center border-l border-cyan-500/35 px-2 py-1.5 text-cyan-200 transition hover:bg-cyan-500/20"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>

            {stageRemoteOpen && (
              <div className="absolute right-0 top-10 z-50 w-72 rounded-2xl border border-zinc-700 bg-zinc-950/95 p-3 text-xs shadow-2xl backdrop-blur-xl">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-[11px] font-black uppercase tracking-wider text-cyan-300">
                    {t('stage.remoteTitle')}
                  </span>
                  <a
                    href={`/${encodeURIComponent(projectName)}/stage`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[10px] font-bold text-fuchsia-300 hover:underline"
                  >
                    {t('stage.openStageLink')}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </div>

                <div className="grid grid-cols-2 gap-1">
                  {STAGE_STYLE_LIST.map((st) => (
                    <button
                      key={st.id}
                      type="button"
                      onClick={() => sendStagePatch({ style: st.id })}
                      className={`rounded-lg border px-2 py-1 text-left text-[10px] font-bold transition ${
                        stageRemoteState.style === st.id
                          ? 'border-fuchsia-400 bg-fuchsia-500/25 text-fuchsia-100'
                          : 'border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-700'
                      }`}
                    >
                      {t(`stage.style.${st.id}` as never)}
                    </button>
                  ))}
                </div>

                <div className="mt-2.5 flex flex-wrap gap-1">
                  {STAGE_PALETTES.filter((p) => p.id !== 'custom').map((pal) => (
                    <button
                      key={pal.id}
                      type="button"
                      onClick={() => sendStagePatch({ paletteId: pal.id })}
                      title={t(`stage.palette.${pal.id}` as never)}
                      className={`flex items-center gap-0.5 rounded-full border px-1.5 py-1 transition ${
                        stageRemoteState.paletteId === pal.id
                          ? 'border-amber-400 bg-amber-500/20'
                          : 'border-zinc-800 bg-zinc-900 hover:border-zinc-600'
                      }`}
                    >
                      {pal.swatches.map((c, idx) => (
                        <span
                          key={idx}
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: c }}
                        />
                      ))}
                    </button>
                  ))}
                </div>

                <div className="mt-2.5 grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => sendStagePatch({ blackout: !stageRemoteState.blackout })}
                    className={`rounded-lg border px-2 py-1 text-[10px] font-bold ${
                      stageRemoteState.blackout
                        ? 'border-rose-500 bg-rose-500/25 text-rose-200'
                        : 'border-zinc-800 bg-zinc-900 text-zinc-300'
                    }`}
                  >
                    {t('stage.btnBlackout')}
                  </button>
                  <button
                    type="button"
                    onMouseDown={() =>
                      stageSyncRef.current?.sendCommand({ project: projectName, strobe: true })
                    }
                    onMouseUp={() =>
                      stageSyncRef.current?.sendCommand({ project: projectName, strobe: false })
                    }
                    onMouseLeave={() =>
                      stageSyncRef.current?.sendCommand({ project: projectName, strobe: false })
                    }
                    className="inline-flex items-center justify-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-[10px] font-bold text-amber-200 active:bg-amber-400/25"
                  >
                    <Zap className="h-3 w-3" />
                    {t('stage.btnStrobe')}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      sendStagePatch({ showCalibration: !stageRemoteState.showCalibration })
                    }
                    className={`rounded-lg border px-2 py-1 text-[10px] font-bold ${
                      stageRemoteState.showCalibration
                        ? 'border-cyan-400 bg-cyan-500/25 text-cyan-200'
                        : 'border-zinc-800 bg-zinc-900 text-zinc-300'
                    }`}
                  >
                    {t('stage.btnGrid')}
                  </button>
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={toggleFullscreen}
            title={t('live.fullscreenTooltip')}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/90 px-2.5 py-1.5 text-[11px] font-semibold text-zinc-300 hover:border-fuchsia-500/50 hover:text-fuchsia-300"
          >
            {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>

          <LanguageSwitcher />
        </div>
      </header>

      {/* Upper Stage: Full-Width Audio-Reactive Visualizer */}
      <section className="relative h-48 sm:h-56 lg:flex-1 lg:min-h-[215px] w-full overflow-hidden border-b border-zinc-800/80 bg-[#06070d]">
        <AudioVisualizerCanvas
          analyser={analyser}
          mode={visMode}
          isPlaying={isPlaying}
          deckStateRef={deckStateRef}
          metricsRef={metricsRef}
          burstSignalRef={burstSignalRef}
          stageFftRef={stageFftRef}
        />

        {/* Subtle HUD Overlay on Visualizer */}
        <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-start justify-between p-3.5">
          <div className="rounded-xl border border-zinc-800/70 bg-zinc-950/75 px-3 py-1.5 backdrop-blur-md">
            <div className="text-[9px] font-black uppercase tracking-widest text-cyan-400">
              NOW PLAYING
            </div>
            <div className="max-w-xs sm:max-w-md truncate text-xs font-bold text-zinc-100">
              {deckState.deckA.levelWeight >= deckState.deckB.levelWeight
                ? deckState.deckA.track?.title || '—'
                : deckState.deckB.track?.title || '—'}
            </div>
          </div>

          {activeTr && (
            <div className="hidden md:flex flex-col items-center gap-1 absolute left-1/2 top-3.5 -translate-x-1/2">
              <div className="inline-flex items-center gap-1.5 rounded-xl border border-fuchsia-400/70 bg-fuchsia-600/30 px-3 py-1 text-xs font-black tracking-wider text-fuchsia-100 shadow-[0_0_24px_rgba(232,121,249,0.55)] backdrop-blur-md animate-pulse">
                <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                LIVE MIX: {BASE_TRANSITION_LABELS[activeTr.base_transition]}
              </div>
              {deckState.activeFxLabels.length > 0 && (
                <div className="flex flex-wrap justify-center gap-1">
                  {deckState.activeFxLabels.map((lbl) => (
                    <span
                      key={lbl}
                      className="rounded-md border border-cyan-400/50 bg-zinc-950/80 px-2 py-0.5 font-mono text-[10px] font-bold text-cyan-200"
                    >
                      {lbl}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Center Play Prompt Overlay when Paused at 0:00 */}
        {!isPlaying && currentTime < 0.5 && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-zinc-950/35 backdrop-blur-[1px]">
            <button
              type="button"
              onClick={() => void togglePlay()}
              className="group inline-flex items-center gap-3 rounded-2xl border border-cyan-400/60 bg-zinc-950/85 px-6 py-3.5 text-sm font-black tracking-wide text-zinc-100 shadow-[0_0_35px_rgba(34,211,238,0.35)] transition hover:scale-105 hover:border-cyan-300"
            >
              <span className="flex h-10 w-10 items-center justify-center rounded-full bg-gradient-to-br from-cyan-400 to-fuchsia-500 text-zinc-950">
                <Play className="h-5 w-5 fill-current ml-0.5" />
              </span>
              {t('live.startSet')}
            </button>
          </div>
        )}
      </section>

      {/* Main 5-Panel Pro DJ Booth: [ Sampler Bank ] [ Deck A ] [ Mixer Center ] [ Deck B ] [ Pro FX Rack + Live Queue ] */}
      <section className="mx-auto grid w-full max-w-[1920px] flex-1 grid-cols-1 gap-2.5 px-3 py-2.5 lg:grid-cols-[minmax(265px,1fr)_minmax(330px,1.06fr)_minmax(265px,1fr)] xl:grid-cols-[235px_minmax(265px,1fr)_minmax(340px,1.08fr)_minmax(265px,1fr)_250px]">
        <div className="hidden xl:flex flex-col [&>*]:flex-1">
          <SamplerBankWing deckState={deckState} onTriggerSampler={triggerSampler} />
        </div>

        <JogWheelDeck
          deckState={deckState.deckA}
          isPlaying={isPlaying}
          metricsRef={metricsRef}
          onTogglePlay={() => void togglePlay()}
        />

        <DjMixerCenter
          deckState={deckState}
          metricsRef={metricsRef}
          onTriggerPad={triggerPad}
        />

        <JogWheelDeck
          deckState={deckState.deckB}
          isPlaying={isPlaying}
          metricsRef={metricsRef}
          onTogglePlay={() => void togglePlay()}
        />

        <div className="hidden xl:flex flex-col [&>*]:flex-1">
          <ProFxQueueWing
            deckState={deckState}
            timeline={payload.timeline}
            onTriggerPad={triggerPad}
            onJumpToTrack={seekTo}
          />
        </div>
      </section>

      {/* Bottom Transport & Full-Set Transition Timeline Bar */}
      <footer className="border-t border-zinc-800/80 bg-zinc-950/95 px-4 py-2.5">
        <div className="mx-auto flex max-w-[1920px] flex-col gap-2">
          {/* Interactive Timeline with Track Segments & Glowing Transition Zones */}
          <div
            role="slider"
            tabIndex={0}
            aria-label={t('live.timelineAria')}
            aria-valuemin={0}
            aria-valuemax={Math.floor(totalDuration)}
            aria-valuenow={Math.floor(currentTime)}
            onClick={handleScrubClick}
            className="group relative h-6 w-full cursor-pointer overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900/90"
          >
            {/* Track alternating background blocks */}
            {payload.timeline.map((tr) => {
              const leftPct = (tr.entry_sec / totalDuration) * 100;
              const widthPct = Math.max(0.5, ((tr.end_sec - tr.entry_sec) / totalDuration) * 100);
              return (
                <div
                  key={tr.index}
                  title={`#${tr.index + 1} [Deck ${tr.deck}] ${tr.title} (${tr.bpm.toFixed(1)} BPM)`}
                  className={`absolute inset-y-0 overflow-hidden border-r border-zinc-950/70 ${
                    tr.deck === 'A' ? 'bg-cyan-500/15' : 'bg-fuchsia-500/15'
                  }`}
                  style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                >
                  <span className="hidden md:block w-full truncate px-1.5 text-[9px] font-bold leading-6 text-zinc-300/90">
                    {tr.index + 1}. {tr.title}
                  </span>
                </div>
              );
            })}

            {/* Glowing Transition Zones */}
            {payload.transitions.map((tr) => {
              const leftPct = (tr.start_sec / totalDuration) * 100;
              const widthPct = Math.max(0.45, ((tr.end_sec - tr.start_sec) / totalDuration) * 100);
              const swapPct =
                typeof tr.swap_sec === 'number' && Number.isFinite(tr.swap_sec)
                  ? (tr.swap_sec / totalDuration) * 100
                  : null;
              return (
                <React.Fragment key={`tr-${tr.index}`}>
                  <div
                    title={t('live.transitionTooltip', {
                      n: tr.index + 1,
                      label: BASE_TRANSITION_LABELS[tr.base_transition],
                      start: formatTime(tr.start_sec),
                      end: formatTime(tr.end_sec),
                    })}
                    className="absolute inset-y-0 bg-amber-400/45 border-x border-amber-300/80"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                  {swapPct !== null && (
                    <div
                      className="pointer-events-none absolute inset-y-0 w-0.5 bg-amber-200/90"
                      style={{ left: `${swapPct}%` }}
                    />
                  )}
                </React.Fragment>
              );
            })}

            {/* Played fill */}
            <div
              className="pointer-events-none absolute inset-y-0 left-0 bg-white/10"
              style={{ width: `${playheadPct}%` }}
            />

            {/* Playhead needle */}
            <div
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_10px_rgba(255,255,255,0.95)]"
              style={{ left: `${playheadPct}%` }}
            />
          </div>

          {/* Transport Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => jumpTrackDelta(-1)}
                title={t('live.prevTrackTitle')}
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600 hover:text-white"
              >
                <SkipBack className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => void togglePlay()}
                title={t('live.playPauseTitle')}
                className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-fuchsia-500 px-4 text-xs font-black text-zinc-950 shadow-lg shadow-cyan-500/20 hover:brightness-110"
              >
                {isPlaying ? <Pause className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 fill-current" />}
                {isPlaying ? 'PAUSE' : 'PLAY'}
              </button>

              <button
                type="button"
                onClick={() => jumpTrackDelta(1)}
                title={t('live.nextTrackTitle')}
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600 hover:text-white"
              >
                <SkipForward className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={jumpNextTransition}
                disabled={payload.transitions.length === 0}
                title={t('live.nextMixTitle')}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/45 bg-amber-500/15 px-3 py-1.5 text-[11px] font-bold text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-40"
              >
                <FastForward className="h-3.5 w-3.5" />
                {t('live.nextMixBtn')}
              </button>

              <span className="ml-1 font-mono text-xs font-bold text-zinc-300">
                {formatTime(currentTime)} <span className="text-zinc-600">/</span>{' '}
                <span className="text-zinc-500">{formatTime(totalDuration)}</span>
              </span>
            </div>

            <div className="flex items-center gap-3">
              <span className="hidden xl:inline text-[10px] text-zinc-500">
                {t('live.shortcutsPrefix')}{' '}
                <strong className="text-zinc-300">Space</strong> {t('live.scPlay')} •{' '}
                <strong className="text-zinc-300">N</strong> {t('live.scMix')} •{' '}
                <strong className="text-zinc-300">V</strong> {t('live.scVis')} •{' '}
                <strong className="text-zinc-300">1–8</strong> {t('live.scPads')} •{' '}
                <strong className="text-zinc-300">F</strong> {t('live.scFs')}
              </span>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setMuted((m) => !m)}
                  className="text-zinc-400 hover:text-zinc-100"
                  title={muted ? t('live.unmuteTitle') : t('live.muteTitle')}
                >
                  {muted || volume === 0 ? (
                    <VolumeX className="h-4 w-4 text-rose-400" />
                  ) : (
                    <Volume2 className="h-4 w-4 text-cyan-400" />
                  )}
                </button>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={muted ? 0 : volume}
                  onChange={(e) => {
                    setMuted(false);
                    setVolume(Number(e.target.value));
                  }}
                  className="w-24 accent-cyan-400"
                />
              </div>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
};
