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
  Sliders,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  Wand2,
  Zap,
} from 'lucide-react';
import { fetchStageEnvelope, getLiveDeck, getStageConfig } from '../api/client';
import {
  AudioVisualizerCanvas,
  type AudioMetrics,
  type StageLookaheadVisual,
  type VisualizerMode,
} from '../components/live/AudioVisualizerCanvas';
import { DjMixerCenter, type MixerKnobKey } from '../components/live/DjMixerCenter';
import { JogWheelDeck, type DeckPlatterControl } from '../components/live/JogWheelDeck';
import { MixCueNotification } from '../components/live/MixCueNotification';
import { ProFxQueueWing } from '../components/live/ProFxQueueWing';
import { SamplerBankWing } from '../components/live/SamplerBankWing';
import { LanguageSwitcher, useI18n } from '../i18n';
import { localizeLiveReason } from '../i18n/translations';
import {
  BASE_TRANSITION_LABELS,
  EXTENDED_FX_DEFS,
  FX_PAD_DEFS,
  SAMPLER_PAD_DEFS,
  computeLiveDeckState,
  type ExtendedFxKey,
  type FxPadKey,
  type LiveDeckState,
  type SamplerPadKey,
} from '../live/choreography';
import { LiveAudioPerformanceEngine, type LiveCrossfaderMode } from '../live/liveAudioEngine';
import { buildLookaheadBins, type StageAudioEnvelope } from '../stage/envelope';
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
  { id: 'eq', label: 'Pro EQ' },
  { id: 'spectrum', label: 'CDJ Spectrum' },
  { id: 'nebula', label: 'Club Nebula' },
  { id: 'vortex', label: 'Cyber Vortex' },
];

const VISUAL_ONLY_IDLE_SYNC_MS = 5000;

function computeCrossfaderCutAmount(manualVal: number, autoVal: number): number {
  const denom = Math.max(0.75, 1 + Math.abs(autoVal));
  return Math.max(0, Math.min(1, Math.abs(manualVal - autoVal) / denom));
}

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
  const [visMode, setVisMode] = useState<VisualizerMode>('eq');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [liveJamEnabled, setLiveJamEnabled] = useState(false);
  const [liveFilter, setLiveFilter] = useState(0); // -1 (LPF) .. 0 .. +1 (HPF)
  const [liveLowKill, setLiveLowKill] = useState(false);
  const [liveSamplerVol, setLiveSamplerVol] = useState(0.85);
  const [manualKnobs, setManualKnobs] = useState<Record<MixerKnobKey, number>>({
    hi: 0,
    mid: 0,
    low: 0,
    filter: 0,
  });
  const [heldKnobMap, setHeldKnobMap] = useState<Record<MixerKnobKey, boolean>>({
    hi: false,
    mid: false,
    low: false,
    filter: false,
  });
  const [manualCrossfader, setManualCrossfader] = useState<number | null>(null);
  const [crossfaderMode, setCrossfaderMode] = useState<LiveCrossfaderMode>('cut');
  const [crossfaderPunched, setCrossfaderPunched] = useState(false);
  const [stageRemoteOpen, setStageRemoteOpen] = useState(false);
  const [stageEnvelopeReady, setStageEnvelopeReady] = useState(false);
  const [stageRemoteState, setStageRemoteState] = useState<Partial<StageConfig>>({
    style: 'triple_rings',
    paletteId: 'cyber_neon',
    blackout: false,
    showCalibration: false,
    syncOffsetMs: 35,
  });

  const containerRef = useRef<HTMLDivElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaElementAudioSourceNode | null>(null);
  const liveEngineRef = useRef<LiveAudioPerformanceEngine | null>(null);
  const liveJamEnabledRef = useRef<boolean>(false);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const stageFftRef = useRef<number[]>(new Array<number>(64).fill(0));
  const lookaheadBinsRef = useRef<number[]>(new Array<number>(64).fill(0));
  const stageEnvelopeRef = useRef<StageAudioEnvelope | null>(null);
  const stageSyncOffsetMsRef = useRef<number>(35);
  const lastEnvKickFrameRef = useRef<number>(-1);
  const envKickSeqRef = useRef<number>(0);
  const lookaheadVisualRef = useRef<StageLookaheadVisual | null>(null);
  const stageSyncRef = useRef<StageSyncClient | null>(null);
  const stageSeqRef = useRef<number>(0);

  const payloadRef = useRef<LiveDeckPayload | null>(null);
  const isPlayingRef = useRef<boolean>(false);
  const pendingSeekRef = useRef<number | null>(null);
  const manualBoostsRef = useRef<Partial<Record<FxPadKey, number>>>({});
  const manualSamplerBoostsRef = useRef<Partial<Record<SamplerPadKey, number>>>({});
  const manualExtendedFxBoostsRef = useRef<Partial<Record<ExtendedFxKey, number>>>({});
  const heldFxPadsRef = useRef<Set<FxPadKey>>(new Set());
  const heldSamplerPadsRef = useRef<Set<SamplerPadKey>>(new Set());
  const heldExtendedFxRef = useRef<Set<ExtendedFxKey>>(new Set());
  const manualKnobsRef = useRef<Record<MixerKnobKey, number>>({
    hi: 0,
    mid: 0,
    low: 0,
    filter: 0,
  });
  const heldKnobKeysRef = useRef<Set<MixerKnobKey>>(new Set());
  const arrowHeldRef = useRef<{ up: boolean; down: boolean }>({ up: false, down: false });
  const manualCrossfaderRef = useRef<number | null>(null);
  const crossfaderModeRef = useRef<LiveCrossfaderMode>('cut');
  const crossfaderPunchHeldRef = useRef<boolean>(false);
  const crossfaderArrowHeldRef = useRef<{ left: boolean; right: boolean }>({
    left: false,
    right: false,
  });
  const lastActiveTrackIndexRef = useRef<number | null>(null);
  const lastActiveTransitionIndexRef = useRef<number | null>(null);
  const lastManualInteractionTsRef = useRef<number>(0);
  const pointerDownRef = useRef<boolean>(false);
  const burstSignalRef = useRef<number>(0);

  const deckAControlRef = useRef<DeckPlatterControl>({ spinDir: 0, stopped: false });
  const deckBControlRef = useRef<DeckPlatterControl>({ spinDir: 0, stopped: false });
  const [deckAControl, setDeckAControl] = useState<DeckPlatterControl>({ spinDir: 0, stopped: false });
  const [deckBControl, setDeckBControl] = useState<DeckPlatterControl>({ spinDir: 0, stopped: false });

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
        if (typeof st.config.syncOffsetMs === 'number') {
          stageSyncOffsetMsRef.current = st.config.syncOffsetMs;
        }
      },
      onCommand: (cmd) => {
        if (cmd.patch && typeof cmd.patch.syncOffsetMs === 'number') {
          stageSyncOffsetMsRef.current = cmd.patch.syncOffsetMs;
          setStageRemoteState((prev) => ({ ...prev, syncOffsetMs: cmd.patch?.syncOffsetMs }));
        }
      },
    });
    stageSyncRef.current = client;
    return () => {
      client.close();
      stageSyncRef.current = null;
    };
  }, [projectName]);

  // Load pre-analyzed zero-phase 60fps audio envelope + saved syncOffsetMs for zero-lag Stage LED sync
  useEffect(() => {
    let cancelled = false;
    stageEnvelopeRef.current = null;
    lastEnvKickFrameRef.current = -1;
    setStageEnvelopeReady(false);

    getStageConfig(projectName)
      .then((res) => {
        if (cancelled) return;
        const offset =
          typeof res.config?.syncOffsetMs === 'number' ? res.config.syncOffsetMs : 35;
        stageSyncOffsetMsRef.current = offset;
        setStageRemoteState((prev) => ({ ...prev, syncOffsetMs: offset }));
      })
      .catch(() => {});

    fetchStageEnvelope(projectName)
      .then((env) => {
        if (cancelled || !env) return;
        stageEnvelopeRef.current = env;
        setStageEnvelopeReady(true);
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [projectName]);

  const sendStagePatch = useCallback(
    (patch: Partial<StageConfig>) => {
      if (typeof patch.syncOffsetMs === 'number') {
        stageSyncOffsetMsRef.current = patch.syncOffsetMs;
      }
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

  // Attach Web Audio API AnalyserNode + LiveAudioPerformanceEngine on first user gesture
  const ensureAudioGraph = useCallback(() => {
    const audioEl = audioRef.current;
    if (!audioEl) return;

    if (!audioCtxRef.current) {
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new Ctx();
      const node = ctx.createAnalyser();
      node.fftSize = 1024;
      node.smoothingTimeConstant = 0.28;

      const src = ctx.createMediaElementSource(audioEl);
      const engine = new LiveAudioPerformanceEngine(ctx, src, node);
      engine.setEnabled(liveJamEnabledRef.current);
      node.connect(ctx.destination);

      audioCtxRef.current = ctx;
      sourceNodeRef.current = src;
      liveEngineRef.current = engine;
      setAnalyser(node);
    }

    if (audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume();
    }
  }, []);

  // Cleanup AudioContext & Live Engine on unmount
  useEffect(() => {
    return () => {
      liveEngineRef.current?.dispose();
      liveEngineRef.current = null;
      if (audioCtxRef.current) {
        void audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
        sourceNodeRef.current = null;
      }
    };
  }, []);

  const markManualInteraction = useCallback(() => {
    lastManualInteractionTsRef.current = performance.now();
  }, []);

  const syncVisualOverridesToChoreography = useCallback(() => {
    const k = manualKnobsRef.current;
    const hasKnobs =
      Math.abs(k.hi) > 1e-4 ||
      Math.abs(k.mid) > 1e-4 ||
      Math.abs(k.low) > 1e-4 ||
      Math.abs(k.filter) > 1e-4;
    if (hasKnobs) {
      manualKnobsRef.current = { hi: 0, mid: 0, low: 0, filter: 0 };
      setManualKnobs({ hi: 0, mid: 0, low: 0, filter: 0 });
      setLiveFilter(0);
    }
    if (
      manualCrossfaderRef.current !== null ||
      crossfaderPunchHeldRef.current ||
      crossfaderArrowHeldRef.current.left ||
      crossfaderArrowHeldRef.current.right
    ) {
      manualCrossfaderRef.current = null;
      crossfaderPunchHeldRef.current = false;
      crossfaderArrowHeldRef.current = { left: false, right: false };
      setManualCrossfader(null);
      setCrossfaderPunched(false);
      liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
    }
    if (deckAControlRef.current.stopped || deckAControlRef.current.spinDir !== 0) {
      deckAControlRef.current = { spinDir: 0, stopped: false };
      setDeckAControl({ spinDir: 0, stopped: false });
    }
    if (deckBControlRef.current.stopped || deckBControlRef.current.spinDir !== 0) {
      deckBControlRef.current = { spinDir: 0, stopped: false };
      setDeckBControl({ spinDir: 0, stopped: false });
    }
  }, []);

  const applyKnobValue = useCallback(
    (knob: MixerKnobKey, rawVal: number) => {
      markManualInteraction();
      const clamped = Math.max(-1, Math.min(1, rawVal));
      manualKnobsRef.current[knob] = clamped;
      setManualKnobs({ ...manualKnobsRef.current });
      if (knob === 'filter') {
        setLiveFilter(clamped);
      }
      if (!liveJamEnabledRef.current) {
        return;
      }
      if (Math.abs(clamped) > 0.01) {
        ensureAudioGraph();
      }
      if (knob === 'filter') {
        liveEngineRef.current?.setMasterFilter(clamped);
      } else {
        liveEngineRef.current?.setEqBand(knob, clamped);
      }
    },
    [ensureAudioGraph, markManualInteraction],
  );

  const resetKnob = useCallback(
    (knob: MixerKnobKey) => {
      applyKnobValue(knob, 0);
    },
    [applyKnobValue],
  );

  const resetAllKnobs = useCallback(() => {
    manualKnobsRef.current = { hi: 0, mid: 0, low: 0, filter: 0 };
    setManualKnobs({ hi: 0, mid: 0, low: 0, filter: 0 });
    setLiveFilter(0);
    liveEngineRef.current?.setEqBand('hi', 0);
    liveEngineRef.current?.setEqBand('mid', 0);
    liveEngineRef.current?.setEqBand('low', 0);
    liveEngineRef.current?.setMasterFilter(0);
  }, []);

  const syncCrossfaderAudio = useCallback((manualVal: number | null, autoVal: number) => {
    if (manualVal === null || !liveJamEnabledRef.current) {
      liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
      return;
    }
    const cut = computeCrossfaderCutAmount(manualVal, autoVal);
    liveEngineRef.current?.setCrossfaderPerformance(cut, crossfaderModeRef.current);
  }, []);

  const resetCrossfaderToAuto = useCallback(() => {
    const hadManual =
      manualCrossfaderRef.current !== null ||
      crossfaderPunchHeldRef.current ||
      crossfaderArrowHeldRef.current.left ||
      crossfaderArrowHeldRef.current.right;
    manualCrossfaderRef.current = null;
    crossfaderPunchHeldRef.current = false;
    crossfaderArrowHeldRef.current = { left: false, right: false };
    if (hadManual) {
      setManualCrossfader(null);
      setCrossfaderPunched(false);
    }
    liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
  }, []);

  const applyCrossfaderValue = useCallback(
    (rawVal: number) => {
      markManualInteraction();
      const clamped = Math.max(-1, Math.min(1, rawVal));
      manualCrossfaderRef.current = clamped;
      setManualCrossfader(clamped);
      if (liveJamEnabledRef.current) {
        ensureAudioGraph();
        syncCrossfaderAudio(clamped, deckStateRef.current.crossfader);
      } else {
        liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
      }
    },
    [ensureAudioGraph, markManualInteraction, syncCrossfaderAudio],
  );

  const handleCrossfaderModeChange = useCallback(
    (mode: LiveCrossfaderMode) => {
      markManualInteraction();
      crossfaderModeRef.current = mode;
      setCrossfaderMode(mode);
      if (liveJamEnabledRef.current && manualCrossfaderRef.current !== null) {
        ensureAudioGraph();
        syncCrossfaderAudio(manualCrossfaderRef.current, deckStateRef.current.crossfader);
      }
    },
    [ensureAudioGraph, markManualInteraction, syncCrossfaderAudio],
  );

  const toggleLiveJam = useCallback(() => {
    ensureAudioGraph();
    setLiveJamEnabled((prev) => {
      const next = !prev;
      liveJamEnabledRef.current = next;
      // Always pull crossfader, knobs & platters back to choreography state on toggle so stale visual-only drags never surprise-affect audio
      syncVisualOverridesToChoreography();
      resetAllKnobs();
      setLiveLowKill(false);
      liveEngineRef.current?.setEnabled(next);
      return next;
    });
  }, [ensureAudioGraph, syncVisualOverridesToChoreography, resetAllKnobs]);

  const handleLiveFilterChange = useCallback(
    (val: number) => {
      applyKnobValue('filter', val);
    },
    [applyKnobValue],
  );

  const handleToggleLowKill = useCallback(() => {
    if (!liveJamEnabledRef.current) return;
    ensureAudioGraph();
    setLiveLowKill((prev) => {
      const next = !prev;
      liveEngineRef.current?.setLowKill(next);
      return next;
    });
  }, [ensureAudioGraph]);

  const handleSamplerVolChange = useCallback((val: number) => {
    setLiveSamplerVol(val);
    liveEngineRef.current?.setSamplerVolume(val);
  }, []);

  const handleStopLiveFx = useCallback(() => {
    liveEngineRef.current?.stopAllSamples();
    liveEngineRef.current?.resetAllFx();
    manualKnobsRef.current = { hi: 0, mid: 0, low: 0, filter: 0 };
    setManualKnobs({ hi: 0, mid: 0, low: 0, filter: 0 });
    setLiveFilter(0);
    setLiveLowKill(false);
    resetCrossfaderToAuto();
  }, [resetCrossfaderToAuto]);

  // Sync audio element volume & mute
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.volume = muted ? 0 : volume;
    }
  }, [volume, muted]);

  // 60fps Choreography + Throttled React UI update (~18Hz) + Background-Tab-Proof Stage Telemetry (60fps)
  useEffect(() => {
    let rafId = 0;
    let lastUiUpdate = 0;
    let lastStagePush = 0;
    let lastTs = performance.now();

    const publishStageTelemetry = (now: number, t: number, nextState: LiveDeckState) => {
      if (!stageSyncRef.current) return;
      const audioEl = audioRef.current;
      const playing = isPlayingRef.current || Boolean(audioEl && !audioEl.paused && !audioEl.ended);
      const env = stageEnvelopeRef.current;
      const useLookahead = Boolean(env && playing && !liveJamEnabledRef.current);
      let sendBass: number;
      let sendMid: number;
      let sendHigh: number;
      let sendKick: number;
      let sendBins: number[];

      if (useLookahead && env) {
        const sample = env.sampleAt(t, stageSyncOffsetMsRef.current);
        const isNewKick =
          sample.kick && sample.kickFrameIndex !== lastEnvKickFrameRef.current;
        if (isNewKick) {
          lastEnvKickFrameRef.current = sample.kickFrameIndex;
          envKickSeqRef.current += 1;
        } else if (!sample.kick) {
          lastEnvKickFrameRef.current = -1;
        }
        sendBass = sample.bass;
        sendMid = sample.mid;
        sendHigh = sample.high;
        sendKick = isNewKick ? 1.0 : 0.0;
        sendBins = buildLookaheadBins(sample, stageFftRef.current, t, lookaheadBinsRef.current);

        // Share exact same Lookahead Envelope with LiveDeckPage's own AudioVisualizerCanvas
        lookaheadVisualRef.current = {
          active: true,
          bass: sendBass,
          mid: sendMid,
          high: sendHigh,
          kickSeq: envKickSeqRef.current,
          bins: sendBins,
        };
      } else {
        const m = metricsRef.current;
        sendBass = m.rawBass ?? m.bass;
        sendMid = m.rawMid ?? m.mid;
        sendHigh = m.rawHigh ?? m.high;
        sendKick = m.instantKick ?? m.kickFlash;
        sendBins = stageFftRef.current;
        if (lookaheadVisualRef.current) {
          lookaheadVisualRef.current.active = false;
        }
      }

      if (now - lastStagePush >= 14 || sendKick > 0.5) {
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
          isPlaying: playing,
          bpm: nextState.masterBpm || primaryDeck.track?.bpm || 136,
          beatPhase: nextState.beatPhase,
          beatIndex: nextState.beatIndex,
          barNumber: nextState.barNumber,
          bass: sendBass,
          mid: sendMid,
          high: sendHigh,
          rms: useLookahead ? Math.min(1, sendBass * 0.5 + sendMid * 0.35 + sendHigh * 0.15) : m.rms,
          kickFlash: sendKick,
          transitionIntensity: nextState.transitionMoodIntensity,
          activeTransition: nextState.activeTransition?.base_transition ?? null,
          activeFxLabels: nextState.activeFxLabels,
          activeTrackTitle: primaryDeck.track?.title ?? '',
          camelot: primaryDeck.track?.camelot ?? null,
          burstSignal: burstSignalRef.current,
          preAnalyzed: useLookahead,
          bins: sendBins,
        });
      }
    };

    const loop = (now: number) => {
      rafId = window.requestAnimationFrame(loop);
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;

      // Decay manual FX & Sampler pad boosts smoothly (held pads stay lit at 1.0)
      const boosts = manualBoostsRef.current;
      let hasBoost = false;
      for (const heldKey of heldFxPadsRef.current) {
        boosts[heldKey] = 1.0;
        hasBoost = true;
      }
      for (const key of Object.keys(boosts) as FxPadKey[]) {
        if (heldFxPadsRef.current.has(key)) continue;
        const nextVal = Math.max(0, (boosts[key] ?? 0) - dt * 2.2);
        if (nextVal > 0.01) {
          boosts[key] = nextVal;
          hasBoost = true;
        } else {
          delete boosts[key];
        }
      }
      const sBoosts = manualSamplerBoostsRef.current;
      for (const heldKey of heldSamplerPadsRef.current) {
        sBoosts[heldKey] = 1.0;
        hasBoost = true;
      }
      for (const key of Object.keys(sBoosts) as SamplerPadKey[]) {
        if (heldSamplerPadsRef.current.has(key)) continue;
        const nextVal = Math.max(0, (sBoosts[key] ?? 0) - dt * 2.4);
        if (nextVal > 0.01) {
          sBoosts[key] = nextVal;
          hasBoost = true;
        } else {
          delete sBoosts[key];
        }
      }
      const extBoosts = manualExtendedFxBoostsRef.current;
      for (const heldKey of heldExtendedFxRef.current) {
        extBoosts[heldKey] = 1.0;
        hasBoost = true;
      }
      for (const key of Object.keys(extBoosts) as ExtendedFxKey[]) {
        if (heldExtendedFxRef.current.has(key)) continue;
        const nextVal = Math.max(0, (extBoosts[key] ?? 0) - dt * 2.2);
        if (nextVal > 0.01) {
          extBoosts[key] = nextVal;
          hasBoost = true;
        } else {
          delete extBoosts[key];
        }
      }

      // Smooth 60fps rotary knob turning while holding knob hotkey + ArrowUp/ArrowDown
      const arrowDir = (arrowHeldRef.current.up ? 1 : 0) - (arrowHeldRef.current.down ? 1 : 0);
      if (heldKnobKeysRef.current.size > 0 && arrowDir !== 0) {
        const KNOB_TURN_SPEED = 1.6; // units per second (-1..+1 in ~1.25s)
        const delta = arrowDir * dt * KNOB_TURN_SPEED;
        let knobChanged = false;
        for (const knob of heldKnobKeysRef.current) {
          const prevVal = manualKnobsRef.current[knob];
          const nextVal = Math.max(-1, Math.min(1, prevVal + delta));
          if (Math.abs(nextVal - prevVal) > 1e-5) {
            manualKnobsRef.current[knob] = nextVal;
            knobChanged = true;
            if (knob === 'filter') {
              setLiveFilter(nextVal);
              if (liveJamEnabledRef.current) {
                liveEngineRef.current?.setMasterFilter(nextVal);
              }
            } else if (liveJamEnabledRef.current) {
              liveEngineRef.current?.setEqBand(knob, nextVal);
            }
          }
        }
        if (knobChanged) {
          setManualKnobs({ ...manualKnobsRef.current });
        }
      }

      // Smooth 60fps crossfader sliding while holding ArrowLeft / ArrowRight
      const xfArrowDir =
        (crossfaderArrowHeldRef.current.right ? 1 : 0) -
        (crossfaderArrowHeldRef.current.left ? 1 : 0);
      if (xfArrowDir !== 0) {
        const XF_SLIDE_SPEED = 2.4; // -1..+1 in ~0.83s
        const baseVal =
          manualCrossfaderRef.current !== null
            ? manualCrossfaderRef.current
            : deckStateRef.current.crossfader;
        const nextXf = Math.max(-1, Math.min(1, baseVal + xfArrowDir * dt * XF_SLIDE_SPEED));
        if (manualCrossfaderRef.current === null || Math.abs(nextXf - manualCrossfaderRef.current) > 1e-4) {
          manualCrossfaderRef.current = nextXf;
          setManualCrossfader(nextXf);
        }
      }

      const audioEl = audioRef.current;
      const t =
        pendingSeekRef.current !== null
          ? pendingSeekRef.current
          : audioEl
          ? audioEl.currentTime
          : 0;
      const playing = isPlayingRef.current || Boolean(audioEl && !audioEl.paused && !audioEl.ended);
      const nextState = computeLiveDeckState(
        t,
        payloadRef.current,
        playing,
        boosts,
        sBoosts,
        extBoosts,
      );
      deckStateRef.current = nextState;

      // Track & transition change detection + visual-only auto-sync when Múa Live is OFF
      const trackChanged =
        lastActiveTrackIndexRef.current !== null &&
        lastActiveTrackIndexRef.current !== nextState.activeTrackIndex;
      const currTrIdx = nextState.activeTransition ? nextState.activeTransition.index : null;
      const transitionChanged =
        lastActiveTransitionIndexRef.current !== currTrIdx &&
        (lastActiveTransitionIndexRef.current !== null || currTrIdx !== null);

      if (trackChanged) {
        if (manualCrossfaderRef.current !== null || crossfaderPunchHeldRef.current) {
          manualCrossfaderRef.current = null;
          crossfaderPunchHeldRef.current = false;
          crossfaderArrowHeldRef.current = { left: false, right: false };
          setManualCrossfader(null);
          setCrossfaderPunched(false);
          liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
        }
      }

      if (!liveJamEnabledRef.current) {
        const isUserInteracting =
          pointerDownRef.current ||
          heldFxPadsRef.current.size > 0 ||
          heldSamplerPadsRef.current.size > 0 ||
          heldExtendedFxRef.current.size > 0 ||
          heldKnobKeysRef.current.size > 0 ||
          arrowHeldRef.current.up ||
          arrowHeldRef.current.down ||
          crossfaderPunchHeldRef.current ||
          crossfaderArrowHeldRef.current.left ||
          crossfaderArrowHeldRef.current.right ||
          deckAControlRef.current.spinDir !== 0 ||
          deckBControlRef.current.spinDir !== 0;

        if (isUserInteracting) {
          lastManualInteractionTsRef.current = now;
        }

        const k = manualKnobsRef.current;
        const hasVisualOverrides =
          Math.abs(k.hi) > 1e-4 ||
          Math.abs(k.mid) > 1e-4 ||
          Math.abs(k.low) > 1e-4 ||
          Math.abs(k.filter) > 1e-4 ||
          manualCrossfaderRef.current !== null ||
          deckAControlRef.current.stopped ||
          deckBControlRef.current.stopped;

        if (hasVisualOverrides && !isUserInteracting) {
          const idleTimedOut =
            lastManualInteractionTsRef.current > 0 &&
            now - lastManualInteractionTsRef.current >= VISUAL_ONLY_IDLE_SYNC_MS;
          if (trackChanged || transitionChanged || idleTimedOut) {
            syncVisualOverridesToChoreography();
          }
        }
      }

      lastActiveTrackIndexRef.current = nextState.activeTrackIndex;
      lastActiveTransitionIndexRef.current = currTrIdx;

      // Keep Live Crossfader DSP synced (strictly only when DJ Live is ON)
      if (manualCrossfaderRef.current !== null) {
        if (liveJamEnabledRef.current) {
          const cut = computeCrossfaderCutAmount(manualCrossfaderRef.current, nextState.crossfader);
          liveEngineRef.current?.setCrossfaderPerformance(cut, crossfaderModeRef.current);
        } else {
          liveEngineRef.current?.setCrossfaderPerformance(0, crossfaderModeRef.current);
        }
      }

      if (now - lastUiUpdate >= 55 || hasBoost) {
        lastUiUpdate = now;
        setCurrentTime(t);
        setDeckState(nextState);
      }

      publishStageTelemetry(now, t, nextState);
    };

    // Background-tab-safe 60fps worker heartbeat: keeps Stage LED streaming at 60fps
    // even when the LiveDeck tab is in the background or minimized (where browsers pause rAF).
    let bgWorker: Worker | null = null;
    let bgWorkerUrl: string | null = null;
    let bgInterval: number | null = null;

    const onBackgroundTick = () => {
      const now = performance.now();
      if (now - lastStagePush < 24) return; // rAF is actively running in foreground
      const audioEl = audioRef.current;
      const t =
        pendingSeekRef.current !== null
          ? pendingSeekRef.current
          : audioEl
          ? audioEl.currentTime
          : 0;
      const playing = isPlayingRef.current || Boolean(audioEl && !audioEl.paused && !audioEl.ended);
      const nextState = computeLiveDeckState(
        t,
        payloadRef.current,
        playing,
        manualBoostsRef.current,
        manualSamplerBoostsRef.current,
        manualExtendedFxBoostsRef.current,
      );
      deckStateRef.current = nextState;
      publishStageTelemetry(now, t, nextState);
    };

    try {
      const workerCode = 'setInterval(() => postMessage(1), 16);';
      const blob = new Blob([workerCode], { type: 'application/javascript' });
      bgWorkerUrl = URL.createObjectURL(blob);
      bgWorker = new Worker(bgWorkerUrl);
      bgWorker.onmessage = onBackgroundTick;
    } catch {
      bgInterval = window.setInterval(onBackgroundTick, 33);
    }

    rafId = window.requestAnimationFrame(loop);
    return () => {
      window.cancelAnimationFrame(rafId);
      if (bgWorker) {
        bgWorker.terminate();
      }
      if (bgWorkerUrl) {
        URL.revokeObjectURL(bgWorkerUrl);
      }
      if (bgInterval !== null) {
        window.clearInterval(bgInterval);
      }
    };
  }, [projectName, syncVisualOverridesToChoreography]);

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
      manualExtendedFxBoostsRef.current,
    );
    deckStateRef.current = st;
    lastActiveTrackIndexRef.current = st.activeTrackIndex;
    lastActiveTransitionIndexRef.current = st.activeTransition ? st.activeTransition.index : null;
    if (!liveJamEnabledRef.current) {
      syncVisualOverridesToChoreography();
    } else {
      resetCrossfaderToAuto();
    }
    setDeckState(st);
  }, [resetCrossfaderToAuto, syncVisualOverridesToChoreography]);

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

  const pressPad = useCallback(
    (key: FxPadKey) => {
      markManualInteraction();
      if (heldFxPadsRef.current.has(key)) return;
      heldFxPadsRef.current.add(key);
      manualBoostsRef.current[key] = 1.0;
      burstSignalRef.current += 1;
      if (liveJamEnabledRef.current) {
        ensureAudioGraph();
        liveEngineRef.current?.startFxPad(key, deckStateRef.current.masterBpm || 136);
      }
    },
    [ensureAudioGraph, markManualInteraction],
  );

  const releasePad = useCallback(
    (key: FxPadKey) => {
      markManualInteraction();
      heldFxPadsRef.current.delete(key);
      liveEngineRef.current?.releaseFxPad(key);
    },
    [markManualInteraction],
  );

  const pressSampler = useCallback(
    (key: SamplerPadKey) => {
      markManualInteraction();
      if (heldSamplerPadsRef.current.has(key)) return;
      heldSamplerPadsRef.current.add(key);
      manualSamplerBoostsRef.current[key] = 1.0;
      burstSignalRef.current += 1;
      if (liveJamEnabledRef.current) {
        ensureAudioGraph();
        liveEngineRef.current?.startSamplerPad(key);
      }
    },
    [ensureAudioGraph, markManualInteraction],
  );

  const releaseSampler = useCallback(
    (key: SamplerPadKey) => {
      markManualInteraction();
      heldSamplerPadsRef.current.delete(key);
      liveEngineRef.current?.releaseSamplerPad(key);
    },
    [markManualInteraction],
  );

  const pressExtFx = useCallback(
    (key: ExtendedFxKey) => {
      markManualInteraction();
      if (heldExtendedFxRef.current.has(key)) return;
      const def = EXTENDED_FX_DEFS.find((d) => d.key === key);
      heldExtendedFxRef.current.add(key);
      manualExtendedFxBoostsRef.current[key] = 1.0;
      burstSignalRef.current += 1;
      if (def && liveJamEnabledRef.current) {
        ensureAudioGraph();
        liveEngineRef.current?.startFxPad(def.padKey, deckStateRef.current.masterBpm || 136);
      }
    },
    [ensureAudioGraph, markManualInteraction],
  );

  const releaseExtFx = useCallback(
    (key: ExtendedFxKey) => {
      markManualInteraction();
      if (!heldExtendedFxRef.current.has(key)) return;
      const def = EXTENDED_FX_DEFS.find((d) => d.key === key);
      heldExtendedFxRef.current.delete(key);
      if (def) {
        const stillHeldForParent =
          heldFxPadsRef.current.has(def.padKey) ||
          Array.from(heldExtendedFxRef.current).some((other) => {
            const otherDef = EXTENDED_FX_DEFS.find((d) => d.key === other);
            return otherDef?.padKey === def.padKey;
          });
        if (!stillHeldForParent) {
          liveEngineRef.current?.releaseFxPad(def.padKey);
        }
      }
    },
    [markManualInteraction],
  );

  const setDeckSpin = useCallback(
    (deck: 'A' | 'B', dir: -1 | 0 | 1) => {
      markManualInteraction();
      const ctrlRef = deck === 'A' ? deckAControlRef : deckBControlRef;
      const setter = deck === 'A' ? setDeckAControl : setDeckBControl;
      if (ctrlRef.current.spinDir !== dir) {
        const nextCtrl = { ...ctrlRef.current, spinDir: dir };
        ctrlRef.current = nextCtrl;
        setter(nextCtrl);
      }
      if (dir !== 0) {
        burstSignalRef.current += 1;
        if (dir === -1 && liveJamEnabledRef.current) {
          ensureAudioGraph();
          liveEngineRef.current?.startFxPad('brake_spin', deckStateRef.current.masterBpm || 136);
        }
      } else if (liveJamEnabledRef.current && !heldFxPadsRef.current.has('brake_spin')) {
        liveEngineRef.current?.releaseFxPad('brake_spin');
      }
    },
    [ensureAudioGraph, markManualInteraction],
  );

  const toggleDeckStop = useCallback(
    (deck: 'A' | 'B') => {
      markManualInteraction();
      const ctrlRef = deck === 'A' ? deckAControlRef : deckBControlRef;
      const setter = deck === 'A' ? setDeckAControl : setDeckBControl;
      const nextCtrl = { ...ctrlRef.current, stopped: !ctrlRef.current.stopped };
      ctrlRef.current = nextCtrl;
      setter(nextCtrl);
      burstSignalRef.current += 1;
    },
    [markManualInteraction],
  );

  const releaseAllHeld = useCallback(() => {
    for (const k of Array.from(heldFxPadsRef.current)) {
      releasePad(k);
    }
    for (const k of Array.from(heldSamplerPadsRef.current)) {
      releaseSampler(k);
    }
    for (const k of Array.from(heldExtendedFxRef.current)) {
      releaseExtFx(k);
    }
    if (heldKnobKeysRef.current.size > 0) {
      heldKnobKeysRef.current.clear();
      setHeldKnobMap({ hi: false, mid: false, low: false, filter: false });
    }
    arrowHeldRef.current = { up: false, down: false };
    crossfaderArrowHeldRef.current = { left: false, right: false };
    if (crossfaderPunchHeldRef.current) {
      resetCrossfaderToAuto();
    }
    if (deckAControlRef.current.spinDir !== 0) {
      deckAControlRef.current = { ...deckAControlRef.current, spinDir: 0 };
      setDeckAControl(deckAControlRef.current);
    }
    if (deckBControlRef.current.spinDir !== 0) {
      deckBControlRef.current = { ...deckBControlRef.current, spinDir: 0 };
      setDeckBControl(deckBControlRef.current);
    }
  }, [releasePad, releaseSampler, releaseExtFx, resetCrossfaderToAuto]);

  // One-shot trigger for MixCueNotification quick-tap badge
  const triggerPadOneShot = useCallback(
    (key: FxPadKey) => {
      manualBoostsRef.current[key] = 1.0;
      burstSignalRef.current += 1;
    },
    [],
  );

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

  // Keyboard & global pointer-up shortcuts (Momentary press-and-hold for 1–8 FX pads and Q–I Sampler pads)
  useEffect(() => {
    const resolveFxPadFromEvent = (e: KeyboardEvent) => {
      if (e.code.startsWith('Digit') && e.code.length === 6) {
        const idx = Number(e.code.charAt(5)) - 1;
        if (idx >= 0 && idx < FX_PAD_DEFS.length) return FX_PAD_DEFS[idx];
      }
      if (e.key >= '1' && e.key <= '8') {
        return FX_PAD_DEFS[Number(e.key) - 1] ?? null;
      }
      return null;
    };

    const resolveSamplerPadFromEvent = (e: KeyboardEvent) => {
      if (e.code.startsWith('Key') && e.code.length === 4) {
        const ch = e.code.charAt(3).toUpperCase();
        const found = SAMPLER_PAD_DEFS.find((p) => p.hotkey === ch);
        if (found) return found;
      }
      const upper = e.key.toUpperCase();
      return SAMPLER_PAD_DEFS.find((p) => p.hotkey === upper) ?? null;
    };

    const resolveExtFxFromEvent = (e: KeyboardEvent) => {
      if (e.code.startsWith('Key') && e.code.length === 4) {
        const ch = e.code.charAt(3).toUpperCase();
        const found = EXTENDED_FX_DEFS.find((p) => p.hotkey === ch);
        if (found) return found;
      }
      const upper = e.key.toUpperCase();
      return EXTENDED_FX_DEFS.find((p) => p.hotkey === upper) ?? null;
    };

    const resolveDeckActionFromEvent = (
      e: KeyboardEvent,
    ): { deck: 'A' | 'B'; action: 'backspin' | 'stop' | 'fwd' } | null => {
      switch (e.code) {
        case 'KeyZ':
          return { deck: 'A', action: 'backspin' };
        case 'KeyX':
          return { deck: 'A', action: 'stop' };
        case 'KeyC':
          return { deck: 'A', action: 'fwd' };
        case 'Comma':
          return { deck: 'B', action: 'backspin' };
        case 'Period':
          return { deck: 'B', action: 'stop' };
        case 'Slash':
          return { deck: 'B', action: 'fwd' };
        default:
          break;
      }
      const lower = e.key.toLowerCase();
      if (lower === 'z') return { deck: 'A', action: 'backspin' };
      if (lower === 'x') return { deck: 'A', action: 'stop' };
      if (lower === 'c') return { deck: 'A', action: 'fwd' };
      if (e.key === ',') return { deck: 'B', action: 'backspin' };
      if (e.key === '.') return { deck: 'B', action: 'stop' };
      if (e.key === '/') return { deck: 'B', action: 'fwd' };
      return null;
    };

    const resolveKnobFromEvent = (e: KeyboardEvent): MixerKnobKey | null => {
      if (e.code === 'Digit9' || e.key === '9') return 'hi';
      if (e.code === 'Digit0' || e.key === '0') return 'mid';
      if (e.code === 'Minus' || e.key === '-') return 'low';
      if (e.code === 'Equal' || e.key === '=') return 'filter';
      return null;
    };

    const syncHeldKnobState = () => {
      setHeldKnobMap({
        hi: heldKnobKeysRef.current.has('hi'),
        mid: heldKnobKeysRef.current.has('mid'),
        low: heldKnobKeysRef.current.has('low'),
        filter: heldKnobKeysRef.current.has('filter'),
      });
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      // Hold knob hotkey (9=HI, 0=MID, -=LOW, ==FILTER) + hold ArrowUp/ArrowDown to turn smoothly
      const knobKey = resolveKnobFromEvent(e);
      if (knobKey) {
        e.preventDefault();
        if (!heldKnobKeysRef.current.has(knobKey)) {
          heldKnobKeysRef.current.add(knobKey);
          syncHeldKnobState();
          if (liveJamEnabledRef.current) {
            ensureAudioGraph();
          }
        }
        return;
      }

      if (e.code === 'ArrowUp' || e.key === 'ArrowUp') {
        if (heldKnobKeysRef.current.size > 0) {
          e.preventDefault();
          arrowHeldRef.current.up = true;
          if (!e.repeat) {
            for (const k of heldKnobKeysRef.current) {
              applyKnobValue(k, manualKnobsRef.current[k] + 0.035);
            }
          }
          return;
        }
      } else if (e.code === 'ArrowDown' || e.key === 'ArrowDown') {
        if (heldKnobKeysRef.current.size > 0) {
          e.preventDefault();
          arrowHeldRef.current.down = true;
          if (!e.repeat) {
            for (const k of heldKnobKeysRef.current) {
              applyKnobValue(k, manualKnobsRef.current[k] - 0.035);
            }
          }
          return;
        }
      } else if (e.code === 'ArrowLeft' || e.key === 'ArrowLeft') {
        e.preventDefault();
        crossfaderArrowHeldRef.current.left = true;
        if (!e.repeat) {
          const base =
            manualCrossfaderRef.current !== null
              ? manualCrossfaderRef.current
              : deckStateRef.current.crossfader;
          applyCrossfaderValue(base - 0.12);
        }
        return;
      } else if (e.code === 'ArrowRight' || e.key === 'ArrowRight') {
        e.preventDefault();
        crossfaderArrowHeldRef.current.right = true;
        if (!e.repeat) {
          const base =
            manualCrossfaderRef.current !== null
              ? manualCrossfaderRef.current
              : deckStateRef.current.crossfader;
          applyCrossfaderValue(base + 0.12);
        }
        return;
      } else if (e.code === 'KeyB' || e.key === 'b' || e.key === 'B') {
        e.preventDefault();
        if (!e.repeat && !crossfaderPunchHeldRef.current) {
          crossfaderPunchHeldRef.current = true;
          setCrossfaderPunched(true);
          const autoVal = deckStateRef.current.crossfader;
          const punchTarget = autoVal <= 0 ? 1 : -1;
          applyCrossfaderValue(punchTarget);
        }
        return;
      } else if (
        (e.code === 'Backspace' || e.code === 'Delete' || e.key === 'Backspace') &&
        heldKnobKeysRef.current.size > 0
      ) {
        e.preventDefault();
        for (const k of heldKnobKeysRef.current) {
          resetKnob(k);
        }
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        if (!e.repeat) void togglePlay();
      } else if (e.code === 'KeyM' || e.key === 'm' || e.key === 'M') {
        e.preventDefault();
        if (!e.repeat) toggleLiveJam();
      } else if (e.code === 'KeyN' || e.key === 'n' || e.key === 'N') {
        e.preventDefault();
        if (!e.repeat) jumpNextTransition();
      } else if (e.code === 'KeyP' || e.key === 'p' || e.key === 'P') {
        e.preventDefault();
        if (!e.repeat) jumpTrackDelta(-1);
      } else if (e.code === 'KeyV' || e.key === 'v' || e.key === 'V') {
        e.preventDefault();
        if (!e.repeat) {
          setVisMode((prev) => {
            const idx = VIS_MODES.findIndex((m) => m.id === prev);
            return VIS_MODES[(idx + 1) % VIS_MODES.length].id;
          });
        }
      } else if (e.code === 'KeyF' || e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        if (!e.repeat) toggleFullscreen();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        releaseAllHeld();
        deckAControlRef.current = { spinDir: 0, stopped: false };
        deckBControlRef.current = { spinDir: 0, stopped: false };
        setDeckAControl({ spinDir: 0, stopped: false });
        setDeckBControl({ spinDir: 0, stopped: false });
        resetAllKnobs();
        resetCrossfaderToAuto();
        if (liveJamEnabledRef.current) {
          handleStopLiveFx();
        }
      } else {
        if (e.repeat) return;
        const deckAction = resolveDeckActionFromEvent(e);
        if (deckAction) {
          e.preventDefault();
          if (deckAction.action === 'stop') {
            toggleDeckStop(deckAction.deck);
          } else {
            setDeckSpin(deckAction.deck, deckAction.action === 'backspin' ? -1 : 1);
          }
          return;
        }
        const fxPad = resolveFxPadFromEvent(e);
        if (fxPad) {
          pressPad(fxPad.key);
          return;
        }
        const sPad = resolveSamplerPadFromEvent(e);
        if (sPad) {
          pressSampler(sPad.key);
          return;
        }
        const extFx = resolveExtFxFromEvent(e);
        if (extFx) {
          pressExtFx(extFx.key);
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      const knobKey = resolveKnobFromEvent(e);
      if (knobKey) {
        if (heldKnobKeysRef.current.delete(knobKey)) {
          syncHeldKnobState();
        }
        return;
      }
      if (e.code === 'ArrowUp' || e.key === 'ArrowUp') {
        arrowHeldRef.current.up = false;
        return;
      }
      if (e.code === 'ArrowDown' || e.key === 'ArrowDown') {
        arrowHeldRef.current.down = false;
        return;
      }
      if (e.code === 'ArrowLeft' || e.key === 'ArrowLeft') {
        crossfaderArrowHeldRef.current.left = false;
        return;
      }
      if (e.code === 'ArrowRight' || e.key === 'ArrowRight') {
        crossfaderArrowHeldRef.current.right = false;
        return;
      }
      if (e.code === 'KeyB' || e.key === 'b' || e.key === 'B') {
        if (crossfaderPunchHeldRef.current) {
          resetCrossfaderToAuto();
        }
        return;
      }
      const deckAction = resolveDeckActionFromEvent(e);
      if (deckAction && deckAction.action !== 'stop') {
        setDeckSpin(deckAction.deck, 0);
        return;
      }
      const fxPad = resolveFxPadFromEvent(e);
      if (fxPad) {
        releasePad(fxPad.key);
        return;
      }
      const sPad = resolveSamplerPadFromEvent(e);
      if (sPad) {
        releaseSampler(sPad.key);
        return;
      }
      const extFx = resolveExtFxFromEvent(e);
      if (extFx) {
        releaseExtFx(extFx.key);
      }
    };

    const onGlobalPointerDown = () => {
      pointerDownRef.current = true;
    };

    const onGlobalRelease = () => {
      if (pointerDownRef.current) {
        pointerDownRef.current = false;
        markManualInteraction();
      }
      if (
        heldFxPadsRef.current.size > 0 ||
        heldSamplerPadsRef.current.size > 0 ||
        heldExtendedFxRef.current.size > 0 ||
        heldKnobKeysRef.current.size > 0 ||
        arrowHeldRef.current.up ||
        arrowHeldRef.current.down ||
        crossfaderPunchHeldRef.current ||
        crossfaderArrowHeldRef.current.left ||
        crossfaderArrowHeldRef.current.right
      ) {
        releaseAllHeld();
      } else {
        if (deckAControlRef.current.spinDir !== 0) {
          deckAControlRef.current = { ...deckAControlRef.current, spinDir: 0 };
          setDeckAControl(deckAControlRef.current);
        }
        if (deckBControlRef.current.spinDir !== 0) {
          deckBControlRef.current = { ...deckBControlRef.current, spinDir: 0 };
          setDeckBControl(deckBControlRef.current);
        }
      }
    };

    const onVisChange = () => {
      if (document.hidden) onGlobalRelease();
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('pointerdown', onGlobalPointerDown);
    window.addEventListener('pointerup', onGlobalRelease);
    window.addEventListener('pointercancel', onGlobalRelease);
    window.addEventListener('mouseup', onGlobalRelease);
    window.addEventListener('blur', onGlobalRelease);
    document.addEventListener('visibilitychange', onVisChange);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('pointerdown', onGlobalPointerDown);
      window.removeEventListener('pointerup', onGlobalRelease);
      window.removeEventListener('pointercancel', onGlobalRelease);
      window.removeEventListener('mouseup', onGlobalRelease);
      window.removeEventListener('blur', onGlobalRelease);
      document.removeEventListener('visibilitychange', onVisChange);
    };
  }, [
    togglePlay,
    toggleLiveJam,
    jumpNextTransition,
    jumpTrackDelta,
    toggleFullscreen,
    handleStopLiveFx,
    pressPad,
    releasePad,
    pressSampler,
    releaseSampler,
    pressExtFx,
    releaseExtFx,
    setDeckSpin,
    toggleDeckStop,
    releaseAllHeld,
    ensureAudioGraph,
    applyKnobValue,
    resetKnob,
    resetAllKnobs,
    applyCrossfaderValue,
    resetCrossfaderToAuto,
    markManualInteraction,
  ]);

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
      <MixCueNotification deckState={deckState} onTriggerPad={triggerPadOneShot} />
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
      <header className="shrink-0 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-950/90 px-3.5 py-1.5 backdrop-blur-md">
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

            {/* Live Performance / Múa Live ON-OFF Toggle Switch */}
            <button
              type="button"
              role="switch"
              aria-checked={liveJamEnabled}
              onClick={toggleLiveJam}
              title={t('live.liveJamTooltip')}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[10px] font-black tracking-wider transition ${
                liveJamEnabled
                  ? 'border-emerald-400/80 bg-emerald-500/20 text-emerald-200 shadow-[0_0_16px_rgba(52,211,153,0.45)]'
                  : 'border-zinc-700 bg-zinc-900/90 text-zinc-400 hover:border-emerald-500/50 hover:text-zinc-200'
              }`}
            >
              <Sliders className="h-3 w-3" />
              <span>{liveJamEnabled ? t('live.liveJamOn') : t('live.liveJamOff')}</span>
              <span className="rounded border border-current/30 bg-black/25 px-1 font-mono text-[8px] font-bold opacity-80">
                M
              </span>
              <span
                className={`relative inline-flex h-3.5 w-6 items-center rounded-full transition-colors ${
                  liveJamEnabled ? 'bg-emerald-400' : 'bg-zinc-700'
                }`}
              >
                <span
                  className={`inline-block h-2.5 w-2.5 transform rounded-full bg-zinc-950 transition-transform ${
                    liveJamEnabled ? 'translate-x-3' : 'translate-x-0.5'
                  }`}
                />
              </span>
            </button>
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

                {/* Lookahead Sync Offset Slider */}
                <div className="mt-2.5 rounded-xl border border-zinc-800/90 bg-zinc-900/70 px-2.5 py-2">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-bold text-zinc-300">
                      {t('stage.syncOffsetLabel')}
                    </span>
                    <span className="font-mono font-bold text-cyan-300">
                      {(stageRemoteState.syncOffsetMs ?? 35) >= 0
                        ? `+${stageRemoteState.syncOffsetMs ?? 35}`
                        : stageRemoteState.syncOffsetMs ?? 35}{' '}
                      ms
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-150}
                    max={150}
                    step={5}
                    value={stageRemoteState.syncOffsetMs ?? 35}
                    onChange={(e) =>
                      sendStagePatch({ syncOffsetMs: Number(e.target.value) })
                    }
                    className="mt-1 w-full accent-cyan-400"
                  />
                  {stageEnvelopeReady && (
                    <div className="mt-0.5 text-[9px] font-semibold text-emerald-400">
                      ● {t('stage.lookaheadReady')}
                    </div>
                  )}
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
      <section className="relative h-32 sm:h-40 lg:flex-[0.5] lg:min-h-[92px] lg:max-h-[24vh] w-full overflow-hidden border-b border-zinc-800/80 bg-[#06070d]">
        <AudioVisualizerCanvas
          analyser={analyser}
          mode={visMode}
          isPlaying={isPlaying}
          deckStateRef={deckStateRef}
          metricsRef={metricsRef}
          burstSignalRef={burstSignalRef}
          stageFftRef={stageFftRef}
          lookaheadRef={lookaheadVisualRef}
        />

        {/* Live Transition HUD Badge on Visualizer */}
        {activeTr && (
          <div className="pointer-events-none absolute left-1/2 top-3.5 z-20 hidden -translate-x-1/2 flex-col items-center gap-1 md:flex">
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
      <section className="mx-auto grid min-h-0 w-full max-w-[1920px] flex-1 grid-cols-1 gap-2 overflow-y-auto px-3 py-2 lg:overflow-hidden lg:grid-cols-[minmax(250px,1fr)_minmax(320px,1.06fr)_minmax(250px,1fr)] xl:grid-cols-[230px_minmax(250px,1fr)_minmax(335px,1.08fr)_minmax(250px,1fr)_245px]">
        <div className="hidden xl:flex min-h-0 flex-col [&>*]:min-h-0 [&>*]:flex-1">
          <SamplerBankWing
            deckState={deckState}
            liveJamEnabled={liveJamEnabled}
            onPressSampler={pressSampler}
            onReleaseSampler={releaseSampler}
          />
        </div>

        <JogWheelDeck
          deckState={deckState.deckA}
          isPlaying={isPlaying}
          metricsRef={metricsRef}
          onTogglePlay={() => void togglePlay()}
          platterControl={deckAControl}
          hotkeys={{ backspin: 'Z', stop: 'X', spinFwd: 'C' }}
          onSpinStart={(dir) => setDeckSpin('A', dir)}
          onSpinEnd={() => setDeckSpin('A', 0)}
          onToggleStop={() => toggleDeckStop('A')}
        />

        <DjMixerCenter
          deckState={deckState}
          metricsRef={metricsRef}
          onPressPad={pressPad}
          onReleasePad={releasePad}
          manualKnobs={manualKnobs}
          heldKnobs={heldKnobMap}
          onKnobChange={applyKnobValue}
          onKnobReset={resetKnob}
          liveJamEnabled={liveJamEnabled}
          manualCrossfader={manualCrossfader}
          crossfaderMode={crossfaderMode}
          crossfaderPunched={crossfaderPunched}
          onCrossfaderChange={applyCrossfaderValue}
          onCrossfaderReset={resetCrossfaderToAuto}
          onCrossfaderModeChange={handleCrossfaderModeChange}
        />

        <JogWheelDeck
          deckState={deckState.deckB}
          isPlaying={isPlaying}
          metricsRef={metricsRef}
          onTogglePlay={() => void togglePlay()}
          platterControl={deckBControl}
          hotkeys={{ backspin: ',', stop: '.', spinFwd: '/' }}
          onSpinStart={(dir) => setDeckSpin('B', dir)}
          onSpinEnd={() => setDeckSpin('B', 0)}
          onToggleStop={() => toggleDeckStop('B')}
        />

        <div className="hidden xl:flex min-h-0 flex-col [&>*]:min-h-0 [&>*]:flex-1">
          <ProFxQueueWing
            deckState={deckState}
            timeline={payload.timeline}
            onPressPad={pressPad}
            onReleasePad={releasePad}
            onPressExtFx={pressExtFx}
            onReleaseExtFx={releaseExtFx}
            onJumpToTrack={seekTo}
          />
        </div>
      </section>

      {/* Bottom Transport & Full-Set Transition Timeline Bar (Always Pinned Visible) */}
      <footer className="shrink-0 border-t border-zinc-800/80 bg-zinc-950/95 px-4 py-2">
        <div className="mx-auto flex max-w-[1920px] flex-col gap-1.5">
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

            <div className="flex flex-wrap items-center gap-2.5">
              {liveJamEnabled ? (
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1">
                  <label className="flex items-center gap-1.5 text-[10px] font-bold text-emerald-200">
                    <span className="font-mono">{t('live.liveJamFilter')}</span>
                    <input
                      type="range"
                      min={-1}
                      max={1}
                      step={0.02}
                      value={liveFilter}
                      onChange={(e) => handleLiveFilterChange(Number(e.target.value))}
                      onDoubleClick={() => handleLiveFilterChange(0)}
                      title="LPF ← 0 → HPF (Double-click = 0)"
                      className="w-20 accent-amber-400"
                    />
                  </label>

                  <button
                    type="button"
                    onClick={handleToggleLowKill}
                    className={`rounded-md border px-2 py-0.5 text-[10px] font-black tracking-wider transition ${
                      liveLowKill
                        ? 'border-rose-400 bg-rose-500/30 text-rose-100 shadow-[0_0_10px_rgba(251,113,133,0.6)]'
                        : 'border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-rose-400/60'
                    }`}
                  >
                    {t('live.liveJamLowKill')}
                  </button>

                  <label className="hidden sm:flex items-center gap-1 text-[10px] font-bold text-cyan-200">
                    <span className="font-mono">{t('live.liveJamSamplerVol')}</span>
                    <input
                      type="range"
                      min={0}
                      max={1.4}
                      step={0.05}
                      value={liveSamplerVol}
                      onChange={(e) => handleSamplerVolChange(Number(e.target.value))}
                      className="w-16 accent-emerald-400"
                    />
                  </label>

                  <button
                    type="button"
                    onClick={handleStopLiveFx}
                    className="inline-flex items-center gap-1 rounded-md border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 text-[10px] font-black text-amber-200 hover:bg-amber-500/35"
                  >
                    <Square className="h-2.5 w-2.5 fill-current" />
                    {t('live.liveJamStopFx')}
                  </button>
                </div>
              ) : (
                <span className="hidden xl:inline text-[10px] text-zinc-500">
                  {t('live.shortcutsPrefix')}{' '}
                  <strong className="text-zinc-300">Space</strong> {t('live.scPlay')} •{' '}
                  <strong className="text-zinc-300">M</strong> {t('live.scLiveJam')} •{' '}
                  <strong className="text-zinc-300">Z/X/C</strong> {t('live.scDeckA')} •{' '}
                  <strong className="text-zinc-300">, / . / /</strong> {t('live.scDeckB')} •{' '}
                  <strong className="text-zinc-300">1–8</strong> {t('live.scPads')} •{' '}
                  <strong className="text-zinc-300">9/0/-/=</strong> {t('live.scKnobs')} •{' '}
                  <strong className="text-zinc-300">A–L</strong> {t('live.scExtFx')} •{' '}
                  <strong className="text-zinc-300">N</strong> {t('live.scMix')} •{' '}
                  <strong className="text-zinc-300">F</strong> {t('live.scFs')}
                </span>
              )}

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
