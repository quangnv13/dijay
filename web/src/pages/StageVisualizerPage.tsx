import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Maximize2, Radio, Sliders } from 'lucide-react';
import {
  deleteStageLogo,
  getStageConfig,
  saveStageConfig,
  uploadStageLogo,
} from '../api/client';
import { StageControlDrawer } from '../components/stage/StageControlDrawer';
import { useI18n } from '../i18n';
import { STAGE_PALETTES } from '../stage/palettes';
import {
  createStageEngineState,
  renderStageFrame,
  type StageAudioSnapshot,
} from '../stage/renderers';
import { StageSyncClient } from '../stage/sync';
import { StageThreeEngine } from '../stage/threeRenderer';
import {
  DEFAULT_STAGE_CONFIG,
  STAGE_STYLE_LIST,
  isWebGlStageStyle,
  resolveStageAspectRatio,
  type StageConfig,
  type StageLogoPlacement,
  type StageVisualStyle,
} from '../stage/types';

interface Props {
  projectName: string | null;
}

export const StageVisualizerPage: React.FC<Props> = ({ projectName }) => {
  const { t } = useI18n();
  const [config, setConfig] = useState<StageConfig>(DEFAULT_STAGE_CONFIG);
  const [logoUrl, setLogoUrl] = useState<string | null>(null);
  const [logoUploading, setLogoUploading] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [hudVisible, setHudVisible] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [deckOnline, setDeckOnline] = useState(false);
  const [activeProject, setActiveProject] = useState<string | null>(projectName);
  const [micActive, setMicActive] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const webglCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeProjectRef = useRef<string | null>(projectName);
  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({
    w: typeof window !== 'undefined' ? window.innerWidth : 1920,
    h: typeof window !== 'undefined' ? window.innerHeight : 1080,
  });
  const configRef = useRef<StageConfig>(config);
  const logoImgRef = useRef<HTMLImageElement | null>(null);
  const syncRef = useRef<StageSyncClient | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const hideHudTimerRef = useRef<number | null>(null);
  const manualStrobeRef = useRef<boolean>(false);
  const localBurstRef = useRef<number>(0);

  // Mic audio nodes
  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const micFreqBufRef = useRef<Uint8Array<ArrayBuffer>>(new Uint8Array(512));

  // Latest real-time telemetry from LiveDeckPage (via WebSocket / BroadcastChannel)
  const latestTelemetryRef = useRef<{
    receivedAt: number;
    snapshot: StageAudioSnapshot;
  }>({
    receivedAt: 0,
    snapshot: {
      isPlaying: false,
      bpm: 136,
      beatPhase: 0,
      beatIndex: 1,
      barNumber: 0,
      bass: 0.08,
      mid: 0.06,
      high: 0.04,
      rms: 0.06,
      kickFlash: 0,
      transitionIntensity: 0,
      activeTransition: null,
      activeTrackTitle: '',
      camelot: null,
      burstSignal: 0,
      bins: new Uint8Array(64),
    },
  });

  useEffect(() => {
    configRef.current = config;
  }, [config]);

  useEffect(() => {
    activeProjectRef.current = activeProject;
  }, [activeProject]);

  const effectiveProject = projectName || activeProject;

  // Load persisted stage config & logo for current or auto-detected project
  const refreshStageConfig = useCallback(async (targetProj: string | null) => {
    try {
      const res = await getStageConfig(targetProj);
      if (res.config) {
        const validStyles = new Set<string>(STAGE_STYLE_LIST.map((s) => s.id));
        const normalizedStyle: StageVisualStyle = validStyles.has(res.config.style)
          ? res.config.style
          : 'triple_rings';
        setConfig((prev) => ({
          ...DEFAULT_STAGE_CONFIG,
          ...prev,
          ...res.config,
          style: normalizedStyle,
          zones: {
            left: { ...DEFAULT_STAGE_CONFIG.zones.left, ...(res.config.zones?.left ?? {}) },
            center: { ...DEFAULT_STAGE_CONFIG.zones.center, ...(res.config.zones?.center ?? {}) },
            right: { ...DEFAULT_STAGE_CONFIG.zones.right, ...(res.config.zones?.right ?? {}) },
          },
          customColors: {
            ...DEFAULT_STAGE_CONFIG.customColors,
            ...(res.config.customColors ?? {}),
          },
        }));
      }
      setLogoUrl(res.logo_url);
      if (!targetProj && res.active_project) {
        setActiveProject(res.active_project);
      }
    } catch {
      // Keep default config on error
    }
  }, []);

  useEffect(() => {
    void refreshStageConfig(effectiveProject);
  }, [effectiveProject, refreshStageConfig]);

  // Load logo image into HTMLImageElement whenever logoUrl changes
  useEffect(() => {
    if (!logoUrl) {
      logoImgRef.current = null;
      return;
    }
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      logoImgRef.current = img;
    };
    img.onerror = () => {
      logoImgRef.current = null;
    };
    img.src = logoUrl;
  }, [logoUrl]);

  // Debounced config persistence + state sync broadcast
  const persistConfig = useCallback(
    (next: StageConfig) => {
      syncRef.current?.sendStageState({
        project: effectiveProject,
        config: {
          style: next.style,
          paletteId: next.paletteId,
          layoutPreset: next.layoutPreset,
          logoPlacement: next.logoPlacement,
          blackout: next.blackout,
          showCalibration: next.showCalibration,
          syncOffsetMs: next.syncOffsetMs,
        },
      });
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
      }
      saveTimerRef.current = window.setTimeout(() => {
        void saveStageConfig(effectiveProject, next).catch(() => {});
      }, 350);
    },
    [effectiveProject],
  );

  const updateConfig = useCallback(
    (patch: Partial<StageConfig>) => {
      setConfig((prev) => {
        const next = { ...prev, ...patch };
        configRef.current = next;
        persistConfig(next);
        return next;
      });
    },
    [persistConfig],
  );

  // Connect real-time Backend WebSocket + BroadcastChannel
  useEffect(() => {
    const client = new StageSyncClient(projectName, 'stage', {
      onStatusChange: (st) => {
        setWsConnected(st.wsConnected);
        setDeckOnline(st.deckOnline);
        if (!projectName && st.activeProject) {
          setActiveProject(st.activeProject);
        }
      },
      onTelemetry: (frame) => {
        const bins = new Uint8Array(64);
        if (Array.isArray(frame.bins)) {
          for (let i = 0; i < Math.min(64, frame.bins.length); i++) {
            bins[i] = Math.max(0, Math.min(255, Math.round(frame.bins[i] || 0)));
          }
        }
        latestTelemetryRef.current = {
          receivedAt: performance.now(),
          snapshot: {
            isPlaying: frame.isPlaying,
            bpm: frame.bpm || 136,
            beatPhase: frame.beatPhase || 0,
            beatIndex: frame.beatIndex || 1,
            barNumber: frame.barNumber || 0,
            bass: frame.bass || 0,
            mid: frame.mid || 0,
            high: frame.high || 0,
            rms: frame.rms || 0,
            kickFlash: frame.kickFlash || 0,
            transitionIntensity: frame.transitionIntensity || 0,
            activeTransition: frame.activeTransition || null,
            activeTrackTitle: frame.activeTrackTitle || '',
            camelot: frame.camelot || null,
            burstSignal: (frame.burstSignal || 0) + localBurstRef.current,
            preAnalyzed: Boolean(frame.preAnalyzed),
            bins,
          },
        };
      },
      onCommand: (cmd) => {
        const targetProj = projectName || activeProjectRef.current;
        if (cmd.patch) {
          setConfig((prev) => {
            const next = { ...prev, ...cmd.patch };
            configRef.current = next;
            if (saveTimerRef.current !== null) window.clearTimeout(saveTimerRef.current);
            saveTimerRef.current = window.setTimeout(() => {
              void saveStageConfig(targetProj, next).catch(() => {});
            }, 350);
            return next;
          });
        }
        if (typeof cmd.strobe === 'boolean') {
          manualStrobeRef.current = cmd.strobe;
        }
        if (cmd.triggerBurst) {
          localBurstRef.current += 1;
        }
        if (cmd.logoUpdated) {
          void refreshStageConfig(targetProj);
        }
      },
    });

    syncRef.current = client;
    return () => {
      client.close();
      syncRef.current = null;
    };
  }, [projectName, refreshStageConfig]);

  // Manage Microphone / Line-In audio source when selected
  useEffect(() => {
    const cleanupMic = () => {
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((tr) => tr.stop());
        micStreamRef.current = null;
      }
      if (micCtxRef.current) {
        void micCtxRef.current.close().catch(() => {});
        micCtxRef.current = null;
      }
      micAnalyserRef.current = null;
      setMicActive(false);
    };

    if (config.audioSource !== 'mic') {
      cleanupMic();
      setMicError(null);
      return;
    }

    let cancelled = false;
    setMicError(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError('Microphone API unavailable in this browser context.');
      return;
    }

    navigator.mediaDevices
      .getUserMedia({ audio: true, video: false })
      .then((stream) => {
        if (cancelled) {
          stream.getTracks().forEach((tr) => tr.stop());
          return;
        }
        const Ctx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new Ctx();
        const src = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0.28;
        src.connect(analyser);

        micStreamRef.current = stream;
        micCtxRef.current = ctx;
        micAnalyserRef.current = analyser;
        micFreqBufRef.current = new Uint8Array(analyser.frequencyBinCount);
        setMicActive(true);
      })
      .catch((err) => {
        if (!cancelled) {
          setMicError(err instanceof Error ? err.message : 'Mic access denied');
          setMicActive(false);
        }
      });

    return () => {
      cancelled = true;
      cleanupMic();
    };
  }, [config.audioSource]);

  // Auto-hide HUD and cursor after 2.5s of inactivity
  const bumpHud = useCallback(() => {
    setHudVisible(true);
    if (hideHudTimerRef.current !== null) {
      window.clearTimeout(hideHudTimerRef.current);
    }
    hideHudTimerRef.current = window.setTimeout(() => {
      setHudVisible(false);
    }, 2500);
  }, []);

  useEffect(() => {
    bumpHud();
    const onMove = () => bumpHud();
    window.addEventListener('mousemove', onMove);
    window.addEventListener('touchstart', onMove);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('touchstart', onMove);
      if (hideHudTimerRef.current !== null) {
        window.clearTimeout(hideHudTimerRef.current);
      }
    };
  }, [bumpHud]);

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

  // Track outer container size for exact aspect-ratio stage framing
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      setViewportSize({
        w: Math.max(1, Math.floor(rect.width)),
        h: Math.max(1, Math.floor(rect.height)),
      });
    };
    const ro = new ResizeObserver(update);
    ro.observe(el);
    update();
    return () => ro.disconnect();
  }, []);

  // VJ Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        toggleFullscreen();
      } else if (e.key === 'c' || e.key === 'C' || e.key === 'Tab') {
        e.preventDefault();
        setDrawerOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setDrawerOpen(false);
      } else if (e.key === 'h' || e.key === 'H') {
        e.preventDefault();
        setHudVisible((v) => !v);
      } else if (e.key === 'g' || e.key === 'G') {
        e.preventDefault();
        updateConfig({ showCalibration: !configRef.current.showCalibration });
      } else if (e.key === 'b' || e.key === 'B') {
        e.preventDefault();
        updateConfig({ blackout: !configRef.current.blackout });
      } else if (e.key === 'l' || e.key === 'L') {
        e.preventDefault();
        const order: StageLogoPlacement[] = ['center', 'all', 'wings', 'hidden'];
        const curIdx = order.indexOf(configRef.current.logoPlacement);
        updateConfig({ logoPlacement: order[(curIdx + 1) % order.length] });
      } else if (e.key === 's' || e.key === 'S') {
        manualStrobeRef.current = true;
      } else if (e.key === 'q' || e.key === 'Q' || e.key === 'w' || e.key === 'W') {
        e.preventDefault();
        const dir = e.key === 'q' || e.key === 'Q' ? -1 : 1;
        const idx = STAGE_PALETTES.findIndex((p) => p.id === configRef.current.paletteId);
        const nextIdx = (idx + dir + STAGE_PALETTES.length) % STAGE_PALETTES.length;
        updateConfig({ paletteId: STAGE_PALETTES[nextIdx].id });
      } else if (e.key >= '1' && e.key <= '5') {
        const styleDef = STAGE_STYLE_LIST[Number(e.key) - 1];
        if (styleDef) {
          e.preventDefault();
          updateConfig({ style: styleDef.id });
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 's' || e.key === 'S') {
        manualStrobeRef.current = false;
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [toggleFullscreen, updateConfig]);

  // 60fps Main Render Loop (Hybrid 2D Canvas + Three.js WebGL 3D Shaders)
  useEffect(() => {
    const canvas = canvasRef.current;
    const webglCanvas = webglCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let threeEngine: StageThreeEngine | null = null;
    if (webglCanvas) {
      try {
        threeEngine = new StageThreeEngine(webglCanvas);
      } catch {
        threeEngine = null;
      }
    }

    const engineState = createStageEngineState();
    const synthBins = new Uint8Array(64);
    let rafId = 0;
    let lastTs = performance.now();
    let lastAutoCycleBar = -1;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(rect.width * dpr));
      const h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      threeEngine?.resize(rect.width, rect.height);
    };

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    const loop = (now: number) => {
      rafId = window.requestAnimationFrame(loop);
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;

      const cfg = configRef.current;
      let audio: StageAudioSnapshot;

      const telemetryFresh = now - latestTelemetryRef.current.receivedAt < 1800;

      if (cfg.audioSource === 'sync' && telemetryFresh) {
        const snap = latestTelemetryRef.current.snapshot;
        audio = {
          ...snap,
          burstSignal: snap.burstSignal + localBurstRef.current,
        };
      } else if (cfg.audioSource === 'mic' && micAnalyserRef.current) {
        const analyser = micAnalyserRef.current;
        const buf = micFreqBufRef.current;
        analyser.getByteFrequencyData(buf);
        let bSum = 0;
        let mSum = 0;
        let hSum = 0;
        for (let i = 1; i < 8; i++) bSum += buf[i] || 0;
        for (let i = 8; i < 64; i++) mSum += buf[i] || 0;
        for (let i = 64; i < 200; i++) hSum += buf[i] || 0;

        for (let i = 0; i < 64; i++) {
          const srcIdx = Math.min(buf.length - 1, Math.floor(Math.pow(i / 64, 1.4) * 200) + 1);
          synthBins[i] = buf[srcIdx] || 0;
        }
        const bass = bSum / (7 * 255);
        const mid = mSum / (56 * 255);
        const high = hSum / (136 * 255);
        audio = {
          isPlaying: true,
          bpm: cfg.demoBpm,
          beatPhase: ((now / 1000) * (cfg.demoBpm / 60)) % 1,
          beatIndex: (Math.floor((now / 1000) * (cfg.demoBpm / 60)) % 4) + 1,
          barNumber: Math.floor(((now / 1000) * (cfg.demoBpm / 60)) / 4),
          bass,
          mid,
          high,
          rms: Math.min(1, bass * 0.5 + mid * 0.35 + high * 0.15),
          kickFlash: bass > 0.62 ? 0.9 : 0,
          transitionIntensity: 0,
          activeTransition: null,
          activeTrackTitle: 'LIVE AUDIO INPUT',
          camelot: null,
          burstSignal: localBurstRef.current,
          bins: synthBins,
        };
      } else {
        // Demo BPM or Ambient Idle when waiting for Live DJ Deck
        const isDemo = cfg.audioSource === 'demo';
        const bpm = cfg.demoBpm || 136;
        const beatsElapsed = (now / 1000) * (bpm / 60);
        const beatPhase = beatsElapsed % 1;
        const beatIndex = (Math.floor(beatsElapsed) % 4) + 1;
        const barNumber = Math.floor(beatsElapsed / 4);
        const kick = isDemo ? Math.pow(Math.max(0, 1 - beatPhase * 2.7), 2.1) : 0.08 + 0.05 * Math.sin(now * 0.0018);
        const bass = isDemo ? 0.22 + 0.68 * kick : 0.14 + 0.08 * Math.sin(now * 0.0015);
        const mid = isDemo ? 0.25 + 0.3 * Math.abs(Math.sin(beatsElapsed * 1.4)) : 0.12 + 0.06 * Math.cos(now * 0.0021);
        const high = isDemo ? 0.18 + 0.35 * Math.abs(Math.sin(beatsElapsed * 2.8)) : 0.09 + 0.05 * Math.sin(now * 0.0031);

        for (let i = 0; i < 64; i++) {
          const norm = i / 64;
          const wave = Math.sin(i * 0.35 + now * (isDemo ? 0.008 : 0.0025)) * 0.5 + 0.5;
          const val = isDemo
            ? (1 - norm * 0.72) * bass * 235 + wave * mid * 110
            : (1 - norm * 0.6) * 52 + wave * 34;
          synthBins[i] = Math.max(0, Math.min(255, Math.round(val)));
        }

        audio = {
          isPlaying: isDemo,
          bpm,
          beatPhase,
          beatIndex,
          barNumber,
          bass,
          mid,
          high,
          rms: (bass + mid + high) / 3,
          kickFlash: isDemo && beatPhase < 0.09 ? 0.92 : 0,
          transitionIntensity: 0,
          activeTransition: null,
          activeTrackTitle: isDemo ? `DEMO ${bpm} BPM` : '',
          camelot: null,
          burstSignal: localBurstRef.current,
          bins: synthBins,
        };
      }

      // Optional Auto-Cycle style every N bars
      if (
        cfg.autoCycle &&
        audio.isPlaying &&
        audio.barNumber > 0 &&
        audio.barNumber % Math.max(8, cfg.autoCycleBars) === 0 &&
        audio.barNumber !== lastAutoCycleBar
      ) {
        lastAutoCycleBar = audio.barNumber;
        const curIdx = STAGE_STYLE_LIST.findIndex((s) => s.id === cfg.style);
        const nextStyle = STAGE_STYLE_LIST[(curIdx + 1) % STAGE_STYLE_LIST.length].id;
        configRef.current = { ...cfg, style: nextStyle };
        setConfig((prev) => ({ ...prev, style: nextStyle }));
      }

      renderStageFrame(
        ctx,
        canvas.width,
        canvas.height,
        dt,
        configRef.current,
        audio,
        engineState,
        logoImgRef.current,
        manualStrobeRef.current,
      );

      if (threeEngine && isWebGlStageStyle(configRef.current.style)) {
        threeEngine.render(dt, configRef.current, audio, engineState);
      }
    };

    rafId = window.requestAnimationFrame(loop);
    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      threeEngine?.dispose();
    };
  }, []);

  const handleUploadLogo = async (file: File) => {
    setLogoUploading(true);
    try {
      const res = await uploadStageLogo(effectiveProject, file);
      setLogoUrl(res.logo_url);
      if (configRef.current.logoPlacement === 'hidden') {
        updateConfig({ logoPlacement: 'center' });
      }
      syncRef.current?.sendCommand({ project: effectiveProject, logoUpdated: true });
    } catch {
      // ignore
    } finally {
      setLogoUploading(false);
    }
  };

  const handleDeleteLogo = async () => {
    try {
      await deleteStageLogo(effectiveProject);
      setLogoUrl(null);
      logoImgRef.current = null;
      syncRef.current?.sendCommand({ project: effectiveProject, logoUpdated: true });
    } catch {
      // ignore
    }
  };

  const showFloatingBar = hudVisible || drawerOpen;

  // Compute exact letterboxed / LED-aligned stage output box for chosen aspect ratio
  const targetAspect = resolveStageAspectRatio(config);
  let stageBoxW = viewportSize.w;
  let stageBoxH = viewportSize.h;
  if (targetAspect !== null) {
    const containerAspect = viewportSize.w / Math.max(1, viewportSize.h);
    if (containerAspect > targetAspect) {
      stageBoxH = viewportSize.h;
      stageBoxW = Math.round(viewportSize.h * targetAspect);
    } else {
      stageBoxW = viewportSize.w;
      stageBoxH = Math.round(viewportSize.w / targetAspect);
    }
  }
  const alignItemsClass =
    config.stageAlignY === 'top'
      ? 'items-start'
      : config.stageAlignY === 'bottom'
      ? 'items-end'
      : 'items-center';

  return (
    <div
      ref={containerRef}
      onDoubleClick={toggleFullscreen}
      className={`relative flex h-screen w-screen justify-center ${alignItemsClass} overflow-hidden bg-black select-none ${
        showFloatingBar ? 'cursor-default' : 'cursor-none'
      }`}
    >
      {/* Aspect-Ratio Controlled LED Output Viewport */}
      <div
        className={`relative overflow-hidden bg-black ${
          targetAspect !== null && showFloatingBar ? 'ring-1 ring-zinc-700/80' : ''
        }`}
        style={{
          width: `${stageBoxW}px`,
          height: `${stageBoxH}px`,
        }}
      >
        <canvas
          ref={webglCanvasRef}
          className={`absolute inset-0 block h-full w-full ${
            isWebGlStageStyle(config.style) ? 'opacity-100' : 'opacity-0 pointer-events-none'
          }`}
        />
        <canvas ref={canvasRef} className="relative z-10 block h-full w-full" />
      </div>

      {/* Auto-hiding Minimal Floating Bar (disappears completely after 2.5s idle) */}
      <div
        className={`fixed bottom-4 inset-x-4 z-30 flex flex-wrap items-center justify-between gap-2 transition-opacity duration-300 ${
          showFloatingBar ? 'opacity-100' : 'pointer-events-none opacity-0'
        }`}
      >
        {/* 1-Click Quick Visual Style Bar */}
        <div className="flex flex-wrap items-center gap-1 rounded-full border border-zinc-800/90 bg-zinc-950/85 p-1 backdrop-blur-md">
          {STAGE_STYLE_LIST.map((st) => {
            const active = config.style === st.id;
            return (
              <button
                key={st.id}
                type="button"
                onClick={() => updateConfig({ style: st.id })}
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-bold transition ${
                  active
                    ? 'bg-fuchsia-500/30 text-fuchsia-100 ring-1 ring-fuchsia-400/70'
                    : 'text-zinc-400 hover:bg-zinc-800/80 hover:text-zinc-100'
                }`}
              >
                <span className="font-mono text-[9px] opacity-70">{st.hotkey}</span>
                <span>{t(`stage.style.${st.id}` as never)}</span>
              </button>
            );
          })}
        </div>

        {/* Right Controls: Sync Badge, Fullscreen, Stage Setup Drawer */}
        <div className="flex items-center gap-2">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-zinc-800/90 bg-zinc-950/85 px-3 py-1.5 text-[11px] font-bold text-zinc-200 backdrop-blur-md">
            <Radio
              className={`h-3.5 w-3.5 ${
                deckOnline ? 'text-emerald-400 animate-pulse' : wsConnected ? 'text-cyan-400' : 'text-amber-400'
              }`}
            />
            <span>
              {deckOnline
                ? activeProject || 'LIVE SYNC'
                : config.audioSource === 'mic'
                ? 'MIC IN'
                : config.audioSource === 'demo'
                ? `DEMO ${config.demoBpm}`
                : t('stage.waitingShort')}
            </span>
          </div>

          <button
            type="button"
            onClick={toggleFullscreen}
            title="Fullscreen (F)"
            className="inline-flex items-center justify-center rounded-full border border-zinc-700/80 bg-zinc-950/85 p-2 text-zinc-200 backdrop-blur-md hover:border-fuchsia-400 hover:text-fuchsia-300"
          >
            <Maximize2 className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={() => setDrawerOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/60 bg-zinc-950/90 px-3.5 py-2 text-xs font-bold text-cyan-200 shadow-lg shadow-cyan-500/15 backdrop-blur-md hover:bg-cyan-500/20"
          >
            <Sliders className="h-3.5 w-3.5" />
            {t('stage.openControls')}
          </button>
        </div>
      </div>

      {/* Collapsible VJ Control Drawer */}
      <StageControlDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        config={config}
        onUpdateConfig={updateConfig}
        logoUrl={logoUrl}
        logoUploading={logoUploading}
        onUploadLogo={(f) => void handleUploadLogo(f)}
        onDeleteLogo={() => void handleDeleteLogo()}
        wsConnected={wsConnected}
        deckOnline={deckOnline}
        activeProject={effectiveProject}
        micActive={micActive}
        micError={micError}
        isFullscreen={isFullscreen}
        onToggleFullscreen={toggleFullscreen}
        onTriggerBurst={() => {
          localBurstRef.current += 1;
        }}
        onStrobeChange={(active) => {
          manualStrobeRef.current = active;
        }}
      />
    </div>
  );
};
