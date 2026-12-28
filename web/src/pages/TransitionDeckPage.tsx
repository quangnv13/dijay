import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  BarChart3,
  CheckCircle2,
  GripVertical,
  Layers,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Save,
  Scissors,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  Wand2,
} from 'lucide-react';
import {
  deleteSample,
  generateMixPlan,
  getMixPlan,
  getR3Report,
  listPreviews,
  listSamples,
  patchTransition,
  renderPreviewJob,
  reorderMixPlan,
  updateMixPlanSamplerEvents,
  uploadSampleWav,
} from '../api/client';
import { watchJobWs } from '../api/ws';
import { CamelotPill } from '../components/CamelotPill';
import { QcPlotModal } from '../components/QcPlotModal';
import { WaveformTransitionPlayer } from '../components/WaveformTransitionPlayer';
import { useI18n } from '../i18n';
import type { TranslationKey } from '../i18n/translations';
import type {
  AgentActivityState,
  BaseTransitionType,
  CrossfaderCurve,
  CrossfaderSpeed,
  FxOverlaySpec,
  FxOverlayType,
  MixPlan,
  PlannerMode,
  PlanSource,
  PreviewItem,
  R3FilterReport,
  SampleFileInfo,
  SamplerAnchor,
  SamplerEventSpec,
  SamplerSoundType,
  TrackBEntryMode,
  TrackView,
  TransitionQCResult,
  TransitionSpec,
  TransitionSuggestion,
} from '../types/dijay';

interface Props {
  projectName: string;
  tracks: TrackView[];
  onNextStep: () => void;
  syncRevision?: number;
  previewsSyncRevision?: number;
  agentActivity?: AgentActivityState | null;
  recentlyUpdatedTransition?: number | null;
}

const BASE_TRANSITIONS: Array<{ value: BaseTransitionType; label: string }> = [
  { value: 'bass_swap', label: 'Bass Swap' },
  { value: 'drop_cut', label: 'Drop Cut' },
  { value: 'virtual_extended_mix', label: 'Virtual Extended' },
  { value: 'vocal_bridge_mashup', label: 'Vocal Bridge Mashup' },
  { value: 'drop_to_breakdown', label: 'Drop-to-Breakdown' },
];

type FxGroupKey = 'core' | 'r1' | 'r2' | 'r4';

const FX_GROUPS: Array<{
  key: FxGroupKey;
  title: string;
  items: Array<{ value: FxOverlayType; label: string }>;
}> = [
  {
    key: 'core',
    title: 'Core DJ FX',
    items: [
      { value: 'filter_sweep', label: 'Filter Sweep' },
      { value: 'vocal_echo_out', label: 'Vocal Echo Out' },
      { value: 'spiral_out', label: 'Spiral Out' },
      { value: 'loop_roll', label: 'Loop Roll' },
      { value: 'trans_gate', label: 'Trans / Gate' },
      { value: 'riser_build', label: 'Riser + Snare Build' },
      { value: 'reverb_wash', label: 'Reverb Wash' },
      { value: 'vinyl_brake', label: 'Vinyl Brake' },
      { value: 'backspin', label: 'Backspin' },
    ],
  },
  {
    key: 'r1',
    title: 'R1: Long Build-up & Release',
    items: [
      { value: 'pitch_riser', label: 'Pitch Riser (8–16B)' },
      { value: 'pitched_snare_roll', label: 'Pitched Snare Roll' },
      { value: 'impact_downlifter', label: 'Impact + Downlifter' },
    ],
  },
  {
    key: 'r2',
    title: 'R2: Long Dub Echo & Freeze',
    items: [
      { value: 'long_dub_echo', label: 'Long Dub Echo' },
      { value: 'echo_freeze', label: 'Echo Freeze' },
    ],
  },
  {
    key: 'r4',
    title: 'R4: Modulation & Turntable',
    items: [
      { value: 'flanger_phaser', label: 'Flanger / Jet / Phaser' },
      { value: 'bitcrush', label: 'Bitcrush' },
      { value: 'scratch_tone_play', label: 'Scratch / Tone Play' },
    ],
  },
];

const FX_LABEL_BY_TYPE: Record<FxOverlayType, string> = Object.fromEntries(
  FX_GROUPS.flatMap((g) => g.items.map((item) => [item.value, item.label])),
) as Record<FxOverlayType, string>;

const SAMPLER_SOUNDS: Array<{ value: SamplerSoundType; label: string }> = [
  { value: 'airhorn', label: 'Airhorn (Triple)' },
  { value: 'reggae_horn', label: 'Reggae Horn' },
  { value: 'siren', label: 'Siren (Kéo 4 — Real WAV)' },
  { value: 'dub_siren', label: 'Dub Siren (Jet Sweep — Real WAV)' },
  { value: 'police_siren', label: 'Police Siren (Wind Whistle — Real WAV)' },
  { value: 'laser_zap', label: 'Sword Slash / Laser (Real WAV)' },
  { value: 'reverse_cymbal_crash', label: 'Reverse Cymbal + Crash' },
  { value: 'vocal_drop', label: 'Vocal Drop (Are You Ready — Real WAV)' },
  { value: 'hype_mc', label: 'Hype MC (Hey To Lên — Real WAV)' },
  { value: 'custom_wav', label: 'Custom .WAV' },
];

const SAMPLER_ANCHORS: Array<{ value: SamplerAnchor; labelKey: TranslationKey }> = [
  { value: 'transition_start', labelKey: 'deck.anchorStart' },
  { value: 'swap', labelKey: 'deck.anchorSwap' },
  { value: 'transition_end', labelKey: 'deck.anchorEnd' },
];

const TRACK_B_ENTRY_MODES: Array<{ value: TrackBEntryMode; labelKey: TranslationKey }> = [
  { value: 'transition_start', labelKey: 'deck.entryTransitionStart' },
  { value: 'cue_in_at_swap', labelKey: 'deck.entryCueInAtSwap' },
  { value: 'start_zero_at_swap', labelKey: 'deck.entryStartZeroAtSwap' },
];

const CROSSFADER_SPEEDS: Array<{ value: CrossfaderSpeed; labelKey: TranslationKey }> = [
  { value: 'auto', labelKey: 'deck.xfSpeed.auto' },
  { value: 'slow', labelKey: 'deck.xfSpeed.slow' },
  { value: 'medium', labelKey: 'deck.xfSpeed.medium' },
  { value: 'fast', labelKey: 'deck.xfSpeed.fast' },
  { value: 'slam', labelKey: 'deck.xfSpeed.slam' },
  { value: 'instant', labelKey: 'deck.xfSpeed.instant' },
];

const CROSSFADER_CURVES: Array<{ value: CrossfaderCurve; labelKey: TranslationKey }> = [
  { value: 'auto', labelKey: 'deck.xfCurve.auto' },
  { value: 'smooth_cosine', labelKey: 'deck.xfCurve.smooth_cosine' },
  { value: 'equal_power', labelKey: 'deck.xfCurve.equal_power' },
  { value: 'linear', labelKey: 'deck.xfCurve.linear' },
  { value: 'fast_slam', labelKey: 'deck.xfCurve.fast_slam' },
  { value: 'sharp_cut', labelKey: 'deck.xfCurve.sharp_cut' },
];

function defaultParamsForFx(fxType: FxOverlayType): Record<string, unknown> {
  switch (fxType) {
    case 'pitch_riser':
      return { bars: 8, mode: 'hybrid', start_hz: 110, end_hz: 1760, level_db: -12 };
    case 'pitched_snare_roll':
      return { roll_beats: 16, start_pitch_semitones: 0, end_pitch_semitones: 12, final_1_32: false };
    case 'impact_downlifter':
      return { downlifter_beats: 8, boom_enabled: true, level_db: -10.5 };
    case 'long_dub_echo':
      return { mode: 'both', delay_beats: 0.75, feedback: 0.8, tail_beats: 12, lpf_end_hz: 1100 };
    case 'echo_freeze':
      return { target: 'both', grab_beats: 0.75, freeze_beats: 8, feedback: 0.9, reverb_wet: 0.55 };
    case 'flanger_phaser':
      return { mode: 'flanger', cycle_bars: 2, depth: 0.75, feedback: 0.65, mix: 0.65 };
    case 'bitcrush':
      return { bit_depth: 6, downsample_factor: 4, mix: 0.75, sweep: true };
    case 'scratch_tone_play':
      return { mode: 'baby_scratch', scratch_beats: 4, subdivision_beats: 0.5, speed_depth: 1.8 };
    case 'filter_sweep':
      return { direction: 'hpf_up' };
    case 'vocal_echo_out':
      return { delay_beats: 0.75, feedback: 0.55 };
    default:
      return {};
  }
}

const SOURCE_BADGE: Record<
  PlanSource,
  { labelKey: TranslationKey; shortLabelKey: TranslationKey; className: string }
> = {
  agent_director: {
    labelKey: 'deck.sourceAgent',
    shortLabelKey: 'deck.sourceAgentShort',
    className: 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40',
  },
  auto_script: {
    labelKey: 'deck.sourceScript',
    shortLabelKey: 'deck.sourceScriptShort',
    className: 'bg-zinc-800 text-zinc-300 ring-1 ring-zinc-700',
  },
  user_manual: {
    labelKey: 'deck.sourceManual',
    shortLabelKey: 'deck.sourceManualShort',
    className: 'bg-amber-500/15 text-amber-200 ring-1 ring-amber-400/35',
  },
};

interface DraftTransitionEdit {
  base_transition: BaseTransitionType;
  fx_overlays: FxOverlaySpec[];
  sampler_events: SamplerEventSpec[];
  cue_out_bar: number;
  cue_in_bar: number;
  transition_bars: number;
  track_b_entry_mode: TrackBEntryMode;
  crossfader_curve: CrossfaderCurve;
  crossfader_speed: CrossfaderSpeed;
  crossfader_beats: number | null;
  crossfader_beats_input: string;
}

function formatCrossfaderBeatsInput(value: number | null | undefined): string {
  return value != null && Number.isFinite(value) ? String(value) : '';
}

function parseCrossfaderBeatsInput(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  if (!Number.isFinite(num)) return null;
  return Math.max(0.25, Math.min(64, num));
}

function cloneOverlaySpecs(overlays: FxOverlaySpec[] | undefined): FxOverlaySpec[] {
  return (overlays || []).map((f) => ({
    fx_type: f.fx_type,
    params: { ...(f.params || {}) },
  }));
}

function cloneSamplerEvents(events: SamplerEventSpec[] | undefined): SamplerEventSpec[] {
  return (events || []).map((ev) => ({
    ...ev,
    params: ev.params ? { ...ev.params } : {},
  }));
}

export const TransitionDeckPage: React.FC<Props> = ({
  projectName,
  tracks,
  onNextStep,
  syncRevision = 0,
  previewsSyncRevision = 0,
  agentActivity = null,
  recentlyUpdatedTransition = null,
}) => {
  const { t } = useI18n();
  const [plan, setPlan] = useState<MixPlan | null>(null);
  const [r3Report, setR3Report] = useState<R3FilterReport | null>(null);
  const [previews, setPreviews] = useState<Record<number, PreviewItem>>({});
  const [drafts, setDrafts] = useState<Record<number, DraftTransitionEdit>>({});
  const [samples, setSamples] = useState<SampleFileInfo[]>([]);
  const [setSamplerEvents, setSetSamplerEvents] = useState<SamplerEventSpec[]>([]);
  const [playingSample, setPlayingSample] = useState<string | null>(null);
  const sampleAudioRef = useRef<HTMLAudioElement | null>(null);
  const sampleUploadInputRef = useRef<HTMLInputElement | null>(null);

  const [cacheKeys, setCacheKeys] = useState<Record<number, number>>({});
  const [plannerMode, setPlannerMode] = useState<PlannerMode>('peak_party');
  const [excludeOutliers, setExcludeOutliers] = useState(true);
  const [loading, setLoading] = useState(true);
  const [busyIndex, setBusyIndex] = useState<number | null>(null);
  const [busyGlobal, setBusyGlobal] = useState(false);
  const [busySampler, setBusySampler] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragTrackIdx, setDragTrackIdx] = useState<number | null>(null);
  const [openEarlyDropIdx, setOpenEarlyDropIdx] = useState<number | null>(null);

  const [qcModal, setQcModal] = useState<{
    title: string;
    qc: TransitionQCResult | null;
    plotUrl: string | null;
  } | null>(null);

  const trackById = Object.fromEntries(tracks.map((t) => [t.track_id, t]));

  const syncDraftsFromPlan = (p: MixPlan) => {
    const nextDrafts: Record<number, DraftTransitionEdit> = {};
    for (const tr of p.transitions) {
      nextDrafts[tr.index] = {
        base_transition: tr.base_transition,
        fx_overlays: cloneOverlaySpecs(tr.fx_overlays),
        sampler_events: cloneSamplerEvents(tr.sampler_events),
        cue_out_bar: tr.cue_out_bar,
        cue_in_bar: tr.cue_in_bar,
        transition_bars: tr.transition_bars,
        track_b_entry_mode: tr.track_b_entry_mode ?? 'transition_start',
        crossfader_curve: tr.crossfader_curve ?? 'auto',
        crossfader_speed: tr.crossfader_speed ?? 'auto',
        crossfader_beats: tr.crossfader_beats ?? null,
        crossfader_beats_input: formatCrossfaderBeatsInput(tr.crossfader_beats),
      };
    }
    setDrafts(nextDrafts);
    setSetSamplerEvents(cloneSamplerEvents(p.sampler_events));
  };

  const loadDeckData = useCallback(async (opts?: { silent?: boolean }) => {
    const silent = opts?.silent === true;
    if (!silent) {
      setLoading(true);
      setErrorMsg(null);
    }
    try {
      const [planRes, r3Res, prevRes, sampRes] = await Promise.allSettled([
        getMixPlan(projectName),
        getR3Report(projectName),
        listPreviews(projectName),
        listSamples(projectName),
      ]);

      if (planRes.status === 'fulfilled') {
        setPlan(planRes.value);
        setPlannerMode(planRes.value.mode);
        syncDraftsFromPlan(planRes.value);
      } else if (!silent) {
        setPlan(null);
      }

      if (r3Res.status === 'fulfilled') {
        setR3Report(r3Res.value);
      }

      if (prevRes.status === 'fulfilled') {
        const byIdx: Record<number, PreviewItem> = {};
        for (const item of prevRes.value.previews) {
          byIdx[item.index] = item;
        }
        setPreviews(byIdx);
      }

      if (sampRes.status === 'fulfilled') {
        setSamples(sampRes.value.samples);
      }
    } catch (err) {
      if (!silent) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (!silent) {
        setLoading(false);
      }
    }
  }, [projectName]);

  useEffect(() => {
    void loadDeckData();
  }, [loadDeckData]);

  useEffect(() => {
    if (syncRevision > 0) {
      void loadDeckData({ silent: true });
    }
  }, [syncRevision, loadDeckData]);

  useEffect(() => {
    if (previewsSyncRevision > 0) {
      const now = Date.now();
      setCacheKeys((prev) => {
        const next: Record<number, number> = { ...prev };
        for (const key of Object.keys(previews)) {
          next[Number(key)] = now;
        }
        return next;
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [previewsSyncRevision]);

  useEffect(() => {
    return () => {
      if (sampleAudioRef.current) {
        sampleAudioRef.current.pause();
        sampleAudioRef.current = null;
      }
    };
  }, []);

  const handleTogglePlaySample = (sample: SampleFileInfo) => {
    if (playingSample === sample.filename && sampleAudioRef.current) {
      sampleAudioRef.current.pause();
      sampleAudioRef.current = null;
      setPlayingSample(null);
      return;
    }
    if (sampleAudioRef.current) {
      sampleAudioRef.current.pause();
    }
    const audio = new Audio(`${sample.audio_url}?t=${Date.now()}`);
    audio.onended = () => setPlayingSample(null);
    audio.onerror = () => setPlayingSample(null);
    sampleAudioRef.current = audio;
    setPlayingSample(sample.filename);
    void audio.play().catch(() => setPlayingSample(null));
  };

  const handleUploadSample = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusySampler(true);
    setErrorMsg(null);
    try {
      for (const file of Array.from(files)) {
        await uploadSampleWav(projectName, file);
      }
      const sampRes = await listSamples(projectName);
      setSamples(sampRes.samples);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySampler(false);
      if (sampleUploadInputRef.current) {
        sampleUploadInputRef.current.value = '';
      }
    }
  };

  const handleDeleteSample = async (filename: string) => {
    setBusySampler(true);
    setErrorMsg(null);
    try {
      if (playingSample === filename && sampleAudioRef.current) {
        sampleAudioRef.current.pause();
        sampleAudioRef.current = null;
        setPlayingSample(null);
      }
      await deleteSample(projectName, filename);
      const sampRes = await listSamples(projectName);
      setSamples(sampRes.samples);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySampler(false);
    }
  };

  const handleSaveSetSamplerEvents = async () => {
    if (!plan) return;
    setBusySampler(true);
    setErrorMsg(null);
    try {
      const res = await updateMixPlanSamplerEvents(projectName, setSamplerEvents);
      setPlan(res.plan);
      setSetSamplerEvents(cloneSamplerEvents(res.sampler_events));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySampler(false);
    }
  };

  const handleGeneratePlan = async () => {
    setBusyGlobal(true);
    setErrorMsg(null);
    try {
      const generated = await generateMixPlan(projectName, {
        mode: plannerMode,
        exclude_outliers: excludeOutliers,
        mastering_profile: plan?.mastering_profile || 'pa_club',
      });
      setPlan(generated);
      if (generated.r3_report !== undefined) {
        setR3Report(generated.r3_report);
      } else {
        const r3 = await getR3Report(projectName);
        setR3Report(r3);
      }
      syncDraftsFromPlan(generated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyGlobal(false);
    }
  };

  const handleRenderAllPreviews = async () => {
    setBusyGlobal(true);
    setErrorMsg(null);
    try {
      const job = await renderPreviewJob(projectName, {
        index: null,
        all_transitions: true,
        run_qc: true,
      });
      await watchJobWs(job.ws_url, () => {});
      await loadDeckData();
      const now = Date.now();
      setCacheKeys((prev) => {
        const next = { ...prev };
        plan?.transitions.forEach((tr) => {
          next[tr.index] = now;
        });
        return next;
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyGlobal(false);
    }
  };

  const handleMoveTrack = async (fromIdx: number, toIdx: number) => {
    if (!plan || fromIdx === toIdx || toIdx < 0 || toIdx >= plan.track_order.length) return;
    const nextOrder = [...plan.track_order];
    const [moved] = nextOrder.splice(fromIdx, 1);
    nextOrder.splice(toIdx, 0, moved);

    setBusyGlobal(true);
    setErrorMsg(null);
    try {
      const updated = await reorderMixPlan(projectName, {
        track_order: nextOrder,
        mode: plan.mode,
        mastering_profile: plan.mastering_profile,
      });
      setPlan(updated);
      syncDraftsFromPlan(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyGlobal(false);
    }
  };

  const updateDraft = (index: number, patch: Partial<DraftTransitionEdit>) => {
    setDrafts((prev) => ({
      ...prev,
      [index]: {
        ...prev[index],
        ...patch,
      },
    }));
  };

  const toggleFx = (index: number, fx: FxOverlayType) => {
    const current = drafts[index]?.fx_overlays || [];
    const exists = current.some((x) => x.fx_type === fx);
    if (exists) {
      updateDraft(index, { fx_overlays: current.filter((x) => x.fx_type !== fx) });
    } else if (current.length < 2) {
      updateDraft(index, {
        fx_overlays: [...current, { fx_type: fx, params: defaultParamsForFx(fx) }],
      });
    }
  };

  const updateFxParam = (
    index: number,
    fxType: FxOverlayType,
    paramKey: string,
    value: unknown,
    removeKeys?: string[],
  ) => {
    const current = drafts[index]?.fx_overlays || [];
    updateDraft(index, {
      fx_overlays: current.map((item) => {
        if (item.fx_type !== fxType) return item;
        const nextParams: Record<string, unknown> = { ...(item.params || {}), [paramKey]: value };
        if (removeKeys) {
          for (const k of removeKeys) {
            delete nextParams[k];
          }
        }
        return { ...item, params: nextParams };
      }),
    });
  };

  const addTransitionSamplerEvent = (index: number) => {
    const current = drafts[index]?.sampler_events || [];
    if (current.length >= 8) return;
    const defaultEv: SamplerEventSpec = {
      sound: 'airhorn',
      anchor: 'swap',
      beat_offset: 0,
      gain_db: -6,
      pitch_semitones: 0,
      snap_subdivision: 0.25,
      wav_path: null,
    };
    updateDraft(index, { sampler_events: [...current, defaultEv] });
  };

  const updateTransitionSamplerEvent = (
    index: number,
    evIdx: number,
    patch: Partial<SamplerEventSpec>,
  ) => {
    const current = drafts[index]?.sampler_events || [];
    updateDraft(index, {
      sampler_events: current.map((ev, i) => (i === evIdx ? { ...ev, ...patch } : ev)),
    });
  };

  const removeTransitionSamplerEvent = (index: number, evIdx: number) => {
    const current = drafts[index]?.sampler_events || [];
    updateDraft(index, {
      sampler_events: current.filter((_, i) => i !== evIdx),
    });
  };

  const handleApplyAndAudition = async (
    tr: TransitionSpec,
    overridePatch?: {
      base_transition?: BaseTransitionType;
      fx_overlays?: Array<string | { fx_type: string; params?: Record<string, unknown> }>;
      sampler_events?: SamplerEventSpec[];
      cue_out_bar?: number;
      cue_in_bar?: number;
      transition_bars?: number;
      notes?: string;
      director_source?: PlanSource;
      track_b_entry_mode?: TrackBEntryMode;
      crossfader_curve?: CrossfaderCurve;
      crossfader_speed?: CrossfaderSpeed;
      crossfader_beats?: number | null;
    },
  ) => {
    const draft = drafts[tr.index];
    if (!draft && !overridePatch) return;
    setBusyIndex(tr.index);
    setErrorMsg(null);

    const payload = {
      base_transition: overridePatch?.base_transition ?? draft.base_transition,
      fx_overlays: overridePatch?.fx_overlays ?? draft.fx_overlays,
      sampler_events: overridePatch?.sampler_events ?? draft.sampler_events,
      cue_out_bar: overridePatch?.cue_out_bar ?? draft.cue_out_bar,
      cue_in_bar: overridePatch?.cue_in_bar ?? draft.cue_in_bar,
      transition_bars: overridePatch?.transition_bars ?? draft.transition_bars,
      track_b_entry_mode: overridePatch?.track_b_entry_mode ?? draft.track_b_entry_mode,
      crossfader_curve: overridePatch?.crossfader_curve ?? draft.crossfader_curve,
      crossfader_speed: overridePatch?.crossfader_speed ?? draft.crossfader_speed,
      crossfader_beats:
        overridePatch && 'crossfader_beats' in overridePatch
          ? (overridePatch.crossfader_beats ?? null)
          : parseCrossfaderBeatsInput(draft.crossfader_beats_input),
      ...(overridePatch?.notes !== undefined ? { notes: overridePatch.notes } : {}),
      ...(overridePatch?.director_source !== undefined
        ? { director_source: overridePatch.director_source }
        : {}),
    };

    try {
      const res = await patchTransition(projectName, tr.index, payload);

      setPlan((prev) => {
        if (!prev) return prev;
        const nextTrs = [...prev.transitions];
        nextTrs[tr.index] = {
          ...res.transition,
          suggestions:
            res.transition.suggestions && res.transition.suggestions.length > 0
              ? res.transition.suggestions
              : prev.transitions[tr.index]?.suggestions || [],
          hard_to_mix: res.transition.hard_to_mix ?? prev.transitions[tr.index]?.hard_to_mix,
          hard_to_mix_reason:
            res.transition.hard_to_mix_reason || prev.transitions[tr.index]?.hard_to_mix_reason,
        };
        return { ...prev, transitions: nextTrs };
      });

      updateDraft(tr.index, {
        base_transition: res.transition.base_transition,
        fx_overlays: cloneOverlaySpecs(res.transition.fx_overlays),
        sampler_events: cloneSamplerEvents(res.transition.sampler_events),
        cue_out_bar: res.transition.cue_out_bar,
        cue_in_bar: res.transition.cue_in_bar,
        transition_bars: res.transition.transition_bars,
        track_b_entry_mode: res.transition.track_b_entry_mode ?? 'transition_start',
        crossfader_curve: res.transition.crossfader_curve ?? 'auto',
        crossfader_speed: res.transition.crossfader_speed ?? 'auto',
        crossfader_beats: res.transition.crossfader_beats ?? null,
        crossfader_beats_input: formatCrossfaderBeatsInput(res.transition.crossfader_beats),
      });

      const job = await renderPreviewJob(projectName, {
        index: tr.index,
        all_transitions: false,
        run_qc: true,
      });
      await watchJobWs(job.ws_url, () => {});
      const prevRes = await listPreviews(projectName);
      const byIdx: Record<number, PreviewItem> = {};
      for (const item of prevRes.previews) {
        byIdx[item.index] = item;
      }
      setPreviews(byIdx);
      setCacheKeys((prev) => ({ ...prev, [tr.index]: Date.now() }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyIndex(null);
    }
  };

  const handleApplySuggestion = (tr: TransitionSpec, sugg: TransitionSuggestion) => {
    const src: PlanSource = sugg.source || 'auto_script';
    const currentCueOut = drafts[tr.index]?.cue_out_bar ?? tr.cue_out_bar;
    const nextCueOut =
      sugg.category === 'trim' || sugg.category === 'extended'
        ? (sugg.cue_out_bar ?? currentCueOut)
        : currentCueOut;
    void handleApplyAndAudition(tr, {
      base_transition: sugg.base_transition,
      fx_overlays: sugg.fx_overlays.map((f) => ({
        fx_type: f.fx_type,
        params: f.params || {},
      })),
      transition_bars: sugg.transition_bars,
      cue_out_bar: nextCueOut,
      cue_in_bar: sugg.cue_in_bar ?? drafts[tr.index]?.cue_in_bar ?? tr.cue_in_bar,
      track_b_entry_mode:
        sugg.track_b_entry_mode ??
        drafts[tr.index]?.track_b_entry_mode ??
        tr.track_b_entry_mode ??
        'transition_start',
      crossfader_curve:
        sugg.crossfader_curve ??
        drafts[tr.index]?.crossfader_curve ??
        tr.crossfader_curve ??
        'auto',
      crossfader_speed:
        sugg.crossfader_speed ??
        drafts[tr.index]?.crossfader_speed ??
        tr.crossfader_speed ??
        'auto',
      crossfader_beats:
        sugg.crossfader_speed != null
          ? (sugg.crossfader_beats ?? null)
          : (sugg.crossfader_beats ??
            drafts[tr.index]?.crossfader_beats ??
            tr.crossfader_beats ??
            null),
      notes: `${src === 'agent_director' ? 'AI Director' : 'Auto Preset'} [${sugg.label}]: ${sugg.reason}`,
      director_source: src === 'agent_director' ? 'agent_director' : 'user_manual',
    });
  };

  const renderInlineFxParams = (index: number, fx: FxOverlaySpec) => {
    const p = fx.params || {};
    switch (fx.fx_type) {
      case 'pitch_riser':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Bars (8–16)
              <input
                type="number"
                min={4}
                max={16}
                value={Number(p.bars ?? 8)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'bars', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Mode
              <select
                value={String(p.mode ?? 'hybrid')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mode', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="hybrid">Hybrid (Saw+Vocal)</option>
                <option value="synth">Mobius Synth</option>
                <option value="vocal_loop">Vocal Loop</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              End Hz
              <input
                type="number"
                min={440}
                max={6000}
                step={40}
                value={Number(p.end_hz ?? 1760)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'end_hz', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Level (dB)
              <input
                type="number"
                min={-24}
                max={-3}
                step={0.5}
                value={Number(p.level_db ?? -12)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'level_db', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'pitched_snare_roll':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Roll Beats
              <input
                type="number"
                min={4}
                max={64}
                step={4}
                value={Number(p.roll_beats ?? (p.bars !== undefined ? Number(p.bars) * 4 : 16))}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'roll_beats', Number(e.target.value), ['bars'])
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Start Pitch (st)
              <input
                type="number"
                min={-12}
                max={12}
                value={Number(p.start_pitch_semitones ?? 0)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'start_pitch_semitones', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              End Pitch (st)
              <input
                type="number"
                min={1}
                max={24}
                value={Number(p.end_pitch_semitones ?? 12)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'end_pitch_semitones', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 pt-3 text-[11px] text-zinc-300">
              <input
                type="checkbox"
                checked={Boolean(p.final_1_32)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'final_1_32', e.target.checked)
                }
              />
              <span>{t('deck.final132')}</span>
            </label>
          </div>
        );

      case 'impact_downlifter':
        return (
          <div className="grid grid-cols-3 gap-2">
            <label className="text-[10px] text-zinc-400">
              Beats (2–32)
              <input
                type="number"
                min={2}
                max={32}
                value={Number(p.downlifter_beats ?? 8)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'downlifter_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Level (dB)
              <input
                type="number"
                min={-24}
                max={-3}
                step={0.5}
                value={Number(p.level_db ?? -10.5)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'level_db', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 pt-3 text-[11px] text-zinc-300">
              <input
                type="checkbox"
                checked={p.boom_enabled === undefined ? true : Boolean(p.boom_enabled)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'boom_enabled', e.target.checked)
                }
              />
              <span>Sub Boom Beat 1</span>
            </label>
          </div>
        );

      case 'long_dub_echo':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Target
              <select
                value={String(p.mode ?? 'both')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mode', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="both">Vocals + Mix</option>
                <option value="vocals">Vocals Only</option>
                <option value="full_mix">Full Mix (HPF)</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Feedback (0.75–0.85)
              <input
                type="number"
                min={0.5}
                max={0.88}
                step={0.02}
                value={Number(p.feedback ?? 0.8)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'feedback', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Delay (Beats)
              <input
                type="number"
                min={0.25}
                max={2}
                step={0.25}
                value={Number(p.delay_beats ?? 0.75)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'delay_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Tail Beats (8–16)
              <input
                type="number"
                min={8}
                max={16}
                step={2}
                value={Number(p.tail_beats ?? 12)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'tail_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'echo_freeze':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Target
              <select
                value={String(p.target ?? 'both')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'target', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="both">Vocals + Synth</option>
                <option value="vocals">Vocals</option>
                <option value="other">Synth / Other</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Grab Beats
              <input
                type="number"
                min={0.25}
                max={2}
                step={0.25}
                value={Number(p.grab_beats ?? 0.75)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'grab_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Freeze Beats
              <input
                type="number"
                min={2}
                max={16}
                step={1}
                value={Number(p.freeze_beats ?? 8)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'freeze_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Feedback
              <input
                type="number"
                min={0.75}
                max={0.95}
                step={0.02}
                value={Number(p.feedback ?? 0.9)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'feedback', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'flanger_phaser':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Mode
              <select
                value={String(p.mode ?? 'flanger')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mode', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="flanger">Flanger</option>
                <option value="jet">Jet Sweep</option>
                <option value="phaser">Phaser</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Cycle (Bars)
              <input
                type="number"
                min={0.5}
                max={8}
                step={0.5}
                value={Number(p.cycle_bars ?? 2)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'cycle_bars', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Feedback
              <input
                type="number"
                min={-0.85}
                max={0.85}
                step={0.05}
                value={Number(p.feedback ?? 0.65)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'feedback', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Wet Mix
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={Number(p.mix ?? 0.65)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mix', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'bitcrush':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Bit Depth (2–16)
              <input
                type="number"
                min={2}
                max={16}
                step={1}
                value={Number(p.bit_depth ?? 6)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'bit_depth', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Downsample (1–24)
              <input
                type="number"
                min={1}
                max={24}
                step={1}
                value={Number(p.downsample_factor ?? 4)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'downsample_factor', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Wet Mix
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={Number(p.mix ?? 0.75)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mix', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 pt-3 text-[11px] text-zinc-300">
              <input
                type="checkbox"
                checked={p.sweep === undefined ? true : Boolean(p.sweep)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'sweep', e.target.checked)}
              />
              <span>Sweep</span>
            </label>
          </div>
        );

      case 'scratch_tone_play':
        return (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="text-[10px] text-zinc-400">
              Mode
              <select
                value={String(p.mode ?? 'baby_scratch')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'mode', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="baby_scratch">Baby Scratch</option>
                <option value="transform">Transform</option>
                <option value="tone_play">Tone Play</option>
                <option value="combo">Combo</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Beats (1–16)
              <input
                type="number"
                min={1}
                max={16}
                step={1}
                value={Number(p.scratch_beats ?? 4)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'scratch_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Subdivision
              <select
                value={Number(p.subdivision_beats ?? 0.5)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'subdivision_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value={0.25}>1/16 Beat</option>
                <option value={0.5}>1/8 Beat</option>
                <option value={1}>1/4 Beat</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Speed Depth
              <input
                type="number"
                min={0.5}
                max={3.5}
                step={0.1}
                value={Number(p.speed_depth ?? 1.8)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'speed_depth', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'filter_sweep':
        return (
          <div className="grid grid-cols-2 gap-2">
            <label className="text-[10px] text-zinc-400">
              Direction
              <select
                value={String(p.direction ?? 'hpf_up')}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'direction', e.target.value)}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              >
                <option value="hpf_up">HPF Up (Cut Bass)</option>
                <option value="hpf_down">HPF Down</option>
                <option value="lpf_down">LPF Down (Muffle)</option>
                <option value="lpf_up">LPF Up (Open)</option>
              </select>
            </label>
            <label className="text-[10px] text-zinc-400">
              Resonance (Q)
              <input
                type="number"
                min={0.5}
                max={4}
                step={0.1}
                value={Number(p.q ?? 1.2)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'q', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      case 'vocal_echo_out':
        return (
          <div className="grid grid-cols-2 gap-2">
            <label className="text-[10px] text-zinc-400">
              Delay Beats
              <input
                type="number"
                min={0.25}
                max={2}
                step={0.25}
                value={Number(p.delay_beats ?? 0.75)}
                onChange={(e) =>
                  updateFxParam(index, fx.fx_type, 'delay_beats', Number(e.target.value))
                }
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
            <label className="text-[10px] text-zinc-400">
              Feedback
              <input
                type="number"
                min={0.1}
                max={0.85}
                step={0.05}
                value={Number(p.feedback ?? 0.55)}
                onChange={(e) => updateFxParam(index, fx.fx_type, 'feedback', Number(e.target.value))}
                className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
              />
            </label>
          </div>
        );

      default:
        return null;
    }
  };

  const excludedTracks = r3Report?.excluded_tracks?.length
    ? r3Report.excluded_tracks
    : plan?.excluded_tracks || [];

  if (loading) {
    return (
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-10 text-center text-sm text-zinc-400">
        {t('deck.loading')}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Top Planner Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Sliders className="h-4 w-4 text-cyan-400" />
            <span>{t('deck.seqTitle')}</span>
          </div>
          <select
            value={plannerMode}
            onChange={(e) => setPlannerMode(e.target.value as PlannerMode)}
            className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
          >
            <option value="peak_party">{t('deck.modePeak')}</option>
            <option value="harmonic_smooth">{t('deck.modeSmooth')}</option>
          </select>
          <label className="flex items-center gap-1.5 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={excludeOutliers}
              onChange={(e) => setExcludeOutliers(e.target.checked)}
              className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
            />
            <span>{t('deck.filterOutliers')}</span>
          </label>
          <button
            type="button"
            disabled={busyGlobal}
            onClick={() => void handleGeneratePlan()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-cyan-400 disabled:opacity-40"
          >
            <Wand2 className="h-3.5 w-3.5" />
            {plan ? t('deck.regeneratePlan') : t('deck.generatePlan')}
          </button>
        </div>

        <div className="flex items-center gap-2.5">
          {plan && plan.transitions.length > 0 && (
            <button
              type="button"
              disabled={busyGlobal}
              onClick={() => void handleRenderAllPreviews()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800 px-3.5 py-1.5 text-xs font-semibold text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busyGlobal ? 'animate-spin' : ''}`} />
              {t('deck.renderAllQc')}
            </button>
          )}
          {plan && (
            <button
              type="button"
              onClick={onNextStep}
              className="rounded-xl bg-emerald-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
            >
              {t('deck.nextExport')}
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-300">
          <strong>{t('deck.planError')}</strong> {errorMsg}
        </div>
      )}

      {/* Custom .WAV Sampler Library & Set-Level One-Shot Sampler Bar */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Volume2 className="h-4 w-4 text-fuchsia-400" />
              <span>{t('deck.samplerTitle')}</span>
            </h3>
            <p className="mt-0.5 text-xs text-zinc-400">
              {t('deck.samplerDesc')}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              ref={sampleUploadInputRef}
              type="file"
              accept=".wav,audio/wav"
              multiple
              className="hidden"
              onChange={(e) => void handleUploadSample(e.target.files)}
            />
            <button
              type="button"
              disabled={busySampler}
              onClick={() => sampleUploadInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-fuchsia-500/40 bg-fuchsia-500/15 px-3 py-1.5 text-xs font-semibold text-fuchsia-200 hover:bg-fuchsia-500/25 disabled:opacity-40"
            >
              <Upload className="h-3.5 w-3.5" />
              {t('deck.uploadWav')}
            </button>
          </div>
        </div>

        {/* Uploaded .WAV files strip */}
        {samples.length > 0 ? (
          <div className="flex flex-wrap gap-2">
            {samples.map((samp) => {
              const isPlaying = playingSample === samp.filename;
              return (
                <div
                  key={samp.filename}
                  className="flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-xs"
                >
                  <button
                    type="button"
                    onClick={() => handleTogglePlaySample(samp)}
                    className="flex h-6 w-6 items-center justify-center rounded-full bg-fuchsia-500/20 text-fuchsia-300 hover:bg-fuchsia-500/35"
                    title={isPlaying ? t('deck.stopPreview') : t('deck.playPreview')}
                  >
                    {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="ml-0.5 h-3 w-3" />}
                  </button>
                  <div>
                    <div className="font-mono text-[11px] font-semibold text-zinc-100">
                      {samp.filename}
                    </div>
                    <div className="text-[10px] text-zinc-500">
                      {samp.duration_sec !== null ? `${samp.duration_sec.toFixed(2)}s` : ''}
                      {samp.sample_rate_hz ? ` • ${Math.round(samp.sample_rate_hz / 1000)}kHz` : ''}
                      {samp.channels ? ` • ${samp.channels}ch` : ''}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={busySampler}
                    onClick={() => void handleDeleteSample(samp.filename)}
                    className="ml-1 rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                    title={t('deck.deleteSample')}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-950/40 px-3 py-2 text-[11px] text-zinc-500">
            {t('deck.noCustomSamples')}
          </div>
        )}

        {/* Set-Level Sampler Events */}
        {plan && (
          <div className="rounded-xl border border-zinc-800/90 bg-zinc-950/60 p-3 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-zinc-300">
                {t('deck.setSamplerTitle', { count: setSamplerEvents.length })}
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={setSamplerEvents.length >= 64}
                  onClick={() => {
                    const defaultTid = plan.track_order[0] || null;
                    setSetSamplerEvents((prev) => [
                      ...prev,
                      {
                        sound: 'vocal_drop',
                        track_id: defaultTid,
                        bar: 1,
                        beat: 1,
                        transition_index: null,
                        anchor: 'swap',
                        beat_offset: 0,
                        gain_db: -6,
                        pitch_semitones: 0,
                        snap_subdivision: 0.25,
                        wav_path: null,
                      },
                    ]);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-fuchsia-500/50"
                >
                  <Plus className="h-3 w-3 text-fuchsia-400" />
                  {t('deck.addSetEvent')}
                </button>
                <button
                  type="button"
                  disabled={busySampler}
                  onClick={() => void handleSaveSetSamplerEvents()}
                  className="inline-flex items-center gap-1 rounded-lg bg-fuchsia-500 px-3 py-1 text-[11px] font-semibold text-zinc-950 hover:bg-fuchsia-400 disabled:opacity-40"
                >
                  <Save className="h-3 w-3" />
                  {t('deck.saveSetSampler')}
                </button>
              </div>
            </div>

            {setSamplerEvents.length > 0 && (
              <div className="space-y-2">
                {setSamplerEvents.map((ev, evIdx) => (
                  <div
                    key={evIdx}
                    className="grid gap-2 rounded-lg border border-zinc-800 bg-zinc-900/60 p-2 sm:grid-cols-6 items-end"
                  >
                    <label className="text-[10px] text-zinc-400">
                      {t('deck.colSound')}
                      <select
                        value={ev.sound}
                        onChange={(e) => {
                          const nextSound = e.target.value as SamplerSoundType;
                          setSetSamplerEvents((prev) =>
                            prev.map((item, i) =>
                              i === evIdx
                                ? {
                                    ...item,
                                    sound: nextSound,
                                    wav_path:
                                      nextSound === 'custom_wav'
                                        ? item.wav_path || samples[0]?.wav_path || ''
                                        : item.wav_path,
                                  }
                                : item,
                            ),
                          );
                        }}
                        className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-100"
                      >
                        {SAMPLER_SOUNDS.map((s) => (
                          <option key={s.value} value={s.value}>
                            {s.label}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="text-[10px] text-zinc-400">
                      {t('deck.colTrack')}
                      <select
                        value={ev.track_id || ''}
                        onChange={(e) =>
                          setSetSamplerEvents((prev) =>
                            prev.map((item, i) =>
                              i === evIdx
                                ? { ...item, track_id: e.target.value || null, transition_index: null }
                                : item,
                            ),
                          )
                        }
                        className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-100"
                      >
                        {plan.track_order.map((tid, idx) => (
                          <option key={tid} value={tid}>
                            #{idx + 1} {trackById[tid]?.title || tid}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="text-[10px] text-zinc-400">
                      {t('deck.colBarBeat')}
                      <div className="mt-0.5 flex gap-1">
                        <input
                          type="number"
                          min={1}
                          value={ev.bar ?? 1}
                          onChange={(e) =>
                            setSetSamplerEvents((prev) =>
                              prev.map((item, i) =>
                                i === evIdx ? { ...item, bar: Math.max(1, Number(e.target.value)) } : item,
                              ),
                            )
                          }
                          className="w-1/2 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-100"
                        />
                        <input
                          type="number"
                          min={1}
                          max={4.75}
                          step={0.25}
                          value={ev.beat ?? 1}
                          onChange={(e) =>
                            setSetSamplerEvents((prev) =>
                              prev.map((item, i) =>
                                i === evIdx
                                  ? { ...item, beat: Math.min(4.75, Math.max(1, Number(e.target.value))) }
                                  : item,
                              ),
                            )
                          }
                          className="w-1/2 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-100"
                        />
                      </div>
                    </label>

                    <label className="text-[10px] text-zinc-400">
                      {t('deck.colCustomWav')}
                      <select
                        value={ev.wav_path || ''}
                        onChange={(e) =>
                          setSetSamplerEvents((prev) =>
                            prev.map((item, i) =>
                              i === evIdx ? { ...item, wav_path: e.target.value || null } : item,
                            ),
                          )
                        }
                        className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-100"
                      >
                        <option value="">{t('deck.dspBuiltIn')}</option>
                        {samples.map((s) => (
                          <option key={s.filename} value={s.wav_path}>
                            {s.filename}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="text-[10px] text-zinc-400">
                      {t('deck.colGainPitch')}
                      <div className="mt-0.5 flex gap-1">
                        <input
                          type="number"
                          min={-36}
                          max={6}
                          step={1}
                          value={ev.gain_db ?? -6}
                          onChange={(e) =>
                            setSetSamplerEvents((prev) =>
                              prev.map((item, i) =>
                                i === evIdx ? { ...item, gain_db: Number(e.target.value) } : item,
                              ),
                            )
                          }
                          className="w-1/2 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-100"
                        />
                        <input
                          type="number"
                          min={-12}
                          max={12}
                          step={1}
                          value={ev.pitch_semitones ?? 0}
                          onChange={(e) =>
                            setSetSamplerEvents((prev) =>
                              prev.map((item, i) =>
                                i === evIdx ? { ...item, pitch_semitones: Number(e.target.value) } : item,
                              ),
                            )
                          }
                          className="w-1/2 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-100"
                        />
                      </div>
                    </label>

                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={() =>
                          setSetSamplerEvents((prev) => prev.filter((_, i) => i !== evIdx))
                        }
                        className="rounded-lg border border-zinc-700 bg-zinc-950 p-1.5 text-zinc-400 hover:border-rose-500/50 hover:text-rose-400"
                        title={t('deck.deleteEvent')}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* R3 Outlier Warning Banner */}
      {excludedTracks.length > 0 && (
        <div className="rounded-2xl border border-amber-500/40 bg-amber-500/10 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            <span>{t('deck.r3Banner', { count: excludedTracks.length })}</span>
          </div>
          <div className="mt-2 grid gap-2 sm:grid-cols-2">
            {excludedTracks.map((ex) => (
              <div
                key={ex.track_id}
                className="rounded-xl border border-amber-500/20 bg-zinc-950/60 px-3 py-2 text-xs text-amber-100"
              >
                <div className="font-semibold">{ex.title}</div>
                <div className="mt-0.5 text-[11px] text-amber-300/90">
                  {ex.bpm ? `${ex.bpm.toFixed(1)} BPM` : 'N/A'}
                  {ex.bpm_delta_pct !== null ? ` (${ex.bpm_delta_pct >= 0 ? '+' : ''}${ex.bpm_delta_pct.toFixed(1)}%)` : ''} •{' '}
                  {ex.reason}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {!plan ? (
        <div className="rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/40 p-10 text-center text-sm text-zinc-400">
          {t('deck.noPlan')}
        </div>
      ) : (
        <>
          {/* Setlist Reorder Bar */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold text-zinc-100">
                  {t('deck.setlistOrder', { count: plan.track_order.length })}
                </h3>
                {(() => {
                  const pSrc: PlanSource = plan.plan_source || 'auto_script';
                  const badge = SOURCE_BADGE[pSrc];
                  return (
                    <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${badge.className}`}>
                      {t(badge.labelKey)}
                    </span>
                  );
                })()}
              </div>
              <span className="text-xs text-zinc-400">
                {t('deck.modeLabel')} <strong className="text-cyan-300">{plan.mode}</strong>
              </span>
            </div>
            <div className="flex flex-wrap gap-2.5">
              {plan.track_order.map((tid, idx) => {
                const trk = trackById[tid];
                return (
                  <div
                    key={tid}
                    draggable
                    onDragStart={() => setDragTrackIdx(idx)}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={() => {
                      if (dragTrackIdx !== null) {
                        void handleMoveTrack(dragTrackIdx, idx);
                        setDragTrackIdx(null);
                      }
                    }}
                    className="flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs shadow-sm"
                  >
                    <GripVertical className="h-3.5 w-3.5 cursor-grab text-zinc-600" />
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-cyan-500/20 font-bold text-cyan-300">
                      {idx + 1}
                    </span>
                    <div className="max-w-[180px]">
                      <div className="truncate font-semibold text-zinc-100">{trk?.title || tid}</div>
                      <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-zinc-400">
                        {trk?.bpm && <span className="font-mono text-cyan-300">{trk.bpm.toFixed(1)} BPM</span>}
                        <CamelotPill camelot={trk?.camelot} />
                      </div>
                    </div>
                    <div className="ml-1 flex flex-col gap-0.5">
                      <button
                        type="button"
                        disabled={idx === 0 || busyGlobal}
                        onClick={() => void handleMoveTrack(idx, idx - 1)}
                        className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-25"
                      >
                        <ArrowUp className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === plan.track_order.length - 1 || busyGlobal}
                        onClick={() => void handleMoveTrack(idx, idx + 1)}
                        className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-25"
                      >
                        <ArrowDown className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Per-Transition Audition Cards */}
          <div className="space-y-5">
            {plan.transitions.map((tr) => {
              const trackA = trackById[tr.track_a_id];
              const trackB = trackById[tr.track_b_id];
              const prev = previews[tr.index];
              const draft = drafts[tr.index] || {
                base_transition: tr.base_transition,
                fx_overlays: cloneOverlaySpecs(tr.fx_overlays),
                sampler_events: cloneSamplerEvents(tr.sampler_events),
                cue_out_bar: tr.cue_out_bar,
                cue_in_bar: tr.cue_in_bar,
                transition_bars: tr.transition_bars,
                track_b_entry_mode: tr.track_b_entry_mode ?? 'transition_start',
                crossfader_curve: tr.crossfader_curve ?? 'auto',
                crossfader_speed: tr.crossfader_speed ?? 'auto',
                crossfader_beats: tr.crossfader_beats ?? null,
                crossfader_beats_input: formatCrossfaderBeatsInput(tr.crossfader_beats),
              };
              const isBusy = busyIndex === tr.index;
              const isAgentActive =
                Boolean(agentActivity?.active) && agentActivity?.transition_index === tr.index;
              const isRecentlySynced =
                !isAgentActive && recentlyUpdatedTransition === tr.index;
              const warnStretch =
                Math.abs(tr.bpm_stretch_a_pct) > 5.0 || Math.abs(tr.bpm_stretch_b_pct) > 5.0;

              return (
                <div
                  key={tr.index}
                  className={`rounded-2xl border p-5 space-y-4 transition-all duration-300 ${
                    isAgentActive
                      ? 'border-cyan-400/70 bg-cyan-950/20 animate-agent-card-active'
                      : isRecentlySynced
                        ? 'border-emerald-400/60 bg-emerald-950/15 shadow-lg shadow-emerald-500/10'
                        : 'border-zinc-800 bg-zinc-900/70'
                  }`}
                >
                  {/* Card Header */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2 text-sm font-semibold text-zinc-100">
                        <span className="rounded-lg bg-cyan-500/20 px-2 py-0.5 text-xs font-bold text-cyan-300">
                          {t('deck.transitionTitle', { n: tr.index + 1, a: tr.index + 1, b: tr.index + 2 })}
                        </span>
                        {isAgentActive && (
                          <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-500/20 px-2.5 py-0.5 text-[10px] font-semibold text-cyan-200">
                            <span className="flex h-2.5 items-end gap-[2px]" aria-hidden="true">
                              <span className="h-2 w-[2px] rounded-full bg-cyan-300 animate-agent-eq-1" />
                              <span className="h-2.5 w-[2px] rounded-full bg-fuchsia-300 animate-agent-eq-2" />
                              <span className="h-1.5 w-[2px] rounded-full bg-emerald-300 animate-agent-eq-3" />
                            </span>
                            {t('sync.cardAgentActive')}
                          </span>
                        )}
                        {isRecentlySynced && (
                          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/40 bg-emerald-500/20 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-200">
                            <CheckCircle2 className="h-3 w-3" />
                            {t('sync.updatedBadge')}
                          </span>
                        )}
                        {(() => {
                          const tSrc: PlanSource = tr.director_source || 'auto_script';
                          const tBadge = SOURCE_BADGE[tSrc];
                          return (
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${tBadge.className}`}>
                              {t(tBadge.shortLabelKey)}
                            </span>
                          );
                        })()}
                        <span>{trackA?.title || tr.track_a_id}</span>
                        <span className="text-zinc-500">→</span>
                        <span>{trackB?.title || tr.track_b_id}</span>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-zinc-400">
                        <CamelotPill camelot={trackA?.camelot} />
                        <span>→</span>
                        <CamelotPill camelot={trackB?.camelot} />
                        {tr.camelot_distance !== null && (
                          <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300">
                            Camelot Δ={tr.camelot_distance}
                          </span>
                        )}
                        <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                          {t('deck.targetBpm', { bpm: tr.target_bpm.toFixed(1) })}
                        </span>
                        <span
                          className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                            warnStretch
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'bg-zinc-800 text-zinc-300'
                          }`}
                        >
                          Stretch A {tr.bpm_stretch_a_pct >= 0 ? '+' : ''}{tr.bpm_stretch_a_pct.toFixed(2)}% / B{' '}
                          {tr.bpm_stretch_b_pct >= 0 ? '+' : ''}{tr.bpm_stretch_b_pct.toFixed(2)}%
                        </span>
                      </div>
                    </div>

                    {/* QC Status & Plot Button */}
                    <div className="flex flex-wrap items-center gap-2">
                      {prev?.qc ? (
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold ${
                            prev.qc.passed
                              ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                              : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
                          }`}
                        >
                          {prev.qc.passed ? (
                            <CheckCircle2 className="h-3.5 w-3.5" />
                          ) : (
                            <AlertTriangle className="h-3.5 w-3.5" />
                          )}
                          {prev.qc.passed ? t('deck.qcPassed') : t('deck.qcNeedsWork')} • {prev.qc.beat_offset_ms.toFixed(1)} ms
                        </span>
                      ) : (
                        <span className="rounded-full bg-zinc-800 px-2.5 py-1 text-xs text-zinc-400">
                          {t('deck.qcNone')}
                        </span>
                      )}

                      {(prev?.plot_url || prev?.qc) && (
                        <button
                          type="button"
                          onClick={() =>
                            setQcModal({
                              title: `#${tr.index + 1}`,
                              qc: prev?.qc || null,
                              plotUrl: prev?.plot_url
                                ? `${prev.plot_url}${cacheKeys[tr.index] ? `?t=${cacheKeys[tr.index]}` : ''}`
                                : null,
                            })
                          }
                          className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-200 hover:border-cyan-500/60"
                        >
                          <BarChart3 className="h-3.5 w-3.5 text-cyan-400" />
                          {t('deck.viewQcPlot')}
                        </button>
                      )}
                    </div>
                  </div>

                  {/* WaveSurfer Audio Preview */}
                  <WaveformTransitionPlayer
                    audioUrl={prev?.audio_url || null}
                    meta={prev?.meta || null}
                    cacheKey={cacheKeys[tr.index]}
                  />

                  {/* Suggestions Quick-Switch Strip (AI DJ Director vs Auto-Script) */}
                  {((tr.suggestions && tr.suggestions.length > 0) || tr.hard_to_mix) && (() => {
                    const hasAgentSuggs = (tr.suggestions || []).some(
                      (s) => s.source === 'agent_director',
                    );
                    return (
                    <div
                      className={`rounded-xl border p-3 space-y-2.5 ${
                        hasAgentSuggs
                          ? 'border-cyan-500/35 bg-cyan-950/20'
                          : 'border-zinc-800 bg-zinc-950/50'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div
                          className={`flex items-center gap-1.5 text-xs font-semibold ${
                            hasAgentSuggs ? 'text-cyan-200' : 'text-zinc-300'
                          }`}
                        >
                          <Sparkles
                            className={`h-3.5 w-3.5 ${
                              hasAgentSuggs ? 'text-cyan-400' : 'text-zinc-400'
                            }`}
                          />
                          <span>
                            {hasAgentSuggs ? t('deck.suggAgentTitle') : t('deck.suggScriptTitle')}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          {(() => {
                            const earlyDropSugg = (tr.suggestions ?? []).find(
                              (s) => s.category === 'trim' && s.cue_out_bar !== null,
                            );
                            if (!earlyDropSugg || earlyDropSugg.cue_out_bar === null) return null;
                            const isEarlyActive = tr.cue_out_bar <= earlyDropSugg.cue_out_bar;
                            const isOpen = openEarlyDropIdx === tr.index;
                            return (
                              <button
                                type="button"
                                onClick={() =>
                                  setOpenEarlyDropIdx((prev) =>
                                    prev === tr.index ? null : tr.index,
                                  )
                                }
                                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
                                  isEarlyActive
                                    ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/25'
                                    : isOpen
                                      ? 'bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/60'
                                      : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/35 hover:bg-amber-500/25'
                                }`}
                              >
                                <Scissors className="h-3 w-3" />
                                {isEarlyActive
                                  ? t('deck.earlyDropApplied', { bar: earlyDropSugg.cue_out_bar })
                                  : t('deck.earlyDropBadge', { bar: earlyDropSugg.cue_out_bar })}
                              </button>
                            );
                          })()}
                          {tr.hard_to_mix && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-300 ring-1 ring-amber-500/30">
                              <AlertTriangle className="h-3 w-3" />
                              {t('deck.hardToMix', {
                                reason: tr.hard_to_mix_reason || t('deck.hardToMixDefault'),
                              })}
                            </span>
                          )}
                        </div>
                      </div>

                      {(() => {
                        const earlyDropSugg = (tr.suggestions ?? []).find(
                          (s) => s.category === 'trim' && s.cue_out_bar !== null,
                        );
                        if (!earlyDropSugg || earlyDropSugg.cue_out_bar === null || openEarlyDropIdx !== tr.index) {
                          return null;
                        }
                        const recBar = earlyDropSugg.cue_out_bar;
                        return (
                          <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 space-y-2">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-200">
                                <Scissors className="h-3.5 w-3.5 text-amber-400" />
                                <span>
                                  {t('deck.earlyDropPanelTitle')} — {earlyDropSugg.label}
                                </span>
                              </div>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  void handleApplyAndAudition(tr, {
                                    cue_out_bar: recBar,
                                    notes: `Early Drop [Bar ${recBar}]: ${earlyDropSugg.reason}`,
                                  })
                                }
                                className="rounded-lg bg-amber-500 px-2.5 py-1 text-[11px] font-semibold text-zinc-950 transition hover:bg-amber-400 disabled:opacity-40"
                              >
                                {t('deck.earlyDropApplyBtn', { bar: recBar })}
                              </button>
                            </div>
                            <p className="text-[11px] text-amber-100/80">{earlyDropSugg.reason}</p>
                            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                              <div className="flex flex-wrap items-center gap-1.5">
                                {[-16, -8, -4, 4, 8].map((delta) => (
                                  <button
                                    key={delta}
                                    type="button"
                                    disabled={isBusy}
                                    onClick={() =>
                                      void handleApplyAndAudition(tr, {
                                        cue_out_bar: Math.max(
                                          1,
                                          (drafts[tr.index]?.cue_out_bar ?? tr.cue_out_bar) + delta,
                                        ),
                                      })
                                    }
                                    className="rounded border border-amber-500/30 bg-zinc-950/70 px-2 py-0.5 text-[11px] font-mono text-amber-200 hover:border-amber-400 disabled:opacity-40"
                                  >
                                    {delta > 0 ? `+${delta}` : delta} bar
                                  </button>
                                ))}
                              </div>
                              <span className="text-[11px] italic text-zinc-400">
                                {t('deck.earlyDropAgentHint')}
                              </span>
                            </div>
                          </div>
                        );
                      })()}

                      {(() => {
                        const styleSuggestions = (tr.suggestions ?? []).filter(
                          (s) => s.category !== 'trim',
                        );
                        if (styleSuggestions.length === 0) return null;
                        return (
                          <div
                            className={`grid gap-2 sm:grid-cols-2 ${
                              styleSuggestions.length >= 4 ? 'lg:grid-cols-4' : 'lg:grid-cols-3'
                            }`}
                          >
                            {styleSuggestions.map((sugg) => {
                              const suggFx = sugg.fx_overlays.map((f) => f.fx_type).join(',');
                              const currFx = tr.fx_overlays.map((f) => f.fx_type).join(',');
                              const currEntry = tr.track_b_entry_mode ?? 'transition_start';
                              const currCurve = tr.crossfader_curve ?? 'auto';
                              const currSpeed = tr.crossfader_speed ?? 'auto';
                              const currBeats = tr.crossfader_beats ?? null;
                              const isActive =
                                tr.base_transition === sugg.base_transition &&
                                tr.transition_bars === sugg.transition_bars &&
                                currFx === suggFx &&
                                (sugg.track_b_entry_mode == null || currEntry === sugg.track_b_entry_mode) &&
                                (sugg.crossfader_curve == null || currCurve === sugg.crossfader_curve) &&
                                (sugg.crossfader_speed == null || currSpeed === sugg.crossfader_speed) &&
                                (sugg.crossfader_speed == null || currBeats === (sugg.crossfader_beats ?? null));
                              const isAgentSugg = sugg.source === 'agent_director';

                              const badgeTone =
                                sugg.category === 'aggressive'
                                  ? 'border-rose-500/35 hover:border-rose-400'
                                  : sugg.category === 'extended'
                                    ? 'border-violet-500/35 hover:border-violet-400'
                                    : sugg.category === 'emotional'
                                      ? 'border-indigo-500/35 hover:border-indigo-400'
                                      : 'border-cyan-500/35 hover:border-cyan-400';

                              return (
                                <button
                                  key={sugg.id}
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => handleApplySuggestion(tr, sugg)}
                                  className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition disabled:opacity-40 ${
                                    isActive
                                      ? 'border-cyan-400 bg-cyan-500/15 ring-1 ring-cyan-400/50'
                                      : `bg-zinc-950/70 ${badgeTone}`
                                  }`}
                                >
                                  <div className="flex w-full items-center justify-between gap-1">
                                    <span className="text-xs font-semibold text-zinc-100">
                                      {sugg.label}
                                    </span>
                                    <span
                                      className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold ${
                                        isActive
                                          ? 'bg-cyan-500/25 text-cyan-200'
                                          : isAgentSugg
                                            ? 'bg-cyan-500/15 text-cyan-300'
                                            : 'bg-zinc-800 text-zinc-400'
                                      }`}
                                    >
                                      {isActive
                                        ? t('deck.suggActive')
                                        : isAgentSugg
                                          ? t('deck.suggAi')
                                          : t('deck.suggAuto')}
                                    </span>
                                  </div>
                                  <p className="mt-1 line-clamp-2 text-[11px] leading-snug text-zinc-400">
                                    {sugg.reason}
                                  </p>
                                </button>
                              );
                            })}
                          </div>
                        );
                      })()}
                    </div>
                    );
                  })()}

                  {/* DJ Controls Grid */}
                  <div className="grid gap-4 lg:grid-cols-3">
                    {/* Base Transition */}
                    <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 space-y-3">
                      <div>
                        <div className="mb-2 text-xs font-semibold text-zinc-300">{t('deck.baseTransitionTitle')}</div>
                        <div className="flex flex-wrap gap-1.5">
                          {BASE_TRANSITIONS.map((bt) => (
                            <button
                              key={bt.value}
                              type="button"
                              onClick={() => updateDraft(tr.index, { base_transition: bt.value })}
                              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                                draft.base_transition === bt.value
                                  ? 'bg-cyan-500 text-zinc-950 font-semibold'
                                  : 'bg-zinc-900 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
                              }`}
                            >
                              {bt.label}
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Beat-Synced DJ Sampler per transition */}
                      <div className="border-t border-zinc-800/80 pt-2.5 space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-fuchsia-300">
                            {t('deck.oneShotTitle', { count: draft.sampler_events.length })}
                          </span>
                          <button
                            type="button"
                            disabled={draft.sampler_events.length >= 8}
                            onClick={() => addTransitionSamplerEvent(tr.index)}
                            className="inline-flex items-center gap-1 rounded-md border border-fuchsia-500/40 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-semibold text-fuchsia-200 hover:bg-fuchsia-500/25 disabled:opacity-35"
                          >
                            <Plus className="h-3 w-3" />
                            {t('deck.addOneShot')}
                          </button>
                        </div>

                        {draft.sampler_events.map((ev, evIdx) => (
                          <div
                            key={evIdx}
                            className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-2 space-y-1.5"
                          >
                            <div className="flex items-center gap-1.5">
                              <select
                                value={ev.sound}
                                onChange={(e) => {
                                  const nextSound = e.target.value as SamplerSoundType;
                                  updateTransitionSamplerEvent(tr.index, evIdx, {
                                    sound: nextSound,
                                    wav_path:
                                      nextSound === 'custom_wav'
                                        ? ev.wav_path || samples[0]?.wav_path || ''
                                        : ev.wav_path,
                                  });
                                }}
                                className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-100"
                              >
                                {SAMPLER_SOUNDS.map((s) => (
                                  <option key={s.value} value={s.value}>
                                    {s.label}
                                  </option>
                                ))}
                              </select>
                              <button
                                type="button"
                                onClick={() => removeTransitionSamplerEvent(tr.index, evIdx)}
                                className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                                title={t('deck.deleteOneShot')}
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>

                            <div className="grid grid-cols-2 gap-1.5">
                              <select
                                value={ev.anchor || 'swap'}
                                onChange={(e) =>
                                  updateTransitionSamplerEvent(tr.index, evIdx, {
                                    anchor: e.target.value as SamplerAnchor,
                                  })
                                }
                                className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[10px] text-zinc-200"
                              >
                                {SAMPLER_ANCHORS.map((a) => (
                                  <option key={a.value} value={a.value}>
                                    {t(a.labelKey)}
                                  </option>
                                ))}
                              </select>
                              <select
                                value={ev.wav_path || ''}
                                onChange={(e) =>
                                  updateTransitionSamplerEvent(tr.index, evIdx, {
                                    wav_path: e.target.value || null,
                                  })
                                }
                                className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[10px] text-zinc-200"
                              >
                                <option value="">{t('deck.dspBuiltIn')}</option>
                                {samples.map((s) => (
                                  <option key={s.filename} value={s.wav_path}>
                                    {s.filename}
                                  </option>
                                ))}
                              </select>
                            </div>

                            <div className="grid grid-cols-3 gap-1.5">
                              <label className="text-[9px] text-zinc-400">
                                Beat Offset
                                <input
                                  type="number"
                                  min={-64}
                                  max={64}
                                  step={0.25}
                                  value={ev.beat_offset ?? 0}
                                  onChange={(e) =>
                                    updateTransitionSamplerEvent(tr.index, evIdx, {
                                      beat_offset: Number(e.target.value),
                                    })
                                  }
                                  className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-100"
                                />
                              </label>
                              <label className="text-[9px] text-zinc-400">
                                Gain (dB)
                                <input
                                  type="number"
                                  min={-36}
                                  max={6}
                                  step={1}
                                  value={ev.gain_db ?? -6}
                                  onChange={(e) =>
                                    updateTransitionSamplerEvent(tr.index, evIdx, {
                                      gain_db: Number(e.target.value),
                                    })
                                  }
                                  className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-100"
                                />
                              </label>
                              <label className="text-[9px] text-zinc-400">
                                Pitch (st)
                                <input
                                  type="number"
                                  min={-12}
                                  max={12}
                                  step={1}
                                  value={ev.pitch_semitones ?? 0}
                                  onChange={(e) =>
                                    updateTransitionSamplerEvent(tr.index, evIdx, {
                                      pitch_semitones: Number(e.target.value),
                                    })
                                  }
                                  className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[10px] text-zinc-100"
                                />
                              </label>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Grouped 17 FX Overlays (Max 2) + Inline Parameters */}
                    <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 space-y-2.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-zinc-300">{t('deck.fxTitle')}</span>
                        <span className="text-[11px] text-zinc-500">
                          {t('deck.fxMax', { count: draft.fx_overlays.length })}
                        </span>
                      </div>

                      <div className="space-y-2">
                        {FX_GROUPS.map((grp) => (
                          <div key={grp.key} className="space-y-1">
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                              {grp.title}
                            </div>
                            <div className="flex flex-wrap gap-1">
                              {grp.items.map((fx) => {
                                const selected = draft.fx_overlays.some(
                                  (item) => item.fx_type === fx.value,
                                );
                                const disabled = !selected && draft.fx_overlays.length >= 2;
                                return (
                                  <button
                                    key={fx.value}
                                    type="button"
                                    disabled={disabled}
                                    onClick={() => toggleFx(tr.index, fx.value)}
                                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                                      selected
                                        ? 'bg-emerald-500 text-zinc-950 font-semibold'
                                        : 'bg-zinc-900 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 disabled:cursor-not-allowed disabled:opacity-35'
                                    }`}
                                  >
                                    {fx.label}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Inline Parameters for Selected FX */}
                      {draft.fx_overlays.length > 0 && (
                        <div className="space-y-2 border-t border-zinc-800 pt-2">
                          {draft.fx_overlays.map((fx) => {
                            const controls = renderInlineFxParams(tr.index, fx);
                            if (!controls) return null;
                            return (
                              <div
                                key={fx.fx_type}
                                className="rounded-lg border border-emerald-500/25 bg-emerald-950/15 p-2 space-y-1.5"
                              >
                                <div className="text-[10px] font-bold text-emerald-300">
                                  {t('deck.fxParamsPrefix', { label: FX_LABEL_BY_TYPE[fx.fx_type] || fx.fx_type })}
                                </div>
                                {controls}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>

                    {/* Quick Cue, Trim, Entry Mode & Crossfader Controls */}
                    {(() => {
                      const prevTr = tr.index > 0 ? plan.transitions[tr.index - 1] : null;
                      const prevMode = prevTr?.track_b_entry_mode ?? 'transition_start';
                      const prevPostSwap = prevTr
                        ? prevTr.transition_bars <= 1
                          ? 1
                          : prevTr.transition_bars - Math.floor(prevTr.transition_bars / 2)
                        : 0;
                      const minCueOutBar = prevTr
                        ? prevMode === 'cue_in_at_swap'
                          ? prevTr.cue_in_bar + prevPostSwap
                          : prevMode === 'start_zero_at_swap'
                            ? 1 + prevPostSwap
                            : prevTr.cue_in_bar + prevTr.transition_bars
                        : 1;
                      const prevStartBar = prevTr
                        ? prevMode === 'start_zero_at_swap'
                          ? 1
                          : prevTr.cue_in_bar
                        : 1;
                      const playBarsA = Math.max(1, draft.cue_out_bar - prevStartBar);
                      const playSecA = Math.round((playBarsA * 4 * 60) / Math.max(60, tr.target_bpm));
                      const playMinStr = `${Math.floor(playSecA / 60)}:${String(playSecA % 60).padStart(2, '0')}`;
                      const canTrim32 = draft.cue_out_bar - 32 >= minCueOutBar + 16;
                      const showDropCutWarning =
                        draft.base_transition === 'drop_cut' &&
                        (draft.crossfader_speed === 'slow' ||
                          draft.crossfader_curve === 'linear' ||
                          draft.crossfader_curve === 'smooth_cosine');

                      return (
                        <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 space-y-2.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-zinc-300">{t('deck.cueOutTitle')}</span>
                            <span className="font-mono text-cyan-300">
                              Bar {draft.cue_out_bar} (~{playMinStr})
                            </span>
                          </div>
                          <div className="grid grid-cols-6 gap-1">
                            {[-32, -16, -8, -4, 4, 8].map((delta) => (
                              <button
                                key={delta}
                                type="button"
                                onClick={() =>
                                  updateDraft(tr.index, {
                                    cue_out_bar: Math.max(minCueOutBar, draft.cue_out_bar + delta),
                                  })
                                }
                                className="rounded-lg border border-zinc-800 bg-zinc-900 py-1 text-[11px] font-medium text-zinc-200 hover:border-cyan-500/50"
                              >
                                {delta > 0 ? `+${delta}` : `${delta}`}
                              </button>
                            ))}
                          </div>

                          <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                            <button
                              type="button"
                              disabled={isBusy || !canTrim32}
                              onClick={() =>
                                void handleApplyAndAudition(tr, {
                                  cue_out_bar: Math.max(minCueOutBar, draft.cue_out_bar - 32),
                                  notes: `Trimmed Track A 32 bars early at Bar ${Math.max(minCueOutBar, draft.cue_out_bar - 32)}`,
                                })
                              }
                              className="inline-flex items-center justify-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-500/20 disabled:opacity-35"
                            >
                              <Scissors className="h-3 w-3" />
                              {t('deck.trim32')}
                            </button>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                void handleApplyAndAudition(tr, {
                                  base_transition: 'virtual_extended_mix',
                                  fx_overlays: [
                                    { fx_type: 'filter_sweep', params: { direction: 'hpf_up' } },
                                    { fx_type: 'vocal_echo_out', params: { delay_beats: 0.75 } },
                                  ],
                                  transition_bars: 8,
                                  notes: 'Added Virtual Extended Mix / Outro for a clean blend',
                                })
                              }
                              className="inline-flex items-center justify-center gap-1 rounded-lg border border-violet-500/40 bg-violet-500/10 py-1.5 text-[11px] font-semibold text-violet-200 hover:bg-violet-500/20 disabled:opacity-35"
                            >
                              <Layers className="h-3 w-3" />
                              {t('deck.extOutro')}
                            </button>
                          </div>

                          {/* Track B Entry at Swap (R2) */}
                          <div className="border-t border-zinc-800/80 pt-2 space-y-1.5">
                            <div className="text-xs font-semibold text-zinc-300">
                              {t('deck.trackBEntryTitle')}
                            </div>
                            <div className="grid grid-cols-3 gap-1">
                              {TRACK_B_ENTRY_MODES.map((opt) => (
                                <button
                                  key={opt.value}
                                  type="button"
                                  onClick={() =>
                                    updateDraft(tr.index, { track_b_entry_mode: opt.value })
                                  }
                                  className={`rounded-lg px-1.5 py-1 text-[10px] font-medium leading-tight transition ${
                                    draft.track_b_entry_mode === opt.value
                                      ? 'bg-amber-400 text-zinc-950 font-semibold'
                                      : 'border border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                                  }`}
                                >
                                  {t(opt.labelKey)}
                                </button>
                              ))}
                            </div>
                            <p className="text-[10px] leading-snug text-zinc-400">
                              {draft.track_b_entry_mode === 'cue_in_at_swap'
                                ? t('deck.trackBEntryHintCueIn', { bar: draft.cue_in_bar })
                                : draft.track_b_entry_mode === 'start_zero_at_swap'
                                  ? t('deck.trackBEntryHintZero')
                                  : t('deck.trackBEntryHintStart')}
                            </p>
                          </div>

                          {/* Track B Cue-In Bar (R2) */}
                          <div className="border-t border-zinc-800/80 pt-2 space-y-1.5">
                            <div className="flex items-center justify-between text-xs">
                              <span className="font-semibold text-zinc-300">{t('deck.cueInTitle')}</span>
                              <span className="font-mono text-emerald-300">
                                Bar {draft.cue_in_bar}
                              </span>
                            </div>
                            <div className="grid grid-cols-7 gap-1">
                              {[-16, -8, -4, -1, 1, 4, 8].map((delta) => (
                                <button
                                  key={delta}
                                  type="button"
                                  onClick={() =>
                                    updateDraft(tr.index, {
                                      cue_in_bar: Math.max(1, draft.cue_in_bar + delta),
                                    })
                                  }
                                  className="rounded-lg border border-zinc-800 bg-zinc-900 py-1 text-[10px] font-medium text-zinc-200 hover:border-emerald-500/50"
                                >
                                  {delta > 0 ? `+${delta}` : `${delta}`}
                                </button>
                              ))}
                            </div>
                            {draft.track_b_entry_mode === 'start_zero_at_swap' && (
                              <p className="text-[10px] text-amber-300/90">
                                {t('deck.cueInZeroOverrideNote')}
                              </p>
                            )}
                          </div>

                          {/* Crossfader Curve & Speed (R3) */}
                          <div className="border-t border-zinc-800/80 pt-2 space-y-1.5">
                            <div className="text-xs font-semibold text-zinc-300">
                              {t('deck.crossfaderTitle')}
                            </div>
                            <div className="grid grid-cols-2 gap-1.5">
                              <label className="text-[10px] text-zinc-400">
                                {t('deck.xfSpeedLabel')}
                                <select
                                  value={draft.crossfader_speed}
                                  onChange={(e) =>
                                    updateDraft(tr.index, {
                                      crossfader_speed: e.target.value as CrossfaderSpeed,
                                    })
                                  }
                                  className="mt-0.5 w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
                                >
                                  {CROSSFADER_SPEEDS.map((sp) => (
                                    <option key={sp.value} value={sp.value}>
                                      {t(sp.labelKey)}
                                    </option>
                                  ))}
                                </select>
                              </label>
                              <label className="text-[10px] text-zinc-400">
                                {t('deck.xfCurveLabel')}
                                <select
                                  value={draft.crossfader_curve}
                                  onChange={(e) =>
                                    updateDraft(tr.index, {
                                      crossfader_curve: e.target.value as CrossfaderCurve,
                                    })
                                  }
                                  className="mt-0.5 w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-100"
                                >
                                  {CROSSFADER_CURVES.map((cv) => (
                                    <option key={cv.value} value={cv.value}>
                                      {t(cv.labelKey)}
                                    </option>
                                  ))}
                                </select>
                              </label>
                            </div>
                            <label className="flex items-center justify-between gap-2 text-[10px] text-zinc-400">
                              <span>{t('deck.xfBeatsLabel')}</span>
                              <input
                                type="text"
                                inputMode="decimal"
                                placeholder={t('deck.xfBeatsPlaceholder')}
                                value={draft.crossfader_beats_input}
                                onChange={(e) => {
                                  const raw = e.target.value.trim();
                                  if (raw !== '' && !/^\d*\.?\d*$/.test(raw)) return;
                                  updateDraft(tr.index, {
                                    crossfader_beats_input: raw,
                                    crossfader_beats: parseCrossfaderBeatsInput(raw),
                                  });
                                }}
                                onBlur={() => {
                                  const clamped = parseCrossfaderBeatsInput(draft.crossfader_beats_input);
                                  updateDraft(tr.index, {
                                    crossfader_beats: clamped,
                                    crossfader_beats_input: formatCrossfaderBeatsInput(clamped),
                                  });
                                }}
                                className="w-24 rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-right text-[11px] text-zinc-100"
                              />
                            </label>
                            {showDropCutWarning && (
                              <div className="flex items-start gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-200">
                                <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0 text-amber-400" />
                                <span>{t('deck.xfDropCutWarning')}</span>
                              </div>
                            )}
                          </div>

                          <div className="flex items-center justify-between pt-1 text-xs">
                            <span className="font-semibold text-zinc-300">{t('deck.transitionBars')}</span>
                            <div className="flex gap-1">
                              {[4, 8, 16, 32].map((bars) => (
                                <button
                                  key={bars}
                                  type="button"
                                  onClick={() => updateDraft(tr.index, { transition_bars: bars })}
                                  className={`rounded-lg px-2 py-1 text-[11px] font-semibold ${
                                    draft.transition_bars === bars
                                      ? 'bg-cyan-500 text-zinc-950'
                                      : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                                  }`}
                                >
                                  {bars}
                                </button>
                              ))}
                            </div>
                          </div>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => void handleApplyAndAudition(tr)}
                            className="mt-1 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 py-2 text-xs font-bold text-zinc-950 transition hover:bg-cyan-400 disabled:opacity-40"
                          >
                            <RefreshCw className={`h-3.5 w-3.5 ${isBusy ? 'animate-spin' : ''}`} />
                            {isBusy ? t('deck.renderingTransition') : t('deck.applyAndAudition')}
                          </button>
                        </div>
                      );
                    })()}
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}

      <QcPlotModal
        title={qcModal?.title || ''}
        qc={qcModal?.qc || null}
        plotUrl={qcModal?.plotUrl || null}
        onClose={() => setQcModal(null)}
      />
    </div>
  );
};
