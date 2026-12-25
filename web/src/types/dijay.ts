export type SourceType = 'youtube' | 'soundcloud' | 'local';
export type SourceTier = 'lossless_verified' | 'high_320_verified' | 'lossy_stream';
export type StemPreset = 'pro_hybrid' | 'fast_demucs';
export type PlannerMode = 'peak_party' | 'harmonic_smooth';
export type MasteringProfile = 'pa_club' | 'youtube';
export type PlanSource = 'auto_script' | 'agent_director' | 'user_manual';

export type TrackBEntryMode =
  | 'transition_start'
  | 'cue_in_at_swap'
  | 'start_zero_at_swap';

export type CrossfaderCurve =
  | 'auto'
  | 'smooth_cosine'
  | 'equal_power'
  | 'linear'
  | 'fast_slam'
  | 'sharp_cut';

export type CrossfaderSpeed =
  | 'auto'
  | 'slow'
  | 'medium'
  | 'fast'
  | 'slam'
  | 'instant';

export type BaseTransitionType =
  | 'bass_swap'
  | 'drop_cut'
  | 'virtual_extended_mix'
  | 'vocal_bridge_mashup'
  | 'drop_to_breakdown';

export type FxOverlayType =
  | 'filter_sweep'
  | 'vocal_echo_out'
  | 'spiral_out'
  | 'loop_roll'
  | 'trans_gate'
  | 'riser_build'
  | 'reverb_wash'
  | 'vinyl_brake'
  | 'backspin'
  | 'pitch_riser'
  | 'pitched_snare_roll'
  | 'impact_downlifter'
  | 'long_dub_echo'
  | 'echo_freeze'
  | 'flanger_phaser'
  | 'bitcrush'
  | 'scratch_tone_play';

export type SamplerSoundType =
  | 'airhorn'
  | 'reggae_horn'
  | 'siren'
  | 'dub_siren'
  | 'police_siren'
  | 'laser_zap'
  | 'reverse_cymbal_crash'
  | 'vocal_drop'
  | 'hype_mc'
  | 'custom_wav';

export type SamplerAnchor = 'transition_start' | 'swap' | 'transition_end';

export interface SamplerEventSpec {
  sound: SamplerSoundType;
  anchor?: SamplerAnchor;
  beat_offset?: number;
  track_id?: string | null;
  bar?: number;
  beat?: number;
  transition_index?: number | null;
  gain_db?: number;
  wav_path?: string | null;
  pitch_semitones?: number;
  duration_beats?: number | null;
  snap_subdivision?: number | null;
  params?: Record<string, unknown>;
}

export interface SampleFileInfo {
  filename: string;
  wav_path: string;
  size_bytes: number;
  sample_rate_hz: number | null;
  channels: number | null;
  duration_sec: number | null;
  audio_url: string;
}

export type TrackStatus =
  | 'ingested'
  | 'audited'
  | 'decoded'
  | 'enhanced'
  | 'analyzed'
  | 'excluded'
  | 'ready';

export interface ProjectSummary {
  project_name: string;
  track_count: number;
  has_mix_plan: boolean;
  has_r3_report: boolean;
  last_export: ExportManifest | null;
  created_at: string;
  updated_at: string;
  root: string;
}

export interface TrackMeta {
  track_id: string;
  source_url_or_path: string;
  source_type: SourceType;
  extractor: string;
  format_id: string | null;
  acodec: string | null;
  abr_kbps: number | null;
  asr_hz: number | null;
  original_ext: string;
  title: string;
  uploader: string | null;
  duration_sec: number | null;
  sha256: string;
  raw_path: string;
  detected_external_download_links: string[];
  ingested_at: string;
}

export interface TrackAudit {
  track_id: string;
  sha256: string;
  source_type: SourceType;
  source_tier: SourceTier;
  needs_apollo: boolean;
  force_apollo: boolean;
  codec: string;
  container_ext: string;
  format_id: string | null;
  sample_rate_hz: number;
  channels: number;
  bit_depth: number;
  bitrate_kbps: number;
  duration_sec: number;
  spectral_cutoff_hz: number;
  integrated_lufs: number;
  lra_lu: number;
  true_peak_dbtp: number;
  hard_clip_ratio: number;
  hard_clip_events: number;
  hard_clip_samples: number;
  warning_clipping: boolean;
  warning_fake_lossless: boolean;
  warning_fake_320: boolean;
  warnings: string[];
  headroom_gain_db: number;
  decoded_true_peak_dbtp: number | null;
  decoded_sample_rate_hz: number | null;
  decoded_subtype: string | null;
  raw_path: string;
  decoded_path: string | null;
  spectrogram_path: string;
  audited_at: string;
}

export interface TrackView {
  track_id: string;
  title: string;
  status: TrackStatus;
  meta: TrackMeta;
  audit: TrackAudit | null;
  excluded: boolean;
  exclude_reason: string | null;
  has_apollo: boolean;
  has_stems: boolean;
  has_dossier: boolean;
  has_spectrogram: boolean;
  spectrogram_url: string | null;
  bpm: number | null;
  camelot: string | null;
  musical_key: string | null;
  energy_avg_db: number | null;
  energy_peak_db: number | null;
  warnings: string[];
}

export interface FxOverlaySpec {
  fx_type: FxOverlayType;
  params: Record<string, unknown>;
}

export interface TransitionSuggestion {
  id: string;
  label: string;
  category: string;
  source?: PlanSource;
  reason: string;
  base_transition: BaseTransitionType;
  fx_overlays: FxOverlaySpec[];
  transition_bars: number;
  cue_out_bar: number | null;
  cue_in_bar: number | null;
  track_b_entry_mode?: TrackBEntryMode | null;
  crossfader_curve?: CrossfaderCurve | null;
  crossfader_speed?: CrossfaderSpeed | null;
  crossfader_beats?: number | null;
}

export interface TransitionSpec {
  index: number;
  track_a_id: string;
  track_b_id: string;
  base_transition: BaseTransitionType;
  fx_overlays: FxOverlaySpec[];
  sampler_events?: SamplerEventSpec[];
  cue_out_bar: number;
  cue_in_bar: number;
  transition_bars: number;
  target_bpm: number;
  bpm_stretch_a_pct: number;
  bpm_stretch_b_pct: number;
  camelot_distance: number | null;
  notes: string;
  director_source?: PlanSource;
  hard_to_mix?: boolean;
  hard_to_mix_reason?: string;
  suggestions?: TransitionSuggestion[];
  track_b_entry_mode?: TrackBEntryMode;
  crossfader_curve?: CrossfaderCurve;
  crossfader_speed?: CrossfaderSpeed;
  crossfader_beats?: number | null;
}

export interface ExcludedTrackReport {
  track_id: string;
  title: string;
  source_url: string;
  bpm: number | null;
  bpm_delta_pct: number | null;
  reason: string;
}

export interface MixPlan {
  project_name: string;
  mode: PlannerMode;
  plan_source?: PlanSource;
  track_order: string[];
  transitions: TransitionSpec[];
  sampler_events?: SamplerEventSpec[];
  excluded_tracks: ExcludedTrackReport[];
  mastering_profile: MasteringProfile;
  reference_track_path: string | null;
  created_at: string;
  updated_at: string;
}

export interface R3FilterReport {
  project_name: string;
  mode: string;
  exclude_outliers: boolean;
  cluster_center_bpm: number | null;
  max_bpm_stretch_pct: number;
  target_bpm_range: [number, number] | number[];
  kept_tracks: Array<Record<string, unknown>>;
  excluded_tracks: ExcludedTrackReport[];
  warnings: string[];
  generated_at: string;
}

export interface PreviewMetadata {
  index: number;
  track_a_id: string;
  track_b_id: string;
  duration_sec: number;
  transition_start_sec: number;
  transition_end_sec: number;
  downbeat_times_sec: number[];
  wav_path: string;
  swap_sec?: number | null;
  xf_start_sec?: number | null;
  xf_end_sec?: number | null;
  track_b_entry_mode?: TrackBEntryMode | null;
}

export interface TransitionQCResult {
  index: number;
  track_a_id: string;
  track_b_id: string;
  beat_offset_ms: number;
  bass_clash_db: number;
  bass_swap_attenuation_db: number | null;
  vocal_clash_score: number;
  energy_dip_db: floatOrNumber;
  true_peak_dbtp: number;
  passed: boolean;
  issues: string[];
  preview_wav_path: string | null;
  preview_meta_path: string | null;
  plot_path: string | null;
}

type floatOrNumber = number;

export interface PreviewItem {
  index: number;
  stem: string;
  filename: string;
  size_bytes: number;
  meta: PreviewMetadata | null;
  qc: TransitionQCResult | null;
  has_plot: boolean;
  audio_url: string;
  plot_url: string | null;
}

export interface ExportManifest {
  project_name: string;
  profile: MasteringProfile;
  integrated_lufs: number;
  true_peak_dbtp: number;
  pa_wav_path: string;
  archive_flac_path: string;
  mp3_320_path: string | null;
  cue_path: string;
  tracklist_path: string;
  ab_pre_master_path: string | null;
  ab_post_master_path: string | null;
  exported_at: string;
}

export interface ExportFileInfo {
  filename: string;
  size_bytes: number;
  url: string;
}

export interface ExportStatusPayload {
  project_name: string;
  manifest: ExportManifest | null;
  tracklist_text: string | null;
  cue_text: string | null;
  files: ExportFileInfo[];
}

export interface JobSummary {
  job_id: string;
  project_name: string;
  job_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  stage: string;
  step?: string;
  message: string;
  error: string | null;
  created_at: string;
  updated_at: string;
  ws_url: string;
}

export interface JobProgressEvent {
  type: string;
  job_id: string;
  project_name?: string;
  job_type?: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'not_found';
  progress?: number;
  stage?: string;
  step?: string;
  message?: string;
  result?: unknown;
  error?: string | null;
  timestamp?: string;
}

export type DeckId = 'A' | 'B';

export interface LiveAudioSource {
  filename: string;
  label: string;
  url: string;
  size_bytes: number;
}

export interface LiveTimelineTrack {
  index: number;
  track_id: string;
  title: string;
  bpm: number;
  camelot: string | null;
  musical_key: string | null;
  deck: DeckId;
  entry_sec: number;
  solo_start_sec: number;
  end_sec: number;
  swap_sec?: number | null;
  xf_start_sec?: number | null;
  xf_end_sec?: number | null;
  track_b_entry_mode?: TrackBEntryMode;
}

export interface LiveTransitionWindow {
  index: number;
  track_a_id: string;
  track_b_id: string;
  track_a_title: string;
  track_b_title: string;
  from_deck: DeckId;
  to_deck: DeckId;
  start_sec: number;
  end_sec: number;
  base_transition: BaseTransitionType;
  fx_overlays: FxOverlaySpec[];
  sampler_events?: SamplerEventSpec[];
  target_bpm: number;
  transition_bars: number;
  camelot_distance: number | null;
  notes: string;
  cue_in_bar?: number;
  swap_sec?: number;
  track_b_entry_mode?: TrackBEntryMode;
  crossfader_curve?: CrossfaderCurve;
  crossfader_speed?: CrossfaderSpeed;
  crossfader_beats?: number | null;
  xf_start_sec?: number | null;
  xf_end_sec?: number | null;
  resolved_crossfader_curve?: CrossfaderCurve | string | null;
}

export interface LiveDeckPayload {
  project_name: string;
  ready: boolean;
  reason: string | null;
  audio_url: string | null;
  audio_sources: LiveAudioSource[];
  duration_sec: number;
  profile: MasteringProfile | null;
  integrated_lufs: number | null;
  true_peak_dbtp: number | null;
  timeline: LiveTimelineTrack[];
  transitions: LiveTransitionWindow[];
  sampler_events?: SamplerEventSpec[];
}

export type ProjectSyncScope = 'project' | 'plan' | 'previews' | 'samples' | 'export';

export interface AgentActivityState {
  active: boolean;
  status: 'running' | 'completed' | 'failed';
  tool: string;
  action: string;
  message: string;
  transition_index: number | null;
  started_at?: string;
  updated_at?: string;
  finished_at?: string;
  error?: string;
  seq?: number;
}

export interface ProjectEventMessage {
  type: 'connected' | 'project_changed' | 'agent_activity';
  project: string;
  scopes?: ProjectSyncScope[];
  activity?: AgentActivityState | null;
  timestamp?: string;
}
