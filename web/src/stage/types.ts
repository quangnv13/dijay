export type StageAspectPreset =
  | 'fill'
  | '16:9'
  | '21:9'
  | '32:9'
  | '3:1'
  | '4:1'
  | 'custom';

export type StageAlignY = 'top' | 'center' | 'bottom';

export type StageLayoutPreset =
  | 'auditorium_25_50_25'
  | 'wide_wings_30_40_30'
  | 'triple_equal'
  | 'panorama'
  | 'custom';

export type StageVisualStyle =
  | 'triple_rings'
  | 'horizon_spectrum'
  | 'cyber_vortex'
  | 'webgl_plasma_orb'
  | 'webgl_cyber_grid';

export function isWebGlStageStyle(style: StageVisualStyle): boolean {
  return style === 'webgl_plasma_orb' || style === 'webgl_cyber_grid';
}

export type StagePaletteId =
  | 'auto_camelot'
  | 'cyber_neon'
  | 'vinahouse_fire'
  | 'emerald_laser'
  | 'royal_gold'
  | 'ultraviolet_club'
  | 'monochrome_strobe'
  | 'custom';

export type StageLogoPlacement = 'center' | 'all' | 'wings' | 'hidden';

export type StageAudioSource = 'sync' | 'mic' | 'demo';

export interface StageZoneRect {
  x: number; // percentage 0..100
  y: number; // percentage 0..100
  w: number; // percentage 1..100
  h: number; // percentage 1..100
}

export interface StageZones {
  left: StageZoneRect;
  center: StageZoneRect;
  right: StageZoneRect;
}

export interface StageCustomColors {
  primary: string;
  secondary: string;
  accent: string;
}

export interface StageConfig {
  aspectPreset: StageAspectPreset;
  customAspectW: number;
  customAspectH: number;
  stageAlignY: StageAlignY;
  layoutPreset: StageLayoutPreset;
  zones: StageZones;
  gapPct: number;
  style: StageVisualStyle;
  paletteId: StagePaletteId;
  customColors: StageCustomColors;
  reactivity: number; // 0.3 .. 2.0
  depth: number; // 0.2 .. 1.8
  autoCycle: boolean;
  autoCycleBars: number;
  logoPlacement: StageLogoPlacement;
  logoScale: number; // 0.15 .. 1.0
  logoPulse: number; // 0 .. 1.0
  logoGlow: number; // 0 .. 1.0
  eventTitle: string;
  showNowPlaying: boolean;
  showCalibration: boolean;
  blackout: boolean;
  audioSource: StageAudioSource;
  demoBpm: number;
  syncOffsetMs: number; // -150 .. +150 ms lookahead/delay compensation for LED/PA sync
}

export interface StageConfigResponse {
  project_name: string | null;
  active_project?: string | null;
  config: StageConfig;
  logo_url: string | null;
}

export interface StageTelemetryFrame {
  type: 'telemetry';
  seq: number;
  ts: number;
  project: string;
  isPlaying: boolean;
  bpm: number;
  beatPhase: number;
  beatIndex: number;
  barNumber: number;
  bass: number;
  mid: number;
  high: number;
  rms: number;
  kickFlash: number;
  transitionIntensity: number;
  activeTransition: string | null;
  activeFxLabels: string[];
  activeTrackTitle: string;
  camelot: string | null;
  burstSignal: number;
  preAnalyzed?: boolean;
  bins: number[]; // 64 normalized bins 0..255
}

export interface StageCommandMessage {
  type: 'command';
  project?: string | null;
  patch?: Partial<StageConfig>;
  strobe?: boolean;
  triggerBurst?: boolean;
  logoUpdated?: boolean;
}

export interface StageStateSyncMessage {
  type: 'stage_state';
  project?: string | null;
  config: Partial<StageConfig>;
}

export const LAYOUT_PRESET_ZONES: Record<Exclude<StageLayoutPreset, 'custom'>, StageZones> = {
  auditorium_25_50_25: {
    left: { x: 0, y: 0, w: 25, h: 100 },
    center: { x: 25, y: 0, w: 50, h: 100 },
    right: { x: 75, y: 0, w: 25, h: 100 },
  },
  wide_wings_30_40_30: {
    left: { x: 0, y: 0, w: 30, h: 100 },
    center: { x: 30, y: 0, w: 40, h: 100 },
    right: { x: 70, y: 0, w: 30, h: 100 },
  },
  triple_equal: {
    left: { x: 0, y: 0, w: 33.33, h: 100 },
    center: { x: 33.33, y: 0, w: 33.34, h: 100 },
    right: { x: 66.67, y: 0, w: 33.33, h: 100 },
  },
  panorama: {
    left: { x: 0, y: 0, w: 33.33, h: 100 },
    center: { x: 33.33, y: 0, w: 33.34, h: 100 },
    right: { x: 66.67, y: 0, w: 33.33, h: 100 },
  },
};

export const ASPECT_PRESET_RATIOS: Record<Exclude<StageAspectPreset, 'fill' | 'custom'>, number> = {
  '16:9': 16 / 9,
  '21:9': 21 / 9,
  '32:9': 32 / 9,
  '3:1': 3 / 1,
  '4:1': 4 / 1,
};

export function resolveStageAspectRatio(config: StageConfig): number | null {
  if (config.aspectPreset === 'fill') return null;
  if (config.aspectPreset === 'custom') {
    const w = Math.max(1, Number(config.customAspectW) || 32);
    const h = Math.max(1, Number(config.customAspectH) || 9);
    return Math.max(0.5, Math.min(10, w / h));
  }
  return ASPECT_PRESET_RATIOS[config.aspectPreset] ?? null;
}

export const DEFAULT_STAGE_CONFIG: StageConfig = {
  aspectPreset: 'fill',
  customAspectW: 32,
  customAspectH: 9,
  stageAlignY: 'center',
  layoutPreset: 'auditorium_25_50_25',
  zones: {
    left: { x: 0, y: 0, w: 25, h: 100 },
    center: { x: 25, y: 0, w: 50, h: 100 },
    right: { x: 75, y: 0, w: 25, h: 100 },
  },
  gapPct: 0.6,
  style: 'triple_rings',
  paletteId: 'cyber_neon',
  customColors: {
    primary: '#00f0ff',
    secondary: '#ff00e5',
    accent: '#ffd600',
  },
  reactivity: 1.0,
  depth: 1.0,
  autoCycle: false,
  autoCycleBars: 32,
  logoPlacement: 'center',
  logoScale: 0.42,
  logoPulse: 0.55,
  logoGlow: 0.8,
  eventTitle: '',
  showNowPlaying: false,
  showCalibration: false,
  blackout: false,
  audioSource: 'sync',
  demoBpm: 136,
  syncOffsetMs: 35,
};

export const STAGE_STYLE_LIST: Array<{
  id: StageVisualStyle;
  hotkey: string;
}> = [
  { id: 'triple_rings', hotkey: '1' },
  { id: 'horizon_spectrum', hotkey: '2' },
  { id: 'cyber_vortex', hotkey: '3' },
  { id: 'webgl_plasma_orb', hotkey: '4' },
  { id: 'webgl_cyber_grid', hotkey: '5' },
];
