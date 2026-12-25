import type { StageCustomColors, StagePaletteId } from './types';

export interface ResolvedPalette {
  id: StagePaletteId;
  primary: string;
  secondary: string;
  accent: string;
  primaryRgb: [number, number, number];
  secondaryRgb: [number, number, number];
  accentRgb: [number, number, number];
  baseHue: number;
  accentHue: number;
}

export interface PalettePresetDef {
  id: StagePaletteId;
  swatches: [string, string, string];
}

export const STAGE_PALETTES: PalettePresetDef[] = [
  { id: 'cyber_neon', swatches: ['#00f0ff', '#ff00e5', '#3b82f6'] },
  { id: 'vinahouse_fire', swatches: ['#ff1e42', '#ff7a00', '#ffd600'] },
  { id: 'emerald_laser', swatches: ['#00ff85', '#00d1ff', '#a3e635'] },
  { id: 'royal_gold', swatches: ['#f5c542', '#fff4d2', '#d97706'] },
  { id: 'ultraviolet_club', swatches: ['#8b5cf6', '#f43f5e', '#38bdf8'] },
  { id: 'monochrome_strobe', swatches: ['#ffffff', '#cbd5e1', '#93c5fd'] },
  { id: 'auto_camelot', swatches: ['#22d3ee', '#e879f9', '#fbbf24'] },
  { id: 'custom', swatches: ['#00f0ff', '#ff00e5', '#ffd600'] },
];

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16) || 0;
    const g = parseInt(clean[1] + clean[1], 16) || 0;
    const b = parseInt(clean[2] + clean[2], 16) || 0;
    return [r, g, b];
  }
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16) || 0;
    const g = parseInt(clean.slice(2, 4), 16) || 0;
    const b = parseInt(clean.slice(4, 6), 16) || 0;
    return [r, g, b];
  }
  return [0, 240, 255];
}

export function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const hn = ((h % 360) + 360) % 360 / 360;
  const sn = Math.max(0, Math.min(1, s));
  const ln = Math.max(0, Math.min(1, l));
  if (sn === 0) {
    const v = Math.round(ln * 255);
    return [v, v, v];
  }
  const q = ln < 0.5 ? ln * (1 + sn) : ln + sn - ln * sn;
  const p = 2 * ln - q;
  const hue2rgb = (t: number) => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  return [
    Math.round(hue2rgb(hn + 1 / 3) * 255),
    Math.round(hue2rgb(hn) * 255),
    Math.round(hue2rgb(hn - 1 / 3) * 255),
  ];
}

export function rgbToHex(rgb: [number, number, number]): string {
  return (
    '#' +
    rgb
      .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
      .join('')
  );
}

function rgbToHue([r, g, b]: [number, number, number]): number {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  if (d === 0) return 190;
  let h = 0;
  if (max === rn) h = ((gn - bn) / d) % 6;
  else if (max === gn) h = (bn - rn) / d + 2;
  else h = (rn - gn) / d + 4;
  return (Math.round(h * 60) + 360) % 360;
}

export function rgbaStr(rgb: [number, number, number], alpha: number): string {
  const a = Math.max(0, Math.min(1, alpha));
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a.toFixed(3)})`;
}

export function camelotToHue(camelot: string | null | undefined): number {
  if (!camelot) return 188;
  const num = parseInt(camelot, 10);
  if (!Number.isFinite(num) || num < 1 || num > 12) return 188;
  return (180 + (num - 1) * 28) % 360;
}

export function resolveStagePalette(
  paletteId: StagePaletteId,
  customColors: StageCustomColors,
  camelot: string | null | undefined,
  transitionIntensity: number,
): ResolvedPalette {
  if (paletteId === 'auto_camelot') {
    const baseHue = camelotToHue(camelot);
    const secHue = transitionIntensity > 0.05 ? 312 : (baseHue + 125) % 360;
    const accHue = (baseHue + 52) % 360;
    const primaryRgb = hslToRgb(baseHue, 0.96, 0.56);
    const secondaryRgb = hslToRgb(secHue, 0.95, 0.58);
    const accentRgb = hslToRgb(accHue, 0.98, 0.62);
    return {
      id: 'auto_camelot',
      primary: rgbToHex(primaryRgb),
      secondary: rgbToHex(secondaryRgb),
      accent: rgbToHex(accentRgb),
      primaryRgb,
      secondaryRgb,
      accentRgb,
      baseHue,
      accentHue: secHue,
    };
  }

  let primary = customColors.primary;
  let secondary = customColors.secondary;
  let accent = customColors.accent;

  if (paletteId !== 'custom') {
    const preset = STAGE_PALETTES.find((p) => p.id === paletteId) ?? STAGE_PALETTES[0];
    [primary, secondary, accent] = preset.swatches;
  }

  const primaryRgb = hexToRgb(primary);
  const secondaryRgb = hexToRgb(secondary);
  const accentRgb = hexToRgb(accent);
  return {
    id: paletteId,
    primary,
    secondary,
    accent,
    primaryRgb,
    secondaryRgb,
    accentRgb,
    baseHue: rgbToHue(primaryRgb),
    accentHue: rgbToHue(secondaryRgb),
  };
}
