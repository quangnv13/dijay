import { resolveStagePalette, rgbaStr, type ResolvedPalette } from './palettes';
import { isWebGlStageStyle, type StageConfig, type StageZoneRect } from './types';

export interface StageAudioSnapshot {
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
  activeTrackTitle: string;
  camelot: string | null;
  burstSignal: number;
  bins: Uint8Array; // length 64, 0..255
}

export interface PixelRect {
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
  minDim: number;
}

export interface ResolvedPixelZones {
  left: PixelRect;
  center: PixelRect;
  right: PixelRect;
  full: PixelRect;
  isPanorama: boolean;
}

interface StageShockwave {
  zoneIdx: 0 | 1 | 2 | -1; // -1 = full canvas
  startRadius: number;
  radius: number;
  maxRadius: number;
  speed: number;
  alpha: number;
  colorSlot: 0 | 1 | 2;
  lineWidth: number;
}

export interface StageEngineState {
  phase: number;
  tunnelOffset: number;
  smoothBass: number;
  smoothMid: number;
  smoothHigh: number;
  smoothRms: number;
  kickFlash: number;
  bassPunchTarget: number;
  bassPunch: number;
  prevBass: number;
  lastKickMs: number;
  lastBurstSeen: number;
  strobeFlash: number;
  smoothBins: Float32Array; // 64 temporally + spatially smoothed bins (0..1)
  shockwaves: StageShockwave[];
}

export function createStageEngineState(): StageEngineState {
  return {
    phase: 0,
    tunnelOffset: 0,
    smoothBass: 0,
    smoothMid: 0,
    smoothHigh: 0,
    smoothRms: 0,
    kickFlash: 0,
    bassPunchTarget: 0,
    bassPunch: 0,
    prevBass: 0,
    lastKickMs: 0,
    lastBurstSeen: 0,
    strobeFlash: 0,
    smoothBins: new Float32Array(64),
    shockwaves: [],
  };
}

function zoneToPixelRect(
  z: StageZoneRect,
  canvasW: number,
  canvasH: number,
  padX: number,
  padY: number,
): PixelRect {
  const rawX = (z.x / 100) * canvasW;
  const rawY = (z.y / 100) * canvasH;
  const rawW = (z.w / 100) * canvasW;
  const rawH = (z.h / 100) * canvasH;
  const x = rawX + padX;
  const y = rawY + padY;
  const w = Math.max(4, rawW - padX * 2);
  const h = Math.max(4, rawH - padY * 2);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    minDim: Math.min(w, h),
  };
}

export function resolvePixelZones(
  config: StageConfig,
  canvasW: number,
  canvasH: number,
): ResolvedPixelZones {
  const isPanorama = config.layoutPreset === 'panorama';
  const gapPx = isPanorama ? 0 : (Math.max(0, config.gapPct) / 100) * canvasW * 0.5;
  const left = zoneToPixelRect(config.zones.left, canvasW, canvasH, gapPx, 0);
  const center = zoneToPixelRect(config.zones.center, canvasW, canvasH, gapPx, 0);
  const right = zoneToPixelRect(config.zones.right, canvasW, canvasH, gapPx, 0);
  const full: PixelRect = {
    x: 0,
    y: 0,
    w: canvasW,
    h: canvasH,
    cx: canvasW * 0.5,
    cy: canvasH * 0.5,
    minDim: Math.min(canvasW, canvasH),
  };
  return { left, center, right, full, isPanorama };
}

function pickPaletteRgb(
  palette: ResolvedPalette,
  slot: 0 | 1 | 2,
): [number, number, number] {
  if (slot === 0) return palette.primaryRgb;
  if (slot === 1) return palette.secondaryRgb;
  return palette.accentRgb;
}

function clipZone(ctx: CanvasRenderingContext2D, rect: PixelRect, fn: () => void) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.w, rect.h);
  ctx.clip();
  fn();
  ctx.restore();
}

/**
 * Draw a silky closed quadratic spline curve through a loop of (x, y) points.
 */
function traceClosedSmoothCurve(
  ctx: CanvasRenderingContext2D,
  pts: Array<{ x: number; y: number }>,
) {
  const n = pts.length;
  if (n < 3) return;
  const firstMidX = (pts[n - 1].x + pts[0].x) * 0.5;
  const firstMidY = (pts[n - 1].y + pts[0].y) * 0.5;
  ctx.beginPath();
  ctx.moveTo(firstMidX, firstMidY);
  for (let i = 0; i < n; i++) {
    const curr = pts[i];
    const next = pts[(i + 1) % n];
    const midX = (curr.x + next.x) * 0.5;
    const midY = (curr.y + next.y) * 0.5;
    ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
  }
  ctx.closePath();
}

/**
 * Draw an open silky quadratic spline curve through (x, y) points.
 */
function traceOpenSmoothCurve(
  ctx: CanvasRenderingContext2D,
  pts: Array<{ x: number; y: number }>,
) {
  const n = pts.length;
  if (n < 2) return;
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < n - 1; i++) {
    const midX = (pts[i].x + pts[i + 1].x) * 0.5;
    const midY = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
  }
  ctx.lineTo(pts[n - 1].x, pts[n - 1].y);
}

/**
 * Dreamy velvet radial atmosphere backdrop — clean & soft, zero particle clutter.
 */
function drawSoftAtmosphere(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  state: StageEngineState,
  palette: ResolvedPalette,
  depthStrength: number,
) {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const driftX = Math.sin(state.phase * 0.25) * w * 0.06;
  const driftY = Math.cos(state.phase * 0.2) * h * 0.05;

  const bg = ctx.createRadialGradient(
    cx + driftX,
    cy + driftY,
    8,
    cx,
    cy,
    Math.max(w, h) * (0.58 + state.bassPunch * 0.14),
  );
  bg.addColorStop(
    0,
    rgbaStr(palette.primaryRgb, (0.065 + state.smoothBass * 0.08 + state.bassPunch * 0.06) * depthStrength),
  );
  bg.addColorStop(
    0.5,
    rgbaStr(palette.secondaryRgb, (0.025 + state.smoothMid * 0.04) * depthStrength),
  );
  bg.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
}

/**
 * Soft perspective floor grid receding smoothly into the horizon mist.
 */
function drawSoftFloorGrid(
  ctx: CanvasRenderingContext2D,
  rect: PixelRect,
  state: StageEngineState,
  palette: ResolvedPalette,
  depthStrength: number,
  horizonRatio = 0.56,
) {
  const horizonY = rect.y + rect.h * horizonRatio;
  const floorH = rect.y + rect.h - horizonY;
  if (floorH < 12) return;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  const rows = 9;
  const scroll = (state.tunnelOffset * 1.45) % 1;
  for (let i = 0; i < rows; i++) {
    const t = (i + scroll) / rows;
    const persp = Math.pow(t, 2.25);
    const y = horizonY + persp * floorH;
    const alpha = Math.sin(t * Math.PI * 0.92) * (0.16 + state.smoothBass * 0.16) * depthStrength;
    ctx.strokeStyle = rgbaStr(palette.primaryRgb, alpha);
    ctx.lineWidth = 0.8 + persp * 1.4;
    ctx.beginPath();
    ctx.moveTo(rect.x, y);
    ctx.lineTo(rect.x + rect.w, y);
    ctx.stroke();
  }

  const cols = 12;
  for (let i = -cols; i <= cols; i++) {
    const norm = i / cols;
    const topX = rect.cx + norm * rect.w * 0.15;
    const botX = rect.cx + norm * rect.w * 1.18;
    const alpha = (0.05 + (1 - Math.abs(norm)) * 0.12) * depthStrength;
    const grad = ctx.createLinearGradient(topX, horizonY, botX, rect.y + rect.h);
    grad.addColorStop(0, rgbaStr(palette.secondaryRgb, 0));
    grad.addColorStop(0.25, rgbaStr(palette.secondaryRgb, alpha));
    grad.addColorStop(1, rgbaStr(palette.primaryRgb, alpha * 0.4));
    ctx.strokeStyle = grad;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(topX, horizonY);
    ctx.lineTo(botX, rect.y + rect.h);
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * Style 1: TRIPLE RINGS ("3 Vòng Tròn Riêng Biệt")
 * Silky liquid-light rings: BIG hero center ring + 2 smaller side rings.
 * Smooth closed Bezier audio waves + velvety multi-pass bloom + elastic bass expansion.
 */
function drawSingleSilkyRing(
  ctx: CanvasRenderingContext2D,
  zone: PixelRect,
  zoneIndex: 0 | 1 | 2,
  baseRadius: number,
  smoothBins: Float32Array,
  state: StageEngineState,
  palette: ResolvedPalette,
  reactivity: number,
  depthStrength: number,
  transitionIntensity: number,
) {
  const isCenter = zoneIndex === 1;
  // Elastic bass-beat swell (plush & weighty, never jerky)
  const beatExpand =
    state.bassPunch * (isCenter ? 0.3 : 0.25) * reactivity +
    state.smoothBass * 0.1 * reactivity;
  const pulseRadius = baseRadius * (1 + beatExpand);

  const mainRgb = isCenter
    ? palette.primaryRgb
    : zoneIndex === 0
    ? palette.secondaryRgb
    : palette.accentRgb;
  const subRgb = isCenter ? palette.secondaryRgb : palette.primaryRgb;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  // Layer 1: Velvety volumetric glow halo
  const haloR = pulseRadius * 2.05;
  const halo = ctx.createRadialGradient(zone.cx, zone.cy, pulseRadius * 0.15, zone.cx, zone.cy, haloR);
  halo.addColorStop(0, rgbaStr(mainRgb, (0.14 + state.bassPunch * 0.22) * depthStrength));
  halo.addColorStop(0.45, rgbaStr(subRgb, (0.07 + state.smoothMid * 0.08) * depthStrength));
  halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(zone.cx, zone.cy, haloR, 0, Math.PI * 2);
  ctx.fill();

  // Layer 2: Soft recessed inner depth ring
  if (depthStrength > 0.25) {
    const innerR = pulseRadius * (0.72 - state.bassPunch * 0.05);
    ctx.beginPath();
    ctx.arc(zone.cx, zone.cy, innerR, 0, Math.PI * 2);
    ctx.strokeStyle = rgbaStr(subRgb, (0.14 + state.smoothBass * 0.16) * depthStrength);
    ctx.lineWidth = isCenter ? 5.5 : 3.8;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(zone.cx, zone.cy, innerR, 0, Math.PI * 2);
    ctx.strokeStyle = rgbaStr(subRgb, (0.34 + state.smoothBass * 0.24) * depthStrength);
    ctx.lineWidth = isCenter ? 1.6 : 1.2;
    ctx.stroke();
  }

  // Layer 3: Two silky closed Bezier liquid audio-reactive aura waves around the ring
  const segs = isCenter ? 48 : 36;
  const rotA = state.phase * (zoneIndex === 1 ? 0.14 : zoneIndex === 0 ? -0.18 : 0.18);
  const rotB = -rotA * 0.8 + 0.6;
  const outerPts: Array<{ x: number; y: number }> = [];
  const innerWavePts: Array<{ x: number; y: number }> = [];

  for (let i = 0; i < segs; i++) {
    const angA = (i / segs) * Math.PI * 2 + rotA;
    const angB = (i / segs) * Math.PI * 2 + rotB;
    const mirrorIdx = i < segs / 2 ? i : segs - i;
    const binIdx = Math.min(58, Math.floor((mirrorIdx / (segs / 2)) * 38) + (zoneIndex === 1 ? 1 : 4));
    const mag = Math.min(1.25, smoothBins[binIdx] * reactivity);
    const organic =
      Math.sin(angA * 3 + state.phase * 1.4) * 0.04 +
      Math.cos(angA * 5 - state.phase * 0.9) * 0.025;

    const rOut =
      pulseRadius *
      (1.03 + organic + mag * (isCenter ? 0.34 : 0.28) * (1 + state.bassPunch * 0.25 + transitionIntensity * 0.15));
    const rSub =
      pulseRadius *
      (0.98 - organic * 0.7 + mag * (isCenter ? 0.2 : 0.17));

    outerPts.push({
      x: zone.cx + Math.cos(angA) * rOut,
      y: zone.cy + Math.sin(angA) * rOut,
    });
    innerWavePts.push({
      x: zone.cx + Math.cos(angB) * rSub,
      y: zone.cy + Math.sin(angB) * rSub,
    });
  }

  // Outer liquid wave ribbon (soft wide bloom + glowing silk rim)
  traceClosedSmoothCurve(ctx, outerPts);
  const waveFill = ctx.createRadialGradient(
    zone.cx,
    zone.cy,
    pulseRadius * 0.88,
    zone.cx,
    zone.cy,
    pulseRadius * 1.48,
  );
  waveFill.addColorStop(0, rgbaStr(mainRgb, 0.02));
  waveFill.addColorStop(0.55, rgbaStr(mainRgb, 0.16 + state.bassPunch * 0.14));
  waveFill.addColorStop(1, rgbaStr(subRgb, 0.02));
  ctx.fillStyle = waveFill;
  ctx.fill();

  ctx.strokeStyle = rgbaStr(mainRgb, 0.28 + state.bassPunch * 0.2);
  ctx.lineWidth = (isCenter ? 9 : 6) + state.bassPunch * 4;
  ctx.stroke();

  ctx.strokeStyle = rgbaStr(mainRgb, 0.8 + state.bassPunch * 0.2);
  ctx.lineWidth = isCenter ? 2.2 : 1.6;
  ctx.stroke();

  // Secondary counter-flowing silk wave
  traceClosedSmoothCurve(ctx, innerWavePts);
  ctx.strokeStyle = rgbaStr(subRgb, 0.48 + state.smoothMid * 0.3);
  ctx.lineWidth = isCenter ? 1.8 : 1.3;
  ctx.stroke();

  // Layer 4: Plush glowing core ring (3 soft passes for creamy neon bloom)
  ctx.beginPath();
  ctx.arc(zone.cx, zone.cy, pulseRadius, 0, Math.PI * 2);
  ctx.strokeStyle = rgbaStr(mainRgb, 0.16 + state.bassPunch * 0.18);
  ctx.lineWidth = (isCenter ? 24 : 16) + state.bassPunch * 14;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(zone.cx, zone.cy, pulseRadius, 0, Math.PI * 2);
  ctx.strokeStyle = rgbaStr(mainRgb, 0.5 + state.bassPunch * 0.32);
  ctx.lineWidth = (isCenter ? 8 : 5.5) + state.bassPunch * 5;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(zone.cx, zone.cy, pulseRadius, 0, Math.PI * 2);
  ctx.strokeStyle = rgbaStr([255, 255, 255], 0.78 + state.bassPunch * 0.22);
  ctx.lineWidth = (isCenter ? 2.8 : 2.0) + state.bassPunch * 1.8;
  ctx.stroke();

  // Two ultra-clean orbiting silk arcs
  ctx.lineCap = 'round';
  for (let a = 0; a < 2; a++) {
    const start = state.phase * (zoneIndex === 1 ? -0.45 : 0.55) + a * Math.PI;
    const sweep = Math.PI * (0.28 + state.bassPunch * 0.12);
    ctx.beginPath();
    ctx.arc(zone.cx, zone.cy, pulseRadius * 1.14, start, start + sweep);
    ctx.strokeStyle = rgbaStr(palette.accentRgb, 0.48 + state.bassPunch * 0.34);
    ctx.lineWidth = isCenter ? 2.4 : 1.8;
    ctx.stroke();
  }

  ctx.restore();
}

function drawTripleRingsScene(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  smoothBins: Float32Array,
  state: StageEngineState,
  palette: ResolvedPalette,
  reactivity: number,
  depthStrength: number,
  transitionIntensity: number,
) {
  const centerBaseR = zones.center.minDim * 0.3;
  const wingBaseR = Math.min(
    zones.left.minDim * 0.24,
    zones.right.minDim * 0.24,
    centerBaseR * 0.6,
  );

  const list: Array<[PixelRect, 0 | 1 | 2, number]> = [
    [zones.left, 0, wingBaseR],
    [zones.center, 1, centerBaseR],
    [zones.right, 2, wingBaseR],
  ];

  for (const [z, idx, baseR] of list) {
    clipZone(ctx, z, () => {
      drawSingleSilkyRing(
        ctx,
        z,
        idx,
        baseR,
        smoothBins,
        state,
        palette,
        reactivity,
        depthStrength,
        transitionIntensity,
      );
    });
  }
}

/**
 * Style 2: PANORAMIC SPECTRUM HORIZON ("Phổ Sóng Toàn Cảnh")
 * Silky spline aurora spectrum waves + soft glowing reflection + elastic bass zoom/bounce.
 */
function drawHorizonSpectrumScene(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  smoothBins: Float32Array,
  state: StageEngineState,
  palette: ResolvedPalette,
  reactivity: number,
  depthStrength: number,
) {
  const { full } = zones;
  const horizonY = full.h * 0.56;
  const punchZoom = 1 + state.bassPunch * 0.13 * reactivity + state.smoothBass * 0.035;
  const verticalBoost = 1 + state.bassPunch * 0.4 * reactivity;

  ctx.save();
  ctx.translate(full.cx, horizonY);
  ctx.scale(punchZoom, punchZoom);
  ctx.translate(-full.cx, -horizonY);

  drawSoftFloorGrid(ctx, full, state, palette, depthStrength * 0.85, 0.56);

  ctx.globalCompositeOperation = 'lighter';

  // Soft horizon atmospheric glow ribbon
  const hGlow = ctx.createLinearGradient(0, horizonY - full.h * 0.24, 0, horizonY + full.h * 0.22);
  hGlow.addColorStop(0, 'rgba(0, 0, 0, 0)');
  hGlow.addColorStop(0.5, rgbaStr(palette.primaryRgb, 0.14 + state.bassPunch * 0.16));
  hGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = hGlow;
  ctx.fillRect(0, horizonY - full.h * 0.24, full.w, full.h * 0.46);

  // 3 depth-layered silky spline aurora mountains + soft mirror reflections
  const layers: Array<{
    scaleH: number;
    alpha: number;
    rgb: [number, number, number];
    yOffset: number;
    binShift: number;
    phaseMul: number;
  }> = [
    { scaleH: 0.46, alpha: 0.26 * depthStrength, rgb: palette.secondaryRgb, yOffset: -10, binShift: 6, phaseMul: 0.7 },
    { scaleH: 0.37, alpha: 0.52, rgb: palette.primaryRgb, yOffset: -3, binShift: 2, phaseMul: 1.0 },
    { scaleH: 0.27, alpha: 0.82, rgb: palette.accentRgb, yOffset: 0, binShift: 0, phaseMul: 1.3 },
  ];

  const halfCount = 34;
  const stepX = (full.w * 0.52) / halfCount;

  for (const layer of layers) {
    const upperPts: Array<{ x: number; y: number }> = [];
    const lowerPts: Array<{ x: number; y: number }> = [];

    for (let i = -halfCount; i <= halfCount; i++) {
      const distNorm = Math.abs(i) / halfCount;
      const binIdx = Math.min(
        60,
        layer.binShift + Math.floor(Math.pow(distNorm, 1.35) * (54 - layer.binShift)),
      );
      const mag = Math.min(1.3, smoothBins[binIdx] * reactivity);
      const gentleRipple =
        (Math.sin(distNorm * 7 - state.phase * 1.4 * layer.phaseMul) * 0.04 + 0.04) *
        (1 - distNorm * 0.6);
      const x = full.cx + i * stepX;
      const peakH = (mag + gentleRipple) * full.h * layer.scaleH * verticalBoost * (1 - distNorm * 0.25);
      upperPts.push({ x, y: horizonY + layer.yOffset - peakH });
      lowerPts.push({ x, y: horizonY - layer.yOffset + peakH * 0.44 });
    }

    // Upper smooth aurora ribbon
    ctx.beginPath();
    ctx.moveTo(upperPts[0].x, horizonY + layer.yOffset);
    traceOpenSmoothCurve(ctx, upperPts);
    ctx.lineTo(upperPts[upperPts.length - 1].x, horizonY + layer.yOffset);
    ctx.closePath();

    const grad = ctx.createLinearGradient(
      0,
      horizonY - full.h * layer.scaleH * verticalBoost,
      0,
      horizonY,
    );
    grad.addColorStop(0, rgbaStr(layer.rgb, layer.alpha * 0.72));
    grad.addColorStop(0.6, rgbaStr(layer.rgb, layer.alpha * 0.24));
    grad.addColorStop(1, rgbaStr(layer.rgb, 0.01));
    ctx.fillStyle = grad;
    ctx.fill();

    // Soft bloom stroke along crest
    ctx.beginPath();
    traceOpenSmoothCurve(ctx, upperPts);
    ctx.strokeStyle = rgbaStr(layer.rgb, layer.alpha * 0.35);
    ctx.lineWidth = 8 + state.bassPunch * 4;
    ctx.stroke();

    ctx.strokeStyle = rgbaStr(layer.rgb, Math.min(1, layer.alpha + 0.25));
    ctx.lineWidth = 1.8 + state.bassPunch * 1.1;
    ctx.stroke();

    // Soft mirrored reflection below horizon
    ctx.beginPath();
    ctx.moveTo(lowerPts[0].x, horizonY - layer.yOffset);
    traceOpenSmoothCurve(ctx, lowerPts);
    ctx.lineTo(lowerPts[lowerPts.length - 1].x, horizonY - layer.yOffset);
    ctx.closePath();

    const refGrad = ctx.createLinearGradient(
      0,
      horizonY,
      0,
      horizonY + full.h * layer.scaleH * 0.45 * verticalBoost,
    );
    refGrad.addColorStop(0, rgbaStr(layer.rgb, layer.alpha * 0.24));
    refGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = refGrad;
    ctx.fill();
  }

  // Silky glowing horizon beam (bloom + crisp white filament)
  ctx.strokeStyle = rgbaStr(palette.primaryRgb, 0.32 + state.bassPunch * 0.3);
  ctx.lineWidth = 10 + state.bassPunch * 8;
  ctx.beginPath();
  ctx.moveTo(0, horizonY);
  ctx.lineTo(full.w, horizonY);
  ctx.stroke();

  ctx.strokeStyle = rgbaStr([255, 255, 255], 0.65 + state.bassPunch * 0.35);
  ctx.lineWidth = 1.8 + state.bassPunch * 1.8;
  ctx.beginPath();
  ctx.moveTo(0, horizonY);
  ctx.lineTo(full.w, horizonY);
  ctx.stroke();

  ctx.restore();
}

/**
 * Style 3: CYBER VORTEX ("Đường Hầm 3D")
 * Ultra-smooth rounded glowing portals flying forward with silky fade-in/out & elastic bass zoom.
 */
function drawSingleTunnel(
  ctx: CanvasRenderingContext2D,
  zone: PixelRect,
  zoneIndex: 0 | 1 | 2,
  smoothBins: Float32Array,
  state: StageEngineState,
  palette: ResolvedPalette,
  reactivity: number,
  depthStrength: number,
) {
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  const ringCount = 15;
  const ctrlPtsCount = zoneIndex === 1 ? 12 : 10; // Smooth rounded soft-hex / soft-circle portals
  const maxR = Math.max(zone.w, zone.h) * 0.88;
  const scroll = state.tunnelOffset % 1;
  const bassZoom = 1 + state.bassPunch * 0.32 * reactivity + state.smoothBass * 0.12 * reactivity;

  // Draw far-to-near so nearer brighter rings layer smoothly over distant ones
  for (let i = ringCount - 1; i >= 0; i--) {
    const rawZ = (i + (1 - scroll)) / ringCount; // 0 (near) .. 1 (far)
    const z = Math.max(0.03, Math.min(1, rawZ));
    const persp = 1 / (z * 3.6 + 0.24);
    const radius = maxR * persp * 0.25 * bassZoom;

    // Silky smooth fade at both far vanishing point and very near camera edge (zero popping!)
    const farFade = Math.pow(1 - z, 1.5);
    const nearFade = Math.min(1, z / 0.14);
    const alpha = Math.min(
      0.92,
      farFade * nearFade * (0.58 + state.smoothMid * 0.4 + state.bassPunch * 0.32) * depthStrength,
    );
    if (alpha < 0.015) continue;

    const rot =
      state.phase * (zoneIndex === 1 ? 0.28 : zoneIndex === 0 ? -0.35 : 0.35) +
      z * 2.1 * depthStrength;
    const binIdx = Math.min(54, ((i * 3 + zoneIndex * 6) % 40) + 1);
    const wobble = smoothBins[binIdx] * 14 * reactivity * (1 - z) * (1 + state.bassPunch * 0.35);
    const rgb = i % 3 === 0 ? palette.primaryRgb : i % 3 === 1 ? palette.secondaryRgb : palette.accentRgb;

    const swayX = Math.sin(state.phase * 0.55 + z * 2.2) * zone.w * 0.035 * z;
    const swayY = Math.cos(state.phase * 0.45 + z * 1.9) * zone.h * 0.035 * z;
    const cx = zone.cx + swayX;
    const cy = zone.cy + swayY;

    const pts: Array<{ x: number; y: number }> = [];
    const lobeCount = zoneIndex === 1 ? 6 : 4;
    for (let s = 0; s < ctrlPtsCount; s++) {
      const ang = (s / ctrlPtsCount) * Math.PI * 2 + rot;
      const organicShape = Math.cos(ang * lobeCount - rot * 2) * (radius * 0.045 + wobble * 0.45);
      const r = radius + organicShape;
      pts.push({
        x: cx + Math.cos(ang) * r,
        y: cy + Math.sin(ang) * r,
      });
    }

    traceClosedSmoothCurve(ctx, pts);
    // Soft outer bloom pass
    const baseWidth = Math.max(1.0, (1 - z) * 3.8 + state.bassPunch * 2.2);
    ctx.strokeStyle = rgbaStr(rgb, alpha * 0.28);
    ctx.lineWidth = baseWidth * 3.4;
    ctx.stroke();

    // Crisp luminous ring core
    ctx.strokeStyle = rgbaStr(rgb, alpha);
    ctx.lineWidth = baseWidth;
    ctx.stroke();
  }

  // Dreamy vanishing core glow pulsing with bass
  const coreR = zone.minDim * (0.28 + state.bassPunch * 0.16);
  const core = ctx.createRadialGradient(zone.cx, zone.cy, 2, zone.cx, zone.cy, coreR);
  core.addColorStop(0, rgbaStr([255, 255, 255], 0.34 + state.bassPunch * 0.46));
  core.addColorStop(0.38, rgbaStr(palette.primaryRgb, 0.22 + state.bassPunch * 0.28));
  core.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = core;
  ctx.beginPath();
  ctx.arc(zone.cx, zone.cy, coreR, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function drawCyberVortexScene(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  smoothBins: Float32Array,
  state: StageEngineState,
  palette: ResolvedPalette,
  reactivity: number,
  depthStrength: number,
) {
  if (zones.isPanorama) {
    drawSingleTunnel(ctx, zones.full, 1, smoothBins, state, palette, reactivity, depthStrength);
    return;
  }
  const list: Array<[PixelRect, 0 | 1 | 2]> = [
    [zones.left, 0],
    [zones.center, 1],
    [zones.right, 2],
  ];
  for (const [z, idx] of list) {
    clipZone(ctx, z, () => {
      drawSingleTunnel(ctx, z, idx, smoothBins, state, palette, reactivity, depthStrength);
    });
  }
}

/**
 * Draw active kick / burst shockwaves — fast launch, silky ease-out deceleration toward edges.
 */
function drawShockwaves(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  state: StageEngineState,
  palette: ResolvedPalette,
  dt: number,
) {
  const centers: [PixelRect, PixelRect, PixelRect] = [zones.left, zones.center, zones.right];
  const frameScale = dt * 60;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let i = state.shockwaves.length - 1; i >= 0; i--) {
    const sw = state.shockwaves[i];
    const target = sw.zoneIdx === -1 ? zones.full : centers[sw.zoneIdx];
    const span = Math.max(1, sw.maxRadius - sw.startRadius);
    const progress = Math.max(0, Math.min(1, (sw.radius - sw.startRadius) / span));
    const easeOut = Math.pow(1 - progress, 2.0);
    const step = sw.speed * (0.08 + 0.92 * easeOut) * frameScale;
    sw.radius += step;
    sw.alpha *= Math.pow(0.962 - progress * 0.032, frameScale);
    if (sw.alpha < 0.012 || sw.radius >= sw.maxRadius) {
      state.shockwaves.splice(i, 1);
      continue;
    }
    const rgb = pickPaletteRgb(palette, sw.colorSlot);
    const curWidth = Math.max(0.8, sw.lineWidth * (1 - progress * 0.58));
    clipZone(ctx, target, () => {
      // Wide feathered outer halo
      ctx.beginPath();
      ctx.arc(target.cx, target.cy, sw.radius, 0, Math.PI * 2);
      ctx.strokeStyle = rgbaStr(rgb, sw.alpha * 0.16);
      ctx.lineWidth = curWidth * 5.2;
      ctx.stroke();

      // Medium soft glow
      ctx.beginPath();
      ctx.arc(target.cx, target.cy, sw.radius, 0, Math.PI * 2);
      ctx.strokeStyle = rgbaStr(rgb, sw.alpha * 0.42);
      ctx.lineWidth = curWidth * 2.2;
      ctx.stroke();

      // Delicate bright silk edge
      ctx.beginPath();
      ctx.arc(target.cx, target.cy, sw.radius, 0, Math.PI * 2);
      ctx.strokeStyle = rgbaStr([255, 255, 255], sw.alpha * 0.65);
      ctx.lineWidth = curWidth * 0.7;
      ctx.stroke();
    });
  }
  ctx.restore();
}

/**
 * Draw uploaded Logo on center / all 3 screens / wings with silky beat-pulse & neon glow.
 */
function drawLogoLayer(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  logoImage: HTMLImageElement | null,
  config: StageConfig,
  state: StageEngineState,
  palette: ResolvedPalette,
) {
  if (!logoImage || !logoImage.complete || logoImage.naturalWidth === 0) return;
  if (config.logoPlacement === 'hidden') return;

  const targets: Array<{ rect: PixelRect; sizeFactor: number }> = [];
  if (config.logoPlacement === 'center') {
    targets.push({ rect: zones.isPanorama ? zones.full : zones.center, sizeFactor: 1.0 });
  } else if (config.logoPlacement === 'all') {
    targets.push({ rect: zones.left, sizeFactor: 0.68 });
    targets.push({ rect: zones.center, sizeFactor: 1.0 });
    targets.push({ rect: zones.right, sizeFactor: 0.68 });
  } else if (config.logoPlacement === 'wings') {
    targets.push({ rect: zones.left, sizeFactor: 0.78 });
    targets.push({ rect: zones.right, sizeFactor: 0.78 });
  }

  const aspect = logoImage.naturalWidth / Math.max(1, logoImage.naturalHeight);
  const pulse =
    1 + (state.bassPunch * 0.18 + state.smoothBass * 0.08) * Math.max(0, config.logoPulse);

  for (const { rect, sizeFactor } of targets) {
    const maxBox = rect.minDim * config.logoScale * sizeFactor * pulse;
    let drawW = maxBox;
    let drawH = maxBox;
    if (aspect >= 1) {
      drawH = drawW / aspect;
    } else {
      drawW = drawH * aspect;
    }

    ctx.save();
    if (config.logoGlow > 0.02) {
      ctx.shadowColor = rgbaStr(palette.primaryRgb, Math.min(1, 0.55 + state.bassPunch * 0.45));
      ctx.shadowBlur = (20 + state.bassPunch * 36) * config.logoGlow;
    }
    ctx.drawImage(
      logoImage,
      rect.cx - drawW * 0.5,
      rect.cy - drawH * 0.5,
      drawW,
      drawH,
    );
    ctx.restore();
  }
}

/**
 * Optional Event Title & Now Playing ticker (defaults OFF for 100% clean LED output).
 */
function drawBrandingText(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  config: StageConfig,
  audio: StageAudioSnapshot,
  palette: ResolvedPalette,
) {
  const center = zones.isPanorama ? zones.full : zones.center;

  if (config.eventTitle.trim()) {
    const fontSize = Math.max(16, Math.round(center.minDim * 0.055));
    ctx.save();
    ctx.font = `900 ${fontSize}px system-ui, -apple-system, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.shadowColor = rgbaStr(palette.primaryRgb, 0.85);
    ctx.shadowBlur = 18;
    ctx.fillStyle = '#ffffff';
    ctx.fillText(config.eventTitle.trim().toUpperCase(), center.cx, center.y + center.h * 0.055);
    ctx.restore();
  }

  if (config.showNowPlaying && audio.activeTrackTitle) {
    const fontSize = Math.max(12, Math.round(center.minDim * 0.032));
    const label = `${audio.activeTrackTitle}  •  ${Math.round(audio.bpm || 132)} BPM`;
    ctx.save();
    ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.shadowColor = rgbaStr(palette.secondaryRgb, 0.75);
    ctx.shadowBlur = 12;
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fillText(label, center.cx, center.y + center.h - center.h * 0.045);
    ctx.restore();
  }
}

/**
 * LED Processor Calibration Grid (`G` key) for auditorium 3-screen mapping.
 */
function drawCalibrationGrid(
  ctx: CanvasRenderingContext2D,
  zones: ResolvedPixelZones,
  canvasW: number,
  canvasH: number,
) {
  const items: Array<{ rect: PixelRect; label: string; color: string }> = zones.isPanorama
    ? [{ rect: zones.full, label: 'PANORAMA FULL', color: '#00f0ff' }]
    : [
        { rect: zones.left, label: 'LEFT WING (L)', color: '#f43f5e' },
        { rect: zones.center, label: 'CENTER MAIN (C)', color: '#00f0ff' },
        { rect: zones.right, label: 'RIGHT WING (R)', color: '#a855f7' },
      ];

  ctx.save();
  for (const item of items) {
    const r = item.rect;
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 3;
    ctx.strokeRect(r.x + 1.5, r.y + 1.5, r.w - 3, r.h - 3);

    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(r.x, r.y);
    ctx.lineTo(r.x + r.w, r.y + r.h);
    ctx.moveTo(r.x + r.w, r.y);
    ctx.lineTo(r.x, r.y + r.h);
    ctx.stroke();

    ctx.strokeStyle = item.color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(r.cx - 28, r.cy);
    ctx.lineTo(r.cx + 28, r.cy);
    ctx.moveTo(r.cx, r.cy - 28);
    ctx.lineTo(r.cx, r.cy + 28);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(r.cx, r.cy, Math.min(r.w, r.h) * 0.16, 0, Math.PI * 2);
    ctx.stroke();

    const pillW = Math.min(r.w - 16, 220);
    const pillH = 44;
    ctx.fillStyle = 'rgba(0,0,0,0.82)';
    ctx.fillRect(r.cx - pillW / 2, r.y + 16, pillW, pillH);
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(r.cx - pillW / 2, r.y + 16, pillW, pillH);

    ctx.fillStyle = '#ffffff';
    ctx.font = '800 13px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(item.label, r.cx, r.y + 30);
    ctx.fillStyle = item.color;
    ctx.font = '600 11px ui-monospace, monospace';
    ctx.fillText(
      `${Math.round(r.w)}×${Math.round(r.h)}px  (${Math.round((r.w / canvasW) * 100)}%)`,
      r.cx,
      r.y + 47,
    );
  }

  ctx.fillStyle = 'rgba(0,0,0,0.85)';
  ctx.fillRect(14, canvasH - 36, 220, 24);
  ctx.fillStyle = '#22d3ee';
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(`OUTPUT: ${canvasW} × ${canvasH} px`, 22, canvasH - 24);
  ctx.restore();
}

/**
 * Main 60fps Stage Frame Renderer (Silky Temporal & Spatial Smoothing + Elastic Bass Response).
 */
export function renderStageFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  dt: number,
  config: StageConfig,
  audio: StageAudioSnapshot,
  state: StageEngineState,
  logoImage: HTMLImageElement | null,
  manualStrobe: boolean,
) {
  if (config.blackout) {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);
    if (config.showCalibration) {
      const zones = resolvePixelZones(config, w, h);
      drawCalibrationGrid(ctx, zones, w, h);
    }
    return;
  }

  const reactivity = Math.max(0.3, Math.min(2.0, config.reactivity));
  const depthStrength = Math.max(0.2, Math.min(1.8, config.depth));
  const frameScale = dt * 60;

  // 1. Frame-rate-independent silky audio envelope smoothing
  const bassLerp = 1 - Math.pow(0.76, frameScale);
  const midLerp = 1 - Math.pow(0.82, frameScale);
  const highLerp = 1 - Math.pow(0.84, frameScale);
  state.smoothBass += (audio.bass - state.smoothBass) * bassLerp;
  state.smoothMid += (audio.mid - state.smoothMid) * midLerp;
  state.smoothHigh += (audio.high - state.smoothHigh) * highLerp;
  state.smoothRms += (audio.rms - state.smoothRms) * midLerp;

  // 2. Smooth 64-bin FFT (fast attack / silky decay + 3-tap spatial blur) for liquid curves
  const sb = state.smoothBins;
  const attackRate = 1 - Math.pow(0.62, frameScale);
  const releaseRate = 1 - Math.pow(0.88, frameScale);
  for (let i = 0; i < 64; i++) {
    const prev = (audio.bins[Math.max(0, i - 1)] || 0) / 255;
    const curr = (audio.bins[i] || 0) / 255;
    const next = (audio.bins[Math.min(63, i + 1)] || 0) / 255;
    const blurred = prev * 0.22 + curr * 0.56 + next * 0.22;
    const rate = blurred > sb[i] ? attackRate : releaseRate;
    sb[i] += (blurred - sb[i]) * rate;
  }

  const bassDelta = audio.bass - state.prevBass;
  state.prevBass = audio.bass;

  const zones = resolvePixelZones(config, w, h);
  const webglMode = isWebGlStageStyle(config.style);

  // 3. Kick & bass-beat detection with elastic attack-release punch envelope
  const nowMs = performance.now();
  const beatHit =
    audio.isPlaying &&
    ((bassDelta > 0.072 && audio.bass > 0.36) ||
      audio.kickFlash > 0.64 ||
      (audio.beatPhase < 0.085 && audio.bass > 0.32));

  if (beatHit && nowMs - state.lastKickMs > 175) {
    state.lastKickMs = nowMs;
    state.kickFlash = 1.0;
    state.bassPunchTarget = 1.0;

    if (!webglMode && state.shockwaves.length < 22) {
      if (config.style === 'triple_rings') {
        const centerBaseR = zones.center.minDim * 0.3;
        const wingBaseR = Math.min(
          zones.left.minDim * 0.24,
          zones.right.minDim * 0.24,
          centerBaseR * 0.6,
        );
        for (const zIdx of [0, 1, 2] as const) {
          const z = zIdx === 0 ? zones.left : zIdx === 1 ? zones.center : zones.right;
          const startR = zIdx === 1 ? centerBaseR * 1.03 : wingBaseR * 1.03;
          const slot = (zIdx === 1 ? 0 : zIdx === 0 ? 1 : 2) as 0 | 1 | 2;
          const maxR = Math.hypot(z.w * 0.5, z.h * 0.5) * 1.06;
          const baseSpeed = (maxR - startR) * 0.072;
          state.shockwaves.push({
            zoneIdx: zIdx,
            startRadius: startR,
            radius: startR,
            maxRadius: maxR,
            speed: baseSpeed,
            alpha: zIdx === 1 ? 0.88 : 0.7,
            colorSlot: slot,
            lineWidth: zIdx === 1 ? 4.4 : 3.0,
          });
          state.shockwaves.push({
            zoneIdx: zIdx,
            startRadius: startR * 0.92,
            radius: startR * 0.92,
            maxRadius: maxR * 0.94,
            speed: baseSpeed * 0.76,
            alpha: zIdx === 1 ? 0.48 : 0.36,
            colorSlot: 2,
            lineWidth: zIdx === 1 ? 2.1 : 1.5,
          });
        }
      } else {
        const startR = zones.full.minDim * 0.14;
        const maxR = Math.max(w, h) * 0.62;
        state.shockwaves.push({
          zoneIdx: -1,
          startRadius: startR,
          radius: startR,
          maxRadius: maxR,
          speed: (maxR - startR) * 0.068,
          alpha: 0.72,
          colorSlot: 0,
          lineWidth: 3.6 + state.smoothBass * 2.4,
        });
      }
    }
  }

  // Smooth elastic bassPunch curve (soft ~50ms attack, velvety release)
  state.bassPunchTarget *= Math.pow(0.84, frameScale);
  const punchChase = state.bassPunchTarget > state.bassPunch
    ? 1 - Math.pow(0.54, frameScale)
    : 1 - Math.pow(0.86, frameScale);
  state.bassPunch += (state.bassPunchTarget - state.bassPunch) * punchChase;
  state.kickFlash *= Math.pow(0.86, frameScale);

  if (audio.burstSignal !== state.lastBurstSeen) {
    state.lastBurstSeen = audio.burstSignal;
    state.kickFlash = 1.0;
    state.bassPunchTarget = 1.15;
    state.strobeFlash = 0.48;
    if (!webglMode) {
      for (const zIdx of [0, 1, 2] as const) {
        const z = zIdx === 0 ? zones.left : zIdx === 1 ? zones.center : zones.right;
        const startR = z.minDim * 0.12;
        const maxR = Math.hypot(z.w * 0.5, z.h * 0.5) * 1.1;
        state.shockwaves.push({
          zoneIdx: zIdx,
          startRadius: startR,
          radius: startR,
          maxRadius: maxR,
          speed: (maxR - startR) * 0.082,
          alpha: 0.92,
          colorSlot: 2,
          lineWidth: 4.5,
        });
      }
    }
  }

  // Smooth phase progression
  const bpmFactor = Math.max(0.65, Math.min(1.5, (audio.bpm || 132) / 132));
  state.phase +=
    dt * (0.95 + state.smoothBass * 1.65 * reactivity + audio.transitionIntensity * 1.2) * bpmFactor;
  state.tunnelOffset +=
    dt * (0.34 + state.smoothBass * 0.95 * reactivity + state.bassPunch * 0.62 + audio.transitionIntensity * 0.7) * bpmFactor;

  const palette = resolveStagePalette(
    config.paletteId,
    config.customColors,
    audio.camelot,
    audio.transitionIntensity,
  );

  if (webglMode) {
    // Transparent overlay canvas over the Three.js WebGL canvas
    ctx.clearRect(0, 0, w, h);
  } else {
    // Creamy motion trail on pure #000000 LED black
    const trailAlpha = config.style === 'cyber_vortex' ? 0.2 : 0.24;
    ctx.fillStyle = `rgba(0, 0, 0, ${trailAlpha})`;
    ctx.fillRect(0, 0, w, h);

    drawSoftAtmosphere(ctx, w, h, state, palette, depthStrength);

    if (config.style === 'horizon_spectrum') {
      drawHorizonSpectrumScene(
        ctx,
        zones,
        state.smoothBins,
        state,
        palette,
        reactivity,
        depthStrength,
      );
    } else if (config.style === 'cyber_vortex') {
      drawCyberVortexScene(
        ctx,
        zones,
        state.smoothBins,
        state,
        palette,
        reactivity,
        depthStrength,
      );
    } else {
      drawTripleRingsScene(
        ctx,
        zones,
        state.smoothBins,
        state,
        palette,
        reactivity,
        depthStrength,
        audio.transitionIntensity,
      );
    }

    drawShockwaves(ctx, zones, state, palette, dt);
  }

  // Crisp pure-black gap masks between screens when in 3-screen mode
  if (!zones.isPanorama && config.gapPct > 0.05) {
    ctx.fillStyle = '#000000';
    const lRight = zones.left.x + zones.left.w;
    if (zones.center.x > lRight) {
      ctx.fillRect(lRight, 0, zones.center.x - lRight, h);
    }
    const cRight = zones.center.x + zones.center.w;
    if (zones.right.x > cRight) {
      ctx.fillRect(cRight, 0, zones.right.x - cRight, h);
    }
  }

  // Logo & Branding Layer
  drawLogoLayer(ctx, zones, logoImage, config, state, palette);
  drawBrandingText(ctx, zones, config, audio, palette);

  // Strobe Flash
  if (manualStrobe) {
    const strobeOn = Math.floor(performance.now() / 42) % 2 === 0;
    if (strobeOn) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
      ctx.fillRect(0, 0, w, h);
    }
  } else if (state.strobeFlash > 0.02) {
    ctx.fillStyle = `rgba(255, 255, 255, ${(state.strobeFlash * 0.36).toFixed(3)})`;
    ctx.fillRect(0, 0, w, h);
    state.strobeFlash *= Math.pow(0.82, frameScale);
  }

  if (config.showCalibration) {
    drawCalibrationGrid(ctx, zones, w, h);
  }
}
