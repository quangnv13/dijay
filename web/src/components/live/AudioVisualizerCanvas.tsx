import React, { useEffect, useRef } from 'react';
import type { LiveDeckState } from '../../live/choreography';

export type VisualizerMode = 'eq' | 'nebula' | 'spectrum' | 'vortex';

export interface AudioMetrics {
  bass: number; // 0..1 (smoothed for deck UI)
  mid: number; // 0..1
  high: number; // 0..1
  rms: number; // 0..1
  kickFlash: number; // 0..1
  rawBass?: number; // 0..1 unsmoothed instant sub-bass for zero-lag Stage LED sync
  rawMid?: number;
  rawHigh?: number;
  instantKick?: number; // 1.0 on exact kick onset frame, else 0
}

export interface StageLookaheadVisual {
  active: boolean;
  bass: number;
  mid: number;
  high: number;
  kickSeq: number; // increments on each exact pre-analyzed kick onset
  bins: number[]; // 64 bins 0..255
}

interface Props {
  analyser: AnalyserNode | null;
  mode: VisualizerMode;
  isPlaying: boolean;
  deckStateRef: React.MutableRefObject<LiveDeckState>;
  metricsRef: React.MutableRefObject<AudioMetrics>;
  burstSignalRef: React.MutableRefObject<number>;
  stageFftRef?: React.MutableRefObject<number[]>;
  lookaheadRef?: React.MutableRefObject<StageLookaheadVisual | null>;
}

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  hueOffset: number;
  life: number;
}

interface Shockwave {
  radius: number;
  maxRadius: number;
  alpha: number;
  hue: number;
  lineWidth: number;
}

function camelotToHue(camelot: string | null | undefined): number {
  if (!camelot) return 188;
  const num = parseInt(camelot, 10);
  if (!Number.isFinite(num) || num < 1 || num > 12) return 188;
  // Map Camelot 1..12 around vibrant club neon hues
  return (180 + (num - 1) * 28) % 360;
}

export const AudioVisualizerCanvas: React.FC<Props> = ({
  analyser,
  mode,
  isPlaying,
  deckStateRef,
  metricsRef,
  burstSignalRef,
  stageFftRef,
  lookaheadRef,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const modeRef = useRef<VisualizerMode>(mode);
  const playingRef = useRef<boolean>(isPlaying);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  useEffect(() => {
    playingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let freqData = new Uint8Array(analyser ? analyser.frequencyBinCount : 512);
    let timeData = new Uint8Array(analyser ? analyser.fftSize : 1024);

    const particles: Particle[] = Array.from({ length: 72 }, () => ({
      x: Math.random(),
      y: Math.random(),
      vx: (Math.random() - 0.5) * 0.0022,
      vy: (Math.random() - 0.5) * 0.0022,
      size: 1.2 + Math.random() * 2.6,
      hueOffset: (Math.random() - 0.5) * 70,
      life: 0.4 + Math.random() * 0.6,
    }));

    const shockwaves: Shockwave[] = [];
    let prevBass = 0;
    let lastBurstSeen = burstSignalRef.current;
    let lastLookaheadKickSeq = lookaheadRef?.current?.kickSeq ?? 0;
    let smoothBass = 0;
    let smoothMid = 0;
    let smoothHigh = 0;
    let smoothRms = 0;
    let kickFlash = 0;
    let phase = 0;
    let lastDrawTs = performance.now();

    // Classic Pro-Audio Vertical EQ bar state (56 bars left-to-right + gravity peak-hold caps)
    const EQ_BARS = 56;
    const eqLevels = new Float32Array(EQ_BARS);
    const eqPeaks = new Float32Array(EQ_BARS);
    const eqPeakHold = new Float32Array(EQ_BARS);
    const eqPeakVel = new Float32Array(EQ_BARS);

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(rect.width * dpr));
      const h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    const draw = () => {
      rafId = window.requestAnimationFrame(draw);
      const nowTs = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (nowTs - lastDrawTs) / 1000));
      lastDrawTs = nowTs;

      const w = canvas.width;
      const h = canvas.height;
      const cx = w * 0.5;
      const cy = h * 0.5;
      const st = deckStateRef.current;

      // Sample audio FFT or gentle idle wave
      let rawBass = 0;
      let rawMid = 0;
      let rawHigh = 0;
      let rawRms = 0;

      if (analyser && playingRef.current) {
        if (freqData.length !== analyser.frequencyBinCount) {
          freqData = new Uint8Array(analyser.frequencyBinCount);
        }
        if (timeData.length !== analyser.fftSize) {
          timeData = new Uint8Array(analyser.fftSize);
        }
        analyser.getByteFrequencyData(freqData);
        analyser.getByteTimeDomainData(timeData);

        const binCount = freqData.length;
        const sr = analyser.context?.sampleRate || 44100;
        const hzPerBin = sr / Math.max(1, analyser.fftSize);
        // Exact Hz-based bands: 25-115 Hz isolates pure Sub-Bass & Kick punch
        const bassEnd = Math.min(binCount, Math.max(3, Math.round(115 / hzPerBin) + 1));
        const midEnd = Math.min(binCount, Math.max(bassEnd + 4, Math.round(2100 / hzPerBin)));
        const highEnd = Math.min(binCount, Math.max(midEnd + 8, Math.round(8500 / hzPerBin)));

        let bSum = 0;
        for (let i = 1; i < bassEnd; i++) bSum += freqData[i];
        rawBass = bSum / Math.max(1, (bassEnd - 1) * 255);

        let mSum = 0;
        for (let i = bassEnd; i < midEnd; i++) mSum += freqData[i];
        rawMid = mSum / Math.max(1, (midEnd - bassEnd) * 255);

        let hSum = 0;
        for (let i = midEnd; i < highEnd; i++) hSum += freqData[i];
        rawHigh = hSum / Math.max(1, (highEnd - midEnd) * 255);

        let sqSum = 0;
        for (let i = 0; i < timeData.length; i += 2) {
          const v = (timeData[i] - 128) / 128;
          sqSum += v * v;
        }
        rawRms = Math.min(1, Math.sqrt(sqSum / (timeData.length / 2)) * 2.1);
      } else if (playingRef.current) {
        // Fallback synthetic beat pulse if AnalyserNode not yet attached
        const beatKick = Math.pow(Math.max(0, 1 - st.beatPhase * 2.6), 2);
        rawBass = 0.25 + 0.55 * beatKick;
        rawMid = 0.22 + 0.25 * Math.sin(phase * 1.9);
        rawHigh = 0.15 + 0.2 * Math.cos(phase * 3.1);
        rawRms = 0.3 + 0.4 * beatKick;
        for (let i = 0; i < freqData.length; i++) {
          const norm = i / freqData.length;
          freqData[i] = Math.floor(
            Math.max(0, Math.min(255, (1 - norm) * 180 * rawBass + 45 * Math.sin(i * 0.2 + phase * 4))),
          );
        }
      } else {
        // Idle ambient breathing
        rawBass = 0.06 + 0.03 * Math.sin(phase * 0.8);
        rawMid = 0.05;
        rawHigh = 0.04;
        rawRms = 0.05;
        freqData.fill(0);
      }

      const bassDelta = rawBass - prevBass;
      prevBass = rawBass;
      let instantKick = bassDelta > 0.085 && rawBass > 0.44 ? 1.0 : 0;

      // Export 64-bin downsampled live FFT for Stage LED / Live Jam blending
      if (stageFftRef) {
        const out = stageFftRef.current;
        if (out.length !== 64) {
          stageFftRef.current = new Array<number>(64).fill(0);
        }
        const dst = stageFftRef.current;
        const maxSpan = Math.max(64, Math.floor(freqData.length * 0.48));
        for (let i = 0; i < 64; i++) {
          const binIdx = Math.min(
            freqData.length - 1,
            Math.floor(Math.pow(i / 64, 1.45) * maxSpan) + 1,
          );
          dst[i] = freqData[binIdx] || 0;
        }
      }

      // Shared Pre-Analyzed Lookahead Sync: lock LiveDeck visualizer 1:1 with Stage LED
      const la = lookaheadRef?.current;
      const useLookahead = Boolean(la && la.active && playingRef.current);

      if (useLookahead && la) {
        // 0ms fast attack + silky release matching Stage LED renderers
        smoothBass += (la.bass - smoothBass) * (la.bass > smoothBass ? 0.78 : 0.18);
        smoothMid += (la.mid - smoothMid) * (la.mid > smoothMid ? 0.62 : 0.16);
        smoothHigh += (la.high - smoothHigh) * (la.high > smoothHigh ? 0.62 : 0.16);
        const laRms = Math.min(1, la.bass * 0.5 + la.mid * 0.35 + la.high * 0.15);
        smoothRms += (laRms - smoothRms) * 0.25;

        if (la.kickSeq !== lastLookaheadKickSeq) {
          lastLookaheadKickSeq = la.kickSeq;
          kickFlash = 1.0;
          shockwaves.push({
            radius: Math.min(w, h) * 0.08,
            maxRadius: Math.max(w, h) * 0.62,
            alpha: 0.88,
            hue: st.activeTransition
              ? 305
              : camelotToHue(st.deckA.isOnAir ? st.deckA.track?.camelot : st.deckB.track?.camelot),
            lineWidth: 3.5 + la.bass * 4.0,
          });
        }
        kickFlash *= 0.85;

        // Map lookahead 64-bin spectrum into freqData so Nebula/Spectrum/Vortex bars stay in exact sync
        if (la.bins.length === 64) {
          const maxSpan = Math.max(64, Math.floor(freqData.length * 0.48));
          for (let i = 0; i < maxSpan; i++) {
            const norm = i / maxSpan;
            const srcIdx = Math.min(63, Math.floor(Math.pow(norm, 1 / 1.45) * 64));
            freqData[i + 1] = la.bins[srcIdx] || 0;
          }
        }
      } else {
        smoothBass += (rawBass - smoothBass) * (rawBass > smoothBass ? 0.72 : 0.2);
        smoothMid = smoothMid * 0.78 + rawMid * 0.22;
        smoothHigh = smoothHigh * 0.8 + rawHigh * 0.2;
        smoothRms = smoothRms * 0.75 + rawRms * 0.25;

        if (instantKick > 0.5) {
          kickFlash = 1.0;
          shockwaves.push({
            radius: Math.min(w, h) * 0.08,
            maxRadius: Math.max(w, h) * 0.58,
            alpha: 0.75,
            hue: st.activeTransition
              ? 305
              : camelotToHue(st.deckA.isOnAir ? st.deckA.track?.camelot : st.deckB.track?.camelot),
            lineWidth: 2.5 + rawBass * 3.5,
          });
        }
        kickFlash *= 0.86;
      }

      // Manual FX pad visual burst
      if (burstSignalRef.current !== lastBurstSeen) {
        lastBurstSeen = burstSignalRef.current;
        instantKick = 1.0;
        kickFlash = 1.0;
        shockwaves.push({
          radius: Math.min(w, h) * 0.05,
          maxRadius: Math.max(w, h) * 0.72,
          alpha: 0.95,
          hue: (190 + Math.random() * 140) % 360,
          lineWidth: 5,
        });
      }

      metricsRef.current = {
        bass: smoothBass,
        mid: smoothMid,
        high: smoothHigh,
        rms: smoothRms,
        kickFlash,
        rawBass,
        rawMid,
        rawHigh,
        instantKick,
      };

      phase += 0.016 + smoothBass * 0.05 + st.transitionMoodIntensity * 0.03;

      const activeCamelot = st.deckA.levelWeight >= st.deckB.levelWeight
        ? st.deckA.track?.camelot
        : st.deckB.track?.camelot;
      const baseHue = camelotToHue(activeCamelot);
      const accentHue = st.activeTransition ? 312 : (baseHue + 125) % 360;

      const activeMode = modeRef.current;

      // Clean Classic Pro-Audio Vertical Bar EQ (Left -> Right, Gravity Peak-Hold Caps, zero clutter)
      if (activeMode === 'eq') {
        ctx.fillStyle = '#06070d';
        ctx.fillRect(0, 0, w, h);

        const padX = Math.max(10, Math.round(w * 0.014));
        const padTop = Math.max(10, Math.round(h * 0.1));
        const padBot = Math.max(8, Math.round(h * 0.06));
        const usableW = Math.max(1, w - padX * 2);
        const usableH = Math.max(1, h - padTop - padBot);
        const baseY = h - padBot;

        // Subtle horizontal dB reference lines
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
        ctx.lineWidth = 1;
        for (let g = 1; g <= 4; g++) {
          const gy = Math.round(padTop + (usableH * g) / 5) + 0.5;
          ctx.beginPath();
          ctx.moveTo(padX, gy);
          ctx.lineTo(w - padX, gy);
          ctx.stroke();
        }

        const slotW = usableW / EQ_BARS;
        const barW = Math.max(2, slotW * 0.72);
        const xOffset = (slotW - barW) * 0.5;
        const segStep = Math.max(4, Math.round(usableH / 26));
        const segH = Math.max(2, segStep - Math.max(1, Math.round(segStep * 0.28)));
        const peakCapH = Math.max(2.5, segH);

        const frameScale = dt * 60;
        const riseRate = 1 - Math.pow(0.32, frameScale);
        const fallRate = 1 - Math.pow(0.84, frameScale);

        // Shared vertical LED meter gradient (bottom emerald/cyan -> upper amber -> top red)
        const barGrad = ctx.createLinearGradient(0, baseY, 0, padTop);
        barGrad.addColorStop(0.0, '#06b6d4');
        barGrad.addColorStop(0.45, '#10b981');
        barGrad.addColorStop(0.76, '#f59e0b');
        barGrad.addColorStop(0.95, '#f43f5e');

        const maxSpan = Math.max(64, Math.floor(freqData.length * 0.46));

        for (let i = 0; i < EQ_BARS; i++) {
          let targetVal = 0;
          if (playingRef.current) {
            if (useLookahead && la && la.bins.length === 64) {
              const binPos = (i / (EQ_BARS - 1)) * 62;
              const b0 = Math.floor(binPos);
              const b1 = Math.min(63, b0 + 1);
              const frac = binPos - b0;
              targetVal = ((la.bins[b0] || 0) * (1 - frac) + (la.bins[b1] || 0) * frac) / 255;
            } else {
              const binIdx = Math.min(
                freqData.length - 1,
                Math.floor(Math.pow(i / EQ_BARS, 1.45) * maxSpan) + 1,
              );
              targetVal = (freqData[binIdx] || 0) / 255;
            }
            targetVal = Math.max(0, Math.min(1, targetVal));
          }

          // Fast snappy rise, smooth natural fall
          const cur = eqLevels[i];
          const nextLvl = cur + (targetVal - cur) * (targetVal > cur ? riseRate : fallRate);
          eqLevels[i] = nextLvl;

          // Classic gravity peak-hold cap physics
          if (nextLvl >= eqPeaks[i]) {
            eqPeaks[i] = nextLvl;
            eqPeakHold[i] = 0.2; // hold 200ms at peak
            eqPeakVel[i] = 0;
          } else {
            if (eqPeakHold[i] > 0) {
              eqPeakHold[i] = Math.max(0, eqPeakHold[i] - dt);
            } else {
              eqPeakVel[i] += 1.65 * dt; // smooth gravity acceleration
              eqPeaks[i] = Math.max(nextLvl, eqPeaks[i] - eqPeakVel[i] * dt);
            }
          }

          const bx = padX + i * slotW + xOffset;
          const barH = nextLvl * usableH;

          // Draw segmented LED bar from bottom up
          if (barH > 1.5) {
            ctx.fillStyle = barGrad;
            for (let y = baseY - segH; y >= baseY - barH; y -= segStep) {
              const drawY = Math.max(padTop, y);
              const drawH = Math.min(segH, baseY - drawY);
              if (drawH > 0.5) {
                ctx.fillRect(bx, drawY, barW, drawH);
              }
            }
          }

          // Draw falling peak-hold cap
          if (eqPeaks[i] > 0.015) {
            const peakY = Math.max(padTop, baseY - eqPeaks[i] * usableH - peakCapH);
            ctx.fillStyle =
              eqPeaks[i] > 0.84 ? '#fb7185' : eqPeaks[i] > 0.65 ? '#fde047' : '#e4e4e7';
            ctx.fillRect(bx, peakY, barW, peakCapH);
          }
        }

        // Subtle baseline floor
        ctx.fillStyle = 'rgba(255, 255, 255, 0.1)';
        ctx.fillRect(padX, baseY + 1, usableW, 1);
        return;
      }

      // Trail clear for silky neon glow (other artistic modes)
      ctx.fillStyle = activeMode === 'vortex' ? 'rgba(6, 7, 13, 0.24)' : 'rgba(7, 8, 14, 0.34)';
      ctx.fillRect(0, 0, w, h);

      // Ambient radial club backdrop
      const bgGrad = ctx.createRadialGradient(
        cx,
        cy,
        10,
        cx,
        cy,
        Math.max(w, h) * (0.48 + smoothBass * 0.22),
      );
      bgGrad.addColorStop(
        0,
        `hsla(${st.activeTransition ? 305 : baseHue}, 92%, 52%, ${0.14 + smoothBass * 0.24 + st.transitionMoodIntensity * 0.12})`,
      );
      bgGrad.addColorStop(
        0.52,
        `hsla(${accentHue}, 85%, 42%, ${0.05 + smoothMid * 0.12})`,
      );
      bgGrad.addColorStop(1, 'rgba(6, 7, 13, 0)');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      // Draw particles
      const speedMult = 1 + smoothBass * 5.5 + st.transitionMoodIntensity * 3.5;
      for (const p of particles) {
        p.x += p.vx * speedMult;
        p.y += p.vy * speedMult;
        if (p.x < 0) p.x = 1;
        if (p.x > 1) p.x = 0;
        if (p.y < 0) p.y = 1;
        if (p.y > 1) p.y = 0;

        const px = p.x * w;
        const py = p.y * h;
        const pHue = (baseHue + p.hueOffset + 360) % 360;
        ctx.beginPath();
        ctx.arc(px, py, p.size * (0.9 + smoothHigh * 1.4), 0, Math.PI * 2);
        ctx.fillStyle = `hsla(${pHue}, 95%, 70%, ${0.22 + smoothMid * 0.55})`;
        ctx.fill();
      }

      // Draw shockwaves
      for (let i = shockwaves.length - 1; i >= 0; i--) {
        const sw = shockwaves[i];
        sw.radius += (6 + smoothBass * 16) * (w / 1000);
        sw.alpha *= 0.93;
        if (sw.alpha < 0.02 || sw.radius > sw.maxRadius) {
          shockwaves.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.arc(cx, cy, sw.radius, 0, Math.PI * 2);
        ctx.strokeStyle = `hsla(${sw.hue}, 96%, 64%, ${sw.alpha})`;
        ctx.lineWidth = sw.lineWidth;
        ctx.stroke();
      }

      if (activeMode === 'nebula') {
        // Mirrored glowing horizon spectrum + dual neon ribbons
        const barCount = 64;
        const halfW = w * 0.48;
        const barW = (halfW / barCount) * 0.72;
        const gap = halfW / barCount;

        for (let i = 0; i < barCount; i++) {
          const binIdx = Math.min(freqData.length - 1, Math.floor(Math.pow(i / barCount, 1.45) * 210) + 1);
          const mag = (freqData[binIdx] || 0) / 255;
          const idleWave = playingRef.current ? 0 : 0.04 + 0.03 * Math.sin(phase * 2 + i * 0.25);
          const val = Math.max(idleWave, mag);
          const barH = Math.max(3, val * h * 0.44 * (1 + st.transitionMoodIntensity * 0.25));
          const hue = (baseHue + (i / barCount) * 115 + (st.activeTransition ? 45 : 0)) % 360;

          ctx.fillStyle = `hsla(${hue}, 95%, ${54 + val * 22}%, ${0.55 + val * 0.45})`;
          // Right side
          ctx.fillRect(cx + i * gap, cy - barH, barW, barH);
          ctx.fillStyle = `hsla(${hue}, 95%, 52%, ${0.24 + val * 0.28})`;
          ctx.fillRect(cx + i * gap, cy + 2, barW, barH * 0.65);

          // Left mirror
          ctx.fillStyle = `hsla(${hue}, 95%, ${54 + val * 22}%, ${0.55 + val * 0.45})`;
          ctx.fillRect(cx - (i + 1) * gap, cy - barH, barW, barH);
          ctx.fillStyle = `hsla(${hue}, 95%, 52%, ${0.24 + val * 0.28})`;
          ctx.fillRect(cx - (i + 1) * gap, cy + 2, barW, barH * 0.65);
        }

        // Glowing center bass orb
        const orbR = Math.min(w, h) * (0.075 + smoothBass * 0.085 + kickFlash * 0.04);
        const orbGrad = ctx.createRadialGradient(cx, cy, 2, cx, cy, orbR * 2.1);
        orbGrad.addColorStop(0, `hsla(${accentHue}, 100%, 78%, 0.9)`);
        orbGrad.addColorStop(0.45, `hsla(${baseHue}, 95%, 58%, 0.42)`);
        orbGrad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = orbGrad;
        ctx.beginPath();
        ctx.arc(cx, cy, orbR * 2.1, 0, Math.PI * 2);
        ctx.fill();

        // Center horizon laser line
        ctx.strokeStyle = `hsla(${baseHue}, 100%, 72%, ${0.35 + smoothBass * 0.5})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(0, cy);
        ctx.lineTo(w, cy);
        ctx.stroke();
      } else if (activeMode === 'spectrum') {
        // Pioneer CDJ RGB Spectrum Bars + Glowing Oscilloscope
        const bars = 96;
        const step = w / bars;
        for (let i = 0; i < bars; i++) {
          const binIdx = Math.min(freqData.length - 1, Math.floor(Math.pow(i / bars, 1.55) * 260) + 1);
          const mag = (freqData[binIdx] || 0) / 255;
          const barH = Math.max(4, mag * h * 0.72);
          // RGB frequency coloring: Bass = Cyan/Blue, Mid = Emerald/Amber, High = Fuchsia/White
          const hue = i < 24 ? 192 : i < 64 ? 152 - (i - 24) * 2.1 : 310;
          const grad = ctx.createLinearGradient(0, h, 0, h - barH);
          grad.addColorStop(0, `hsla(${hue}, 92%, 45%, 0.35)`);
          grad.addColorStop(0.7, `hsla(${hue}, 96%, 58%, 0.85)`);
          grad.addColorStop(1, `hsla(${hue}, 100%, 78%, 1)`);
          ctx.fillStyle = grad;
          ctx.fillRect(i * step + 1, h - barH, Math.max(2, step - 2.5), barH);
        }

        // Crisp oscilloscope trace across middle
        ctx.beginPath();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = `hsla(${accentHue}, 100%, 72%, 0.92)`;
        const sliceW = w / Math.max(1, timeData.length / 2);
        for (let i = 0; i < timeData.length; i += 2) {
          const v = (timeData[i] - 128) / 128;
          const x = (i / 2) * sliceW;
          const y = cy * 0.8 + v * h * 0.28;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      } else {
        // Cyber Vortex: Concentric rotating neon frequency rings
        const ringCount = 8;
        const maxR = Math.min(w, h) * 0.47;
        for (let r = 0; r < ringCount; r++) {
          const norm = (r + 1) / ringCount;
          const radius = norm * maxR * (0.85 + smoothBass * 0.25);
          const rot = phase * (r % 2 === 0 ? 0.65 : -0.5) + r * 0.45;
          const segs = 48;
          const hue = (baseHue + r * 26 + (st.activeTransition ? 70 : 0)) % 360;

          ctx.beginPath();
          for (let s = 0; s <= segs; s++) {
            const ang = (s / segs) * Math.PI * 2 + rot;
            const binIdx = Math.min(freqData.length - 1, ((s * 3 + r * 11) % 180) + 1);
            const mag = (freqData[binIdx] || 0) / 255;
            const wobble = mag * (12 + norm * 28);
            const x = cx + Math.cos(ang) * (radius + wobble);
            const y = cy + Math.sin(ang) * (radius + wobble);
            if (s === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.closePath();
          ctx.strokeStyle = `hsla(${hue}, 96%, ${55 + norm * 18}%, ${0.28 + (1 - norm) * 0.55})`;
          ctx.lineWidth = 1.4 + smoothBass * 2.2;
          ctx.stroke();
        }
      }
    };

    rafId = window.requestAnimationFrame(draw);

    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [analyser, deckStateRef, metricsRef, burstSignalRef, stageFftRef, lookaheadRef]);

  return (
    <canvas
      ref={canvasRef}
      className="h-full w-full block"
    />
  );
};
