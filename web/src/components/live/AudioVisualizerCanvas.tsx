import React, { useEffect, useRef } from 'react';
import type { LiveDeckState } from '../../live/choreography';

export type VisualizerMode = 'nebula' | 'spectrum' | 'vortex';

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

interface Props {
  analyser: AnalyserNode | null;
  mode: VisualizerMode;
  isPlaying: boolean;
  deckStateRef: React.MutableRefObject<LiveDeckState>;
  metricsRef: React.MutableRefObject<AudioMetrics>;
  burstSignalRef: React.MutableRefObject<number>;
  stageFftRef?: React.MutableRefObject<number[]>;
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
    let smoothBass = 0;
    let smoothMid = 0;
    let smoothHigh = 0;
    let smoothRms = 0;
    let kickFlash = 0;
    let phase = 0;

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

      smoothBass = smoothBass * 0.72 + rawBass * 0.28;
      smoothMid = smoothMid * 0.78 + rawMid * 0.22;
      smoothHigh = smoothHigh * 0.8 + rawHigh * 0.2;
      smoothRms = smoothRms * 0.75 + rawRms * 0.25;

      const bassDelta = rawBass - prevBass;
      prevBass = rawBass;
      let instantKick = 0;
      if (bassDelta > 0.085 && rawBass > 0.44) {
        instantKick = 1.0;
        kickFlash = 1.0;
        shockwaves.push({
          radius: Math.min(w, h) * 0.08,
          maxRadius: Math.max(w, h) * 0.58,
          alpha: 0.75,
          hue: st.activeTransition ? 305 : camelotToHue(st.deckA.isOnAir ? st.deckA.track?.camelot : st.deckB.track?.camelot),
          lineWidth: 2.5 + rawBass * 3.5,
        });
      }
      kickFlash *= 0.86;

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

      // Export 64-bin downsampled FFT for real-time Stage LED sync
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

      phase += 0.016 + smoothBass * 0.05 + st.transitionMoodIntensity * 0.03;

      const activeCamelot = st.deckA.levelWeight >= st.deckB.levelWeight
        ? st.deckA.track?.camelot
        : st.deckB.track?.camelot;
      const baseHue = camelotToHue(activeCamelot);
      const accentHue = st.activeTransition ? 312 : (baseHue + 125) % 360;

      // Trail clear for silky neon glow
      ctx.fillStyle = modeRef.current === 'vortex' ? 'rgba(6, 7, 13, 0.24)' : 'rgba(7, 8, 14, 0.34)';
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

      const activeMode = modeRef.current;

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
  }, [analyser, deckStateRef, metricsRef, burstSignalRef, stageFftRef]);

  return (
    <canvas
      ref={canvasRef}
      className="h-full w-full block"
    />
  );
};
