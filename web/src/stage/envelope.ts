export interface EnvelopeSample {
  bass: number; // 0..1 strict 30-105Hz sub-bass
  mid: number; // 0..1 220-2400Hz mid
  high: number; // 0..1 2600-9800Hz high
  kick: boolean; // true on exact pre-analyzed zero-phase kick onset frame
  kickFrameIndex: number; // -1 if no kick, else exact envelope frame index
}

/**
 * Compact 60fps pre-analyzed zero-phase audio envelope ("DJEV" binary format).
 * Enables zero-lag / predictive lookahead visual sync (`t + syncOffsetMs / 1000`).
 */
export class StageAudioEnvelope {
  public readonly version: number;
  public readonly fps: number;
  public readonly frameCount: number;
  public readonly durationSec: number;
  private readonly data: Uint8Array; // length = frameCount * 4: [bass, mid, high, kick]

  constructor(
    version: number,
    fps: number,
    frameCount: number,
    durationMs: number,
    data: Uint8Array,
  ) {
    this.version = version;
    this.fps = fps;
    this.frameCount = frameCount;
    this.durationSec = durationMs / 1000;
    this.data = data;
  }

  public static fromArrayBuffer(buf: ArrayBuffer): StageAudioEnvelope | null {
    if (buf.byteLength < 16) return null;
    const view = new DataView(buf);
    const m0 = view.getUint8(0);
    const m1 = view.getUint8(1);
    const m2 = view.getUint8(2);
    const m3 = view.getUint8(3);
    if (m0 !== 0x44 || m1 !== 0x4a || m2 !== 0x45 || m3 !== 0x56) {
      // "DJEV"
      return null;
    }
    const version = view.getUint16(4, true);
    const fps = view.getUint16(6, true) || 60;
    const frameCount = view.getUint32(8, true);
    const durationMs = view.getUint32(12, true);
    const expectedBytes = 16 + frameCount * 4;
    if (buf.byteLength < expectedBytes || frameCount === 0) return null;
    const data = new Uint8Array(buf, 16, frameCount * 4);
    return new StageAudioEnvelope(version, fps, frameCount, durationMs, data);
  }

  /**
   * Sample interpolated [bass, mid, high] and exact kick onset at `timeSec + lookaheadMs / 1000`.
   * Checks a ±1 frame window for kick markers so no onset is ever missed between rAF ticks.
   */
  public sampleAt(timeSec: number, lookaheadMs: number): EnvelopeSample {
    const t = Math.max(0, timeSec + lookaheadMs / 1000);
    const exactFrame = t * this.fps;
    const i0 = Math.max(0, Math.min(this.frameCount - 1, Math.floor(exactFrame)));
    const i1 = Math.min(this.frameCount - 1, i0 + 1);
    const frac = Math.max(0, Math.min(1, exactFrame - i0));

    const o0 = i0 * 4;
    const o1 = i1 * 4;
    const bass = ((this.data[o0] * (1 - frac) + this.data[o1] * frac) / 255);
    const mid = ((this.data[o0 + 1] * (1 - frac) + this.data[o1 + 1] * frac) / 255);
    const high = ((this.data[o0 + 2] * (1 - frac) + this.data[o1 + 2] * frac) / 255);

    // Search [i0-1 .. i0+1] so 60Hz rAF jitter never skips a single-frame kick marker
    let kickFrameIndex = -1;
    const startIdx = Math.max(0, i0 - 1);
    const endIdx = Math.min(this.frameCount - 1, i0 + 1);
    for (let idx = startIdx; idx <= endIdx; idx++) {
      if (this.data[idx * 4 + 3] > 127) {
        kickFrameIndex = idx;
        break;
      }
    }

    return {
      bass,
      mid,
      high,
      kick: kickFrameIndex >= 0,
      kickFrameIndex,
    };
  }
}

/**
 * Blend pre-analyzed lookahead bass/mid/high into a 64-bin spectrum array so
 * 2D spline waves & rings stay lush AND lock strictly to the lookahead bass timing.
 */
export function buildLookaheadBins(
  sample: EnvelopeSample,
  liveBins: number[],
  timeSec: number,
  out: number[],
): number[] {
  if (out.length !== 64) {
    out.length = 64;
  }
  for (let i = 0; i < 64; i++) {
    const norm = i / 63;
    const liveVal = liveBins[i] || 0;
    if (i < 8) {
      // Strictly driven by pre-analyzed zero-phase Sub-Bass (zero vocal/mid bleed!)
      const taper = 1 - (i / 8) * 0.25;
      out[i] = Math.max(0, Math.min(255, Math.round(sample.bass * 255 * taper)));
    } else if (i < 36) {
      const wave = 0.78 + 0.22 * Math.sin(i * 0.55 + timeSec * 8.5);
      const envVal = sample.mid * 245 * wave;
      out[i] = Math.max(0, Math.min(255, Math.round(envVal * 0.72 + liveVal * 0.28)));
    } else {
      const wave = 0.72 + 0.28 * Math.cos(i * 0.7 - timeSec * 11.0);
      const envVal = sample.high * 235 * wave * (1 - (norm - 0.55) * 0.35);
      out[i] = Math.max(0, Math.min(255, Math.round(envVal * 0.72 + liveVal * 0.28)));
    }
  }
  return out;
}
